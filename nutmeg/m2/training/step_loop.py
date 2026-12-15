"""Core microbatch accumulation, DDP sync, adaptive clipping, and EMA step loop."""
from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import torch
import torch.distributed as dist

from ..channels import CHANNELS, cc_lepton_pdg
from ..data.ragged_stream import aux_arg as make_aux_arg
from ..kinematics import k_observable_nll, pack_k_encoded
from ..models.composition_c76 import init_features
from ..option3_fast import fast_p_cc_grad, fast_p_cc_nograd
from ..zprime_upgrades import apply_zprime_convex_mixture
from .checkpointing import (
    _to_device,
    should_step_gradients,
)
from .logging_ckpt import handle_consecutive_skips_recovery, run_step_logging_eval_and_ckpt
from .prefetch import _init_prefetch_worker, _prepare_microbatch_ipc, _unpack_microbatch_ipc
from .schedule import rate_step_schedule, theory_step_want_stats


def run_training_loop(run: SimpleNamespace) -> None:
    """Execute the multi-channel M2 training loop over ``run`` state from ``setup_training_run``."""
    args = run.args
    begin = run.begin
    ddp = run.ddp
    rank = run.rank
    world_size = run.world_size
    device = run.device
    fast_cfg = run.fast_cfg
    n_micro = run.n_micro
    qmax_eff = run.qmax_eff
    active_channels = run.active_channels
    ucat = run.ucat
    zmap = run.zmap
    c = run.c
    k = run.k
    k_trainer = run.k_trainer
    context = run.context
    network = run.network
    ema = run.ema
    decay_params = run.decay_params
    wd_k_zero_params = run.wd_k_zero_params
    wd_k_norm_one_params = run.wd_k_norm_one_params
    k_flat = run.k_flat
    c_flat = run.c_flat
    optimizer = run.optimizer
    sterms = run.sterms
    rate_mgr = run.rate_mgr
    mds = run.mds
    gauge_cache = run.gauge_cache
    ref_worlds_by_ch = run.ref_worlds_by_ch
    theory_cfg = run.theory_cfg
    theory_mgr = run.theory_mgr
    nuc_table_dev = run.nuc_table_dev
    pdg_table_dev = run.pdg_table_dev
    schedule = run.schedule
    clip_k_ring = run.clip_k_ring
    clip_c_ring = run.clip_c_ring
    clip_k_n = run.clip_k_n
    clip_c_n = run.clip_c_n
    consec_skips = run.consec_skips
    recover_count = run.recover_count
    k_lr_damp = run.k_lr_damp
    start_step = run.start_step
    goal_step = run.goal_step
    writer = run.writer
    max_resident_eff = run.max_resident_eff

    # Start isolated CPU K-geometry prefetch pool (NumPy IPC eliminates PyTorch DupFd/resource_sharer FD storms).
    pool = ProcessPoolExecutor(
        max_workers=max(1, args.prefetch_workers),
        mp_context=mp.get_context("spawn"),
        initializer=_init_prefetch_worker,
        initargs=(
            str(args.data_dir),
            bool(args.lowprio_workers),
            max_resident_eff,
            int(args.slot_cap),
            float(qmax_eff),
        ),
    )

    def _submit_step(step_idx: int):
        futs = []
        want_t3_step = (
            (theory_mgr is not None)
            and (theory_mgr.t3 is not None)
            and theory_mgr.is_t3_step(step_idx + 1)
        )
        t3_lim = (
            min(args.microbatch, max(4 * int(theory_cfg.t3_n_rows), int(theory_cfg.t3_n_rows)))
            if want_t3_step
            else 0
        )
        for m_i in range(n_micro):
            ch, sh_path, roff = schedule.slot(step_idx, rank, m_i, world_size, n_micro, args.microbatch)
            lim_i = t3_lim if (m_i == n_micro - 1) else 0
            futs.append(pool.submit(_prepare_microbatch_ipc, ch, sh_path, roff, args.microbatch, step_idx + 1, lim_i))
        return futs

    pending = deque(_submit_step(s) for s in range(start_step, min(start_step + args.prefetch_depth, goal_step)))

    # Validation channel subset (representative across Ar40, C12, O16, p, all 4 flavors).
    val_channels = [ch for ch in ("nu14_Ar40", "nu-14_Ar40", "nu12_Ar40", "nu14_C12", "nu-12_O16", "nu14_p") if ch in active_channels]
    if not val_channels:
        val_channels = active_channels[: min(4, len(active_channels))]

    val_cache: dict[tuple, tuple[dict, dict, dict]] = {}
    run.val_channels = val_channels
    run.val_cache = val_cache
    win = SimpleNamespace(
        t_report=time.monotonic(), step_report=start_step, t_wait_acc=0.0, t_k_acc=0.0,
        t_c_acc=0.0, t_mds_acc=0.0, t_theory_acc=0.0, t_sync_acc=0.0,
        c_rate_win_sum=0.0, c_rate_win_rows=0, theory_win_sum={}, theory_win_cnt={},
    )
    pin_ipc = (device.type == "cuda") and (os.environ.get("M2_FAST_PIN_IPC", "1") != "0")

    t_wait_acc = 0.0
    t_k_acc = 0.0
    t_c_acc = 0.0
    t_mds_acc = 0.0
    t_theory_acc = 0.0
    t_sync_acc = 0.0
    c_rate_win_sum = 0.0
    c_rate_win_rows = 0
    theory_win_sum: dict[str, float] = {}
    theory_win_cnt: dict[str, int] = {}
    last_step = start_step
    gc_was = gc.isenabled()
    gc.disable()

    completed_cleanly = False
    try:
        for step_idx in range(start_step, goal_step):
            step = step_idx + 1
            progress = step_idx / max(args.updates, 1)
            lr_mult = min(step / max(args.warmup_steps, 1), 1.0) * 0.5 * (1.0 + math.cos(math.pi * progress))
            for pg_idx, pg in enumerate(optimizer.param_groups):
                pg["lr"] = pg["base_lr"] * lr_mult * (k_lr_damp if pg_idx == 0 else 1.0)
            aux_val = float(args.aux_lambda) * 0.5 * (1.0 + math.cos(math.pi * min(progress / 0.3, 1.0)))
            aux_arg = make_aux_arg(aux_val, device) if (not args.no_compile and device.type == "cuda") else aux_val

            k_flat.zero()
            c_flat.zero()

            futs = pending.popleft()
            if step_idx + args.prefetch_depth < goal_step:
                pending.append(_submit_step(step_idx + args.prefetch_depth))
            _tw0 = time.monotonic()
            batches = [
                _unpack_microbatch_ipc(f.result(timeout=args.prefetch_timeout), pin_memory=pin_ipc)
                for f in futs
            ]
            t_wait_acc += time.monotonic() - _tw0

            is_log_step = (step == 1) or (step % args.log_every == 0) or (step >= goal_step)
            want_gpu_ev = is_log_step and (device.type == "cuda") and (rank == 0)
            gpu_k_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            gpu_c_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            gpu_th_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            gpu_sync_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            k_nll_sum = 0.0
            c_nll_sum = 0.0
            c_tok_sum = 0.0
            c_mode_sum = 0.0
            c_s_sum = 0.0
            n_ok_k = 0
            n_ok_c = 0
            gibuu_stats = dict(sel_rows=0, sel_cert=0, pcc_fail=0, pruned_max=0.0, log_pcc=[], log_pcc_ref=[], gauge_loss=0.0)
            mix_rows_total = 0

            do_mds_step = mds.on and (step % mds.every == 0)
            run_rate_step, rate_ht_scale, want_rate_stats = rate_step_schedule(
                step,
                args.rate_every,
                rate_loss_weight=args.rate_loss_weight,
                is_log_step=is_log_step,
            )
            do_all_worlds_rate = (rate_mgr is not None) and bool(args.rate_eval_all_worlds) and run_rate_step
            hold_k_async = (theory_mgr is not None) and theory_mgr.needs_k_grad_on_step(step)
            hold_c_async = ((theory_mgr is not None) and theory_mgr.needs_c_grad_on_step(step)) or do_all_worlds_rate
            last_batch_for_theory: tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None

            for m_i, (channel, rows_cpu, phys_cpu, geo_cpu, t3_raw_cpu) in enumerate(batches):
                _tk0 = time.monotonic()
                if want_gpu_ev:
                    _ev_k0 = torch.cuda.Event(enable_timing=True)
                    _ev_k0.record()
                rows_d = _to_device(rows_cpu, device)
                phys_d = _to_device(phys_cpu, device)
                geo_d = _to_device(geo_cpu, device)

                # 1. Exact 10% z' convex-mixture supervision on inclusive non-dial rows.
                rows_eff, mix_mask, mix_w_mult = apply_zprime_convex_mixture(
                    rows_d, zmap, mds, channel, step, mix_frac=args.mix_frac, seed=args.seed + 77 + rank * 13 + m_i
                )
                if is_log_step:
                    mix_rows_total += int(mix_mask.sum().item())
                w_base = rows_d["zp_w"].double() * mix_w_mult

                # 2. K forward + backward
                enc = pack_k_encoded(context(channel, c.reactions[channel], phys_d), rows_eff, zmap)
                kloss, k_out = k.nll(enc, geo_d, aux=aux_arg)
                knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                ok_k = geo_d["row_ok"] & torch.isfinite(kloss) & torch.isfinite(knll)
                loss_k_mb = torch.where(ok_k, kloss * w_base, torch.zeros_like(kloss)).sum() / float(args.global_batch)
                loss_k_mb.backward()

                if is_log_step:
                    k_nll_sum += float(torch.where(ok_k, knll.detach(), torch.zeros_like(knll)).sum().item())
                    n_ok_k += int(ok_k.sum().item())

                # Overlap async NCCL all-reduce on K+context (non-zmap) on the last microbatch!
                if ddp and m_i == n_micro - 1 and fast_cfg.ddp_overlap_k_sync and not hold_k_async:
                    k_flat.start_async_k_only()
                _tc0 = time.monotonic()
                if want_gpu_ev:
                    _ev_k1 = torch.cuda.Event(enable_timing=True)
                    _ev_k1.record()
                    gpu_k_evs.append((_ev_k0, _ev_k1))
                    _ev_c0 = torch.cuda.Event(enable_timing=True)
                    _ev_c0.record()
                t_k_acc += _tc0 - _tk0

                # 3. C forward + STerms + GiBUU option3 + zero-bias gauge anchor + backward
                node_worlds = sterms.node_worlds(channel)
                want_mds_mb = do_mds_step and (m_i == 0)
                cnll, c_info = c.fast_score_channel(
                    channel,
                    rows_eff,
                    node_worlds=node_worlds if len(node_worlds) > 0 else None,
                    want_mds_cache=want_mds_mb,
                )
                ok_c = torch.isfinite(cnll) & ~c_info["masked_truth"]

                # STerms (non-mixed rows only!)
                lpn = sterms.logp_nodes_from_hs(c, channel, c_info["_hs_nodes"])
                lpc_map: dict[int, torch.Tensor | None] = {}
                T_ch = sterms.by_channel[channel]
                if T_ch.cc_worlds:
                    for wi in T_ch.cc_worlds:
                        if step > args.pcc_warmup:
                            lpc_map[wi] = gauge_cache.get_grid_cc_log_pcc(c, channel, wi, T_ch.pcc_E, step)
                        else:
                            lpc_map[wi] = None
                s_ext, _ = sterms.s_extra(
                    channel,
                    rows_d["zp_world"],
                    rows_d["initial_p4"][:, 0, 0],
                    rows_d["zp_scell"],
                    lpn,
                    lpc_map,
                    ok_c & ~mix_mask,
                    sfac=rows_eff.get("zp_sfac"),
                    c_model=c,
                    h1=c_info.get("_h1"),
                )
                tl = cnll + s_ext

                # CC-only option3 (GiBUU & any selection="cc" world such as Pittsburgh G18_02a:
                # multi-flavor KV-cached + per-row cert + zero-bias gauge anchor)
                sel_rows = (rows_d["zp_sel"] == 1) & ~mix_mask
                w_c = torch.where(sel_rows, torch.zeros_like(w_base), w_base)
                gauge_loss = torch.zeros((), dtype=torch.float64, device=device)
                pcc_every = max(1, int(args.pcc_every))
                do_pcc_step = (step > args.pcc_warmup) and (step % pcc_every == 0)

                if sel_rows is not None and do_pcc_step and bool(sel_rows.any()):
                    idx_sel = (sel_rows & ok_c).nonzero().flatten()
                    if len(idx_sel) > 0:
                        # Unbiased Horvitz-Thompson importance weighting over pcc_every and pcc_sub
                        if args.pcc_sub < 1.0:
                            m_sub = max(1, int(math.ceil(args.pcc_sub * len(idx_sel))))
                            perm_s = torch.randperm(len(idx_sel), device=device)[:m_sub]
                            idx_enum = idx_sel[perm_s]
                            scale_pcc = float(pcc_every) * (float(len(idx_sel)) / float(m_sub))
                        else:
                            idx_enum = idx_sel
                            scale_pcc = float(pcc_every)
                        gibuu_stats["sel_rows"] += int(len(idx_enum))

                        sub_rows = {kk: vv[idx_enum] for kk, vv in rows_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == len(tl)}
                        sub_init = init_features(sub_rows)
                        for kk in ("zp_world", "zp_dial", "zp_free"):
                            if kk in sub_rows:
                                sub_init[kk] = sub_rows[kk]
                        with c.reaction(channel):
                            try:
                                res = fast_p_cc_grad(c, sub_init, prune=1e-7, beam=64)
                            except AssertionError:
                                res = None
                                gibuu_stats["pcc_fail"] += int(len(idx_enum))

                        if res is not None:
                            lP = res["logP"]
                            cert = (res["bound"] <= 1e-3 * lP.detach().exp()) & torch.isfinite(lP.detach())
                            n_cert = int(cert.sum().item())
                            gibuu_stats["sel_cert"] += n_cert
                            if is_log_step:
                                gibuu_stats["pruned_max"] = max(gibuu_stats["pruned_max"], float(res["bound"].max().item()))
                            if n_cert > 0:
                                cert_idx = idx_enum[cert]
                                lP_cert = lP[cert]
                                w_cert = rows_d["zp_w"][cert_idx].double()
                                w_c = w_c.index_copy(0, cert_idx, w_cert * scale_pcc)
                                tl = tl.index_add(0, cert_idx, lP_cert.to(tl.dtype))
                                if is_log_step:
                                    gibuu_stats["log_pcc"].append(float(lP_cert.detach().mean().item()))

                                # Zero-bias P(CC) gauge anchor toward detached inclusive reference!
                                if args.pcc_lambda > 0.0:
                                    E_cert = rows_d["initial_p4"][cert_idx, 0, 0]
                                    lp_ref = gauge_cache.get_ref_log_pcc(
                                        c, channel, ref_worlds_by_ch.get(channel, []), E_cert, step
                                    )
                                    if lp_ref is not None:
                                        g_term = args.pcc_lambda * ((lP_cert - lp_ref) ** 2) * w_cert * scale_pcc
                                        gauge_loss = g_term.sum() / float(args.global_batch)
                                        if is_log_step:
                                            gibuu_stats["log_pcc_ref"].append(float(lp_ref.mean().item()))
                                            gibuu_stats["gauge_loss"] += float(gauge_loss.detach().item())

                loss_c_mb = (torch.where(ok_c, tl * w_c, torch.zeros_like(tl)).sum() / float(args.global_batch)) + gauge_loss
                if rate_mgr is not None and run_rate_step and (not do_all_worlds_rate):
                    if rate_ht_scale > 0.0:
                        loss_rate_mb, r_stats = rate_mgr.loss_and_stats(
                            c,
                            channel,
                            rows_d,
                            mix_mask=mix_mask,
                            ok_c=ok_c,
                            lpc_map=lpc_map,
                            step=step,
                            pcc_warmup=args.pcc_warmup,
                            global_batch=args.global_batch,
                            want_stats=want_rate_stats,
                        )
                        if r_stats["n_rows"] > 0:
                            loss_c_mb = loss_c_mb + (float(args.rate_loss_weight) * rate_ht_scale) * loss_rate_mb
                    else:
                        with torch.no_grad():
                            _, r_stats = rate_mgr.loss_and_stats(
                                c,
                                channel,
                                rows_d,
                                mix_mask=mix_mask,
                                ok_c=ok_c,
                                lpc_map=lpc_map,
                                step=step,
                                pcc_warmup=args.pcc_warmup,
                                global_batch=args.global_batch,
                                want_stats=want_rate_stats,
                            )
                    if want_rate_stats and r_stats["n_rows"] > 0:
                        c_rate_win_sum += float(r_stats["loss_sum"])
                        c_rate_win_rows += int(r_stats["n_rows"])
                loss_c_mb.backward()
                # Overlap async NCCL all-reduce on C (zmap-free) with MDS re-scoring & penalty backward!
                if ddp and m_i == n_micro - 1 and fast_cfg.ddp_overlap_k_sync and not hold_c_async:
                    c_flat.start_async()
                if theory_mgr is not None and m_i == n_micro - 1 and theory_mgr.t3 is not None and t3_raw_cpu is not None:
                    t3_rows_cpu, t3_phys_cpu = t3_raw_cpu
                    last_batch_for_theory = (channel, t3_rows_cpu, t3_phys_cpu)
                if want_gpu_ev:
                    _ev_c1 = torch.cuda.Event(enable_timing=True)
                    _ev_c1.record()
                    gpu_c_evs.append((_ev_c0, _ev_c1))
                t_c_acc += time.monotonic() - _tc0

                if is_log_step:
                    c_nll_sum += float(torch.where(ok_c, c_info["nll_list"], torch.zeros_like(cnll)).sum().item())
                    c_tok_sum += float(torch.where(ok_c, c_info["nll_tok"], torch.zeros_like(cnll)).sum().item())
                    c_mode_sum += float(torch.where(ok_c, c_info["nll_mode"], torch.zeros_like(cnll)).sum().item())
                    c_s_sum += float(torch.where(ok_c, c_info["nll_s"], torch.zeros_like(cnll)).sum().item())
                    n_ok_c += int(ok_c.sum().item())

                # 4. Observable-only MDS v3 estimator (first microbatch only, no_grad; single shared K/C pass!)
                if want_mds_mb:
                    _tm0 = time.monotonic()
                    ch_mds = mds.choose(channel, rows_d, ok_k, ok_c, step, exclude_mask=mix_mask)
                    ch_cc = None
                    if (channel, "cc") in mds.slice_index and step > args.pcc_warmup:
                        cc_pdg = cc_lepton_pdg(CHANNELS[channel][0])
                        if cc_pdg is not None:
                            sm_b = rows_d["slot_mask"].bool()
                            cls_b = rows_d["classes"].long().clamp(0, len(pdg_table_dev) - 1)
                            is_cc_b = ((pdg_table_dev[cls_b] == int(cc_pdg)) & sm_b).any(dim=1)
                            excl_cc = mix_mask.clone()
                            if ch_mds is not None:
                                excl_cc[ch_mds[0]] = True
                            ch_cc = mds.choose_cc(channel, rows_d, ok_k, ok_c, is_cc_b, step, exclude_mask=excl_cc)

                    if ch_mds is not None or ch_cc is not None:
                        with torch.no_grad():
                            k_obs_own_all = k_observable_nll(k, k_out, geo_d, phys_d, nuc_table_dev)
                            rows_sw = dict(rows_d)
                            w_sw = rows_d["zp_world"].clone()
                            ri_parts, wj_parts = [], []
                            n_incl = 0
                            if ch_mds is not None:
                                ri_i, li_i, lj_i, wj_i = ch_mds
                                w_sw[ri_i] = wj_i
                                ri_parts.append(ri_i)
                                wj_parts.append(wj_i)
                                n_incl = int(len(ri_i))
                            if ch_cc is not None:
                                ri_c, li_c, lj_c, wj_c = ch_cc
                                w_sw[ri_c] = wj_c
                                ri_parts.append(ri_c)
                                wj_parts.append(wj_c)
                            rows_sw["zp_world"] = w_sw
                            n0_sc = k.encoder.scalar[0].in_features
                            base_enc = enc[:5] + (enc[5][:, :n0_sc],)
                            enc_sw = pack_k_encoded(base_enc, rows_sw, zmap)
                            _, o2 = k.nll(enc_sw, geo_d, aux=0.0)
                            k_obs_sw_all = k_observable_nll(k, o2, geo_d, phys_d, nuc_table_dev)
                            ri_cat = torch.cat(ri_parts, dim=0)
                            wj_cat = torch.cat(wj_parts, dim=0)
                            c_tok_sw_cat = c.fast_mds_c_nll_tok(c_info["_mds_c_cache"], ri_cat, wj_cat)

                            if ch_mds is not None:
                                ri_i, li_i, lj_i, _ = ch_mds
                                exc_i = (k_obs_sw_all[ri_i] - k_obs_own_all[ri_i]) + (
                                    c_tok_sw_cat[:n_incl] - c_info["nll_tok"][ri_i]
                                )
                                mds.add(li_i, lj_i, exc_i, channel=channel, selection="incl")

                            if ch_cc is not None:
                                ri_c, li_c, lj_c, wj_c = ch_cc
                                m_cc = int(len(ri_c))
                                sub_cc = {
                                    kk: vv[ri_c]
                                    for kk, vv in rows_d.items()
                                    if torch.is_tensor(vv) and vv.ndim and len(vv) == len(tl)
                                }
                                sub_cc_init = init_features(sub_cc)
                                for kk in ("zp_dial", "zp_free"):
                                    if kk in sub_cc:
                                        sub_cc_init[kk] = sub_cc[kk]
                                # Double batch: [own worlds, swapped worlds] in ONE no-grad KV-cached call!
                                dbl_init = {
                                    kk: (torch.cat((vv, vv), dim=0) if torch.is_tensor(vv) and vv.ndim and len(vv) == m_cc else vv)
                                    for kk, vv in sub_cc_init.items()
                                }
                                dbl_init["zp_world"] = torch.cat((sub_cc["zp_world"], wj_c), dim=0)
                                with c.reaction(channel):
                                    try:
                                        res_cc = fast_p_cc_nograd(c, dbl_init, prune=1e-7, beam=64)
                                    except AssertionError:
                                        res_cc = None
                                if res_cc is not None:
                                    lp_all = res_cc["logP"].double()
                                    ct_all = (res_cc["bound"] <= 1e-3 * lp_all.exp()) & torch.isfinite(lp_all)
                                    lp_own, lp_sw = lp_all[:m_cc], lp_all[m_cc:]
                                    ct_both = ct_all[:m_cc] & ct_all[m_cc:]
                                    if bool(ct_both.any()):
                                        exc_c = (
                                            (k_obs_sw_all[ri_c].double() - k_obs_own_all[ri_c].double())
                                            + (c_tok_sw_cat[n_incl:].double() - c_info["nll_tok"][ri_c].double())
                                            + (lp_sw - lp_own)
                                        )
                                        mds.add(
                                            li_c[ct_both],
                                            lj_c[ct_both],
                                            exc_c[ct_both],
                                            channel=channel,
                                            selection="cc",
                                        )
                    t_mds_acc += time.monotonic() - _tm0

            # 5. Update MDS EMA + apply gentle MDS penalty (and log ||grad_mds|| / ||grad_nll|| ratio!)
            _tm1 = time.monotonic()
            mds_loss_val = 0.0
            mds_grad_ratio = None
            if do_mds_step:
                mds.update(ddp=ddp)
            pen = mds.penalty(zmap)
            if pen is not None:
                if is_log_step:
                    mds_loss_val = float(pen.detach().item())
                audit_grad = (step % 100 == 0) or (step in (10, 50, 350))
                if audit_grad:
                    z_slice = k_flat.flat[k_flat.k_only_end :]
                    pre_mds = z_slice.detach().clone()
                    g_nll_norm = float(torch.linalg.vector_norm(pre_mds).item())
                    (pen / float(world_size)).backward()
                    g_mds_norm = float(torch.linalg.vector_norm(z_slice.detach() - pre_mds).item())
                    mds_grad_ratio = g_mds_norm / max(g_nll_norm, 1e-12)
                else:
                    (pen / float(world_size)).backward()
            t_mds_acc += time.monotonic() - _tm1

            # 5a. Equal-weight all-worlds C_rate supervision across ALL channels (DDP-sharded, strictly BEFORE c_flat() sync!)
            if do_all_worlds_rate and rate_mgr is not None:
                _tr0 = time.monotonic()
                if want_gpu_ev:
                    _ev_r0 = torch.cuda.Event(enable_timing=True)
                    _ev_r0.record()
                all_lpc_map: dict[int, torch.Tensor | None] = {}
                if step > args.pcc_warmup:
                    for ch_cc, cc_wis in rate_mgr.cc_worlds_by_channel.items():
                        if ch_cc not in c.reactions:
                            continue
                        for wi_cc in cc_wis:
                            all_lpc_map[wi_cc] = gauge_cache.get_grid_cc_log_pcc(
                                c, ch_cc, wi_cc, rate_mgr.specs[wi_cc]["e_grid"], step
                            )
                if rate_ht_scale > 0.0:
                    loss_rate_all, r_all_st = rate_mgr.all_worlds_loss(
                        c,
                        lpc_map=all_lpc_map,
                        step=step,
                        pcc_warmup=args.pcc_warmup,
                        want_stats=want_rate_stats,
                        rank=rank,
                        world_size=world_size,
                        ddp=ddp,
                    )
                    if r_all_st.get("n_local_worlds", r_all_st["n_worlds"]) > 0 and loss_rate_all.requires_grad:
                        ((float(args.rate_loss_weight) * rate_ht_scale / float(world_size)) * loss_rate_all).backward()
                else:
                    with torch.no_grad():
                        _, r_all_st = rate_mgr.all_worlds_loss(
                            c,
                            lpc_map=all_lpc_map,
                            step=step,
                            pcc_warmup=args.pcc_warmup,
                            want_stats=want_rate_stats,
                            rank=rank,
                            world_size=world_size,
                            ddp=ddp,
                        )
                if want_rate_stats and r_all_st["n_worlds"] > 0:
                    c_rate_win_sum += float(r_all_st["loss_sum"])
                    c_rate_win_rows += int(r_all_st["n_worlds"])
                if want_gpu_ev:
                    _ev_r1 = torch.cuda.Event(enable_timing=True)
                    _ev_r1.record()
                    gpu_c_evs.append((_ev_r0, _ev_r1))
                t_c_acc += time.monotonic() - _tr0

            # 5b. Opt-in soft theory penalties (strictly BEFORE k_flat() / c_flat() DDP sync!)
            if theory_mgr is not None:
                _tth0 = time.monotonic()
                if want_gpu_ev:
                    _ev_th0 = torch.cuda.Event(enable_timing=True)
                    _ev_th0.record()
                want_theory_stats = (rank == 0) and theory_step_want_stats(
                    step,
                    t1_every=theory_cfg.t1_every,
                    log_every=args.log_every,
                    goal_step=goal_step,
                    is_log_step=is_log_step,
                    has_t1=(theory_mgr.t1 is not None),
                    is_periodic=theory_mgr.is_periodic_step(step),
                )
                th_m = theory_mgr.step_backward(
                    step,
                    network=network,
                    ema=ema,
                    k_trainer=k_trainer,
                    ucat=ucat,
                    device=device,
                    world_size=world_size,
                    rank=rank,
                    last_batch=last_batch_for_theory,
                    k_flat=k_flat,
                    c_flat=c_flat,
                    want_stats=want_theory_stats,
                )
                for tk, tv in th_m.items():
                    if math.isfinite(tv):
                        theory_win_sum[tk] = theory_win_sum.get(tk, 0.0) + float(tv)
                        theory_win_cnt[tk] = theory_win_cnt.get(tk, 0) + 1
                if want_gpu_ev:
                    _ev_th1 = torch.cuda.Event(enable_timing=True)
                    _ev_th1.record()
                    gpu_th_evs.append((_ev_th0, _ev_th1))
                t_theory_acc += time.monotonic() - _tth0

            # 6. Finish DDP gradient reduction, adaptive clipping, optimizer step, weight decay, EMA
            _ts0 = time.monotonic()
            if want_gpu_ev:
                _ev_s0 = torch.cuda.Event(enable_timing=True)
                _ev_s0.record()
            k_flat()
            c_flat()

            gn_k = torch.linalg.vector_norm(k_flat.flat)
            gn_c = torch.linalg.vector_norm(c_flat.flat)
            step_ok, grad_status = should_step_gradients(
                gn_k,
                gn_c,
                skip_grad_norm_k=args.skip_grad_norm_k,
                skip_grad_norm_c=args.skip_grad_norm_c,
                ddp=ddp,
            )

            if step_ok:
                consec_skips = 0
                clip_k_ring[clip_k_n % 256] = gn_k.float()
                clip_k_n += 1
                thr_k = 3.0 * clip_k_ring[: min(clip_k_n, 256)].median()
                k_flat.flat.mul_(torch.clamp(thr_k / (gn_k + 1e-6), max=1.0))

                clip_c_ring[clip_c_n % 256] = gn_c.float()
                clip_c_n += 1
                thr_c = 3.0 * clip_c_ring[: min(clip_c_n, 256)].median()
                c_flat.flat.mul_(torch.clamp(thr_c / (gn_c + 1e-6), max=1.0))

                optimizer.step()
                cur_lr_k = optimizer.param_groups[0]["lr"]
                with torch.no_grad():
                    if decay_params:
                        torch._foreach_mul_([param for _, param in decay_params], 1.0 - cur_lr_k * 0.1)
                    if args.wd_k_other > 0.0:
                        wd_factor = 1.0 - cur_lr_k * float(args.wd_k_other)
                        if wd_k_zero_params:
                            torch._foreach_mul_(wd_k_zero_params, wd_factor)
                        if wd_k_norm_one_params:
                            torch._foreach_mul_(wd_k_norm_one_params, wd_factor)
                            torch._foreach_add_(wd_k_norm_one_params, 1.0 - wd_factor)
                ema.update(network)
            else:
                consec_skips += 1
                k_flat.zero()
                c_flat.zero()
                if rank == 0:
                    if grad_status == "skip_exploding":
                        print(
                            json.dumps(
                                dict(
                                    stage="SKIP_EXPLODING_GRAD_STEP",
                                    step=step,
                                    consec_skips=consec_skips,
                                    gn_k=float(gn_k),
                                    gn_c=float(gn_c),
                                    skip_grad_norm_k=float(args.skip_grad_norm_k),
                                    skip_grad_norm_c=float(args.skip_grad_norm_c),
                                )
                            ),
                            flush=True,
                        )
                    else:
                        print(
                            json.dumps(
                                dict(
                                    stage="SKIP_NONFINITE_STEP",
                                    step=step,
                                    consec_skips=consec_skips,
                                    gn_k=float(gn_k),
                                    gn_c=float(gn_c),
                                )
                            ),
                            flush=True,
                        )
                consec_skips, recover_count, k_lr_damp, clip_k_n = handle_consecutive_skips_recovery(
                    run, step=step, consec_skips=consec_skips, recover_count=recover_count,
                    k_lr_damp=k_lr_damp, clip_k_n=clip_k_n, clip_c_n=clip_c_n, gn_k=gn_k, gn_c=gn_c,
                )

            last_step = step

            if want_gpu_ev:
                _ev_s1 = torch.cuda.Event(enable_timing=True)
                _ev_s1.record()
                gpu_sync_evs.append((_ev_s0, _ev_s1))
            t_sync_acc += time.monotonic() - _ts0

            run.clip_k_n = clip_k_n
            run.clip_c_n = clip_c_n
            run.consec_skips = consec_skips
            run.recover_count = recover_count
            run.k_lr_damp = k_lr_damp
            win.t_wait_acc = t_wait_acc
            win.t_k_acc = t_k_acc
            win.t_c_acc = t_c_acc
            win.t_mds_acc = t_mds_acc
            win.t_theory_acc = t_theory_acc
            win.t_sync_acc = t_sync_acc
            win.c_rate_win_sum = c_rate_win_sum
            win.c_rate_win_rows = c_rate_win_rows
            win.theory_win_sum = theory_win_sum
            win.theory_win_cnt = theory_win_cnt
            step_metrics = SimpleNamespace(
                step=step, k_nll_sum=k_nll_sum, n_ok_k=n_ok_k, c_nll_sum=c_nll_sum,
                c_tok_sum=c_tok_sum, c_mode_sum=c_mode_sum, c_s_sum=c_s_sum, n_ok_c=n_ok_c,
                mix_rows_total=mix_rows_total, gibuu_stats=gibuu_stats, mds_loss_val=mds_loss_val,
                mds_grad_ratio=mds_grad_ratio, gn_k=gn_k, gn_c=gn_c, want_gpu_ev=want_gpu_ev,
                gpu_k_evs=gpu_k_evs, gpu_c_evs=gpu_c_evs, gpu_th_evs=gpu_th_evs, gpu_sync_evs=gpu_sync_evs,
            )
            stop_now = run_step_logging_eval_and_ckpt(run, win, step_metrics)
            t_wait_acc = win.t_wait_acc
            t_k_acc = win.t_k_acc
            t_c_acc = win.t_c_acc
            t_mds_acc = win.t_mds_acc
            t_theory_acc = win.t_theory_acc
            t_sync_acc = win.t_sync_acc
            c_rate_win_sum = win.c_rate_win_sum
            c_rate_win_rows = win.c_rate_win_rows
            theory_win_sum = win.theory_win_sum
            theory_win_cnt = win.theory_win_cnt
            if stop_now:
                break
        completed_cleanly = True
    finally:
        if gc_was:
            gc.enable()
        pool.shutdown(wait=True, cancel_futures=True)
        if writer is not None:
            writer.close()
        if rank == 0:
            print(json.dumps(dict(stage="DONE", step=last_step, goal=goal_step, elapsed_s=round(time.monotonic() - begin, 1))), flush=True)
        if ddp and completed_cleanly:
            dist.destroy_process_group()


