"""Logging, TensorBoard scalars, periodic EMA validation, and cross-FS-safe checkpointing."""
from __future__ import annotations

import gc
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from .checkpointing import (
    compute_k_weight_norms,
    extract_zmap_vocab_from_registry,
    recover_from_ema_and_reset_optimizer,
)
from .eval_loop import evaluate_validation
from .schedule import _atomic_save, link_or_copy_checkpoint


def run_step_logging_eval_and_ckpt(
    run: SimpleNamespace,
    win: SimpleNamespace,
    step_metrics: SimpleNamespace,
) -> bool:
    """Log training window metrics, run periodic raw/EMA validation + theory diagnostics, and save checkpoints.

    Returns ``True`` when the training loop should stop (goal step reached or budget exhausted).
    """
    args = run.args
    begin = run.begin
    ddp = run.ddp
    rank = run.rank
    world_size = run.world_size
    device = run.device
    registry = run.registry
    ucat = run.ucat
    zmap = run.zmap
    c = run.c
    k = run.k
    k_trainer = run.k_trainer
    context = run.context
    network = run.network
    ema = run.ema
    optimizer = run.optimizer
    sterms = run.sterms
    rate_mgr = run.rate_mgr
    mds = run.mds
    gauge_cache = run.gauge_cache
    theory_mgr = run.theory_mgr
    theory_diag_mgr = run.theory_diag_mgr
    ckpt_path = run.ckpt_path
    contract = run.contract
    clip_k_ring = run.clip_k_ring
    clip_c_ring = run.clip_c_ring
    clip_k_n = run.clip_k_n
    clip_c_n = run.clip_c_n
    consec_skips = run.consec_skips
    recover_count = run.recover_count
    k_lr_damp = run.k_lr_damp
    goal_step = run.goal_step
    writer = run.writer
    val_channels = run.val_channels
    val_cache = run.val_cache

    step = step_metrics.step
    k_nll_sum = step_metrics.k_nll_sum
    n_ok_k = step_metrics.n_ok_k
    c_nll_sum = step_metrics.c_nll_sum
    c_tok_sum = step_metrics.c_tok_sum
    c_mode_sum = step_metrics.c_mode_sum
    c_s_sum = step_metrics.c_s_sum
    n_ok_c = step_metrics.n_ok_c
    mix_rows_total = step_metrics.mix_rows_total
    gibuu_stats = step_metrics.gibuu_stats
    mds_loss_val = step_metrics.mds_loss_val
    mds_grad_ratio = step_metrics.mds_grad_ratio
    gn_k = step_metrics.gn_k
    gn_c = step_metrics.gn_c
    want_gpu_ev = step_metrics.want_gpu_ev
    gpu_k_evs = step_metrics.gpu_k_evs
    gpu_c_evs = step_metrics.gpu_c_evs
    gpu_th_evs = step_metrics.gpu_th_evs
    gpu_sync_evs = step_metrics.gpu_sync_evs

    t_report = win.t_report
    step_report = win.step_report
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

    # Budget check every 25 steps
    stop_now = step >= goal_step
    if args.budget_seconds > 0 and step % 25 == 0:
        due = torch.tensor(int(time.monotonic() - begin >= args.budget_seconds), dtype=torch.int32, device=device)
        if ddp:
            dist.all_reduce(due, op=dist.ReduceOp.MAX)
        if bool(due.item()):
            stop_now = True

    # Periodic logging
    if step == 1 or step % args.log_every == 0 or stop_now:
        now = time.monotonic()
        dt = max(now - t_report, 1e-6)
        n_rep = max(step - step_report, 1)
        s_per_upd = dt / n_rep
        rows_per_s = args.global_batch / s_per_upd
        ms_break = dict(
            wait=round(1000.0 * t_wait_acc / n_rep, 1),
            k=round(1000.0 * t_k_acc / n_rep, 1),
            c=round(1000.0 * t_c_acc / n_rep, 1),
            mds=round(1000.0 * t_mds_acc / n_rep, 1),
            sync=round(1000.0 * t_sync_acc / n_rep, 1),
        )
        if theory_mgr is not None:
            ms_break["theory"] = round(1000.0 * t_theory_acc / n_rep, 1)
        t_wait_acc = t_k_acc = t_c_acc = t_mds_acc = t_theory_acc = t_sync_acc = 0.0
        t_report, step_report = now, step
        win_rate_sum, win_rate_rows = c_rate_win_sum, c_rate_win_rows
        c_rate_win_sum, c_rate_win_rows = 0.0, 0
        win_theory_means = {
            tk: theory_win_sum[tk] / float(theory_win_cnt[tk])
            for tk in sorted(theory_win_sum.keys())
            if theory_win_cnt.get(tk, 0) > 0
        }
        theory_win_sum.clear()
        theory_win_cnt.clear()

        if rank == 0:
            gpu_ms_break = None
            if want_gpu_ev and gpu_sync_evs:
                gpu_sync_evs[-1][1].synchronize()
                gpu_ms_break = dict(
                    k=round(sum(a.elapsed_time(b) for a, b in gpu_k_evs), 1),
                    c=round(sum(a.elapsed_time(b) for a, b in gpu_c_evs), 1),
                    sync=round(sum(a.elapsed_time(b) for a, b in gpu_sync_evs), 1),
                )
                if theory_mgr is not None and gpu_th_evs:
                    gpu_ms_break["theory"] = round(sum(a.elapsed_time(b) for a, b in gpu_th_evs), 1)
            k_mean = k_nll_sum / max(n_ok_k, 1)
            c_mean = c_nll_sum / max(n_ok_c, 1)
            ct_mean = c_tok_sum / max(n_ok_c, 1)
            cm_mean = c_mode_sum / max(n_ok_c, 1)
            cs_mean = c_s_sum / max(n_ok_c, 1)
            cr_mean = (win_rate_sum / win_rate_rows) if win_rate_rows > 0 else 0.0
            mds_st = mds.stats()
            lp_mean = float(np.mean(gibuu_stats["log_pcc"])) if gibuu_stats["log_pcc"] else None
            lpr_mean = float(np.mean(gibuu_stats["log_pcc_ref"])) if gibuu_stats["log_pcc_ref"] else None
            k_norms = compute_k_weight_norms(k)
            rec = dict(
                step=step,
                K=round(k_mean, 4),
                C_list=round(c_mean, 4),
                C_tok=round(ct_mean, 4),
                C_mode=round(cm_mean, 4),
                C_s=round(cs_mean, 4),
                C_rate=round(cr_mean, 5) if (rate_mgr is not None and win_rate_rows > 0) else None,
                rate_rows=win_rate_rows,
                gn_k=round(float(gn_k.item()), 3),
                gn_c=round(float(gn_c.item()), 3),
                lr_k=round(optimizer.param_groups[0]["lr"], 6),
                k_norms=k_norms,
                consec_skips=consec_skips,
                recover_count=recover_count,
                k_lr_damp=round(k_lr_damp, 6),
                s_per_upd=round(s_per_upd, 4),
                rows_per_s=round(rows_per_s, 1),
                ms=ms_break,
                mix_rows=mix_rows_total,
                mds_loss=round(mds_loss_val, 5),
                mds_D_mean=mds_st["D_mean"],
                mds_D_max=mds_st["D_max"],
                mds_cc_D_mean=mds_st.get("cc_D_mean"),
                mds_cc_pairs=mds_st.get("cc_known_pairs", 0),
                mds_grad_ratio=round(mds_grad_ratio, 4) if mds_grad_ratio is not None else None,
                gibuu_sel=gibuu_stats["sel_rows"],
                gibuu_cert=gibuu_stats["sel_cert"],
                gibuu_fail=gibuu_stats["pcc_fail"],
                gibuu_pruned_max=round(gibuu_stats["pruned_max"], 6),
                gibuu_log_pcc=round(lp_mean, 4) if lp_mean is not None else None,
                gibuu_log_pcc_ref=round(lpr_mean, 4) if lpr_mean is not None else None,
                elapsed_s=round(now - begin, 1),
            )
            if win_theory_means:
                rec["theory"] = {tk: round(tv, 5) for tk, tv in win_theory_means.items()}
            if gpu_ms_break is not None:
                rec["gpu_ms"] = gpu_ms_break
            if device.type == "cuda":
                rec["vram_gib"] = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                rec["vram_res_gib"] = round(torch.cuda.max_memory_reserved(device) / (1024**3), 2)
            print(json.dumps(rec), flush=True)
            if writer is not None:
                writer.add_scalar("train/K", k_mean, step)
                writer.add_scalar("train/C_list", c_mean, step)
                writer.add_scalar("train/C_tok", ct_mean, step)
                writer.add_scalar("train/C_mode", cm_mean, step)
                writer.add_scalar("train/C_s", cs_mean, step)
                if rate_mgr is not None and win_rate_rows > 0:
                    writer.add_scalar("train/C_rate", cr_mean, step)
                writer.add_scalar("train/total_nll", k_mean + c_mean, step)
                writer.add_scalar("train/total_nll_with_s", k_mean + c_mean + cs_mean, step)
                writer.add_scalar("train/grad_norm_K", float(gn_k.item()), step)
                writer.add_scalar("train/grad_norm_C", float(gn_c.item()), step)
                writer.add_scalar("train/lr_K", optimizer.param_groups[0]["lr"], step)
                writer.add_scalar("speed/s_per_update", s_per_upd, step)
                writer.add_scalar("speed/rows_per_s", rows_per_s, step)
                writer.add_scalar("mds/loss", mds_loss_val, step)
                if mds_st["D_mean"] is not None:
                    writer.add_scalar("mds/D_mean", mds_st["D_mean"], step)
                    writer.add_scalar("mds/D_max", mds_st["D_max"], step)
                if mds_st.get("cc_D_mean") is not None:
                    writer.add_scalar("mds/cc_D_mean", mds_st["cc_D_mean"], step)
                    writer.add_scalar("mds/cc_known_pairs", mds_st.get("cc_known_pairs", 0), step)
                if mds_grad_ratio is not None:
                    writer.add_scalar("mds/grad_ratio", mds_grad_ratio, step)
                if gibuu_stats["sel_rows"] > 0:
                    writer.add_scalar("gibuu/cert_frac", gibuu_stats["sel_cert"] / gibuu_stats["sel_rows"], step)
                    writer.add_scalar("gibuu/pruned_max", gibuu_stats["pruned_max"], step)
                    writer.add_scalar("gibuu/pcc_fail", gibuu_stats["pcc_fail"], step)
                if lp_mean is not None:
                    writer.add_scalar("gibuu/P_cc", math.exp(lp_mean), step)
                if lpr_mean is not None:
                    writer.add_scalar("gibuu/P_cc_ref", math.exp(lpr_mean), step)
                for tk, tv in win_theory_means.items():
                    if math.isfinite(tv):
                        writer.add_scalar(f"train/theory_{tk}", tv, step)
                writer.add_scalar("diag/k_phi_max", k_norms["k_phi_max"], step)
                writer.add_scalar("diag/k_psi_max", k_norms["k_psi_max"], step)
                writer.add_scalar("diag/k_enc_norm2_max", k_norms["k_enc_norm2_max"], step)
                writer.add_scalar("diag/k_max_param", k_norms["k_max_param"], step)
                writer.add_scalar("diag/consec_skips", consec_skips, step)
                writer.add_scalar("diag/recover_count", recover_count, step)
                writer.add_scalar("diag/k_lr_damp", k_lr_damp, step)
                writer.flush()

    # Periodic validation + GC + checkpointing
    do_val = (step % args.validate_every == 0) or stop_now
    do_ckpt = (step % args.checkpoint_every == 0) or stop_now
    if do_val or do_ckpt:
        gc.collect()
    if do_val:
        network.eval()
        val_raw = evaluate_validation(
            args.data_dir,
            registry,
            c,
            k,
            context,
            zmap,
            k_trainer,
            ucat,
            device,
            val_channels=val_channels,
            rate_mgr=rate_mgr,
            sterms=sterms,
            gauge_cache=gauge_cache,
            step=step,
            pcc_warmup=args.pcc_warmup,
            ddp=ddp,
            rank=rank,
            world_size=world_size,
            slot_cap=int(args.slot_cap),
            val_cache=val_cache,
        )
        backup = ema.swap_into(network)
        val_ema = evaluate_validation(
            args.data_dir,
            registry,
            c,
            k,
            context,
            zmap,
            k_trainer,
            ucat,
            device,
            val_channels=val_channels,
            rate_mgr=rate_mgr,
            sterms=sterms,
            gauge_cache=gauge_cache,
            step=step,
            pcc_warmup=args.pcc_warmup,
            ddp=ddp,
            rank=rank,
            world_size=world_size,
            slot_cap=int(args.slot_cap),
            val_cache=val_cache,
        )
        val_theory_ema: dict[str, float] = {}
        if theory_diag_mgr is not None and rank == 0:
            val_theory_ema = theory_diag_mgr.evaluate_validation_diagnostics(
                network=network, k_trainer=k_trainer, ucat=ucat, device=device, step=step
            )
        ema.restore_from(network, backup)
        network.train()
        if rank == 0:
            val_payload = dict(stage="VAL", step=step, raw=val_raw, ema=val_ema)
            if val_theory_ema:
                val_payload["ema_theory"] = {tk: round(tv, 5) for tk, tv in val_theory_ema.items() if math.isfinite(tv)}
            print(json.dumps(val_payload), flush=True)
            if writer is not None:
                for arm, vr in (("val_raw", val_raw), ("val_ema", val_ema)):
                    sm = vr.get("summary") or {}
                    for sk in (
                        "total_nll",
                        "total_nll_with_s",
                        "all_rows_total_nll",
                        "K",
                        "C_list",
                        "C_tok",
                        "C_mode",
                        "C_s",
                        "C_rate",
                        "K_lt8",
                        "K_8_10",
                        "K_ge10",
                        "C_list_lt8",
                        "C_list_8_10",
                        "C_list_ge10",
                        "ok_k_frac_ge10",
                    ):
                        if sk in sm and math.isfinite(sm[sk]):
                            writer.add_scalar(f"{arm}/{sk}", sm[sk], step)
                    for ch_name, met in vr["by_channel"].items():
                        writer.add_scalar(f"{arm}/{ch_name}/K", met["K"], step)
                        writer.add_scalar(f"{arm}/{ch_name}/C_list", met["C_list"], step)
                        if "C_rate" in met and math.isfinite(met["C_rate"]):
                            writer.add_scalar(f"{arm}/{ch_name}/C_rate", met["C_rate"], step)
                        if "total_nll" in met and math.isfinite(met["total_nll"]):
                            writer.add_scalar(f"{arm}/{ch_name}/total_nll", met["total_nll"], step)
                        for sname in ("lt8", "8_10", "ge10"):
                            for key in (f"K_{sname}", f"C_list_{sname}", f"ok_k_frac_{sname}"):
                                if key in met and math.isfinite(float(met[key])):
                                    writer.add_scalar(f"{arm}/{ch_name}/{key}", float(met[key]), step)
                    for g_name, met in vr["by_generator"].items():
                        safe_g = g_name.replace("/", "_")
                        if met["K"] is not None:
                            writer.add_scalar(f"{arm}_gen/{safe_g}/K", met["K"], step)
                        if met["C_list"] is not None:
                            writer.add_scalar(f"{arm}_gen/{safe_g}/C_list", met["C_list"], step)
                        if met["K"] is not None and met["C_list"] is not None:
                            writer.add_scalar(f"{arm}_gen/{safe_g}/total_nll", met["K"] + met["C_list"], step)
                for tk, tv in val_theory_ema.items():
                    if math.isfinite(tv):
                        writer.add_scalar(f"val_ema/theory_{tk}", tv, step)
                writer.flush()
    if do_val and ddp:
        dist.barrier()

    if do_ckpt and rank == 0:
        state = dict(
            contract=contract,
            step=step,
            model=network.state_dict(),
            optimizer=optimizer.state_dict(),
            ema=ema.state_dict(),
            mds=mds.state_dict(),
            zmap_vocab=getattr(zmap, "vocab", None) or extract_zmap_vocab_from_registry(registry),
            clip_k_ring=clip_k_ring.cpu(),
            clip_c_ring=clip_c_ring.cpu(),
            clip_k_n=clip_k_n,
            clip_c_n=clip_c_n,
            recover_count=recover_count,
            k_lr_damp=k_lr_damp,
        )
        _atomic_save(ckpt_path, state)
        pinned = args.run_dir / "checkpoints" / f"step_{step:07d}.pt"
        pinned.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy_checkpoint(ckpt_path, pinned)
        print(json.dumps(dict(stage="CHECKPOINT", step=step, path=str(pinned), stop=stop_now)), flush=True)
    if do_ckpt and ddp:
        dist.barrier()

    win.t_report = t_report
    win.step_report = step_report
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
    return stop_now


def handle_consecutive_skips_recovery(
    run: SimpleNamespace,
    *,
    step: int,
    consec_skips: int,
    recover_count: int,
    k_lr_damp: float,
    clip_k_n: int,
    clip_c_n: int,
    gn_k: torch.Tensor,
    gn_c: torch.Tensor,
) -> tuple[int, int, float, int]:
    """Handle consecutive skipped gradient steps: EMA auto-recovery or diagnostic abort checkpoint."""
    args = run.args
    if args.recover_after_skips <= 0 or consec_skips < int(args.recover_after_skips):
        return consec_skips, recover_count, k_lr_damp, clip_k_n
    recover_count += 1
    if args.max_recovers > 0 and recover_count > int(args.max_recovers):
        abort_ckpt = args.run_dir / "checkpoints" / f"abort_step_{step:07d}.pt"
        if run.rank == 0:
            abort_state = dict(
                contract=run.contract,
                step=step,
                model=run.network.state_dict(),
                optimizer=run.optimizer.state_dict(),
                ema=run.ema.state_dict(),
                mds=run.mds.state_dict(),
                zmap_vocab=getattr(run.zmap, "vocab", None) or extract_zmap_vocab_from_registry(run.registry),
                clip_k_ring=run.clip_k_ring.cpu(),
                clip_c_ring=run.clip_c_ring.cpu(),
                clip_k_n=clip_k_n,
                clip_c_n=clip_c_n,
                recover_count=recover_count,
                k_lr_damp=k_lr_damp,
                abort_reason="consec_skips_exhausted",
            )
            _atomic_save(abort_ckpt, abort_state)
            print(
                json.dumps(
                    dict(
                        stage="ABORT_CONSEC_SKIPS_EXHAUSTED",
                        step=step,
                        consec_skips=consec_skips,
                        recover_count=recover_count,
                        max_recovers=int(args.max_recovers),
                        k_lr_damp=round(k_lr_damp, 6),
                        gn_k=float(gn_k),
                        gn_c=float(gn_c),
                        abort_ckpt=str(abort_ckpt),
                        k_norms=compute_k_weight_norms(run.k),
                    )
                ),
                flush=True,
            )
            if run.writer is not None:
                run.writer.flush()
        if run.ddp:
            dist.barrier()
        raise RuntimeError(
            f"Aborted at step {step}: consec_skips={consec_skips} exhausted max_recovers={args.max_recovers} "
            f"(diagnostic checkpoint saved to {abort_ckpt})"
        )
    cleared_k_opt = recover_from_ema_and_reset_optimizer(run.network, run.ema, run.optimizer, k_group_idx=0, ddp=run.ddp)
    k_lr_damp *= float(args.recover_lr_damp)
    run.clip_k_ring.zero_()
    clip_k_n = 0
    consec_skips = 0
    if run.rank == 0:
        print(
            json.dumps(
                dict(
                    stage="AUTO_RECOVER_EMA_TO_RAW",
                    step=step,
                    recover_count=recover_count,
                    max_recovers=int(args.max_recovers),
                    k_lr_damp=round(k_lr_damp, 6),
                    cleared_k_opt_states=cleared_k_opt,
                    gn_k=float(gn_k),
                    gn_c=float(gn_c),
                    k_norms=compute_k_weight_norms(run.k),
                )
            ),
            flush=True,
        )
    return consec_skips, recover_count, k_lr_damp, clip_k_n
