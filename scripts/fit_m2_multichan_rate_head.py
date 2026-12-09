#!/usr/bin/env python3
"""Fit native C.rate_head (RateHeadM2, K=5) onto a frozen m2_multichan base checkpoint
across all 18 physical channels of data_allgen_159M, strictly preserving bitwise equality
for every non-rate_head parameter/buffer and strictly masking normalized (has_abs_rate=False)
worlds to exact 0.0 supervision weight.

Default output (non-destructive):
  step_0100000_rate.pt  (alongside original step_0100000.pt)
  m2_159M_step100k_rate_head_fit.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
_PKG_PARENT = str(REPO_ROOT / "nutmeg")
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from nutmeg.m2.builder import _GEV2_TO_1E38, _attach_grid_abs_rate_targets  # noqa: E402
from nutmeg.m2.channels import (  # noqa: E402
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    TARGET_INFO,
    build_unified_open_catalog,
)
from nutmeg.m2.composition import (  # noqa: E402
    RateHeadM2,
    _huber_mse,
    load_multichan_network_state_dict,
    make_multichan_composition,
)
from nutmeg.m2.kinematics import (  # noqa: E402
    build_multichan_context,
    build_multichan_k,
)
from nutmeg.m2.option3_fast import _make_energy_grid_init, fast_p_cc_nograd  # noqa: E402
from nutmeg.m2.qmax import resolve_qmax  # noqa: E402
from nutmeg.m2.trainer import (  # noqa: E402
    ParameterEMA,
    _atomic_save,
    _upgrade_optimizer_state_for_rate_head,
    build_zmap_from_registry,
)


# --------------------------------------------------------------------------- H5v2 Flat-Bank Rate Extraction
def _read_h5_weight_sums_and_hist(
    args: tuple[str, np.ndarray, float, float],
) -> tuple[float, float, np.ndarray, int]:
    fpath, hist_edges, e_lo, e_hi = args
    with h5py.File(fpath, "r") as h:
        e = np.asarray(h["train"]["initial_p4"][:, 0, 0], dtype=np.float64)
        if "rate" in h["train"] and "rate_event_weight" in h["train"]["rate"]:
            w = np.asarray(h["train"]["rate"]["rate_event_weight"][:], dtype=np.float64)
        elif "metadata" in h["train"] and "wght" in h["train"]["metadata"]:
            w = np.asarray(h["train"]["metadata"]["wght"][:], dtype=np.float64)
        else:
            w = np.ones_like(e, dtype=np.float64)
        w_all = float(np.sum(w))
        m_in = (e >= e_lo) & (e < e_hi)
        w_in = float(np.sum(w[m_in]))
        w_hist = np.histogram(e, bins=hist_edges, weights=w)[0]
        return w_all, w_in, w_hist, int(e.size)


def extract_stock_world_rate_from_h5(
    src_glob: str,
    target_pdg: int,
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    max_shards: int = 45,
    max_workers: int = 16,
    diag_bin_width: float = 0.20,
) -> dict[str, Any]:
    """Extract exact absolute integral I_tot = int_{e_lo}^{e_hi} sigma(E) dE (10^-38 cm^2 GeV / target)
    and a diagnostic binned sigma(E) curve from a continuous stock/weighted H5v2 bank."""
    files = sorted(glob.glob(src_glob))
    if not files:
        raise FileNotFoundError(f"No H5v2 shards matched {src_glob}")
    if len(files) > max_shards:
        idx = np.linspace(0, len(files) - 1, max_shards, dtype=int)
        scan_files = [files[i] for i in idx]
    else:
        scan_files = files

    with h5py.File(scan_files[0], "r") as h:
        if "rate" in h and "normalization" in h["rate"] and "integral_target" in h["rate"]["normalization"]:
            int_target_gev2 = float(h["rate"]["normalization"]["integral_target"][0])
            source_kind = "h5_rate_integral_target"
        elif "source_files" in h and "sigma_kept_cm2_per_nucleon" in h["source_files"]:
            sk = np.asarray(h["source_files"]["sigma_kept_cm2_per_nucleon"][:], dtype=np.float64)
            sk = sk[np.isfinite(sk) & (sk > 0.0)]
            if sk.size == 0:
                raise RuntimeError(f"No positive sigma_kept_cm2_per_nucleon in {scan_files[0]}")
            sig_1e38_mean = float(np.mean(sk)) * (float(TARGET_INFO[target_pdg].A) / 1.0e-38)
            return dict(
                rate_total_1e38=sig_1e38_mean * (e_hi - e_lo),
                log_rate_total_1e38=math.log(max(sig_1e38_mean * (e_hi - e_lo), 1e-300)),
                source_kind="h5_sigma_kept_cm2_per_nucleon",
                n_files_total=len(files),
                n_files_scanned=1,
                diag_e_mid=None,
                diag_sig_1e38=None,
            )
        else:
            raise RuntimeError(f"Stock/weighted H5v2 bank {scan_files[0]} lacks /rate/normalization/integral_target")

    n_bins = int(round((e_hi - e_lo) / diag_bin_width))
    edges = np.linspace(e_lo, e_hi, n_bins + 1, dtype=np.float64)
    w_all_tot = 0.0
    w_in_tot = 0.0
    w_hist_tot = np.zeros(n_bins, dtype=np.float64)
    n_rows_tot = 0

    tasks = [(f, edges, e_lo, e_hi) for f in scan_files]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(scan_files))) as ex:
        for wa, wi, wh, nr in ex.map(_read_h5_weight_sums_and_hist, tasks):
            w_all_tot += wa
            w_in_tot += wi
            w_hist_tot += wh
            n_rows_tot += nr

    if w_all_tot <= 0.0 or w_in_tot <= 0.0:
        raise RuntimeError(f"Non-positive weights in {src_glob}: w_all={w_all_tot}, w_in={w_in_tot}")

    frac_in = w_in_tot / w_all_tot
    rate_total_1e38 = int_target_gev2 * _GEV2_TO_1E38 * frac_in
    de = np.diff(edges)
    diag_e_mid = 0.5 * (edges[:-1] + edges[1:])
    diag_sig_1e38 = (w_hist_tot / w_all_tot) * (int_target_gev2 / de) * _GEV2_TO_1E38
    return dict(
        rate_total_1e38=float(rate_total_1e38),
        log_rate_total_1e38=float(math.log(max(rate_total_1e38, 1e-300))),
        frac_02_90=float(frac_in),
        integral_target_gev2=float(int_target_gev2),
        source_kind=source_kind,
        n_files_total=len(files),
        n_files_scanned=len(scan_files),
        n_rows_scanned=int(n_rows_tot),
        diag_e_mid=diag_e_mid,
        diag_sig_1e38=diag_sig_1e38,
    )


# --------------------------------------------------------------------------- World Inventory & Contract Resolution
def collect_18ch_rate_targets(
    registry: dict[str, Any],
    plan: dict[str, Any] | None,
    *,
    max_shards: int = 45,
    max_workers: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition all worlds in worlds.json into strictly supervised has_abs_rate=True targets
    and strictly masked has_abs_rate=False normalized/non-rate-informative worlds."""
    plan_by_tag: dict[str, dict[str, Any]] = {}
    if plan is not None:
        for pw in plan.get("worlds", []):
            plan_by_tag[str(pw["tag"])] = pw

    supervised: list[dict[str, Any]] = []
    masked: list[dict[str, Any]] = []

    for wi, w in enumerate(registry["worlds"]):
        tag = str(w["tag"])
        ch = str(w["channel"])
        tgt = int(w["target"])
        st = w.get("s_term") or {}
        mode = str(st.get("mode", w.get("s_mode", "off")))
        held_out = bool(w.get("held_out", False))
        dial_world = bool(w.get("dial_world", False))
        norm_only = bool(w.get("normalized_only", False)) or bool(st.get("normalized_only", False))
        explicit_flag = w.get("has_abs_rate", st.get("has_abs_rate", None))
        label = f"{w['name']} / {w['release']} / {w['tune']}"

        # Hard normalized-data exclusion contract
        if held_out or dial_world or norm_only or explicit_flag is False or mode not in ("grid", "grid_cc", "stock", "weighted"):
            reason = (
                "held_out"
                if held_out
                else "dial_world"
                if dial_world
                else "normalized_only"
                if norm_only
                else "explicit_has_abs_rate_false"
                if explicit_flag is False
                else f"non_rate_s_mode:{mode}"
            )
            masked.append(
                dict(
                    world_idx=wi,
                    tag=tag,
                    channel=ch,
                    label=label,
                    s_mode=mode,
                    has_abs_rate=False,
                    reason=reason,
                )
            )
            continue

        if mode in ("grid", "grid_cc"):
            grid = dict(st.get("grid") or {})
            if "log_sigma_grid_1e38" not in grid and "sigma" in grid:
                _attach_grid_abs_rate_targets(grid, tgt)
            e_arr = np.asarray(grid["E"], dtype=np.float64)
            lsig_arr = np.asarray(grid["log_sigma_grid_1e38"], dtype=np.float64)
            delta_arr = np.asarray(grid.get("Delta", np.ones_like(e_arr)), dtype=np.float64)
            in_bounds = (e_arr >= DEFAULT_E_LO) & (e_arr < DEFAULT_E_HI) & np.isfinite(lsig_arr) & (delta_arr > 0.0)
            e_arr = e_arr[in_bounds]
            lsig_arr = lsig_arr[in_bounds]
            delta_arr = delta_arr[in_bounds]
            if e_arr.size == 0:
                masked.append(
                    dict(
                        world_idx=wi,
                        tag=tag,
                        channel=ch,
                        label=label,
                        s_mode=mode,
                        has_abs_rate=False,
                        reason="empty_grid_in_support",
                    )
                )
                continue
            supervised.append(
                dict(
                    world_idx=wi,
                    tag=tag,
                    channel=ch,
                    target=tgt,
                    label=label,
                    family=str(w["name"]),
                    s_mode=mode,
                    kind=mode,
                    has_abs_rate=True,
                    e_grid=e_arr,
                    delta_grid=delta_arr,
                    log_sigma_grid=lsig_arr,
                    rate_total_est_1e38=float(np.sum(np.exp(lsig_arr) * delta_arr)),
                )
            )
            continue

        # stock / weighted continuous-energy worlds
        rt_val = w.get("rate_total_1e38", st.get("rate_total_1e38", None))
        diag_e_mid = None
        diag_sig_1e38 = None
        extra_meta: dict[str, Any] = {}
        if rt_val is not None and math.isfinite(float(rt_val)) and float(rt_val) > 0.0:
            rt_1e38 = float(rt_val)
            lrt_1e38 = math.log(rt_1e38)
            extra_meta["source_kind"] = "worlds_json_stamped"
        else:
            pw = plan_by_tag.get(tag)
            src_glob = (pw.get("source") or {}).get("glob") if pw is not None else None
            if not src_glob:
                masked.append(
                    dict(
                        world_idx=wi,
                        tag=tag,
                        channel=ch,
                        label=label,
                        s_mode=mode,
                        has_abs_rate=False,
                        reason="missing_rate_total_and_h5_glob",
                    )
                )
                continue
            info = extract_stock_world_rate_from_h5(
                str(src_glob),
                tgt,
                e_lo=DEFAULT_E_LO,
                e_hi=DEFAULT_E_HI,
                max_shards=max_shards,
                max_workers=max_workers,
            )
            rt_1e38 = float(info["rate_total_1e38"])
            lrt_1e38 = float(info["log_rate_total_1e38"])
            diag_e_mid = info.get("diag_e_mid")
            diag_sig_1e38 = info.get("diag_sig_1e38")
            extra_meta = {k: v for k, v in info.items() if k not in ("diag_e_mid", "diag_sig_1e38")}

        supervised.append(
            dict(
                world_idx=wi,
                tag=tag,
                channel=ch,
                target=tgt,
                label=label,
                family=str(w["name"]),
                s_mode=mode,
                kind="integral",
                has_abs_rate=True,
                rate_total_1e38=rt_1e38,
                log_rate_total_1e38=lrt_1e38,
                diag_e_mid=diag_e_mid,
                diag_sig_1e38=diag_sig_1e38,
                meta=extra_meta,
            )
        )

    return supervised, masked


# --------------------------------------------------------------------------- Precomputation & Fitting
@torch.no_grad()
def precompute_frozen_cache(
    c: nn.Module,
    zmap: nn.Module,
    supervised: list[dict[str, Any]],
    registry: dict[str, Any],
    device: torch.device,
    *,
    n_quad: int = 64,
    pcc_beam: int = 128,
    pcc_prune: float = 1e-8,
    pcc_tol: float = 1e-3,
    interp_alphas: tuple[float, ...] = (0.25, 0.50, 0.75),
    tag_name: str = "ema",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Precompute exact frozen h1, log(2 M_T p_C(s(E))), certified GiBUU log P_C(CC|E),
    and same-channel convex z'-interpolation triples once per weight set (EMA or raw)."""
    gx, gw = np.polynomial.legendre.leggauss(int(n_quad))
    e_q_np = 0.5 * (DEFAULT_E_HI - DEFAULT_E_LO) * gx + 0.5 * (DEFAULT_E_HI + DEFAULT_E_LO)
    w_q_np = 0.5 * (DEFAULT_E_HI - DEFAULT_E_LO) * gw
    e_quad = torch.as_tensor(e_q_np, dtype=torch.float64, device=device)
    log_w_quad = torch.as_tensor(np.log(w_q_np), dtype=torch.float64, device=device)

    cached_items: list[dict[str, Any]] = []
    pcc_stats: dict[str, Any] = {}

    # Save and temporarily zero rate_head so _log_sigma_from_h1 returns pure log(2 M_T p_C(s(E)))!
    rh: RateHeadM2 = c.rate_head
    rh.reset_zero_offset_init()

    by_channel_indices: dict[str, list[int]] = {}
    for item_idx, sp in enumerate(supervised):
        ch = sp["channel"]
        wi = int(sp["world_idx"])
        h1 = c.prefix_h1(ch, wi).detach()  # [1, d]
        entry: dict[str, Any] = dict(
            spec=sp,
            channel=ch,
            world_idx=wi,
            h1=h1,
            kind=sp["kind"],
        )

        if sp["kind"] in ("grid", "grid_cc"):
            e_g = torch.as_tensor(sp["e_grid"], dtype=torch.float64, device=device)
            del_g = torch.as_tensor(sp["delta_grid"], dtype=torch.float64, device=device)
            lsig_g = torch.as_tensor(sp["log_sigma_grid"], dtype=torch.float64, device=device)
            base_log_2mt_ps, _ = c._log_sigma_from_h1(ch, h1, e_g[None, :], detach_s_head=True)
            base_1d = base_log_2mt_ps[0].detach()

            if sp["kind"] == "grid_cc":
                with c.reaction(ch):
                    init_cc = _make_energy_grid_init(c, ch, wi, e_g, device)
                    res = fast_p_cc_nograd(c, init_cc, prune=pcc_prune, beam=pcc_beam)
                    logp = res["logP"].double()
                    bnd = res["bound"].double()
                    rel_bnd = bnd / logp.exp().clamp_min(1e-300)
                    cert = torch.isfinite(logp) & (rel_bnd <= pcc_tol)
                    if not bool(cert.all()):
                        # Retry uncertified knots with tighter beam/prune
                        bad_idx = (~cert).nonzero().flatten()
                        init_retry = _make_energy_grid_init(c, ch, wi, e_g[bad_idx], device)
                        res2 = fast_p_cc_nograd(c, init_retry, prune=pcc_prune * 0.1, beam=pcc_beam * 2)
                        logp2 = res2["logP"].double()
                        bnd2 = res2["bound"].double()
                        rel2 = bnd2 / logp2.exp().clamp_min(1e-300)
                        cert2 = torch.isfinite(logp2) & (rel2 <= pcc_tol)
                        logp[bad_idx] = torch.where(cert2, logp2, logp[bad_idx])
                        rel_bnd[bad_idx] = torch.where(cert2, rel2, rel_bnd[bad_idx])
                        cert[bad_idx] = cert2

                n_tot = int(e_g.numel())
                n_cert = int(cert.sum().item())
                if n_cert == 0:
                    raise RuntimeError(f"[{tag_name}] Zero certified P_CC knots for {sp['tag']} ({ch})")
                max_rb = float(rel_bnd[cert].max().item())
                pcc_stats[sp["tag"]] = dict(
                    channel=ch,
                    n_total=n_tot,
                    n_certified=n_cert,
                    max_rel_bound=max_rb,
                    p_cc_min=float(logp[cert].exp().min().item()),
                    p_cc_max=float(logp[cert].exp().max().item()),
                )
                e_g = e_g[cert]
                del_g = del_g[cert]
                lsig_g = lsig_g[cert]
                base_1d = base_1d[cert]
                lpc_cert = logp[cert].detach()
                # Target for log_sigma_tot(E) is log_sigma_cc(E) - log P_C(CC | E)
                target_log_sig_tot = (lsig_g - lpc_cert).detach()
                entry["log_pcc"] = lpc_cert
                entry["target_log_sigma_tot"] = target_log_sig_tot
                entry["target_log_sigma_cc"] = lsig_g
            else:
                entry["target_log_sigma_tot"] = lsig_g

            entry["e_grid"] = e_g
            entry["delta_grid"] = del_g.detach()
            entry["weights"] = (del_g / del_g.sum().clamp_min(1e-300)).detach()
            entry["base_log_2mt_ps"] = base_1d
            entry["b_perp"] = rh.eval_b_perp(e_g).detach()
        else:
            base_q, _ = c._log_sigma_from_h1(ch, h1, e_quad[None, :], detach_s_head=True)
            entry["e_quad"] = e_quad
            entry["log_w_quad"] = log_w_quad
            entry["base_log_2mt_ps_quad"] = base_q[0].detach()
            entry["b_perp_quad"] = rh.eval_b_perp(e_quad).detach()
            entry["log_rate_total"] = torch.tensor(float(sp["log_rate_total_1e38"]), dtype=torch.float64, device=device)

            if sp.get("diag_e_mid") is not None and sp.get("diag_sig_1e38") is not None:
                e_diag = torch.as_tensor(sp["diag_e_mid"], dtype=torch.float64, device=device)
                base_diag, _ = c._log_sigma_from_h1(ch, h1, e_diag[None, :], detach_s_head=True)
                entry["diag_e_mid"] = e_diag
                entry["diag_base_log_2mt_ps"] = base_diag[0].detach()
                entry["diag_sig_1e38"] = np.asarray(sp["diag_sig_1e38"], dtype=np.float64)

        cached_items.append(entry)
        by_channel_indices.setdefault(ch, []).append(item_idx)

    # Precompute same-channel convex z'-interpolation triples for smooth interpolation without dipoles!
    interp_batches: list[dict[str, Any]] = []
    for ch, idx_list in sorted(by_channel_indices.items()):
        # Deduplicate distinct (label) anchors per channel so identical labels aren't paired with themselves
        seen_lbls: dict[str, int] = {}
        uniq_items: list[int] = []
        for ii in idx_list:
            lbl = cached_items[ii]["spec"]["label"]
            if lbl not in seen_lbls:
                seen_lbls[lbl] = ii
                uniq_items.append(ii)
        if len(uniq_items) < 2:
            continue
        w_ids = torch.tensor([cached_items[ii]["world_idx"] for ii in uniq_items], dtype=torch.long, device=device)
        z_anch = zmap.label_z(w_ids)  # [M, zdim]

        h1_a_list: list[torch.Tensor] = []
        h1_b_list: list[torch.Tensor] = []
        z_mix_list: list[torch.Tensor] = []
        alpha_list: list[float] = []
        m_cnt = len(uniq_items)
        for i in range(m_cnt):
            for j in range(i + 1, m_cnt):
                ha = cached_items[uniq_items[i]]["h1"][0]
                hb = cached_items[uniq_items[j]]["h1"][0]
                za = z_anch[i]
                zb = z_anch[j]
                for alpha in interp_alphas:
                    h1_a_list.append(ha)
                    h1_b_list.append(hb)
                    z_mix_list.append((1.0 - alpha) * za + alpha * zb)
                    alpha_list.append(float(alpha))
        if z_mix_list:
            z_mix_t = torch.stack(z_mix_list, dim=0)
            h1_mix_t = c.prefix_h1(ch, z_mix_t).detach()
            interp_batches.append(
                dict(
                    channel=ch,
                    h1_a=torch.stack(h1_a_list, dim=0).detach(),
                    h1_b=torch.stack(h1_b_list, dim=0).detach(),
                    h1_mix=h1_mix_t,
                    alpha=torch.tensor(alpha_list, dtype=torch.float64, device=device),
                )
            )

    # Precompute label-free semi-supervised z'-manifold smoothness structures (ZERO rate labels on has_abs_rate=False!):
    # (1) Empirical-Bayes detached channel-mean prior on unlabeled ZMap embeddings of supervised channels
    #     (prevents dipoles on flux_tilt-only worlds like G18_10b/10c with zero pull on supervised anchors);
    # (2) Wide isotropic z'-ball smoothness (sigma=1.25, local dz=0.40) across all 16 z' dims so large-||h1||
    #     extrapolation (e.g. unsupervised free-nucleon channels like nu14_n) stays strictly bounded below Ar40.
    all_lbl_wids: list[tuple[int, str]] = []
    seen_all_lbls: set[str] = set()
    for wi_r, w_r in enumerate(registry["worlds"]):
        if w_r.get("dial_world") or w_r.get("held_out"):
            continue
        lbl_r = f"{w_r['name']} / {w_r['release']} / {w_r['tune']}"
        if lbl_r not in seen_all_lbls:
            seen_all_lbls.add(lbl_r)
            all_lbl_wids.append((wi_r, lbl_r))

    ch_names = sorted(by_channel_indices.keys())
    sup_lbls_by_ch = {
        ch: {cached_items[ii]["spec"]["label"] for ii in by_channel_indices[ch]} for ch in ch_names
    }
    unlab_h1_l: list[torch.Tensor] = []
    unlab_ch_id_l: list[int] = []
    for ci, ch in enumerate(ch_names):
        for wi_r, lbl_r in all_lbl_wids:
            if lbl_r not in sup_lbls_by_ch[ch]:
                unlab_h1_l.append(c.prefix_h1(ch, wi_r)[0].detach())
                unlab_ch_id_l.append(ci)

    ch_sup_idx_lists = [torch.tensor(by_channel_indices[ch], dtype=torch.long, device=device) for ch in ch_names]

    rng_z = torch.Generator(device="cpu").manual_seed(20261202)
    sup_wids_t = torch.tensor(sorted({int(it["world_idx"]) for it in cached_items}), dtype=torch.long, device=device)
    z_sup = zmap.label_z(sup_wids_t)
    z_mean = z_sup.mean(dim=0, keepdim=True)
    zdim = int(z_sup.shape[1])

    hl_a_l: list[torch.Tensor] = []
    hl_b_l: list[torch.Tensor] = []
    dl_sq_l: list[torch.Tensor] = []
    for ch in ch_names:
        z_a = z_mean + torch.randn((192, zdim), generator=rng_z).to(device=device, dtype=z_sup.dtype) * 1.25
        z_b = z_mean + torch.randn((192, zdim), generator=rng_z).to(device=device, dtype=z_sup.dtype) * 1.25
        z_b[:96] = z_a[:96] + torch.randn((96, zdim), generator=rng_z).to(device=device, dtype=z_sup.dtype) * 0.40
        hl_a_l.append(c.prefix_h1(ch, z_a).detach())
        hl_b_l.append(c.prefix_h1(ch, z_b).detach())
        dl_sq_l.append((z_b - z_a).double().norm(dim=-1).pow(2).clamp_min(1e-4))

    z_smooth_cache = dict(
        n_unlab_eb_points=len(unlab_h1_l),
        n_iso_z_pairs=int(sum(len(x) for x in dl_sq_l)),
        h_unlab=torch.stack(unlab_h1_l, dim=0) if unlab_h1_l else None,
        unlab_ch_id=torch.tensor(unlab_ch_id_l, dtype=torch.long, device=device) if unlab_ch_id_l else None,
        ch_sup_idx_lists=ch_sup_idx_lists,
        hl_a=torch.cat(hl_a_l, dim=0) if hl_a_l else None,
        hl_b=torch.cat(hl_b_l, dim=0) if hl_b_l else None,
        dl_sq=torch.cat(dl_sq_l, dim=0) if dl_sq_l else None,
    )

    return cached_items, interp_batches, z_smooth_cache, pcc_stats


def fit_rate_head_on_cache(
    rate_head: RateHeadM2,
    cached_items: list[dict[str, Any]],
    interp_batches: list[dict[str, Any]],
    z_smooth_cache: dict[str, Any] | None = None,
    *,
    huber_delta: float = 1.0,
    smooth_weight: float = 1e-3,
    shape_l2_grid: float = 1e-4,
    integral_shape_l2: float = 0.25,
    interp_weight: float = 5e-3,
    unlab_prior_weight: float = 0.20,
    z_lip_weight: float = 0.20,
    weight_decay: float = 5e-5,
    steps: int = 800,
    lr_max: float = 4e-3,
    lr_min: float = 1e-4,
    lbfgs_steps: int = 200,
    tag_name: str = "ema",
) -> dict[str, Any]:
    """Fit frozen-base RateHeadM2 (33,541 params) on precomputed 18-channel targets (vectorized)."""
    for p in rate_head.parameters():
        p.requires_grad_(True)
    rate_head.reset_zero_offset_init()
    rate_head.train()

    # Stack all anchor h1s into one batch [N_sup, d] for fast single-matmul evaluation per step!
    h1_all = torch.cat([it["h1"] for it in cached_items], dim=0)
    dev = h1_all.device
    n_sup = len(cached_items)

    # Initialize unpenalized bias[0] to mean target log-integral so W0/W2 only model deviations (prevents ||h1|| blowup!)
    with torch.no_grad():
        mean_lrt_vals = []
        for it in cached_items:
            if it["kind"] in ("grid", "grid_cc"):
                mean_lrt_vals.append(float((it["target_log_sigma_tot"] - it["base_log_2mt_ps"]).mean().item()))
            else:
                mean_lrt_vals.append(float(it["log_rate_total"].item()))
        init_bias0 = float(np.mean(mean_lrt_vals)) if mean_lrt_vals else 0.0
        rate_head.net[2].bias[0] = init_bias0

    # Vectorize all grid/grid_cc knots into flat GPU tensors (zero Python loop per step!)
    grid_indices = [idx for idx, it in enumerate(cached_items) if it["kind"] in ("grid", "grid_cc")]
    int_indices = [idx for idx, it in enumerate(cached_items) if it["kind"] == "integral"]

    has_grid = len(grid_indices) > 0
    if has_grid:
        g_wid = torch.cat(
            [torch.full((int(cached_items[i]["e_grid"].numel()),), i, dtype=torch.long, device=dev) for i in grid_indices],
            dim=0,
        )
        g_w = torch.cat([cached_items[i]["weights"] for i in grid_indices], dim=0)
        g_base = torch.cat([cached_items[i]["base_log_2mt_ps"] for i in grid_indices], dim=0)
        g_bperp = torch.cat([cached_items[i]["b_perp"] for i in grid_indices], dim=0)
        g_target = torch.cat([cached_items[i]["target_log_sigma_tot"] for i in grid_indices], dim=0)
        g_idx_t = torch.tensor(grid_indices, dtype=torch.long, device=dev)
    else:
        g_wid = g_w = g_base = g_bperp = g_target = g_idx_t = None

    has_int = len(int_indices) > 0
    if has_int:
        i_idx_t = torch.tensor(int_indices, dtype=torch.long, device=dev)
        i_base = torch.stack([cached_items[i]["base_log_2mt_ps_quad"] for i in int_indices], dim=0)  # [N_i, Q]
        i_bperp = torch.stack([cached_items[i]["b_perp_quad"] for i in int_indices], dim=0)  # [N_i, Q, 4]
        i_log_w = torch.stack([cached_items[i]["log_w_quad"] for i in int_indices], dim=0)  # [N_i, Q]
        i_target = torch.stack([cached_items[i]["log_rate_total"] for i in int_indices], dim=0)  # [N_i]
    else:
        i_idx_t = i_base = i_bperp = i_log_w = i_target = None

    # Concatenate all convex-interpolation triples into one tensor [N_int, d]
    has_interp = len(interp_batches) > 0 and interp_weight > 0.0
    if has_interp:
        h1_ia = torch.cat([b["h1_a"] for b in interp_batches], dim=0)
        h1_ib = torch.cat([b["h1_b"] for b in interp_batches], dim=0)
        h1_im = torch.cat([b["h1_mix"] for b in interp_batches], dim=0)
        alpha_i = torch.cat([b["alpha"] for b in interp_batches], dim=0)
    else:
        h1_ia = h1_ib = h1_im = alpha_i = None

    zsc = z_smooth_cache or {}
    h_unlab, unlab_ch_id, ch_sup_idx_lists = zsc.get("h_unlab"), zsc.get("unlab_ch_id"), zsc.get("ch_sup_idx_lists")
    hl_a, hl_b, dl_sq = zsc.get("hl_a"), zsc.get("hl_b"), zsc.get("dl_sq")
    has_unlab_prior = (
        h_unlab is not None
        and unlab_ch_id is not None
        and ch_sup_idx_lists is not None
        and unlab_prior_weight > 0.0
    )
    has_z_lip = hl_a is not None and hl_b is not None and dl_sq is not None and z_lip_weight > 0.0

    def _compute_loss(*, include_wd: bool = True) -> tuple[torch.Tensor, float, float, float]:
        delta_all, theta_all = rate_head(h1_all)
        log_ref = rate_head.log_i_ref.to(dev)
        d_all = log_ref + delta_all
        smooth_all = rate_head.smoothness_penalty(theta_all)

        data_sum = torch.zeros((), dtype=torch.float64, device=dev)
        reg_sum = (smooth_weight * smooth_all).sum()

        if has_grid and g_wid is not None and g_w is not None and g_base is not None and g_bperp is not None and g_target is not None and g_idx_t is not None:
            pred_g = g_base + d_all[g_wid] + (g_bperp * theta_all[g_wid]).sum(dim=-1)
            res_g = pred_g - g_target
            data_sum = data_sum + (g_w * _huber_mse(res_g, huber_delta)).sum()
            reg_sum = reg_sum + shape_l2_grid * theta_all[g_idx_t].pow(2).sum()

        if has_int and i_idx_t is not None and i_base is not None and i_bperp is not None and i_log_w is not None and i_target is not None:
            th_i = theta_all[i_idx_t]
            pred_q = i_base + d_all[i_idx_t, None] + (i_bperp * th_i[:, None, :]).sum(dim=-1)
            log_int_pred = torch.logsumexp(pred_q + i_log_w, dim=-1)
            res_i = log_int_pred - i_target
            data_sum = data_sum + _huber_mse(res_i, huber_delta).sum()
            reg_sum = reg_sum + integral_shape_l2 * th_i.pow(2).sum()

        loss_data = data_sum / float(n_sup)
        loss_reg = reg_sum / float(n_sup)

        loss_interp = torch.zeros((), dtype=torch.float64, device=dev)
        if has_interp and h1_ia is not None and h1_ib is not None and h1_im is not None and alpha_i is not None:
            out_a = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(h1_ia)], dim=-1)
            out_b = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(h1_ib)], dim=-1)
            out_m = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(h1_im)], dim=-1)
            lin_target = (1.0 - alpha_i[:, None]) * out_a + alpha_i[:, None] * out_b
            loss_interp = (out_m - lin_target).pow(2).mean()

        loss_z_smooth = torch.zeros((), dtype=torch.float64, device=dev)
        if has_unlab_prior and h_unlab is not None and unlab_ch_id is not None and ch_sup_idx_lists is not None:
            o_sup_det = torch.cat([delta_all.unsqueeze(-1), theta_all], dim=-1).detach()
            ch_means = torch.stack([o_sup_det[idx_t].mean(dim=0) for idx_t in ch_sup_idx_lists], dim=0)
            du, tu = rate_head(h_unlab)
            o_u = torch.cat([du.unsqueeze(-1), tu], dim=-1)
            loss_z_smooth = loss_z_smooth + unlab_prior_weight * (o_u - ch_means[unlab_ch_id]).pow(2).sum(dim=-1).mean()
        if has_z_lip and hl_a is not None and hl_b is not None and dl_sq is not None:
            ola = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(hl_a)], dim=-1)
            olb = torch.cat([x.unsqueeze(-1) if x.ndim == 1 else x for x in rate_head(hl_b)], dim=-1)
            loss_z_smooth = loss_z_smooth + z_lip_weight * ((ola - olb).pow(2).sum(dim=-1) / dl_sq).mean()

        total = loss_data + loss_reg + interp_weight * loss_interp + loss_z_smooth
        if include_wd and weight_decay > 0.0:
            wd_pen = 0.5 * weight_decay * sum(
                p.double().pow(2).sum() for n, p in rate_head.named_parameters() if not n.endswith(".bias")
            )
            total = total + wd_pen
        return (
            total,
            float(loss_data.detach().item()),
            float(loss_reg.detach().item()),
            float((interp_weight * loss_interp + loss_z_smooth).detach().item()),
        )

    with torch.no_grad():
        init_tot_t, init_data, init_reg, init_int = _compute_loss(include_wd=True)
        init_tot = float(init_tot_t.detach().item())

    # Warm-start AdamW (weight_decay applied explicitly in _compute_loss on weights only, never unpenalized bias!)
    opt = torch.optim.AdamW(rate_head.parameters(), lr=lr_max, weight_decay=0.0)
    for st in range(1, int(steps) + 1):
        lr_now = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * st / max(int(steps), 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)
        tot, _, _, _ = _compute_loss(include_wd=True)
        tot.backward()
        opt.step()

    # High-precision float64 L-BFGS polish (eliminates float32 strong-Wolfe stalls), then cast back to float32!
    if lbfgs_steps > 0:
        orig_param_dtype = rate_head.net[0].weight.dtype
        rate_head.double()
        lbfgs = torch.optim.LBFGS(
            rate_head.parameters(),
            lr=1.0,
            max_iter=int(lbfgs_steps),
            history_size=50,
            tolerance_grad=1e-9,
            tolerance_change=1e-11,
            line_search_fn="strong_wolfe",
        )

        def _closure():
            lbfgs.zero_grad(set_to_none=True)
            tot, _, _, _ = _compute_loss(include_wd=True)
            tot.backward()
            return tot

        lbfgs.step(_closure)
        for p in rate_head.parameters():
            p.data = p.data.to(dtype=orig_param_dtype)

    rate_head.eval()
    for p in rate_head.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        fin_tot_t, fin_data, fin_reg, fin_int = _compute_loss()
        fin_tot = float(fin_tot_t.detach().item())
        delta_all, theta_all = rate_head(h1_all)
        log_ref = rate_head.log_i_ref.to(delta_all.device)

        per_world_metrics: list[dict[str, Any]] = []
        per_channel_rms: dict[str, list[float]] = {}
        per_channel_int_err: dict[str, list[float]] = {}
        grid_rms_all: list[float] = []
        grid_cc_rms_all: list[float] = []
        stock_int_err_all: list[float] = []
        stock_diag_rms_all: list[float] = []

        for idx, it in enumerate(cached_items):
            sp = it["spec"]
            d_i = log_ref + delta_all[idx]
            th_i = theta_all[idx]
            ch = it["channel"]
            rec: dict[str, Any] = dict(
                world_idx=int(it["world_idx"]),
                tag=sp["tag"],
                channel=ch,
                label=sp["label"],
                kind=it["kind"],
                delta_log_i=float(delta_all[idx].item()),
                theta_shape=[float(x) for x in th_i.cpu().tolist()],
                theta_shape_l2=float(th_i.pow(2).sum().sqrt().item()),
            )
            if it["kind"] in ("grid", "grid_cc"):
                pred_lsig = it["base_log_2mt_ps"] + d_i + (it["b_perp"] @ th_i)
                res_log = (pred_lsig - it["target_log_sigma_tot"]).cpu().numpy()
                rel = np.expm1(res_log)
                w_np = it["weights"].cpu().numpy()
                rms_rel = float(np.sqrt(np.sum(w_np * rel * rel)))
                max_rel = float(np.max(np.abs(rel)))
                mean_rel = float(np.sum(w_np * rel))
                # Integral error over the certified knot domain
                d_np = it["delta_grid"].cpu().numpy()
                pred_int = float(np.sum(np.exp(pred_lsig.cpu().numpy()) * d_np))
                true_int = float(np.sum(np.exp(it["target_log_sigma_tot"].cpu().numpy()) * d_np))
                int_rel = (pred_int - true_int) / max(true_int, 1e-300)
                rec.update(
                    n_knots=int(len(res_log)),
                    rms_rel_err=rms_rel,
                    max_abs_rel_err=max_rel,
                    mean_rel_err=mean_rel,
                    integral_rel_err=float(int_rel),
                )
                per_channel_rms.setdefault(ch, []).append(rms_rel)
                per_channel_int_err.setdefault(ch, []).append(abs(int_rel))
                if it["kind"] == "grid":
                    grid_rms_all.append(rms_rel)
                else:
                    grid_cc_rms_all.append(rms_rel)
            else:
                pred_q = it["base_log_2mt_ps_quad"] + d_i + (it["b_perp_quad"] @ th_i)
                log_int_pred = float(torch.logsumexp(pred_q + it["log_w_quad"], dim=0).item())
                log_int_true = float(it["log_rate_total"].item())
                int_rel = float(math.expm1(log_int_pred - log_int_true))
                rec.update(
                    rate_total_true_1e38=float(math.exp(log_int_true)),
                    rate_total_pred_1e38=float(math.exp(log_int_pred)),
                    integral_rel_err=int_rel,
                )
                per_channel_int_err.setdefault(ch, []).append(abs(int_rel))
                stock_int_err_all.append(abs(int_rel))
                if "diag_e_mid" in it and "diag_sig_1e38" in it:
                    b_diag = rate_head.eval_b_perp(it["diag_e_mid"])
                    pred_diag = torch.exp(it["diag_base_log_2mt_ps"] + d_i + (b_diag @ th_i)).cpu().numpy()
                    true_diag = it["diag_sig_1e38"]
                    ok_d = np.isfinite(true_diag) & (true_diag > 0.0)
                    rel_d = (pred_diag[ok_d] - true_diag[ok_d]) / true_diag[ok_d]
                    rms_d = float(np.sqrt(np.mean(rel_d * rel_d)))
                    max_d = float(np.max(np.abs(rel_d)))
                    rec["diag_binned_rms_rel_err"] = rms_d
                    rec["diag_binned_max_abs_rel_err"] = max_d
                    per_channel_rms.setdefault(ch, []).append(rms_d)
                    stock_diag_rms_all.append(rms_d)

            per_world_metrics.append(rec)

    per_channel_summary = {}
    for ch in sorted(per_channel_int_err.keys()):
        rms_list = per_channel_rms.get(ch, [])
        ie_list = per_channel_int_err.get(ch, [])
        per_channel_summary[ch] = dict(
            n_supervised_worlds=len(ie_list),
            mean_rms_rel_err=float(np.mean(rms_list)) if rms_list else None,
            max_rms_rel_err=float(np.max(rms_list)) if rms_list else None,
            max_abs_integral_rel_err=float(np.max(ie_list)) if ie_list else None,
        )

    summary = dict(
        weights_mode=tag_name,
        n_supervised_worlds=n_sup,
        n_interp_triples=int(alpha_i.numel()) if alpha_i is not None else 0,
        loss_init=dict(total=init_tot, data=init_data, reg=init_reg, interp=init_int),
        loss_final=dict(total=fin_tot, data=fin_data, reg=fin_reg, interp=fin_int),
        grid_rms_rel_err=dict(
            n=len(grid_rms_all),
            mean=float(np.mean(grid_rms_all)) if grid_rms_all else None,
            median=float(np.median(grid_rms_all)) if grid_rms_all else None,
            max=float(np.max(grid_rms_all)) if grid_rms_all else None,
        ),
        grid_cc_rms_rel_err=dict(
            n=len(grid_cc_rms_all),
            mean=float(np.mean(grid_cc_rms_all)) if grid_cc_rms_all else None,
            median=float(np.median(grid_cc_rms_all)) if grid_cc_rms_all else None,
            max=float(np.max(grid_cc_rms_all)) if grid_cc_rms_all else None,
        ),
        stock_integral_abs_rel_err=dict(
            n=len(stock_int_err_all),
            max=float(np.max(stock_int_err_all)) if stock_int_err_all else None,
            diag_binned_rms_mean=float(np.mean(stock_diag_rms_all)) if stock_diag_rms_all else None,
            diag_binned_rms_max=float(np.max(stock_diag_rms_all)) if stock_diag_rms_all else None,
        ),
        per_channel=per_channel_summary,
        per_world=per_world_metrics,
    )
    return summary


@torch.no_grad()
def evaluate_ar40_world_rates_diagnostic(
    c: nn.Module,
    world_rates_npz: Path,
    supervised_tags: set[str],
    registry: dict[str, Any],
    device: torch.device,
) -> dict[str, Any] | None:
    """Zero-shot & anchored cross-check of fitted EMA RateHeadM2 on nu14_Ar40 against m2_159M_step100k_world_rates.npz."""
    if not world_rates_npz.is_file():
        return None
    d = np.load(str(world_rates_npz), allow_pickle=True)
    e_mid = np.asarray(d["e_bnb_mid_gev"], dtype=np.float64)
    phi_bnb = np.asarray(d["phi_hat_bnb_02_90"], dtype=np.float64)
    de_bnb = np.asarray(d["de_bnb_02_90_gev"], dtype=np.float64)
    sig_true = np.asarray(d["sigma_tot_bnb_02_90_1e38"], dtype=np.float64)  # [W, 176]
    rep_ids = np.asarray(d["rep_world_ids"], dtype=np.int64)
    labels = [str(x) for x in d["labels"].tolist()]

    # Which base labels had direct has_abs_rate=True supervision on nu14_Ar40?
    sup_ar40_labels = {
        f"{w['name']} / {w['release']} / {w['tune']}"
        for w in registry["worlds"]
        if w["channel"] == "nu14_Ar40" and w["tag"] in supervised_tags
    }

    e_t = torch.as_tensor(e_mid, dtype=torch.float64, device=device)
    rows: list[dict[str, Any]] = []
    for i, (wi, lbl) in enumerate(zip(rep_ids.tolist(), labels)):
        _, sig_pred_t = c.predict_log_sigma_tot("nu14_Ar40", e_t, int(wi))
        sig_pred = sig_pred_t.cpu().numpy()
        tr = sig_true[i]
        rel = (sig_pred - tr) / np.maximum(tr, 1e-300)
        # Flux-weighted BNB total cross-section error on [0.2, 9.0) GeV
        w_bnb = phi_bnb * de_bnb
        bnb_pred = float(np.sum(sig_pred * w_bnb))
        bnb_true = float(np.sum(tr * w_bnb))
        bnb_rel = (bnb_pred - bnb_true) / max(bnb_true, 1e-300)
        # Flux-weighted RMS on [0.2, 5.0) and [0.2, 9.0)
        m_5 = e_mid < 5.0
        w_norm_all = (w_bnb * tr) / max(float(np.sum(w_bnb * tr)), 1e-300)
        w_norm_5 = (w_bnb[m_5] * tr[m_5]) / max(float(np.sum(w_bnb[m_5] * tr[m_5])), 1e-300)
        rows.append(
            dict(
                world_idx=int(wi),
                label=lbl,
                supervised_on_ar40=(lbl in sup_ar40_labels),
                bnb_rate_true_1e38=bnb_true,
                bnb_rate_pred_1e38=bnb_pred,
                bnb_rate_rel_err=float(bnb_rel),
                rate_weighted_rms_02_50=float(np.sqrt(np.sum(w_norm_5 * rel[m_5] ** 2))),
                rate_weighted_rms_02_90=float(np.sqrt(np.sum(w_norm_all * rel**2))),
            )
        )
    return dict(world_rates_npz=str(world_rates_npz), worlds=rows)


# --------------------------------------------------------------------------- Bitwise Equality Verification
def verify_bitwise_preservation(
    orig_ckpt: dict[str, Any],
    new_ckpt: dict[str, Any],
    *,
    stage_label: str,
) -> dict[str, int]:
    """Assert 100% bitwise equality (torch.equal) on EVERY non-rate_head tensor in raw model & EMA shadow."""
    orig_model = orig_ckpt["model"]
    new_model = new_ckpt["model"]
    added_model = sorted(set(new_model.keys()) - set(orig_model.keys()))
    missing_model = sorted(set(orig_model.keys()) - set(new_model.keys()))
    if missing_model:
        raise AssertionError(f"[{stage_label}] Missing original model keys: {missing_model}")
    bad_added_model = [k for k in added_model if not k.startswith("composition.rate_head.")]
    if bad_added_model or len(added_model) == 0:
        raise AssertionError(f"[{stage_label}] Unexpected added model keys: {added_model}")
    for k, v_orig in orig_model.items():
        v_new = new_model[k]
        if not torch.equal(v_orig, v_new):
            raise AssertionError(f"[{stage_label}] BITWISE MISMATCH in model[{k!r}]!")

    orig_ema = orig_ckpt["ema"]["shadow"]
    new_ema = new_ckpt["ema"]["shadow"]
    added_ema = sorted(set(new_ema.keys()) - set(orig_ema.keys()))
    missing_ema = sorted(set(orig_ema.keys()) - set(new_ema.keys()))
    if missing_ema:
        raise AssertionError(f"[{stage_label}] Missing original EMA shadow keys: {missing_ema}")
    bad_added_ema = [k for k in added_ema if not k.startswith("composition.rate_head.")]
    if bad_added_ema or len(added_ema) == 0:
        raise AssertionError(f"[{stage_label}] Unexpected added EMA keys: {added_ema}")
    for k, v_orig in orig_ema.items():
        v_new = new_ema[k]
        if not torch.equal(v_orig, v_new):
            raise AssertionError(f"[{stage_label}] BITWISE MISMATCH in ema.shadow[{k!r}]!")

    return dict(
        verified_model_tensors=len(orig_model),
        added_model_rate_head_tensors=len(added_model),
        verified_ema_tensors=len(orig_ema),
        added_ema_rate_head_tensors=len(added_ema),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit native RateHeadM2 onto frozen m2_multichan checkpoint across 18 channels.")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path("${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/data_allgen_159M"),
    )
    ap.add_argument(
        "--ckpt-in",
        type=Path,
        default=Path(
            "${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/run_max159M_kbase/checkpoints/step_0100000.pt"
        ),
    )
    ap.add_argument(
        "--ckpt-out",
        type=Path,
        default=Path(
            "${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/run_max159M_kbase/checkpoints/step_0100000_rate.pt"
        ),
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "data/experimental/microboone_2609_40237/m2_159M_step100k_rate_head_fit.json",
    )
    ap.add_argument(
        "--world-rates-npz",
        type=Path,
        default=REPO_ROOT / "data/experimental/microboone_2609_40237/m2_159M_step100k_world_rates.npz",
    )
    ap.add_argument("--rate-knots", type=int, default=5)
    ap.add_argument("--contract-rate-loss-weight", type=float, default=0.10)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--smooth-weight", type=float, default=1e-3)
    ap.add_argument("--shape-l2-grid", type=float, default=1e-4)
    ap.add_argument("--integral-shape-l2", type=float, default=0.25)
    ap.add_argument("--interp-weight", type=float, default=5e-3)
    ap.add_argument("--unlab-prior-weight", type=float, default=0.20)
    ap.add_argument("--z-lip-weight", type=float, default=0.20)
    ap.add_argument("--weight-decay", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lbfgs-steps", type=int, default=200)
    ap.add_argument("--stock-max-shards", type=int, default=45)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--pcc-beam", type=int, default=128)
    ap.add_argument("--pcc-prune", type=float, default=1e-8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.ckpt_in.resolve() == args.ckpt_out.resolve():
        raise ValueError("--ckpt-out must be a new path distinct from --ckpt-in (non-destructive save required)")

    t0 = time.monotonic()
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    worlds_json = args.data_dir / "worlds.json"
    plan_json = args.data_dir / "plan.json"
    registry = json.loads(worlds_json.read_text(encoding="utf-8"))
    plan = json.loads(plan_json.read_text(encoding="utf-8")) if plan_json.is_file() else None

    print(f"[1/6] Resolving 18-channel has_abs_rate contract from {worlds_json}...", flush=True)
    supervised, masked = collect_18ch_rate_targets(
        registry,
        plan,
        max_shards=args.stock_max_shards,
        max_workers=args.workers,
    )
    sup_channels = sorted({s["channel"] for s in supervised})
    all_channels = sorted(registry["channels"].keys())
    masked_by_reason: dict[str, int] = {}
    for m in masked:
        masked_by_reason[m["reason"]] = masked_by_reason.get(m["reason"], 0) + 1
    print(
        f"      total_worlds={len(registry['worlds'])} | supervised={len(supervised)} across {len(sup_channels)}/{len(all_channels)} channels "
        f"| strictly_masked={len(masked)} ({masked_by_reason})",
        flush=True,
    )

    print(f"[2/6] Loading frozen base checkpoint {args.ckpt_in} on {dev}...", flush=True)
    orig_ckpt = torch.load(str(args.ckpt_in), map_location="cpu", weights_only=False)
    if "model" not in orig_ckpt or "ema" not in orig_ckpt:
        raise RuntimeError(f"Checkpoint {args.ckpt_in} missing required 'model' or 'ema' keys")
    ckpt_contract = orig_ckpt.get("contract") or {}
    slot_cap = int(ckpt_contract.get("slot_cap", 33))
    k_backbone = str(ckpt_contract.get("k_backbone", "base"))
    qmax = resolve_qmax(ckpt_contract)

    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, int(args.seed), dev)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=all_channels,
        device=dev,
        seed=int(args.seed),
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=True,
        rate_knots=int(args.rate_knots),
        slot_cap=slot_cap,
    )
    k, _ = build_multichan_k(
        zmap,
        seed=int(args.seed),
        device=dev,
        fast_cfg=None,
        compile_k=False,
        k_backbone=k_backbone,
        slot_cap=slot_cap,
        qmax=qmax,
    )
    context = build_multichan_context(ucat, k_backbone=k_backbone).to(dev)
    context.device_checks = False
    network = nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})
    load_multichan_network_state_dict(network, orig_ckpt["model"], ckpt_contract=ckpt_contract)
    network.eval()
    for p in network.parameters():
        p.requires_grad_(False)

    n_rate_params = sum(int(p.numel()) for p in c.rate_head.parameters())
    print(f"      RateHeadM2 params={n_rate_params} (K={args.rate_knots}), base step={orig_ckpt.get('step')}", flush=True)

    # --- 3. Fit EMA RateHeadM2 ---
    print("[3/6] Precomputing EMA prefix states & certified GiBUU P_CC across 18 channels and fitting EMA RateHeadM2...", flush=True)
    ema = ParameterEMA(network, decay=float(orig_ckpt["ema"].get("decay", 0.999)))
    ema.load_state_dict(orig_ckpt["ema"], device=dev)
    raw_backup = ema.swap_into(network)

    t_ema = time.monotonic()
    ema_cache, ema_interp, ema_z_smooth, ema_pcc_stats = precompute_frozen_cache(
        c,
        zmap,
        supervised,
        registry,
        dev,
        pcc_beam=args.pcc_beam,
        pcc_prune=args.pcc_prune,
        tag_name="ema",
    )
    ema_fit_summary = fit_rate_head_on_cache(
        c.rate_head,
        ema_cache,
        ema_interp,
        ema_z_smooth,
        huber_delta=args.huber_delta,
        smooth_weight=args.smooth_weight,
        shape_l2_grid=args.shape_l2_grid,
        integral_shape_l2=args.integral_shape_l2,
        interp_weight=args.interp_weight,
        unlab_prior_weight=args.unlab_prior_weight,
        z_lip_weight=args.z_lip_weight,
        weight_decay=args.weight_decay,
        steps=args.steps,
        lbfgs_steps=args.lbfgs_steps,
        tag_name="ema",
    )
    ema_rate_params_cpu = {
        f"composition.rate_head.{k_p}": p.detach().float().cpu().clone()
        for k_p, p in c.rate_head.named_parameters()
    }
    ar40_diag = evaluate_ar40_world_rates_diagnostic(
        c,
        args.world_rates_npz,
        {s["tag"] for s in supervised},
        registry,
        dev,
    )
    print(
        f"      EMA fit done in {time.monotonic() - t_ema:.1f}s | loss {ema_fit_summary['loss_init']['data']:.4f} -> "
        f"{ema_fit_summary['loss_final']['data']:.6f} | grid_rms_mean={ema_fit_summary['grid_rms_rel_err']['mean']:.4%} "
        f"(max={ema_fit_summary['grid_rms_rel_err']['max']:.4%}) | grid_cc_rms_mean={ema_fit_summary['grid_cc_rms_rel_err']['mean']:.4%} "
        f"| stock_int_max={ema_fit_summary['stock_integral_abs_rel_err']['max']:.4%}",
        flush=True,
    )

    # Restore exact raw weights before fitting Raw RateHeadM2
    ema.restore_from(network, raw_backup)

    # --- 4. Fit Raw RateHeadM2 ---
    print("[4/6] Precomputing Raw prefix states & certified GiBUU P_CC and fitting Raw RateHeadM2...", flush=True)
    t_raw = time.monotonic()
    raw_cache, raw_interp, raw_z_smooth, raw_pcc_stats = precompute_frozen_cache(
        c,
        zmap,
        supervised,
        registry,
        dev,
        pcc_beam=args.pcc_beam,
        pcc_prune=args.pcc_prune,
        tag_name="raw",
    )
    raw_fit_summary = fit_rate_head_on_cache(
        c.rate_head,
        raw_cache,
        raw_interp,
        raw_z_smooth,
        huber_delta=args.huber_delta,
        smooth_weight=args.smooth_weight,
        shape_l2_grid=args.shape_l2_grid,
        integral_shape_l2=args.integral_shape_l2,
        interp_weight=args.interp_weight,
        unlab_prior_weight=args.unlab_prior_weight,
        z_lip_weight=args.z_lip_weight,
        weight_decay=args.weight_decay,
        steps=args.steps,
        lbfgs_steps=args.lbfgs_steps,
        tag_name="raw",
    )
    raw_rate_sd_cpu = {
        f"composition.rate_head.{k_s}": v.detach().cpu().clone()
        for k_s, v in c.rate_head.state_dict().items()
    }
    print(
        f"      Raw fit done in {time.monotonic() - t_raw:.1f}s | loss {raw_fit_summary['loss_init']['data']:.4f} -> "
        f"{raw_fit_summary['loss_final']['data']:.6f} | grid_rms_mean={raw_fit_summary['grid_rms_rel_err']['mean']:.4%} "
        f"(max={raw_fit_summary['grid_rms_rel_err']['max']:.4%}) | grid_cc_rms_mean={raw_fit_summary['grid_cc_rms_rel_err']['mean']:.4%}",
        flush=True,
    )

    # --- 5. Assemble New Checkpoint with Exact Bitwise Preservation ---
    print(f"[5/6] Assembling non-destructive checkpoint {args.ckpt_out} and asserting bitwise equality...", flush=True)
    new_ckpt: dict[str, Any] = {}
    for k_top, v_top in orig_ckpt.items():
        if k_top in ("model", "ema", "optimizer", "contract"):
            continue
        new_ckpt[k_top] = v_top

    new_model_sd = {k_m: v_m.clone() for k_m, v_m in orig_ckpt["model"].items()}
    new_model_sd.update(raw_rate_sd_cpu)
    new_ckpt["model"] = new_model_sd

    new_ema_shadow = {k_e: v_e.clone() for k_e, v_e in orig_ckpt["ema"]["shadow"].items()}
    new_ema_shadow.update(ema_rate_params_cpu)
    new_ckpt["ema"] = dict(
        decay=orig_ckpt["ema"]["decay"],
        updates=orig_ckpt["ema"]["updates"],
        shadow=new_ema_shadow,
    )

    if "optimizer" in orig_ckpt:
        zmap_ids = {id(p) for p in zmap.parameters()}
        n_c_params = sum(1 for p in c.parameters() if id(p) not in zmap_ids)
        new_ckpt["optimizer"] = _upgrade_optimizer_state_for_rate_head(orig_ckpt["optimizer"], c, n_c_params)

    # Flat contract keys matching nutmeg/m2_multichan/trainer.py:664-691 for seamless resume!
    new_contract = dict(orig_ckpt.get("contract") or {})
    new_contract["rate_head"] = True
    new_contract["rate_knots"] = int(args.rate_knots)
    new_contract["rate_loss_weight"] = float(args.contract_rate_loss_weight)
    new_ckpt["contract"] = new_contract
    new_ckpt["rate_head_fit_meta"] = dict(
        enabled=True,
        module="RateHeadM2",
        rate_knots=int(args.rate_knots),
        n_params=int(n_rate_params),
        support_gev=[DEFAULT_E_LO, DEFAULT_E_HI],
        units="1e-38_cm2_per_target",
        frozen_base_fit=True,
        source_ckpt=str(args.ckpt_in),
        n_supervised_worlds=len(supervised),
        n_strictly_masked_worlds=len(masked),
    )

    pre_save_ver = verify_bitwise_preservation(orig_ckpt, new_ckpt, stage_label="pre_save")
    _atomic_save(args.ckpt_out, new_ckpt)

    # --- 6. Post-Save Reload Verification & JSON Receipt ---
    print("[6/6] Reloading saved checkpoint from disk and verifying strict load + contract + bitwise invariants...", flush=True)
    reloaded = torch.load(str(args.ckpt_out), map_location="cpu", weights_only=False)
    post_save_ver = verify_bitwise_preservation(orig_ckpt, reloaded, stage_label="post_save_reload")

    # Verify trainer.py flat contract keys
    assert reloaded["contract"]["rate_head"] is True, f"Bad contract.rate_head: {reloaded['contract'].get('rate_head')!r}"
    assert reloaded["contract"]["rate_knots"] == int(args.rate_knots)
    assert math.isclose(float(reloaded["contract"]["rate_loss_weight"]), float(args.contract_rate_loss_weight))

    # Verify strict reload into network & EMA
    network.load_state_dict(reloaded["model"], strict=True)
    ema_check = ParameterEMA(network, decay=float(reloaded["ema"]["decay"]))
    ema_check.load_state_dict(reloaded["ema"], device=dev)
    ema_check.swap_into(network)
    # Spot check finite positive prediction on every single one of the 18 channels
    channel_smoke = {}
    e_probe = torch.tensor([0.5, 1.0, 3.0, 7.0], dtype=torch.float64, device=dev)
    with torch.no_grad():
        for ch in all_channels:
            ch_w = next(wi for wi, w in enumerate(registry["worlds"]) if w["channel"] == ch)
            lsig_p, sig_p = c.predict_log_sigma_tot(ch, e_probe, ch_w)
            assert bool(torch.isfinite(lsig_p).all()) and bool((sig_p > 0.0).all()), f"Non-finite rate on {ch}"
            channel_smoke[ch] = dict(
                sample_world_idx=int(ch_w),
                sample_tag=registry["worlds"][ch_w]["tag"],
                sigma_1e38_at_0p5_1_3_7_gev=[round(float(x), 4) for x in sig_p.cpu().tolist()],
            )

    # Evaluate zero-shot & extrapolation diagnostic gates
    sig_ar_1gev = float(channel_smoke["nu14_Ar40"]["sigma_1e38_at_0p5_1_3_7_gev"][1])
    sig_n_1gev = float(channel_smoke["nu14_n"]["sigma_1e38_at_0p5_1_3_7_gev"][1])
    w10b_rel = (
        next((float(r["bnb_rate_rel_err"]) for r in ar40_diag["worlds"] if "G18_10b" in r["label"]), None)
        if ar40_diag
        else None
    )
    w10c_rel = (
        next((float(r["bnb_rate_rel_err"]) for r in ar40_diag["worlds"] if "G18_10c" in r["label"]), None)
        if ar40_diag
        else None
    )
    gates = dict(
        trainer_resume_flat_contract_ok=True,
        ema_grid_rms_mean_lt_2pct=bool(ema_fit_summary["grid_rms_rel_err"]["mean"] < 0.02),
        ema_grid_cc_rms_mean_lt_2pct=bool(ema_fit_summary["grid_cc_rms_rel_err"]["mean"] < 0.02),
        unsupervised_nu14_n_lt_ar40_at_1gev=bool(sig_n_1gev < sig_ar_1gev),
        nu14_n_at_1gev_1e38=sig_n_1gev,
        nu14_ar40_at_1gev_1e38=sig_ar_1gev,
        zeroshot_g18_10b_bnb_rel_err=w10b_rel,
        zeroshot_g18_10b_abs_lt_10pct=(abs(w10b_rel) < 0.10) if w10b_rel is not None else None,
        zeroshot_g18_10c_bnb_rel_err=w10c_rel,
        zeroshot_g18_10c_abs_lt_10pct=(abs(w10c_rel) < 0.10) if w10c_rel is not None else None,
    )
    print(f"      Verification gates: {json.dumps(gates)}", flush=True)

    receipt = dict(
        schema_version=2,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_seconds=round(time.monotonic() - t0, 2),
        device=str(dev),
        source_ckpt=str(args.ckpt_in),
        output_ckpt=str(args.ckpt_out),
        data_dir=str(args.data_dir),
        base_step=int(orig_ckpt.get("step", -1)),
        rate_head_config=dict(
            module="RateHeadM2",
            rate_knots=int(args.rate_knots),
            contract_rate_loss_weight=float(args.contract_rate_loss_weight),
            n_params=int(n_rate_params),
            huber_delta=float(args.huber_delta),
            smooth_weight=float(args.smooth_weight),
            shape_l2_grid=float(args.shape_l2_grid),
            integral_shape_l2=float(args.integral_shape_l2),
            interp_weight=float(args.interp_weight),
            unlab_prior_weight=float(args.unlab_prior_weight),
            z_lip_weight=float(args.z_lip_weight),
            weight_decay=float(args.weight_decay),
            steps=int(args.steps),
            lbfgs_steps=int(args.lbfgs_steps),
            n_unlab_eb_points=int(ema_z_smooth["n_unlab_eb_points"]),
            n_iso_z_pairs=int(ema_z_smooth["n_iso_z_pairs"]),
        ),
        verification_gates=gates,
        channel_coverage=dict(
            n_channels_total=len(all_channels),
            all_channels=all_channels,
            n_channels_with_abs_rate=len(sup_channels),
            channels_with_abs_rate=sup_channels,
            channels_normalized_only=[ch for ch in all_channels if ch not in sup_channels],
            n_worlds_total=len(registry["worlds"]),
            n_worlds_supervised=len(supervised),
            n_worlds_strictly_masked=len(masked),
            masked_by_reason=masked_by_reason,
        ),
        bitwise_preservation=dict(
            pre_save=pre_save_ver,
            post_save_reload=post_save_ver,
            all_non_rate_head_tensors_bitwise_equal=True,
        ),
        gibuu_pcc_certification=dict(ema=ema_pcc_stats, raw=raw_pcc_stats),
        ema_fit=ema_fit_summary,
        raw_fit=raw_fit_summary,
        ar40_world_rates_cross_check=ar40_diag,
        all_18_channels_smoke_ema=channel_smoke,
        strictly_masked_worlds=masked,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {args.ckpt_out} and {args.out_json} in {receipt['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
