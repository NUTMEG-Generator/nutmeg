"""H5 rate target extraction and frozen h1/s_head/P(CC) cache precomputation for RateHeadM2 fitting."""
from __future__ import annotations

import glob
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn

from .builder import _GEV2_TO_1E38, _attach_grid_abs_rate_targets
from .channels import DEFAULT_E_HI, DEFAULT_E_LO, TARGET_INFO
from .composition import RateHeadM2
from .option3_fast import _make_energy_grid_init, fast_p_cc_nograd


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


