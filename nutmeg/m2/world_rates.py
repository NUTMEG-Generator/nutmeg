"""Extract exact physical inclusive cross-section curves and EMA s_head densities across M2 worlds."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import resolve_work_dir
from .world_rates_eval import (  # noqa: F401
    build_cross_channel_rate_head_fallback,
    deduplicate_base_worlds,
    evaluate_ckpt_ema_shead_and_pcc,
    filter_base_worlds_by_contract,
    inspect_h5_process_coverage,
    map_ar40_plan_entries,
    sanity_check_mono_vs_exp_10a,
)
from .world_rates_io import (  # noqa: F401
    AR40_A,
    AR40_MASS_GEV,
    AR40_PDG,
    CHANNEL,
    CM2_PER_GEV_MINUS2,
    GEV2_TO_1E38,
    MUON_MASS_GEV,
    NUC_CM2_TO_AR40_1E38,
    NUMU_PDG,
    build_exp_only_genie_knots,
    build_gibuu_cc_knots,
    build_mono_plus_exp_knots,
    build_ours_genie_knots,
    integrate_curve_over_bins,
    load_bnb_flux_grids,
    measure_empirical_low_e_cc_fraction,
    pchip_eval,
    pchip_slopes,
    read_genie_uniform_xsec_curve_1e38,
    read_mono_xsec_curve_1e38,
    read_nuisance_exp_binned_xsec_1e38,
    smooth_gibuu_low_e_pcc,
)

REPO_ROOT = resolve_work_dir()

def main(argv: Optional[Sequence[str]] = None, *, prog: str | None = None) -> int:
    work_dir = resolve_work_dir()
    ap = argparse.ArgumentParser(prog=prog, description="Extract exact m2_multichan world cross-section curves & sub-0.2 tails.")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=work_dir / "runs/m2_multichan_20261130/data_allgen_159M",
        help="Path to data_allgen_159M containing worlds.json and plan.json",
    )
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=work_dir / "runs/m2_multichan_20261130/run_max159M_kbase/checkpoints/step_0100000.pt",
        help="Path to step_0100000.pt checkpoint",
    )
    ap.add_argument(
        "--flux-txt",
        type=Path,
        default=REPO_ROOT / "data/experimental/microboone_2609_40237/bnb_numu_flux_2402_19216.txt",
        help="Path to MicroBooNE BNB numu flux txt",
    )
    ap.add_argument(
        "--fisher-npz",
        type=Path,
        default=None,
        help="Optional zmap_fisher_159M_step100000_ema.npz to cross-verify Z_worlds ordering and values",
    )
    ap.add_argument("--out-npz", type=Path, required=True, help="Output .npz path")
    ap.add_argument("--out-json", type=Path, default=None, help="Output .json summary path (default: <out-npz>.json)")
    ap.add_argument("--e-lo", type=float, default=None, help="Override energy support lower bound GeV (default: from registry/ckpt)")
    ap.add_argument("--e-hi", type=float, default=None, help="Override energy support upper bound GeV (default: from registry/ckpt)")
    ap.add_argument("--genie-max-shards", type=int, default=45, help="Max shards to scan for 450-shard tuneA bank")
    ap.add_argument(
        "--exclude-world-patterns",
        default="",
        help="Optional comma-separated regexes matching base world labels to exclude (mirrors extract_m2_multichan_zmap_fisher.py)",
    )
    ap.add_argument(
        "--no-auto-exclude-cc-only-incl",
        dest="auto_exclude_cc_only_incl",
        action="store_false",
        help="Disable automatic exclusion of CC_only H5 banks trained with selection!='cc'",
    )
    ap.set_defaults(auto_exclude_cc_only_incl=True)
    ap.add_argument("--workers", type=int, default=16, help="ThreadPool workers for H5v2 header/column reads")
    ap.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    out_npz = args.out_npz
    out_json = args.out_json if args.out_json is not None else out_npz.with_suffix(".json")

    worlds_json = args.data_dir / "worlds.json"
    plan_json = args.data_dir / "plan.json"
    registry = json.loads(worlds_json.read_text(encoding="utf-8"))
    plan = json.loads(plan_json.read_text(encoding="utf-8"))
    from nutmeg.m2.channels import resolve_energy_support

    allow_high_e = bool(registry.get("allow_high_e_beyond_9_gev", False))
    if args.ckpt is not None and Path(args.ckpt).exists():
        import torch

        _ck_hdr = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
        _ck_ct = _ck_hdr.get("contract") or {}
        allow_high_e = bool(_ck_ct.get("allow_high_e_beyond_9_gev", allow_high_e))
        del _ck_hdr
    reg_lo, reg_hi = resolve_energy_support(registry, allow_high_e_beyond_9_gev=allow_high_e)
    e_lo_eff, e_hi_eff = resolve_energy_support(
        None,
        default_e_lo=reg_lo if args.e_lo is None else float(args.e_lo),
        default_e_hi=reg_hi if args.e_hi is None else float(args.e_hi),
        allow_high_e_beyond_9_gev=allow_high_e,
    )

    labels_all, families_all, rep_ids_all, held_out_all = deduplicate_base_worlds(registry)
    excl_pats = [x.strip() for x in str(args.exclude_world_patterns).split(",") if x.strip()]
    labels, families, rep_world_ids, held_out_flags, excluded_details = filter_base_worlds_by_contract(
        labels_all,
        families_all,
        rep_ids_all,
        held_out_all,
        plan=plan,
        registry=registry,
        exclude_world_patterns=excl_pats,
        auto_exclude_cc_only_incl=bool(args.auto_exclude_cc_only_incl),
        primary_channel=CHANNEL,
    )
    w_count = len(labels)
    print(f"[1/5] Identified W={w_count} clean base worlds in {worlds_json} (E in [{e_lo_eff}, {e_hi_eff}) GeV)", flush=True)
    if excluded_details:
        print(f"      Excluded {len(excluded_details)} non-inclusive/filtered base world(s):", flush=True)
        for ex in excluded_details:
            print(f"        - {ex['label']} (reason={ex['reason']}, cov={ex.get('process_coverage')}, cc_frac={ex.get('cc_frac')})", flush=True)

    # Map nu14_Ar40 plan entries by base label (CH-only worlds like NUWRO_SF use native C.rate_head fallback)
    ar_by_label, selections, has_ar40_h5, src_channels_by_label = map_ar40_plan_entries(
        plan, registry, labels, rep_world_ids, channel=CHANNEL
    )
    n_fallback = sum(1 for ok in has_ar40_h5 if not ok)
    if n_fallback > 0:
        fb_lbls = [lbl for lbl, ok in zip(labels, has_ar40_h5) if not ok]
        print(
            f"      {n_fallback} base world(s) absent from {CHANNEL} H5 (will use native C.rate_head fallback): {fb_lbls}",
            flush=True,
        )

    gibuu_indices = [i for i, f in enumerate(families) if f == "GiBUU"]
    if len(gibuu_indices) != 1:
        raise RuntimeError(f"Expected exactly 1 GiBUU base world, found {gibuu_indices}")
    gibuu_idx = gibuu_indices[0]

    # 2. Load BNB flux grids
    flux_grids = load_bnb_flux_grids(args.flux_txt, e_lo=e_lo_eff, e_hi=e_hi_eff)
    e_bnb_lo = flux_grids["e_bnb_lo_gev"]
    e_bnb_hi = flux_grids["e_bnb_hi_gev"]
    e_bnb_mid = flux_grids["e_bnb_mid_gev"]
    de_bnb = flux_grids["de_bnb_02_90_gev"]
    phi_02_90 = flux_grids["phi_hat_bnb_02_90"]
    e_sub_lo = flux_grids["e_sub02_lo_gev"]
    e_sub_hi = flux_grids["e_sub02_hi_gev"]
    de_sub = flux_grids["de_sub02_gev"]
    phi_sub = flux_grids["phi_hat_bnb_sub02"]

    # 3. Verify mono vs exp unit parity (<1% RMS) on nuis_g18_10a, and measure low-E empirical CC fraction
    lbl_10a = "GENIE / 3.2.0 / G18_10a_NUISANCE"
    mono_10a_glob = ar_by_label[lbl_10a]["mono"]
    exp_10a_glob = ar_by_label[lbl_10a]["exp"]
    parity_10a = sanity_check_mono_vs_exp_10a(mono_10a_glob, exp_10a_glob, max_workers=args.workers)
    print(
        f"[2/5] Verified nuis_g18_10a_exp (/rate) vs mono (sigma_kept*40): "
        f"mean={parity_10a['mean_rel_diff']:+.4%}, RMS={parity_10a['rms_rel_diff']:.4%}",
        flush=True,
    )
    e_ref_10a, sig_ref_10a = read_mono_xsec_curve_1e38(mono_10a_glob, max_workers=args.workers)
    e_ref_10a_full, sig_ref_10a_full, _ = build_mono_plus_exp_knots(
        mono_10a_glob, exp_10a_glob, max_workers=args.workers
    )

    # Empirical inclusive CC fraction on [0.105, 0.255] GeV across 3 generator families (GENIE, NEUT, NuWro)
    # Needed both for legacy sub-0.20 tails AND for smoothing GiBUU P_CC below its 0.205 GeV mono-E floor!
    has_sub_bins = e_sub_lo.size > 0
    needs_low_e_pcc = has_sub_bins or (e_bnb_mid.size > 0 and float(e_bnb_mid[0]) < 0.205 - 1.0e-6)
    e_pcc_low_ref: Optional[np.ndarray] = None
    pcc_low_mean: Optional[np.ndarray] = None
    if needs_low_e_pcc:
        pcc_low_curves = []
        for ref_lbl in (
            "GENIE / 3.2.0 / G18_10a_NUISANCE",
            "NEUT / 5.8.0 / default",
            "NuWro / 25.3.1 / default",
        ):
            eu_l, pcc_l = measure_empirical_low_e_cc_fraction(ar_by_label[ref_lbl]["mono"])
            if e_pcc_low_ref is None:
                e_pcc_low_ref = eu_l
            pcc_low_curves.append(np.interp(e_pcc_low_ref, eu_l, pcc_l))
        pcc_low_mean = np.mean(np.stack(pcc_low_curves, axis=0), axis=0)

    # 4. Evaluate EMA s_head, native C.rate_head, and exact certified GiBUU P_C(CC | E_b, z_GiBUU)
    print(f"[3/5] Evaluating {args.ckpt.name} EMA s_head, C.rate_head & certified GiBUU P_C(CC | E_b)...", flush=True)
    ema_out = evaluate_ckpt_ema_shead_and_pcc(
        worlds_json=worlds_json,
        ckpt_path=args.ckpt,
        rep_world_ids=rep_world_ids,
        gibuu_base_idx=gibuu_idx,
        e_bnb_mid_gev=e_bnb_mid,
        de_bnb_gev=de_bnb,
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        device_str=args.device,
        seed=args.seed,
    )
    z_worlds = ema_out["z_worlds"]
    log_2mt_ps = ema_out["log_2mt_ps_ema_bnb_grid"]
    sig_native_rh = ema_out.get("sigma_native_rate_head_bnb_grid")
    p_cc_gibuu_02_90 = ema_out["p_cc_gibuu_bnb_02_90"]
    p_cc_gibuu_rel_bnd = ema_out["p_cc_gibuu_rel_bound_02_90"]

    if args.fisher_npz is not None and args.fisher_npz.exists():
        fz = np.load(args.fisher_npz, allow_pickle=True)
        fz_labels = [str(x) for x in fz["labels"]]
        if fz_labels != labels:
            raise RuntimeError(f"World label ordering mismatch vs {args.fisher_npz}: {labels} != {fz_labels}")
        max_z_diff = float(np.max(np.abs(z_worlds - np.asarray(fz["Z_worlds"], dtype=np.float64))))
        if max_z_diff > 1.0e-10:
            raise RuntimeError(f"Z_worlds mismatch vs {args.fisher_npz}: max_diff={max_z_diff:.3e}")
        print(f"      Verified exact Z_worlds parity vs {args.fisher_npz.name} (max_diff={max_z_diff:.2e})", flush=True)

    # 5. Extract continuous cross-section curves across all W base worlds
    print(f"[4/5] Extracting H5v2 cross-section curves across [{e_lo_eff}, {e_hi_eff}) GeV for all {w_count} worlds...", flush=True)
    sigma_tot_02_90 = np.zeros((w_count, e_bnb_mid.size), dtype=np.float64)
    sigma_tot_sub02 = np.zeros((w_count, e_sub_lo.size), dtype=np.float64)
    sigma_cc_gibuu_02_90 = np.zeros(e_bnb_mid.size, dtype=np.float64)
    sigma_cc_gibuu_sub02 = np.zeros(e_sub_lo.size, dtype=np.float64)
    p_cc_eff_gibuu_sub02 = np.zeros(e_sub_lo.size, dtype=np.float64)
    per_world_details: List[Dict[str, Any]] = []

    for wi, lbl in enumerate(labels):
        if not has_ar40_h5[wi]:
            rh_row = sig_native_rh[wi] if sig_native_rh is not None else None
            sig_fb, sig_fb_sub, w_meta = build_cross_channel_rate_head_fallback(
                label=lbl,
                e_bnb_mid=e_bnb_mid,
                sigma_native_rate_head_row=rh_row,
                e_ref_10a=e_ref_10a,
                sig_ref_10a=sig_ref_10a,
                e_sub_lo=e_sub_lo if has_sub_bins else None,
                e_sub_hi=e_sub_hi if has_sub_bins else None,
                source_channels=src_channels_by_label.get(lbl, ()),
            )
            sigma_tot_02_90[wi] = sig_fb
            if has_sub_bins and sig_fb_sub is not None:
                sigma_tot_sub02[wi] = sig_fb_sub
            method = "native_rate_head_cross_channel_fallback"
            per_world_details.append({"world_index": wi, "label": lbl, "method": method, **w_meta})
            continue

        src_info = ar_by_label[lbl]
        if wi == gibuu_idx:
            e_k, sig_cc_k, w_meta = build_gibuu_cc_knots(
                src_info["mono"], src_info["exp"], max_workers=args.workers
            )
            sig_cc_02 = np.maximum(pchip_eval(e_k, sig_cc_k, e_bnb_mid), 1.0e-12)
            sigma_cc_gibuu_02_90[:] = sig_cc_02

            # Smooth sub-0.205 GeV GiBUU P_C(CC) bins using multi-generator empirical threshold shape
            # anchored continuously at the first >= 0.205 GeV bin (eliminates bin-0 Jensen amplification).
            if e_pcc_low_ref is not None and pcc_low_mean is not None:
                p_cc_gibuu_02_90, n_gb_smooth, gb_anch_ratio = smooth_gibuu_low_e_pcc(
                    e_bnb_mid, p_cc_gibuu_02_90, e_pcc_low_ref, pcc_low_mean, mono_floor_gev=0.205
                )
                w_meta["gibuu_low_e_pcc_smoothed_bins"] = int(n_gb_smooth)
                w_meta["gibuu_low_e_pcc_anchor_ratio"] = gb_anch_ratio

            # Exact effective inclusive curve: sigma_tot,eff(E_b) = sigma_CC(E_b) / P_C(CC | E_b, z_GiBUU)
            sigma_tot_02_90[wi] = sig_cc_02 / p_cc_gibuu_02_90

            if has_sub_bins:
                sig_cc_sub = integrate_curve_over_bins(e_k, sig_cc_k, e_sub_lo, e_sub_hi)
                sigma_cc_gibuu_sub02[:] = sig_cc_sub
                # Smooth sub-e_lo CC->inclusive scaling anchored continuously to first in-support bin
                assert e_pcc_low_ref is not None and pcc_low_mean is not None
                e_anch = float(e_bnb_mid[0])
                pcc_ref_anch = float(np.interp(e_anch, e_pcc_low_ref, pcc_low_mean))
                anchor_ratio = float(p_cc_gibuu_02_90[0] / max(pcc_ref_anch, 1.0e-6))
                pcc_sub_knots = np.clip(pcc_low_mean * anchor_ratio, 0.05, 0.95)
                p_cc_sub = integrate_curve_over_bins(e_pcc_low_ref, pcc_sub_knots, e_sub_lo, e_sub_hi)
                p_cc_eff_gibuu_sub02[:] = p_cc_sub
                sigma_tot_sub02[wi] = sig_cc_sub / p_cc_sub
            method = "gibuu_mono_plus_exp_divided_by_p_cc"
        elif "mono" in src_info and "exp" in src_info:
            e_k, sig_k, w_meta = build_mono_plus_exp_knots(
                src_info["mono"], src_info["exp"], max_workers=args.workers
            )
            sigma_tot_02_90[wi] = np.maximum(pchip_eval(e_k, sig_k, e_bnb_mid), 1.0e-12)
            if has_sub_bins:
                sigma_tot_sub02[wi] = integrate_curve_over_bins(e_k, sig_k, e_sub_lo, e_sub_hi)
            method = "nuisance_mono_0p105_4p975_plus_exp_5p0_9p0"
        elif "exp" in src_info:
            use_rh_hi = (
                sig_native_rh is not None
                and np.all(np.isfinite(sig_native_rh[wi]))
                and bool(np.all(sig_native_rh[wi] > 0.0))
            )
            e_k, sig_k, w_meta = build_exp_only_genie_knots(
                src_info["exp"],
                e_ref_10a,
                sig_ref_10a,
                e_ref_hi=e_bnb_mid if use_rh_hi else e_ref_10a_full,
                sig_ref_hi=sig_native_rh[wi] if use_rh_hi else sig_ref_10a_full,
                high_e_anchor_source="native_rate_head" if use_rh_hi else "g18_10a_full",
                max_workers=args.workers,
            )
            sigma_tot_02_90[wi] = np.maximum(pchip_eval(e_k, sig_k, e_bnb_mid), 1.0e-12)
            if has_sub_bins:
                sigma_tot_sub02[wi] = integrate_curve_over_bins(e_k, sig_k, e_sub_lo, e_sub_hi)
            method = (
                "nuisance_exp_rate_with_low_and_high_e_anchor"
                if w_meta.get("high_e_extrapolated")
                else "nuisance_exp_rate_with_10a_threshold_anchor"
            )
        else:
            e_k, sig_k, w_meta = build_ours_genie_knots(
                src_info["single"],
                e_ref_10a,
                sig_ref_10a,
                max_shards=args.genie_max_shards,
                max_workers=args.workers,
            )
            sigma_tot_02_90[wi] = np.maximum(pchip_eval(e_k, sig_k, e_bnb_mid), 1.0e-12)
            if has_sub_bins:
                sigma_tot_sub02[wi] = integrate_curve_over_bins(e_k, sig_k, e_sub_lo, e_sub_hi)
            method = "genie_uniform_rate_with_10a_sub02_scale"

        w_meta.setdefault("has_ar40_h5", True)
        per_world_details.append({"world_index": wi, "label": lbl, "method": method, **w_meta})

    # Verify exact GiBUU identity: sigma_tot_eff * P_C(CC) == sigma_CC
    gibuu_closure_err = float(
        np.max(np.abs(sigma_tot_02_90[gibuu_idx] * p_cc_gibuu_02_90 - sigma_cc_gibuu_02_90))
    )
    if gibuu_closure_err > 1.0e-12:
        raise RuntimeError(f"GiBUU CC identity error too large: {gibuu_closure_err:.3e}")

    log_sigma_tot_02_90 = np.log(sigma_tot_02_90)
    delta_worlds = log_sigma_tot_02_90 - log_2mt_ps

    # Compute unweighted and BNB-flux-weighted shape RMS between H5v2 log sigma(E) and EMA C.s_head
    delta_cent_unw = delta_worlds - np.mean(delta_worlds, axis=1, keepdims=True)
    rms_shape_unw = np.sqrt(np.mean(np.square(delta_cent_unw), axis=1))

    w_bnb_norm = (phi_02_90 * de_bnb) / float(np.sum(phi_02_90 * de_bnb))
    delta_mean_bnb = np.sum(delta_worlds * w_bnb_norm[None, :], axis=1, keepdims=True)
    rms_shape_bnb = np.sqrt(np.sum(np.square(delta_worlds - delta_mean_bnb) * w_bnb_norm[None, :], axis=1))

    # BNB flux-averaged cross sections (normalized over FULL [0, 10] GeV BNB flux)
    mean_sigma_02_90 = np.sum(sigma_tot_02_90 * (phi_02_90 * de_bnb)[None, :], axis=1)
    mean_sigma_sub02 = (
        np.sum(sigma_tot_sub02 * (phi_sub * de_sub)[None, :], axis=1)
        if has_sub_bins
        else np.zeros(w_count, dtype=np.float64)
    )
    mean_sigma_full = mean_sigma_02_90 + mean_sigma_sub02
    mean_sigma_cond_02_90 = mean_sigma_02_90 / flux_grids["flux_frac_02_90"]
    sub02_tail_frac = mean_sigma_sub02 / mean_sigma_02_90

    mean_sigma_cc_gibuu_02_90 = float(np.sum(sigma_cc_gibuu_02_90 * (phi_02_90 * de_bnb)))
    mean_sigma_cc_gibuu_sub02 = (
        float(np.sum(sigma_cc_gibuu_sub02 * (phi_sub * de_sub))) if has_sub_bins else 0.0
    )
    idx_1p025 = int(np.argmin(np.abs(e_bnb_mid - 1.025)))

    for wi in range(w_count):
        per_world_details[wi].update(
            {
                "rep_world_id": int(rep_world_ids[wi]),
                "selection": selections[wi],
                "held_out": bool(held_out_flags[wi]),
                "sigma_at_1p025_gev_1e38": float(sigma_tot_02_90[wi, idx_1p025]),
                "mean_sigma_tot_bnb_02_90_1e38": float(mean_sigma_02_90[wi]),
                "mean_sigma_tot_bnb_sub02_1e38": float(mean_sigma_sub02[wi]),
                "mean_sigma_tot_bnb_full_1e38": float(mean_sigma_full[wi]),
                "mean_sigma_tot_bnb_cond_02_90_1e38": float(mean_sigma_cond_02_90[wi]),
                "sub02_tail_frac": float(sub02_tail_frac[wi]),
                "sub02_tail_pct": float(100.0 * sub02_tail_frac[wi]),
                "shead_vs_h5_rms_shape_unweighted": float(rms_shape_unw[wi]),
                "shead_vs_h5_rms_shape_bnb_weighted": float(rms_shape_bnb[wi]),
                "shead_integral_02_90": float(ema_out["s_head_integral_02_90"][wi]),
            }
        )
        if wi == gibuu_idx:
            per_world_details[wi].update(
                {
                    "mean_sigma_cc_bnb_02_90_1e38": mean_sigma_cc_gibuu_02_90,
                    "mean_sigma_cc_bnb_sub02_1e38": mean_sigma_cc_gibuu_sub02,
                    "mean_sigma_cc_bnb_full_1e38": mean_sigma_cc_gibuu_02_90 + mean_sigma_cc_gibuu_sub02,
                    "flux_weighted_mean_p_cc_02_90": float(
                        mean_sigma_cc_gibuu_02_90 / mean_sigma_02_90[wi]
                    ),
                    "p_cc_max_rel_truncation_bound": float(np.max(p_cc_gibuu_rel_bnd)),
                    "cc_closure_max_abs_err_1e38": gibuu_closure_err,
                }
            )

    summary = {
        "contract": "m2_world_rates_v1",
        "channel": CHANNEL,
        "e_lo_gev": e_lo_eff,
        "e_hi_gev": e_hi_eff,
        "allow_high_e_beyond_9_gev": bool(ema_out.get("allow_high_e_beyond_9_gev", allow_high_e)),
        "rate_mode": str(ema_out.get("rate_mode", "s_head_residual")),
        "units": "10^-38 cm^2 per Ar40 nucleus (40 nucleons)",
        "ckpt": str(args.ckpt),
        "ckpt_step": int(ema_out["ckpt_step"]),
        "weight_kind": "ema",
        "data_dir": str(args.data_dir),
        "flux_txt": str(args.flux_txt),
        "device_used": ema_out["device_used"],
        "n_base_worlds": w_count,
        "excluded_world_labels": [str(ex["label"]) for ex in excluded_details],
        "exclusion_details": excluded_details,
        "n_ar40_h5_worlds": int(sum(1 for ok in has_ar40_h5 if ok)),
        "n_cross_channel_fallback_worlds": int(sum(1 for ok in has_ar40_h5 if not ok)),
        "has_rate_head": bool(ema_out.get("has_rate_head", False)),
        "n_bnb_bins_02_90": int(e_bnb_mid.size),
        "n_bnb_positive_flux_bins_02_90": int(np.sum(flux_grids["positive_flux_mask_02_90"])),
        "n_bnb_bins_sub02": int(e_sub_lo.size),
        "flux_frac_02_90": flux_grids["flux_frac_02_90"],
        "flux_frac_sub02_0105_020": flux_grids["flux_frac_sub02_0105_020"],
        "flux_frac_below_020_total": flux_grids["flux_frac_below_020_total"],
        "nuis_g18_10a_mono_vs_exp_sanity": parity_10a,
        "gibuu_world_index": gibuu_idx,
        "gibuu_cc_note": (
            "GiBUU is CC-only in H5v2; sigma_tot_bnb_02_90_1e38[gibuu_idx] stores "
            "sigma_CC,GiBUU(E_b) / P_C(CC | E_b, z_GiBUU) so that inclusive M2 sampling "
            "reproduces exact physical sigma_CC,GiBUU(E_b) identically."
        ),
        "shead_vs_h5_rms_shape_mean_bnb_weighted": float(np.mean(rms_shape_bnb)),
        "shead_vs_h5_rms_shape_max_bnb_weighted": float(np.max(rms_shape_bnb)),
        "shead_vs_h5_rms_shape_mean_unweighted": float(np.mean(rms_shape_unw)),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "worlds": per_world_details,
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_npz,
        e_lo_gev=np.float64(e_lo_eff),
        e_hi_gev=np.float64(e_hi_eff),
        allow_high_e_beyond_9_gev=np.bool_(bool(ema_out.get("allow_high_e_beyond_9_gev", allow_high_e))),
        labels=np.asarray(labels, dtype=object),
        families=np.asarray(families, dtype=object),
        rep_world_ids=np.asarray(rep_world_ids, dtype=np.int64),
        held_out=np.asarray(held_out_flags, dtype=np.bool_),
        has_ar40_h5=np.asarray(has_ar40_h5, dtype=np.bool_),
        selections=np.asarray(selections, dtype=object),
        z_worlds=z_worlds,
        Z_worlds=z_worlds,
        e_bnb_lo_gev=e_bnb_lo,
        e_bnb_hi_gev=e_bnb_hi,
        e_bnb_mid_gev=e_bnb_mid,
        e_grid_gev=e_bnb_mid,
        e_bnb_edges_gev=flux_grids["e_bnb_edges_gev"],
        de_bnb_02_90_gev=de_bnb,
        phi_hat_bnb_02_90=phi_02_90,
        positive_flux_mask_02_90=flux_grids["positive_flux_mask_02_90"],
        e_sub02_lo_gev=e_sub_lo,
        e_sub02_hi_gev=e_sub_hi,
        e_sub02_mid_gev=flux_grids["e_sub02_mid_gev"],
        de_sub02_gev=de_sub,
        phi_hat_bnb_sub02=phi_sub,
        sigma_tot_bnb_02_90_1e38=sigma_tot_02_90,
        log_sigma_tot_bnb_02_90_1e38=log_sigma_tot_02_90,
        log_sigma_worlds_1e38=log_sigma_tot_02_90,
        log_2mt_ps_ema_bnb_grid=log_2mt_ps,
        log_2mt_ps_worlds=log_2mt_ps,
        delta_log_sigma_minus_shead_bnb_grid=delta_worlds,
        shead_vs_h5_rms_shape_err_unweighted=rms_shape_unw,
        shead_vs_h5_rms_shape_err_bnb_weighted=rms_shape_bnb,
        sigma_tot_bnb_sub02_1e38=sigma_tot_sub02,
        mean_sigma_tot_bnb_02_90_1e38=mean_sigma_02_90,
        mean_sigma_tot_bnb_sub02_1e38=mean_sigma_sub02,
        mean_sigma_tot_bnb_full_1e38=mean_sigma_full,
        mean_sigma_tot_bnb_cond_02_90_1e38=mean_sigma_cond_02_90,
        sub02_tail_frac_worlds=sub02_tail_frac,
        gibuu_world_index=np.int64(gibuu_idx),
        sigma_cc_gibuu_bnb_02_90_1e38=sigma_cc_gibuu_02_90,
        sigma_tot_eff_gibuu_bnb_02_90_1e38=sigma_tot_02_90[gibuu_idx],
        p_cc_gibuu_bnb_02_90=p_cc_gibuu_02_90,
        p_cc_gibuu_rel_bound_02_90=p_cc_gibuu_rel_bnd,
        sigma_cc_gibuu_bnb_sub02_1e38=sigma_cc_gibuu_sub02,
        p_cc_eff_gibuu_bnb_sub02=p_cc_eff_gibuu_sub02,
        mean_sigma_cc_gibuu_bnb_02_90_1e38=np.float64(mean_sigma_cc_gibuu_02_90),
        mean_sigma_cc_gibuu_bnb_sub02_1e38=np.float64(mean_sigma_cc_gibuu_sub02),
        metadata_json=np.asarray(json.dumps(summary, sort_keys=True)),
    )
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[5/5] Saved world rates bundle ({summary['elapsed_s']:.1f}s) -> {out_npz}", flush=True)
    for w in per_world_details:
        extra = ""
        if w["world_index"] == gibuu_idx:
            extra = f" [CC={w['mean_sigma_cc_bnb_02_90_1e38']:.2f}, <P_CC>={w['flux_weighted_mean_p_cc_02_90']:.4f}]"
        elif not w.get("has_ar40_h5", True):
            extra = " [cross-channel C.rate_head fallback]"
        elif w.get("high_e_extrapolated"):
            extra = f" [hi-E anchored >{w['high_e_reliable_ceiling_gev']:.2f} GeV via {w['high_e_anchor_source']}]"
        print(
            f"  W{w['world_index']:02d} {w['label']:48s} | "
            f"sig_02_90={w['mean_sigma_tot_bnb_02_90_1e38']:6.2f} "
            f"sub02={w['mean_sigma_tot_bnb_sub02_1e38']:5.3f} ({w['sub02_tail_pct']:5.3f}%) "
            f"full={w['mean_sigma_tot_bnb_full_1e38']:6.2f} "
            f"rms_bnb={w['shead_vs_h5_rms_shape_bnb_weighted']:.4f}{extra}",
            flush=True,
        )


if __name__ == "__main__":
    main()
