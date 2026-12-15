"""Calibrated histogram flux-to-sigma extraction, rate metadata stamping, and bank discovery."""
from __future__ import annotations

import glob
import json
import math
from collections.abc import Mapping
from typing import Any

import h5py
import numpy as np

from .builder_rates import (
    _GEV2_TO_1E38,
    _attach_grid_abs_rate_targets,
    _extract_calibrated_flux_bank_rate,
    _extract_flat_bank_abs_rate,
)
from .channels import (
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    TARGET_INFO,
    resolve_world_energy_support,
)


def _extract_calibrated_histogram_flux_sigma(
    src_glob: str,
    proj: int,
    tgt: int,
    *,
    weight_col: str = "metadata/wght",
    split: str = "train",
    e_lo: float = 0.20,
    e_hi: float = 50.0,
    n_bins: int = 24,
    min_neff: float = 200.0,
    max_shards: int = 12,
    exposure_rtol: float = 0.02,
) -> tuple[bool, dict[str, Any] | None]:
    """Extract flux-independent binned cross sections ``sigma(E_b)`` from a calibrated ``histogram``-flux H5v2 bank.

    Uses the exact stored flux reference histogram ``/rate/reference/<ref_table_name>/{initial_p4,
    rate_ref_bin_volume, rate_ref_weight}`` together with ``/rate/normalization/integral_target`` (in
    ``GeV^-2 * flux_exposure / target``) and per-event weights ``w_i``:
      ``sigma(E_b) [10^-38 cm^2 / target] = (integral_target * W_b / W_tot) / (sum_{j in b} w_ref_j) * _GEV2_TO_1E38``.
    Strictly fails closed whenever ``absolute_calibrated != True``, ``flux_kind != 'histogram'``,
    the flux reference table is missing/mismatched vs ``exposure``, or fewer than 2 bins clear ``min_neff``.
    """
    files = sorted(glob.glob(src_glob))
    if not files:
        return False, None

    int_target_gev2: float | None = None
    exposure: float | None = None
    src_str = ""
    process_coverage = "inclusive"
    e_ref: np.ndarray | None = None
    dv_ref: np.ndarray | None = None
    w_ref: np.ndarray | None = None

    try:
        with h5py.File(files[0], "r") as f0:
            if "rate" not in f0 or "normalization" not in f0["rate"] or "groups" not in f0["rate"]:
                return False, None
            rn = f0["rate/normalization"]
            rg = f0["rate/groups"]
            n_rg = int(np.asarray(rg["flux_kind"]).size) if "flux_kind" in rg else 0
            n_rn = int(np.asarray(rn["integral_target"]).size) if "integral_target" in rn else 0
            if n_rg <= 0 or n_rn <= 0:
                return False, None

            # 1) Match exact (projectile_pdg, target_pdg_or_code) group row (essential for compound H2O/C8H8 H5s!)
            gi = -1
            tgt_all: list[int] = []
            if "projectile_pdg" in rg and "target_pdg_or_code" in rg:
                p_arr = np.asarray(rg["projectile_pdg"][:], dtype=np.int64).reshape(-1)
                t_arr = np.asarray(rg["target_pdg_or_code"][:], dtype=np.int64).reshape(-1)
                tgt_all = [int(x) for x in t_arr.tolist()]
                for idx_g in range(min(len(p_arr), len(t_arr))):
                    if int(p_arr[idx_g]) == int(proj) and int(t_arr[idx_g]) == int(tgt):
                        gi = idx_g
                        break
            elif n_rg == 1:
                gi = 0
                tgt_all = [int(tgt)]
            if gi < 0:
                return False, None

            # Match exact normalization row by group_id (or norm_group_id)
            ni = -1
            gid = int(np.asarray(rg["group_id"][:])[gi]) if "group_id" in rg else gi
            if "group_id" in rn:
                rn_gids = np.asarray(rn["group_id"][:], dtype=np.int64).reshape(-1)
                hits = np.where(rn_gids == gid)[0]
                if hits.size > 0:
                    ni = int(hits[0])
            elif "norm_group_id" in rg and "norm_group_id" in rn:
                ngid = int(np.asarray(rg["norm_group_id"][:])[gi])
                rn_ngids = np.asarray(rn["norm_group_id"][:], dtype=np.int64).reshape(-1)
                hits = np.where(rn_ngids == ngid)[0]
                if hits.size > 0:
                    ni = int(hits[0])
            elif n_rn == n_rg:
                ni = gi
            if ni < 0:
                return False, None

            # 2) Composite-target molecular purity guard: if formula_nucleons > A(tgt) * targets_per_formula_unit
            #    (e.g. H2O A_formula=18 vs O16 A=16) and rate/groups does NOT separate out any other nuclear
            #    constituent (besides tgt and atomic e- PDG 11), integral_target is molecular (O16+2H), not pure tgt!
            spec_raw = f0["rate"].attrs.get("spec_json", None)
            if spec_raw is not None and int(tgt) in TARGET_INFO:
                try:
                    spec_str = spec_raw.decode() if isinstance(spec_raw, (bytes, np.bytes_)) else str(spec_raw)
                    spec_obj = json.loads(spec_str)
                    for g_obj in spec_obj.get("groups", []):
                        if int(g_obj.get("group_id", -999)) == gid:
                            nuis_meta = g_obj.get("nuisance") or {}
                            a_form = nuis_meta.get("formula_nucleons")
                            n_t_form = nuis_meta.get("targets_per_formula_unit")
                            if a_form is not None and n_t_form is not None:
                                a_exp = int(TARGET_INFO[int(tgt)].A) * int(n_t_form)
                                if int(a_form) > a_exp:
                                    other_nuc = {t for t in tgt_all if t not in (int(tgt), 11)}
                                    if not other_nuc:
                                        return False, None
                            break
                except Exception:
                    pass

            if "absolute_calibrated" not in rn or not bool(np.asarray(rn["absolute_calibrated"])[ni]):
                return False, None
            if "absolute_calibrated" not in rg or not bool(np.asarray(rg["absolute_calibrated"])[gi]):
                return False, None
            fk_raw = np.asarray(rg["flux_kind"])[gi] if "flux_kind" in rg else b""
            fk = fk_raw.decode() if isinstance(fk_raw, (bytes, np.bytes_)) else str(fk_raw)
            if fk.strip().lower() != "histogram":
                return False, None
            if "ref_table_name" not in rg or "reference" not in f0["rate"]:
                return False, None
            ref_raw = np.asarray(rg["ref_table_name"])[gi]
            ref_name = ref_raw.decode() if isinstance(ref_raw, (bytes, np.bytes_)) else str(ref_raw)
            if ref_name not in f0["rate/reference"]:
                return False, None
            ref_g = f0["rate/reference"][ref_name]
            if not all(k in ref_g for k in ("initial_p4", "rate_ref_bin_volume", "rate_ref_weight")):
                return False, None
            e_ref = np.asarray(ref_g["initial_p4"][:, 0, 0], dtype=np.float64)
            dv_ref = np.asarray(ref_g["rate_ref_bin_volume"][:], dtype=np.float64)
            w_ref = np.asarray(ref_g["rate_ref_weight"][:], dtype=np.float64)
            if e_ref.ndim != 1 or e_ref.size < 4 or dv_ref.shape != e_ref.shape or w_ref.shape != e_ref.shape:
                return False, None

            int_target_gev2 = float(np.asarray(rn["integral_target"])[ni])
            exposure = float(np.asarray(rn["exposure"])[ni])
            if not (math.isfinite(int_target_gev2) and int_target_gev2 > 0.0 and math.isfinite(exposure) and exposure > 0.0):
                return False, None
            w_ref_sum = float(np.sum(w_ref[np.isfinite(w_ref) & (w_ref > 0.0)]))
            if not (math.isfinite(w_ref_sum) and w_ref_sum > 0.0):
                return False, None
            if abs(w_ref_sum - exposure) / max(exposure, 1e-300) > float(exposure_rtol):
                return False, None

            if "source" in rn:
                s0 = np.asarray(rn["source"])[ni]
                src_str = s0.decode() if isinstance(s0, (bytes, np.bytes_)) else str(s0)
            if "exposure_domain_json" in rg:
                ed0 = np.asarray(rg["exposure_domain_json"])[gi]
                ed_s = ed0.decode() if isinstance(ed0, (bytes, np.bytes_)) else str(ed0)
                try:
                    ed_obj = json.loads(ed_s)
                    pc = str(ed_obj.get("process_coverage", "inclusive")).strip()
                    if pc.lower() in ("cc_only", "cc"):
                        process_coverage = "CC_only"
                    else:
                        process_coverage = "inclusive"
                except Exception:
                    pass
    except Exception:
        return False, None

    if e_ref is None or dv_ref is None or w_ref is None or int_target_gev2 is None or exposure is None:
        return False, None

    # Sort reference histogram bins by energy and construct bin edges
    order_ref = np.argsort(e_ref)
    e_ref = e_ref[order_ref]
    dv_ref = dv_ref[order_ref]
    w_ref = w_ref[order_ref]
    edges_ref = np.concatenate([[e_ref[0] - 0.5 * dv_ref[0]], e_ref + 0.5 * dv_ref])

    # 3) Non-uniform reference bin-width guard (e.g. T2KND FlatTree_FLUX where dv jumps 20x at E=10 GeV
    #    from 0.05 -> 1.0 GeV while the generator sampled counts-per-bin): restrict calibrated extraction
    #    strictly to the primary contiguous uniform-dv flux body!
    pos_w = (w_ref > 0.0) & np.isfinite(dv_ref) & (dv_ref > 0.0)
    if not np.any(pos_w):
        return False, None
    dv_peak = float(dv_ref[int(np.argmax(np.where(pos_w, w_ref, -1.0)))])
    uniform_dv_mask = np.isfinite(dv_ref) & (np.abs(dv_ref - dv_peak) <= 0.05 * max(dv_peak, 1e-12))
    e_uniform_hi = float(e_hi)
    # Clamp strictly below the first bin-width jump above the flux peak
    peak_idx = int(np.argmax(np.where(pos_w, w_ref, -1.0)))
    bad_after_peak = np.where(~uniform_dv_mask & (np.arange(e_ref.size) > peak_idx))[0]
    if bad_after_peak.size > 0:
        jump_idx = int(bad_after_peak[0])
        e_uniform_hi = min(e_uniform_hi, float(edges_ref[jump_idx]))

    # Accumulate weighted energy histogram over up to max_shards train files (exact channel filter)
    n_ref = int(e_ref.size)
    w_hist = np.zeros(n_ref, dtype=np.float64)
    w2_hist = np.zeros(n_ref, dtype=np.float64)
    w_tot = 0.0
    n_used = 0
    for fp in files[: max(1, int(max_shards))]:
        try:
            with h5py.File(fp, "r") as f:
                if split not in f or "initial_p4" not in f[split] or "initial_pdg" not in f[split]:
                    continue
                g = f[split]
                ip = np.asarray(g["initial_pdg"][:], dtype=np.int64)
                ch_m = (ip[:, 0] == int(proj)) & (ip[:, 1] == int(tgt))
                if not np.any(ch_m):
                    continue
                e_ev = np.asarray(g["initial_p4"][:, 0, 0], dtype=np.float64)[ch_m]
                if weight_col in g:
                    w_ev = np.asarray(g[weight_col][:], dtype=np.float64)[ch_m]
                elif "metadata/wght" in g:
                    w_ev = np.asarray(g["metadata/wght"][:], dtype=np.float64)[ch_m]
                else:
                    w_ev = np.ones_like(e_ev)
                ok_ev = np.isfinite(e_ev) & np.isfinite(w_ev) & (w_ev > 0.0) & (e_ev > 0.0)
                if not np.any(ok_ev):
                    continue
                e_ev = e_ev[ok_ev]
                w_ev = w_ev[ok_ev]
                w_tot += float(np.sum(w_ev))
                n_used += int(e_ev.size)
                idx = np.clip(np.searchsorted(edges_ref, e_ev, side="right") - 1, 0, n_ref - 1)
                np.add.at(w_hist, idx, w_ev)
                np.add.at(w2_hist, idx, w_ev * w_ev)
        except Exception:
            continue

    if w_tot <= 0.0 or n_used < int(min_neff):
        return False, None

    # Rebin onto log-spaced bins covering [max(0.20, e_lo), min(e_uniform_hi, max populated uniform ref energy)]
    pos_ref = (
        (w_ref > 0.0)
        & (w_hist > 0.0)
        & uniform_dv_mask
        & (e_ref >= max(0.20, float(e_lo)))
        & (e_ref < float(e_uniform_hi))
    )
    if not np.any(pos_ref):
        return False, None
    b_lo = max(0.20, float(e_lo), float(e_ref[pos_ref].min()))
    b_hi = min(float(e_uniform_hi), float(e_ref[pos_ref].max()) + 0.5 * float(dv_ref[pos_ref][-1]))
    if b_hi <= b_lo * 1.10:
        return False, None
    n_b_eff = max(6, min(int(n_bins), int(round(8.0 * math.log(b_hi / b_lo)))))
    c_edges = np.geomspace(b_lo, b_hi, n_b_eff + 1, dtype=np.float64)

    e_out: list[float] = []
    lsig_out: list[float] = []
    stat_out: list[float] = []
    neff_out: list[float] = []
    for bi in range(n_b_eff):
        lo_i, hi_i = float(c_edges[bi]), float(c_edges[bi + 1])
        m = (e_ref >= lo_i) & (e_ref < hi_i) & (w_ref > 0.0) & uniform_dv_mask & (e_ref < float(e_uniform_hi))
        if bi == n_b_eff - 1:
            m = (e_ref >= lo_i) & (e_ref <= hi_i) & (w_ref > 0.0) & uniform_dv_mask & (e_ref < float(e_uniform_hi))
        if not np.any(m):
            continue
        fb = float(np.sum(w_ref[m]))
        wb = float(np.sum(w_hist[m]))
        w2b = float(np.sum(w2_hist[m]))
        if fb <= 0.0 or wb <= 0.0 or w2b <= 0.0:
            continue
        neff = (wb * wb) / w2b
        if neff < float(min_neff):
            continue
        e_mean = float(np.sum(e_ref[m] * w_ref[m]) / fb)
        if not (float(e_lo) <= e_mean < float(e_uniform_hi)):
            continue
        sig_1e38 = (int_target_gev2 * (wb / w_tot) / fb) * _GEV2_TO_1E38
        if not (math.isfinite(sig_1e38) and sig_1e38 > 0.0):
            continue
        e_out.append(e_mean)
        lsig_out.append(math.log(sig_1e38))
        stat_out.append(1.0 / math.sqrt(neff))
        neff_out.append(neff)

    if len(e_out) < 2:
        return False, None

    # Inverse-variance normalized bin weights with a 0.4% systematic floor (statistically optimal!)
    iv = np.asarray([1.0 / (s * s + 0.004 * 0.004) for s in stat_out], dtype=np.float64)
    w_norm = (iv / np.sum(iv)).tolist()
    csb = dict(
        e_gev=e_out,
        log_sigma_1e38=lsig_out,
        sigma_stat_log=stat_out,
        weights=w_norm,
        neff=[round(x, 1) for x in neff_out],
        process_coverage=process_coverage,
        n_bins=len(e_out),
        e_min=float(min(e_out)),
        e_max=float(max(e_out)),
        n_events_used=int(n_used),
        source=src_str,
        flux_kind="histogram",
    )
    return True, csb


def audit_high_e_rate_coverage(
    registry_or_plan: Mapping[str, Any],
    *,
    threshold_gev: float = 10.0,
    fail_if_missing: bool = True,
) -> dict[str, Any]:
    """Fail-closed audit preventing unsupervised >10 GeV ``RateHeadM2`` high-E training regimes.

    Whenever ``allow_high_e_beyond_9_gev`` (``e_hi > threshold_gev``) has active worlds covering
    ``> threshold_gev``, verifies that at least one active world above ``threshold_gev`` carries
    ``has_abs_rate == True`` supervision (e.g. calibrated ``flux_rate_bins`` or ``grid``/``stock``).
    """
    from .composition import resolve_world_rate_spec

    e_hi = float(registry_or_plan.get("e_hi", DEFAULT_E_HI))
    allow_hi = bool(registry_or_plan.get("allow_high_e_beyond_9_gev", False)) or (e_hi > MAX_ALLOWED_E_HI + 1e-12)
    high_e_worlds: list[dict[str, Any]] = []
    high_e_abs_worlds: list[dict[str, Any]] = []
    for wi, w in enumerate(registry_or_plan.get("worlds", [])):
        if bool(w.get("held_out", False)) or bool(w.get("dial_world", False)) or float(w.get("share", 0.0) or 0.0) <= 0.0:
            continue
        st = w.get("s_term") or {}
        sup = st.get("support") or (st.get("flux") or {}).get("support") or (st.get("grid") or {}).get("support") or []
        csb = st.get("cal_sigma_bins") or w.get("cal_sigma_bins")
        hi_csb = float(csb.get("e_max", 0.0) or 0.0) if isinstance(csb, dict) else 0.0
        hi_w = max([float(x) for x in sup] + [hi_csb], default=float(w.get("e_hi_w", 0.0) or 0.0))
        if hi_w > float(threshold_gev) + 1e-6:
            sp = resolve_world_rate_spec(w)
            rec = dict(world_idx=wi, channel=w.get("channel"), tag=w.get("tag"), hi_gev=hi_w, kind=sp["kind"], has_abs_rate=sp["has_abs_rate"])
            high_e_worlds.append(rec)
            if sp["has_abs_rate"]:
                high_e_abs_worlds.append(rec)

    summary = dict(
        allow_high_e=allow_hi,
        e_hi=e_hi,
        threshold_gev=float(threshold_gev),
        n_high_e_worlds=len(high_e_worlds),
        n_high_e_abs_rate_worlds=len(high_e_abs_worlds),
        high_e_abs_rate_channels=sorted({str(r["channel"]) for r in high_e_abs_worlds}),
        ok=(not allow_hi) or (e_hi <= float(threshold_gev) + 1e-6) or (len(high_e_worlds) == 0) or (len(high_e_abs_worlds) > 0),
    )
    if fail_if_missing and not summary["ok"]:
        raise ValueError(
            f"High-E rate coverage audit FAILED: e_hi={e_hi} GeV has {len(high_e_worlds)} active world(s) "
            f"above {threshold_gev} GeV, but ZERO have has_abs_rate=True supervision! "
            "Stamp calibrated flux_rate_bins (absolute_calibrated H5 /rate/normalization) so RateHeadM2 "
            "is never trained blindly above 10 GeV."
        )
    return summary


def stamp_world_abs_rate_metadata(
    world: dict[str, Any],
    *,
    inspect_h5: bool = True,
    default_e_lo: float = DEFAULT_E_LO,
    default_e_hi: float = DEFAULT_E_HI,
) -> dict[str, Any]:
    """Populate explicit ``has_abs_rate`` and rate targets on a world dict (in place) per normalized-data contract."""
    st = dict(world.get("s_term") or {})
    world["s_term"] = st
    mode = str(st.get("mode", world.get("s_mode", "off")))
    normalized_only = bool(world.get("normalized_only", False)) or bool(st.get("normalized_only", False))
    held_out = bool(world.get("held_out", False))
    dial_world = bool(world.get("dial_world", False))

    is_cc_off = (mode == "off") and (str(world.get("selection", "incl")).lower() == "cc")
    if held_out or dial_world or normalized_only or (world.get("has_abs_rate") is False) or (mode == "off" and not is_cc_off):
        world["has_abs_rate"] = False
        world["rate_total_1e38"] = None
        world["log_rate_total_1e38"] = None
        st["has_abs_rate"] = False
        st.pop("rate_total_1e38", None)
        st.pop("log_rate_total_1e38", None)
        st.pop("flux_rate_bins", None)
        st.pop("cal_sigma_bins", None)
        if isinstance(st.get("grid"), dict) and (held_out or normalized_only):
            st["grid"]["has_abs_rate"] = False
        return world

    if mode == "flux_tilt" or is_cc_off:
        # Calibrated known-flux banks (analytic uniform/power_law -> flux_rate_bins) OR calibrated
        # histogram-flux experiment banks with verified /rate/reference flux table (-> cal_sigma_bins,
        # supporting both inclusive CC+NC and CC-only GiBUU via log_pcc); all uncalibrated / normalized_only
        # banks strictly fail closed to has_abs_rate=False.
        frb = st.get("flux_rate_bins") or world.get("flux_rate_bins")
        if mode == "flux_tilt" and isinstance(frb, dict) and frb.get("rate_total_1e38") is not None:
            rt_f = float(frb["rate_total_1e38"])
            if math.isfinite(rt_f) and rt_f > 0.0:
                world["has_abs_rate"] = True
                world["rate_total_1e38"] = rt_f
                world["log_rate_total_1e38"] = math.log(rt_f)
                st["has_abs_rate"] = True
                st["rate_total_1e38"] = rt_f
                st["log_rate_total_1e38"] = math.log(rt_f)
                st["flux_rate_bins"] = frb
                return world
        csb = st.get("cal_sigma_bins") or world.get("cal_sigma_bins")
        if isinstance(csb, dict) and csb.get("e_gev") and csb.get("log_sigma_1e38"):
            world["has_abs_rate"] = True
            st["has_abs_rate"] = True
            st["cal_sigma_bins"] = csb
            return world
        src = world.get("source") or {}
        if inspect_h5 and src.get("glob"):
            sup_f = (st.get("flux") or {}).get("support") or st.get("support")
            if isinstance(sup_f, (list, tuple)) and len(sup_f) >= 2:
                e_lo_f, e_hi_f = float(sup_f[0]), float(sup_f[1])
            else:
                e_lo_f = float(world.get("e_lo_w", default_e_lo))
                e_hi_f = float(world.get("e_hi_w", default_e_hi))
            if mode == "flux_tilt":
                ok_f, frb_out = _extract_calibrated_flux_bank_rate(
                    str(src["glob"]),
                    int(world["projectile"]),
                    int(world["target"]),
                    weight_col=str(src.get("weight_col", "rate/rate_event_weight")),
                    split="train",
                    e_lo=e_lo_f,
                    e_hi=e_hi_f,
                )
                if ok_f and frb_out is not None:
                    rt_f = float(frb_out["rate_total_1e38"])
                    world["has_abs_rate"] = True
                    world["rate_total_1e38"] = rt_f
                    world["log_rate_total_1e38"] = math.log(rt_f)
                    st["has_abs_rate"] = True
                    st["rate_total_1e38"] = rt_f
                    st["log_rate_total_1e38"] = math.log(rt_f)
                    st["flux_rate_bins"] = frb_out
                    return world
            ok_h, csb_out = _extract_calibrated_histogram_flux_sigma(
                str(src["glob"]),
                int(world["projectile"]),
                int(world["target"]),
                weight_col=str(src.get("weight_col", "metadata/wght")),
                split="train",
                e_lo=e_lo_f,
                e_hi=e_hi_f,
            )
            if ok_h and csb_out is not None:
                if is_cc_off:
                    csb_out["process_coverage"] = "CC_only"
                world["has_abs_rate"] = True
                st["has_abs_rate"] = True
                st["cal_sigma_bins"] = csb_out
                return world
        world["has_abs_rate"] = False
        world["rate_total_1e38"] = None
        world["log_rate_total_1e38"] = None
        st["has_abs_rate"] = False
        st.pop("rate_total_1e38", None)
        st.pop("log_rate_total_1e38", None)
        st.pop("flux_rate_bins", None)
        st.pop("cal_sigma_bins", None)
        return world

    if mode in ("grid", "grid_cc"):
        grid = dict(st.get("grid") or {})
        st["grid"] = _attach_grid_abs_rate_targets(grid, int(world["target"]))
        ok = bool(st["grid"].get("has_abs_rate", False))
        world["has_abs_rate"] = ok
        world["rate_total_1e38"] = st["grid"].get("rate_total_1e38") if ok else None
        world["log_rate_total_1e38"] = st["grid"].get("log_rate_total_1e38") if ok else None
        st["has_abs_rate"] = ok
        st["rate_total_1e38"] = world["rate_total_1e38"]
        st["log_rate_total_1e38"] = world["log_rate_total_1e38"]
        return world

    # stock / weighted continuous-energy worlds: prefer unified multi-bin flux_rate_bins
    # (identical supervision to calibrated flux_tilt banks across all energy slices); fall back
    # to scalar rate_total_1e38 only when multi-bin extraction is unavailable (e.g. legacy
    # source_files-only banks or inspect_h5=False).
    frb_existing = st.get("flux_rate_bins") or world.get("flux_rate_bins")
    if isinstance(frb_existing, dict) and frb_existing.get("rate_total_1e38") is not None:
        rt_f = float(frb_existing["rate_total_1e38"])
        if math.isfinite(rt_f) and rt_f > 0.0:
            lrt_f = math.log(rt_f)
            world["has_abs_rate"] = True
            world["rate_total_1e38"] = rt_f
            world["log_rate_total_1e38"] = lrt_f
            st["has_abs_rate"] = True
            st["rate_total_1e38"] = rt_f
            st["log_rate_total_1e38"] = lrt_f
            st["flux_rate_bins"] = frb_existing
            return world

    src = world.get("source") or {}
    if inspect_h5 and src.get("glob"):
        sup_s = st.get("support")
        if isinstance(sup_s, (list, tuple)) and len(sup_s) >= 2:
            e_lo_w, e_hi_w = float(sup_s[0]), float(sup_s[1])
        elif float(default_e_hi) <= MAX_ALLOWED_E_HI + 1e-12:
            e_lo_w, e_hi_w = resolve_world_energy_support(
                world, default_e_lo=default_e_lo, default_e_hi=default_e_hi
            )
        else:
            e_lo_w = max(float(default_e_lo), float(world.get("e_lo_w", default_e_lo)))
            e_hi_w = min(float(default_e_hi), float(world.get("e_hi_w", default_e_hi)))
        ok_f, frb_out = _extract_calibrated_flux_bank_rate(
            str(src["glob"]),
            int(world["projectile"]),
            int(world["target"]),
            weight_col=str(src.get("weight_col", "metadata/wght")),
            split="train",
            e_lo=e_lo_w,
            e_hi=e_hi_w,
        )
        if ok_f and frb_out is not None:
            rt_f = float(frb_out["rate_total_1e38"])
            lrt_f = math.log(rt_f)
            world["has_abs_rate"] = True
            world["rate_total_1e38"] = rt_f
            world["log_rate_total_1e38"] = lrt_f
            st["has_abs_rate"] = True
            st["rate_total_1e38"] = rt_f
            st["log_rate_total_1e38"] = lrt_f
            st["flux_rate_bins"] = frb_out
            return world

    rt_explicit = world.get("rate_total_1e38", st.get("rate_total_1e38", None))
    if rt_explicit is not None:
        rt_f = float(rt_explicit)
        if math.isfinite(rt_f) and rt_f > 0.0:
            lrt_f = math.log(rt_f)
            world["has_abs_rate"] = True
            world["rate_total_1e38"] = rt_f
            world["log_rate_total_1e38"] = lrt_f
            st["has_abs_rate"] = True
            st["rate_total_1e38"] = rt_f
            st["log_rate_total_1e38"] = lrt_f
            return world
        world["has_abs_rate"] = False
        world["rate_total_1e38"] = None
        world["log_rate_total_1e38"] = None
        st["has_abs_rate"] = False
        return world

    if inspect_h5 and src.get("glob"):
        if float(default_e_hi) <= MAX_ALLOWED_E_HI + 1e-12:
            e_lo_w, e_hi_w = resolve_world_energy_support(
                world, default_e_lo=default_e_lo, default_e_hi=default_e_hi
            )
        else:
            e_lo_w = max(float(default_e_lo), float(world.get("e_lo_w", default_e_lo)))
            e_hi_w = min(float(default_e_hi), float(world.get("e_hi_w", default_e_hi)))
        ok, rt_v, lrt_v = _extract_flat_bank_abs_rate(
            str(src["glob"]),
            int(world["projectile"]),
            int(world["target"]),
            weight_col=str(src.get("weight_col", "metadata/wght")),
            split="train",
            e_lo=e_lo_w,
            e_hi=e_hi_w,
        )
        world["has_abs_rate"] = ok
        world["rate_total_1e38"] = rt_v
        world["log_rate_total_1e38"] = lrt_v
        st["has_abs_rate"] = ok
        if ok:
            st["rate_total_1e38"] = rt_v
            st["log_rate_total_1e38"] = lrt_v
        return world

    world["has_abs_rate"] = False
    world["rate_total_1e38"] = None
    world["log_rate_total_1e38"] = None
    st["has_abs_rate"] = False
    return world


