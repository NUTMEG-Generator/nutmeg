"""Absolute cross-section rate extraction and default campaign constants for M2 shard building."""
from __future__ import annotations

import glob
import json
import math
from collections.abc import Mapping
from typing import Any

import h5py
import numpy as np

from .channels import (
    DEFAULT_CHANNEL_ROWS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    TARGET_INFO,
)
from .config import resolve_work_dir

LEGACY_GENIE_E_HI_CAP = 8.0
HIGH_E_NEXTLEG_MAX_E_HI = 50.0

# Canonical High-E_nu Next-Leg supplement banks (generated with >=100 GeV >=1000-knot splines)
# (channel, tag_suffix, dir_glob_pattern, name, release, tune, s_mode, e_lo_w, e_hi_w_or_none, weight_col, share, flux_kind)
HIGH_E_SUPPLEMENT_SPECS: tuple[tuple[Any, ...], ...] = (
    # Priority 1: Core GENIE + no_res
    ("nu14_Ar40", "tuneA_highe_8to10", "p1_numu_Ar40_G18_10a_02_11a_8to10GeV_flat", "GENIE", "ours-G18_10a_02_11a-bank", "G18_10a_02_11a", "stock", 8.0, 10.0, "rate/rate_event_weight", 0.045, "uniform"),
    ("nu14_Ar40", "tuneA_highe_invE", "p1_numu_Ar40_G18_10a_02_11a_10to*GeV_invE", "GENIE", "ours-G18_10a_02_11a-bank", "G18_10a_02_11a", "flux_tilt", 10.0, None, "rate/rate_event_weight", 0.035, "inv_e"),
    ("nu14_C12", "tuneA_highe_8to10", "p1_numu_C12_G18_10a_02_11a_8to10GeV_flat", "GENIE", "ours-G18_10a_02_11a-bank", "G18_10a_02_11a", "stock", 8.0, 10.0, "rate/rate_event_weight", 0.035, "uniform"),
    ("nu14_C12", "tuneA_highe_invE", "p1_numu_C12_G18_10a_02_11a_10to*GeV_invE", "GENIE", "ours-G18_10a_02_11a-bank", "G18_10a_02_11a", "flux_tilt", 10.0, None, "rate/rate_event_weight", 0.025, "inv_e"),
    ("nu14_Ar40", "no_res_highe_8to10", "p1_numu_Ar40_G18_10a_no_res_8to10GeV_flat", "GENIE", "ours-G18_10a_02_11a-bank", "G18_10a_no_res", "weighted", 8.0, 10.0, "metadata/wght", 0.020, "uniform"),
    ("nu14_Ar40", "no_res_highe_invE", "p1_numu_Ar40_G18_10a_no_res_10to*GeV_invE", "GENIE", "ours-G18_10a_02_11a-bank", "G18_10a_no_res", "flux_tilt", 10.0, None, "metadata/wght", 0.015, "inv_e"),
    # Priority 2: AR23_20i & G21_11a (SuSAv2) T1 diversity above 8 GeV
    ("nu14_Ar40", "ar23_20i_highe_8to10", "p2_numu_Ar40_AR23_20i_00_000_8to10GeV_flat", "GENIE", "3.4.0", "AR23_20i_00_000", "stock", 8.0, 10.0, "rate/rate_event_weight", 0.025, "uniform"),
    ("nu14_Ar40", "ar23_20i_highe_invE", "p2_numu_Ar40_AR23_20i_00_000_10to*GeV_invE", "GENIE", "3.4.0", "AR23_20i_00_000", "flux_tilt", 10.0, None, "rate/rate_event_weight", 0.025, "inv_e"),
    ("nu14_C12", "ar23_20i_highe_8to10", "p2_numu_C12_AR23_20i_00_000_8to10GeV_flat", "GENIE", "3.4.0", "AR23_20i_00_000", "stock", 8.0, 10.0, "rate/rate_event_weight", 0.025, "uniform"),
    ("nu14_C12", "ar23_20i_highe_invE", "p2_numu_C12_AR23_20i_00_000_10to*GeV_invE", "GENIE", "3.4.0", "AR23_20i_00_000", "flux_tilt", 10.0, None, "rate/rate_event_weight", 0.025, "inv_e"),
    ("nu14_Ar40", "g21_11a_susa_highe_8to10", "p2_numu_Ar40_G21_11a_00_000_8to10GeV_flat", "GENIE", "3.4.0", "G21_11a_00_000", "stock", 8.0, 10.0, "rate/rate_event_weight", 0.025, "uniform"),
    ("nu14_Ar40", "g21_11a_susa_highe_invE", "p2_numu_Ar40_G21_11a_00_000_10to*GeV_invE", "GENIE", "3.4.0", "G21_11a_00_000", "flux_tilt", 10.0, None, "rate/rate_event_weight", 0.025, "inv_e"),
    ("nu14_C12", "g21_11a_susa_highe_8to10", "p2_numu_C12_G21_11a_00_000_8to10GeV_flat", "GENIE", "3.4.0", "G21_11a_00_000", "stock", 8.0, 10.0, "rate/rate_event_weight", 0.025, "uniform"),
    ("nu14_C12", "g21_11a_susa_highe_invE", "p2_numu_C12_G21_11a_00_000_10to*GeV_invE", "GENIE", "3.4.0", "G21_11a_00_000", "flux_tilt", 10.0, None, "rate/rate_event_weight", 0.025, "inv_e"),
)

# Default NERSC data roots (override via env for other sites)
_WORK_ROOT = str(resolve_work_dir())
DEFAULT_DATA_ROOT = f"{_WORK_ROOT}/data"
DEFAULT_NUISANCE_ROOT = f"{DEFAULT_DATA_ROOT}/nuisance_iop_review_h5v2_20261116"
DEFAULT_GENIE_AR_ROOT = f"{DEFAULT_DATA_ROOT}/current_gst_v2_recoilfix_003a446bd444_20261030/eos_project/numu_Ar40"
DEFAULT_GENIE_C_ROOT = f"{DEFAULT_DATA_ROOT}/campaigns/carbon_matched_argon_20261108/numu_C12_nominal/h5_shards_1M_v2"
DEFAULT_DIAL_ROOT = f"{_WORK_ROOT}/runs/zprime_front_e/m2_data/zprw_multidial_20261123/h5_v2"
DEFAULT_DIAL_TABLE = f"{_WORK_ROOT}/runs/zprime_front_e/m2_data/dial_table.npz"
DEFAULT_DIAL_SIDECAR = f"{_WORK_ROOT}/runs/zprime_front_e/m2_data/zprw_multidial_20261123/h5_v2/reweight_weights.h5"
DEFAULT_STREAM_A_AR40_ROOT = f"{DEFAULT_DATA_ROOT}/ar40_stream_a_20261203"
DEFAULT_STREAM_A_NUISANCE_ROOT = f"{DEFAULT_DATA_ROOT}/nuisance_stream_a_unseen_h5v2_20261203"

# Tunes strictly excluded from Stream A training (preserved as clean OOD benchmarks)
STREAM_A_EXCLUDED_OOD_TUNES = frozenset(
    {
        "G18_10a_hf_qel",
        "NEUT592",
        "NUWROv25.11.1",
        "5.9.2",
        "25.11.1",
    }
)

# Permanently excluded upstream corrupted banks (Stream A §8 audit: 2.13x FlatTree_FLUX corruption + CC-only)
STREAM_A_EXCLUDED_CORRUPTED_GENS = frozenset({"NUWRO_Pittsburgh2019", "pitt_nuwro"})

# Rebalanced channel weights & row budgets for Stream A bundled campaign (sum == 1.0)
STREAM_A_CHANNEL_WEIGHTS: dict[str, float] = {
    "nu14_Ar40": 0.300,
    "nu-14_Ar40": 0.060,
    "nu12_Ar40": 0.060,
    "nu-12_Ar40": 0.060,
    "nu14_C12": 0.060,
    "nu-14_C12": 0.060,
    "nu12_C12": 0.060,
    "nu-12_C12": 0.060,
    "nu14_O16": 0.045,
    "nu-14_O16": 0.045,
    "nu12_O16": 0.045,
    "nu-12_O16": 0.045,
    "nu14_p": 0.030,
    "nu-14_p": 0.030,
    "nu12_p": 0.015,
    "nu-12_p": 0.015,
    "nu14_n": 0.005,
    "nu-14_n": 0.005,
}

STREAM_A_CHANNEL_ROWS: dict[str, int] = {
    **DEFAULT_CHANNEL_ROWS,
    "nu14_Ar40": 20_000_000,
    "nu14_C12": 3_500_000,
    "nu-14_C12": 3_500_000,
    "nu12_C12": 3_500_000,
    "nu-12_C12": 3_500_000,
}

# Unseen NUISANCE configurations added by --campaign-profile stream_a_v2
# (Explicitly omits OOD holdouts NEUT592 & NUWROv25.11.1 AND permanently skips flux-corrupted
# NUWRO_Pittsburgh2019 per Stream A §8 audit. Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a is
# strictly CC-only and MUST be tagged selection="cc" for exact option3 CC-conditioning, never "incl".)
STREAM_A_UNSEEN_GENS = [
    # (gtag, name, release, tune, dir_name, sample_subdir, selection)
    ("pitt_g18_02a", "GENIE", "3.0.6", "G18_02a_02_11a", "GENIEv3_G18_02a_02_11a", "experiment", "cc"),
    ("ar23_20i", "GENIE", "3.4.0", "AR23_20i_00_000", "GENIEv3_AR23_20i_00_000", "experiment", "incl"),
    ("g21_11a_susa", "GENIE", "3.4.0", "G21_11a_00_000", "GENIEv3_G21_11a_00_000", "experiment", "incl"),
    ("nuwro_sf", "NuWro", "19.02.2", "SF", "NUWRO_SF", "experiment", "incl"),
    ("pitt_neut", "NEUT", "5.4.0", "Pittsburgh2019", "NEUT_Pittsburgh2019", "experiment", "incl"),
]

# Unseen NUISANCE experiment bank names by channel (checked in order; ALL matching banks for a gen/channel are included)
STREAM_A_UNSEEN_BANKS_BY_CHANNEL: dict[str, list[str]] = {
    "nu14_Ar40": [
        "MicroBooNE_numu_Ar40",
        "MicroBooNE_FHC_numu_Ar40",
    ],
    "nu-14_Ar40": [
        "MicroBooNE_numubar_Ar40",
        "MicroBooNE_FHC_numubar_Ar40",
        "MicroBooNE_RHC_numubar_Ar40",
    ],
    "nu14_C12": [
        "T2KND_FHC_NC1pi_postfit_numu_CH",
        "MINERvA_numu_CH",
        "MINERvA_FHC_numu_CH",
        "MINERvA_LE_FHC_numu_CH",
        "T2KND280_numu_CH",
        "T2K_numu_CH",
        "T2K_FHC_numu_CH",
    ],
    "nu-14_C12": [
        "T2KND_FHC_NC1pi_postfit_numubar_CH",
        "MINERvA_numubar_CH",
        "MINERvA_RHC_numubar_CH",
        "T2KND280_numubar_CH",
        "T2K_numubar_CH",
        "T2K_RHC_numubar_CH",
    ],
    "nu12_C12": [
        "T2KND_FHC_NC1pi_postfit_nue_CH",
    ],
    "nu-12_C12": [
        "T2KND_FHC_NC1pi_postfit_nuebar_CH",
    ],
    "nu14_p": [
        "T2KND_FHC_NC1pi_postfit_numu_CH",
        "MINERvA_numu_CH",
        "MINERvA_FHC_numu_CH",
        "MINERvA_LE_FHC_numu_CH",
        "T2KND280_numu_CH",
        "T2K_numu_CH",
        "T2K_FHC_numu_CH",
    ],
    "nu-14_p": [
        "T2KND_FHC_NC1pi_postfit_numubar_CH",
        "MINERvA_numubar_CH",
        "MINERvA_RHC_numubar_CH",
        "T2KND280_numubar_CH",
        "T2K_numubar_CH",
        "T2K_RHC_numubar_CH",
    ],
    "nu12_p": [
        "T2KND_FHC_NC1pi_postfit_nue_CH",
    ],
    "nu-12_p": [
        "T2KND_FHC_NC1pi_postfit_nuebar_CH",
    ],
}

HARMONISE_BY_GEN = {
    "GENIE": ["mass_shell"],
    "NEUT": ["neutral_kaon", "eta_decay", "mass_shell"],
    "NuWro": ["neutral_kaon", "mass_shell"],
    "GiBUU": ["neutral_kaon", "mass_shell"],
}

# All 9 NUISANCE generator configurations
NUISANCE_GENS = [
    # (gtag, name, release, tune, dir_name, has_mono, weighted, selection)
    ("nuis_g18_10a", "GENIE", "3.2.0", "G18_10a_NUISANCE", "GENIEv3_G18_10a_00_000", True, False, "incl"),
    ("nuis_g18_10b", "GENIE", "3.2.0", "G18_10b_NUISANCE", "GENIEv3_G18_10b_00_000", False, False, "incl"),
    ("nuis_g18_10c", "GENIE", "3.2.0", "G18_10c_NUISANCE", "GENIEv3_G18_10c_00_000", False, False, "incl"),
    ("nuis_crpa21", "GENIE", "3.2.0", "CRPA21_04a", "GENIEv3_CRPA21_04a_00_000", True, False, "incl"),
    ("neut580", "NEUT", "5.8.0", "default", "NEUT580", True, False, "incl"),
    ("neutdcc", "NEUT", "5.8.0", "DCC", "NEUTDCC", True, False, "incl"),
    ("nuwro19", "NuWro", "19.02.2", "LFG_RPA", "NUWRO_LFGRPA", True, False, "incl"),
    ("nuwro25", "NuWro", "25.3.1", "default", "NUWROv25.3.1", True, False, "incl"),
    ("gibuu", "GiBUU", "2025p1", "default", "GiBUU", True, True, "cc"),
]

# Preferred experiment bank(s) per channel (checked in order of availability per generator)
EXP_BANKS_BY_CHANNEL: dict[str, list[str]] = {
    "nu14_Ar40": ["DUNEND_FHC_numu_Ar40"],
    "nu-14_Ar40": ["DUNEND_RHC_numubar_Ar40"],
    "nu12_Ar40": ["DUNEND_FHC_nue_Ar40"],
    "nu-12_Ar40": ["DUNEND_RHC_nuebar_Ar40"],
    "nu14_C12": ["DUNEND_FHC_numu_C12", "DUNEND_FHC_numu_C8H8", "NuMIME_FHC_numu_C8H8", "NuMILE_FHC_numu_C8H8"],
    "nu-14_C12": ["DUNEND_RHC_numubar_C12", "DUNEND_RHC_numubar_C8H8", "NuMIME_RHC_numubar_C8H8", "NuMILE_RHC_numubar_C8H8"],
    "nu12_C12": [],  # Covered by monoenergetic for 7 configs; no pure nue C12 exp bank in NUISANCE
    "nu-12_C12": [],
    "nu14_O16": ["T2KND_FHC_numu_O16", "T2KND_FHC_numu_H2O"],
    "nu-14_O16": ["T2KND_RHC_numubar_O16", "T2KND_RHC_numubar_H2O"],
    "nu12_O16": ["T2KSK_osc_RHC_nue_H2O"],
    "nu-12_O16": ["T2KSK_osc_RHC_nuebar_H2O"],
    "nu14_p": ["DUNEND_FHC_numu_proton", "DUNEND_FHC_numu_C8H8", "T2KND_FHC_numu_H2O"],
    "nu-14_p": ["DUNEND_RHC_numubar_proton", "DUNEND_RHC_numubar_C8H8", "T2KND_RHC_numubar_H2O"],
    "nu12_p": ["T2KSK_osc_RHC_nue_H2O"],
    "nu-12_p": ["T2KSK_osc_RHC_nuebar_H2O"],
    "nu14_n": ["DUNEND_FHC_numu_neutron"],
    "nu-14_n": ["DUNEND_RHC_numubar_neutron"],
}


def _read_one_h5_sf(f: str) -> list[tuple[str, dict]]:
    rows = []
    with h5py.File(f, "r") as h:
        sf = h["source_files"]
        paths = [p.decode() if isinstance(p, bytes) else str(p) for p in sf["path"][:]]
        e_arr = sf["energy_nominal_GeV"][:]
        sk_arr = sf["sigma_kept_cm2_per_nucleon"][:]
        ns_arr = sf["n_rows_this_split"][:]
        sw_arr = sf["sum_weight_this_split"][:]
        for i, p in enumerate(paths):
            rows.append(
                (
                    p,
                    dict(
                        E=float(e_arr[i]),
                        sigma_kept=float(sk_arr[i]),
                        n_split=int(ns_arr[i]),
                        sw_split=float(sw_arr[i]),
                    ),
                )
            )
    return rows


def _read_src_files(bank_dir: str, split: str = "train", *, max_workers: int = 16) -> dict[str, dict]:
    from concurrent.futures import ThreadPoolExecutor

    files = sorted(glob.glob(f"{bank_dir}/h5_shards_1M_v2/{split}/*.h5"))
    out: dict[str, dict] = {}
    if len(files) <= 2 or max_workers <= 1:
        for f in files:
            for p, rec in _read_one_h5_sf(f):
                out.setdefault(p, rec)
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as ex:
            for chunk in ex.map(_read_one_h5_sf, files):
                for p, rec in chunk:
                    out.setdefault(p, rec)
    return out


_CM2_PER_GEV_MINUS2 = 0.3893793721e-27
_GEV2_TO_1E38 = _CM2_PER_GEV_MINUS2 / 1.0e-38  # 3.893793721e10


def _attach_grid_abs_rate_targets(blk: dict[str, Any], target_pdg: int) -> dict[str, Any]:
    """Attach ``log_sigma_grid_1e38`` and ``log_rate_total_1e38`` (in ``10^-38 cm^2 / target``) to a mono grid block."""
    sig = np.asarray(blk.get("sigma", []), dtype=np.float64)
    delta = np.asarray(blk.get("Delta", []), dtype=np.float64)
    if (
        int(target_pdg) in TARGET_INFO
        and sig.size > 0
        and delta.shape == sig.shape
        and np.all(np.isfinite(sig))
        and np.all(sig > 0.0)
    ):
        scale = float(TARGET_INFO[int(target_pdg)].A) / 1.0e-38
        sig_1e38 = sig * scale
        rt = float(np.sum(sig_1e38 * np.maximum(delta, 0.0)))
        if math.isfinite(rt) and rt > 0.0:
            blk["log_sigma_grid_1e38"] = np.log(sig_1e38).tolist()
            blk["rate_total_1e38"] = rt
            blk["log_rate_total_1e38"] = math.log(rt)
            blk["has_abs_rate"] = True
            return blk
    blk["has_abs_rate"] = False
    blk["rate_total_1e38"] = None
    blk["log_rate_total_1e38"] = None
    blk["log_sigma_grid_1e38"] = None
    return blk


def _extract_flat_bank_abs_rate(
    src_glob: str,
    proj: int,
    tgt: int,
    *,
    weight_col: str = "metadata/wght",
    split: str = "train",
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    max_shards: int = 16,
) -> tuple[bool, float | None, float | None]:
    """Extract ``int_{e_lo}^{e_hi} sigma_tot(E) dE`` (in ``10^-38 cm^2 * GeV / target``) from a flat-flux H5v2 bank."""
    files = sorted(glob.glob(src_glob))
    if not files or int(tgt) not in TARGET_INFO:
        return False, None, None
    sample_files = (
        [files[i] for i in np.linspace(0, len(files) - 1, max_shards, dtype=int)]
        if len(files) > max_shards
        else files
    )

    # 1. Preferred exact H5v2 /rate/normalization/integral_target path (GENIE flat-E banks)
    with h5py.File(sample_files[0], "r") as h0:
        has_rate_norm = "rate" in h0 and "normalization" in h0["rate"] and "integral_target" in h0["rate"]["normalization"]
        int_target_gev2 = float(h0["rate"]["normalization"]["integral_target"][0]) if has_rate_norm else float("nan")

    if math.isfinite(int_target_gev2) and int_target_gev2 > 0.0:
        w_in = 0.0
        w_tot = 0.0
        for fp in sample_files:
            with h5py.File(fp, "r") as h:
                if split not in h:
                    continue
                g = h[split]
                e = np.asarray(g["initial_p4"][:, 0, 0], dtype=np.float64)
                ipdg = g["initial_pdg"][:]
                if "rate" in g and "rate_event_weight" in g["rate"]:
                    w = np.asarray(g["rate"]["rate_event_weight"][:], dtype=np.float64)
                elif weight_col and weight_col in g:
                    w = np.asarray(g[weight_col][:], dtype=np.float64)
                else:
                    w = np.ones_like(e)
                ch_m = (ipdg[:, 0] == int(proj)) & (ipdg[:, 1] == int(tgt)) & np.isfinite(e) & np.isfinite(w)
                if np.any(ch_m):
                    w_tot += float(np.sum(w[ch_m]))
                    sup_m = ch_m & (e >= e_lo) & (e < e_hi)
                    w_in += float(np.sum(w[sup_m]))
        if w_tot > 0.0 and w_in > 0.0:
            rt_1e38 = (w_in / w_tot) * int_target_gev2 * _GEV2_TO_1E38
            if math.isfinite(rt_1e38) and rt_1e38 > 0.0:
                return True, float(rt_1e38), float(math.log(rt_1e38))

    # 2. Fallback: source_files/sigma_kept_cm2_per_nucleon on flat-flux H5v2 banks
    sk_vals: list[float] = []
    sk_wts: list[float] = []
    w_in = 0.0
    w_tot = 0.0
    e_max_obs = e_hi
    for fp in sample_files:
        with h5py.File(fp, "r") as h:
            if "source_files" in h and "sigma_kept_cm2_per_nucleon" in h["source_files"]:
                sf = h["source_files"]
                sk = np.asarray(sf["sigma_kept_cm2_per_nucleon"][:], dtype=np.float64)
                ns = (
                    np.asarray(sf["n_rows_this_split"][:], dtype=np.float64)
                    if "n_rows_this_split" in sf
                    else np.ones_like(sk)
                )
                ok_sf = np.isfinite(sk) & (sk > 0.0)
                if np.any(ok_sf):
                    sk_vals.extend(sk[ok_sf].tolist())
                    sk_wts.extend(np.maximum(ns[ok_sf], 1.0).tolist())
            if split in h:
                g = h[split]
                e = np.asarray(g["initial_p4"][:, 0, 0], dtype=np.float64)
                ipdg = g["initial_pdg"][:]
                w = np.asarray(g[weight_col][:], dtype=np.float64) if (weight_col and weight_col in g) else np.ones_like(e)
                ch_m = (ipdg[:, 0] == int(proj)) & (ipdg[:, 1] == int(tgt)) & np.isfinite(e) & np.isfinite(w)
                if np.any(ch_m):
                    e_max_obs = max(e_max_obs, float(np.max(e[ch_m])))
                    w_tot += float(np.sum(w[ch_m]))
                    w_in += float(np.sum(w[ch_m & (e >= e_lo) & (e < e_hi)]))

    if sk_vals:
        sk_arr = np.asarray(sk_vals, dtype=np.float64)
        wt_arr = np.asarray(sk_wts, dtype=np.float64)
        sig_nuc = float(np.sum(sk_arr * wt_arr) / max(float(np.sum(wt_arr)), 1e-300))
        sig_mean_1e38 = sig_nuc * (float(TARGET_INFO[int(tgt)].A) / 1.0e-38)
        if e_max_obs >= e_hi and w_tot > 0.0 and w_in > 0.0:
            gen_hi = max(e_hi, round(e_max_obs, 2))
            rt_1e38 = sig_mean_1e38 * (gen_hi - e_lo) * (w_in / w_tot)
        else:
            rt_1e38 = sig_mean_1e38 * (e_hi - e_lo)
        if math.isfinite(rt_1e38) and rt_1e38 > 0.0:
            return True, float(rt_1e38), float(math.log(rt_1e38))

    return False, None, None


def _parse_h5_rate_flux_spec(
    source_str: str,
    e_lo: float,
    e_hi: float,
    *,
    expected_exposure: float | None = None,
    exposure_rtol: float = 1e-2,
    src_e_lo: float | None = None,
    src_e_hi: float | None = None,
    h5_flux_kind: str | None = None,
    h5_flux_params: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse analytic flux law from H5 ``/rate/normalization/source`` (or ``/rate/groups``) and verify exposure match.

    Supports both ``power_law`` (e.g. ``1/E``) and ``uniform`` calibrated H5 banks, including
    world supports ``[e_lo, e_hi]`` that are sub-intervals of a wider calibrated H5 domain
    ``[src_e_lo, src_e_hi]`` (e.g. ``[0.2, 8.0]`` inside a ``[0.2, 10.0]`` uniform H5).

    Fails closed (returns ``None``) on experimental ``histogram`` fluxes, domain mismatch
    (``[e_lo, e_hi]`` outside ``[src_e_lo, src_e_hi]``), or exposure mismatch (> ``exposure_rtol``).
    """
    import re

    src = str(source_str or "")
    e0, e1 = float(e_lo), float(e_hi)
    if not (math.isfinite(e0) and math.isfinite(e1) and 0.0 < e0 < e1):
        return None

    fk_hint = str(h5_flux_kind).strip().lower() if h5_flux_kind is not None else ""
    if fk_hint and fk_hint not in ("power_law", "uniform"):
        # Hard fail-closed guard against experimental histogram / unknown fluxes
        return None

    # Resolve the H5's full exposure domain [dom_lo, dom_hi]
    dom_lo, dom_hi = e0, e1
    if src_e_lo is not None and src_e_hi is not None:
        dom_lo, dom_hi = float(src_e_lo), float(src_e_hi)
    else:
        m_dom = re.search(r"energy_GeV\s*=\s*\[\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\]", src)
        if m_dom:
            dom_lo, dom_hi = float(m_dom.group(1)), float(m_dom.group(2))
    if not (math.isfinite(dom_lo) and math.isfinite(dom_hi) and 0.0 < dom_lo < dom_hi):
        return None
    if e0 < dom_lo - 1e-6 or e1 > dom_hi + 1e-6:
        return None

    # 1. Power-law flux (e.g. 1/E)
    pw: float | None = None
    eref: float | None = None
    if fk_hint == "power_law" and isinstance(h5_flux_params, Mapping):
        if "power" in h5_flux_params and "reference_GeV" in h5_flux_params:
            pw = float(h5_flux_params["power"])
            eref = float(h5_flux_params["reference_GeV"])
    if pw is None or eref is None:
        m_pow = re.search(
            r"power_law:\s*\{[^}]*['\"]power['\"]\s*:\s*([-\d.eE+]+)[^}]*['\"]reference_GeV['\"]\s*:\s*([-\d.eE+]+)",
            src,
        )
        if m_pow:
            pw = float(m_pow.group(1))
            eref = float(m_pow.group(2))
    if pw is not None and eref is not None:
        if not (math.isfinite(pw) and math.isfinite(eref) and eref > 0.0):
            return None
        if abs(pw + 1.0) < 1e-9:
            exp_dom = eref * math.log(dom_hi / dom_lo)
            exp_sub = eref * math.log(e1 / e0)
        else:
            exp_dom = (math.pow(dom_hi, pw + 1.0) - math.pow(dom_lo, pw + 1.0)) / ((pw + 1.0) * math.pow(eref, pw))
            exp_sub = (math.pow(e1, pw + 1.0) - math.pow(e0, pw + 1.0)) / ((pw + 1.0) * math.pow(eref, pw))
        if expected_exposure is not None:
            if (not math.isfinite(expected_exposure)) or expected_exposure <= 0.0:
                return None
            if abs(exp_dom - expected_exposure) / expected_exposure > float(exposure_rtol):
                return None
        return dict(
            flux_kind="power_law",
            flux_power=pw,
            flux_reference_gev=eref,
            exposure_gev=float(exp_sub),
            h5_exposure_domain_gev=[float(dom_lo), float(dom_hi)],
        )

    # 2. Uniform flux (flat phi(E) = value)
    val: float | None = None
    if fk_hint == "uniform" and isinstance(h5_flux_params, Mapping) and "value" in h5_flux_params:
        val = float(h5_flux_params["value"])
    if val is None:
        m_uni = re.search(r"uniform:\s*\{[^}]*['\"]value['\"]\s*:\s*([-\d.eE+]+)", src)
        if m_uni:
            val = float(m_uni.group(1))
    if val is not None:
        if not (math.isfinite(val) and val > 0.0):
            return None
        exp_dom = val * (dom_hi - dom_lo)
        exp_sub = val * (e1 - e0)
        if expected_exposure is not None:
            if (not math.isfinite(expected_exposure)) or expected_exposure <= 0.0:
                return None
            if abs(exp_dom - expected_exposure) / expected_exposure > float(exposure_rtol):
                return None
        return dict(
            flux_kind="uniform",
            flux_value=val,
            exposure_gev=float(exp_sub),
            h5_exposure_domain_gev=[float(dom_lo), float(dom_hi)],
        )
    return None


def _extract_calibrated_flux_bank_rate(
    src_glob: str,
    proj: int,
    tgt: int,
    *,
    weight_col: str = "rate/rate_event_weight",
    split: str = "train",
    e_lo: float = 10.0,
    e_hi: float = 50.0,
    n_bins: int = 16,
    min_bin_weight: float = 100.0,
    max_shards: int = 32,
) -> tuple[bool, dict[str, Any] | None]:
    """Extract exact multi-bin flux-weighted rate targets from an ``absolute_calibrated`` H5v2 continuous bank.

    Works identically across uniform (``< 10 GeV`` and ``[8, 10] GeV``) and power-law (``[10, 50] GeV`` ``1/E``)
    calibrated banks. Automatically adapts bin count to ``log(e_hi / e_lo)`` (e.g. 16 bins on broad intervals,
    4 bins on ``[8, 10] GeV``) and merges sparse near-threshold bins inward while keeping exact bin integrals.

    Fails closed (returns ``(False, None)``) on any uncalibrated or normalized-only bank, experimental
    ``histogram`` flux, missing ``/rate/normalization/absolute_calibrated == True``, exposure/flux mismatch (>1%),
    or insufficient bin weight.
    """
    files = sorted(glob.glob(src_glob))
    if not files or int(tgt) not in TARGET_INFO:
        return False, None
    sample_files = (
        [files[i] for i in np.linspace(0, len(files) - 1, max_shards, dtype=int)]
        if len(files) > max_shards
        else files
    )

    h5_flux_kind: str | None = None
    h5_flux_params: dict[str, Any] | None = None
    src_e_lo: float | None = None
    src_e_hi: float | None = None
    with h5py.File(sample_files[0], "r") as h0:
        if "rate" not in h0 or "normalization" not in h0["rate"]:
            return False, None
        ng = h0["rate"]["normalization"]
        if "integral_target" not in ng or "exposure" not in ng:
            return False, None
        if "absolute_calibrated" in ng:
            abs_cal = bool(ng["absolute_calibrated"][0] if getattr(ng["absolute_calibrated"], "ndim", 0) > 0 else ng["absolute_calibrated"][()])
        else:
            abs_cal = bool(ng.attrs.get("absolute_calibrated", False))
        if not abs_cal:
            return False, None
        int_target_gev2 = float(ng["integral_target"][0] if getattr(ng["integral_target"], "ndim", 0) > 0 else ng["integral_target"][()])
        exposure_h5 = float(ng["exposure"][0] if getattr(ng["exposure"], "ndim", 0) > 0 else ng["exposure"][()])
        if "source" in ng:
            src_raw = ng["source"][0] if getattr(ng["source"], "ndim", 0) > 0 else ng["source"][()]
        else:
            src_raw = b""
        src_str = src_raw.decode("utf-8", errors="replace") if isinstance(src_raw, (bytes, np.bytes_)) else str(src_raw)
        if "groups" in h0["rate"]:
            gg = h0["rate"]["groups"]
            if "flux_kind" in gg:
                fk_raw = gg["flux_kind"][0] if getattr(gg["flux_kind"], "ndim", 0) > 0 else gg["flux_kind"][()]
                h5_flux_kind = fk_raw.decode("utf-8", errors="replace") if isinstance(fk_raw, (bytes, np.bytes_)) else str(fk_raw)
            if "flux_params_json" in gg:
                fp_raw = gg["flux_params_json"][0] if getattr(gg["flux_params_json"], "ndim", 0) > 0 else gg["flux_params_json"][()]
                fp_str = fp_raw.decode("utf-8", errors="replace") if isinstance(fp_raw, (bytes, np.bytes_)) else str(fp_raw)
                try:
                    parsed_fp = json.loads(fp_str)
                    if isinstance(parsed_fp, dict):
                        h5_flux_params = parsed_fp
                except Exception:
                    pass
            if "exposure_domain_json" in gg:
                ed_raw = gg["exposure_domain_json"][0] if getattr(gg["exposure_domain_json"], "ndim", 0) > 0 else gg["exposure_domain_json"][()]
                ed_str = ed_raw.decode("utf-8", errors="replace") if isinstance(ed_raw, (bytes, np.bytes_)) else str(ed_raw)
                try:
                    parsed_ed = json.loads(ed_str)
                    bnds = (parsed_ed.get("bounds") or {}).get("projectile_energy_GeV")
                    if isinstance(bnds, (list, tuple)) and len(bnds) == 2:
                        src_e_lo, src_e_hi = float(bnds[0]), float(bnds[1])
                except Exception:
                    pass

    if not (math.isfinite(int_target_gev2) and int_target_gev2 > 0.0 and math.isfinite(exposure_h5) and exposure_h5 > 0.0):
        return False, None

    flux_spec = _parse_h5_rate_flux_spec(
        src_str,
        e_lo,
        e_hi,
        expected_exposure=exposure_h5,
        exposure_rtol=1e-2,
        src_e_lo=src_e_lo,
        src_e_hi=src_e_hi,
        h5_flux_kind=h5_flux_kind,
        h5_flux_params=h5_flux_params,
    )
    if flux_spec is None:
        return False, None

    log_ratio = math.log(float(e_hi) / float(e_lo))
    n_bins_eff = max(4, min(int(n_bins), int(round(10.0 * log_ratio)))) if int(n_bins) >= 4 else max(1, int(n_bins))
    edges = np.geomspace(float(e_lo), float(e_hi), n_bins_eff + 1, dtype=np.float64)
    h_bins = np.zeros(n_bins_eff, dtype=np.float64)
    w_in = 0.0
    w_tot = 0.0
    n_used = 0
    # When clipping a uniform H5 domain [dom_lo, dom_hi] down to [e_lo, e_hi] (e.g. [0.2, 8.0] inside a
    # legacy [0.2, 10.0] H5), track the last three 1-GeV slices up to dom_hi so a known tail event hole
    # (like the June-2026 9.25-10 GeV deficit in nu14_Ar40) cannot deflate w_tot and inflate w_in / w_tot!
    dom_bounds = flux_spec.get("h5_exposure_domain_gev")
    check_tail_hole = (
        str(flux_spec.get("flux_kind", "")) == "uniform"
        and isinstance(dom_bounds, (list, tuple))
        and len(dom_bounds) == 2
        and float(dom_bounds[1]) > float(e_hi) + 0.5
        and float(dom_bounds[1]) - float(dom_bounds[0]) >= 3.5
    )
    if check_tail_hole:
        dom_hi_f = float(dom_bounds[1])
        tail_edges = np.array([dom_hi_f - 3.0, dom_hi_f - 2.0, dom_hi_f - 1.0, dom_hi_f], dtype=np.float64)
        tail_w = np.zeros(3, dtype=np.float64)
    else:
        tail_edges = None
        tail_w = None

    for fp in sample_files:
        with h5py.File(fp, "r") as h:
            if split not in h:
                continue
            g = h[split]
            e = np.asarray(g["initial_p4"][:, 0, 0], dtype=np.float64)
            ipdg = g["initial_pdg"][:]
            if "rate" in g and "rate_event_weight" in g["rate"] and weight_col in ("", "metadata/wght", "rate/rate_event_weight"):
                w = np.asarray(g["rate"]["rate_event_weight"][:], dtype=np.float64)
            elif weight_col and weight_col in g:
                w = np.asarray(g[weight_col][:], dtype=np.float64)
            elif "rate" in g and "rate_event_weight" in g["rate"]:
                w = np.asarray(g["rate"]["rate_event_weight"][:], dtype=np.float64)
            else:
                w = np.ones_like(e)
            ch_m = (ipdg[:, 0] == int(proj)) & (ipdg[:, 1] == int(tgt)) & np.isfinite(e) & np.isfinite(w) & (w > 0.0)
            if not np.any(ch_m):
                continue
            w_tot += float(np.sum(w[ch_m]))
            if check_tail_hole and tail_edges is not None and tail_w is not None:
                tail_w += np.histogram(e[ch_m], bins=tail_edges, weights=w[ch_m])[0]
            sup_m = ch_m & (e >= float(e_lo)) & (e <= float(e_hi))
            if np.any(sup_m):
                e_s = e[sup_m]
                w_s = w[sup_m]
                h_bins += np.histogram(e_s, bins=edges, weights=w_s)[0]
                w_in += float(np.sum(w_s))
                n_used += int(e_s.size)

    if w_tot <= 0.0 or w_in <= 0.0:
        return False, None

    # Correct w_tot ONLY if an excluded upper-energy tail (>e_hi) exhibits a >10% event-deficit hole
    tail_hole_corr = 1.0
    if check_tail_hole and tail_edges is not None and tail_w is not None and tail_w[0] > 0.0 and tail_w[1] > 0.0:
        # Compare weight per (0.5*(b^2 - a^2)) proportional to sigma(E)/E across the last three 1-GeV slices
        denom_t = 0.5 * (tail_edges[1:] ** 2 - tail_edges[:-1] ** 2)
        s0 = tail_w[0] / denom_t[0]
        s1 = tail_w[1] / denom_t[1]
        s2_exp = s1 * (s1 / s0)  # constant log-slope continuation across the final 1 GeV
        w2_exp = s2_exp * denom_t[2]
        if w2_exp > 0.0 and tail_w[2] < 0.90 * w2_exp:
            w_tot_corr = w_tot + (w2_exp - tail_w[2])
            tail_hole_corr = w_tot_corr / w_tot
            w_tot = w_tot_corr

    # Adaptively merge sparse near-threshold bins inward while preserving exact bin boundaries & integrals
    edges_l = edges.tolist()
    h_l = h_bins.tolist()
    while len(h_l) > 2 and min(h_l) < float(min_bin_weight):
        idx = int(np.argmin(h_l))
        if idx == 0:
            h_l[1] += h_l[0]
            h_l.pop(0)
            edges_l.pop(1)
        elif idx == len(h_l) - 1:
            h_l[-2] += h_l[-1]
            h_l.pop(-1)
            edges_l.pop(-2)
        else:
            if h_l[idx - 1] <= h_l[idx + 1]:
                h_l[idx - 1] += h_l[idx]
                h_l.pop(idx)
                edges_l.pop(idx)
            else:
                h_l[idx + 1] += h_l[idx]
                h_l.pop(idx)
                edges_l.pop(idx + 1)
    edges = np.asarray(edges_l, dtype=np.float64)
    h_bins = np.asarray(h_l, dtype=np.float64)

    if np.any(h_bins < float(min_bin_weight)):
        return False, None

    r_phi_1e38 = (w_in / w_tot) * int_target_gev2 * _GEV2_TO_1E38
    if not (math.isfinite(r_phi_1e38) and r_phi_1e38 > 0.0):
        return False, None
    bin_int_1e38 = (h_bins / w_in) * r_phi_1e38
    if not (np.all(np.isfinite(bin_int_1e38)) and np.all(bin_int_1e38 > 0.0)):
        return False, None

    frb = dict(
        edges=[float(x) for x in edges.tolist()],
        log_int_target_1e38=[float(math.log(x)) for x in bin_int_1e38.tolist()],
        rate_total_1e38=float(r_phi_1e38),
        log_rate_total_1e38=float(math.log(r_phi_1e38)),
        n_events_used=int(n_used),
        tail_hole_correction_factor=float(tail_hole_corr),
        source=src_str,
        **flux_spec,
    )
    return True, frb


