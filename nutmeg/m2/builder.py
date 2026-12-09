"""Multi-channel M2 shard planner, stratified builder, GiBUU replicator, and Hold-Out-GiBUU stripper.

Builds clean per-channel mixed-generator ragged shards + parse sidecars across all 18
NUISANCE (projectile, target) channels + our GENIE (tuneA, hf_qel, no_res) + GENIE RW
(tuneA_dial), with:
  - Stratified round-robin monoenergetic sampling (guarantees empty_cells == 0 on every
    mono grid even at compact shard sizes).
  - Hard skip guard on GENIEv3_G18_10c INCL++ pseudo-remnant PDG 999990010.
  - Exact initial_pdg == (projectile, target) filtering for compound targets (H2O, C8H8).
  - Exact GiBUU weight replication (cap=10.0, total weight mass conserved in expectation).
  - Exact post-pass cell_w update + m2_receipt verification per channel.
  - Fast strip_gibuu_dataset() producing the matched Hold-Out-GiBUU dataset with zero
    GiBUU rows on disk and exact matched non-GiBUU training data!
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import h5py
import numpy as np
import torch

from .channels import (
    CHANNELS,
    DEFAULT_CHANNEL_ROWS,
    DEFAULT_CHANNEL_WEIGHTS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    FORBIDDEN_PDGS,
    MAX_ALLOWED_E_HI,
    NUISANCE_CHANNELS,
    STREAM_A_E_LO,
    TARGET_INFO,
    build_unified_open_catalog,
    lepton_family_codes,
    resolve_energy_support,
    resolve_world_energy_support,
)
from .slot_cap import (
    DEFAULT_SLOT_CAP,
    count_cap_out_of_scope,
    pad_event_slots_to_cap,
    resolve_slot_cap,
    validate_slot_cap,
)

# Default legacy flat-E upper cap when removing the >8.1 GeV summed-spline endpoint artifact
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
DEFAULT_DATA_ROOT = "${NUTMEG_WORK_DIR:-.}/data"
DEFAULT_NUISANCE_ROOT = f"{DEFAULT_DATA_ROOT}/nuisance_iop_review_h5v2_20261116"
DEFAULT_GENIE_AR_ROOT = f"{DEFAULT_DATA_ROOT}/current_gst_v2_recoilfix_003a446bd444_20261030/eos_project/numu_Ar40"
DEFAULT_GENIE_C_ROOT = f"{DEFAULT_DATA_ROOT}/campaigns/carbon_matched_argon_20261108/numu_C12_nominal/h5_shards_1M_v2"
DEFAULT_DIAL_ROOT = "${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/m2_data/zprw_multidial_20261123/h5_v2"
DEFAULT_DIAL_TABLE = "${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/m2_data/dial_table.npz"
DEFAULT_DIAL_SIDECAR = "${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/m2_data/zprw_multidial_20261123/h5_v2/reweight_weights.h5"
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


def _mono_grid_block(
    bank_dir: str,
    weighted: bool,
    target_pdg: int | None = None,
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
):
    from zp import sterm as ST

    fs = _read_src_files(bank_dir)
    E = np.array([v["E"] for v in fs.values()])
    sk = np.array([v["sigma_kept"] for v in fs.values()])
    n = np.array([v["n_split"] for v in fs.values()], float)
    sw = np.array([v["sw_split"] for v in fs.values()])
    Eu = np.unique(E.round(4))
    sig = np.array([sk[np.abs(E - e) < 5e-5].mean() for e in Eu])
    if weighted:
        cnt = np.array([sw[np.abs(E - e) < 5e-5].sum() for e in Eu]) / max(sw.sum() / max(n.sum(), 1.0), 1e-300)
    else:
        cnt = np.array([n[np.abs(E - e) < 5e-5].sum() for e in Eu])
    keep = (Eu >= float(e_lo)) & (Eu < float(e_hi))
    blk = ST.grid_block(
        Eu,
        sig,
        "sigma_kept_cm2_per_nucleon (train-split source files, mean)",
        lo=float(e_lo),
        hi=float(e_hi),
        n_rows=cnt[keep],
    )
    if target_pdg is not None:
        _attach_grid_abs_rate_targets(blk, int(target_pdg))
    return blk, len(fs)


def _exp_flux_block(
    bank_dir: str,
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
):
    """Read flux histogram from first train shard (flux_hist is identical across all shards of a bank)."""
    from zp import sterm as ST

    files = sorted(glob.glob(f"{bank_dir}/h5_shards_1M_v2/train/*.h5"))
    with h5py.File(files[0], "r") as h:
        sf = h["source_files"]
        ne = int(sf["flux_hist_edges_len"][0])
        edges = np.asarray(sf["flux_hist_edges"][0][:ne], np.float64)
        flux = np.asarray(sf["flux_hist_values"][0][: ne - 1], np.float64)
    fb = ST.flux_block(
        edges,
        flux,
        source=f"{os.path.basename(bank_dir)}/source_files/flux_hist",
        lo=float(e_lo),
        hi=float(e_hi),
    )
    return fb, len(files)


def _find_first_h5_glob(patterns: list[str]) -> str | None:
    """Return the first glob pattern matching at least one HDF5 file, else None."""
    for pat in patterns:
        if glob.glob(pat):
            return pat
    return None


def _bank_has_channel(
    files: list[str],
    split: str,
    proj: int,
    tgt: int,
    *,
    e_lo: float | None = None,
    e_hi: float | None = None,
) -> bool:
    """Verify at least one file contains kept ``(proj, tgt)`` rows inside ``[e_lo, e_hi)``.

    Uses a fast stride-25 probe on first/last shards first, then falls back to an exact full scan
    across all shards so rare minority species are never falsely skipped while upstream-mislabeled
    empty-channel banks (e.g. 0 matching ``(proj, tgt)`` rows) are always rejected.
    """
    if not files:
        return False

    def _matches(ip: np.ndarray, e: np.ndarray | None) -> bool:
        if ip.size == 0:
            return False
        m = (ip[:, 0] == int(proj)) & (ip[:, 1] == int(tgt))
        if e is not None:
            m = m & np.isfinite(e)
            if e_lo is not None:
                m = m & (e >= float(e_lo))
            if e_hi is not None:
                m = m & (e < float(e_hi))
        return bool(np.any(m))

    check_e = e_lo is not None or e_hi is not None
    probe_files = list(dict.fromkeys(files[:2] + files[-2:]))
    for fp in probe_files:
        with h5py.File(fp, "r") as f:
            if split not in f:
                continue
            g = f[split]
            ip = g["initial_pdg"][::25]
            e = np.asarray(g["initial_p4"][::25, 0, 0], dtype=np.float64) if (check_e and "initial_p4" in g) else None
            if _matches(ip, e):
                return True

    # Exact full-scan fallback (handles rare minority channels missed by stride-25 and confirms 0-row banks).
    for fp in files:
        with h5py.File(fp, "r") as f:
            if split not in f:
                continue
            g = f[split]
            ip = g["initial_pdg"][:]
            e = np.asarray(g["initial_p4"][:, 0, 0], dtype=np.float64) if (check_e and "initial_p4" in g) else None
            if _matches(ip, e):
                return True
    return False


def _sample_observed_initial_pdgs(files: list[str], split: str, max_pairs: int = 8) -> list[list[int]]:
    """Return up to ``max_pairs`` unique ``[proj_pdg, tgt_pdg]`` pairs present in the first shard for provenance."""
    for fp in files[:1]:
        with h5py.File(fp, "r") as f:
            if split not in f or "initial_pdg" not in f[split]:
                continue
            ip = np.asarray(f[split]["initial_pdg"][:], dtype=np.int64)
            if ip.size == 0:
                return []
            uniq = np.unique(ip.reshape(-1, 2), axis=0)
            return [[int(r[0]), int(r[1])] for r in uniq[: int(max_pairs)]]
    return []


def _find_exp_bank(
    nuis_root: str,
    gen_dir: str,
    channel: str,
    *,
    e_lo: float | None = None,
    e_hi: float | None = None,
) -> str | None:
    proj, tgt = CHANNELS[channel]
    for bname in EXP_BANKS_BY_CHANNEL.get(channel, []):
        p = os.path.join(nuis_root, gen_dir, "experiment", bname)
        tfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/train/*.h5"))
        if not tfs:
            continue
        # Compound target banks (C8H8, H2O) on some generators (e.g. NEUT) omit free H1 protons: verify presence!
        # Also skip GiBUU on free proton (2212): GiBUU's isospin-averaged m_N=0.938 / m_pi=0.138 GeV fails
        # exact 4-momentum closure on 99.9% of remnant-free free-proton events after PDG mass_shell projection.
        if gen_dir == "GiBUU" and tgt == 2212:
            continue
        if ("C8H8" in bname or "H2O" in bname) and tgt == 2212:
            vfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/val/*.h5"))
            if not (
                _bank_has_channel(tfs, "train", proj, tgt, e_lo=e_lo, e_hi=e_hi)
                and _bank_has_channel(vfs, "val", proj, tgt, e_lo=e_lo, e_hi=e_hi)
            ):
                continue
        return p
    return None


def _find_unseen_exp_banks(
    stream_a_nuis_root: str,
    gen_dir: str,
    sample_subdir: str,
    channel: str,
    *,
    e_lo: float | None = None,
    e_hi: float | None = None,
    skipped_out: list[dict[str, Any]] | None = None,
) -> list[tuple[str, str]]:
    """Find all converted unseen NUISANCE experiment/tutorial banks matching (gen_dir, channel).

    Pre-screens every candidate bank (all targets, including Ar40 and CH) by actual ``(proj, tgt)``
    kept-row presence inside ``[e_lo, e_hi)`` in both ``train`` and ``val`` splits (when ``val``
    shards exist), cleanly skipping upstream-mislabeled empty-channel banks (e.g.
    ``NEUT_Pittsburgh2019/experiment/MicroBooNE_FHC_numubar_Ar40``, which contains 100% ``+14`` rows)
    and recording provenance in ``skipped_out``.
    """
    if not stream_a_nuis_root or not os.path.isdir(stream_a_nuis_root):
        return []
    proj, tgt = CHANNELS[channel]
    found: list[tuple[str, str]] = []
    seen_paths: set[str] = set()

    candidates: list[tuple[str, str]] = [
        (bname, os.path.join(stream_a_nuis_root, gen_dir, sample_subdir, bname))
        for bname in STREAM_A_UNSEEN_BANKS_BY_CHANNEL.get(channel, [])
    ]
    # Also pick up tutorial GENIEv3_AR23 MINERvA LE FHC numu CH bank under AR23_20i_00_000.
    if gen_dir == "GENIEv3_AR23_20i_00_000" and channel in ("nu14_C12", "nu14_p"):
        candidates.append(
            (
                "tutorial_MINERvA_LE_FHC_numu_CH",
                os.path.join(stream_a_nuis_root, "GENIEv3_AR23", "tutorial", "MINERvA_LE_FHC_numu_CH"),
            )
        )

    for bname, p in candidates:
        if p in seen_paths:
            continue
        tfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/train/*.h5"))
        if not tfs:
            continue
        vfs = sorted(glob.glob(f"{p}/h5_shards_1M_v2/val/*.h5"))
        train_ok = _bank_has_channel(tfs, "train", proj, tgt, e_lo=e_lo, e_hi=e_hi)
        val_ok = (not vfs) or _bank_has_channel(vfs, "val", proj, tgt, e_lo=e_lo, e_hi=e_hi)
        if not (train_ok and val_ok):
            if skipped_out is not None:
                skipped_out.append(
                    dict(
                        channel=channel,
                        projectile=int(proj),
                        target=int(tgt),
                        generator_dir=gen_dir,
                        bank_name=bname,
                        path=p,
                        e_lo=float(e_lo) if e_lo is not None else None,
                        e_hi=float(e_hi) if e_hi is not None else None,
                        train_has_rows=bool(train_ok),
                        val_has_rows=bool(val_ok),
                        observed_initial_pdgs=_sample_observed_initial_pdgs(tfs, "train"),
                        reason="zero_matching_channel_rows_in_energy_support",
                    )
                )
            continue
        seen_paths.add(p)
        found.append((bname, p))
    return found


def _analytic_inv_e_flux_block(
    e_lo: float,
    e_hi: float,
    *,
    source: str,
    n_bins: int = 128,
) -> dict[str, Any]:
    """Construct an exact ``1/E`` (log-uniform) histogram flux block over ``[e_lo, e_hi]`` GeV."""
    from zp import sterm as ST

    edges = np.geomspace(float(e_lo), float(e_hi), int(n_bins) + 1, dtype=np.float64)
    mids = np.sqrt(edges[:-1] * edges[1:])
    flux = 1.0 / mids
    return ST.flux_block(edges, flux, source=source, lo=float(e_lo), hi=float(e_hi))


def _resolve_plan_energy_bounds(
    e_lo: float,
    e_hi: float,
    *,
    legacy_e_hi_cap: float | None,
    allow_high_e_beyond_9_gev: bool,
) -> tuple[float, float]:
    """Resolve global energy support while preserving strict 9-10 GeV exclusion unless high-E cap is explicit."""
    if not allow_high_e_beyond_9_gev:
        return resolve_energy_support(None, default_e_lo=e_lo, default_e_hi=e_hi)
    e_lo_f, e_hi_f = float(e_lo), float(e_hi)
    if not (math.isfinite(e_lo_f) and math.isfinite(e_hi_f) and 0.0 < e_lo_f < e_hi_f):
        raise ValueError(f"Invalid high-E energy support: ({e_lo_f}, {e_hi_f})")
    if e_hi_f > HIGH_E_NEXTLEG_MAX_E_HI + 1e-12:
        raise ValueError(f"High-E upper bound e_hi={e_hi_f} exceeds maximum supported {HIGH_E_NEXTLEG_MAX_E_HI} GeV")
    if e_hi_f > MAX_ALLOWED_E_HI + 1e-12:
        if legacy_e_hi_cap is None or float(legacy_e_hi_cap) > LEGACY_GENIE_E_HI_CAP + 1e-12:
            raise ValueError(
                f"Enabling e_hi={e_hi_f} > 9.0 GeV requires explicit legacy_e_hi_cap <= {LEGACY_GENIE_E_HI_CAP} GeV "
                "to prevent legacy >8.1 GeV summed-spline artifacts."
            )
    return e_lo_f, e_hi_f


def make_multichan_plan(
    plan_out: str,
    *,
    nuis_root: str = DEFAULT_NUISANCE_ROOT,
    genie_ar_root: str = DEFAULT_GENIE_AR_ROOT,
    genie_c_root: str = DEFAULT_GENIE_C_ROOT,
    dial_root: str = DEFAULT_DIAL_ROOT,
    dial_table: str = DEFAULT_DIAL_TABLE,
    dial_sidecar: str = DEFAULT_DIAL_SIDECAR,
    stream_a_ar40_root: str = DEFAULT_STREAM_A_AR40_ROOT,
    stream_a_nuisance_root: str = DEFAULT_STREAM_A_NUISANCE_ROOT,
    campaign_profile: str = "v1",
    e_lo: float | None = None,
    e_hi: float = DEFAULT_E_HI,
    legacy_e_hi_cap: float | None = None,
    high_e_supplement_root: str | None = None,
    allow_high_e_beyond_9_gev: bool = False,
    require_high_e_abs_rate: bool = False,
    channels: list[str] | None = None,
    channel_rows: dict[str, int] | None = None,
    rows_per_shard: int = 1_000_000,
    val_rows_per_channel: int = 16_384,
    holdout_gibuu: bool = False,
    seed: int = 20261130,
    slot_cap: int = DEFAULT_SLOT_CAP,
) -> dict[str, Any]:
    """Build the complete multi-channel M2 plan JSON across all 18 NUISANCE channels + GENIE + RW.

    ``campaign_profile``:
      - ``"v1"`` (default): stock M2 multi-channel roster, default ``e_lo=0.2 GeV``.
      - ``"stream_a_v2"``: bundled Stream A roster with default ``e_lo=0.11 GeV``, per-world
        ``e_lo_w=0.20`` on legacy ``0.20``-floored GENIE banks, new ``AR23_20i_00_000`` &
        ``G21_11a_00_000`` (SuSAv2) ``nu14_Ar40`` flat-E banks (``has_abs_rate=True``), unseen
        NUISANCE tunes (``G18_02a_02_11a``, ``AR23_20i``, ``G21_11a``, ``NUWRO_SF``, Pittsburgh
        ``NEUT``/``NuWro``), and strict OOD exclusion of ``G18_10a_hf_qel``, ``NEUT592``, and
        ``NUWROv25.11.1``.

    Next-Leg High-$E_\\nu$ opt-in arguments (leave ``None`` / ``False`` for bit-identical ``v1`` / ``stream_a_v2``):
      - ``legacy_e_hi_cap`` (e.g. ``8.0``): caps legacy ``[0.2, 10]`` GeV GENIE banks at
        ``e_hi_w = legacy_e_hi_cap`` via ``s_term.support = [e_lo_w, e_hi_w]`` (reusing exact
        ``log_s_interval_mass`` clamping in ``ChannelSTermsManager`` and ``ChannelRateManager``).
      - ``high_e_supplement_root``: directory holding converted high-$E_\\nu$ supplement H5v2 banks
        (``[8, 10]`` GeV flat + ``[10, e_hi]`` GeV ``1/E`` generated with ``>= 100 GeV`` splines).
      - ``allow_high_e_beyond_9_gev``: explicit gate permitting ``e_hi in (9.0, 50.0]`` GeV ONLY when
        ``legacy_e_hi_cap <= 8.0`` is set.
    """
    from zp import sterm as ST

    if campaign_profile not in ("v1", "stream_a_v2"):
        raise ValueError(f"Unsupported campaign_profile={campaign_profile!r}; expected 'v1' or 'stream_a_v2'")
    is_stream_a = campaign_profile == "stream_a_v2"
    e_lo_eff = (STREAM_A_E_LO if is_stream_a else DEFAULT_E_LO) if e_lo is None else float(e_lo)
    e_lo_eff, e_hi_eff = _resolve_plan_energy_bounds(
        e_lo_eff,
        e_hi,
        legacy_e_hi_cap=legacy_e_hi_cap,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
    )

    chan_list = list(channels) if channels is not None else list(NUISANCE_CHANNELS.keys())
    base_rows = STREAM_A_CHANNEL_ROWS if is_stream_a else DEFAULT_CHANNEL_ROWS
    base_weights = STREAM_A_CHANNEL_WEIGHTS if is_stream_a else DEFAULT_CHANNEL_WEIGHTS
    ch_rows = dict(base_rows, **(channel_rows or {}))

    # Load dial names from existing verified dial_table.npz (graceful fallback for local unit tests)
    if dial_table and os.path.exists(dial_table):
        dt = np.load(dial_table, allow_pickle=True)
        dial_names = (
            [str(x) for x in dt["dial_names"].tolist()]
            if "dial_names" in dt
            else [f"dial_{i}" for i in range(int(dt["dial"].shape[-1]))]
        )
        ndial = int(dt["dial"].shape[-1])
    else:
        ndial = 34
        dial_names = [f"dial_{i}" for i in range(ndial)]

    worlds: list[dict[str, Any]] = []
    channel_summaries: dict[str, Any] = {}
    skipped_empty_banks: list[dict[str, Any]] = []

    def add_world(
        *,
        channel: str,
        tag: str,
        name: str,
        release: str,
        tune: str,
        share: float,
        src_glob: str,
        s_term: dict,
        harm: list[str],
        weights: str = "unit",
        selection: str = "incl",
        held: bool = False,
        kind: str = "h5",
        weight_col: str = "metadata/wght",
        source_extra: dict | None = None,
        dial_world: bool = False,
        mono_stratified: bool = False,
        normalized_only: bool = False,
        rate_total_1e38: float | None = None,
        e_lo_w: float | None = None,
        e_hi_w: float | None = None,
        note: str = "",
    ):
        proj, tgt = CHANNELS[channel]
        w_lo = e_lo_eff if e_lo_w is None else max(e_lo_eff, float(e_lo_w))
        w_hi = e_hi_eff if e_hi_w is None else min(e_hi_eff, float(e_hi_w))
        st_copy = dict(s_term)
        if st_copy.get("mode") in ("stock", "weighted"):
            st_copy.setdefault("support", [w_lo, w_hi])
        src = dict(
            kind=kind,
            glob=src_glob,
            weight_col=weight_col,
            harmonise=list(harm),
            builder="open",
            projectile=proj,
            target=tgt,
            mono_stratified=bool(mono_stratified),
            e_lo_w=w_lo,
            e_hi_w=w_hi,
            **(source_extra or {}),
        )
        w_rec = dict(
            tag=tag,
            channel=channel,
            projectile=proj,
            target=tgt,
            name=name,
            release=release,
            tune=tune,
            share=0.0 if held else float(share),
            selection=selection,
            s_mode=st_copy["mode"],
            s_term=st_copy,
            e_lo_w=w_lo,
            e_hi_w=w_hi,
            weights=weights,
            held_out=bool(held),
            dial_world=bool(dial_world),
            normalized_only=bool(normalized_only),
            rate_total_1e38=rate_total_1e38,
            source=src,
            note=note,
        )
        stamp_world_abs_rate_metadata(
            w_rec,
            inspect_h5=True,
            default_e_lo=e_lo_eff,
            default_e_hi=e_hi_eff,
        )
        worlds.append(w_rec)

    legacy_flat_e_lo = max(e_lo_eff, 0.20)
    if legacy_e_hi_cap is not None:
        legacy_flat_e_hi = min(e_hi_eff, float(legacy_e_hi_cap))
        if legacy_flat_e_hi <= legacy_flat_e_lo:
            raise ValueError(
                f"Invalid legacy_e_hi_cap={legacy_e_hi_cap}: must exceed legacy_flat_e_lo={legacy_flat_e_lo}"
            )
    else:
        legacy_flat_e_hi = e_hi_eff

    for ch in chan_list:
        proj, tgt = CHANNELS[ch]
        start_idx = len(worlds)

        # 1. Our own GENIE + RW banks on nu14_Ar40 (and tuneA on nu14_C12 if present)
        if ch == "nu14_Ar40":
            ar_recoil = "h5_shards_1M_v2_coherent_recoil_fix_20260724"
            lane = "200to10000MeV_uniformE_uniform_0p2to10GeV_autopi0off_regen_20260615"
            tune_a_glob = f"{genie_ar_root}/G18_10a_02_11a/{lane}/{ar_recoil}/train/*.h5"
            if not glob.glob(tune_a_glob):
                tune_a_glob = f"{genie_ar_root}/G18_10a_02_11a/*/{ar_recoil}/train/*.h5"
            if glob.glob(tune_a_glob) or not is_stream_a:
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__tuneA",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_02_11a",
                    share=0.15 if is_stream_a else 0.22,
                    src_glob=tune_a_glob,
                    s_term=dict(mode="stock"),
                    harm=[],
                    weight_col="rate/rate_event_weight",
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    note="Our GENIE Tune A flat-flux sigma-sampled Ar40 bank ([0.20, 9.0) GeV)",
                )
            dial_glob = f"{dial_root}/train/h5v2_zprw_numu_ar40_multidial_20261123_train_000[0-8].h5"
            if glob.glob(dial_glob) or (dial_table and os.path.exists(dial_table)):
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__tuneA_dial",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_02_11a",
                    share=0.07 if is_stream_a else 0.08,
                    src_glob=dial_glob,
                    s_term=dict(mode="stock"),
                    harm=[],
                    weights="raw",
                    kind="h5_dial",
                    weight_col="metadata/wght",
                    dial_world=True,
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    source_extra=dict(dial_table=dial_table, sidecar=dial_sidecar, reuse_passes=4),
                    note="GENIE Tune A 34 active RW dials (jobs 0-899 train, 900-999 held out; [0.20, 9.0) GeV)",
                )
            hf_glob = f"{genie_ar_root}/G18_10a_hf_qel/*/{ar_recoil}/train/*.h5"
            if glob.glob(hf_glob):
                # Stream A keeps G18_10a_hf_qel strictly held out as a clean Ar40 OOD benchmark!
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__hf_qel",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_hf_qel",
                    share=0.0 if is_stream_a else 0.05,
                    src_glob=hf_glob,
                    s_term=dict(mode="stock"),
                    harm=[],
                    held=bool(is_stream_a),
                    weight_col="rate/rate_event_weight",
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    note=(
                        "Our GENIE hf_qel Ar40 bank (STRICTLY HELD OUT as Stream A OOD benchmark)"
                        if is_stream_a
                        else "Our GENIE hf_qel Ar40 bank"
                    ),
                )
            nr_glob = f"{genie_ar_root}/G18_10a_no_res/*/{ar_recoil}/train/*.h5"
            if glob.glob(nr_glob):
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__no_res",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_no_res",
                    share=0.04 if is_stream_a else 0.05,
                    src_glob=nr_glob,
                    s_term=dict(mode="weighted"),
                    harm=[],
                    weight_col="metadata/wght",
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    note="Our GENIE no_res flat-E weighted Ar40 bank ([0.20, 9.0) GeV)",
                )

            # New Stream A flat-E [0.11, 9.0) GeV GENIE Ar40 banks (AR23_20i & G21_11a SuSAv2, has_abs_rate=True!)
            if is_stream_a and stream_a_ar40_root:
                stream_a_ar40_specs = [
                    (
                        "nu14_Ar40__ar23_20i",
                        "AR23_20i_00_000",
                        "GENIE",
                        "3.4.0",
                        "AR23_20i_00_000",
                        0.10,
                        "Stream A GENIE AR23_20i_00_000 flat-E [0.11, 9.0) GeV Ar40 bank (has_abs_rate=True)",
                    ),
                    (
                        "nu14_Ar40__g21_11a_susa",
                        "G21_11a_00_000",
                        "GENIE",
                        "3.4.0",
                        "G21_11a_00_000",
                        0.10,
                        "Stream A GENIE G21_11a_00_000 (SuSAv2) flat-E [0.11, 9.0) GeV Ar40 bank (has_abs_rate=True)",
                    ),
                ]
                for w_tag, dir_key, g_name, g_rel, g_tune, w_share, w_note in stream_a_ar40_specs:
                    g_pat = _find_first_h5_glob(
                        [
                            f"{stream_a_ar40_root}/{dir_key}/h5_shards_1M_v2/train/*.h5",
                            f"{stream_a_ar40_root}/{dir_key}/*/h5_shards_1M_v2/train/*.h5",
                            f"{stream_a_ar40_root}/{dir_key}/train/*.h5",
                            f"{stream_a_ar40_root}/numu_Ar40/{dir_key}/*/train/*.h5",
                            f"{stream_a_ar40_root}/numu_Ar40/{dir_key}/train/*.h5",
                        ]
                    )
                    if g_pat is not None:
                        add_world(
                            channel=ch,
                            tag=w_tag,
                            name=g_name,
                            release=g_rel,
                            tune=g_tune,
                            share=w_share,
                            src_glob=g_pat,
                            s_term=dict(mode="stock"),
                            harm=[],
                            weight_col="rate/rate_event_weight",
                            e_lo_w=e_lo_eff,
                            e_hi_w=min(e_hi_eff, DEFAULT_E_HI) if allow_high_e_beyond_9_gev else e_hi_eff,
                            note=w_note,
                        )
        elif ch == "nu14_C12" and glob.glob(f"{genie_c_root}/train/*.h5"):
            add_world(
                channel=ch,
                tag="nu14_C12__tuneA",
                name="GENIE",
                release="ours-G18_10a_02_11a-bank",
                tune="G18_10a_02_11a",
                share=0.08 if is_stream_a else 0.10,
                src_glob=f"{genie_c_root}/train/*.h5",
                s_term=dict(mode="stock"),
                harm=[],
                weight_col="rate/rate_event_weight",
                e_lo_w=legacy_flat_e_lo,
                e_hi_w=legacy_flat_e_hi,
                note="Our GENIE Tune A C12 bank ([0.20, 9.0) GeV)",
            )

        # 1b. Optional High-E_nu Next-Leg supplement banks ([8, 10] flat + [10, e_hi] 1/E, >=100 GeV splines)
        if high_e_supplement_root and os.path.isdir(high_e_supplement_root):
            for (
                sup_ch,
                tag_suf,
                dir_pat,
                g_name,
                g_rel,
                g_tune,
                s_mode,
                sup_lo,
                sup_hi,
                w_col,
                sup_share,
                flux_kind,
            ) in HIGH_E_SUPPLEMENT_SPECS:
                if sup_ch != ch:
                    continue
                eff_lo_s = max(e_lo_eff, float(sup_lo))
                eff_hi_s = e_hi_eff if sup_hi is None else min(e_hi_eff, float(sup_hi))
                if eff_lo_s >= eff_hi_s - 1e-6:
                    continue
                g_pat = _find_first_h5_glob(
                    [
                        f"{high_e_supplement_root}/{dir_pat}/h5v2_cap120_1M/train/*.h5",
                        f"{high_e_supplement_root}/{dir_pat}/h5_shards_1M_v2/train/*.h5",
                        f"{high_e_supplement_root}/{dir_pat}/train/*.h5",
                    ]
                )
                if g_pat is None:
                    continue
                if s_mode == "flux_tilt" and flux_kind == "inv_e":
                    fb = _analytic_inv_e_flux_block(
                        eff_lo_s,
                        eff_hi_s,
                        source=f"high_e_nextleg:{dir_pat}:1/E",
                    )
                    st_sup: dict[str, Any] = dict(mode="flux_tilt", flux=fb)
                    # Do NOT force normalized_only=True: stamp_world_abs_rate_metadata inspects
                    # /rate/normalization/absolute_calibrated and fails closed if uncalibrated.
                    norm_only = False
                else:
                    st_sup = dict(mode=s_mode, support=[eff_lo_s, eff_hi_s])
                    norm_only = False
                # Weight contract:
                # - s_mode=="weighted" (no_res 8-10 flat): weights="unit" (matches nu14_Ar40__no_res; zp_sfac=raw/mean_w,
                #   avoiding quadratic zp_w*zp_sfac double-weighting on nll_s!).
                # - s_mode=="flux_tilt" with metadata/wght (no_res 10-50 invE): zp_sfac=1.0, so weights="raw" applies
                #   exact linear metadata/wght cross-section weighting under 1/E flux_tilt!
                # - Unweighted sigma-sampled banks (rate/rate_event_weight): weights="unit".
                add_world(
                    channel=ch,
                    tag=f"{ch}__{tag_suf}",
                    name=g_name,
                    release=g_rel,
                    tune=g_tune,
                    share=sup_share,
                    src_glob=g_pat,
                    s_term=st_sup,
                    harm=[],
                    weights="raw" if (s_mode == "flux_tilt" and w_col == "metadata/wght") else "unit",
                    weight_col=w_col,
                    normalized_only=norm_only,
                    e_lo_w=eff_lo_s,
                    e_hi_w=eff_hi_s,
                    note=f"High-E Next-Leg supplement {dir_pat} ([{eff_lo_s:g}, {eff_hi_s:g}) GeV, {flux_kind})",
                )

        # 2. All 9 core NUISANCE generator configurations (monoenergetic + experiment flux)
        #    The 9 GeV cap applied only to our problematic June-2026 GENIE banks; clean NUISANCE
        #    experiment banks (DUNE/NuMI/NOvA/T2K across GiBUU, NEUT, NuWro, GENIE) run up to full e_hi_eff.
        nuis_exp_e_hi = e_hi_eff
        nuis_mono_e_hi = min(e_hi_eff, DEFAULT_E_HI) if allow_high_e_beyond_9_gev else e_hi_eff
        mono_sub = ch  # e.g. nu14_Ar40, nu-12_O16, nu14_C12
        for gtag, name, release, tune, gdir, has_mono, weighted, selection in NUISANCE_GENS:
            is_gibuu = gtag == "gibuu"
            held = bool(holdout_gibuu and is_gibuu)
            harm = HARMONISE_BY_GEN[name]

            mb = os.path.join(nuis_root, gdir, "monoenergetic", mono_sub)
            has_this_mono = has_mono and bool(glob.glob(f"{mb}/h5_shards_1M_v2/train/*.h5"))
            eb = _find_exp_bank(nuis_root, gdir, ch, e_lo=e_lo_eff, e_hi=nuis_exp_e_hi)
            has_this_exp = eb is not None

            if not has_this_mono and not has_this_exp:
                continue

            # Split generator budget between mono (70%) and exp (30%) when both exist, else 100% on whichever exists.
            if is_stream_a:
                base_w = 0.052 if ch == "nu14_Ar40" else (0.095 if (ch.endswith("_C12") or ch.endswith("_p")) else 0.11)
            else:
                base_w = 0.065 if ch == "nu14_Ar40" else 0.11
            if has_this_mono and has_this_exp:
                s_m, s_e = base_w * 0.70, base_w * 0.30
            elif has_this_mono:
                s_m, s_e = base_w, 0.0
            else:
                s_m, s_e = 0.0, base_w

            if has_this_mono:
                blk, nf = _mono_grid_block(mb, weighted=weighted, target_pdg=tgt, e_lo=e_lo_eff, e_hi=nuis_mono_e_hi)
                smode = "grid_cc" if is_gibuu else "grid"
                add_world(
                    channel=ch,
                    tag=f"{ch}__{gtag}_mono",
                    name=name,
                    release=release,
                    tune=tune,
                    share=s_m,
                    src_glob=f"{mb}/h5_shards_1M_v2/train/*.h5",
                    s_term=dict(mode=smode, grid=blk),
                    harm=harm,
                    weights="raw" if weighted else "unit",
                    selection=selection,
                    held=held,
                    mono_stratified=True,
                    e_lo_w=e_lo_eff,
                    e_hi_w=nuis_mono_e_hi,
                    source_extra=dict(window=2000),
                    note=f"NUISANCE mono {gdir}/{mono_sub} ({nf} files, stratified round-robin)",
                )
            if has_this_exp:
                if is_gibuu:
                    # GiBUU experiment rows train K + conditional C_list (option3) over [e_lo, e_hi_eff);
                    # s_term mode stays "off" for s_head while cal_sigma_bins provides 0.25-50 GeV CC rate supervision!
                    sterm = dict(mode="off")
                else:
                    fb, nf = _exp_flux_block(eb, e_lo=e_lo_eff, e_hi=nuis_exp_e_hi)
                    sterm = dict(mode="flux_tilt", flux=fb)
                add_world(
                    channel=ch,
                    tag=f"{ch}__{gtag}_exp",
                    name=name,
                    release=release,
                    tune=tune,
                    share=s_e,
                    src_glob=f"{eb}/h5_shards_1M_v2/train/*.h5",
                    s_term=sterm,
                    harm=harm,
                    weights="raw" if weighted else "unit",
                    selection=selection,
                    held=held,
                    e_lo_w=e_lo_eff,
                    e_hi_w=nuis_exp_e_hi,
                    source_extra=dict(window=20000),
                    note=f"NUISANCE exp {gdir}/{os.path.basename(eb)}",
                )

        # 3. Stream A unseen NUISANCE converted banks (Pittsburgh_Tensions2019, T2K_NC1piplus_samples, tutorial AR23)
        #    All experiment banks enforce strict has_abs_rate=False normalized-data masking!
        #    Per Stream A §8 hygiene: Pittsburgh G18_02a is strictly CC-only (selection="cc", s_term mode="off",
        #    exact option3 CC-conditioning) and flux-corrupted NUWRO_Pittsburgh2019 is permanently skipped.
        if is_stream_a and stream_a_nuisance_root:
            unseen_budget = 0.035 if ch.endswith("_Ar40") else 0.060
            for gtag, name, release, tune, gdir, sub_kind, unseen_sel in STREAM_A_UNSEEN_GENS:
                eb_list = _find_unseen_exp_banks(
                    stream_a_nuisance_root,
                    gdir,
                    sub_kind,
                    ch,
                    e_lo=e_lo_eff,
                    e_hi=nuis_exp_e_hi,
                    skipped_out=skipped_empty_banks,
                )
                if not eb_list:
                    continue
                harm = HARMONISE_BY_GEN[name]
                per_bank_share = unseen_budget / float(len(eb_list))
                for b_idx, (bname, eb_path) in enumerate(eb_list):
                    if unseen_sel == "cc":
                        # CC-only experiment bank (like GiBUU exp): train K + option3 CC-conditioned C_list
                        # with s_term mode="off" (no sigma_CC vs sigma_tot s_head bias, has_abs_rate=False).
                        sterm_unseen: dict[str, Any] = dict(mode="off")
                        nf = len(glob.glob(f"{eb_path}/h5_shards_1M_v2/train/*.h5"))
                        mode_note = "selection=cc, option3, s_mode=off, has_abs_rate=False"
                    else:
                        fb, nf = _exp_flux_block(eb_path, e_lo=e_lo_eff, e_hi=nuis_exp_e_hi)
                        sterm_unseen = dict(mode="flux_tilt", flux=fb)
                        mode_note = "flux_tilt, has_abs_rate=False"
                    suffix = f"_{b_idx}" if len(eb_list) > 1 else ""
                    add_world(
                        channel=ch,
                        tag=f"{ch}__{gtag}_exp{suffix}",
                        name=name,
                        release=release,
                        tune=tune,
                        share=per_bank_share,
                        src_glob=f"{eb_path}/h5_shards_1M_v2/train/*.h5",
                        s_term=sterm_unseen,
                        harm=harm,
                        weights="unit",
                        selection=unseen_sel,
                        held=False,
                        normalized_only=True,
                        e_lo_w=e_lo_eff,
                        e_hi_w=nuis_exp_e_hi,
                        source_extra=dict(window=20000),
                        note=f"Stream A unseen NUISANCE {gdir}/{bname} ({nf} files, {mode_note})",
                    )

        # Normalize shares within this channel to sum == 1.0 across active (non-held-out) worlds.
        ch_worlds = worlds[start_idx:]
        tot_s = sum(w["share"] for w in ch_worlds if not w["held_out"])
        if tot_s <= 0.0:
            raise ValueError(f"Channel {ch} has zero active share!")
        for w in ch_worlds:
            if not w["held_out"]:
                w["share"] = w["share"] / tot_s
        n_rows_ch = int(ch_rows.get(ch, rows_per_shard))
        n_shards_ch = max(1, int(math.ceil(n_rows_ch / rows_per_shard)))
        rps_ch = int(math.ceil(n_rows_ch / n_shards_ch))
        channel_summaries[ch] = dict(
            projectile=proj,
            target=tgt,
            target_rows=n_rows_ch,
            shards=n_shards_ch,
            rows_per_shard=rps_ch,
            val_rows=int(val_rows_per_channel),
            channel_weight=float(base_weights.get(ch, 1.0 / len(chan_list))),
            active_worlds=[w["tag"] for w in ch_worlds if not w["held_out"]],
            held_out_worlds=[w["tag"] for w in ch_worlds if w["held_out"]],
        )

    # Hard Stream A safety assertion: never leak held-out OOD benchmark tunes or §8 corrupted Pittsburgh NuWro,
    # and never admit CC-only Pittsburgh G18_02a as selection="incl"!
    if is_stream_a:
        for w in worlds:
            if w.get("held_out") or float(w.get("share", 0.0) or 0.0) <= 0.0:
                continue
            src_glob_s = str((w.get("source") or {}).get("glob", ""))
            tokens = {str(w.get("tune", "")), str(w.get("release", "")), str(w.get("tag", "")), src_glob_s}
            for excl in STREAM_A_EXCLUDED_OOD_TUNES:
                if any(excl in tok for tok in tokens):
                    raise RuntimeError(
                        f"Stream A OOD holdout violation: active training world {w['tag']} matches excluded tune {excl!r}"
                    )
            for bad_gen in STREAM_A_EXCLUDED_CORRUPTED_GENS:
                if any(bad_gen in tok for tok in tokens):
                    raise RuntimeError(
                        f"Stream A §8 corrupted-bank violation: active training world {w['tag']} matches excluded {bad_gen!r}"
                    )
            if "pitt_g18_02a" in str(w.get("tag", "")) and w.get("selection") != "cc":
                raise RuntimeError(
                    f"Stream A §8 CC-only violation: {w['tag']} must use selection='cc', got {w.get('selection')!r}"
                )

    # Normalize channel weights across included channels
    cw_sum = sum(v["channel_weight"] for v in channel_summaries.values())
    for v in channel_summaries.values():
        v["channel_weight"] = v["channel_weight"] / cw_sum

    plan = dict(
        contract="m2_multichan_v2_stream_a" if is_stream_a else "m2_multichan_v1",
        campaign_profile=campaign_profile,
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        energy_support=dict(e_lo=e_lo_eff, e_hi=e_hi_eff),
        excluded_ood_tunes=sorted(STREAM_A_EXCLUDED_OOD_TUNES) if is_stream_a else [],
        skipped_empty_banks=skipped_empty_banks,
        zdim=16,
        ndial=ndial,
        dial_names=dial_names,
        seed=int(seed),
        cap=10.0,
        holdout_gibuu=bool(holdout_gibuu),
        remnant_smear=dict(sigma_GeV=0.0, ablation="rsmear_off"),
        s_quadrature=dict(order=ST.DEFAULT_ORDER, max_panel=ST.DEFAULT_MAX_PANEL, version=ST.VERSION),
        channels=channel_summaries,
        worlds=worlds,
    )
    if legacy_e_hi_cap is not None:
        plan["legacy_e_hi_cap"] = float(legacy_flat_e_hi)
    if high_e_supplement_root:
        plan["high_e_supplement_root"] = str(high_e_supplement_root)
    if allow_high_e_beyond_9_gev and e_hi_eff > MAX_ALLOWED_E_HI + 1e-12:
        plan["allow_high_e_beyond_9_gev"] = True
        plan["high_e_rate_coverage"] = audit_high_e_rate_coverage(plan, fail_if_missing=require_high_e_abs_rate)
    cap_eff = validate_slot_cap(slot_cap)
    if cap_eff != DEFAULT_SLOT_CAP:
        plan["slot_cap"] = cap_eff
    plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    Path(plan_out).parent.mkdir(parents=True, exist_ok=True)
    Path(plan_out).write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def make_registry_from_plan(plan: dict) -> dict:
    """Compact worlds.json registry stored in shard root (mirrors zp.make_mixed.registry)."""
    legacy_cap = plan.get("legacy_e_hi_cap")
    allow_hi = bool(plan.get("allow_high_e_beyond_9_gev", False)) or (
        (legacy_cap is not None) and (float(plan.get("e_hi", DEFAULT_E_HI)) > MAX_ALLOWED_E_HI + 1e-12)
    )
    e_lo_eff, e_hi_eff = _resolve_plan_energy_bounds(
        float(plan.get("e_lo", DEFAULT_E_LO)),
        float(plan.get("e_hi", DEFAULT_E_HI)),
        legacy_e_hi_cap=float(legacy_cap) if legacy_cap is not None else None,
        allow_high_e_beyond_9_gev=allow_hi,
    )
    keep = (
        "tag",
        "channel",
        "projectile",
        "target",
        "name",
        "release",
        "tune",
        "selection",
        "s_mode",
        "s_term",
        "e_lo_w",
        "e_hi_w",
        "has_abs_rate",
        "rate_total_1e38",
        "log_rate_total_1e38",
        "normalized_only",
        "weights",
        "share",
        "held_out",
        "dial_world",
        "note",
    )
    out = dict(
        contract=plan["contract"],
        campaign_profile=plan.get("campaign_profile", "v1"),
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        energy_support=dict(e_lo=e_lo_eff, e_hi=e_hi_eff),
        excluded_ood_tunes=list(plan.get("excluded_ood_tunes", [])),
        zdim=plan["zdim"],
        ndial=plan["ndial"],
        dial_names=plan["dial_names"],
        seed=plan["seed"],
        cap=plan["cap"],
        holdout_gibuu=plan.get("holdout_gibuu", False),
        remnant_smear=plan.get("remnant_smear"),
        s_quadrature=plan.get("s_quadrature"),
        channels=plan["channels"],
        plan_sha256=plan["plan_sha256"],
        worlds=[
            {k: w.get(k) for k in keep} | dict(harmonise=w["source"].get("harmonise", []))
            for w in plan["worlds"]
        ],
    )
    if legacy_cap is not None:
        out["legacy_e_hi_cap"] = float(legacy_cap)
    if allow_hi and e_hi_eff > MAX_ALLOWED_E_HI + 1e-12:
        out["allow_high_e_beyond_9_gev"] = True
    if "slot_cap" in plan:
        out["slot_cap"] = resolve_slot_cap(plan)
    return out


# --------------------------------------------------------------------------- Multi-target row encoding
def _classify_open_window_multichan(
    path: str,
    start: int,
    stop: int | None,
    ext,
    split: str = "train",
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    allow_high_e_beyond_9_gev: bool = False,
) -> tuple[dict[str, int], dict[str, int], np.ndarray]:
    """Classify rows in [start, stop) over ``[e_lo, e_hi)`` needing the extended open-remnant catalog.

    Replaces ``zp.build_open.classify_window`` (which hardcodes ``e >= 0.2``) and includes both
    ``A > 1`` open-catalog remnants (``c >= open_legacy_count``) and ``A == 1`` light residuals
    (n=2112, p=2212) cleanly down to configurable ``e_lo`` (e.g., ``0.11 GeV``) and optionally
    above ``9.0 GeV`` when ``allow_high_e_beyond_9_gev=True``.
    """
    from nutmeg.data.nuclear_pdg import ion_pdg_code_from_AZ

    legacy_n = int(ext.open_legacy_count)
    with h5py.File(path, "r") as f:
        g = f[split]
        stop = len(g["initial_p4"]) if stop is None else int(stop)
        e = g["initial_p4"][start:stop, 0, 0]
        a_arr = g["remnant_A"][start:stop]
        z_arr = g["remnant_Z"][start:stop]
        p_arr = g["remnant_present"][start:stop]
    if allow_high_e_beyond_9_gev:
        inw = np.isfinite(e) & (e >= float(e_lo)) & (e < float(e_hi))
    else:
        hi_cap = min(float(e_hi), 9.0)
        inw = np.isfinite(e) & (e >= float(e_lo)) & (e <= min(hi_cap - 1e-6, 8.999999)) & (e < hi_cap)
    out: Counter = Counter()
    by: Counter = Counter()
    idx: list[int] = []
    for i in np.flatnonzero(inw).tolist():
        a, z, p = int(a_arr[i]), int(z_arr[i]), bool(p_arr[i])
        if not p:
            out["no_remnant"] += 1
            continue
        if a == 1:
            if z in (0, 1):
                pdg = 2112 if z == 0 else 2212
                out["open"] += 1
                by[str(pdg)] += 1
                idx.append(start + i)
            else:
                out["outside_open"] += 1
            continue
        c = ext.index.get((ion_pdg_code_from_AZ(a, z), 2))
        if c is None:
            out["outside_open"] += 1
        elif c < legacy_n:
            out["stock"] += 1
        else:
            out["open"] += 1
            by[str(ion_pdg_code_from_AZ(a, z))] += 1
            idx.append(start + i)
    return dict(out), dict(by.most_common()), np.asarray(idx, dtype=np.int64)


def _with_effective_residual_last(original):
    def pack(classes, catalog):
        stock_order = original(classes, catalog)
        residual = catalog.role[classes] == 2
        category = torch.where(classes == 0, 2, residual.long())
        residual_order = torch.argsort(category, dim=1, stable=True)
        return torch.where(residual.any(1, keepdim=True), residual_order, stock_order)

    return pack


def _filter_rows_for_channel_and_forbidden(
    path: str,
    split: str,
    start: int,
    stop: int,
    proj: int,
    tgt: int,
    *,
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    slot_cap: int = DEFAULT_SLOT_CAP,
    allow_high_e_beyond_9_gev: bool = False,
    return_cap_stats: bool = False,
):
    """Return H5 row indices in [start, stop) matching (proj, tgt), E in [e_lo, e_hi), slot_cap, and ZERO forbidden PDGs."""
    cap = validate_slot_cap(slot_cap)
    if allow_high_e_beyond_9_gev:
        e_lo_f, e_hi_f = float(e_lo), float(e_hi)
        if not (math.isfinite(e_lo_f) and math.isfinite(e_hi_f) and 0.0 < e_lo_f < e_hi_f <= HIGH_E_NEXTLEG_MAX_E_HI + 1e-12):
            raise ValueError(f"Invalid high-E support bounds: ({e_lo_f}, {e_hi_f})")
    else:
        e_lo_f, e_hi_f = resolve_energy_support(None, default_e_lo=e_lo, default_e_hi=e_hi)
    with h5py.File(path, "r") as f:
        g = f[split]
        ipdg = g["initial_pdg"][start:stop]
        e = g["initial_p4"][start:stop, 0, 0]
        keep = (ipdg[:, 0] == proj) & (ipdg[:, 1] == tgt) & np.isfinite(e) & (e >= e_lo_f) & (e < e_hi_f)
        sel = np.flatnonzero(keep)
        if len(sel) == 0:
            empty = np.empty(0, dtype=np.int64)
            return (empty, 0, 0) if return_cap_stats else (empty, 0)
        lo, hi = int(sel[0]), int(sel[-1]) + 1
        rel = sel - lo
        fpdg = g["final_pdg"][start + lo : start + hi][rel]
        fmask = g["final_mask"][start + lo : start + hi][rel].astype(bool)
        r_pres = g["remnant_present"][start + lo : start + hi][rel].astype(bool) if "remnant_present" in g else None
        r_z = g["remnant_Z"][start + lo : start + hi][rel] if "remnant_Z" in g else None

    forbidden = np.zeros(len(sel), dtype=bool)
    for bad_pdg in FORBIDDEN_PDGS:
        forbidden |= ((fpdg == bad_pdg) & fmask).any(axis=1)
    # Also guard pseudo-remnant A=1, Z=-1 (999990010) in remnant_A/Z columns
    if r_pres is not None and r_z is not None:
        forbidden |= r_pres & (r_z < 0)
    n_forb = int(forbidden.sum())

    over_cap, _ = count_cap_out_of_scope({"final_mask": fmask, "remnant_present": r_pres}, cap)
    cap_oos_mask = over_cap & ~forbidden
    n_cap_oos = int(cap_oos_mask.sum())

    idx = start + sel[~forbidden & ~over_cap]
    if return_cap_stats:
        return idx.astype(np.int64), n_forb, n_cap_oos
    return idx.astype(np.int64), n_forb


_EXT_ENV_CACHE: dict[tuple[int, int], tuple[dict, dict]] = {}


def open_env_multichan(unified_catalog: dict, *, slot_cap: int = DEFAULT_SLOT_CAP) -> tuple[dict, dict]:
    """Extended TargetPreparer env supporting open nuclear remnants, ordinary nu_e (PDG=12), and slot_cap in {33,64,120}."""
    cap = validate_slot_cap(slot_cap)
    key = (id(unified_catalog), cap)
    if key in _EXT_ENV_CACHE:
        return _EXT_ENV_CACHE[key]

    from zp import build_open
    from zp import build_world as BW

    A = BW._ar()
    E_base = A.env("cpu")
    stock_cat = E_base["m"].catalog
    if cap > int(E_base["m"].capacity):
        tp_stock = build_open._preparer_cls()(stock_cat, cap, E_base["m"].topology_factorization, device="cpu")
        E = dict(E_base, tp=tp_stock)
    else:
        E = E_base

    has_nue = bool(((unified_catalog["pdg"] == 12) & ~unified_catalog["nuc"]).any())
    if not has_nue:
        E_b, E2_b = build_open.open_env(unified_catalog)
        if cap > int(E_b["m"].capacity):
            tp_ext = build_open._TrackingPreparer(E2_b["tp"].catalog, cap, E_b["m"].topology_factorization, device="cpu")
            E2_b = dict(E2_b, tp=tp_ext)
            E_b = E
        pair = (E_b, E2_b)
        _EXT_ENV_CACHE[key] = pair
        return pair

    # Pass 1: extend stock catalog with all nuclear open remnants (indices < nue_idx)
    nue_idx = int(unified_catalog["nue_class"])
    nuc_only = {
        k: (v[:nue_idx] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == len(unified_catalog["pdg"]) else v)
        for k, v in unified_catalog.items()
    }
    ext = build_open.extend_catalog(stock_cat, nuc_only)

    # Pass 2: append ordinary nu_e (PDG=12, role=0) mirroring stock -12 with Le=+1!
    i_m12 = int(((stock_cat.pdg == -12) & (stock_cat.role == 0)).nonzero()[0, 0].item())
    table = ext.table
    nue_prop = stock_cat.properties[i_m12].clone()
    # Flip Le feature (-1.0 -> +1.0) at index 4 (verified on stock -12 vs 14)
    nue_prop[4] = 1.0
    nue_q = stock_cat.quantum[i_m12].clone()
    nue_q[2] = abs(int(nue_q[2].item()))  # +1 (or +3 if 3x scaled; matches stock -12 sign flip)
    nue_sid = torch.tensor([table.encode_pdg(12)], dtype=ext.species_id.dtype)

    bufs = dict(
        pdg=torch.cat((ext.pdg, torch.tensor([12], dtype=ext.pdg.dtype))),
        role=torch.cat((ext.role, torch.tensor([0], dtype=ext.role.dtype))),
        reference_mass=torch.cat((ext.reference_mass, torch.tensor([0.0], dtype=ext.reference_mass.dtype))),
        properties=torch.cat((ext.properties, nue_prop[None])),
        species_id=torch.cat((ext.species_id, nue_sid)),
        quantum=torch.cat((ext.quantum, nue_q[None])),
        mode_value=torch.cat((ext.mode_value, stock_cat.mode_value[i_m12 : i_m12 + 1])),
        mode_variable=torch.cat((ext.mode_variable, stock_cat.mode_variable[i_m12 : i_m12 + 1])),
        mode_valid=torch.cat((ext.mode_valid, stock_cat.mode_valid[i_m12 : i_m12 + 1])),
    )
    ext.index[(12, 0)] = nue_idx
    ext.entries.append(dict(pdg=12, role=0, modes=[{"kind": "fixed", "provenance": "massless_neutrino_nue"}], open_class=nue_idx))
    ext.mode_kinds.append(["fixed"])
    keys_sorted = {k_: rank + 1 for rank, k_ in enumerate(sorted(ext.index))}
    pl, rl = bufs["pdg"].tolist(), bufs["role"].tolist()
    bufs["identity_key"] = torch.tensor([0] + [keys_sorted[(p, r)] for p, r in zip(pl[1:], rl[1:])], dtype=ext.identity_key.dtype)
    for k, v in bufs.items():
        setattr(ext, k, v)
    assert len(ext.pdg) == len(unified_catalog["pdg"]), (len(ext.pdg), len(unified_catalog["pdg"]))
    tp = build_open._TrackingPreparer(ext, max(int(E["m"].capacity), cap), E["m"].topology_factorization, device="cpu")
    E2 = dict(E, tp=tp, m=build_open.ModelView(E["m"], ext))
    _EXT_ENV_CACHE[key] = (E, E2)
    return E, E2


HIGH_E_SHELL_REL_TOL: float = 2e-6
HIGH_E_BRC_ROUNDTRIP_ABS_TOL: float = 1e-6
HIGH_E_BRC_ROUNDTRIP_REL_TOL: float = 1e-6


def _convert_rows_high_e(E: dict, raw: dict, stats: dict, A: Any) -> dict | None:
    """High-energy equivalent of ``build_ar.convert_rows`` for ``allow_high_e_beyond_9_gev=True``.

    Eliminates two legacy ``<9 GeV`` false-drop artifacts while preserving every physical invariant:
      1. Replaces the legacy float32 flow-matching ``tp.decode(t)`` ``2e-6`` roundtrip cut
         (which dropped 13–19% of valid 10–50 GeV rows due to ~3.5 keV float32 rounding and
         biased ``<E_nu>`` downward) with an exact float64 BRC ``dec['p4_cm']`` roundtrip check
         against ``proj['p4_cm']`` (typically ``~1e-14 GeV``).
      2. Uses an energy-scaled float32-safe on-shell tolerance (``max(shell_tol, 2e-6 * E^2)``)
         for the pre-projection raw-H5 check, because GENIE's float32 4-vectors at 30–50 GeV have
         ``~2e-7 * E^2`` ULP rounding before ``peel.project_truth`` projects them onto exact
         float64 on-shell ``<= 1e-14``.
    """
    if not (hasattr(A, "sub") and "brc" in E and "peel" in E):
        return A.convert_rows(E, raw, stats)
    tp, subset, brc, peel, m = E["tp"], A.sub, E["brc"], E["peel"], E["m"]
    w = raw["event_loss_weight"]
    bad = (
        raw["was_truncated"]
        | raw["remnant_mass_approximated"]
        | (raw["target_recoil_present"] & ~raw["target_recoil_matches_closure"])
        | ~torch.isfinite(w)
        | (w < 0)
    )
    stats["flag_cut"] += int(bad.sum())
    ids = np.flatnonzero(~bad.numpy())
    if not len(ids):
        return None
    raw = subset(raw, ids)
    t, kept, ndrop = A._build_targets_safe(E, raw)
    stats["build_exception"] += ndrop
    if t is None:
        return None
    raw = subset(raw, kept)
    if "nuclear_support_valid" in t and not bool(t["nuclear_support_valid"].all()):
        raise A.Fatal("new nuclear support counterexample; never filter it")

    # Energy-scaled float32-safe pre-projection on-shell check on fixed-mass visible slots.
    p4_d = t["p4"].double()
    m_d = t["masses"].double()
    sm_b = t["slot_mask"].bool()
    var_b = t["variable"].bool()
    shell_res = (p4_d[..., 0].square() - p4_d[..., 1:].square().sum(-1) - m_d.square()).abs()
    shell_tol_base = float(getattr(E.get("geometry"), "SHELL_TOL", 1e-5))
    shell_tol_scaled = (HIGH_E_SHELL_REL_TOL * p4_d[..., 0].square()).clamp_min(shell_tol_base)
    shell_ok_hi = t["shell_valid"] | ((shell_res <= shell_tol_scaled) | ~sm_b | var_b).all(-1)
    # Recompute validity allowing float32 high-E shell ULP rounding that peel.project_truth will fix.
    rad_clip = t["radial_clipped"].any(1) if "radial_clipped" in t else torch.zeros_like(shell_ok_hi)
    ok_t = (
        (t["valid"] | (~t["shell_valid"] & shell_ok_hi))
        & shell_ok_hi
        & t["closure_valid"]
        & t["ledger_valid"]
        & ~t["unsupported_boundary"]
        & ~rad_clip
    )
    stats["target_cut"] += int((~ok_t).sum())
    t = subset(t, ok_t)
    raw = subset(raw, ok_t)
    if not len(raw["initial_p4"]):
        return None

    b = tp.prepare_initial(raw)
    ref = m.catalog.reference_mass[t["classes"]]
    proj = peel.project_truth(t["p4"], t["masses"], t["slot_mask"], t["P"], t["basis"])
    e = brc.encode(
        proj["p4_cm"],
        t["masses"],
        t["slot_mask"],
        proj["W"],
        t["fixed_mass"],
        t["mass_lower"],
        t["variable"],
        ref,
    )
    ok_brc = e["valid"] & proj["converged"]
    stats["brc_cut"] += int((~ok_brc).sum())
    sel = ok_brc.nonzero().flatten()
    if not len(sel):
        return None
    t = subset(t, sel)
    b = subset(b, sel)
    ref = ref[sel]
    proj_p4_cm = proj["p4_cm"][sel].double()
    e = {k: (v[sel] if torch.is_tensor(v) and v.dim() and len(v) == len(ok_brc) else v) for k, v in e.items()}

    t = m.angular_masks(t["classes"], t)
    north = torch.zeros_like(e["direction"])
    north[..., 2] = 1
    dm = t["direction_mask"].to(e["direction"].device)
    radial = e["radial"].to(t["radial"]).masked_fill(~t["radial_mask"], 0)
    direction = torch.where(dm[..., None], e["direction"], north).to(t["direction"])
    mass_coordinate = e["mass_coordinate"].to(t["mass_coordinate"]).masked_fill(~t["mass_mask"], 0)

    r = torch.arange(len(sel))
    pidx = b["projectile_index"].long()
    beam = b["initial_p4"][r, pidx]
    kmag = E["brc_kmag"](beam, t["P"], t["W"])
    scal = E["scalar_context"](b["initial_p4"][r, pidx, 0], t["W"])
    pdg = m.catalog.pdg[t["classes"]].abs()
    role0 = m.catalog.role[t["classes"]] == 0
    lep = ((pdg == 13) | (pdg == 14)) & t["slot_mask"].bool() & role0
    out = dict(
        **{k: b[k] for k in E["INIT_KEYS"]},
        classes=t["classes"].to(torch.int16),
        modes=t["modes"].to(torch.int16),
        fixed_mass=t["fixed_mass"].float(),
        variable=t["variable"].bool(),
        slot_mask=t["slot_mask"].bool(),
        scalars=scal.float(),
        weight=b["event_loss_weight"].float(),
        lead=lep[:, 0],
        lep_ok=lep.sum(1) == 1,
        lep_slot=lep.long().argmax(1).to(torch.int8),
        fixed_mass64=t["fixed_mass"].double(),
        mass_lower=t["mass_lower"].double(),
        reference=ref.double(),
        kmag=kmag.double(),
        W=t["W"].double(),
        P=t["P"].double(),
        basis=t["basis"].double(),
        beam=beam.double(),
        source_row_id=b["source_row_id"].to(torch.int64),
    )
    out["initial_species_id"] = out["initial_species_id"].to(torch.int32)
    out["projectile_index"] = out["projectile_index"].to(torch.int8)
    out["initial_masses"] = out["initial_masses"].float()

    # Exact float64 BRC decode + roundtrip verification (replaces legacy float32 tp.decode cut).
    dec = brc.decode(
        radial.double(),
        direction.double(),
        mass_coordinate.double(),
        out["fixed_mass64"],
        out["mass_lower"],
        out["variable"],
        out["slot_mask"],
        out["P"],
        out["basis"],
        reference_mass=out["reference"],
    )
    ok_dec = dec["valid"]
    stats["decode_cut"] += int((~ok_dec).sum())
    rt_diff = (dec["p4_cm"].double() - proj_p4_cm).masked_fill(~out["slot_mask"][..., None], 0.0).abs()
    rt_tol = HIGH_E_BRC_ROUNDTRIP_ABS_TOL + HIGH_E_BRC_ROUNDTRIP_REL_TOL * proj_p4_cm.abs()
    ok_rt = (rt_diff <= rt_tol).all(-1).all(-1)
    stats["roundtrip_cut"] += int((ok_dec & ~ok_rt).sum())
    ok_final = ok_dec & ok_rt
    if not bool(ok_final.any()):
        return None
    out = {k: v[ok_final] for k, v in out.items()}
    out["p"] = dec["p4_cm"][ok_final]
    return out


def _make_rows_high_e(
    E: dict,
    BW,
    A,
    path: str,
    world_tag: str,
    *,
    weight_col: str = "metadata/wght",
    start: int = 0,
    stop: int | None = None,
    chunk: int = 16384,
    rows_idx: np.ndarray | None = None,
    skip_identity: bool = True,
    harmonise: tuple[str, ...] = (),
    seed: int = 20261122,
    split: str = "train",
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = HIGH_E_NEXTLEG_MAX_E_HI,
    e0_col: bool = True,
) -> tuple[dict | None, dict]:
    """High-energy equivalent of ``zp.build_world.make_rows`` admitting ``[e_lo, e_hi)`` beyond 9 GeV.

    Preserves the exact ``build_world.make_rows`` conversion contract (``_harmonise``, ``_skip_unknown``,
    ``_targets_skip``, ``validate_initial``, ``A.convert_rows``, ``zp_raw_weight``, ``zp_E0``) without
    mutating frozen ``zp/build_world.py``, while leaving ``allow_high_e_beyond_9_gev=False`` strictly on
    ``BW.make_rows`` (which enforces ``E0 < 9.0`` and ``rows_9_10 == 0``).
    """
    key = (path, weight_col, split)
    if key not in E["banks"]:
        E["banks"][key] = E["Bank"](path, split, weight_dataset=weight_col)
    bank = E["banks"][key]
    stop = bank.rows if stop is None else int(stop)
    idx_all = np.arange(start, stop) if rows_idx is None else np.asarray(rows_idx, dtype=np.int64)
    with h5py.File(path, "r") as f:
        g = f[split]
        energy = g["initial_p4"][:, 0, 0][idx_all] if rows_idx is not None else g["initial_p4"][start:stop, 0, 0]
        wcol = g[weight_col][:] if weight_col else None
        wraw = wcol[idx_all] if wcol is not None else np.ones(len(idx_all), dtype=np.float64)

    e_lo_f, e_hi_f = float(e_lo), float(e_hi)
    venergy = np.isfinite(energy) & (energy >= e_lo_f) & (energy < e_hi_f)
    stats: dict[str, Any] = dict(
        world=world_tag,
        source=path,
        weight_col=weight_col,
        rows_in=int(len(idx_all)),
        energy_kept=int(venergy.sum()),
        species_cut=0,
        species_skipped={},
        flag_cut=0,
        build_exception=0,
        target_cut=0,
        roundtrip_cut=0,
        brc_cut=0,
        decode_cut=0,
        identity_cut=0,
        identity_skipped={},
        support_cut=0,
        allow_high_e_beyond_9_gev=True,
    )
    orig = A._build_targets_safe
    if skip_identity:
        A._build_targets_safe = BW._targets_skip(A, stats)
    known = BW.catalog_pdgs(E)
    tabs = []
    sel = idx_all[venergy]
    wsel = wraw[venergy]
    esel = energy[venergy]
    pos = {int(r): i for i, r in enumerate(sel.tolist())}
    try:
        for s in range(0, len(sel), chunk):
            ids = sel[s : s + chunk]
            try:
                raw = bank.read(ids)
            except Exception as exc:
                raw = None
                stats.setdefault("chunk_read_errors", []).append(str(exc)[:200])
            if raw is None:
                continue
            if harmonise:
                raw = BW._harmonise(raw, harmonise, seed, stats, E)
                if raw is None:
                    continue
            raw = BW._skip_unknown(raw, known, stats)
            if raw is None:
                continue
            E["m"].catalog.nuclear_support.validate_initial(raw)
            t = _convert_rows_high_e(E, raw, stats, A)
            if t is not None:
                t["zp_raw_weight"] = torch.tensor(
                    [float(wsel[pos[int(r)]]) for r in t["source_row_id"].tolist()], dtype=torch.float64
                )
                if e0_col:
                    t["zp_E0"] = torch.tensor(
                        [float(esel[pos[int(r)]]) for r in t["source_row_id"].tolist()], dtype=torch.float64
                    )
                tabs.append(t)
    finally:
        A._build_targets_safe = orig

    if not tabs:
        stats.update(rows_out=0)
        return None, stats
    tab = {k: torch.cat([x[k] for x in tabs]) for k in tabs[0]}
    e0 = tab["initial_p4"][:, 0, 0]
    stats.update(
        rows_out=int(len(e0)),
        max_E0=float(e0.max()),
        min_E0=float(e0.min()),
        rows_9_10=int(((e0 >= 9.0) & (e0 < 10.0)).sum()),
    )
    assert stats["min_E0"] >= e_lo_f - 1e-6 and stats["max_E0"] < e_hi_f + 1e-6, (
        f"High-E support bounds [{e_lo_f}, {e_hi_f}) violated: min={stats['min_E0']}, max={stats['max_E0']}"
    )
    return tab, stats


_MISSING_ATTR = object()


def _set_attr_safe(obj: Any, attr: str, value: Any) -> None:
    try:
        setattr(obj, attr, value)
    except (AttributeError, TypeError):
        object.__setattr__(obj, attr, value)


def _unique_nuclear_supports(*envs: dict) -> list[Any]:
    """Return unique non-None ``catalog.nuclear_support`` objects across stock/ext builder envs."""
    supports: list[Any] = []
    seen: set[int] = set()
    for env in envs:
        if not isinstance(env, dict):
            continue
        for key in ("m", "tp"):
            holder = env.get(key)
            cat = getattr(holder, "catalog", None) if holder is not None else None
            sup = getattr(cat, "nuclear_support", None) if cat is not None else None
            if sup is not None and id(sup) not in seen:
                seen.add(id(sup))
                supports.append(sup)
    return supports


def encode_h5_window_multichan(
    path: str,
    world_tag: str,
    *,
    projectile: int,
    target: int,
    unified_catalog: dict,
    weight_col: str = "metadata/wght",
    start: int = 0,
    stop: int | None = None,
    harmonise: tuple[str, ...] = (),
    split: str = "train",
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    slot_cap: int = DEFAULT_SLOT_CAP,
    allow_high_e_beyond_9_gev: bool = False,
) -> tuple[dict | None, dict]:
    """Encode an H5 [start, stop) window for any (projectile, target) with forbidden-PDG, target & slot_cap filter."""
    from zp import build_world as BW

    from nutmeg.data import full_event_cm_preparation as prep

    cap = validate_slot_cap(slot_cap)
    if allow_high_e_beyond_9_gev:
        e_lo_f, e_hi_f = float(e_lo), float(e_hi)
        if not (math.isfinite(e_lo_f) and math.isfinite(e_hi_f) and 0.0 < e_lo_f < e_hi_f <= HIGH_E_NEXTLEG_MAX_E_HI + 1e-12):
            raise ValueError(f"Invalid high-E support bounds: ({e_lo_f}, {e_hi_f})")
    else:
        e_lo_f, e_hi_f = resolve_energy_support(None, default_e_lo=e_lo, default_e_hi=e_hi)
    spec = TARGET_INFO[int(target)]
    with h5py.File(path, "r") as f:
        n_total = len(f[split]["initial_p4"])
    stop = n_total if stop is None else min(n_total, int(stop))
    if start >= stop:
        return None, dict(rows_out=0, forbidden_cut=0, cap_out_of_scope=0, slot_cap=cap)

    sel_idx, n_forb, n_cap_oos = _filter_rows_for_channel_and_forbidden(
        path,
        split,
        start,
        stop,
        projectile,
        target,
        e_lo=e_lo_f,
        e_hi=e_hi_f,
        slot_cap=cap,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
        return_cap_stats=True,
    )
    if len(sel_idx) == 0:
        return None, dict(rows_out=0, forbidden_cut=n_forb, cap_out_of_scope=n_cap_oos, slot_cap=cap)

    stock, ext = open_env_multichan(unified_catalog, slot_cap=cap)
    supports = _unique_nuclear_supports(stock, ext)
    saved_supports = [
        (
            sup,
            (
                sup.projectile_pdg,
                sup.target_pdg,
                sup.A,
                sup.mass,
                getattr(sup, "energy_min", _MISSING_ATTR),
                getattr(sup, "energy_max", _MISSING_ATTR),
            ),
        )
        for sup in supports
    ]
    saved_eb = getattr(stock["m"], "energy_bounds", (DEFAULT_E_LO, 8.999999))
    try:
        for sup, (_, _, _, _, orig_emin, orig_emax) in saved_supports:
            _set_attr_safe(sup, "projectile_pdg", int(projectile))
            _set_attr_safe(sup, "target_pdg", int(target))
            _set_attr_safe(sup, "A", int(spec.A))
            _set_attr_safe(sup, "mass", float(spec.mass))
            if orig_emin is not _MISSING_ATTR and orig_emin is not None and float(e_lo_f) < float(orig_emin):
                _set_attr_safe(sup, "energy_min", float(e_lo_f))
            if (
                allow_high_e_beyond_9_gev
                and orig_emax is not _MISSING_ATTR
                and orig_emax is not None
                and float(e_hi_f) > float(orig_emax)
            ):
                _set_attr_safe(sup, "energy_max", float(e_hi_f))
        # Override frozen stock["m"].energy_bounds (delegated by ext["m"] ModelView) so BW.make_rows admits [e_lo_f, e_hi_f).
        hi_bound = float(e_hi_f) - 1e-6 if allow_high_e_beyond_9_gev else min(float(e_hi_f) - 1e-6, 8.999999)
        stock["m"].energy_bounds = (float(e_lo_f), hi_bound)
        with ExitStack() as es:
            es.enter_context(patch.object(prep, "pack_order", _with_effective_residual_last(prep.pack_order)))
            # Pass 1: stock catalog on sel_idx (with cap-matched stock env when cap > 33)
            A = BW._ar()
            if allow_high_e_beyond_9_gev:
                tab_s, st_s = _make_rows_high_e(
                    stock,
                    BW,
                    A,
                    path,
                    world_tag,
                    weight_col=weight_col,
                    start=start,
                    stop=stop,
                    rows_idx=sel_idx,
                    harmonise=harmonise,
                    split=split,
                    e_lo=e_lo_f,
                    e_hi=e_hi_f,
                    e0_col=True,
                )
            else:
                orig_env_s = A.env
                if cap > DEFAULT_SLOT_CAP:
                    A.env = lambda dev="cpu": stock
                try:
                    tab_s, st_s = BW.make_rows(
                        path,
                        world_tag,
                        weight_col=weight_col,
                        start=start,
                        stop=stop,
                        rows_idx=sel_idx,
                        harmonise=harmonise,
                        split=split,
                        e0_col=True,
                    )
                finally:
                    A.env = orig_env_s
            # Pass 2: extended catalog on open-remnant rows AND any row containing final-state nu_e (PDG=12)
            tab_o, st_o = None, None
            oidx_parts = []
            if not spec.free:
                _, _, oidx_all = _classify_open_window_multichan(
                    path,
                    start,
                    stop,
                    ext["tp"].catalog,
                    split=split,
                    e_lo=e_lo_f,
                    e_hi=e_hi_f,
                    allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
                )
                if len(oidx_all):
                    oidx_parts.append(np.intersect1d(sel_idx, oidx_all))
            # Check for final-state PDG=12 (nu_e NC events, dropped by stock pass species_cut)
            with h5py.File(path, "r") as f:
                g = f[split]
                rel = sel_idx - start
                fpdg = g["final_pdg"][start:stop][rel]
                fmask = g["final_mask"][start:stop][rel].astype(bool)
                has_12 = ((fpdg == 12) & fmask).any(axis=1)
                if has_12.any():
                    oidx_parts.append(sel_idx[has_12])
            if oidx_parts:
                oidx = np.unique(np.concatenate(oidx_parts))
                # Exclude any row already built by pass 1 (defensive dedup)
                if tab_s is not None:
                    done_s = tab_s["source_row_id"].long().numpy()
                    oidx = np.setdiff1d(oidx, done_s)
                if len(oidx):
                    if allow_high_e_beyond_9_gev:
                        tab_o, st_o = _make_rows_high_e(
                            ext,
                            BW,
                            A,
                            path,
                            world_tag,
                            weight_col=weight_col,
                            start=start,
                            stop=stop,
                            rows_idx=oidx,
                            harmonise=harmonise,
                            split=split,
                            e_lo=e_lo_f,
                            e_hi=e_hi_f,
                            e0_col=True,
                        )
                    else:
                        orig_env = A.env
                        A.env = lambda dev="cpu": ext
                        try:
                            tab_o, st_o = BW.make_rows(
                                path,
                                world_tag,
                                weight_col=weight_col,
                                start=start,
                                stop=stop,
                                rows_idx=oidx,
                                harmonise=harmonise,
                                split=split,
                                e0_col=True,
                            )
                        finally:
                            A.env = orig_env
    finally:
        for sup, (orig_proj, orig_tgt, orig_a, orig_mass, orig_emin, orig_emax) in saved_supports:
            _set_attr_safe(sup, "projectile_pdg", orig_proj)
            _set_attr_safe(sup, "target_pdg", orig_tgt)
            _set_attr_safe(sup, "A", orig_a)
            _set_attr_safe(sup, "mass", orig_mass)
            if orig_emin is not _MISSING_ATTR:
                _set_attr_safe(sup, "energy_min", orig_emin)
            if orig_emax is not _MISSING_ATTR:
                _set_attr_safe(sup, "energy_max", orig_emax)
        stock["m"].energy_bounds = saved_eb

    parts = [t for t in (tab_s, tab_o) if t is not None]
    if not parts:
        return None, dict(rows_out=0, forbidden_cut=n_forb, cap_out_of_scope=n_cap_oos, slot_cap=cap, stock=st_s, open=st_o)
    if len(parts) == 1:
        tab = parts[0]
    else:
        tab = {k: torch.cat([tab_s[k], tab_o[k]]) for k in tab_s}
        order = torch.argsort(tab["source_row_id"], stable=True)
        tab = {k: v[order] for k, v in tab.items()}

    # Seamlessly auto-pad legacy 32/33-slot tables up to slot_cap (64/120) or validate width.
    if cap > DEFAULT_SLOT_CAP and int(tab["slot_mask"].shape[1]) != cap:
        tab = pad_event_slots_to_cap(tab, cap)

    # Attach exact initial_pdg, initial_masses, initial_mask, lead/lep_ok/lep_slot (needed by MultiKinematicsContext + K91!).
    rids = tab["source_row_id"].long().numpy()
    with h5py.File(path, "r") as f:
        g = f[split]
        lo_i, hi_i = int(rids.min()), int(rids.max()) + 1
        rel = rids - lo_i
        ipdg = g["initial_pdg"][lo_i:hi_i][rel]
        imask = g["initial_mask"][lo_i:hi_i][rel] if "initial_mask" in g else np.ones((len(rids), 2), dtype=bool)
    tab = dict(tab)
    tab["initial_pdg"] = torch.from_numpy(ipdg.astype(np.int64))
    tab["initial_mask"] = torch.from_numpy(imask.astype(bool))
    ip4 = tab["initial_p4"].double()
    tab["initial_masses"] = (ip4[..., 0].square() - ip4[..., 1:].square().sum(-1)).clamp_min(0).sqrt().float()

    cls = tab["classes"].long()
    lep_codes = torch.tensor(lepton_family_codes(projectile), dtype=torch.long)
    lep = torch.isin(unified_catalog["pdg"][cls].abs(), lep_codes) & tab["slot_mask"].bool() & ~unified_catalog["nuc"][cls]
    tab["lead"] = lep[:, 0]
    tab["lep_ok"] = lep.sum(1) == 1
    tab["lep_slot"] = lep.long().argmax(1)

    e0 = tab["initial_p4"][:, 0, 0]
    if allow_high_e_beyond_9_gev:
        assert float(e0.max()) < float(e_hi_f) and float(e0.min()) >= float(e_lo_f) - 1e-6, (
            f"Energy support violated: [{e0.min()}, {e0.max()}] vs [{e_lo_f}, {e_hi_f})"
        )
    else:
        assert float(e0.max()) < float(e_hi_f) and float(e0.max()) < 9.0 and float(e0.min()) >= float(e_lo_f) - 1e-6, (
            f"Energy support violated: [{e0.min()}, {e0.max()}] vs [{e_lo_f}, {e_hi_f})"
        )
    detail = dict(
        rows_out=int(len(e0)),
        forbidden_cut=n_forb,
        cap_out_of_scope=n_cap_oos,
        slot_cap=cap,
        stock=st_s,
        open=st_o,
    )
    return tab, detail


# --------------------------------------------------------------------------- Stratified source & shard writer
def _hash_u64(*vals):
    from zp.rsmear import _splitmix

    h = np.uint64(0)
    for v in vals:
        h = _splitmix(np.asarray(v, dtype=np.int64).astype(np.uint64) ^ h)
    return h


class MultiChanWorldSource:
    """Streaming source for one (channel, world) with stratified mono round-robin & dial draws."""

    def __init__(
        self,
        wi: int,
        w: dict,
        plan: dict,
        unified_catalog: dict,
        *,
        split: str = "train",
        shard_offset: int = 0,
        num_shards: int = 1,
    ):
        self.wi = int(wi)
        self.w = w
        self.plan = plan
        self.ucat = unified_catalog
        self.split = split
        s = w["source"]
        self.kind = s["kind"]
        self.h5_split = "train" if self.kind == "h5_dial" else split
        src_glob = s["glob"]
        if split != "train":
            if self.kind == "h5_dial":
                # Held-out train_0009 (jobs 900-999) lives under /train/ with HDF5 group 'train'
                src_glob = src_glob.replace("_train_000[0-8].h5", "_train_0009.h5").replace("shard_000[0-8].h5", "shard_0009.h5")
            else:
                src_glob = src_glob.replace("/train/", f"/{split}/")
        self.files = sorted(glob.glob(src_glob))
        if not self.files:
            raise FileNotFoundError(f"No {split} files for {w['tag']}: {src_glob}")
        self.proj = int(w["projectile"])
        self.tgt = int(w["target"])
        self.slot_cap = resolve_slot_cap(plan)
        legacy_cap = plan.get("legacy_e_hi_cap")
        self.allow_high_e = (legacy_cap is not None) and (float(plan.get("e_hi", DEFAULT_E_HI)) > MAX_ALLOWED_E_HI + 1e-12)
        if self.allow_high_e:
            self.e_lo_g, self.e_hi_g = _resolve_plan_energy_bounds(
                float(plan.get("e_lo", DEFAULT_E_LO)),
                float(plan.get("e_hi", DEFAULT_E_HI)),
                legacy_e_hi_cap=float(legacy_cap),
                allow_high_e_beyond_9_gev=True,
            )
            self.e_lo = max(self.e_lo_g, float(w.get("e_lo_w", self.e_lo_g)))
            self.e_hi = min(self.e_hi_g, float(w.get("e_hi_w", self.e_hi_g)))
        else:
            self.e_lo_g, self.e_hi_g = resolve_energy_support(plan)
            self.e_lo, self.e_hi = resolve_world_energy_support(
                w, default_e_lo=self.e_lo_g, default_e_hi=self.e_hi_g
            )
        # On compound targets (H2O, C8H8, CH), skip shards that contain zero rows for (proj, tgt) (e.g. GiBUU H2O splits O16 and p)
        if self.tgt == 2212 and ("H2O" in src_glob or "C8H8" in src_glob or "_CH/" in src_glob):
            kept_files = []
            for fp in self.files:
                with h5py.File(fp, "r") as f:
                    ip = f[self.h5_split]["initial_pdg"][:]
                    if ((ip[:, 0] == self.proj) & (ip[:, 1] == self.tgt)).any():
                        kept_files.append(fp)
            if not kept_files:
                raise RuntimeError(f"World {w['tag']} ({split}) has zero ({self.proj}, {self.tgt}) rows in {len(self.files)} files")
            self.files = kept_files
        default_win = (
            250
            if s.get("mono_stratified")
            else (100000 if (self.tgt == 2212 and ("H2O" in src_glob or "C8H8" in src_glob or "_CH/" in src_glob)) else 20000)
        )
        self.win = int(s.get("window", default_win))
        if s.get("mono_stratified") and split != "train":
            # Keep val/test windows <= 128 so 32k/131k validations (and val shards) round-robin
            # evenly across all monoenergetic grid cells instead of sampling a few 2000-row blocks.
            self.win = min(self.win, 128)
        self.rng = random.Random(int(plan.get("seed", 1)) * 1009 + wi * 37 + (0 if split == "train" else 7))

        # Build (file_idx, start) window list.
        # For mono_stratified worlds: inspect TRUE per-window projectile energy (each H5 shard packs
        # multiple monoenergetic blocks!) and round-robin interleave across ALL grid cells inside support
        # on EVERY split (train, val, test) so every shard and validation sample covers 100% of grid cells!
        if s.get("mono_stratified"):
            grid_cfg = (w.get("s_term") or {}).get("grid") or {}
            grid_e = np.asarray(grid_cfg.get("E", []), dtype=np.float64)
            sup = grid_cfg.get("support")
            e_lo = float(sup[0]) if (isinstance(sup, (list, tuple)) and len(sup) == 2) else self.e_lo
            e_hi = float(sup[1]) if (isinstance(sup, (list, tuple)) and len(sup) == 2) else self.e_hi
            cell_windows: dict[int, list[tuple[int, int]]] = {}
            for fi, fpath in enumerate(self.files):
                with h5py.File(fpath, "r") as f:
                    e_col = np.asarray(f[self.h5_split]["initial_p4"][:, 0, 0], dtype=np.float64)
                n = len(e_col)
                starts = np.arange(0, max(1, n - self.win + 1), self.win, dtype=np.int64)
                e_win = e_col[starts]
                valid = np.isfinite(e_win) & (e_win >= e_lo) & (e_win < e_hi)
                if not valid.any():
                    continue
                starts_v = starts[valid]
                e_v = e_win[valid]
                if len(grid_e):
                    # Snap each window to nearest grid cell index (identical to ST.row_columns cell assignment)
                    c_idx = np.abs(e_v[:, None] - grid_e[None, :]).argmin(axis=1)
                else:
                    c_idx = np.round(e_v * 1000.0).astype(np.int64)
                for a_val, ci in zip(starts_v.tolist(), c_idx.tolist()):
                    cell_windows.setdefault(int(ci), []).append((fi, int(a_val)))
            for ci, ws in cell_windows.items():
                self.rng.shuffle(ws)
            keys = sorted(cell_windows.keys())
            pairs: list[tuple[int, int]] = []
            max_len = max(len(v) for v in cell_windows.values())
            for r in range(max_len):
                round_keys = list(keys)
                self.rng.shuffle(round_keys)
                for k in round_keys:
                    if r < len(cell_windows[k]):
                        pairs.append(cell_windows[k][r])
            self.pairs = pairs
            # Disjoint starting offset across shards of the same channel (aligned to full cell rounds!)
            n_cells = max(len(keys), 1)
            n_rounds = max(len(self.pairs) // n_cells, 1)
            start_round = (int(shard_offset) * max(1, n_rounds // max(int(num_shards), 1))) % n_rounds
            self.pos = (start_round * n_cells) % len(self.pairs)
        else:
            pairs = []
            for fi, fpath in enumerate(self.files):
                with h5py.File(fpath, "r") as f:
                    n = len(f[self.h5_split]["initial_p4"])
                pairs.extend([(fi, a) for a in range(0, max(1, n - self.win + 1), self.win)])
            self.rng.shuffle(pairs)
            self.pairs = pairs
            # Disjoint starting offset across shards of the same channel!
            self.pos = (int(shard_offset) * max(1, len(self.pairs) // max(int(num_shards), 1))) % len(self.pairs)

        assert self.pairs, f"No valid windows for {w['tag']} ({split})"
        self.pass_ = 0
        self._chunks: list[dict[str, torch.Tensor]] = []
        self._buf_len = 0
        self.forbidden_cut = 0
        self.cap_out_of_scope = 0

        # Estimate world raw weight mean (over up to 24 files, matching proj & tgt & E in [e_lo_w, e_hi_w)).
        self.mean_w: float | None = None
        if w.get("weights") == "raw" or w.get("s_mode") == "weighted":
            col = s.get("weight_col", "metadata/wght")
            ws_vals = []
            sample_files = self.files[:: max(1, len(self.files) // 24)][:24]
            for fpath in sample_files:
                with h5py.File(fpath, "r") as f:
                    g = f[self.h5_split]
                    ipdg = g["initial_pdg"][:]
                    e = g["initial_p4"][:, 0, 0]
                    m = (ipdg[:, 0] == self.proj) & (ipdg[:, 1] == self.tgt) & (e >= self.e_lo) & (e < self.e_hi)
                    if m.any():
                        ws_vals.append(g[col][:][m].astype(np.float64))
            self.mean_w = float(np.concatenate(ws_vals).mean()) if ws_vals else 1.0

        self.dial = None
        if self.kind == "h5_dial":
            z = np.load(s["dial_table"])
            self.dial = {k: z[k] for k in ("dial", "mean_w", "valid", "held_job", "row_start", "job_of_row", "coh", "files")}
            flist = list(self.dial["files"])
            self.dial_file_idx = [flist.index(os.path.basename(f)) for f in self.files]

    def _dial_columns(self, tab: dict, fi: int) -> dict:
        dt = self.dial
        r = tab["source_row_id"].long().numpy()
        g = dt["row_start"][self.dial_file_idx[fi]] + r
        job = dt["job_of_row"][g]
        if self.split == "train" and dt["held_job"][job].any():
            raise RuntimeError(f"{self.w['tag']}: held-out job reached train dial world")
        val = dt["valid"][job]
        nval = val.sum(1)
        assert (nval > 0).all()
        h = _hash_u64(int(self.plan.get("seed", 1)), self.pass_, self.wi, fi, r)
        k = (h % nval.astype(np.uint64)).astype(np.int64)
        draw = np.argmax(np.cumsum(val, 1) > k[:, None], 1)
        with h5py.File(self.w["source"]["sidecar"], "r") as f:
            lo, hi = int(g.min()), int(g.max()) + 1
            wblk = f["events/w"][lo:hi].astype(np.float64)
        wv = wblk[g - lo, draw]
        coh = dt["coh"][g]
        wv = np.where(coh, 1.0, wv) / dt["mean_w"][job, draw]
        cap = float(self.plan.get("cap", 10.0))
        tab = dict(tab)
        tab["zp_dial_row"] = torch.as_tensor(dt["dial"][job, draw], dtype=torch.float32).reshape(len(r), 1, -1)
        tab["zp_w_row"] = torch.as_tensor(np.minimum(wv, cap), dtype=torch.float64)
        return tab

    def _fill(self):
        if self.pos >= len(self.pairs):
            self.pass_ += 1
            self.rng.shuffle(self.pairs)
            self.pos = 0
        fi, a = self.pairs[self.pos]
        self.pos += 1
        s = self.w["source"]
        tab, detail = encode_h5_window_multichan(
            self.files[fi],
            self.w["tag"],
            projectile=self.proj,
            target=self.tgt,
            unified_catalog=self.ucat,
            weight_col=s.get("weight_col", "metadata/wght"),
            start=a,
            stop=a + self.win,
            harmonise=tuple(s.get("harmonise", ())),
            split=self.h5_split,
            e_lo=self.e_lo,
            e_hi=self.e_hi,
            slot_cap=self.slot_cap,
            allow_high_e_beyond_9_gev=self.allow_high_e,
        )
        self.forbidden_cut += int(detail.get("forbidden_cut", 0))
        self.cap_out_of_scope += int(detail.get("cap_out_of_scope", 0))
        if tab is None:
            return 0
        if self.kind == "h5_dial":
            tab = self._dial_columns(tab, fi)
        tab["zp_src_row"] = tab["source_row_id"].clone()
        tab["source_row_id"] = (
            (torch.tensor(self.wi, dtype=torch.int64) << 48)
            | (torch.tensor(self.pass_ & 15, dtype=torch.int64) << 44)
            | (torch.tensor(fi & 65535, dtype=torch.int64) << 28)
            | tab["source_row_id"].to(torch.int64)
        )
        self._chunks.append(tab)
        n_new = int(len(tab["W"]))
        self._buf_len += n_new
        return n_new

    def take(self, k: int) -> dict:
        from zp import worlds as ZW

        empty_streak = 0
        max_empty = max(len(self.pairs), 1)
        while self._buf_len < k:
            got = self._fill()
            if got == 0:
                empty_streak += 1
                if empty_streak >= max_empty:
                    raise RuntimeError(
                        f"World {self.w['tag']} ({self.split}) produced 0 valid rows across all {len(self.pairs)} windows"
                    )
            else:
                empty_streak = 0
        buf = self._chunks[0] if len(self._chunks) == 1 else ZW.pad_cat(self._chunks)
        out = {kk: v[:k] for kk, v in buf.items()}
        rem_len = int(len(buf["W"])) - k
        if rem_len > 0:
            self._chunks = [{kk: v[k:] for kk, v in buf.items()}]
            self._buf_len = rem_len
        else:
            self._chunks = []
            self._buf_len = 0
        return out


def _attach_zp_columns(tab: dict, wi: int, w: dict, mean_w: float | None, plan: dict, rng: np.random.Generator) -> dict:
    """Attach zp_world, zp_dial, zp_sel, zp_w, zp_smode, zp_sfac, zp_scell + GiBUU weight replication."""
    from zp import sterm as ST

    n = len(tab["W"])
    nd = int(plan["ndial"])
    cap = float(plan.get("cap", 10.0))
    sel_val = 1 if w.get("selection", "incl") == "cc" else 0
    tab = dict(tab)
    tab["zp_world"] = torch.full((n,), wi, dtype=torch.int64)
    tab["zp_sel"] = torch.full((n,), sel_val, dtype=torch.int64)
    if w["source"]["kind"] == "h5_dial":
        tab["zp_dial"] = tab.pop("zp_dial_row")
        tab["zp_w"] = tab.pop("zp_w_row")
        raw = None
    else:
        tab["zp_dial"] = torch.zeros(n, 1, nd, dtype=torch.float32)
        raw = tab.get("zp_raw_weight", tab["weight"]).double()
        if w.get("weights") == "raw" and mean_w:
            r = (raw / mean_w).numpy()
            # Stochastic replication for rows exceeding weight cap (preserves total weight mass in expectation!).
            q = r / cap
            ncp = np.where(r > cap, np.floor(q) + (rng.random(len(q)) < (q - np.floor(q))), 1).astype(np.int64)
            if bool((ncp > 1).any()):
                rep_idx = torch.as_tensor(np.repeat(np.arange(n), ncp), dtype=torch.long)
                tab = {kk: (v[rep_idx] if torch.is_tensor(v) and v.ndim and v.shape[0] == n else v) for kk, v in tab.items()}
                w_rep = np.repeat(np.where(r > cap, cap, r), ncp)
                tab["zp_w"] = torch.as_tensor(w_rep, dtype=torch.float64)
                n = len(rep_idx)
                raw = tab.get("zp_raw_weight", tab["weight"]).double()
            else:
                tab["zp_w"] = torch.as_tensor(np.minimum(r, cap), dtype=torch.float64)
        else:
            tab["zp_w"] = torch.ones(n, dtype=torch.float64)

    st = w["s_term"]
    sm, sf, sc = ST.row_columns(st, tab["initial_p4"][:, 0, 0].double().numpy(), tab["zp_E0"].numpy())
    if sf is None:
        if st["mode"] == "stock":
            sf = torch.ones(n, dtype=torch.float64)
        elif st["mode"] == "off":
            sf = torch.zeros(n, dtype=torch.float64)
        elif st["mode"] == "weighted":
            if w.get("weights") == "raw":
                sf = torch.ones(n, dtype=torch.float64)
            else:
                assert raw is not None and mean_w
                sf = (raw / mean_w).clamp_max(cap)
        else:
            raise ValueError(st["mode"])
    tab["zp_smode"] = sm
    tab["zp_sfac"] = sf
    tab["zp_scell"] = sc
    tab.pop("zp_raw_weight", None)
    return tab


def _save_ragged_and_parser_input(tab: dict, out_pt: Path, parser_pt: Path, ucat: dict, meta: dict):
    """Save ragged training shard + parser_inputs copy (with format_marker for null/light residuals)."""
    from zp.build_world import _ar

    rag = _ar().to_ragged(tab)
    # Preserve physical classes directly in shard (no proxy loss!) + keep proxy copy for parser_inputs.
    rag["meta"] = meta
    tmp = out_pt.with_suffix(".pt.partial")
    torch.save(rag, tmp)
    tmp.replace(out_pt)

    # Parser input copy: map open classes to proxy_class and stamp format marker on null/light residuals.
    p_rag = {k: (v.clone() if k == "classes" else v) for k, v in rag.items() if k != "meta"}
    c_long = p_rag["classes"].long()
    p_cls = ucat["proxy_class"][c_long].to(p_rag["classes"].dtype)
    ends = p_rag["off"][1:] - 1
    needs_marker = ucat["pdg"][p_cls[ends].long()].abs() < 1_000_000_000
    p_cls[ends[needs_marker]] = int(ucat["azcls"][40, 18].item())
    p_rag["classes"] = p_cls
    ptmp = parser_pt.with_suffix(".pt.partial")
    torch.save(p_rag, ptmp)
    ptmp.replace(parser_pt)


def build_channel_shards(
    plan: dict,
    outdir: str | Path,
    channel: str,
    *,
    split: str = "train",
    shard_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build all mixed-generator shards for one physical channel.

    Uses globally unique shard filenames `ar_mix_{channel}_{split}_{k:04d}.pt` in flat
    `shards/` and `parser_inputs/` directories so `zp.prod65_mixed` parses all channels
    and splits in one pass into `parse/parse61/` and `parse/s0p/`.
    """
    from zp import worlds as ZW

    outdir = Path(outdir)
    ch_dir = outdir / "shards"
    p_dir = outdir / "parser_inputs"
    parse_dir = outdir / "parse"
    ch_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)
    parse_dir.mkdir(parents=True, exist_ok=True)

    ucat = build_unified_open_catalog()
    proxy_path = parse_dir / "proxy_class.pt"
    if not proxy_path.exists():
        ptmp = parse_dir / f"proxy_class.{os.getpid()}.partial"
        torch.save(ucat["proxy_class"].long(), ptmp)
        ptmp.replace(proxy_path)

    ch_info = plan["channels"][channel]
    ch_worlds = [(wi, w) for wi, w in enumerate(plan["worlds"]) if w["channel"] == channel]

    # For validation split, include held-out worlds too (at equal share) so we track zero-shot held-out NLL!
    if split == "val":
        active = ch_worlds
        n_shards = 1
        rps = int(ch_info["val_rows"])
        shares = np.ones(len(active), dtype=np.float64) / max(len(active), 1)
    else:
        active = [(wi, w) for wi, w in ch_worlds if not w.get("held_out") and float(w["share"]) > 0.0]
        n_shards = int(ch_info["shards"])
        rps = int(ch_info["rows_per_shard"])
        shares = np.array([w["share"] for _, w in active], dtype=np.float64)
        shares = shares / shares.sum()

    first, last = shard_range if shard_range is not None else (0, n_shards - 1)
    sources = [
        (wi, w, MultiChanWorldSource(wi, w, plan, ucat, split=split, shard_offset=first, num_shards=n_shards))
        for wi, w in active
    ]
    counts = np.floor(rps * shares).astype(int)
    counts[0] += rps - int(counts.sum())

    built = []
    for k in range(first, last + 1):
        stem = f"ar_mix_{channel}_{split}_{k:04d}"
        out_pt = ch_dir / f"{stem}.pt"
        parser_pt = p_dir / f"{stem}.pt"
        if out_pt.exists() and parser_pt.exists():
            continue
        t0 = time.time()
        rng = np.random.default_rng(int(plan["seed"]) + 1009 * k + (abs(hash(channel)) % 9973))
        parts, w_rows = [], {}
        for (wi, w, src), cnt in zip(sources, counts):
            if int(cnt) <= 0:
                continue
            tab = src.take(int(cnt))
            tab = _attach_zp_columns(tab, wi, w, src.mean_w, plan, rng)
            parts.append(tab)
            w_rows[w["tag"]] = int(len(tab["W"]))
        full = ZW.pad_cat(parts)
        # Shuffle rows inside the shard so every contiguous 1024-row microbatch is generator-mixed!
        n_tot = len(full["W"])
        perm = torch.from_numpy(rng.permutation(n_tot))
        full = {kk: (v[perm] if torch.is_tensor(v) and v.ndim and v.shape[0] == n_tot else v) for kk, v in full.items()}
        meta = dict(
            contract=plan["contract"],
            channel=channel,
            split=split,
            shard=k,
            rows=int(n_tot),
            world_rows=w_rows,
            forbidden_cut=sum(src.forbidden_cut for _, _, src in sources),
            cap_out_of_scope=sum(src.cap_out_of_scope for _, _, src in sources),
            slot_cap=resolve_slot_cap(plan),
            plan_sha256=plan["plan_sha256"],
            seconds=round(time.time() - t0, 2),
        )
        _save_ragged_and_parser_input(full, out_pt, parser_pt, ucat, meta)
        built.append(meta)
    return dict(channel=channel, split=split, built=built)


def finalize_cell_weights_and_receipt(outdir: str | Path, plan: dict) -> dict[str, Any]:
    """Post-pass over all train shards: compact any sparse mono grids to exact populated Voronoi cells,
    recompute exact cell_w on every grid/grid_cc world, audit energy support, and verify m2_receipt.json."""
    from zp import sterm as ST

    outdir = Path(outdir)
    legacy_cap = plan.get("legacy_e_hi_cap")
    allow_hi = bool(plan.get("allow_high_e_beyond_9_gev", False)) or (
        (legacy_cap is not None) and (float(plan.get("e_hi", DEFAULT_E_HI)) > MAX_ALLOWED_E_HI + 1e-12)
    )
    e_lo_g, e_hi_g = _resolve_plan_energy_bounds(
        float(plan.get("e_lo", DEFAULT_E_LO)),
        float(plan.get("e_hi", DEFAULT_E_HI)),
        legacy_e_hi_cap=float(legacy_cap) if legacy_cap is not None else None,
        allow_high_e_beyond_9_gev=allow_hi,
    )
    reg = make_registry_from_plan(plan)
    worlds = reg["worlds"]
    n_worlds = len(worlds)
    world_e_hi = np.array(
        [float(w.get("e_hi_w", DEFAULT_E_HI)) if w.get("e_hi_w") is not None else float(e_hi_g) for w in worlds],
        dtype=np.float64,
    )
    is_legacy_world = world_e_hi <= (MAX_ALLOWED_E_HI + 1e-12)
    is_capped_legacy_world = world_e_hi < (MAX_ALLOWED_E_HI - 1e-6)
    grid_worlds = {
        wi: w for wi, w in enumerate(worlds) if not w.get("held_out") and (w.get("s_term") or {}).get("mode") in ("grid", "grid_cc")
    }
    cell_sums = {wi: np.zeros(len(w["s_term"]["grid"]["E"]), dtype=np.float64) for wi, w in grid_worlds.items()}
    cell_cnts = {wi: np.zeros(len(w["s_term"]["grid"]["E"]), dtype=np.int64) for wi, w in grid_worlds.items()}
    world_totals = Counter()
    total_rows = 0
    forbidden_total = 0
    cap_oos_total = 0
    min_e_obs = float("inf")
    max_e_obs = float("-inf")
    rows_below_0p20 = 0
    rows_below_e_lo = 0
    rows_above_e_hi = 0
    rows_9_10_gev = 0
    legacy_rows_9_10_gev = 0
    legacy_rows_above_world_cap = 0

    for ch in plan["channels"]:
        for pt in sorted((outdir / "shards").glob(f"ar_mix_{ch}_train_*.pt")):
            d = torch.load(pt, map_location="cpu", weights_only=False)
            zw = d["zp_world"].numpy()
            zwt = d["zp_w"].double().numpy()
            sc = d["zp_scell"].numpy()
            if "initial_p4" in d:
                e_col = d["initial_p4"][:, 0, 0].double().numpy()
                if e_col.size > 0:
                    min_e_obs = min(min_e_obs, float(np.min(e_col)))
                    max_e_obs = max(max_e_obs, float(np.max(e_col)))
                    rows_below_0p20 += int(np.sum(e_col < 0.20))
                    rows_below_e_lo += int(np.sum(e_col < e_lo_g - 1e-6))
                    rows_above_e_hi += int(np.sum(e_col >= e_hi_g + 1e-6))
                    rows_9_10_gev += int(np.sum(e_col >= 9.0))
                    if n_worlds > 0:
                        valid_wi = (zw >= 0) & (zw < n_worlds)
                        zw_safe = np.clip(zw, 0, n_worlds - 1)
                        leg_m = valid_wi & is_legacy_world[zw_safe]
                        legacy_rows_9_10_gev += int(np.sum(leg_m & (e_col >= 9.0)))
                        cap_m = valid_wi & is_capped_legacy_world[zw_safe]
                        if bool(cap_m.any()):
                            legacy_rows_above_world_cap += int(
                                np.sum(cap_m & (e_col >= world_e_hi[zw_safe] + 1e-6))
                            )
            total_rows += len(zw)
            forbidden_total += int(d.get("meta", {}).get("forbidden_cut", 0))
            cap_oos_total += int(d.get("meta", {}).get("cap_out_of_scope", 0))
            u, c = np.unique(zw, return_counts=True)
            for wi, cnt in zip(u.tolist(), c.tolist()):
                world_totals[wi] += cnt
            for wi in grid_worlds:
                m = zw == wi
                if not m.any():
                    continue
                np.add.at(cell_sums[wi], sc[m], zwt[m])
                np.add.at(cell_cnts[wi], sc[m], 1)

    empty_cells = {}
    compacted_grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for wi, w in grid_worlds.items():
        g = w["s_term"]["grid"]
        e_arr = np.asarray(g["E"], np.float64)
        sig = np.asarray(g["sigma"], np.float64)
        sw = cell_sums[wi]
        cnt = cell_cnts[wi]
        pop = np.flatnonzero(cnt > 0)
        n_empty = int(len(cnt) - len(pop))
        w_hi_grid = min(e_hi_g, float(world_e_hi[wi])) if wi < n_worlds else e_hi_g
        if n_empty > 0 and len(pop) >= 20:
            # Compact to populated monoenergetic points with exact Voronoi midpoint edges & sigma*Delta weights!
            new_blk = ST.grid_block(
                e_arr[pop],
                sig[pop],
                g.get("sigma_source", "compacted_populated_mono_grid"),
                lo=e_lo_g,
                hi=w_hi_grid,
                n_rows=sw[pop],
            )
            new_blk["cell_w_source"] = "exact_table_counts_compacted_postpass"
            new_blk["n_cells_original"] = int(len(e_arr))
            w["s_term"]["grid"] = new_blk
            stamp_world_abs_rate_metadata(w, inspect_h5=False, default_e_lo=e_lo_g, default_e_hi=e_hi_g)
            if wi < len(plan["worlds"]):
                plan["worlds"][wi]["s_term"]["grid"] = json.loads(json.dumps(w["s_term"]["grid"]))
                stamp_world_abs_rate_metadata(
                    plan["worlds"][wi], inspect_h5=False, default_e_lo=e_lo_g, default_e_hi=e_hi_g
                )
            old_to_new = np.full(len(e_arr), -1, dtype=np.int64)
            old_to_new[pop] = np.arange(len(pop), dtype=np.int64)
            compacted_grids[wi] = (old_to_new, np.asarray(new_blk["edges"], np.float64))
        else:
            if n_empty > 0:
                empty_cells[w["tag"]] = n_empty
            ed = np.asarray(g["edges"], np.float64)
            delta = ed[1:] - ed[:-1]
            raw_cw = np.where(sw > 0, sig * delta / np.maximum(sw, 1e-300), 0.0)
            denom = float((sw * raw_cw).sum())
            n_rows_w = float(cnt.sum())
            cw = raw_cw * (n_rows_w / max(denom, 1e-300))
            g["cell_w"] = cw.tolist()
            g["cell_w_source"] = "exact_table_counts_postpass"
            if w.get("has_abs_rate"):
                stamp_world_abs_rate_metadata(w, inspect_h5=False, default_e_lo=e_lo_g, default_e_hi=e_hi_g)

    # Remap zp_scell in place on train & val shards for any compacted mono grid (atomic save, preserves parse alignment!)
    if compacted_grids:
        for pt in sorted((outdir / "shards").glob("ar_mix_*.pt")):
            d = torch.load(pt, map_location="cpu", weights_only=False)
            zw = d["zp_world"].numpy()
            sc = d["zp_scell"].numpy().copy()
            changed = False
            is_val = "_val_" in pt.name
            e_col = d["initial_p4"][:, 0, 0].double().numpy() if is_val else None
            for wi, (old_to_new, new_edges) in compacted_grids.items():
                m = zw == wi
                if not m.any():
                    continue
                if is_val:
                    sc[m] = ST.cell_of(e_col[m], new_edges)
                else:
                    remapped = old_to_new[sc[m]]
                    assert (remapped >= 0).all(), f"Unmapped cell in {pt.name} for world {wi}"
                    sc[m] = remapped
                changed = True
            if changed:
                d["zp_scell"] = torch.from_numpy(sc).to(d["zp_scell"].dtype)
                tmp = pt.with_suffix(".pt.partial")
                torch.save(d, tmp)
                tmp.replace(pt)
        plan_path = outdir / "plan.json"
        if plan_path.exists():
            plan_path.write_text(json.dumps(plan, indent=1) + "\n")

    (outdir / "worlds.json").write_text(json.dumps(reg, indent=1) + "\n")
    if allow_hi:
        energy_ok = (
            (legacy_rows_9_10_gev == 0)
            and (legacy_rows_above_world_cap == 0)
            and (rows_below_e_lo == 0)
            and (rows_above_e_hi == 0)
        )
    else:
        energy_ok = (
            (rows_9_10_gev == 0)
            and (legacy_rows_9_10_gev == 0)
            and (legacy_rows_above_world_cap == 0)
            and (rows_below_e_lo == 0)
            and (rows_above_e_hi == 0)
        )
    status = "PASS" if (len(empty_cells) == 0 and energy_ok) else ("FAIL_EMPTY_CELLS" if empty_cells else "FAIL_ENERGY_SUPPORT")
    receipt = dict(
        status=status,
        campaign_profile=plan.get("campaign_profile", "v1"),
        e_lo=e_lo_g,
        e_hi=e_hi_g,
        energy_support=dict(e_lo=e_lo_g, e_hi=e_hi_g),
        allow_high_e_beyond_9_gev=bool(allow_hi),
        legacy_e_hi_cap=float(legacy_cap) if legacy_cap is not None else None,
        total_rows=int(total_rows),
        min_e_gev=round(min_e_obs, 6) if math.isfinite(min_e_obs) else None,
        max_e_gev=round(max_e_obs, 6) if math.isfinite(max_e_obs) else None,
        rows_below_0p20=int(rows_below_0p20),
        rows_below_e_lo=int(rows_below_e_lo),
        rows_above_e_hi=int(rows_above_e_hi),
        rows_9_10_gev=int(rows_9_10_gev),
        legacy_rows_9_10_gev=int(legacy_rows_9_10_gev),
        legacy_rows_above_world_cap=int(legacy_rows_above_world_cap),
        forbidden_cut=int(forbidden_total),
        cap_out_of_scope=int(cap_oos_total),
        slot_cap=resolve_slot_cap(plan),
        compacted_grid_worlds=int(len(compacted_grids)),
        empty_cells=empty_cells,
        world_rows={worlds[wi]["tag"]: int(cnt) for wi, cnt in sorted(world_totals.items())},
    )
    (outdir / "m2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def _slice_ragged_dict(d: dict, keep: torch.Tensor, new_plan_sha: str | None = None) -> dict:
    """Vectorized exact row slicing for build_ar.to_ragged dicts."""
    n_before = int(len(keep))
    n_after = int(keep.sum())
    keep_np = keep.numpy()
    off = d["off"].long()
    lens = off[1:] - off[:-1]
    row_idx = keep.nonzero().flatten()
    flat_keep = np.repeat(keep_np, lens.numpy())
    flat_idx = torch.from_numpy(np.flatnonzero(flat_keep))
    new_off = torch.zeros(n_after + 1, dtype=off.dtype)
    if n_after:
        new_off[1:] = lens[row_idx].cumsum(0)
    n_flat = int(off[-1])
    flat_keys = frozenset({"classes", "modes", "variable", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "p", "p4", "slot_mask"})
    nd = {}
    for k, v in d.items():
        if k == "meta":
            m = dict(v)
            m["rows"] = n_after
            m["gibuu_stripped"] = n_before - n_after
            if new_plan_sha is not None:
                m["plan_sha256"] = new_plan_sha
            nd[k] = m
        elif k == "off":
            nd[k] = new_off
        elif torch.is_tensor(v) and v.ndim > 0:
            if k in flat_keys and v.shape[0] == n_flat:
                nd[k] = v[flat_idx]
            elif v.shape[0] == n_before:
                nd[k] = v[row_idx]
            elif v.shape[0] == n_flat:
                nd[k] = v[flat_idx]
            else:
                nd[k] = v
        else:
            nd[k] = v
    return nd


def strip_gibuu_dataset(src_dir: str | Path, dst_dir: str | Path) -> dict[str, Any]:
    """Create the matched Hold-Out-GiBUU dataset by stripping all GiBUU rows from src_dir shards & parser_inputs.

    After this completes, run `zp.prod65_mixed <dst_dir>/parser_inputs <dst_dir>/parse <workers>`
    so parse61 and s0p CSR sidecars match the stripped train shards identically!
    Val shards retain GiBUU rows so validation continuously measures zero-shot GiBUU NLL.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    plan = json.loads((src_dir / "plan.json").read_text())
    gibuu_wis = {wi for wi, w in enumerate(plan["worlds"]) if w["name"] == "GiBUU"}
    if not gibuu_wis:
        raise ValueError("Source plan contains no GiBUU worlds")

    new_plan = json.loads(json.dumps(plan))
    new_plan["holdout_gibuu"] = True
    for wi, w in enumerate(new_plan["worlds"]):
        if wi in gibuu_wis:
            w["held_out"] = True
            w["share"] = 0.0
            if "has_abs_rate" in w:
                stamp_world_abs_rate_metadata(w, inspect_h5=False)
    for ch in new_plan["channels"]:
        cw = [w for w in new_plan["worlds"] if w["channel"] == ch]
        tot = sum(w["share"] for w in cw if not w["held_out"])
        for w in cw:
            if not w["held_out"]:
                w["share"] = w["share"] / tot
        new_plan["channels"][ch]["active_worlds"] = [w["tag"] for w in cw if not w["held_out"]]
        new_plan["channels"][ch]["held_out_worlds"] = [w["tag"] for w in cw if w["held_out"]]
    new_plan["plan_sha256"] = hashlib.sha256(json.dumps(new_plan, sort_keys=True).encode()).hexdigest()

    (dst_dir / "shards").mkdir(parents=True, exist_ok=True)
    (dst_dir / "parser_inputs").mkdir(parents=True, exist_ok=True)
    (dst_dir / "parse").mkdir(parents=True, exist_ok=True)
    (dst_dir / "plan.json").write_text(json.dumps(new_plan, indent=1) + "\n")
    if (src_dir / "parse" / "proxy_class.pt").exists():
        shutil.copy2(src_dir / "parse" / "proxy_class.pt", dst_dir / "parse" / "proxy_class.pt")

    stripped_rows = 0
    kept_rows = 0
    gibuu_t = torch.tensor(sorted(gibuu_wis), dtype=torch.int64)

    # Copy all val shards & val parser_inputs unchanged (keep GiBUU val rows for zero-shot tracking!)
    for pt in sorted((src_dir / "shards").glob("ar_mix_*_val_*.pt")):
        shutil.copy2(pt, dst_dir / "shards" / pt.name)
        p_in = src_dir / "parser_inputs" / pt.name
        if p_in.exists():
            shutil.copy2(p_in, dst_dir / "parser_inputs" / pt.name)

    # Strip GiBUU rows from every train shard AND matching parser_inputs file in lockstep
    for pt in sorted((src_dir / "shards").glob("ar_mix_*_train_*.pt")):
        d = torch.load(pt, map_location="cpu", weights_only=False)
        zw = d["zp_world"]
        keep = ~torch.isin(zw, gibuu_t)
        n_before = len(zw)
        n_after = int(keep.sum())
        stripped_rows += n_before - n_after
        kept_rows += n_after

        dst_pt = dst_dir / "shards" / pt.name
        dst_pin = dst_dir / "parser_inputs" / pt.name
        src_pin = src_dir / "parser_inputs" / pt.name
        if n_after == n_before:
            shutil.copy2(pt, dst_pt)
            if src_pin.exists():
                shutil.copy2(src_pin, dst_pin)
        else:
            nd = _slice_ragged_dict(d, keep, new_plan_sha=new_plan["plan_sha256"])
            assert not bool(torch.isin(nd["zp_world"], gibuu_t).any()), "GiBUU leak detected!"
            tmp = dst_pt.with_suffix(".pt.partial")
            torch.save(nd, tmp)
            tmp.replace(dst_pt)
            if src_pin.exists():
                pd = torch.load(src_pin, map_location="cpu", weights_only=False)
                npd = _slice_ragged_dict(pd, keep)
                ptmp = dst_pin.with_suffix(".pt.partial")
                torch.save(npd, ptmp)
                ptmp.replace(dst_pin)

    receipt = finalize_cell_weights_and_receipt(dst_dir, new_plan)
    receipt["gibuu_rows_stripped"] = int(stripped_rows)
    receipt["non_gibuu_rows_kept"] = int(kept_rows)
    (dst_dir / "m2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
