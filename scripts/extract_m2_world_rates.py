#!/usr/bin/env python3
"""Extract exact physical inclusive cross-section curves, sub-0.2 GeV BNB tails,
GiBUU CC-to-inclusive effective rate scaling, and step-100k EMA s_head densities
across all unique base worlds of m2_multichan (data_allgen_159M).

Produces:
  - m2_159M_step100k_world_rates.npz
  - m2_159M_step100k_world_rates.json

Unit convention:
  All cross sections are stored in units of 10^-38 cm^2 per Ar40 nucleus
  (1 Ar40 = 40 nucleons, so sigma_cm2_per_nucleon * 40 / 1e-38, and GENIE/NUISANCE
  spline units GeV^-2 / Ar40 convert via 0.3893793721e-27 / 1e-38 = 3.893793721e10).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.extract_m2_multichan_zmap_fisher import (  # noqa: E402
    deduplicate_base_worlds,
    filter_base_worlds_by_contract,
)

AR40_A = 40.0
AR40_MASS_GEV = 37.21552658081055
MUON_MASS_GEV = 0.1056583755
CM2_PER_GEV_MINUS2 = 0.3893793721e-27
GEV2_TO_1E38 = CM2_PER_GEV_MINUS2 / 1.0e-38          # 3.893793721e10
NUC_CM2_TO_AR40_1E38 = AR40_A / 1.0e-38              # 4.0e39
AR40_PDG = 1000180400
NUMU_PDG = 14
CHANNEL = "nu14_Ar40"


# --------------------------------------------------------------------------- Monotone PCHIP (Fritsch-Carlson, pure NumPy)
def pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact Fritsch-Carlson shape-preserving piecewise cubic Hermite slopes (zero scipy dependency)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 2:
        raise ValueError("Need at least 2 knots for PCHIP interpolation")
    h = np.diff(x)
    if np.any(h <= 0.0):
        raise ValueError("PCHIP knots x must be strictly increasing")
    delta = np.diff(y) / h
    if n == 2:
        return np.array([delta[0], delta[0]], dtype=np.float64)

    d = np.zeros(n, dtype=np.float64)
    # Interior points: harmonic weighted mean when adjacent secants have same sign
    same_sign = (delta[:-1] * delta[1:]) > 0.0
    idx = np.nonzero(same_sign)[0]
    if idx.size > 0:
        w1 = 2.0 * h[idx + 1] + h[idx]
        w2 = h[idx + 1] + 2.0 * h[idx]
        d[idx + 1] = (w1 + w2) / (w1 / delta[idx] + w2 / delta[idx + 1])

    # Endpoints: one-sided shape-preserving three-point formula
    def _endpoint_slope(h0: float, h1: float, del0: float, del1: float) -> float:
        s = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1)
        if np.sign(s) != np.sign(del0):
            return 0.0
        if (np.sign(del0) != np.sign(del1)) and (abs(s) > abs(3.0 * del0)):
            return 3.0 * del0
        return float(s)

    d[0] = _endpoint_slope(h[0], h[1], delta[0], delta[1])
    d[-1] = _endpoint_slope(h[-1], h[-2], delta[-1], delta[-2])
    return d


def pchip_eval(x_knots: np.ndarray, y_knots: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Evaluate Fritsch-Carlson PCHIP interpolant (clamping smoothly at boundary slopes if outside)."""
    xk = np.asarray(x_knots, dtype=np.float64)
    yk = np.asarray(y_knots, dtype=np.float64)
    xq = np.asarray(x_eval, dtype=np.float64)
    dk = pchip_slopes(xk, yk)

    idx = np.searchsorted(xk, xq, side="right") - 1
    idx = np.clip(idx, 0, xk.size - 2)
    x0 = xk[idx]
    x1 = xk[idx + 1]
    h = x1 - x0
    t = np.clip((xq - x0) / h, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    out = h00 * yk[idx] + h10 * h * dk[idx] + h01 * yk[idx + 1] + h11 * h * dk[idx + 1]
    # Linear boundary continuation if slightly outside knot range
    lo_mask = xq < xk[0]
    hi_mask = xq > xk[-1]
    if np.any(lo_mask):
        out[lo_mask] = yk[0] + dk[0] * (xq[lo_mask] - xk[0])
    if np.any(hi_mask):
        out[hi_mask] = yk[-1] + dk[-1] * (xq[hi_mask] - xk[-1])
    return out


def integrate_curve_over_bins(
    e_knots: np.ndarray,
    sig_knots: np.ndarray,
    bin_lo: np.ndarray,
    bin_hi: np.ndarray,
    *,
    n_quad: int = 32,
) -> np.ndarray:
    """Compute exact bin-averaged sigma(E) = (1/(hi-lo)) int_lo^hi sigma(E) dE via Gauss-Legendre quadrature."""
    gl_x, gl_w = np.polynomial.legendre.leggauss(int(n_quad))
    lo = np.asarray(bin_lo, dtype=np.float64)[:, None]
    hi = np.asarray(bin_hi, dtype=np.float64)[:, None]
    pts = 0.5 * (hi - lo) * gl_x[None, :] + 0.5 * (hi + lo)
    vals = np.maximum(pchip_eval(e_knots, sig_knots, pts.ravel()), 0.0).reshape(pts.shape)
    return 0.5 * np.sum(vals * gl_w[None, :], axis=1)


# --------------------------------------------------------------------------- BNB Flux Parsing
def load_bnb_flux_grids(
    flux_txt_path: Path,
    *,
    e_lo: float = 0.2,
    e_hi: float = 9.0,
) -> Dict[str, np.ndarray]:
    """Load full [0, 10] GeV BNB flux and partition into in-support ``[e_lo, e_hi)`` and sub-``e_lo`` bins.

    For legacy ``e_lo=0.2, e_hi=9.0`` this yields 176 in-support bins plus 2 sub-0.2 bins ``[0.105, 0.20)``.
    For Stream A ``e_lo=0.11, e_hi=9.0`` this yields 178 in-support bins (clipping ``[0.10, 0.15)`` left edge to
    ``0.11 GeV``) and an empty sub-support tail (``sub02_tail_frac == 0.0``).
    """
    e_lo_f = float(e_lo)
    e_hi_f = float(e_hi)
    e_lo_list: List[float] = []
    e_hi_list: List[float] = []
    flux_list: List[float] = []
    for raw in flux_txt_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("E_lo") or s.lower() == "end":
            continue
        parts = s.split()
        if len(parts) >= 3:
            e_lo_list.append(float(parts[0]))
            e_hi_list.append(float(parts[1]))
            flux_list.append(float(parts[2]))

    e_lo_all = np.asarray(e_lo_list, dtype=np.float64)
    e_hi_all = np.asarray(e_hi_list, dtype=np.float64)
    flux_bin_all = np.asarray(flux_list, dtype=np.float64)
    de_all = e_hi_all - e_lo_all
    flux_sum_all = float(np.sum(flux_bin_all))
    phi_hat_all = (flux_bin_all / de_all) / flux_sum_all  # normalized over FULL [0, 10] GeV BNB flux

    # In-support bins overlapping [e_lo, e_hi) GeV
    m_sup = (e_hi_all > e_lo_f + 1e-12) & (e_lo_all < e_hi_f - 1e-12)
    e_bnb_lo = np.maximum(e_lo_all[m_sup], e_lo_f)
    e_bnb_hi = np.minimum(e_hi_all[m_sup], e_hi_f)
    if abs(e_lo_f - 0.2) < 1e-9 and abs(e_hi_f - 9.0) < 1e-9 and e_bnb_lo.size != 176:
        raise RuntimeError(f"Expected 176 BNB bins in [0.2, 9.0) GeV, got {e_bnb_lo.size}")
    e_bnb_mid = 0.5 * (e_bnb_lo + e_bnb_hi)
    de_bnb = e_bnb_hi - e_bnb_lo
    phi_hat_sup = phi_hat_all[m_sup]
    e_bnb_edges = np.concatenate([e_bnb_lo[:1], e_bnb_hi])
    pos_mask_sup = flux_bin_all[m_sup] > 0.0

    # Sub-support bins overlapping [0.105, e_lo) GeV (empty when e_lo <= 0.11 GeV covers muon threshold)
    if e_lo_f <= 0.11 + 1e-9:
        e_sub_lo = np.empty(0, dtype=np.float64)
        e_sub_hi = np.empty(0, dtype=np.float64)
        e_sub_mid = np.empty(0, dtype=np.float64)
        de_sub = np.empty(0, dtype=np.float64)
        phi_hat_sub = np.empty(0, dtype=np.float64)
    else:
        m_sub = (e_hi_all > 0.105 + 1e-12) & (e_lo_all < e_lo_f - 1e-12)
        e_sub_lo = np.maximum(e_lo_all[m_sub], 0.105)
        e_sub_hi = np.minimum(e_hi_all[m_sub], e_lo_f)
        e_sub_mid = 0.5 * (e_sub_lo + e_sub_hi)
        de_sub = e_sub_hi - e_sub_lo
        phi_hat_sub = phi_hat_all[m_sub]  # piecewise-constant flux density inside each 0.05 GeV BNB bin

    return {
        "e_lo_gev": e_lo_f,
        "e_hi_gev": e_hi_f,
        "e_bnb_lo_gev": e_bnb_lo,
        "e_bnb_hi_gev": e_bnb_hi,
        "e_bnb_mid_gev": e_bnb_mid,
        "e_bnb_edges_gev": e_bnb_edges,
        "de_bnb_02_90_gev": de_bnb,
        "phi_hat_bnb_02_90": phi_hat_sup,
        "positive_flux_mask_02_90": pos_mask_sup,
        "e_sub02_lo_gev": e_sub_lo,
        "e_sub02_hi_gev": e_sub_hi,
        "e_sub02_mid_gev": e_sub_mid,
        "de_sub02_gev": de_sub,
        "phi_hat_bnb_sub02": phi_hat_sub,
        "flux_frac_02_90": float(np.sum(phi_hat_sup * de_bnb)),
        "flux_frac_sub02_0105_020": float(np.sum(phi_hat_sub * de_sub)) if de_sub.size > 0 else 0.0,
        "flux_frac_below_020_total": float(np.sum(flux_bin_all[e_hi_all <= e_lo_f + 1e-12]) / flux_sum_all),
    }


# --------------------------------------------------------------------------- H5v2 Bank Readers
def _read_mono_sf_one(fpath: str) -> List[Tuple[str, float, float]]:
    out: List[Tuple[str, float, float]] = []
    with h5py.File(fpath, "r") as h:
        sf = h["source_files"]
        paths = [p.decode() if isinstance(p, bytes) else str(p) for p in sf["path"][:]]
        es = sf["energy_nominal_GeV"][:]
        sks = sf["sigma_kept_cm2_per_nucleon"][:]
        for p, e, sk in zip(paths, es, sks):
            out.append((p, float(e), float(sk)))
    return out


def read_mono_xsec_curve_1e38(src_glob: str, *, max_workers: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Read exact deduplicated monoenergetic sigma(E) in 10^-38 cm^2/Ar40 from H5v2 source_files."""
    files = sorted(glob.glob(src_glob))
    if not files:
        raise FileNotFoundError(f"No mono H5v2 shards matched {src_glob}")
    by_e: Dict[float, Dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as ex:
        for rows in ex.map(_read_mono_sf_one, files):
            for p, e, sk in rows:
                by_e.setdefault(round(e, 5), {})[p] = sk
    e_u = np.array(sorted(by_e.keys()), dtype=np.float64)
    sig_u = np.array([np.mean(list(by_e[e].values())) * NUC_CM2_TO_AR40_1E38 for e in e_u], dtype=np.float64)
    return e_u, sig_u


def _hist_h5_shard_energy_weights(args: Tuple[str, np.ndarray, str]) -> Tuple[np.ndarray, np.ndarray, float]:
    fpath, edges, weight_mode = args
    with h5py.File(fpath, "r") as h:
        g = h["train"]
        e = np.asarray(g["initial_p4"][:, 0, 0], dtype=np.float64)
        if weight_mode == "rate":
            w = np.asarray(g["rate"]["rate_event_weight"][:], dtype=np.float64)
        else:
            w = np.asarray(g["metadata"]["wght"][:], dtype=np.float64)
        if "initial_pdg" in g:
            ip = np.asarray(g["initial_pdg"][:], dtype=np.int64)
            ch_m = (ip[:, 0] == NUMU_PDG) & (ip[:, 1] == AR40_PDG)
            if not bool(np.all(ch_m)):
                e = e[ch_m]
                w = w[ch_m]
        w_sum = float(np.sum(w))
        w_hist = np.histogram(e, bins=edges, weights=w)[0]
        c_hist = np.histogram(e, bins=edges)[0]
    return w_hist, c_hist, w_sum


def read_nuisance_exp_binned_xsec_1e38(
    src_glob: str,
    eval_edges: np.ndarray,
    *,
    max_workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract sigma(E) in 10^-38 cm^2/Ar40 on arbitrary eval_edges from a NUISANCE experiment H5v2 bank."""
    files = sorted(glob.glob(src_glob))
    if not files:
        raise FileNotFoundError(f"No exp H5v2 shards matched {src_glob}")
    with h5py.File(files[0], "r") as h:
        sf = h["source_files"]
        ne = int(sf["flux_hist_edges_len"][0])
        f_edges = np.asarray(sf["flux_hist_edges"][0][:ne], dtype=np.float64)
        f_vals = np.asarray(sf["flux_hist_values"][0][: ne - 1], dtype=np.float64)

    w_tot = np.zeros(eval_edges.size - 1, dtype=np.float64)
    c_tot = np.zeros(eval_edges.size - 1, dtype=np.int64)
    tasks = [(f, eval_edges, "rate") for f in files]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as ex:
        for wh, ch, _ in ex.map(_hist_h5_shard_energy_weights, tasks):
            w_tot += wh
            c_tot += ch

    # Exact integral of piecewise-constant FlatTree_FLUX over each [eval_edges[b], eval_edges[b+1]]
    flux_int = np.zeros(eval_edges.size - 1, dtype=np.float64)
    for b in range(flux_int.size):
        lo, hi = eval_edges[b], eval_edges[b + 1]
        ov = np.maximum(0.0, np.minimum(hi, f_edges[1:]) - np.maximum(lo, f_edges[:-1]))
        flux_int[b] = float(np.sum(ov * f_vals))

    sig_1e38 = np.where(flux_int > 0.0, (w_tot / np.maximum(flux_int, 1e-300)) * GEV2_TO_1E38, np.nan)
    return sig_1e38, c_tot, flux_int


def read_genie_uniform_xsec_curve_1e38(
    src_glob: str,
    *,
    max_shards: int = 45,
    bin_width_gev: float = 0.05,
    max_workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extract sigma_tot(E) in 10^-38 cm^2/Ar40 from our uniform-[0.2, 10.0] GeV GENIE H5v2 banks."""
    files = sorted(glob.glob(src_glob))
    if not files:
        raise FileNotFoundError(f"No GENIE H5v2 shards matched {src_glob}")
    if len(files) > max_shards:
        # Evenly strided subset across the full production
        idx = np.linspace(0, len(files) - 1, max_shards, dtype=int)
        files = [files[i] for i in idx]

    with h5py.File(files[0], "r") as h:
        int_target_gev2 = float(h["rate"]["normalization"]["integral_target"][0])
        if "spec_json" in h["rate"].attrs:
            spec = json.loads(h["rate"].attrs["spec_json"])
            bounds = spec["groups"][0]["exposure_domain"]["bounds"]["projectile_energy_GeV"]
            e_min, e_max = float(bounds[0]), float(bounds[1])
        else:
            e0 = np.asarray(h["train"]["initial_p4"][:, 0, 0], dtype=np.float64)
            e_min, e_max = round(float(np.min(e0)), 2), round(float(np.max(e0)), 2)

    n_bins = int(round((e_max - e_min) / bin_width_gev))
    edges = np.linspace(e_min, e_max, n_bins + 1, dtype=np.float64)
    w_hist = np.zeros(n_bins, dtype=np.float64)
    c_hist = np.zeros(n_bins, dtype=np.int64)
    w_total = 0.0

    tasks = [(f, edges, "rate") for f in files]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as ex:
        for wh, ch, ws in ex.map(_hist_h5_shard_energy_weights, tasks):
            w_hist += wh
            c_hist += ch
            w_total += ws

    de = np.diff(edges)
    emid = 0.5 * (edges[:-1] + edges[1:])
    sig_1e38 = (w_hist / w_total) * (int_target_gev2 / de) * GEV2_TO_1E38

    # For low-E banks down to <= 0.12 GeV, prepend a fine [0.11, 0.13] anchor (mid 0.12)
    # so the first 0.11-support BNB bin midpoint (0.130 GeV) is strictly interior.
    if e_min <= 0.12 + 1e-6:
        edge_120 = np.array([e_min, max(e_min + 0.02, 0.13)], dtype=np.float64)
        w_120 = 0.0
        with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as ex:
            for wh, _, _ in ex.map(_hist_h5_shard_energy_weights, [(f, edge_120, "rate") for f in files]):
                w_120 += float(wh[0])
        if w_120 > 0.0 and edge_120[1] > edge_120[0]:
            sig_120 = (w_120 / w_total) * (int_target_gev2 / float(edge_120[1] - edge_120[0])) * GEV2_TO_1E38
            e_anch_lo = 0.5 * float(edge_120[0] + edge_120[1])
            if e_anch_lo < float(emid[0]) - 1e-4:
                emid = np.concatenate([np.array([e_anch_lo], dtype=np.float64), emid])
                sig_1e38 = np.concatenate([np.array([sig_120], dtype=np.float64), sig_1e38])

    # Also measure precise anchor at E = 0.205 GeV ([0.200, 0.210] GeV) for sub-0.2 scaling
    edge_205 = np.array([0.200, 0.210], dtype=np.float64)
    w_205 = 0.0
    with ThreadPoolExecutor(max_workers=min(max_workers, len(files))) as ex:
        for wh, _, _ in ex.map(_hist_h5_shard_energy_weights, [(f, edge_205, "rate") for f in files]):
            w_205 += float(wh[0])
    sig_at_0205 = (w_205 / w_total) * (int_target_gev2 / 0.010) * GEV2_TO_1E38
    return emid, sig_1e38, float(sig_at_0205)


def measure_empirical_low_e_cc_fraction(
    mono_glob: str, *, target_e_max: float = 0.26, max_shards: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """Measure exact CC/(CC+NC) fraction at monoenergetic grid points <= target_e_max (mu- PDG=13 in final_pdg)."""
    files = sorted(glob.glob(mono_glob))[:max_shards]
    cc_counts: Dict[float, float] = {}
    tot_counts: Dict[float, float] = {}
    for fpath in files:
        with h5py.File(fpath, "r") as h:
            sf = h["source_files"]
            es_sf = sf["energy_nominal_GeV"][:]
            ns_sf = sf["n_rows_this_split"][:]
            if not np.any((es_sf <= target_e_max) & (ns_sf > 0)):
                continue
            e_row = np.asarray(h["train"]["initial_p4"][:, 0, 0], dtype=np.float64)
            m = e_row <= target_e_max
            if not np.any(m):
                continue
            pdg_all = h["train"]["final_pdg"][:]
            mask_all = h["train"]["final_mask"][:]
            e_sub = np.round(e_row[m], 4)
            is_cc = np.any((pdg_all[m] == 13) & mask_all[m], axis=1)
            for eu in np.unique(e_sub):
                me = e_sub == eu
                cc_counts[float(eu)] = cc_counts.get(float(eu), 0.0) + float(np.sum(is_cc[me]))
                tot_counts[float(eu)] = tot_counts.get(float(eu), 0.0) + float(np.sum(me))
    eu_arr = np.array(sorted(tot_counts.keys()), dtype=np.float64)
    pcc_arr = np.array([cc_counts[e] / max(tot_counts[e], 1.0) for e in eu_arr], dtype=np.float64)
    return eu_arr, pcc_arr


# --------------------------------------------------------------------------- Build Continuous Knot Curves per World
def build_mono_plus_exp_knots(
    mono_glob: str,
    exp_glob: str,
    *,
    max_workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Combine exact [0.105, 4.975] GeV mono knots with [5.0, 9.125] GeV DUNE-ND exp knots."""
    e_mono, sig_mono = read_mono_xsec_curve_1e38(mono_glob, max_workers=max_workers)
    # Native 0.125 GeV FlatTree_FLUX edges over [4.50, 9.25] GeV
    exp_edges = np.arange(4.50, 9.25 + 1e-9, 0.125, dtype=np.float64)
    sig_exp, c_exp, _ = read_nuisance_exp_binned_xsec_1e38(exp_glob, exp_edges, max_workers=max_workers)
    emid_exp = 0.5 * (exp_edges[:-1] + exp_edges[1:])

    # Seam ratio on [4.50, 5.00] GeV (4 overlap bins, ~160k events)
    ov_mask = (exp_edges[:-1] >= 4.49) & (exp_edges[1:] <= 5.01) & np.isfinite(sig_exp)
    mono_ov = integrate_curve_over_bins(e_mono, sig_mono, exp_edges[:-1][ov_mask], exp_edges[1:][ov_mask])
    seam_ratio = float(np.mean(mono_ov / sig_exp[ov_mask]))

    hi_mask = (exp_edges[:-1] >= 4.99) & np.isfinite(sig_exp) & (c_exp > 0)
    e_hi = emid_exp[hi_mask]
    sig_hi = sig_exp[hi_mask] * seam_ratio

    e_knots = np.concatenate([e_mono, e_hi])
    sig_knots = np.concatenate([sig_mono, sig_hi])
    info = {
        "n_mono_knots": int(e_mono.size),
        "mono_e_range_gev": [float(e_mono[0]), float(e_mono[-1])],
        "n_exp_hi_knots": int(e_hi.size),
        "seam_ratio_4p5_5p0": seam_ratio,
        "exp_5_to_9_counts": int(np.sum(c_exp[hi_mask])),
    }
    return e_knots, sig_knots, info


def build_exp_only_genie_knots(
    exp_glob: str,
    e_ref_10a: np.ndarray,
    sig_ref_10a: np.ndarray,
    *,
    e_ref_hi: Optional[np.ndarray] = None,
    sig_ref_hi: Optional[np.ndarray] = None,
    high_e_anchor_source: str = "g18_10a_full",
    high_e_ceil_threshold_gev: float = 8.75,
    min_count_lo: int = 50,
    min_count_lo_anchor: int = 200,
    min_count_hi_anchor: int = 200,
    max_workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build smooth [0.105, 9.125] GeV curve for exp-only Ar40 banks (wide DUNE-ND or narrow MicroBooNE BNB).

    - Trims noisy low-stat leading bins (``c_exp < min_count_lo_anchor``) symmetrically with the upper tail,
      then scales ``(e_ref_10a, sig_ref_10a)`` continuously below the first reliable exp bin.
    - When the bank's flux cuts off below ``high_e_ceil_threshold_gev`` (e.g. narrow MicroBooNE
      BNB banks), trims noisy low-stat tail bins above the last reliable ``c_exp >= min_count_hi_anchor``
      bin and anchors smoothly onto ``(e_ref_hi, sig_ref_hi)`` (checkpoint ``RateHeadM2`` or full-range
      ``G18_10a``) rather than cubic-extrapolating empty/noisy ``4–9 GeV`` bins.
    - Wide-flux banks (``e_max >= 8.75 GeV``, e.g. DUNE-ND ``G18_10b``/``G18_10c``) are untouched.
    """
    # Use 0.05 GeV bins on [0.15, 1.00] GeV (threshold turn-on) and 0.125 GeV native FlatTree_FLUX bins on [1.00, 9.25] GeV
    edges_lo = np.round(np.arange(0.15, 1.00 + 1e-9, 0.05), 5)
    edges_hi = np.round(np.arange(1.00, 9.25 + 1e-9, 0.125), 5)
    eval_edges = np.concatenate([edges_lo[:-1], edges_hi])
    sig_exp, c_exp, _ = read_nuisance_exp_binned_xsec_1e38(exp_glob, eval_edges, max_workers=max_workers)
    emid = 0.5 * (eval_edges[:-1] + eval_edges[1:])
    valid = np.isfinite(sig_exp) & (sig_exp > 0.0) & (c_exp >= int(min_count_lo))
    if not bool(np.any(valid)):
        raise RuntimeError(f"No valid bins (c >= {min_count_lo}) found in exp bank {exp_glob}")
    e_exp_v = emid[valid]
    sig_exp_v = sig_exp[valid]
    c_exp_v = c_exp[valid]

    # Trim noisy low-stat leading threshold bins below the first reliable bin (c_exp >= min_count_lo_anchor)
    lo_stat_m = c_exp_v >= int(min_count_lo_anchor)
    if int(np.sum(lo_stat_m)) >= 2:
        e_lo_reliable = float(e_exp_v[lo_stat_m][0])
        keep_lo = e_exp_v >= e_lo_reliable - 1e-9
        e_exp_v = e_exp_v[keep_lo]
        sig_exp_v = sig_exp_v[keep_lo]
        c_exp_v = c_exp_v[keep_lo]

    # Below first reliable exp bin, scale G18_10a_mono smoothly by anchor ratio on [0.20, 0.35] GeV
    anch_mask = (e_exp_v >= 0.20) & (e_exp_v <= 0.35)
    if not bool(np.any(anch_mask)):
        anch_idx = np.arange(min(3, e_exp_v.size))
        e_lo_anch, sig_lo_anch = e_exp_v[anch_idx], sig_exp_v[anch_idx]
    else:
        e_lo_anch, sig_lo_anch = e_exp_v[anch_mask], sig_exp_v[anch_mask]
    ref_anch = np.maximum(pchip_eval(e_ref_10a, sig_ref_10a, e_lo_anch), 1.0e-12)
    low_scale = float(np.mean(sig_lo_anch / ref_anch))
    sub_mask = e_ref_10a < float(e_exp_v[0]) - 0.01

    high_e_extrapolated = False
    high_e_reliable_ceil = float(e_exp_v[-1])
    high_e_anchor_scale: Optional[float] = None
    high_e_src_used = "none"
    e_hi_ext = np.empty(0, dtype=np.float64)
    sig_hi_ext = np.empty(0, dtype=np.float64)

    # Smooth high-E anchor for narrow-flux banks (e.g. MicroBooNE BNB ending at ~3–4 GeV)
    if float(e_exp_v[-1]) < float(high_e_ceil_threshold_gev):
        e_ref_hi_eff = np.asarray(e_ref_hi if e_ref_hi is not None else e_ref_10a, dtype=np.float64)
        sig_ref_hi_eff = np.asarray(sig_ref_hi if sig_ref_hi is not None else sig_ref_10a, dtype=np.float64)
        hi_stat_m = c_exp_v >= int(min_count_hi_anchor)
        if int(np.sum(hi_stat_m)) >= 2:
            e_hi_reliable = float(e_exp_v[hi_stat_m][-1])
            keep_rel = e_exp_v <= e_hi_reliable + 1e-9
            e_exp_v = e_exp_v[keep_rel]
            sig_exp_v = sig_exp_v[keep_rel]
            c_exp_v = c_exp_v[keep_rel]
            hi_stat_sub = c_exp_v >= int(min_count_hi_anchor)
            n_anch = min(4, int(np.sum(hi_stat_sub)))
            e_hi_anch = e_exp_v[hi_stat_sub][-n_anch:]
            sig_hi_anch = sig_exp_v[hi_stat_sub][-n_anch:]
        else:
            e_hi_reliable = float(e_exp_v[-1])
            n_anch = min(3, int(e_exp_v.size))
            e_hi_anch = e_exp_v[-n_anch:]
            sig_hi_anch = sig_exp_v[-n_anch:]

        high_e_reliable_ceil = e_hi_reliable
        ref_hi_at_anch = np.maximum(pchip_eval(e_ref_hi_eff, sig_ref_hi_eff, e_hi_anch), 1.0e-12)
        hi_scale = float(np.mean(sig_hi_anch / ref_hi_at_anch))
        hi_ext_mask = (e_ref_hi_eff > e_hi_reliable + 0.05) & np.isfinite(sig_ref_hi_eff) & (sig_ref_hi_eff > 0.0)
        if bool(np.any(hi_ext_mask)):
            e_hi_ext = e_ref_hi_eff[hi_ext_mask]
            sig_hi_ext = sig_ref_hi_eff[hi_ext_mask] * hi_scale
            high_e_extrapolated = True
            high_e_anchor_scale = hi_scale
            high_e_src_used = str(high_e_anchor_source)

    e_knots = np.concatenate([e_ref_10a[sub_mask], e_exp_v, e_hi_ext])
    sig_knots = np.concatenate([sig_ref_10a[sub_mask] * low_scale, sig_exp_v, sig_hi_ext])
    info = {
        "n_exp_knots": int(e_exp_v.size),
        "n_high_e_anchor_knots": int(e_hi_ext.size),
        "low_e_anchor_scale_vs_10a": low_scale,
        "high_e_extrapolated": bool(high_e_extrapolated),
        "high_e_reliable_ceiling_gev": float(high_e_reliable_ceil),
        "high_e_anchor_source": high_e_src_used,
        "high_e_anchor_scale": high_e_anchor_scale,
        "total_events_used": int(np.sum(c_exp_v)),
    }
    return e_knots, sig_knots, info


def build_ours_genie_knots(
    genie_glob: str,
    e_ref_10a: np.ndarray,
    sig_ref_10a: np.ndarray,
    *,
    max_shards: int = 45,
    max_workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build [0.105, 9.25] GeV curve for our GENIE uniform-E Ar40 banks (0.20-floored or 0.11-floored)."""
    emid, sig_grid, sig_at_0205 = read_genie_uniform_xsec_curve_1e38(
        genie_glob, max_shards=max_shards, bin_width_gev=0.05, max_workers=max_workers
    )
    if float(np.min(emid)) < 0.17:
        # Bank already spans down to ~0.11 GeV directly (e.g. Stream A AR23 / G21 SuSAv2 Ar40)!
        keep = (emid >= 0.105) & (emid <= 9.25) & np.isfinite(sig_grid) & (sig_grid >= 0.0)
        e_knots = emid[keep]
        sig_knots = sig_grid[keep]
        info = {
            "max_shards_read": int(max_shards),
            "sigma_at_0p205_1e38": sig_at_0205,
            "direct_low_e_min_mid_gev": float(e_knots[0]),
            "sub02_scale_vs_nuis10a": None,
        }
        return e_knots, sig_knots, info

    keep = (emid >= 0.20) & (emid <= 9.25)
    emid_k = emid[keep]
    sig_k = sig_grid[keep]

    # Scale nuis_g18_10a_mono on [0.105, 0.20) GeV by exact ratio at 0.205 GeV
    sig_10a_0205 = float(pchip_eval(e_ref_10a, sig_ref_10a, np.array([0.205]))[0])
    scale_0205 = sig_at_0205 / sig_10a_0205
    sub_mask = e_ref_10a < 0.20 - 1e-6
    e_sub = e_ref_10a[sub_mask]
    sig_sub = sig_ref_10a[sub_mask] * scale_0205

    e_knots = np.concatenate([e_sub, np.array([0.205]), emid_k[emid_k > 0.21]])
    sig_knots = np.concatenate([sig_sub, np.array([sig_at_0205]), sig_k[emid_k > 0.21]])
    info = {
        "max_shards_read": int(max_shards),
        "sigma_at_0p205_1e38": sig_at_0205,
        "sigma_nuis10a_at_0p205_1e38": sig_10a_0205,
        "sub02_scale_vs_nuis10a": scale_0205,
    }
    return e_knots, sig_knots, info


def build_gibuu_cc_knots(
    mono_glob: str,
    exp_glob: str,
    *,
    max_workers: int = 16,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Build physical CC cross-section curve sigma_CC,GiBUU(E) across [0.105, 9.125] GeV."""
    e_mono, sig_mono = read_mono_xsec_curve_1e38(mono_glob, max_workers=max_workers)

    # Sub-0.205 GeV directly from gibuu_exp (8,488 events < 0.20 GeV down to 0.1142 GeV)
    sub_edges = np.array([0.110, 0.135, 0.160, 0.180, 0.200], dtype=np.float64)
    sig_sub, c_sub, _ = read_nuisance_exp_binned_xsec_1e38(exp_glob, sub_edges, max_workers=max_workers)
    emid_sub = 0.5 * (sub_edges[:-1] + sub_edges[1:])
    ok_sub = np.isfinite(sig_sub) & (c_sub > 0)

    # Above 5.0 GeV from gibuu_exp on 0.125 GeV FlatTree_FLUX bins
    hi_edges = np.arange(4.50, 9.25 + 1e-9, 0.125, dtype=np.float64)
    sig_hi_all, c_hi_all, _ = read_nuisance_exp_binned_xsec_1e38(exp_glob, hi_edges, max_workers=max_workers)
    emid_hi_all = 0.5 * (hi_edges[:-1] + hi_edges[1:])
    ov_mask = (hi_edges[:-1] >= 4.49) & (hi_edges[1:] <= 5.01) & np.isfinite(sig_hi_all)
    mono_ov = integrate_curve_over_bins(e_mono, sig_mono, hi_edges[:-1][ov_mask], hi_edges[1:][ov_mask])
    seam_ratio = float(np.mean(mono_ov / sig_hi_all[ov_mask]))
    hi_mask = (hi_edges[:-1] >= 4.99) & np.isfinite(sig_hi_all) & (c_hi_all > 0)

    # Anchor CC cross section to 0 at muon production threshold (0.105 GeV <= m_mu)
    e_knots = np.concatenate([np.array([0.105]), emid_sub[ok_sub], e_mono, emid_hi_all[hi_mask]])
    sig_knots = np.concatenate([np.array([0.0]), sig_sub[ok_sub], sig_mono, sig_hi_all[hi_mask] * seam_ratio])
    info = {
        "n_mono_knots": int(e_mono.size),
        "mono_e_range_gev": [float(e_mono[0]), float(e_mono[-1])],
        "sub02_exp_counts": [int(x) for x in c_sub.tolist()],
        "sub02_exp_total_events": int(np.sum(c_sub)),
        "seam_ratio_4p5_5p0": seam_ratio,
        "exp_5_to_9_counts": int(np.sum(c_hi_all[hi_mask])),
    }
    return e_knots, sig_knots, info


def smooth_gibuu_low_e_pcc(
    e_bnb_mid: np.ndarray,
    p_cc_raw: np.ndarray,
    e_pcc_low_ref: np.ndarray,
    pcc_low_mean: np.ndarray,
    *,
    mono_floor_gev: float = 0.205,
) -> Tuple[np.ndarray, int, Optional[float]]:
    """Anchor GiBUU ``P_C(CC | E)`` smoothly below its ``0.205 GeV`` mono-E floor using empirical multi-generator ``P_CC(E)``.

    Prevents threshold Jensen amplification at ``E = 0.130 GeV`` (where raw ``P_C(CC) ~ 0.05`` divides
    274-event bin-averaged ``sigma_CC`` and inflates ``sigma_tot`` 4x), while leaving all ``E >= 0.205 GeV``
    bins (and legacy ``e_lo = 0.20`` runs) bit-for-bit untouched.
    """
    e_arr = np.asarray(e_bnb_mid, dtype=np.float64)
    p_eff = np.asarray(p_cc_raw, dtype=np.float64).copy()
    low_m = e_arr < (float(mono_floor_gev) - 1.0e-6)
    n_low = int(np.sum(low_m))
    if n_low == 0:
        return p_eff, 0, None
    hi_idx = np.flatnonzero(~low_m)
    if hi_idx.size == 0:
        return p_eff, 0, None
    i_anch = int(hi_idx[0])
    e_anch = float(e_arr[i_anch])
    pcc_ref_anch = float(np.interp(e_anch, e_pcc_low_ref, pcc_low_mean))
    anchor_ratio = float(p_eff[i_anch] / max(pcc_ref_anch, 1.0e-6))
    p_low = np.interp(e_arr[low_m], e_pcc_low_ref, pcc_low_mean)
    p_eff[low_m] = np.clip(p_low * anchor_ratio, 0.05, 0.95)
    return p_eff, n_low, anchor_ratio


# --------------------------------------------------------------------------- Checkpoint EMA Evaluation (s_head + P_CC)
def evaluate_ckpt_ema_shead_and_pcc(
    *,
    worlds_json: Path,
    ckpt_path: Path,
    rep_world_ids: Sequence[int],
    gibuu_base_idx: int,
    e_bnb_mid_gev: np.ndarray,
    de_bnb_gev: Optional[np.ndarray] = None,
    e_lo: Optional[float] = None,
    e_hi: Optional[float] = None,
    device_str: str = "auto",
    seed: int = 42,
    pcc_beam: int = 128,
    pcc_prune: float = 1.0e-8,
) -> Dict[str, Any]:
    """Load EMA checkpoint and compute Z_worlds, log(2 M_T p_C(s(E_b) | z_w)), and exact GiBUU P_C(CC | E_b)."""
    import topo76
    import torch
    import torch.nn.functional as F

    from nutmeg.m2.channels import build_unified_open_catalog, resolve_energy_support
    from nutmeg.m2.composition import (
        load_multichan_network_state_dict,
        make_multichan_composition,
    )
    from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
    from nutmeg.m2.option3_fast import _make_energy_grid_init, fast_p_cc_nograd
    from nutmeg.m2.qmax import resolve_qmax
    from nutmeg.m2.slot_cap import resolve_slot_cap
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    if device_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    registry = json.loads(worlds_json.read_text(encoding="utf-8"))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ckpt_contract = ckpt.get("contract") or {}
    allow_high_e = bool(
        ckpt_contract.get(
            "allow_high_e_beyond_9_gev",
            registry.get("allow_high_e_beyond_9_gev", False),
        )
    )
    reg_lo, reg_hi = resolve_energy_support(registry, allow_high_e_beyond_9_gev=allow_high_e)
    ck_lo, ck_hi = resolve_energy_support(
        ckpt_contract,
        default_e_lo=reg_lo,
        default_e_hi=reg_hi,
        allow_high_e_beyond_9_gev=allow_high_e,
    )
    e_lo_eff = ck_lo if e_lo is None else float(e_lo)
    e_hi_eff = ck_hi if e_hi is None else float(e_hi)
    k_backbone = str(ckpt_contract.get("k_backbone", "base"))
    slot_cap = resolve_slot_cap(ckpt_contract, default=resolve_slot_cap(registry))
    qmax = resolve_qmax(ckpt_contract, default=resolve_qmax(registry))
    has_rate_head = bool(ckpt_contract.get("rate_head", False)) or any(
        str(k_).startswith("composition.rate_head.") for k_ in ckpt["model"]
    )
    rate_knots = int(ckpt_contract.get("rate_knots", 5)) if has_rate_head else 5
    rate_mode = str(
        ckpt_contract.get(
            "rate_mode",
            "direct_log_sigma_over_e"
            if any(str(k_).startswith("composition.rate_head.out_proj.") for k_ in ckpt["model"])
            else "s_head_residual",
        )
    )

    all_channels = sorted(registry["channels"].keys())
    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, seed, dev)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=all_channels,
        device=dev,
        seed=seed,
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=has_rate_head,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        slot_cap=slot_cap,
        allow_high_e_beyond_9_gev=allow_high_e,
    )
    k, _ = build_multichan_k(
        zmap,
        seed=seed,
        device=dev,
        fast_cfg=None,
        compile_k=False,
        k_backbone=k_backbone,
        slot_cap=slot_cap,
        qmax=qmax,
    )
    context = build_multichan_context(ucat, k_backbone=k_backbone).to(dev)
    context.device_checks = False
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})

    ckpt_step = int(ckpt.get("step", -1))
    load_multichan_network_state_dict(network, ckpt["model"])
    if "ema" not in ckpt:
        raise RuntimeError(f"Checkpoint {ckpt_path} does not contain EMA shadow weights!")
    ema = ParameterEMA(network, decay=float(ckpt["ema"].get("decay", 0.999)))
    ema.load_state_dict(ckpt["ema"], device=dev)
    ema.swap_into(network)
    network.eval()
    for p_ in network.parameters():
        p_.requires_grad_(False)

    w_count = len(rep_world_ids)
    with torch.no_grad():
        rep_t = torch.tensor(list(rep_world_ids), dtype=torch.long, device=dev)
        z_worlds_t = zmap.label_z(rep_t)  # [W, zdim]
        z_worlds = z_worlds_t.detach().cpu().double().numpy()

        # Exact 2-token initial-state prefix forward for nu14_Ar40 (matches M2MultichanRuntime._s_hidden_state)
        with c.reaction(CHANNEL) as tbl:
            mt = float(tbl.target_mass)
            cls_i = tbl.initial_classes[None].expand(w_count, 2).contiguous()
            e_tok = c.cls(cls_i) + c.role.weight[0]                 # [W, 2, D]
            zc = c.zp_inj(z_worlds_t.to(e_tok.dtype))               # [W, D]
            x = e_tok + zc[:, None] + c.pos.weight[None, :2]        # [W, 2, D]
            for layer in c.tr.layers:
                nx = layer.norm1(x)
                mha = layer.self_attn
                b_, l_, d_ = nx.shape
                h_heads = mha.num_heads
                dh = d_ // h_heads
                qkv = F.linear(nx, mha.in_proj_weight, mha.in_proj_bias)
                q, kk, vv = qkv.view(b_, l_, 3, h_heads, dh).unbind(dim=2)
                a = F.scaled_dot_product_attention(
                    q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), is_causal=True
                )
                x = x + mha.out_proj(a.transpose(1, 2).reshape(b_, l_, d_))
                x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
            hs = c.norm(x)[:, 1, :]  # [W, D]

            a_s, mu_s, ls_s = c.s_head(hs).double().split(topo76.NMIX, -1)
            ls_s = ls_s.clamp(topo76.LOGS_MIN, topo76.LOGS_MAX)

            s_mid = torch.tensor(
                mt * mt + 2.0 * mt * np.asarray(e_bnb_mid_gev, dtype=np.float64),
                dtype=torch.float64,
                device=dev,
            )
            u = ((s_mid - float(tbl.s_lo)) / float(tbl.s_hi - tbl.s_lo)).clamp(topo76.U_EPS, 1.0 - topo76.U_EPS)
            y_s = torch.log(u) - torch.log1p(-u)  # [B]
            z_s = (y_s[None, :, None] - mu_s[:, None, :]) * torch.exp(-ls_s[:, None, :])  # [W, B, NMIX]
            lpk_s = -z_s - ls_s[:, None, :] - 2.0 * F.softplus(-z_s)
            lp_y = torch.logsumexp(torch.log_softmax(a_s, -1)[:, None, :] + lpk_s, dim=-1)  # [W, B]
            lp_s = lp_y - torch.log(u)[None, :] - torch.log1p(-u)[None, :] - float(tbl.log_s_span)
            log_2mt_ps = (lp_s + math.log(2.0 * mt)).detach().cpu().numpy()

            # Verify normalization int_{e_lo}^{e_hi} 2 M_T p_C(s(E) | z_w) dE == 1.0
            de_arr = (
                np.asarray(de_bnb_gev, dtype=np.float64)
                if de_bnb_gev is not None
                else np.full(log_2mt_ps.shape[1], 0.05, dtype=np.float64)
            )
            norm_check = np.sum(np.exp(log_2mt_ps) * de_arr[None, :], axis=1)

            # Native C.rate_head cross-section prediction on nu14_Ar40 across all W base worlds
            e_grid_t = torch.tensor(e_bnb_mid_gev, dtype=torch.float64, device=dev)
            if getattr(c, "rate_head", None) is not None:
                log_sig_rh_t, sig_rh_t = c.predict_log_sigma_tot(
                    CHANNEL,
                    e_grid_t[None, :].expand(w_count, -1),
                    rep_t,
                )
                log_sig_native_rh = log_sig_rh_t.detach().cpu().double().numpy()
                sig_native_rh = sig_rh_t.detach().cpu().double().numpy()
            else:
                log_sig_native_rh = None
                sig_native_rh = None

            # Exact KV-cached prefix enumeration for P_C(CC | E_b, z_GiBUU) across all in-support BNB bins
            gibuu_rep_id = int(rep_world_ids[gibuu_base_idx])
            init_gb = _make_energy_grid_init(c, CHANNEL, gibuu_rep_id, e_grid_t, dev)
            res_gb = fast_p_cc_nograd(c, init_gb, prune=pcc_prune, beam=pcc_beam)
            p_cc_gb = res_gb["logP"].exp().detach().cpu().numpy()
            bnd_gb = res_gb["bound"].detach().cpu().numpy()
            rel_bnd_gb = bnd_gb / np.maximum(p_cc_gb, 1e-300)
            if not (np.all(np.isfinite(p_cc_gb)) and np.max(rel_bnd_gb) < 1.0e-3):
                raise RuntimeError(
                    f"GiBUU P_CC enumeration failed certification: max_rel_bound={np.max(rel_bnd_gb):.3e}"
                )

    return {
        "ckpt_step": ckpt_step,
        "e_lo_gev": e_lo_eff,
        "e_hi_gev": e_hi_eff,
        "allow_high_e_beyond_9_gev": bool(allow_high_e),
        "rate_mode": rate_mode,
        "has_rate_head": bool(has_rate_head),
        "device_used": str(dev),
        "z_worlds": z_worlds,
        "log_2mt_ps_ema_bnb_grid": log_2mt_ps,
        "log_sigma_native_rate_head_bnb_grid": log_sig_native_rh,
        "sigma_native_rate_head_bnb_grid": sig_native_rh,
        "s_head_integral_02_90": norm_check,
        "p_cc_gibuu_bnb_02_90": p_cc_gb,
        "p_cc_gibuu_rel_bound_02_90": rel_bnd_gb,
    }


def map_ar40_plan_entries(
    plan: Dict[str, Any],
    registry: Dict[str, Any],
    labels: Sequence[str],
    rep_world_ids: Sequence[int],
    *,
    channel: str = CHANNEL,
) -> Tuple[Dict[str, Dict[str, str]], List[str], List[bool], Dict[str, List[str]]]:
    """Map ``channel`` (``nu14_Ar40``) plan entries by base world label without crashing on CH-only worlds.

    Preserves exact ``W``-world alignment with ``deduplicate_base_worlds(registry)`` / ``zmap_fisher_ema.npz``.
    Base worlds absent from ``channel`` (e.g. CH-only ``NUWRO_SF``) are marked ``has_ar40_h5=False`` so
    the extractor can fall back cleanly to the checkpoint's native ``C.rate_head`` on ``nu14_Ar40``.
    """
    ar_by_label: Dict[str, Dict[str, str]] = {}
    for x in plan.get("worlds", []):
        if x.get("channel") != channel or x.get("dial_world"):
            continue
        lbl = f"{x['name']} / {x['release']} / {x['tune']}"
        tag = str(x["tag"])
        entry = ar_by_label.setdefault(lbl, {"selection": str(x.get("selection", "incl"))})
        if "_highe_" in tag:
            # High-E 8-10 / 10-50 GeV extension banks supplement the primary low-E bank
            # and do not carry NUISANCE experiment source_files/flux_hist_edges.
            continue
        if tag.endswith("_mono"):
            entry["mono"] = str(x["source"]["glob"])
        elif re.search(r"_exp(_\d+)?$", tag) or str(x.get("s_mode", "")) == "flux_tilt":
            entry.setdefault("exp", str(x["source"]["glob"]))
        else:
            entry.setdefault("single", str(x["source"]["glob"]))

    channels_by_label: Dict[str, set[str]] = {}
    for w in registry.get("worlds", []):
        if w.get("dial_world"):
            continue
        lbl = f"{w['name']} / {w['release']} / {w['tune']}"
        channels_by_label.setdefault(lbl, set()).add(str(w.get("channel", "")))

    reg_worlds = registry.get("worlds", [])
    selections: List[str] = []
    has_ar40_h5: List[bool] = []
    for lbl, rwid in zip(labels, rep_world_ids):
        if lbl in ar_by_label:
            selections.append(ar_by_label[lbl]["selection"])
            has_ar40_h5.append(True)
        else:
            sel = str(reg_worlds[int(rwid)].get("selection", "incl")) if int(rwid) < len(reg_worlds) else "incl"
            selections.append(sel)
            has_ar40_h5.append(False)
    src_channels = {lbl: sorted(channels_by_label.get(lbl, set())) for lbl in labels}
    return ar_by_label, selections, has_ar40_h5, src_channels


def build_cross_channel_rate_head_fallback(
    *,
    label: str,
    e_bnb_mid: np.ndarray,
    sigma_native_rate_head_row: Optional[np.ndarray],
    e_ref_10a: Optional[np.ndarray] = None,
    sig_ref_10a: Optional[np.ndarray] = None,
    e_sub_lo: Optional[np.ndarray] = None,
    e_sub_hi: Optional[np.ndarray] = None,
    source_channels: Sequence[str] = (),
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Evaluate native ``C.rate_head`` cross-channel fallback on ``nu14_Ar40`` for CH-only worlds (e.g. ``NUWRO_SF``)."""
    if sigma_native_rate_head_row is None:
        raise RuntimeError(
            f"Base world '{label}' has no {CHANNEL} H5 bank in plan.json and checkpoint lacks native C.rate_head "
            f"required for cross-channel fallback (source_channels={list(source_channels)})."
        )
    sig_row = np.asarray(sigma_native_rate_head_row, dtype=np.float64)
    if sig_row.shape != e_bnb_mid.shape or not np.all(np.isfinite(sig_row)) or np.any(sig_row <= 0.0):
        raise RuntimeError(
            f"Non-finite or non-positive native C.rate_head fallback for '{label}': "
            f"shape={sig_row.shape}, min={float(np.nanmin(sig_row)):.3e}"
        )
    sig_in = np.maximum(sig_row, 1.0e-12)
    sig_sub: Optional[np.ndarray] = None
    sub_scale: Optional[float] = None
    if e_sub_lo is not None and e_sub_hi is not None and len(e_sub_lo) > 0:
        if e_ref_10a is not None and sig_ref_10a is not None:
            ref_anch = float(max(pchip_eval(e_ref_10a, sig_ref_10a, np.array([float(e_bnb_mid[0])]))[0], 1.0e-12))
            sub_scale = float(sig_in[0] / ref_anch)
            sig_sub = integrate_curve_over_bins(e_ref_10a, sig_ref_10a * sub_scale, e_sub_lo, e_sub_hi)
        else:
            sig_sub = np.full(len(e_sub_lo), float(sig_in[0]), dtype=np.float64)
    meta = {
        "has_ar40_h5": False,
        "source_channels": list(source_channels),
        "fallback_source": "ema_c_predict_log_sigma_tot_nu14_Ar40",
        "sub02_anchor_scale_vs_10a": sub_scale,
    }
    return sig_in, sig_sub, meta


def sanity_check_mono_vs_exp_10a(mono_glob: str, exp_glob: str, *, max_workers: int = 16) -> Dict[str, float]:
    """Verify nuis_g18_10a_exp /rate-derived sigma(E) matches nuis_g18_10a_mono sigma_kept * 40 to < 1%."""
    e_mono, sig_mono = read_mono_xsec_curve_1e38(mono_glob, max_workers=max_workers)
    with h5py.File(sorted(glob.glob(exp_glob))[0], "r") as h:
        sf = h["source_files"]
        ne = int(sf["flux_hist_edges_len"][0])
        f_edges = np.asarray(sf["flux_hist_edges"][0][:ne], dtype=np.float64)
    keep_edges = f_edges[(f_edges >= 0.249) & (f_edges <= 4.876)]
    sig_exp, _, _ = read_nuisance_exp_binned_xsec_1e38(exp_glob, keep_edges, max_workers=max_workers)
    mono_avg = integrate_curve_over_bins(e_mono, sig_mono, keep_edges[:-1], keep_edges[1:])
    rel = (sig_exp - mono_avg) / mono_avg
    mean_rel = float(np.mean(rel))
    rms_rel = float(np.sqrt(np.mean(np.square(rel))))
    if rms_rel >= 0.01:
        raise RuntimeError(f"nuis_g18_10a_exp vs mono sanity check exceeded 1% RMS: rms={rms_rel:.4%}")
    return {
        "n_bins_0p25_to_4p875": int(rel.size),
        "mean_rel_diff": mean_rel,
        "rms_rel_diff": rms_rel,
        "max_abs_rel_diff": float(np.max(np.abs(rel))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract exact m2_multichan world cross-section curves & sub-0.2 tails.")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path("${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/data_allgen_159M"),
        help="Path to data_allgen_159M containing worlds.json and plan.json",
    )
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path(
            "${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/run_max159M_kbase/checkpoints/step_0100000.pt"
        ),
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
    args = ap.parse_args()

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
