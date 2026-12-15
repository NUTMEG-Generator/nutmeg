"""PCHIP interpolation, BNB flux parsing, and H5v2 cross-section readers for M2 world rates."""
from __future__ import annotations

import glob
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np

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
