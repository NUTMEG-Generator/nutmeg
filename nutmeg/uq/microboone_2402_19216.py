"""External out-of-channel MicroBooNE arXiv:2402.19216 (CC Inclusive 0p/Np) 1D & multi-diff evaluator.

Evaluates fresh unweighted BNB nu_mu-Ar40 events against the complete 14-block, 704-bin MicroBooNE
Wire-Cell CC-inclusive 0p/Np differential cross-section release (PRD 110, 013006):
  Existing 7 1D blocks (123 bins):
    - 0pNp_Emuon      (bins   0..21:   11 0p + 11 Np, E_mu [GeV], 10^{-36} cm^2/Ar/GeV)
    - 0pNp_CosThetaMu (bins  22..55:   17 0p + 17 Np, cos(theta_mu), 10^{-36} cm^2/Ar)
    - Kp              (bins  99..113:  15 bins leading proton KE [GeV], bin 0 = 0p < 35 MeV)
    - CosThetaP       (bins 114..133:  20 bins leading proton cos(theta_p), Np only)
    - Pmult           (bins 134..137:   4 bins proton multiplicity 0, 1, 2, >=3 with Kp > 35 MeV)
    - Xp_Emuon        (bins 358..368:  11 bins inclusive E_mu [GeV])
    - Xp_CosThetaMu   (bins 369..385:  17 bins inclusive cos(theta_mu))
  Extended 7 energy-transfer & multi-differential blocks (581 bins):
    - 0pNp_Enu        (bins  56..75:   10 0p + 10 Np, E_nu in [0.2, 4.0] GeV, bin-wise flux averaged,
                       10^{-36} cm^2/Ar, NO /GeV width division!)
    - 0pNp_nu         (bins  76..84:    3 0p +  6 Np, nu = E_nu - E_mu in [0, 2.5] GeV, /GeV)
    - 0pNp_Eavail     (bins  85..98:    5 0p +  9 Np, Wire-Cell E_avail Eq. (17) in [0, 2.5] GeV, /GeV)
    - 0pNp_CosThetaMu_Emu      (bins 138..261:  55 0p + 69 Np = 124 bins, 2D [cos(theta_mu), E_mu], /GeV)
    - 0pNp_CosThetaP_Kp        (bins 262..357:  96 bins Np only, 2D [cos(theta_p), Kp], /GeV)
    - Xp_CosThetaMu_Emu        (bins 386..454:  69 bins inclusive, 2D [cos(theta_mu), E_mu], /GeV)
    - Xp_Eavail_CosThetaMu_Emu (bins 455..703: 249 bins inclusive, 3D [E_avail, cos(theta_mu), E_mu], /GeV^2)

Used as an independent out-of-channel held-out benchmark and multi-differential UQ stress test
for models tuned on MicroBooNE arXiv:2609.40237 (CC0pi Np) or joint multi-experiment fits.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_triangular

from nutmeg.uq.microboone_2609_40237 import BNBFluxSpectrum, is_meson_pdg_array
from nutmeg.uq.rate_flux import _build_equilibrated_whitener

PROTON_MASS_GEV = 0.93827208816
PROTON_KE_THRESH_GEV = 0.035  # 35 MeV threshold separating 0p and Np in arXiv:2402.19216
PION_CHARGED_MASS_GEV = 0.13957039
PION_KE_THRESH_GEV = 0.010    # 10 MeV threshold for charged pions in Wire-Cell E_avail (PRD 110, 013006 Eq. 17)
MUON_PDG = 13
PROTON_PDG = 2212
NEUTRON_PDG = 2112
PION_CHARGED_PDG = 211
SIGMA_1E38_TO_1E36 = 0.01  # 10^{-38} cm^2 = 0.01 * 10^{-36} cm^2

BLOCKS_1D: Dict[str, Tuple[int, int]] = {
    "0pNp_Emuon": (0, 22),
    "0pNp_CosThetaMu": (22, 56),
    "Kp": (99, 114),
    "CosThetaP": (114, 134),
    "Pmult": (134, 138),
    "Xp_Emuon": (358, 369),
    "Xp_CosThetaMu": (369, 386),
}

BLOCKS_REMAINING_7: Dict[str, Tuple[int, int]] = {
    "0pNp_Enu": (56, 76),
    "0pNp_nu": (76, 85),
    "0pNp_Eavail": (85, 99),
    "0pNp_CosThetaMu_Emu": (138, 262),
    "0pNp_CosThetaP_Kp": (262, 358),
    "Xp_CosThetaMu_Emu": (386, 455),
    "Xp_Eavail_CosThetaMu_Emu": (455, 704),
}

ALL_BLOCKS: Dict[str, Tuple[int, int]] = {
    "0pNp_Emuon": (0, 22),
    "0pNp_CosThetaMu": (22, 56),
    "0pNp_Enu": (56, 76),
    "0pNp_nu": (76, 85),
    "0pNp_Eavail": (85, 99),
    "Kp": (99, 114),
    "CosThetaP": (114, 134),
    "Pmult": (134, 138),
    "0pNp_CosThetaMu_Emu": (138, 262),
    "0pNp_CosThetaP_Kp": (262, 358),
    "Xp_Emuon": (358, 369),
    "Xp_CosThetaMu": (369, 386),
    "Xp_CosThetaMu_Emu": (386, 455),
    "Xp_Eavail_CosThetaMu_Emu": (455, 704),
}

BLOCKS_REQUIRING_ENU: Tuple[str, ...] = ("0pNp_Enu", "0pNp_nu")

NON_REDUNDANT_1D_BLOCKS: Tuple[str, ...] = (
    "0pNp_Emuon",
    "0pNp_CosThetaMu",
    "Kp",
    "CosThetaP",
    "Pmult",
)

ENERGY_TRANSFER_1D_BLOCKS: Tuple[str, ...] = (
    "0pNp_Enu",
    "0pNp_nu",
    "0pNp_Eavail",
)

NON_REDUNDANT_2D_0PNP_BLOCKS: Tuple[str, ...] = (
    "0pNp_CosThetaMu_Emu",
    "0pNp_CosThetaP_Kp",
)

INCLUSIVE_2D_BLOCKS: Tuple[str, ...] = ("Xp_CosThetaMu_Emu",)
INCLUSIVE_3D_BLOCKS: Tuple[str, ...] = ("Xp_Eavail_CosThetaMu_Emu",)

REMAINING_7_BLOCKS: Tuple[str, ...] = (
    "0pNp_Enu",
    "0pNp_nu",
    "0pNp_Eavail",
    "0pNp_CosThetaMu_Emu",
    "0pNp_CosThetaP_Kp",
    "Xp_CosThetaMu_Emu",
    "Xp_Eavail_CosThetaMu_Emu",
)

ALL_14_BLOCKS: Tuple[str, ...] = tuple(ALL_BLOCKS.keys())

MULTIDIFF_SUITES: Dict[str, Tuple[str, ...]] = {
    "1d_non_redundant": NON_REDUNDANT_1D_BLOCKS,      # 5 blocks, 95 bins -> 93 DoF
    "energy_transfer_1d": ENERGY_TRANSFER_1D_BLOCKS,  # 3 blocks, 43 bins -> 43 DoF
    "2d_0pNp": NON_REDUNDANT_2D_0PNP_BLOCKS,          # 2 blocks, 220 bins -> 210 DoF
    "2d_Xp": INCLUSIVE_2D_BLOCKS,                     # 1 block, 69 bins -> 69 DoF
    "3d_Xp": INCLUSIVE_3D_BLOCKS,                     # 1 block, 249 bins -> 242 DoF (corr tol 1e-11) / 249 raw
    "multidiff_7blocks": REMAINING_7_BLOCKS,          # 7 blocks, 581 bins -> 520 DoF
    "all_14_blocks": ALL_14_BLOCKS,                   # 14 blocks, 704 bins -> 621 DoF
}

# PRD 110, 013006 Table IV published generator chi2 benchmarks (reference metadata for plots/tables)
PRD_TABLE4_GENERATORS: Dict[str, Dict[str, float]] = {
    "0pNp_Emuon": {"ndof": 22, "ub_tune": 50.8, "genie": 61.5, "nuwro": 46.4, "neut": 65.7, "gibuu": 37.6},
    "0pNp_CosThetaMu": {"ndof": 34, "ub_tune": 64.3, "genie": 62.1, "nuwro": 55.7, "neut": 70.3, "gibuu": 44.6},
    "0pNp_Enu": {"ndof": 20, "ub_tune": 29.6, "genie": 41.4, "nuwro": 29.2, "neut": 72.1, "gibuu": 43.4},
    "0pNp_nu": {"ndof": 9, "ub_tune": 63.3, "genie": 66.2, "nuwro": 52.1, "neut": 153.5, "gibuu": 59.0},
    "0pNp_Eavail": {"ndof": 14, "ub_tune": 43.3, "genie": 56.8, "nuwro": 40.4, "neut": 85.1, "gibuu": 14.3},
    "Kp": {"ndof": 15, "ub_tune": 18.5, "genie": 15.8, "nuwro": 20.5, "neut": 21.4, "gibuu": 13.4},
    "CosThetaP": {"ndof": 20, "ub_tune": 16.0, "genie": 22.4, "nuwro": 9.9, "neut": 28.4, "gibuu": 48.0},
    "Pmult": {"ndof": 4, "ub_tune": 7.1, "genie": 19.8, "nuwro": 9.9, "neut": 22.2, "gibuu": 10.5},
    "0pNp_CosThetaMu_Emu": {"ndof": 124, "ub_tune": 287.5, "genie": 266.4, "nuwro": 263.7, "neut": 298.8, "gibuu": 249.8},
    "0pNp_CosThetaP_Kp": {"ndof": 96, "ub_tune": 144.2, "genie": 138.8, "nuwro": 120.3, "neut": 204.4, "gibuu": 274.1},
    "Xp_CosThetaMu_Emu": {"ndof": 69, "ub_tune": 129.6, "genie": 140.4, "nuwro": 169.3, "neut": 104.7, "gibuu": 161.5},
    "Xp_Eavail_CosThetaMu_Emu": {"ndof": 249, "ub_tune": 274.2, "genie": 336.9, "nuwro": 309.4, "neut": 330.6, "gibuu": 313.9},
}


def compute_wirecell_e_avail(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact MicroBooNE Wire-Cell available energy ``E_avail`` (GeV), PRD 110, 013006 Eq. (17).

    Exact truth-level definition:
        E_avail = sum_{p: K_p > 35 MeV} K_p
                + sum_{pi^+-: K_pi > 10 MeV} K_pi
                + sum_{other != mu, n, nu, nuclear_remnant} E_particle

    Nuclear remnants (``|pdg| >= 1e9``), padding (``pdg == 0`` or ``~final_mask``), muons
    (``|pdg| == 13``), neutrons (``|pdg| == 2112``), and neutrinos (``|pdg| in {12, 14, 16}``)
    contribute ``0``. Photons, neutral pions, electrons/positrons, kaons, etas, and other
    visible hadrons contribute their total energy ``E = p4[..., 0]``.
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    mask = (pdg != 0) if final_mask is None else np.asarray(final_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    e_part = p4[..., 0]
    p3 = p4[..., 1:4]
    pmag = np.linalg.norm(p3, axis=-1)
    abs_pdg = np.abs(pdg)

    is_proton = active & (pdg == PROTON_PDG)
    ke_p = np.where(
        is_proton,
        np.sqrt(pmag * pmag + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
        0.0,
    )
    e_p = np.where(is_proton & (ke_p > PROTON_KE_THRESH_GEV), ke_p, 0.0)

    is_cpi = active & (abs_pdg == PION_CHARGED_PDG)
    ke_pi = np.where(
        is_cpi,
        np.sqrt(pmag * pmag + PION_CHARGED_MASS_GEV * PION_CHARGED_MASS_GEV) - PION_CHARGED_MASS_GEV,
        0.0,
    )
    e_cpi = np.where(is_cpi & (ke_pi > PION_KE_THRESH_GEV), ke_pi, 0.0)

    is_excluded = (
        (abs_pdg == MUON_PDG)
        | (abs_pdg == NEUTRON_PDG)
        | (abs_pdg == 12)
        | (abs_pdg == 14)
        | (abs_pdg == 16)
    )
    is_other = active & (~is_proton) & (~is_cpi) & (~is_excluded)
    e_other = np.where(is_other, np.maximum(e_part, 0.0), 0.0)

    return np.sum(e_p + e_cpi + e_other, axis=1)


def _read_1d_txt(path: Path) -> np.ndarray:
    vals = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s or s.startswith("Global") or s.lower() == "end":
                continue
            parts = s.split()
            vals.append(float(parts[1]))
    return np.asarray(vals, dtype=np.float64)


def _read_2d_txt(path: Path, n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float64)
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s or s.startswith("Global") or s.lower() == "end":
                continue
            parts = s.split()
            # Format: GlobalXbin GlobalYbin Z -> matches gen_compare_demo.C: matrix(global_binX, global_binY) = element
            ix, iy, z = int(parts[0]), int(parts[1]), float(parts[2])
            mat[ix, iy] = z
    return mat


def _read_real_bins_full(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read (row_edges, subrow_edges, element_edges), each (704, 2), from real_bins.txt."""
    row_e = []
    sub_e = []
    el_e = []
    with open(path, "r", encoding="utf-8") as fp:
        for line in fp:
            s = line.strip()
            if not s or s.startswith("Global") or s.lower() == "end":
                continue
            parts = s.split()
            row_e.append([float(parts[2]), float(parts[3])])
            sub_e.append([float(parts[4]), float(parts[5])])
            el_e.append([float(parts[6]), float(parts[7])])
    return (
        np.asarray(row_e, dtype=np.float64),
        np.asarray(sub_e, dtype=np.float64),
        np.asarray(el_e, dtype=np.float64),
    )


def _read_real_bins(path: Path) -> np.ndarray:
    _, _, el_e = _read_real_bins_full(path)
    return el_e


def _compute_enu_flux_fractions(
    flux_path: Path,
    enu_edges: np.ndarray,
) -> Tuple[np.ndarray, float, float]:
    """Compute exact per-bin BNB flux fractions ``Phi_j / Phi_tot`` for ``0pNp_Enu`` bins.

    Uses exact piecewise-constant interval overlap between each ``[E_j_lo, E_j_hi]`` bin
    in ``real_bins.txt`` and the 0.05-GeV histogram bins in ``numu_flux.txt``, so non-aligned
    edges (e.g. ``0.54, 0.705, 0.805, 0.92, 1.375, 1.57`` GeV) integrate without rounding bias.
    """
    flux = BNBFluxSpectrum.from_txt(flux_path)
    phi_tot = float(np.sum(flux.flux_bin))
    fw = flux.e_hi - flux.e_lo
    n_b = int(enu_edges.shape[0])
    fracs = np.zeros(n_b, dtype=np.float64)
    for j in range(n_b):
        a, b = float(enu_edges[j, 0]), float(enu_edges[j, 1])
        ov = np.maximum(0.0, np.minimum(flux.e_hi, b) - np.maximum(flux.e_lo, a))
        phi_j = float(np.sum(flux.flux_bin * (ov / fw)))
        if phi_j <= 0.0:
            raise ValueError(f"Zero BNB flux overlap for 0pNp_Enu bin [{a}, {b}]")
        fracs[j] = phi_j / phi_tot
    ov_02_40 = np.maximum(0.0, np.minimum(flux.e_hi, 4.0) - np.maximum(flux.e_lo, 0.2))
    phi_02_40 = float(np.sum(flux.flux_bin * (ov_02_40 / fw)))
    return fracs, phi_tot, phi_02_40


def _assign_1d_bins(
    vals: np.ndarray,
    lo_edges: np.ndarray,
    hi_edges: np.ndarray,
    *,
    row_mask: np.ndarray | None = None,
    overflow_last: bool = False,
) -> np.ndarray:
    """Vectorized 1D bin assignment returning ``int32`` index in ``[0, nb)`` or ``-1`` if unassigned."""
    v = np.asarray(vals, dtype=np.float64)
    nb = int(lo_edges.size)
    out = np.full(v.shape[0], -1, dtype=np.int32)
    if v.size == 0 or nb == 0:
        return out

    idx = np.searchsorted(hi_edges, v, side="right")
    # Include exact left edge tolerance in bin 0
    at_left = (idx == 0) & (v >= lo_edges[0] - 1e-12) & (v < hi_edges[0])
    # Last bin boundary: overflow or closed right edge
    if overflow_last:
        at_last = v >= lo_edges[-1]
    else:
        at_last = (v >= lo_edges[-1]) & (v <= hi_edges[-1] + 1e-12)
    idx = np.where(at_last, nb - 1, idx)
    idx = np.where(at_left, 0, idx)

    valid = (idx >= 0) & (idx < nb)
    if np.any(valid):
        cand = np.flatnonzero(valid)
        ic = idx[cand]
        vc = v[cand]
        lo_c = lo_edges[ic]
        hi_c = hi_edges[ic]
        ok_lo = np.where(ic == 0, vc >= lo_c - 1e-12, vc >= lo_c)
        if overflow_last:
            ok_hi = np.where(ic == nb - 1, True, vc < hi_c)
        else:
            ok_hi = np.where(ic == nb - 1, vc <= hi_c + 1e-12, vc < hi_c)
        ok = ok_lo & ok_hi
        if row_mask is not None:
            ok = ok & row_mask[cand]
        out[cand[ok]] = ic[ok].astype(np.int32)
    return out


def _group_contiguous_slices(lo_arr: np.ndarray, hi_arr: np.ndarray) -> List[Tuple[float, float, int, int]]:
    """Group contiguous runs with identical ``(lo, hi)`` bounds into ``[(lo, hi, start, stop), ...]``."""
    n = int(lo_arr.size)
    if n == 0:
        return []
    groups: List[Tuple[float, float, int, int]] = []
    s0 = 0
    cur_lo = float(lo_arr[0])
    cur_hi = float(hi_arr[0])
    for i in range(1, n):
        if abs(float(lo_arr[i]) - cur_lo) > 1e-12 or abs(float(hi_arr[i]) - cur_hi) > 1e-12:
            groups.append((cur_lo, cur_hi, s0, i))
            s0 = i
            cur_lo = float(lo_arr[i])
            cur_hi = float(hi_arr[i])
    groups.append((cur_lo, cur_hi, s0, n))
    return groups


def _assign_2d_bins(
    sub_vals: np.ndarray,
    el_vals: np.ndarray,
    sr_lo: np.ndarray,
    sr_hi: np.ndarray,
    el_lo: np.ndarray,
    el_hi: np.ndarray,
    *,
    row_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized 2D ``[subrow, element]`` bin assignment (no overflow, PRD 110, 013006 Sec. III)."""
    n_ev = int(sub_vals.shape[0])
    out = np.full(n_ev, -1, dtype=np.int32)
    if n_ev == 0 or sr_lo.size == 0:
        return out
    groups = _group_contiguous_slices(sr_lo, sr_hi)
    s_lo = np.array([g[0] for g in groups], dtype=np.float64)
    s_hi = np.array([g[1] for g in groups], dtype=np.float64)
    slice_idx = _assign_1d_bins(sub_vals, s_lo, s_hi, row_mask=row_mask, overflow_last=False)
    for g_i, (_, _, b_start, b_stop) in enumerate(groups):
        in_g = np.flatnonzero(slice_idx == g_i)
        if in_g.size == 0:
            continue
        loc = _assign_1d_bins(
            el_vals[in_g],
            el_lo[b_start:b_stop],
            el_hi[b_start:b_stop],
            overflow_last=False,
        )
        hit = loc >= 0
        if np.any(hit):
            out[in_g[hit]] = (b_start + loc[hit]).astype(np.int32)
    return out


def _assign_3d_bins(
    row_vals: np.ndarray,
    sub_vals: np.ndarray,
    el_vals: np.ndarray,
    r_lo: np.ndarray,
    r_hi: np.ndarray,
    sr_lo: np.ndarray,
    sr_hi: np.ndarray,
    el_lo: np.ndarray,
    el_hi: np.ndarray,
    *,
    row_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized 3D ``[row, subrow, element]`` bin assignment (no overflow, PRD 110, 013006 Sec. III)."""
    n_ev = int(row_vals.shape[0])
    out = np.full(n_ev, -1, dtype=np.int32)
    if n_ev == 0 or r_lo.size == 0:
        return out
    row_groups = _group_contiguous_slices(r_lo, r_hi)
    rg_lo = np.array([g[0] for g in row_groups], dtype=np.float64)
    rg_hi = np.array([g[1] for g in row_groups], dtype=np.float64)
    r_idx = _assign_1d_bins(row_vals, rg_lo, rg_hi, row_mask=row_mask, overflow_last=False)
    for r_i, (_, _, b_start, b_stop) in enumerate(row_groups):
        in_r = np.flatnonzero(r_idx == r_i)
        if in_r.size == 0:
            continue
        loc2d = _assign_2d_bins(
            sub_vals[in_r],
            el_vals[in_r],
            sr_lo[b_start:b_stop],
            sr_hi[b_start:b_stop],
            el_lo[b_start:b_stop],
            el_hi[b_start:b_stop],
        )
        hit = loc2d >= 0
        if np.any(hit):
            out[in_r[hit]] = (b_start + loc2d[hit]).astype(np.int32)
    return out


def _find_0p_np_split(lo_arr: np.ndarray) -> int:
    """Locate the index where a ``0pNp_*`` block resets from 0p bins back to the start of Np bins."""
    resets = np.flatnonzero(np.diff(lo_arr) < -1e-12) + 1
    if resets.size != 1:
        raise ValueError(f"Expected exactly 1 0p/Np reset in bin edges, found {resets.tolist()}")
    return int(resets[0])


@dataclass
class MicroBooNE240219216Evaluator:
    """Shape-only (1D) and full rate+shape (all 14 blocks, 704 bins) evaluator for MicroBooNE arXiv:2402.19216."""

    data_dir: Path
    xs: np.ndarray        # (704,)
    pred_ub: np.ndarray   # (704,) uB tune MC truth prediction (before Ac)
    cov: np.ndarray       # (704, 704)
    ac: np.ndarray        # (704, 704) Ac[reg, true]
    edges: np.ndarray     # (704, 2) element_lo, element_hi
    row_edges: Optional[np.ndarray] = None      # (704, 2) row_lo, row_hi
    subrow_edges: Optional[np.ndarray] = None   # (704, 2) subrow_lo, subrow_hi
    enu_flux_fracs: Optional[np.ndarray] = None # (20,) Phi_j / Phi_tot for 0pNp_Enu
    flux_total: float = 0.0
    flux_02_40: float = 0.0

    def __post_init__(self) -> None:
        rb_path = self.data_dir / "real_bins.txt"
        if (self.row_edges is None or self.subrow_edges is None) and rb_path.exists():
            r_e, sr_e, _ = _read_real_bins_full(rb_path)
            self.row_edges = r_e
            self.subrow_edges = sr_e
        flux_path = self.data_dir / "numu_flux.txt"
        if self.enu_flux_fracs is None and flux_path.exists():
            lo_e, hi_e = ALL_BLOCKS["0pNp_Enu"]
            fracs, phi_tot, phi_02_40 = _compute_enu_flux_fractions(flux_path, self.edges[lo_e:hi_e])
            self.enu_flux_fracs = fracs
            self.flux_total = phi_tot
            self.flux_02_40 = phi_02_40

    @classmethod
    def load(cls, data_dir: str | Path) -> "MicroBooNE240219216Evaluator":
        d = Path(data_dir)
        xs = _read_1d_txt(d / "xs.txt")
        n = int(xs.size)
        pred_ub = _read_1d_txt(d / "pred.txt")
        cov = _read_2d_txt(d / "cov.txt", n)
        cov = 0.5 * (cov + cov.T)
        ac = _read_2d_txt(d / "Ac.txt", n)
        row_edges, subrow_edges, edges = _read_real_bins_full(d / "real_bins.txt")
        enu_flux_fracs: Optional[np.ndarray] = None
        flux_total = 0.0
        flux_02_40 = 0.0
        flux_path = d / "numu_flux.txt"
        if flux_path.exists():
            lo_e, hi_e = ALL_BLOCKS["0pNp_Enu"]
            enu_flux_fracs, flux_total, flux_02_40 = _compute_enu_flux_fractions(
                flux_path, edges[lo_e:hi_e]
            )
        return cls(
            data_dir=d,
            xs=xs,
            pred_ub=pred_ub,
            cov=cov,
            ac=ac,
            edges=edges,
            row_edges=row_edges,
            subrow_edges=subrow_edges,
            enu_flux_fracs=enu_flux_fracs,
            flux_total=flux_total,
            flux_02_40=flux_02_40,
        )

    @staticmethod
    def _block_bounds(name: str) -> Tuple[int, int]:
        if name not in ALL_BLOCKS:
            raise KeyError(f"Unknown 2402.19216 block: {name!r} (valid: {list(ALL_BLOCKS)})")
        return ALL_BLOCKS[name]

    def _block_widths(self, name: str, lo: int, hi: int) -> np.ndarray:
        """Return effective denominator converting inclusive bin cross section to published units.

        - ``Pmult``: ``1`` (dimensionless count bins, ``10^{-36} cm^2/Ar``).
        - ``0pNp_Enu``: per-bin BNB flux fraction ``Phi_j / Phi_tot`` (dimensionless, NO ``/GeV``;
          dividing ``sigma_tot_1e36 * r_inc_j`` by ``Phi_j / Phi_tot`` yields the exact bin-wise
          flux-averaged cross section ``<sigma_c>_j`` in ``10^{-36} cm^2/Ar`` per readme.txt line 29).
        - 1D / 2D / 3D differential blocks: product of active phase-space widths
          ``(element_hi - element_lo) * (subrow_hi - subrow_lo if active) * (row_hi - row_lo if active)``.
        """
        if name == "Pmult":
            return np.ones(hi - lo, dtype=np.float64)
        if name == "0pNp_Enu":
            if self.enu_flux_fracs is None:
                raise RuntimeError("numu_flux.txt is required to compute 0pNp_Enu bin-wise flux fractions")
            return self.enu_flux_fracs.copy()
        w = self.edges[lo:hi, 1] - self.edges[lo:hi, 0]
        if self.subrow_edges is not None:
            sr = self.subrow_edges[lo:hi]
            has_sr = sr[:, 0] > -999.0
            if np.any(has_sr):
                w = np.where(has_sr, w * (sr[:, 1] - sr[:, 0]), w)
        if self.row_edges is not None:
            rr = self.row_edges[lo:hi]
            has_r = rr[:, 0] > -999.0
            if np.any(has_r):
                w = np.where(has_r, w * (rr[:, 1] - rr[:, 0]), w)
        return np.where(w > 0.0, w, 1.0)

    def verify_ac_block_diagonal(self) -> float:
        """Return max absolute off-block entry of ``Ac`` across all 14 measurement blocks."""
        max_off = 0.0
        items = list(ALL_BLOCKS.items())
        for i, (_, (l1, h1)) in enumerate(items):
            for j, (_, (l2, h2)) in enumerate(items):
                if i == j:
                    continue
                val = float(np.max(np.abs(self.ac[l1:h1, l2:h2])))
                if val > max_off:
                    max_off = val
        return max_off

    def _shape_chi2_block(self, name: str, folded_diff: np.ndarray) -> Dict[str, float]:
        lo, hi = BLOCKS_1D[name]
        d = self.xs[lo:hi]
        c = self.cov[lo:hi, lo:hi]
        w = self._block_widths(name, lo, hi)
        # Convert differential cross section dsigma/dx to bin integrals d*w so sum(d*w) = total xs
        # Exact shape-only Jacobian on bin integrals: s(y) = (y*w) / sum(y*w)
        dw = d * w
        pw = folded_diff * w
        n_d = float(np.sum(dw))
        n_p = float(np.sum(pw))
        if n_d <= 0.0 or n_p <= 0.0:
            return {"ndof": int(hi - lo - 1), "chi2_shape": float("nan"), "chi2_per_ndof": float("nan")}
        d_hat = dw / n_d
        p_hat = pw / n_p
        # Covariance of bin integrals: diag(w) @ c @ diag(w)
        cw = (w[:, None] * c) * w[None, :]
        j = (np.eye(hi - lo) - np.outer(d_hat, np.ones(hi - lo))) / n_d
        c_sh = j @ cw @ j.T
        c_sh = 0.5 * (c_sh + c_sh.T)
        ev, vec = np.linalg.eigh(c_sh)
        q = vec[:, 1:]  # drop exact 1-D sum nullspace
        c_q = q.T @ c_sh @ q
        r_q = q.T @ (d_hat - p_hat)
        chi2 = float(r_q @ np.linalg.solve(c_q, r_q))
        ndof = int(hi - lo - 1)
        return {
            "ndof": ndof,
            "chi2_shape": chi2,
            "chi2_per_ndof": chi2 / max(ndof, 1),
            "d_shape": d_hat.tolist(),
            "p_shape": p_hat.tolist(),
            "sigma_shape": np.sqrt(np.maximum(np.diag(c_sh), 0.0)).tolist(),
        }

    def evaluate_ub_tune_baseline(self) -> Dict[str, Dict[str, float]]:
        """Score the shipped GENIE uB Tune prediction (pred.txt) after Ac folding."""
        out: Dict[str, Dict[str, float]] = {}
        for name, (lo, hi) in BLOCKS_1D.items():
            ac_b = self.ac[lo:hi, lo:hi]
            # pred.txt is differential xs; Ac acts on differential xs (pred_is_total=false in gen_compare_demo.C)
            folded = ac_b @ self.pred_ub[lo:hi]
            out[name] = self._shape_chi2_block(name, folded)
        return out

    def joint_shape_operator(
        self,
        block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    ) -> Dict[str, Any]:
        """Build the exact cross-block correlated joint shape operator from the full 704x704 cov.txt.

        Stacks the requested blocks' raw slices from ``self.xs``, ``self.cov``, and
        ``self._block_widths``, propagates ``C_int = diag(w_all) @ C_sub @ diag(w_all)``
        through block-diagonal shape Jacobians ``J_blk = blockdiag(J_d_b)`` with
        ``J_d_b = (I - d_hat_b 1^T) / n_d_b``, projects onto the exact analytic
        block-diagonal zero-sum orthonormal complement ``Q_blk`` (removing ONLY the
        exact per-block sum-to-1 constraints without scale-mixing truncation of
        Wiener-SVD modes), and checks scale-free correlation-matrix rank to remove
        only genuine cross-block linear redundancies (e.g. if ``Xp_*`` derived sums
        are intentionally included).
        """
        names = tuple(block_names)
        if not names:
            raise ValueError("block_names must be non-empty")

        idx_parts = []
        w_parts = []
        d_hat_parts = []
        j_blocks = []
        q_blocks = []
        block_slices: Dict[str, slice] = {}
        offset = 0

        for name in names:
            if name not in BLOCKS_1D:
                raise KeyError(f"Unknown 2402.19216 1D block: {name!r}")
            lo, hi = BLOCKS_1D[name]
            m = hi - lo
            d_b = self.xs[lo:hi]
            w_b = self._block_widths(name, lo, hi)
            dw_b = d_b * w_b
            n_d_b = float(np.sum(dw_b))
            if n_d_b <= 0.0:
                raise ValueError(f"Non-positive data integral for 2402.19216 block {name!r}: {n_d_b}")
            d_hat_b = dw_b / n_d_b
            j_d_b = (np.eye(m, dtype=np.float64) - np.outer(d_hat_b, np.ones(m, dtype=np.float64))) / n_d_b

            # Exact (m - 1)-D orthonormal complement of 1_m / sqrt(m)
            p_orth = np.eye(m, dtype=np.float64) - np.ones((m, m), dtype=np.float64) / float(m)
            _, vec_p = np.linalg.eigh(p_orth)
            q_b = vec_p[:, 1:]

            idx_parts.append(np.arange(lo, hi, dtype=np.int64))
            w_parts.append(w_b)
            d_hat_parts.append(d_hat_b)
            j_blocks.append(j_d_b)
            q_blocks.append(q_b)
            block_slices[name] = slice(offset, offset + m)
            offset += m

        idx_all = np.concatenate(idx_parts)
        w_all = np.concatenate(w_parts)
        d_hat_joint = np.concatenate(d_hat_parts)

        c_sub = self.cov[np.ix_(idx_all, idx_all)]
        c_int = (w_all[:, None] * c_sub) * w_all[None, :]

        n_tot = int(d_hat_joint.size)
        j_blk = np.zeros((n_tot, n_tot), dtype=np.float64)
        n_q_blk = sum(qb.shape[1] for qb in q_blocks)
        q_blk = np.zeros((n_tot, n_q_blk), dtype=np.float64)
        c_col = 0
        for name, j_d_b, q_b in zip(names, j_blocks, q_blocks):
            sl = block_slices[name]
            j_blk[sl, sl] = j_d_b
            q_blk[sl, c_col : c_col + q_b.shape[1]] = q_b
            c_col += q_b.shape[1]

        c_sh_joint = j_blk @ c_int @ j_blk.T
        c_sh_joint = 0.5 * (c_sh_joint + c_sh_joint.T)

        # Project into exact blockwise zero-sum subspace first (drops exact sum-to-1 constraints)
        c_blk = q_blk.T @ c_sh_joint @ q_blk
        c_blk = 0.5 * (c_blk + c_blk.T)

        # Check scale-free correlation matrix eigenvalues to drop only genuine cross-block redundancies
        sd_blk = np.sqrt(np.maximum(np.diag(c_blk), 1e-30))
        corr_blk = c_blk / np.outer(sd_blk, sd_blk)
        corr_blk = 0.5 * (corr_blk + corr_blk.T)
        ev_r, vec_r = np.linalg.eigh(corr_blk)
        if ev_r.size == 0 or ev_r[-1] <= 0.0:
            raise RuntimeError("Joint shape covariance has no positive eigenvalues")
        keep_r = ev_r > 1e-13 * ev_r[-1]
        if np.all(keep_r):
            q_joint = q_blk
            c_q_joint = c_blk
        else:
            # Project out exact redundant correlation nullspace while keeping orthonormal columns in bin space
            q_joint = q_blk @ vec_r[:, keep_r]
            c_q_joint = q_joint.T @ c_sh_joint @ q_joint
            c_q_joint = 0.5 * (c_q_joint + c_q_joint.T)

        ndof_joint = int(q_joint.shape[1])
        n_null_dropped = int(n_tot - ndof_joint)

        return {
            "block_names": names,
            "block_slices": block_slices,
            "raw_indices": idx_all,
            "widths": w_all,
            "d_hat_joint": d_hat_joint,
            "j_blk": j_blk,
            "c_sh_joint": c_sh_joint,
            "q_joint": q_joint,
            "c_q_joint": c_q_joint,
            "ndof_joint": ndof_joint,
            "n_null_dropped": n_null_dropped,
        }

    def evaluate_joint_shape_chi2(
        self,
        block_eval: Mapping[str, Mapping[str, Any]],
        block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    ) -> Dict[str, Any]:
        """Evaluate exact cov.txt-correlated joint shape chi2 across the requested blocks."""
        op = self.joint_shape_operator(block_names=block_names)
        names: Tuple[str, ...] = op["block_names"]
        block_slices: Dict[str, slice] = op["block_slices"]
        d_hat_joint: np.ndarray = op["d_hat_joint"]
        q_joint: np.ndarray = op["q_joint"]
        c_q_joint: np.ndarray = op["c_q_joint"]
        ndof_joint: int = op["ndof_joint"]
        n_null_dropped: int = op["n_null_dropped"]

        p_parts = []
        for name in names:
            if name not in block_eval:
                raise KeyError(f"Block {name!r} missing from block_eval")
            entry = block_eval[name]
            if "p_shape" not in entry:
                raise KeyError(f"Block {name!r} in block_eval is missing 'p_shape'")
            p_b = np.asarray(entry["p_shape"], dtype=np.float64).reshape(-1)
            sl = block_slices[name]
            expected_m = sl.stop - sl.start
            if p_b.size != expected_m:
                raise ValueError(
                    f"Block {name!r} p_shape length {p_b.size} != expected {expected_m}"
                )
            p_parts.append(p_b)

        p_hat_joint = np.concatenate(p_parts)
        if not np.all(np.isfinite(p_hat_joint)):
            chi2 = float("nan")
        else:
            r_q = q_joint.T @ (d_hat_joint - p_hat_joint)
            chi2 = float(r_q @ np.linalg.solve(c_q_joint, r_q))

        return {
            "block_names": list(names),
            "n_bins": int(d_hat_joint.size),
            "ndof": ndof_joint,
            "n_null_dropped": n_null_dropped,
            "chi2_joint_shape": chi2,
            "chi2_per_ndof": chi2 / max(ndof_joint, 1),
        }

    def evaluate_ub_tune_joint(
        self,
        block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    ) -> Dict[str, Any]:
        """Evaluate the shipped GENIE uB Tune baseline under the correlated joint shape metric."""
        return self.evaluate_joint_shape_chi2(
            self.evaluate_ub_tune_baseline(),
            block_names=block_names,
        )

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray,
        *,
        weights: np.ndarray | None = None,
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate unweighted or weighted nu_mu-Ar40 CC events on all 7 1D blocks of arXiv:2402.19216."""
        pdg = np.asarray(final_pdg, dtype=np.int64)
        p4 = np.asarray(final_p4, dtype=np.float64)
        mask = np.asarray(final_mask, dtype=bool)
        active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)
        n_ev = pdg.shape[0]
        w_all = np.ones(n_ev, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

        p3 = p4[..., 1:4]
        pmag = np.linalg.norm(p3, axis=-1)
        e_part = p4[..., 0]

        # Inclusive nu_mu CC selection: primary mu^- present
        is_mu = active & (pdg == MUON_PDG)
        has_mu = np.any(is_mu, axis=1) & (w_all > 0.0)
        cc_rows = np.flatnonzero(has_mu)
        if cc_rows.size == 0:
            raise RuntimeError("Zero CC nu_mu events found for 2402.19216 evaluation")

        w_cc = w_all[cc_rows]
        pdg_cc = pdg[cc_rows]
        act_cc = active[cc_rows]
        p3_cc = p3[cc_rows]
        pmag_cc = pmag[cc_rows]
        e_cc = e_part[cc_rows]

        # Leading mu^- kinematics (beam along +z)
        is_mu_cc = act_cc & (pdg_cc == MUON_PDG)
        mu_idx = np.argmax(np.where(is_mu_cc, e_cc, -1.0), axis=1)
        ar = np.arange(cc_rows.size)
        e_mu = e_cc[ar, mu_idx]
        pz_mu = p3_cc[ar, mu_idx, 2]
        p_mu = pmag_cc[ar, mu_idx]
        cos_mu = np.clip(pz_mu / np.maximum(p_mu, 1e-12), -1.0, 1.0)

        # Protons with KE > 35 MeV
        is_p_cc = act_cc & (pdg_cc == PROTON_PDG)
        ke_p_all = np.where(
            is_p_cc,
            np.sqrt(pmag_cc * pmag_cc + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
            -1.0,
        )
        lead_p_idx = np.argmax(ke_p_all, axis=1)
        lead_kp = np.maximum(ke_p_all[ar, lead_p_idx], 0.0)
        n_p_35 = np.sum(ke_p_all > PROTON_KE_THRESH_GEV, axis=1)
        is_np = n_p_35 >= 1
        is_0p = ~is_np
        pz_p = p3_cc[ar, lead_p_idx, 2]
        pm_p = pmag_cc[ar, lead_p_idx]
        cos_p = np.clip(pz_p / np.maximum(pm_p, 1e-12), -1.0, 1.0)

        def _hist_1d(vals: np.ndarray, w_sub: np.ndarray, lo_edges: np.ndarray, hi_edges: np.ndarray, overflow_last: bool = True) -> np.ndarray:
            nb = lo_edges.size
            h = np.zeros(nb, dtype=np.float64)
            for j in range(nb):
                if j == nb - 1 and overflow_last:
                    m = vals >= lo_edges[j]
                elif j == 0:
                    m = (vals >= lo_edges[j] - 1e-12) & (vals < hi_edges[j])
                elif j == nb - 1:
                    m = (vals >= lo_edges[j]) & (vals <= hi_edges[j] + 1e-12)
                else:
                    m = (vals >= lo_edges[j]) & (vals < hi_edges[j])
                if np.any(m):
                    h[j] = float(np.sum(w_sub[m]))
            return h

        w_tot = float(np.sum(w_cc))
        out: Dict[str, Dict[str, float]] = {"_meta": {"n_cc": int(cc_rows.size), "np_frac": float(np.sum(w_cc[is_np]) / w_tot)}}

        for name, (lo, hi) in BLOCKS_1D.items():
            ac_b = self.ac[lo:hi, lo:hi]
            bw = self._block_widths(name, lo, hi)
            el_lo = self.edges[lo:hi, 0]
            el_hi = self.edges[lo:hi, 1]
            if name == "0pNp_Emuon":
                h0 = _hist_1d(e_mu[is_0p], w_cc[is_0p], el_lo[:11], el_hi[:11], overflow_last=True)
                hn = _hist_1d(e_mu[is_np], w_cc[is_np], el_lo[11:], el_hi[11:], overflow_last=True)
                raw = np.concatenate([h0, hn]) / w_tot
            elif name == "0pNp_CosThetaMu":
                h0 = _hist_1d(cos_mu[is_0p], w_cc[is_0p], el_lo[:17], el_hi[:17], overflow_last=False)
                hn = _hist_1d(cos_mu[is_np], w_cc[is_np], el_lo[17:], el_hi[17:], overflow_last=False)
                raw = np.concatenate([h0, hn]) / w_tot
            elif name == "Kp":
                # Bin 0 is [0, 0.035) (0p), bins 1..14 are Np leading Kp with overflow into last bin
                h = _hist_1d(lead_kp, w_cc, el_lo, el_hi, overflow_last=True)
                raw = h / w_tot
            elif name == "CosThetaP":
                h = _hist_1d(cos_p[is_np], w_cc[is_np], el_lo, el_hi, overflow_last=False)
                raw = h / max(float(np.sum(w_cc[is_np])), 1e-12)
            elif name == "Pmult":
                h = np.array([
                    float(np.sum(w_cc[n_p_35 == 0])),
                    float(np.sum(w_cc[n_p_35 == 1])),
                    float(np.sum(w_cc[n_p_35 == 2])),
                    float(np.sum(w_cc[n_p_35 >= 3])),
                ], dtype=np.float64)
                raw = h / w_tot
            elif name == "Xp_Emuon":
                raw = _hist_1d(e_mu, w_cc, el_lo, el_hi, overflow_last=True) / w_tot
            elif name == "Xp_CosThetaMu":
                raw = _hist_1d(cos_mu, w_cc, el_lo, el_hi, overflow_last=False) / w_tot
            else:
                raise KeyError(name)

            # Convert bin probability to differential density before applying Ac (matches gen_compare_demo.C)
            diff_true = raw / bw
            folded = ac_b @ diff_true
            out[name] = self._shape_chi2_block(name, folded)
        return out

    def block_shape_operator(self, name: str) -> Dict[str, np.ndarray]:
        """Return exact shape-space linear operator, experimental covariance, and (M-1)-D orthonormal basis Q."""
        lo, hi = BLOCKS_1D[name]
        d = self.xs[lo:hi]
        c = self.cov[lo:hi, lo:hi]
        w = self._block_widths(name, lo, hi)
        ac_b = self.ac[lo:hi, lo:hi]
        # M maps raw bin probabilities r -> folded bin integrals v = diag(w) @ Ac @ diag(1/w) @ r
        m_mat = (w[:, None] * ac_b) / w[None, :]
        dw = d * w
        n_d = float(np.sum(dw))
        d_hat = dw / n_d
        cw = (w[:, None] * c) * w[None, :]
        j_d = (np.eye(hi - lo) - np.outer(d_hat, np.ones(hi - lo))) / n_d
        c_sh = j_d @ cw @ j_d.T
        c_sh = 0.5 * (c_sh + c_sh.T)
        # Orthonormal basis Q of the exact (M-1)-D zero-sum subspace (orthogonal to 1/sqrt(M))
        ev, vec = np.linalg.eigh(c_sh)
        q = vec[:, 1:]
        c_q = q.T @ c_sh @ q
        c_q = 0.5 * (c_q + c_q.T)
        return {
            "d_hat": d_hat,
            "c_sh": c_sh,
            "q": q,
            "c_q": c_q,
            "m_mat": m_mat,
            "widths": w,
            "edges": self.edges[lo:hi].copy(),
            "ndof": np.asarray(hi - lo - 1, dtype=np.int64),
        }

    def shape_probs_and_jacobian(self, name: str, raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Map raw bin probabilities r -> (p_shape, dp_shape/dr) using the exact Ac + unit-sum chain rule."""
        op = self.block_shape_operator(name)
        m_mat = op["m_mat"]
        r = np.asarray(raw, dtype=np.float64)
        v = m_mat @ r
        n_p = float(np.sum(v))
        if n_p <= 0.0:
            raise ValueError(f"Non-positive folded integral for 2402.19216 block {name}: {n_p}")
        p_hat = v / n_p
        j_p = ((np.eye(p_hat.size) - np.outer(p_hat, np.ones(p_hat.size))) @ m_mat) / n_p
        return p_hat, j_p

    def event_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Build exact per-event binary bin-membership indicators for all 7 1D blocks of arXiv:2402.19216.

        For each block returns:
          - ``dom_idx``: indices into the input batch belonging to the block's event domain
            (all CC nu_mu events, or Np CC events for ``CosThetaP``).
          - ``indicator``: float64 array ``(N_dom, M_b)`` whose column-mean equals ``raw`` in ``evaluate_events``.
          - ``raw``: ``(M_b,)`` unweighted domain-average bin probability vector.
        """
        pdg = np.asarray(final_pdg, dtype=np.int64)
        p4 = np.asarray(final_p4, dtype=np.float64)
        mask = np.asarray(final_mask, dtype=bool)
        active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

        p3 = p4[..., 1:4]
        pmag = np.linalg.norm(p3, axis=-1)
        e_part = p4[..., 0]

        is_mu = active & (pdg == MUON_PDG)
        cc_rows = np.flatnonzero(np.any(is_mu, axis=1))
        if cc_rows.size == 0:
            raise RuntimeError("Zero CC nu_mu events found for 2402.19216 indicators")

        pdg_cc = pdg[cc_rows]
        act_cc = active[cc_rows]
        p3_cc = p3[cc_rows]
        pmag_cc = pmag[cc_rows]
        e_cc = e_part[cc_rows]

        is_mu_cc = act_cc & (pdg_cc == MUON_PDG)
        mu_idx = np.argmax(np.where(is_mu_cc, e_cc, -1.0), axis=1)
        ar = np.arange(cc_rows.size)
        e_mu = e_cc[ar, mu_idx]
        pz_mu = p3_cc[ar, mu_idx, 2]
        p_mu = pmag_cc[ar, mu_idx]
        cos_mu = np.clip(pz_mu / np.maximum(p_mu, 1e-12), -1.0, 1.0)

        is_p_cc = act_cc & (pdg_cc == PROTON_PDG)
        ke_p_all = np.where(
            is_p_cc,
            np.sqrt(pmag_cc * pmag_cc + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
            -1.0,
        )
        lead_p_idx = np.argmax(ke_p_all, axis=1)
        lead_kp = np.maximum(ke_p_all[ar, lead_p_idx], 0.0)
        n_p_35 = np.sum(ke_p_all > PROTON_KE_THRESH_GEV, axis=1)
        is_np = n_p_35 >= 1
        is_0p = ~is_np
        pz_p = p3_cc[ar, lead_p_idx, 2]
        pm_p = pmag_cc[ar, lead_p_idx]
        cos_p = np.clip(pz_p / np.maximum(pm_p, 1e-12), -1.0, 1.0)

        def _ind_1d(
            vals: np.ndarray,
            lo_edges: np.ndarray,
            hi_edges: np.ndarray,
            *,
            row_mask: np.ndarray | None = None,
            overflow_last: bool = True,
        ) -> np.ndarray:
            nb = lo_edges.size
            ind = np.zeros((vals.size, nb), dtype=np.float64)
            for j in range(nb):
                if j == nb - 1 and overflow_last:
                    m = vals >= lo_edges[j]
                elif j == 0:
                    m = (vals >= lo_edges[j] - 1e-12) & (vals < hi_edges[j])
                elif j == nb - 1:
                    m = (vals >= lo_edges[j]) & (vals <= hi_edges[j] + 1e-12)
                else:
                    m = (vals >= lo_edges[j]) & (vals < hi_edges[j])
                if row_mask is not None:
                    m = m & row_mask
                ind[m, j] = 1.0
            return ind

        out: Dict[str, Dict[str, np.ndarray]] = {}
        np_rows = cc_rows[is_np]
        for name, (lo, hi) in BLOCKS_1D.items():
            el_lo = self.edges[lo:hi, 0]
            el_hi = self.edges[lo:hi, 1]
            if name == "0pNp_Emuon":
                ind0 = _ind_1d(e_mu, el_lo[:11], el_hi[:11], row_mask=is_0p, overflow_last=True)
                indn = _ind_1d(e_mu, el_lo[11:], el_hi[11:], row_mask=is_np, overflow_last=True)
                ind = np.concatenate([ind0, indn], axis=1)
                dom = cc_rows
            elif name == "0pNp_CosThetaMu":
                ind0 = _ind_1d(cos_mu, el_lo[:17], el_hi[:17], row_mask=is_0p, overflow_last=False)
                indn = _ind_1d(cos_mu, el_lo[17:], el_hi[17:], row_mask=is_np, overflow_last=False)
                ind = np.concatenate([ind0, indn], axis=1)
                dom = cc_rows
            elif name == "Kp":
                ind = _ind_1d(lead_kp, el_lo, el_hi, overflow_last=True)
                dom = cc_rows
            elif name == "CosThetaP":
                ind = _ind_1d(cos_p[is_np], el_lo, el_hi, overflow_last=False)
                dom = np_rows
            elif name == "Pmult":
                ind = np.zeros((cc_rows.size, 4), dtype=np.float64)
                ind[n_p_35 == 0, 0] = 1.0
                ind[n_p_35 == 1, 1] = 1.0
                ind[n_p_35 == 2, 2] = 1.0
                ind[n_p_35 >= 3, 3] = 1.0
                dom = cc_rows
            elif name == "Xp_Emuon":
                ind = _ind_1d(e_mu, el_lo, el_hi, overflow_last=True)
                dom = cc_rows
            elif name == "Xp_CosThetaMu":
                ind = _ind_1d(cos_mu, el_lo, el_hi, overflow_last=False)
                dom = cc_rows
            else:
                raise KeyError(name)
            out[name] = {
                "dom_idx": dom,
                "indicator": ind,
                "raw": np.mean(ind, axis=0),
            }
        return out

    # ------------------------------------------------------------------ Rate+shape methods (1e-36 cm^2/Ar)
    def _rate_shape_chi2_block(self, name: str, folded_diff: np.ndarray) -> Dict[str, Any]:
        """Compute exact rate+shape chi2 on any of the 14 blocks in native ``10^{-36} cm^2/Ar`` (/GeV[/GeV]) units."""
        lo, hi = self._block_bounds(name)
        d = self.xs[lo:hi]
        c = 0.5 * (self.cov[lo:hi, lo:hi] + self.cov[lo:hi, lo:hi].T)
        w = self._block_widths(name, lo, hi)
        ndof = int(hi - lo)
        f = np.asarray(folded_diff, dtype=np.float64).reshape(-1)
        if f.size != ndof:
            raise ValueError(f"Block {name!r} folded_diff length {f.size} != expected {ndof}")
        if not np.all(np.isfinite(f)):
            return {
                "ndof": ndof,
                "chi2_rate_shape": float("nan"),
                "chi2_per_ndof": float("nan"),
                "d_diff": d.tolist(),
                "p_diff": f.tolist(),
                "sigma_diff": np.sqrt(np.maximum(np.diag(c), 0.0)).tolist(),
                "integrated_data_1e36": float(np.sum(d * w)),
                "integrated_pred_1e36": float("nan"),
            }
        resid = d - f
        wv, _, _, _ = _build_equilibrated_whitener(c)
        rw = wv(resid)
        chi2 = float(rw @ rw)
        return {
            "ndof": ndof,
            "chi2_rate_shape": chi2,
            "chi2_per_ndof": chi2 / max(ndof, 1),
            "d_diff": d.tolist(),
            "p_diff": f.tolist(),
            "sigma_diff": np.sqrt(np.maximum(np.diag(c), 0.0)).tolist(),
            "integrated_data_1e36": float(np.sum(d * w)),
            "integrated_pred_1e36": float(np.sum(f * w)),
        }

    def evaluate_ub_tune_rate_shape(
        self,
        block_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Score the shipped GENIE uB Tune prediction (pred.txt) in full rate+shape units after Ac folding."""
        names = ALL_14_BLOCKS if block_names is None else tuple(block_names)
        out: Dict[str, Dict[str, Any]] = {}
        for name in names:
            lo, hi = self._block_bounds(name)
            ac_b = self.ac[lo:hi, lo:hi]
            folded = ac_b @ self.pred_ub[lo:hi]
            out[name] = self._rate_shape_chi2_block(name, folded)
        return out

    def block_rate_shape_operator(self, name: str) -> Dict[str, np.ndarray]:
        """Return exact rate+shape block operator mapping inclusive bin probs ``r_inc`` to published units.

        If ``r_inc`` ``(M_b,)`` is the inclusive event fraction in block ``name``'s truth bins
        (``sum_i I_{i,j} / N_inc`` over ALL inclusive events), then:
            ``folded_diff = sigma_tot_1e36 * (ac_b @ (r_inc / w)) = sigma_tot_1e36 * (m_diff_from_inc_prob @ r_inc)``
        where ``sigma_tot_1e36 = 0.01 * mean_sigma_tot_1e38``. For ``0pNp_Enu``, ``w`` is the
        exact dimensionless per-bin BNB flux fraction ``Phi_j / Phi_tot`` (NO ``/GeV`` division).
        """
        lo, hi = self._block_bounds(name)
        d = self.xs[lo:hi].copy()
        c = 0.5 * (self.cov[lo:hi, lo:hi] + self.cov[lo:hi, lo:hi].T)
        w = self._block_widths(name, lo, hi)
        ac_b = self.ac[lo:hi, lo:hi].copy()
        m_diff_from_inc_prob = ac_b / w[None, :]
        out: Dict[str, np.ndarray] = {
            "d_diff": d,
            "c_diff": c,
            "m_diff_from_inc_prob": m_diff_from_inc_prob,
            "ac_b": ac_b,
            "widths": w,
            "edges": self.edges[lo:hi].copy(),
            "ndof": np.asarray(hi - lo, dtype=np.int64),
        }
        if self.subrow_edges is not None:
            out["subrow_edges"] = self.subrow_edges[lo:hi].copy()
        if self.row_edges is not None:
            out["row_edges"] = self.row_edges[lo:hi].copy()
        return out

    def joint_rate_shape_operator(
        self,
        block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
        corr_eig_tol: float = 1e-11,
    ) -> Dict[str, Any]:
        """Build the exact cross-block correlated joint rate+shape operator from ``cov.txt``.

        Supports any subset of all 14 blocks in ``ALL_BLOCKS``. Stacks the requested blocks,
        inspects the scale-free correlation matrix ``Corr(C) = D^{-1} C D^{-1}`` (never unscaled
        variance) to drop near-null and cross-block indefinite modes (``ev_r <= corr_eig_tol * ev_r[-1]``),
        and constructs an orthonormal basis ``q_joint`` from ``QR(D^{-1} V_keep)`` with exact
        manifestly-SPD projected covariance ``c_q_joint = R^{-T} Lambda_+ R^{-1}`` (matching
        ``q_joint.T @ c_sub @ q_joint`` to ``~1e-14`` without negative-mode floating-point leakage).
        """
        names = tuple(block_names)
        if not names:
            raise ValueError("block_names must be non-empty")

        idx_parts = []
        w_parts = []
        d_parts = []
        m_blocks = []
        ac_blocks = []
        block_slices: Dict[str, slice] = {}
        offset = 0

        for name in names:
            lo, hi = self._block_bounds(name)
            m = hi - lo
            w_b = self._block_widths(name, lo, hi)
            ac_b = self.ac[lo:hi, lo:hi]
            idx_parts.append(np.arange(lo, hi, dtype=np.int64))
            w_parts.append(w_b)
            d_parts.append(self.xs[lo:hi])
            m_blocks.append(ac_b / w_b[None, :])
            ac_blocks.append(ac_b)
            block_slices[name] = slice(offset, offset + m)
            offset += m

        idx_all = np.concatenate(idx_parts)
        w_all = np.concatenate(w_parts)
        d_diff_joint = np.concatenate(d_parts)
        n_tot = int(d_diff_joint.size)

        m_diff_joint = np.zeros((n_tot, n_tot), dtype=np.float64)
        ac_joint = np.zeros((n_tot, n_tot), dtype=np.float64)
        for name, m_b, ac_b in zip(names, m_blocks, ac_blocks):
            sl = block_slices[name]
            m_diff_joint[sl, sl] = m_b
            ac_joint[sl, sl] = ac_b

        c_sub = self.cov[np.ix_(idx_all, idx_all)]
        c_sub = 0.5 * (c_sub + c_sub.T)

        sd_sub = np.sqrt(np.maximum(np.diag(c_sub), 1e-30))
        corr_sub = c_sub / np.outer(sd_sub, sd_sub)
        corr_sub = 0.5 * (corr_sub + corr_sub.T)
        ev_r, vec_r = np.linalg.eigh(corr_sub)
        if ev_r.size == 0 or ev_r[-1] <= 0.0:
            raise RuntimeError("Joint rate+shape covariance has no positive eigenvalues")
        keep_r = ev_r > float(corr_eig_tol) * ev_r[-1]
        if not np.any(keep_r):
            raise RuntimeError(
                f"No correlation eigenvalues survive corr_eig_tol={corr_eig_tol:.3e} on {names}"
            )
        if np.all(keep_r):
            q_joint = np.eye(n_tot, dtype=np.float64)
            c_q_joint = c_sub.copy()
        else:
            # Span(D^{-1} V_keep) is strictly orthogonal to Span(D V_drop).
            # With D^{-1} V_keep = Q R, exact Q^T C Q = R^{-T} Lambda_+ R^{-1} = B B^T is manifestly SPD!
            q_joint, r_qr = np.linalg.qr(vec_r[:, keep_r] / sd_sub[:, None], mode="reduced")
            b_fac = solve_triangular(r_qr.T, np.diag(np.sqrt(ev_r[keep_r])), lower=True)
            c_q_joint = b_fac @ b_fac.T
            c_q_joint = 0.5 * (c_q_joint + c_q_joint.T)

        ev_cq = np.linalg.eigvalsh(c_q_joint)
        ndof_joint = int(q_joint.shape[1])
        n_null_dropped = int(n_tot - ndof_joint)

        return {
            "block_names": names,
            "block_slices": block_slices,
            "raw_indices": idx_all,
            "widths": w_all,
            "d_diff_joint": d_diff_joint,
            "c_diff_joint": c_sub,
            "m_diff_from_inc_prob_joint": m_diff_joint,
            "ac_joint": ac_joint,
            "q_joint": q_joint,
            "c_q_joint": c_q_joint,
            "corr_eigvals": ev_r,
            "corr_eig_tol": float(corr_eig_tol),
            "n_neg_corr_eigs": int(np.sum(ev_r < 0.0)),
            "min_corr_eig": float(ev_r[0]),
            "max_corr_eig": float(ev_r[-1]),
            "min_kept_corr_eig_rel": float(ev_r[keep_r][0] / ev_r[-1]),
            "min_eig_c_q_joint": float(ev_cq[0]),
            "cond_c_q_joint": float(ev_cq[-1] / max(ev_cq[0], 1e-300)),
            "ndof_joint": ndof_joint,
            "n_null_dropped": n_null_dropped,
        }

    def evaluate_joint_rate_shape_chi2(
        self,
        block_eval_rs: Mapping[str, Mapping[str, Any]],
        block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
        corr_eig_tol: float = 1e-11,
    ) -> Dict[str, Any]:
        """Evaluate exact cov.txt-correlated joint rate+shape chi2 across the requested blocks."""
        op = self.joint_rate_shape_operator(block_names=block_names, corr_eig_tol=corr_eig_tol)
        names: Tuple[str, ...] = op["block_names"]
        block_slices: Dict[str, slice] = op["block_slices"]
        d_diff_joint: np.ndarray = op["d_diff_joint"]
        q_joint: np.ndarray = op["q_joint"]
        c_q_joint: np.ndarray = op["c_q_joint"]
        ndof_joint: int = op["ndof_joint"]
        n_null_dropped: int = op["n_null_dropped"]

        p_parts = []
        for name in names:
            if name not in block_eval_rs:
                raise KeyError(f"Block {name!r} missing from block_eval_rs")
            entry = block_eval_rs[name]
            if "p_diff" in entry:
                p_b = np.asarray(entry["p_diff"], dtype=np.float64).reshape(-1)
            elif "folded_diff" in entry:
                p_b = np.asarray(entry["folded_diff"], dtype=np.float64).reshape(-1)
            else:
                raise KeyError(f"Block {name!r} in block_eval_rs is missing 'p_diff'")
            sl = block_slices[name]
            expected_m = sl.stop - sl.start
            if p_b.size != expected_m:
                raise ValueError(
                    f"Block {name!r} p_diff length {p_b.size} != expected {expected_m}"
                )
            p_parts.append(p_b)

        p_diff_joint = np.concatenate(p_parts)
        if not np.all(np.isfinite(p_diff_joint)):
            chi2 = float("nan")
        else:
            r_q = q_joint.T @ (d_diff_joint - p_diff_joint)
            wv, _, _, _ = _build_equilibrated_whitener(c_q_joint)
            rw = wv(r_q)
            chi2 = float(rw @ rw)

        return {
            "block_names": list(names),
            "n_bins": int(d_diff_joint.size),
            "ndof": ndof_joint,
            "n_null_dropped": n_null_dropped,
            "n_neg_corr_eigs": int(op["n_neg_corr_eigs"]),
            "min_corr_eig": float(op["min_corr_eig"]),
            "max_corr_eig": float(op["max_corr_eig"]),
            "min_kept_corr_eig_rel": float(op["min_kept_corr_eig_rel"]),
            "min_eig_c_q_joint": float(op["min_eig_c_q_joint"]),
            "cond_c_q_joint": float(op["cond_c_q_joint"]),
            "chi2_joint_rate_shape": chi2,
            "chi2_per_ndof": chi2 / max(ndof_joint, 1),
        }

    def evaluate_ub_tune_joint_rate_shape(
        self,
        block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
        corr_eig_tol: float = 1e-11,
    ) -> Dict[str, Any]:
        """Evaluate the shipped GENIE uB Tune baseline under the correlated joint rate+shape metric."""
        return self.evaluate_joint_rate_shape_chi2(
            self.evaluate_ub_tune_rate_shape(block_names=block_names),
            block_names=block_names,
            corr_eig_tol=corr_eig_tol,
        )

    def evaluate_ub_tune_suite(
        self,
        suite_name: str,
        corr_eig_tol: float = 1e-11,
    ) -> Dict[str, Any]:
        """Evaluate the shipped GENIE uB Tune baseline on a named suite in ``MULTIDIFF_SUITES``."""
        if suite_name not in MULTIDIFF_SUITES:
            raise KeyError(f"Unknown suite {suite_name!r}; valid: {list(MULTIDIFF_SUITES)}")
        res = self.evaluate_ub_tune_joint_rate_shape(
            block_names=MULTIDIFF_SUITES[suite_name],
            corr_eig_tol=corr_eig_tol,
        )
        res["suite_name"] = suite_name
        return res

    @staticmethod
    def _coerce_initial_e_nu(initial_e_nu_gev: np.ndarray, n_inc: int) -> np.ndarray:
        e_arr = np.asarray(initial_e_nu_gev, dtype=np.float64)
        if e_arr.ndim == 3 and e_arr.shape[0] == n_inc and e_arr.shape[2] == 4:
            return e_arr[:, 0, 0]
        if e_arr.ndim == 2 and e_arr.shape == (n_inc, 4):
            return e_arr[:, 0]
        if e_arr.ndim == 1 and e_arr.shape == (n_inc,):
            return e_arr
        raise ValueError(f"initial_e_nu_gev must have shape ({n_inc},), ({n_inc}, 4), or ({n_inc}, 2, 4), got {e_arr.shape}")

    @staticmethod
    def _build_energy_sparse(e_nu: np.ndarray, bnb_e_edges: np.ndarray) -> sp.csr_matrix:
        n_inc = int(e_nu.shape[0])
        edges_arr = np.asarray(bnb_e_edges, dtype=np.float64)
        if edges_arr.ndim == 1 and edges_arr.size >= 2:
            e_lo = edges_arr[:-1]
            e_hi = edges_arr[1:]
        elif edges_arr.ndim == 2 and edges_arr.shape[1] == 2 and edges_arr.shape[0] >= 1:
            e_lo = edges_arr[:, 0]
            e_hi = edges_arr[:, 1]
        else:
            raise ValueError(f"bnb_e_edges must have shape (B+1,) or (B, 2), got {edges_arr.shape}")
        if np.any(e_hi <= e_lo):
            raise ValueError("bnb_e_edges must have strictly positive bin widths")
        n_ebins = int(e_lo.size)
        if n_inc == 0:
            return sp.csr_matrix((0, n_ebins), dtype=np.float64)
        b_idx = np.searchsorted(e_hi, e_nu, side="right")
        at_right = (b_idx == n_ebins) & (np.abs(e_nu - e_hi[-1]) <= 1e-12)
        b_idx = np.where(at_right, n_ebins - 1, b_idx)
        in_bin = (b_idx >= 0) & (b_idx < n_ebins)
        if not np.any(in_bin):
            return sp.csr_matrix((n_inc, n_ebins), dtype=np.float64)
        cand = np.flatnonzero(in_bin)
        bc = b_idx[cand]
        ok_c = (e_nu[cand] >= e_lo[bc]) & (
            (e_nu[cand] < e_hi[bc]) | ((bc == n_ebins - 1) & (e_nu[cand] <= e_hi[bc] + 1e-12))
        )
        valid_rows = cand[ok_c]
        valid_bins = bc[ok_c]
        return sp.csr_matrix(
            (np.ones(valid_rows.size, dtype=np.float64), (valid_rows, valid_bins)),
            shape=(n_inc, n_ebins),
        )

    def _assign_block_bin_indices(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray | None,
        *,
        block_names: Sequence[str],
        initial_e_nu_gev: np.ndarray | None = None,
        overflow_1d_legacy: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Vectorized per-event bin-index assignment across any subset of all 14 blocks (``-1`` if unassigned).

        Per MicroBooNE PRD 110, 013006 (``arXiv:2402.19216``) Sec. III/VIII and ``pred.txt`` integrals,
        all 13 kinematic blocks exclude out-of-range tails (``overflow_last=False``), ensuring exact
        event-by-event 1D-vs-2D marginalization (``0pNp_Emuon`` vs ``0pNp_CosThetaMu_Emu``, ``Xp_Emuon``
        vs ``Xp_CosThetaMu_Emu``, and ``Kp[1:]`` vs ``0pNp_CosThetaP_Kp``); only ``Pmult`` has an explicit
        overflow bin ``[3, 10000]``. Pass ``overflow_1d_legacy=True`` only to reproduce legacy Track-1
        tail-folding on ``0pNp_Emuon``, ``Kp``, and ``Xp_Emuon``.
        """
        pdg = np.asarray(final_pdg, dtype=np.int64)
        p4 = np.asarray(final_p4, dtype=np.float64)
        if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
            raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
        n_inc = int(pdg.shape[0])
        mask = (pdg != 0) if final_mask is None else np.asarray(final_mask, dtype=bool)
        if mask.shape != pdg.shape:
            raise ValueError(f"final_mask shape {mask.shape} != final_pdg shape {pdg.shape}")
        active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

        names = tuple(block_names)
        for name in names:
            self._block_bounds(name)
        need_enu = any(name in BLOCKS_REQUIRING_ENU for name in names)
        need_eavail = any(name in ("0pNp_Eavail", "Xp_Eavail_CosThetaMu_Emu") for name in names)
        if need_enu and initial_e_nu_gev is None:
            req = [n for n in names if n in BLOCKS_REQUIRING_ENU]
            raise ValueError(f"initial_e_nu_gev is required to evaluate blocks {req}")
        e_nu_all = self._coerce_initial_e_nu(initial_e_nu_gev, n_inc) if initial_e_nu_gev is not None else None

        p3 = p4[..., 1:4]
        pmag = np.linalg.norm(p3, axis=-1)
        e_part = p4[..., 0]

        is_mu = active & (pdg == MUON_PDG)
        cc_rows = np.flatnonzero(np.any(is_mu, axis=1))
        is_cc_mask = np.zeros(n_inc, dtype=bool)
        is_cc_mask[cc_rows] = True
        is_np_mask = np.zeros(n_inc, dtype=bool)

        if cc_rows.size > 0:
            pdg_cc = pdg[cc_rows]
            act_cc = active[cc_rows]
            p3_cc = p3[cc_rows]
            pmag_cc = pmag[cc_rows]
            e_cc = e_part[cc_rows]

            is_mu_cc = act_cc & (pdg_cc == MUON_PDG)
            mu_idx = np.argmax(np.where(is_mu_cc, e_cc, -1.0), axis=1)
            ar = np.arange(cc_rows.size)
            e_mu = e_cc[ar, mu_idx]
            pz_mu = p3_cc[ar, mu_idx, 2]
            p_mu = pmag_cc[ar, mu_idx]
            cos_mu = np.clip(pz_mu / np.maximum(p_mu, 1e-12), -1.0, 1.0)

            is_p_cc = act_cc & (pdg_cc == PROTON_PDG)
            ke_p_all = np.where(
                is_p_cc,
                np.sqrt(pmag_cc * pmag_cc + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
                -1.0,
            )
            lead_p_idx = np.argmax(ke_p_all, axis=1)
            lead_kp = np.maximum(ke_p_all[ar, lead_p_idx], 0.0)
            n_p_35 = np.sum(ke_p_all > PROTON_KE_THRESH_GEV, axis=1)
            is_np = n_p_35 >= 1
            is_0p = ~is_np
            is_np_mask[cc_rows[is_np]] = True
            pz_p = p3_cc[ar, lead_p_idx, 2]
            pm_p = pmag_cc[ar, lead_p_idx]
            cos_p = np.clip(pz_p / np.maximum(pm_p, 1e-12), -1.0, 1.0)
            e_avail_cc = (
                compute_wirecell_e_avail(pdg_cc, p4[cc_rows], mask[cc_rows])
                if need_eavail
                else None
            )
            e_nu_cc = e_nu_all[cc_rows] if e_nu_all is not None else None
            nu_cc = (e_nu_cc - e_mu) if e_nu_cc is not None else None

        bin_idx_by_block: Dict[str, np.ndarray] = {}
        for name in names:
            lo, hi = self._block_bounds(name)
            b_idx = np.full(n_inc, -1, dtype=np.int32)
            if cc_rows.size > 0:
                el_lo = self.edges[lo:hi, 0]
                el_hi = self.edges[lo:hi, 1]
                if name == "0pNp_Emuon":
                    i0 = _assign_1d_bins(e_mu, el_lo[:11], el_hi[:11], row_mask=is_0p, overflow_last=overflow_1d_legacy)
                    in_ = _assign_1d_bins(e_mu, el_lo[11:], el_hi[11:], row_mask=is_np, overflow_last=overflow_1d_legacy)
                    cc_b = np.where(i0 >= 0, i0, np.where(in_ >= 0, 11 + in_, -1))
                elif name == "0pNp_CosThetaMu":
                    i0 = _assign_1d_bins(cos_mu, el_lo[:17], el_hi[:17], row_mask=is_0p, overflow_last=False)
                    in_ = _assign_1d_bins(cos_mu, el_lo[17:], el_hi[17:], row_mask=is_np, overflow_last=False)
                    cc_b = np.where(i0 >= 0, i0, np.where(in_ >= 0, 17 + in_, -1))
                elif name == "0pNp_Enu":
                    assert e_nu_cc is not None
                    sp_i = _find_0p_np_split(el_lo)
                    i0 = _assign_1d_bins(e_nu_cc, el_lo[:sp_i], el_hi[:sp_i], row_mask=is_0p, overflow_last=False)
                    in_ = _assign_1d_bins(e_nu_cc, el_lo[sp_i:], el_hi[sp_i:], row_mask=is_np, overflow_last=False)
                    cc_b = np.where(i0 >= 0, i0, np.where(in_ >= 0, sp_i + in_, -1))
                elif name == "0pNp_nu":
                    assert nu_cc is not None
                    sp_i = _find_0p_np_split(el_lo)
                    i0 = _assign_1d_bins(nu_cc, el_lo[:sp_i], el_hi[:sp_i], row_mask=is_0p, overflow_last=False)
                    in_ = _assign_1d_bins(nu_cc, el_lo[sp_i:], el_hi[sp_i:], row_mask=is_np, overflow_last=False)
                    cc_b = np.where(i0 >= 0, i0, np.where(in_ >= 0, sp_i + in_, -1))
                elif name == "0pNp_Eavail":
                    assert e_avail_cc is not None
                    sp_i = _find_0p_np_split(el_lo)
                    i0 = _assign_1d_bins(e_avail_cc, el_lo[:sp_i], el_hi[:sp_i], row_mask=is_0p, overflow_last=False)
                    in_ = _assign_1d_bins(e_avail_cc, el_lo[sp_i:], el_hi[sp_i:], row_mask=is_np, overflow_last=False)
                    cc_b = np.where(i0 >= 0, i0, np.where(in_ >= 0, sp_i + in_, -1))
                elif name == "Kp":
                    in_ = _assign_1d_bins(
                        lead_kp, el_lo[1:], el_hi[1:], row_mask=is_np, overflow_last=overflow_1d_legacy
                    )
                    cc_b = np.where(is_0p, 0, np.where(in_ >= 0, 1 + in_, -1))
                elif name == "CosThetaP":
                    cc_b = _assign_1d_bins(cos_p, el_lo, el_hi, row_mask=is_np, overflow_last=False)
                elif name == "Pmult":
                    cc_b = np.minimum(n_p_35, 3).astype(np.int32)
                elif name == "0pNp_CosThetaMu_Emu":
                    if self.subrow_edges is None:
                        raise RuntimeError("subrow_edges from real_bins.txt required for 0pNp_CosThetaMu_Emu")
                    sr_lo = self.subrow_edges[lo:hi, 0]
                    sr_hi = self.subrow_edges[lo:hi, 1]
                    sp_i = _find_0p_np_split(sr_lo)
                    i0 = _assign_2d_bins(
                        cos_mu, e_mu, sr_lo[:sp_i], sr_hi[:sp_i], el_lo[:sp_i], el_hi[:sp_i], row_mask=is_0p
                    )
                    in_ = _assign_2d_bins(
                        cos_mu, e_mu, sr_lo[sp_i:], sr_hi[sp_i:], el_lo[sp_i:], el_hi[sp_i:], row_mask=is_np
                    )
                    cc_b = np.where(i0 >= 0, i0, np.where(in_ >= 0, sp_i + in_, -1))
                elif name == "0pNp_CosThetaP_Kp":
                    if self.subrow_edges is None:
                        raise RuntimeError("subrow_edges from real_bins.txt required for 0pNp_CosThetaP_Kp")
                    sr_lo = self.subrow_edges[lo:hi, 0]
                    sr_hi = self.subrow_edges[lo:hi, 1]
                    # PRD 110, 013006 Sec. III/VIII: [CosThetaP, Kp] signal is strictly Np (Kp > 35 MeV)
                    cc_b = _assign_2d_bins(cos_p, lead_kp, sr_lo, sr_hi, el_lo, el_hi, row_mask=is_np)
                elif name == "Xp_Emuon":
                    cc_b = _assign_1d_bins(e_mu, el_lo, el_hi, overflow_last=overflow_1d_legacy)
                elif name == "Xp_CosThetaMu":
                    cc_b = _assign_1d_bins(cos_mu, el_lo, el_hi, overflow_last=False)
                elif name == "Xp_CosThetaMu_Emu":
                    if self.subrow_edges is None:
                        raise RuntimeError("subrow_edges from real_bins.txt required for Xp_CosThetaMu_Emu")
                    sr_lo = self.subrow_edges[lo:hi, 0]
                    sr_hi = self.subrow_edges[lo:hi, 1]
                    cc_b = _assign_2d_bins(cos_mu, e_mu, sr_lo, sr_hi, el_lo, el_hi)
                elif name == "Xp_Eavail_CosThetaMu_Emu":
                    if self.row_edges is None or self.subrow_edges is None:
                        raise RuntimeError("row_edges/subrow_edges from real_bins.txt required for 3D block")
                    assert e_avail_cc is not None
                    r_lo = self.row_edges[lo:hi, 0]
                    r_hi = self.row_edges[lo:hi, 1]
                    sr_lo = self.subrow_edges[lo:hi, 0]
                    sr_hi = self.subrow_edges[lo:hi, 1]
                    cc_b = _assign_3d_bins(e_avail_cc, cos_mu, e_mu, r_lo, r_hi, sr_lo, sr_hi, el_lo, el_hi)
                else:
                    raise KeyError(name)
                b_idx[cc_rows] = cc_b.astype(np.int32)
            bin_idx_by_block[name] = b_idx

        meta = {
            "n_inc": n_inc,
            "is_cc_mask": is_cc_mask,
            "is_np_mask": is_np_mask,
            "e_nu_all": e_nu_all,
        }
        return bin_idx_by_block, meta

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray | None,
        *,
        initial_e_nu_gev: np.ndarray | None = None,
        bnb_e_edges: np.ndarray | None = None,
        block_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """Build exact inclusive per-event binary indicators across ALL ``N_inc`` input events.

        Supports all 14 blocks in ``ALL_BLOCKS``:
          - When ``block_names`` is omitted and ``initial_e_nu_gev`` is supplied, evaluates ALL 14 blocks
            (704 bins total).
          - When ``block_names`` and ``initial_e_nu_gev`` are both omitted, evaluates all 12 blocks that
            do not require incoming ``E_nu`` (all 7 1D blocks + ``0pNp_Eavail``, 2D, and 3D blocks).
          - When ``bnb_e_edges`` is supplied (requires ``initial_e_nu_gev``), also returns
            ``h_energy_inc`` ``(M_b, B)`` with ``sum_b h_energy_inc[m, b] == r_inc[m]`` to ``< 1e-15``
            for in-support energies across all requested blocks (including ``0pNp_Enu``).
        """
        if bnb_e_edges is not None and initial_e_nu_gev is None:
            raise ValueError("initial_e_nu_gev must be provided whenever bnb_e_edges is supplied")

        if block_names is None:
            if initial_e_nu_gev is not None:
                names: Tuple[str, ...] = ALL_14_BLOCKS
            else:
                names = tuple(b for b in ALL_14_BLOCKS if b not in BLOCKS_REQUIRING_ENU)
        else:
            names = tuple(block_names)

        bin_idx_by_block, meta = self._assign_block_bin_indices(
            final_pdg,
            final_p4,
            final_mask,
            block_names=names,
            initial_e_nu_gev=initial_e_nu_gev,
        )
        n_inc = int(meta["n_inc"])
        e_nu_all = meta["e_nu_all"]
        e_sparse: Optional[sp.csr_matrix] = (
            self._build_energy_sparse(e_nu_all, bnb_e_edges)
            if (e_nu_all is not None and bnb_e_edges is not None)
            else None
        )

        out: Dict[str, Dict[str, np.ndarray]] = {}
        for name in names:
            lo, hi = self._block_bounds(name)
            m_b = hi - lo
            b_idx = bin_idx_by_block[name]
            ind_inc = np.zeros((n_inc, m_b), dtype=np.float64)
            hit = np.flatnonzero(b_idx >= 0)
            if hit.size > 0:
                ind_inc[hit, b_idx[hit]] = 1.0
            r_inc = np.mean(ind_inc, axis=0) if n_inc > 0 else np.zeros(m_b, dtype=np.float64)
            entry: Dict[str, np.ndarray] = {
                "indicator": ind_inc,
                "r_inc": r_inc,
            }
            if e_sparse is not None:
                if n_inc > 0 and hit.size > 0:
                    sp_ind = sp.csr_matrix(
                        (np.ones(hit.size, dtype=np.float64), (b_idx[hit], hit)),
                        shape=(m_b, n_inc),
                    )
                    entry["h_energy_inc"] = np.asarray((sp_ind @ e_sparse).toarray(), dtype=np.float64) / float(n_inc)
                else:
                    entry["h_energy_inc"] = np.zeros((m_b, e_sparse.shape[1]), dtype=np.float64)
            out[name] = entry
        return out

    def event_inclusive_sparse_summary(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray | None,
        *,
        block_names: Sequence[str] = ALL_14_BLOCKS,
        weights: np.ndarray | None = None,
        initial_e_nu_gev: np.ndarray | None = None,
        bnb_e_edges: np.ndarray | None = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        """Memory-efficient sparse inclusive summary, energy histogram, and exact shared-event Kish covariance.

        Designed for large pools (e.g. ``524,288`` BNB events across all 14 blocks / 704 bins) without
        allocating dense ``(N_inc, 704)`` float64 matrices.
        """
        if bnb_e_edges is not None and initial_e_nu_gev is None:
            raise ValueError("initial_e_nu_gev must be provided whenever bnb_e_edges is supplied")
        names = tuple(block_names)
        if not names:
            raise ValueError("block_names must be non-empty")

        bin_idx_by_block, meta = self._assign_block_bin_indices(
            final_pdg,
            final_p4,
            final_mask,
            block_names=names,
            initial_e_nu_gev=initial_e_nu_gev,
        )
        n_inc = int(meta["n_inc"])
        if weights is None:
            w_pos = np.ones(n_inc, dtype=np.float64)
            is_unit = True
        else:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.shape != (n_inc,):
                raise ValueError(f"weights shape {w_arr.shape} != ({n_inc},)")
            w_pos = np.where(w_arr > 0.0, w_arr, 0.0)
            is_unit = False
        w_inc = float(np.sum(w_pos))
        if n_inc == 0 or w_inc <= 0.0:
            raise ValueError("Total inclusive weight sum must be strictly positive")
        w_tilde = w_pos / w_inc

        block_slices: Dict[str, slice] = {}
        row_parts: List[np.ndarray] = []
        col_parts: List[np.ndarray] = []
        offset = 0
        for name in names:
            lo, hi = self._block_bounds(name)
            m_b = hi - lo
            block_slices[name] = slice(offset, offset + m_b)
            b_idx = bin_idx_by_block[name]
            hit = np.flatnonzero(b_idx >= 0)
            if hit.size > 0:
                row_parts.append(hit.astype(np.int32))
                col_parts.append((offset + b_idx[hit]).astype(np.int32))
            offset += m_b
        n_tot = offset

        if row_parts:
            rows_all = np.concatenate(row_parts)
            cols_all = np.concatenate(col_parts)
            sp_ind = sp.csr_matrix(
                (np.ones(rows_all.size, dtype=np.float64), (rows_all, cols_all)),
                shape=(n_inc, n_tot),
            )
        else:
            sp_ind = sp.csr_matrix((n_inc, n_tot), dtype=np.float64)

        if is_unit:
            r_inc_joint = np.asarray(sp_ind.sum(axis=0), dtype=np.float64).reshape(-1) / float(n_inc)
        else:
            r_inc_joint = np.asarray(sp_ind.T @ w_tilde, dtype=np.float64).reshape(-1)
        r_inc_by_block = {name: r_inc_joint[sl].copy() for name, sl in block_slices.items()}

        cov_r_inc_joint: Optional[np.ndarray] = None
        if compute_kish_cov:
            if is_unit:
                gram = np.asarray((sp_ind.T @ sp_ind).toarray(), dtype=np.float64) / float(n_inc)
                cov_r_inc_joint = (gram - np.outer(r_inc_joint, r_inc_joint)) / float(n_inc)
            else:
                w2 = w_tilde * w_tilde
                w2_sum = float(np.sum(w2))
                sp_w2 = sp_ind.multiply(w2[:, None])
                gram = np.asarray((sp_ind.T @ sp_w2).toarray(), dtype=np.float64)
                w2_mean = np.asarray(sp_w2.sum(axis=0), dtype=np.float64).reshape(-1)
                cov_r_inc_joint = (
                    gram
                    - np.outer(w2_mean, r_inc_joint)
                    - np.outer(r_inc_joint, w2_mean)
                    + w2_sum * np.outer(r_inc_joint, r_inc_joint)
                )
            cov_r_inc_joint = 0.5 * (cov_r_inc_joint + cov_r_inc_joint.T)

        h_energy_joint: Optional[np.ndarray] = None
        h_energy_by_block: Optional[Dict[str, np.ndarray]] = None
        if bnb_e_edges is not None:
            e_nu_all = meta["e_nu_all"]
            assert e_nu_all is not None
            e_sparse = self._build_energy_sparse(e_nu_all, bnb_e_edges)
            if is_unit:
                h_energy_joint = np.asarray((sp_ind.T @ e_sparse).toarray(), dtype=np.float64) / float(n_inc)
            else:
                h_energy_joint = np.asarray(
                    (sp_ind.T @ e_sparse.multiply(w_tilde[:, None])).toarray(), dtype=np.float64
                )
            h_energy_by_block = {name: h_energy_joint[sl, :].copy() for name, sl in block_slices.items()}

        return {
            "block_names": names,
            "block_slices": block_slices,
            "n_events": n_inc,
            "w_inc": w_inc,
            "is_cc_mask": meta["is_cc_mask"],
            "is_np_mask": meta["is_np_mask"],
            "sparse_indicator": sp_ind,
            "r_inc_joint": r_inc_joint,
            "r_inc_by_block": r_inc_by_block,
            "cov_r_inc_joint": cov_r_inc_joint,
            "h_energy_inc_joint": h_energy_joint,
            "h_energy_inc_by_block": h_energy_by_block,
        }

    def evaluate_events_rate_shape(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray | None,
        *,
        mean_sigma_tot_1e38: float,
        weights: np.ndarray | None = None,
        initial_e_nu_gev: np.ndarray | None = None,
        block_names: Optional[Sequence[str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate inclusive BNB nu_mu-Ar40 events in full rate+shape units (``10^{-36} cm^2/Ar``).

        Given inclusive events (CC + NC) of total weight ``W_inc = sum(w_all)`` and flux-averaged
        inclusive cross section ``mean_sigma_tot_1e38`` (in ``10^{-38} cm^2/Ar``), computes for
        every requested block (default ``BLOCKS_1D`` when ``initial_e_nu_gev`` is omitted, or
        ``ALL_14_BLOCKS`` when ``initial_e_nu_gev`` is supplied):
            ``sigma_int_j = (0.01 * mean_sigma_tot_1e38) * (sum_{i in bin j} w_i) / W_inc``
            ``folded_diff = Ac_b @ (sigma_int / bw)``
        where ``bw`` is the phase-space volume for differential blocks, ``1`` for ``Pmult``, and
        the dimensionless bin-wise BNB flux fraction ``Phi_j / Phi_tot`` for ``0pNp_Enu``.
        """
        pdg = np.asarray(final_pdg, dtype=np.int64)
        n_ev = int(pdg.shape[0])
        if weights is None:
            w_all = np.ones(n_ev, dtype=np.float64)
        else:
            w_all = np.asarray(weights, dtype=np.float64)
            if w_all.shape != (n_ev,):
                raise ValueError(f"weights shape {w_all.shape} != ({n_ev},)")
        valid_w = w_all > 0.0
        w_pos = np.where(valid_w, w_all, 0.0)
        w_inc = float(np.sum(w_pos))
        if n_ev == 0 or w_inc <= 0.0:
            raise ValueError("Total inclusive weight sum must be strictly positive")

        if block_names is None:
            names: Tuple[str, ...] = ALL_14_BLOCKS if initial_e_nu_gev is not None else tuple(BLOCKS_1D.keys())
        else:
            names = tuple(block_names)

        bin_idx_by_block, meta = self._assign_block_bin_indices(
            final_pdg,
            final_p4,
            final_mask,
            block_names=names,
            initial_e_nu_gev=initial_e_nu_gev,
        )
        sigma_tot_1e36 = SIGMA_1E38_TO_1E36 * float(mean_sigma_tot_1e38)

        is_cc = meta["is_cc_mask"]
        is_cc_np = meta["is_np_mask"]
        w_cc_sum = float(np.sum(w_pos[is_cc]))
        w_np_sum = float(np.sum(w_pos[is_cc_np]))

        out: Dict[str, Dict[str, Any]] = {
            "_meta": {
                "n_events": n_ev,
                "n_cc": int(np.sum(is_cc & valid_w)),
                "w_inc": w_inc,
                "cc_frac": w_cc_sum / w_inc,
                "np_frac_cc": (w_np_sum / w_cc_sum) if w_cc_sum > 0.0 else 0.0,
                "np_frac_inc": w_np_sum / w_inc,
                "mean_sigma_tot_1e38": float(mean_sigma_tot_1e38),
                "sigma_tot_1e36": sigma_tot_1e36,
            }
        }
        for name in names:
            lo, hi = self._block_bounds(name)
            m_b = hi - lo
            b_idx = bin_idx_by_block[name]
            hit = b_idx >= 0
            if np.any(hit):
                r_inc = np.bincount(b_idx[hit], weights=w_pos[hit], minlength=m_b).astype(np.float64) / w_inc
            else:
                r_inc = np.zeros(m_b, dtype=np.float64)
            bw = self._block_widths(name, lo, hi)
            diff_true = (sigma_tot_1e36 * r_inc) / bw
            folded_diff = self.ac[lo:hi, lo:hi] @ diff_true
            blk_res = self._rate_shape_chi2_block(name, folded_diff)
            blk_res["r_inc"] = r_inc.tolist()
            blk_res["diff_true"] = diff_true.tolist()
            out[name] = blk_res
        return out


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    """Compute weighted quantiles for 1D arrays with strictly positive weights."""
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted) - 0.5 * w_sorted
    w_tot = float(np.sum(w_sorted))
    cdf = cdf / max(w_tot, 1e-30)
    return np.interp(np.asarray(probs, dtype=np.float64), cdf, v_sorted)


def evaluate_physics_guardrails(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray | None,
    initial_p4: np.ndarray | None = None,
    *,
    weights: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute exact inclusive event-channel breakdown and optional incoming E_nu guardrails.

    Channel definitions (ignoring inactive slots and nuclear remnants ``|pdg| >= 1e9``):
      - ``cc_frac``: events with at least one active ``mu^-`` (PDG 13).
      - ``nc_frac``: events with no active ``mu^-`` (``1 - cc_frac``).
      - ``cc0pi_frac``: CC events with zero mesons.
      - ``cc0pi_np_frac``: CC0pi events with >=1 proton having ``Kp > 35 MeV``.
      - ``cc1pip_frac``: CC events with exactly 1 ``pi^+`` (PDG 211) and no other mesons.
      - ``cc1pim_frac``: CC events with exactly 1 ``pi^-`` (PDG -211) and no other mesons.
      - ``cc1pi0_frac``: CC events with exactly 1 ``pi^0`` (PDG 111) and no other mesons.
      - ``cc_multipi_frac``: CC events with >=2 mesons (e.g. >=2 pions) or any other meson.
      - ``np_frac_cc``: fraction of CC events with >=1 proton having ``Kp > 35 MeV``.

    When ``initial_p4`` is provided with shape ``(N, 2, 4)`` (slot 0 = incoming projectile,
    ``[E, px, py, pz]``), also reports ``e_nu_mean``, ``e_nu_q10``, ``e_nu_q50``, ``e_nu_q90``,
    and a 10-bin ``e_nu`` shape histogram over ``[0.2, 3.0]`` GeV plus overflow ``>= 3.0`` GeV.
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    mask = (pdg != 0) if final_mask is None else np.asarray(final_mask, dtype=bool)
    if mask.shape != pdg.shape:
        raise ValueError(f"final_mask shape {mask.shape} != final_pdg shape {pdg.shape}")

    if weights is None:
        w_all = np.ones(n_ev, dtype=np.float64)
    else:
        w_all = np.asarray(weights, dtype=np.float64)
        if w_all.shape != (n_ev,):
            raise ValueError(f"weights shape {w_all.shape} != ({n_ev},)")

    valid_w = w_all > 0.0
    w_pos = np.where(valid_w, w_all, 0.0)
    w_tot = float(np.sum(w_pos))

    if n_ev == 0 or w_tot <= 0.0:
        out: Dict[str, Any] = {
            "n_events": n_ev,
            "n_cc": 0,
            "cc_frac": float("nan"),
            "nc_frac": float("nan"),
            "cc0pi_frac": float("nan"),
            "cc0pi_np_frac": float("nan"),
            "cc1pip_frac": float("nan"),
            "cc1pim_frac": float("nan"),
            "cc1pi0_frac": float("nan"),
            "cc_multipi_frac": float("nan"),
            "np_frac_cc": float("nan"),
        }
        if initial_p4 is not None:
            edges = np.linspace(0.2, 3.0, 11, dtype=np.float64)
            out.update({
                "e_nu_mean": float("nan"),
                "e_nu_q10": float("nan"),
                "e_nu_q50": float("nan"),
                "e_nu_q90": float("nan"),
                "e_nu_hist_edges": edges.tolist(),
                "e_nu_hist_shape": [float("nan")] * 11,
                "e_nu_overflow_frac": float("nan"),
                "e_nu_underflow_frac": float("nan"),
            })
        return out

    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    is_cc = np.any(active & (pdg == MUON_PDG), axis=1)
    is_nc = ~is_cc

    is_meson = active & is_meson_pdg_array(pdg)
    n_meson = np.sum(is_meson, axis=1)
    n_pip = np.sum(active & (pdg == 211), axis=1)
    n_pim = np.sum(active & (pdg == -211), axis=1)
    n_pi0 = np.sum(active & (pdg == 111), axis=1)

    is_cc0pi = is_cc & (n_meson == 0)
    is_cc1pip = is_cc & (n_pip == 1) & (n_meson == 1)
    is_cc1pim = is_cc & (n_pim == 1) & (n_meson == 1)
    is_cc1pi0 = is_cc & (n_pi0 == 1) & (n_meson == 1)
    is_cc_multipi = is_cc & (~is_cc0pi) & (~is_cc1pip) & (~is_cc1pim) & (~is_cc1pi0)

    p3 = p4[..., 1:4]
    pmag = np.linalg.norm(p3, axis=-1)
    is_p = active & (pdg == PROTON_PDG)
    ke_p = np.where(
        is_p,
        np.sqrt(pmag * pmag + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
        -1.0,
    )
    has_np = np.sum(ke_p > PROTON_KE_THRESH_GEV, axis=1) >= 1
    is_cc0pi_np = is_cc0pi & has_np

    w_cc = float(np.sum(w_pos[is_cc]))
    out = {
        "n_events": n_ev,
        "n_cc": int(np.sum(is_cc & valid_w)),
        "cc_frac": w_cc / w_tot,
        "nc_frac": float(np.sum(w_pos[is_nc])) / w_tot,
        "cc0pi_frac": float(np.sum(w_pos[is_cc0pi])) / w_tot,
        "cc0pi_np_frac": float(np.sum(w_pos[is_cc0pi_np])) / w_tot,
        "cc1pip_frac": float(np.sum(w_pos[is_cc1pip])) / w_tot,
        "cc1pim_frac": float(np.sum(w_pos[is_cc1pim])) / w_tot,
        "cc1pi0_frac": float(np.sum(w_pos[is_cc1pi0])) / w_tot,
        "cc_multipi_frac": float(np.sum(w_pos[is_cc_multipi])) / w_tot,
        "np_frac_cc": (float(np.sum(w_pos[is_cc & has_np])) / w_cc) if w_cc > 0.0 else float("nan"),
    }

    if initial_p4 is not None:
        init_arr = np.asarray(initial_p4, dtype=np.float64)
        if init_arr.ndim == 3 and init_arr.shape[0] == n_ev and init_arr.shape[1] >= 1 and init_arr.shape[2] == 4:
            e_nu = init_arr[:, 0, 0]
        elif init_arr.ndim == 2 and init_arr.shape == (n_ev, 4):
            e_nu = init_arr[:, 0]
        else:
            raise ValueError(
                f"Expected initial_p4 with shape ({n_ev}, 2, 4) or ({n_ev}, 4), got {init_arr.shape}"
            )

        e_valid = e_nu[valid_w]
        w_valid = w_pos[valid_w]
        e_mean = float(np.sum(w_valid * e_valid) / w_tot)
        if weights is None:
            q10, q50, q90 = [float(v) for v in np.quantile(e_valid, [0.10, 0.50, 0.90])]
        else:
            q10, q50, q90 = [float(v) for v in _weighted_quantiles(e_valid, w_valid, [0.10, 0.50, 0.90])]

        edges = np.linspace(0.2, 3.0, 11, dtype=np.float64)
        hist_10 = np.zeros(10, dtype=np.float64)
        for j in range(10):
            m = (e_valid >= edges[j]) & (e_valid < edges[j + 1])
            if np.any(m):
                hist_10[j] = float(np.sum(w_valid[m]))
        overflow_w = float(np.sum(w_valid[e_valid >= edges[-1]]))
        underflow_w = float(np.sum(w_valid[e_valid < edges[0]]))
        hist_11 = np.concatenate([hist_10, [overflow_w]])
        in_range_w = float(np.sum(hist_11))
        hist_shape = (hist_11 / in_range_w) if in_range_w > 0.0 else np.full(11, np.nan, dtype=np.float64)

        out.update({
            "e_nu_mean": e_mean,
            "e_nu_q10": q10,
            "e_nu_q50": q50,
            "e_nu_q90": q90,
            "e_nu_hist_edges": edges.tolist(),
            "e_nu_hist_shape": hist_shape.tolist(),
            "e_nu_overflow_frac": overflow_w / w_tot,
            "e_nu_underflow_frac": underflow_w / w_tot,
        })

    return out
