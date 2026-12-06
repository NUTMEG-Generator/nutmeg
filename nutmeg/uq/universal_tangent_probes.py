"""Formula-Free Universal Tangent-Basis Probe Builders (112D = 16 z' + 32 C + 64 K).

Promotes the validated Step 2C/2D ``univ_exp_enu_rff`` (Option 2+3) recipe from
``scripts/explore_universal_enu_extrapolation.py`` into the production UQ release
pipeline without introducing any hand-crafted domain-physics formulas
(no ``domega``, ``omega``, ``q3``, ``Q^2``, or ``W`` expressions in discovery).

Why 112D (``n_k = 64``, ``univ_exp_enu_rff``) replaces legacy 80D (``n_k = 32``):
  - Flux-integrated lab-histogram probes alone (``V80_exp`` / ``release_cov``) suffer
    a 2.0x-2.6x blind spot to narrow 2D ``(omega, q3)`` quasielastic peak shifts.
  - Combining fit-half-only PCA blocks from:
      1. ``exp120`` flux-blind 1D+2D experimental lab histograms (48 PCA probes),
      2. generic topology-stratified raw ``(E_nu, p_lep, cos_lep)`` & ``(E_nu, E_avail)``
         quantile cells (56 PCA probes), and
      3. topology-stratified multi-scale Block-ANOVA Random Fourier Features on raw
         N-body particle kinematics (24 PCA probes)
    produces a 128-probe matrix whose top ``n_k = 64`` Fisher-SVD directions double
    pure QE peak-position sensitivity (``16.3 -> 32.6 MeV/sigma``), recover ``94%``
    of a hand-crafted physics oracle on Delta(1232) invariant mass, and power both
    multi-step Riemannian geodesic extrapolation and 112D Chimera physics surgery.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

M_PROTON: float = 0.93827208816
M_NEUTRON: float = 0.93956542052
M_PION_CH: float = 0.13957039
M_PION_0: float = 0.1349768

DEFAULT_TANGENT_BASIS_RECIPE: str = "univ_exp_enu_rff"
DEFAULT_TANGENT_N_Z: int = 16
DEFAULT_TANGENT_N_C: int = 32
DEFAULT_TANGENT_N_K: int = 64
DEFAULT_TANGENT_DIM: int = DEFAULT_TANGENT_N_Z + DEFAULT_TANGENT_N_C + DEFAULT_TANGENT_N_K

SUPPORTED_TANGENT_BASIS_RECIPES: Tuple[str, ...] = (
    "univ_exp_enu_rff",
    "univ_enu_cells",
    "exp120",
    "rff_anova",
    "rff_raw",
    "release_cov",
)

# Standard Stream-A energy bands [0.10, 9.0) GeV; automatically extended when e_nu > 9.5 GeV.
DEFAULT_ENU_BANDS_9GEV: Tuple[Tuple[float, float], ...] = (
    (0.10, 0.80),
    (0.80, 1.40),
    (1.40, 2.40),
    (2.40, 9.00),
)
DEFAULT_ENU_BANDS_50GEV: Tuple[Tuple[float, float], ...] = (
    (0.10, 0.80),
    (0.80, 1.40),
    (1.40, 2.40),
    (2.40, 9.00),
    (9.00, 20.00),
    (20.00, 50.50),
)

RAW_KINEMATICS_KEYS: Tuple[str, ...] = (
    "e_nu",
    "has_cc",
    "e_lep",
    "p_lep",
    "cos_lep",
    "p_p1",
    "cos_p1",
    "t_p1",
    "dpt",
    "dalpha_t",
    "dphi_t",
    "t_pi1",
    "cos_pi1",
    "n_p",
    "n_n",
    "n_pip",
    "n_pim",
    "n_pi0",
    "n_pi",
    "n_gam",
    "rem_exc",
    "e_avail",
)


def _infer_cc_lepton_pdg(initial_pdg: Optional[np.ndarray], cc_pdg: Optional[int] = None) -> int:
    if cc_pdg is not None:
        return int(cc_pdg)
    if initial_pdg is None or np.asarray(initial_pdg).size == 0:
        return 13
    nu_pdg = int(np.asarray(initial_pdg).reshape(-1, np.asarray(initial_pdg).shape[-1])[0, 0])
    mapping = {14: 13, -14: -13, 12: 11, -12: -11, 16: 15, -16: -15}
    return mapping.get(nu_pdg, 13)


def extract_kinematics_from_lab_arrays(
    final_p4: np.ndarray,
    final_pdg: np.ndarray,
    final_mask: np.ndarray,
    initial_p4: np.ndarray,
    *,
    initial_pdg: Optional[np.ndarray] = None,
    remnant_fields: Optional[Mapping[str, np.ndarray]] = None,
    cc_pdg: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Extract raw per-event lab kinematics needed for universal tangent-basis probes.

    Matches the exact unit and sign conventions of ``explore_zprime_physics_step2.extract_event_kinematics``
    (GeV for energies/momenta, degrees for ``dalpha_t``/``dphi_t``) using only raw lab 4-momenta,
    PDG codes, multiplicities, and remnant excitation (zero QE/resonance formulas).
    """
    p4_lab = np.asarray(final_p4, dtype=np.float64)
    pdg = np.asarray(final_pdg, dtype=np.int64)
    valid = np.asarray(final_mask, dtype=bool)
    ip4 = np.asarray(initial_p4, dtype=np.float64)
    if p4_lab.ndim != 3 or p4_lab.shape[2] != 4:
        raise ValueError(f"final_p4 must have shape [N, M, 4], got {p4_lab.shape}")

    n_ev = int(p4_lab.shape[0])
    ar = np.arange(n_ev)
    p_nu = ip4[:, 0, :] if ip4.ndim == 3 else ip4
    e_nu = p_nu[:, 0].astype(np.float64)
    p_nu_vec = p_nu[:, 1:4].astype(np.float64)
    p_nu_norm = np.maximum(np.linalg.norm(p_nu_vec, axis=-1), 1e-12)
    p_nu_hat = p_nu_vec / p_nu_norm[:, None]

    lep_pdg = _infer_cc_lepton_pdg(initial_pdg, cc_pdg)
    non_rem = valid & (np.abs(pdg) < 1_000_000_000)

    is_cc_slot = non_rem & (pdg == lep_pdg)
    has_cc = is_cc_slot.any(axis=1)
    e_slot = p4_lab[..., 0]
    idx_cc = np.argmax(np.where(is_cc_slot, e_slot, -1.0), axis=1)
    lep_p4 = np.where(has_cc[:, None], p4_lab[ar, idx_cc], 0.0)
    e_lep = lep_p4[:, 0]
    p_lep_vec = lep_p4[:, 1:4]
    p_lep = np.linalg.norm(p_lep_vec, axis=-1)
    cos_lep = np.where(has_cc & (p_lep > 1e-9), (p_lep_vec * p_nu_hat).sum(-1) / np.maximum(p_lep, 1e-9), np.nan)

    is_p = non_rem & (pdg == 2212)
    is_n = non_rem & (pdg == 2112)
    is_pip = non_rem & (pdg == 211)
    is_pim = non_rem & (pdg == -211)
    is_pi0 = non_rem & (pdg == 111)
    is_gam = non_rem & (pdg == 22)
    is_pi = is_pip | is_pim | is_pi0

    n_p = is_p.sum(axis=1).astype(np.float64)
    n_n = is_n.sum(axis=1).astype(np.float64)
    n_pip = is_pip.sum(axis=1).astype(np.float64)
    n_pim = is_pim.sum(axis=1).astype(np.float64)
    n_pi0 = is_pi0.sum(axis=1).astype(np.float64)
    n_pi = is_pi.sum(axis=1).astype(np.float64)
    n_gam = is_gam.sum(axis=1).astype(np.float64)

    p_mag = np.linalg.norm(p4_lab[..., 1:4], axis=-1)
    has_p = n_p >= 1.0
    idx_p = np.argmax(np.where(is_p, p_mag, -1.0), axis=1)
    p4_p1 = np.where(has_p[:, None], p4_lab[ar, idx_p], 0.0)
    p_p1_vec = p4_p1[:, 1:4]
    p_p1 = np.where(has_p, np.linalg.norm(p_p1_vec, axis=-1), np.nan)
    t_p1 = np.where(has_p, np.maximum(p4_p1[:, 0] - M_PROTON, 0.0), np.nan)
    cos_p1 = np.where(has_p & (p_p1 > 1e-9), (p_p1_vec * p_nu_hat).sum(-1) / np.maximum(p_p1, 1e-9), np.nan)

    pt_l = p_lep_vec - ((p_lep_vec * p_nu_hat).sum(-1, keepdims=True)) * p_nu_hat
    pt_p = p_p1_vec - ((p_p1_vec * p_nu_hat).sum(-1, keepdims=True)) * p_nu_hat
    dpt_vec = pt_l + pt_p
    dpt = np.where(has_cc & has_p, np.linalg.norm(dpt_vec, axis=-1), np.nan)
    pt_l_n = np.linalg.norm(pt_l, axis=-1)
    pt_p_n = np.linalg.norm(pt_p, axis=-1)
    cos_at = np.clip(((-pt_l * dpt_vec).sum(-1)) / np.maximum(pt_l_n * np.maximum(dpt, 1e-9), 1e-9), -1.0, 1.0)
    dalpha_t = np.where(has_cc & has_p & (pt_l_n > 1e-6) & (dpt > 1e-6), np.degrees(np.arccos(cos_at)), np.nan)
    cos_ph = np.clip(((-pt_l * pt_p).sum(-1)) / np.maximum(pt_l_n * pt_p_n, 1e-9), -1.0, 1.0)
    dphi_t = np.where(has_cc & has_p & (pt_l_n > 1e-6) & (pt_p_n > 1e-6), np.degrees(np.arccos(cos_ph)), np.nan)

    has_pi = n_pi >= 1.0
    idx_pi = np.argmax(np.where(is_pi, p_mag, -1.0), axis=1)
    p4_pi1 = np.where(has_pi[:, None], p4_lab[ar, idx_pi], 0.0)
    pdg_pi1 = np.where(has_pi, pdg[ar, idx_pi], 0)
    m_pi1 = np.where(pdg_pi1 == 111, M_PION_0, M_PION_CH)
    t_pi1 = np.where(has_pi, np.maximum(p4_pi1[:, 0] - m_pi1, 0.0), np.nan)
    p_pi1 = np.linalg.norm(p4_pi1[:, 1:4], axis=-1)
    cos_pi1 = np.where(has_pi & (p_pi1 > 1e-9), (p4_pi1[:, 1:4] * p_nu_hat).sum(-1) / np.maximum(p_pi1, 1e-9), np.nan)

    rem_exc = np.zeros(n_ev, dtype=np.float64)
    if remnant_fields is not None:
        if "rem_exc" in remnant_fields:
            rem_exc = np.maximum(np.asarray(remnant_fields["rem_exc"], dtype=np.float64), 0.0)
        elif "remnant_mass" in remnant_fields and "remnant_floor" in remnant_fields:
            rm = np.asarray(remnant_fields["remnant_mass"], dtype=np.float64)
            rf = np.asarray(remnant_fields["remnant_floor"], dtype=np.float64)
            rv = np.asarray(remnant_fields.get("remnant_variable", np.ones(n_ev, dtype=bool)), dtype=bool)
            rem_exc = np.where(rv, np.maximum(rm - rf, 0.0), 0.0)

    t_all_p = np.where(is_p, np.maximum(e_slot - M_PROTON, 0.0), 0.0).sum(axis=1)
    t_all_pic = np.where(is_pip | is_pim, np.maximum(e_slot - M_PION_CH, 0.0), 0.0).sum(axis=1)
    e_all_em = np.where(is_pi0 | is_gam, np.maximum(e_slot, 0.0), 0.0).sum(axis=1)
    e_avail = t_all_p + t_all_pic + e_all_em

    return dict(
        e_nu=e_nu,
        has_cc=has_cc,
        e_lep=e_lep,
        p_lep=p_lep,
        cos_lep=cos_lep,
        p_p1=p_p1,
        cos_p1=cos_p1,
        t_p1=t_p1,
        dpt=dpt,
        dalpha_t=dalpha_t,
        dphi_t=dphi_t,
        t_pi1=t_pi1,
        cos_pi1=cos_pi1,
        n_p=n_p,
        n_n=n_n,
        n_pip=n_pip,
        n_pim=n_pim,
        n_pi0=n_pi0,
        n_pi=n_pi,
        n_gam=n_gam,
        rem_exc=rem_exc,
        e_avail=e_avail,
    )


def _pca_compress_block(H: np.ndarray, n_fit: int, n_keep: int) -> np.ndarray:
    """Fit-half-only PCA compression of a probe block to unit-variance orthogonal columns."""
    if H.ndim != 2 or H.shape[1] == 0:
        return np.zeros((H.shape[0], 0), dtype=np.float64)
    nf = int(n_fit)
    Hc = H - H[:nf].mean(axis=0, keepdims=True)
    sd = np.std(Hc[:nf], axis=0, keepdims=True)
    keep_c = sd[0] > 1e-8
    if not np.any(keep_c):
        return np.zeros((H.shape[0], 0), dtype=np.float64)
    Hc = Hc[:, keep_c] / sd[:, keep_c]
    _, sv, Vt = np.linalg.svd(Hc[:nf], full_matrices=False)
    k = min(int(n_keep), int(np.sum(sv > 1e-6 * max(float(sv[0]), 1e-30))))
    if k <= 0:
        return np.zeros((H.shape[0], 0), dtype=np.float64)
    P = Hc @ Vt[:k].T
    P = P - P[:nf].mean(axis=0, keepdims=True)
    P = P / np.maximum(P[:nf].std(axis=0, keepdims=True), 1e-8)
    return P.astype(np.float64)


def build_exp120_probes(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: Optional[int] = None,
    seed: int = 20261204,
) -> np.ndarray:
    """High-rank strictly flux-blind (E_nu-blind) 1D+2D experimental lab histograms (up to 96 PCA probes)."""
    _ = seed
    n_ev = int(len(kin["e_nu"]))
    nf = (n_ev // 2) if n_fit is None else int(n_fit)
    if not (1 <= nf <= n_ev):
        raise ValueError(f"n_fit={nf} out of bounds for N={n_ev}")

    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    n_pi = np.asarray(kin["n_pi"], dtype=np.float64)
    n_p = np.asarray(kin["n_p"], dtype=np.float64)
    cc0pi = has_cc & (n_pi == 0)
    cc0pi_p = cc0pi & (n_p >= 1)
    cc1pi = has_cc & (n_pi == 1)

    cols: List[np.ndarray] = []

    def add_1d(mask: np.ndarray, x: np.ndarray, edges: Sequence[float]) -> None:
        xv = np.asarray(x, dtype=np.float64)
        m = mask & np.isfinite(xv)
        for lo, hi in zip(edges[:-1], edges[1:]):
            ind = (m & (xv >= lo) & (xv < hi)).astype(np.float64)
            if ind[:nf].mean() > 5e-4:
                cols.append(ind - ind[:nf].mean())

    def add_2d(mask: np.ndarray, x: np.ndarray, ex: Sequence[float], y: np.ndarray, ey: Sequence[float]) -> None:
        xv = np.asarray(x, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        m = mask & np.isfinite(xv) & np.isfinite(yv)
        for x0, x1 in zip(ex[:-1], ex[1:]):
            mx = m & (xv >= x0) & (xv < x1)
            for y0, y1 in zip(ey[:-1], ey[1:]):
                ind = (mx & (yv >= y0) & (yv < y1)).astype(np.float64)
                if ind[:nf].mean() > 8e-4:
                    cols.append(ind - ind[:nf].mean())

    add_1d(cc0pi, kin["p_lep"], [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.05, 1.3, 1.65, 2.1, 2.8, 4.0, 10.0, 50.0])
    add_1d(cc0pi, kin["cos_lep"], [-1.0, -0.4, 0.0, 0.3, 0.55, 0.72, 0.84, 0.91, 0.96, 1.01])
    add_1d(cc0pi_p, kin["p_p1"], [0.2, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.6, 2.2, 5.0])
    add_1d(cc0pi_p, kin["cos_p1"], [-1.0, -0.2, 0.2, 0.5, 0.72, 0.86, 0.94, 1.01])
    add_1d(cc0pi_p, kin["dpt"], [0.0, 0.08, 0.16, 0.24, 0.34, 0.48, 0.68, 1.0, 2.0])
    add_1d(cc0pi_p, kin["dalpha_t"], [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.1])
    add_1d(has_cc, kin["e_avail"], [0.0, 0.1, 0.22, 0.38, 0.6, 0.9, 1.35, 2.0, 3.2, 8.0, 50.0])
    add_1d(cc1pi, kin["t_pi1"], [0.0, 0.08, 0.16, 0.26, 0.42, 0.7, 1.2, 2.5, 10.0])

    add_2d(cc0pi, kin["p_lep"], [0.15, 0.5, 0.85, 1.35, 2.8, 50.0], kin["cos_lep"], [-1.0, 0.35, 0.72, 0.9, 1.01])
    add_2d(cc0pi_p, kin["p_p1"], [0.25, 0.55, 0.85, 1.6, 5.0], kin["cos_p1"], [-1.0, 0.35, 0.75, 1.01])
    add_2d(cc0pi_p, kin["dpt"], [0.0, 0.18, 0.35, 0.7, 2.0], kin["dalpha_t"], [0.0, 60.0, 120.0, 180.1])

    for cond in [
        has_cc,
        cc0pi,
        cc0pi & (n_p == 0),
        cc0pi & (n_p == 1),
        cc0pi & (n_p >= 2),
        cc1pi & (np.asarray(kin["n_pip"]) == 1),
        cc1pi & (np.asarray(kin["n_pi0"]) == 1),
        has_cc & (n_pi >= 2),
        cc0pi & (np.asarray(kin["n_n"]) >= 1),
        cc0pi & (np.asarray(kin["n_gam"]) >= 1),
    ]:
        ind = np.asarray(cond, dtype=np.float64)
        if ind[:nf].std() > 1e-8:
            cols.append(ind - ind[:nf].mean())

    if not cols:
        raise ValueError("build_exp120_probes found zero populated histogram columns on fit-half")

    H = np.stack(cols, axis=1)
    P = _pca_compress_block(H, nf, 96)
    return P.astype(np.float32)


def build_raw_enu_cells(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: int,
    e_bands: Optional[Sequence[Tuple[float, float]]] = None,
) -> np.ndarray:
    """Generic formula-free topology-stratified 2D/3D cells of raw (E_nu, p_lep, cos_lep) & (E_nu, E_avail).

    Uses ZERO derived physics variables (no omega, q3, domega, Q^2, W, or STVs).
    Automatically extends energy bands above 9 GeV when high-energy (up to 50 GeV) rows exist.
    """
    e_nu = np.asarray(kin["e_nu"], dtype=np.float64)
    p_lep = np.asarray(kin["p_lep"], dtype=np.float64)
    cos_l = np.asarray(kin["cos_lep"], dtype=np.float64)
    e_av = np.asarray(kin["e_avail"], dtype=np.float64)
    p_p1 = np.asarray(kin["p_p1"], dtype=np.float64)
    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    n_pi = np.asarray(kin["n_pi"], dtype=np.float64)
    n_p = np.asarray(kin["n_p"], dtype=np.float64)
    cc0pi = has_cc & (n_pi == 0)
    cc1pi = has_cc & (n_pi == 1)

    nf = int(n_fit)
    if e_bands is None:
        max_e_fit = float(np.nanmax(e_nu[:nf])) if nf > 0 else 0.0
        bands = DEFAULT_ENU_BANDS_50GEV if max_e_fit > 9.5 else DEFAULT_ENU_BANDS_9GEV
    else:
        bands = tuple((float(lo), float(hi)) for lo, hi in e_bands)

    cols: List[np.ndarray] = []

    def add_2d_quantile_grid(mask: np.ndarray, x: np.ndarray, nx: int, y: np.ndarray, ny: int) -> None:
        m_fit = mask[:nf] & np.isfinite(x[:nf]) & np.isfinite(y[:nf])
        if int(m_fit.sum()) < 40:
            return
        ex = np.quantile(x[:nf][m_fit], np.linspace(0.0, 1.0, nx + 1))
        ey = np.quantile(y[:nf][m_fit], np.linspace(0.0, 1.0, ny + 1))
        ex[0] -= 1e-6
        ex[-1] += 1e-6
        ey[0] -= 1e-6
        ey[-1] += 1e-6
        m_all = mask & np.isfinite(x) & np.isfinite(y)
        for ix in range(nx):
            mx = m_all & (x >= ex[ix]) & (x < ex[ix + 1])
            for iy in range(ny):
                ind = (mx & (y >= ey[iy]) & (y < ey[iy + 1])).astype(np.float64)
                if ind[:nf].mean() > 3e-4:
                    cols.append(ind - ind[:nf].mean())

    def add_1d_quantile_grid(mask: np.ndarray, x: np.ndarray, nx: int) -> None:
        m_fit = mask[:nf] & np.isfinite(x[:nf])
        if int(m_fit.sum()) < 30:
            return
        ex = np.quantile(x[:nf][m_fit], np.linspace(0.0, 1.0, nx + 1))
        ex[0] -= 1e-6
        ex[-1] += 1e-6
        m_all = mask & np.isfinite(x)
        for ix in range(nx):
            ind = (m_all & (x >= ex[ix]) & (x < ex[ix + 1])).astype(np.float64)
            if ind[:nf].mean() > 3e-4:
                cols.append(ind - ind[:nf].mean())

    for elo, ehi in bands:
        em = (e_nu >= elo) & (e_nu < ehi)
        add_2d_quantile_grid(cc0pi & em, p_lep, 6, cos_l, 4)
        add_1d_quantile_grid(cc0pi & em, e_av, 5)
        add_1d_quantile_grid(cc0pi & (n_p >= 1) & em, p_p1, 4)
        add_2d_quantile_grid(cc1pi & em, p_lep, 4, cos_l, 3)
        add_1d_quantile_grid(cc1pi & em, e_av, 4)

    if not cols:
        raise ValueError("build_raw_enu_cells produced zero populated cells on fit-half")
    return np.stack(cols, axis=1)


def build_topo_stratified_rff(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: int,
    seed: int = 20261225,
) -> np.ndarray:
    """Topology-stratified Block-ANOVA RFFs on raw N-body particle kinematics (ZERO domain formulas)."""
    nf = int(n_fit)
    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    n_pi = np.asarray(kin["n_pi"], dtype=np.float64)
    n_p = np.asarray(kin["n_p"], dtype=np.float64)
    cc0pi = has_cc & (n_pi == 0)
    cc0pi_p = cc0pi & (n_p >= 1)
    cc1pi = has_cc & (n_pi == 1)

    e_nu = np.asarray(kin["e_nu"], dtype=np.float64)
    e_hi_clip = 55.0 if (nf > 0 and float(np.nanmax(e_nu[:nf])) > 9.5) else 10.0

    p_lep = np.nan_to_num(np.asarray(kin["p_lep"], dtype=np.float64), nan=0.0)
    cos_l = np.nan_to_num(np.asarray(kin["cos_lep"], dtype=np.float64), nan=0.0)
    sin_l = np.sqrt(np.clip(1.0 - cos_l * cos_l, 0.0, 1.0))
    pz_l, pt_l = p_lep * cos_l, p_lep * sin_l
    e_l = np.nan_to_num(np.asarray(kin["e_lep"], dtype=np.float64), nan=0.0)

    p_p = np.nan_to_num(np.asarray(kin["p_p1"], dtype=np.float64), nan=0.0)
    cos_p = np.nan_to_num(np.asarray(kin["cos_p1"], dtype=np.float64), nan=0.0)
    sin_p = np.sqrt(np.clip(1.0 - cos_p * cos_p, 0.0, 1.0))
    pz_p, pt_p = p_p * cos_p, p_p * sin_p
    t_p = np.nan_to_num(np.asarray(kin["t_p1"], dtype=np.float64), nan=0.0)
    dphi_rad = np.radians(np.nan_to_num(np.asarray(kin["dphi_t"], dtype=np.float64), nan=90.0))
    cos_dphi = np.where(cc0pi_p, np.cos(dphi_rad), 0.0)

    t_pi = np.nan_to_num(np.asarray(kin["t_pi1"], dtype=np.float64), nan=0.0)
    cos_pi = np.nan_to_num(np.asarray(kin["cos_pi1"], dtype=np.float64), nan=0.0)
    p_pi = np.sqrt(np.maximum(t_pi * (t_pi + 2.0 * M_PION_CH), 0.0))
    pz_pi = p_pi * cos_pi
    pt_pi = p_pi * np.sqrt(np.clip(1.0 - cos_pi * cos_pi, 0.0, 1.0))

    raw_feats = np.stack(
        [
            np.log(np.clip(e_nu, 0.1, e_hi_clip)),
            e_l,
            pt_l,
            pz_l,
            t_p,
            pt_p,
            pz_p,
            cos_dphi,
            t_pi,
            pt_pi,
            pz_pi,
            np.log1p(np.maximum(np.asarray(kin["rem_exc"], dtype=np.float64), 0.0)),
            n_p,
            np.asarray(kin["n_n"], dtype=np.float64),
            np.log1p(np.maximum(np.asarray(kin["e_avail"], dtype=np.float64), 0.0)),
        ],
        axis=1,
    ).astype(np.float64)

    rng = np.random.default_rng(seed)
    block_specs = [
        (cc0pi, [0, 1, 2, 3], 24),
        (cc0pi_p, [0, 2, 3, 4, 5, 6, 7], 24),
        (cc1pi, [0, 1, 3, 8, 9, 10], 16),
        (cc0pi, [0, 11, 12, 13, 14], 12),
    ]
    blocks: List[np.ndarray] = []
    for mask, cols, m_tot in block_specs:
        m_fit = mask[:nf]
        if int(m_fit.sum()) < 20:
            continue
        Xb_raw = raw_feats[:, cols]
        med = np.median(Xb_raw[:nf][m_fit], axis=0, keepdims=True)
        iqr = np.quantile(Xb_raw[:nf][m_fit], 0.75, axis=0, keepdims=True) - np.quantile(
            Xb_raw[:nf][m_fit], 0.25, axis=0, keepdims=True
        )
        sd = np.std(Xb_raw[:nf][m_fit], axis=0, keepdims=True)
        sc = np.where(iqr > 1e-4, iqr / 1.349, np.maximum(sd, 1e-4))
        Xb = 3.5 * np.tanh((Xb_raw - med) / (3.5 * sc))
        Db = len(cols)
        m1 = m_tot // 3
        m2 = m_tot // 3
        m3 = m_tot - m1 - m2
        for inv_len, mc in [(0.40, m1), (1.00, m2), (2.20, m3)]:
            W = rng.standard_normal((Db, mc)) * (inv_len / math.sqrt(Db)) * math.sqrt(2.5)
            b = rng.uniform(0.0, 2.0 * math.pi, size=(1, mc))
            F = np.cos(Xb @ W + b)
            F_mean = F[:nf][m_fit].mean(axis=0, keepdims=True)
            Fm = np.where(mask[:, None], F - F_mean, 0.0)
            blocks.append(Fm)
    if not blocks:
        raise ValueError("build_topo_stratified_rff found zero populated topology masks on fit-half")
    return np.hstack(blocks)


def build_universal_enu_probes(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: Optional[int] = None,
    recipe: str = DEFAULT_TANGENT_BASIS_RECIPE,
    seed_exp: int = 20261204,
    seed_rff: int = 20261225,
    e_bands: Optional[Sequence[Tuple[float, float]]] = None,
) -> np.ndarray:
    """Assemble equalized formula-free universal probe matrix (strictly fit-half calibrated).

    Supported recipes:
      - ``univ_exp_enu_rff`` (promoted 112D default): 48 ``exp120`` PCA + 56 raw ``E_nu``-cell PCA
        + 24 topology-stratified Block-ANOVA RFF PCA = 128 equalized probes (zero domain formulas).
      - ``univ_enu_cells``: 64 ``exp120`` PCA + 64 raw ``E_nu``-cell PCA = 128 probes.
      - ``exp120``: up to 96 flux-blind lab-histogram PCA probes.
      - ``rff_anova``: up to 76 topology-stratified Block-ANOVA RFF probes.
    """
    n_ev = int(len(kin["e_nu"]))
    nf = n_ev if n_fit is None else int(n_fit)
    if not (1 <= nf <= n_ev):
        raise ValueError(f"n_fit={nf} out of bounds for N={n_ev}")

    rec = str(recipe).strip().lower()
    if rec == "univ_exp_enu_rff":
        P_exp = build_exp120_probes(kin, n_fit=nf, seed=seed_exp).astype(np.float64)
        H_enu = build_raw_enu_cells(kin, n_fit=nf, e_bands=e_bands)
        H_rff = build_topo_stratified_rff(kin, n_fit=nf, seed=seed_rff)
        B1 = _pca_compress_block(P_exp, nf, 48)
        B2 = _pca_compress_block(H_enu, nf, 56)
        B3 = _pca_compress_block(H_rff, nf, 24)
        P = np.hstack([B1, B2, B3])
    elif rec == "univ_enu_cells":
        P_exp = build_exp120_probes(kin, n_fit=nf, seed=seed_exp).astype(np.float64)
        H_enu = build_raw_enu_cells(kin, n_fit=nf, e_bands=e_bands)
        B1 = _pca_compress_block(P_exp, nf, 64)
        B2 = _pca_compress_block(H_enu, nf, 64)
        P = np.hstack([B1, B2])
    elif rec == "exp120":
        P = build_exp120_probes(kin, n_fit=nf, seed=seed_exp).astype(np.float64)
    elif rec == "rff_anova":
        H_rff = build_topo_stratified_rff(kin, n_fit=nf, seed=seed_rff)
        P = _pca_compress_block(H_rff, nf, 76)
    else:
        raise ValueError(
            f"Unsupported universal probe recipe={recipe!r}; expected one of "
            f"('univ_exp_enu_rff', 'univ_enu_cells', 'exp120', 'rff_anova')"
        )

    P = P - P[:nf].mean(axis=0, keepdims=True)
    P = P / np.maximum(P[:nf].std(axis=0, keepdims=True), 1e-8)
    return P.astype(np.float32)


__all__ = [
    "DEFAULT_ENU_BANDS_50GEV",
    "DEFAULT_ENU_BANDS_9GEV",
    "DEFAULT_TANGENT_BASIS_RECIPE",
    "DEFAULT_TANGENT_DIM",
    "DEFAULT_TANGENT_N_C",
    "DEFAULT_TANGENT_N_K",
    "DEFAULT_TANGENT_N_Z",
    "RAW_KINEMATICS_KEYS",
    "SUPPORTED_TANGENT_BASIS_RECIPES",
    "build_exp120_probes",
    "build_raw_enu_cells",
    "build_topo_stratified_rff",
    "build_universal_enu_probes",
    "extract_kinematics_from_lab_arrays",
]
