"""Shared vectorized final-state kinematics, PDG classifiers, and binning helpers.

Consolidates the five copy-pasted copies of PDG/meson identifiers, Lorentz boosts,
beam-axis projection, Single Transverse Variables (STV), Generalized Kinematic
Imbalance (GKI), Adler angles, experimental hadronic invariant mass ``W_exp``,
four-momentum transfer ``q_3``, and experiment-specific ``E_avail`` definitions
used across MicroBooNE, T2K ND280, and MINERvA data-release evaluators.

All functions operate on pure NumPy arrays with ``[E, px, py, pz]`` four-vector
ordering in GeV (``c = 1``) unless explicitly overridden via ``p4_order``.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Physical Constants & PDG Codes (GeV, c = 1)
# ---------------------------------------------------------------------------
PROTON_MASS_GEV: float = 0.93827208816
NEUTRON_MASS_GEV: float = 0.93956542052
MUON_MASS_GEV: float = 0.1056583755
PION_CHARGED_MASS_GEV: float = 0.13957039
C12_MASS_GEV: float = 11.1748628616333

ELECTRON_PDG: int = 11
NU_E_PDG: int = 12
MUON_PDG: int = 13
NU_MU_PDG: int = 14
TAU_PDG: int = 15
NU_TAU_PDG: int = 16
PHOTON_PDG: int = 22
PI_ZERO_PDG: int = 111
PI0_PDG: int = 111
PI_PLUS_PDG: int = 211
CHARGED_PION_PDG: int = 211
PION_CHARGED_PDG: int = 211
PI_MINUS_PDG: int = -211
KAON_CHARGED_PDG: int = 321
PROTON_PDG: int = 2212
NEUTRON_PDG: int = 2112
NUCLEAR_REMNANT_PDG_MIN: int = 1_000_000_000

# NUISANCE MINERvAUtils::Get_pn_reco_C_MINERvAPS constants (Phys. Rev. C 95, 065501)
MINERVA_C12_MA_GEV: float = 6.0 * NEUTRON_MASS_GEV + 6.0 * PROTON_MASS_GEV - 0.09216
MINERVA_C12_EXCITATION_B_GEV: float = 0.02713
MINERVA_C12_MAPRIME_GEV: float = (
    MINERVA_C12_MA_GEV - NEUTRON_MASS_GEV + MINERVA_C12_EXCITATION_B_GEV
)

# MicroBooNE PRD 109, 092007 Eq. (4) Argon removal energy (Bodek & Cai 2019)
ARGON_REMOVAL_ENERGY_GEV: float = 0.0309

# T2K PRD 101, 012007 Eq. (1) carbon binding energy
T2K_CC1PI_EBIND_GEV: float = 0.025

# MicroBooNE Wire-Cell PRD 110, 013006 Eq. (17) kinetic-energy thresholds
WIRECELL_PROTON_KE_THRESH_GEV: float = 0.035
WIRECELL_PION_KE_THRESH_GEV: float = 0.010


# ---------------------------------------------------------------------------
# PDG & Final-State Slot Masks
# ---------------------------------------------------------------------------
def is_meson_pdg_array(pdg: np.ndarray) -> np.ndarray:
    """Vectorized PDG MC numbering check for mesons (zero false positives on baryons/leptons/nuclei)."""
    a = np.abs(np.asarray(pdg, dtype=np.int64))
    in_range = (a >= 100) & (a < NUCLEAR_REMNANT_PDG_MIN)
    is_k0 = (a == 130) | (a == 310)
    q1 = (a // 1000) % 10
    q2 = (a // 100) % 10
    q3 = (a // 10) % 10
    std_meson = in_range & (q1 == 0) & (q2 != 0) & (q3 != 0)
    return is_k0 | std_meson


def is_lepton_pdg_array(pdg: np.ndarray) -> np.ndarray:
    """Vectorized check for charged or neutral leptons (``|pdg| in {11..16}``)."""
    a = np.abs(np.asarray(pdg, dtype=np.int64))
    return (a >= 11) & (a <= 16)


def active_non_remnant_slots(
    final_pdg: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Boolean ``(N, S)`` mask of active non-padding final-state particles excluding nuclear remnants."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    return mask & (pdg != 0) & (np.abs(pdg) < NUCLEAR_REMNANT_PDG_MIN)


# ---------------------------------------------------------------------------
# Beam Direction, Boosts & 1D Binning Primitives
# ---------------------------------------------------------------------------
def resolve_beam_unit(n_events: int, beam_dir: Optional[np.ndarray] = None) -> np.ndarray:
    """Return unit incoming neutrino direction array ``(N, 3)`` (default ``+z``)."""
    if beam_dir is None:
        u = np.zeros((n_events, 3), dtype=np.float64)
        u[:, 2] = 1.0
        return u
    b = np.asarray(beam_dir, dtype=np.float64)
    if b.ndim == 1:
        if b.shape != (3,):
            raise ValueError(f"1-D beam_dir must have shape (3,), got {b.shape}")
        norm = max(float(np.linalg.norm(b)), 1e-30)
        return np.broadcast_to((b / norm)[None, :], (n_events, 3)).copy()
    if b.ndim == 2 and b.shape == (n_events, 3):
        norms = np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
        return b / norms
    raise ValueError(f"Unsupported beam_dir shape {b.shape} for n_events={n_events}")


def lorentz_boost_3d(p4: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Vectorized Lorentz boost of ``(N, 4)`` four-vectors ``[E, px, py, pz]`` by ``beta (N, 3)``."""
    p4_arr = np.asarray(p4, dtype=np.float64)
    beta_arr = np.asarray(beta, dtype=np.float64)
    b2 = np.sum(beta_arr * beta_arr, axis=1)
    ok = b2 < 1.0 - 1e-12
    b2_safe = np.where(ok, b2, 0.0)
    beta_safe = np.where(ok[:, None], beta_arr, 0.0)
    gamma = 1.0 / np.sqrt(1.0 - b2_safe)
    gamma2 = np.where(b2_safe > 1e-16, (gamma - 1.0) / np.maximum(b2_safe, 1e-16), 0.5)
    e = p4_arr[:, 0]
    p3 = p4_arr[:, 1:4]
    bp = np.einsum("ij,ij->i", beta_safe, p3)
    e_p = gamma * (e + bp)
    p3_p = p3 + (gamma2 * bp + gamma * e)[:, None] * beta_safe
    return np.concatenate([e_p[:, None], p3_p], axis=1)


def bin_1d_strict(vals: np.ndarray, edges: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Assign each event to ``[0, M-1]`` if ``mask`` and inside ``[edges[0], edges[-1]]``, else ``-1``."""
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    n_bins = int(edges.size - 1)
    out = np.full(v.size, -1, dtype=np.int32)
    valid = m & np.isfinite(v) & (v >= edges[0]) & (v <= edges[-1])
    if not np.any(valid):
        return out
    idx = np.searchsorted(edges, v[valid], side="right") - 1
    idx = np.where(v[valid] == edges[-1], n_bins - 1, idx)
    in_rng = (idx >= 0) & (idx < n_bins)
    out[valid] = np.where(in_rng, idx, -1).astype(np.int32)
    return out


def bin_1d_clamped(vals: np.ndarray, edges: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Assign each ``mask`` event to ``[0, M-1]``, clamping underflow to ``0`` and overflow to ``M-1``."""
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    n_bins = int(edges.size - 1)
    out = np.full(v.size, -1, dtype=np.int32)
    valid = m & np.isfinite(v)
    if not np.any(valid):
        return out
    idx = np.searchsorted(edges, v[valid], side="right") - 1
    out[valid] = np.clip(idx, 0, n_bins - 1).astype(np.int32)
    return out


def indicator_from_bin_ids(bin_ids: np.ndarray, n_bins: int) -> np.ndarray:
    """Build dense binary ``(N, n_bins)`` indicator matrix from ``bin_ids`` in ``{-1, 0..n_bins-1}``."""
    b = np.asarray(bin_ids, dtype=np.int32).reshape(-1)
    ind = np.zeros((int(b.size), int(n_bins)), dtype=np.float64)
    hit = (b >= 0) & (b < int(n_bins))
    if np.any(hit):
        ind[np.flatnonzero(hit), b[hit]] = 1.0
    return ind


# ---------------------------------------------------------------------------
# Single Transverse Variables (STV) & Reconstructed Neutron Momentum p_n
# ---------------------------------------------------------------------------
def compute_stv_kinematics(
    p4_mu: np.ndarray,
    p4_p: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
    m_a_gev: float = MINERVA_C12_MA_GEV,
    m_a_prime_gev: float = MINERVA_C12_MAPRIME_GEV,
) -> Dict[str, np.ndarray]:
    """Vectorized lab-frame Single Transverse Variables & reconstructed neutron momentum ``p_n``.

    Matches T2K PRD 98, 032003 (2018) and MINERvA PRL 121, 022504 / PRD 101, 092001
    (NUISANCE ``Get_pn_reco_C_MINERvAPS``).
    """
    pmu = np.asarray(p4_mu, dtype=np.float64)
    pp = np.asarray(p4_p, dtype=np.float64)
    if pmu.ndim != 2 or pp.ndim != 2 or pmu.shape != pp.shape or pmu.shape[1] != 4:
        raise ValueError(f"Expected p4_mu and p4_p of shape (N, 4), got {pmu.shape} and {pp.shape}")
    n = int(pmu.shape[0])
    keys = (
        "p_mu",
        "cos_theta_mu",
        "theta_mu_deg",
        "p_p",
        "cos_theta_p",
        "theta_p_deg",
        "dpt",
        "dalphat_rad",
        "dalphat_deg",
        "dphit_rad",
        "dphit_deg",
        "dpTx",
        "dpTy",
        "dpl",
        "pn",
    )
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {k: empty.copy() for k in keys}

    u_nu = resolve_beam_unit(n, beam_dir)
    e_mu, v_mu = pmu[:, 0], pmu[:, 1:4]
    e_p, v_p = pp[:, 0], pp[:, 1:4]

    p_mu_mag = np.linalg.norm(v_mu, axis=1)
    p_p_mag = np.linalg.norm(v_p, axis=1)
    p_mu_l = np.einsum("ij,ij->i", v_mu, u_nu)
    p_p_l = np.einsum("ij,ij->i", v_p, u_nu)

    cos_th_mu = np.clip(p_mu_l / np.maximum(p_mu_mag, 1e-30), -1.0, 1.0)
    cos_th_p = np.clip(p_p_l / np.maximum(p_p_mag, 1e-30), -1.0, 1.0)
    th_mu_deg = np.degrees(np.arccos(cos_th_mu))
    th_p_deg = np.degrees(np.arccos(cos_th_p))

    pt_mu = v_mu - p_mu_l[:, None] * u_nu
    pt_p = v_p - p_p_l[:, None] * u_nu
    dpt_vec = pt_mu + pt_p

    pt_mu_mag = np.linalg.norm(pt_mu, axis=1)
    pt_p_mag = np.linalg.norm(pt_p, axis=1)
    dpt_mag = np.linalg.norm(dpt_vec, axis=1)

    pt_mu_hat = pt_mu / np.maximum(pt_mu_mag[:, None], 1e-30)
    x_hat = np.cross(u_nu, pt_mu_hat)
    dp_tx = np.einsum("ij,ij->i", x_hat, dpt_vec)
    dp_ty = -np.einsum("ij,ij->i", pt_mu_hat, dpt_vec)

    cos_alpha = np.where(
        (pt_mu_mag > 1e-15) & (dpt_mag > 1e-15),
        np.clip(dp_ty / np.maximum(dpt_mag, 1e-30), -1.0, 1.0),
        0.0,
    )
    dalphat_rad = np.arccos(cos_alpha)

    dot_mup_t = -np.einsum("ij,ij->i", pt_mu, pt_p)
    cos_phi = np.where(
        (pt_mu_mag > 1e-15) & (pt_p_mag > 1e-15),
        np.clip(dot_mup_t / np.maximum(pt_mu_mag * pt_p_mag, 1e-30), -1.0, 1.0),
        1.0,
    )
    dphit_rad = np.arccos(cos_phi)

    r_val = float(m_a_gev) + p_mu_l + p_p_l - e_mu - e_p
    r_safe = np.where(r_val > 1e-12, r_val, 1.0)
    dpl = np.where(
        r_val > 1e-12,
        0.5 * r_safe - (float(m_a_prime_gev) ** 2 + dpt_mag * dpt_mag) / (2.0 * r_safe),
        np.nan,
    )
    pn = np.where(np.isfinite(dpl), np.sqrt(dpt_mag * dpt_mag + dpl * dpl), np.nan)

    return {
        "p_mu": p_mu_mag,
        "cos_theta_mu": cos_th_mu,
        "theta_mu_deg": th_mu_deg,
        "p_p": p_p_mag,
        "cos_theta_p": cos_th_p,
        "theta_p_deg": th_p_deg,
        "dpt": dpt_mag,
        "dalphat_rad": dalphat_rad,
        "dalphat_deg": np.degrees(dalphat_rad),
        "dphit_rad": dphit_rad,
        "dphit_deg": np.degrees(dphit_rad),
        "dpTx": dp_tx,
        "dpTy": dp_ty,
        "dpl": dpl,
        "pn": pn,
    }


# ---------------------------------------------------------------------------
# Generalized Kinematic Imbalance (GKI, MicroBooNE PRD 109, 092007)
# ---------------------------------------------------------------------------
def compute_gki_kinematics(
    p4_mu: np.ndarray,
    p4_p: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
    removal_energy_gev: float = ARGON_REMOVAL_ENERGY_GEV,
) -> Dict[str, np.ndarray]:
    """Compute MicroBooNE PRD 109, 092007 Eqs. (4)-(13) Generalized Kinematic Imbalance variables."""
    pmu = np.asarray(p4_mu, dtype=np.float64)
    pp = np.asarray(p4_p, dtype=np.float64)
    if pmu.ndim != 2 or pp.ndim != 2 or pmu.shape != pp.shape or pmu.shape[1] != 4:
        raise ValueError(f"Expected p4_mu and p4_p of shape (N, 4), got {pmu.shape} and {pp.shape}")
    n = int(pmu.shape[0])
    keys = (
        "e_cal",
        "p_l",
        "dpt",
        "pn",
        "alpha_3d_deg",
        "phi_3d_deg",
        "pn_par",
        "pn_perp",
        "pn_perpx",
        "pn_perpy",
    )
    if n == 0:
        return {k: np.zeros(0, dtype=np.float64) for k in keys}

    u_nu = resolve_beam_unit(n, beam_dir)
    v_mu = pmu[:, 1:4]
    e_mu = pmu[:, 0]
    v_p = pp[:, 1:4]

    p_p_mag = np.linalg.norm(v_p, axis=1)
    k_p = np.sqrt(p_p_mag * p_p_mag + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV
    e_cal = e_mu + k_p + float(removal_energy_gev)

    p_l_mu = np.einsum("ij,ij->i", v_mu, u_nu)
    p_l_p = np.einsum("ij,ij->i", v_p, u_nu)
    p_l = p_l_mu + p_l_p - e_cal

    pt_mu = v_mu - p_l_mu[:, None] * u_nu
    pt_p = v_p - p_l_p[:, None] * u_nu
    dpt_vec = pt_mu + pt_p
    dpt = np.linalg.norm(dpt_vec, axis=1)

    vec_pn = dpt_vec + p_l[:, None] * u_nu
    pn = np.sqrt(p_l * p_l + dpt * dpt)

    vec_q = e_cal[:, None] * u_nu - v_mu
    q_mag = np.linalg.norm(vec_q, axis=1)
    q_hat = vec_q / np.maximum(q_mag[:, None], 1e-30)

    q_t = -pt_mu
    q_t_mag = np.linalg.norm(q_t, axis=1)
    q_t_hat = q_t / np.maximum(q_t_mag[:, None], 1e-30)

    cos_phi3d = np.where(
        (q_mag > 1e-15) & (p_p_mag > 1e-15),
        np.clip(np.einsum("ij,ij->i", vec_q, v_p) / np.maximum(q_mag * p_p_mag, 1e-30), -1.0, 1.0),
        1.0,
    )
    phi_3d_deg = np.degrees(np.arccos(cos_phi3d))

    cos_alpha3d = np.where(
        (q_mag > 1e-15) & (pn > 1e-15),
        np.clip(np.einsum("ij,ij->i", vec_q, vec_pn) / np.maximum(q_mag * pn, 1e-30), -1.0, 1.0),
        0.0,
    )
    alpha_3d_deg = np.degrees(np.arccos(cos_alpha3d))

    e_perp_x = np.cross(q_t_hat, u_nu)
    e_perp_x = e_perp_x / np.maximum(np.linalg.norm(e_perp_x, axis=1, keepdims=True), 1e-30)

    e_perp_y_raw = np.cross(q_hat, e_perp_x)
    e_perp_y = e_perp_y_raw / np.maximum(np.linalg.norm(e_perp_y_raw, axis=1, keepdims=True), 1e-30)

    pn_par = np.einsum("ij,ij->i", q_hat, vec_pn)
    pn_perpx = np.einsum("ij,ij->i", e_perp_x, vec_pn)
    pn_perpy = np.einsum("ij,ij->i", e_perp_y, vec_pn)
    pn_perp = np.sqrt(pn_perpx * pn_perpx + pn_perpy * pn_perpy)

    return {
        "e_cal": e_cal,
        "p_l": p_l,
        "dpt": dpt,
        "pn": pn,
        "alpha_3d_deg": alpha_3d_deg,
        "phi_3d_deg": phi_3d_deg,
        "pn_par": pn_par,
        "pn_perp": pn_perp,
        "pn_perpx": pn_perpx,
        "pn_perpy": pn_perpy,
    }


# ---------------------------------------------------------------------------
# T2K CC1pi+ Adler Frame (PRD 101, 012007 & Sanchez PRD 93, 093015)
# ---------------------------------------------------------------------------
def compute_t2k_adler_angles(
    p4_mu: np.ndarray,
    p4_pi: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
    e_bind_gev: float = T2K_CC1PI_EBIND_GEV,
) -> Dict[str, np.ndarray]:
    """Compute T2K PRD 101, 012007 reconstructed ``E_nu``, ``Q^2_rec``, and Adler angles."""
    pmu = np.asarray(p4_mu, dtype=np.float64)
    ppi = np.asarray(p4_pi, dtype=np.float64)
    if pmu.ndim != 2 or ppi.ndim != 2 or pmu.shape != ppi.shape or pmu.shape[1] != 4:
        raise ValueError(f"Expected p4_mu and p4_pi of shape (N, 4), got {pmu.shape} and {ppi.shape}")
    n = int(pmu.shape[0])
    keys = (
        "p_mu",
        "cos_theta_mu",
        "p_pi",
        "cos_theta_pi",
        "theta_pi_rad",
        "theta_pimu_rad",
        "e_nu_rec",
        "q2_rec",
        "cos_theta_adler",
        "phi_adler",
        "valid_adler",
    )
    if n == 0:
        return {k: np.zeros(0, dtype=bool if k == "valid_adler" else np.float64) for k in keys}

    u_nu = resolve_beam_unit(n, beam_dir)
    e_mu, v_mu = pmu[:, 0], pmu[:, 1:4]
    e_pi, v_pi = ppi[:, 0], ppi[:, 1:4]

    p_mu_mag = np.linalg.norm(v_mu, axis=1)
    p_pi_mag = np.linalg.norm(v_pi, axis=1)
    cos_th_mu = np.clip(np.einsum("ij,ij->i", v_mu, u_nu) / np.maximum(p_mu_mag, 1e-30), -1.0, 1.0)
    cos_th_pi = np.clip(np.einsum("ij,ij->i", v_pi, u_nu) / np.maximum(p_pi_mag, 1e-30), -1.0, 1.0)
    th_pi_rad = np.arccos(cos_th_pi)
    cos_pimu = np.clip(
        np.einsum("ij,ij->i", v_mu, v_pi) / np.maximum(p_mu_mag * p_pi_mag, 1e-30),
        -1.0,
        1.0,
    )
    th_pimu_rad = np.arccos(cos_pimu)

    a_p = PROTON_MASS_GEV - float(e_bind_gev) - e_mu - e_pi
    p_sum = v_mu + v_pi
    p_sum_sq = np.sum(p_sum * p_sum, axis=1)
    a_dot = np.einsum("ij,ij->i", u_nu, p_sum)
    denom = 2.0 * (a_p + a_dot)
    enu_rec = np.where(
        np.abs(denom) > 1e-12,
        (PROTON_MASS_GEV * PROTON_MASS_GEV - a_p * a_p + p_sum_sq)
        / np.where(np.abs(denom) > 1e-12, denom, 1.0),
        np.nan,
    )

    m_mu_sq = np.maximum(e_mu * e_mu - p_mu_mag * p_mu_mag, 0.0)
    q2_rec = -m_mu_sq + 2.0 * enu_rec * (e_mu - p_mu_mag * cos_th_mu)

    p4_nu_rec = np.concatenate([enu_rec[:, None], enu_rec[:, None] * u_nu], axis=1)
    p4_res = p4_nu_rec.copy()
    p4_res[:, 0] += PROTON_MASS_GEV
    p4_res -= pmu

    e_res = p4_res[:, 0]
    p3_res = p4_res[:, 1:4]
    beta_mag_sq = np.sum(p3_res * p3_res, axis=1) / np.maximum(e_res * e_res, 1e-30)
    valid_boost = np.isfinite(enu_rec) & (enu_rec > 0.0) & (e_res > 0.0) & (beta_mag_sq < 1.0 - 1e-10)
    beta = -p3_res / np.maximum(e_res[:, None], 1e-30)
    beta = np.where(valid_boost[:, None], beta, 0.0)

    p4_nu_star = lorentz_boost_3d(p4_nu_rec, beta)
    p4_mu_star = lorentz_boost_3d(pmu, beta)
    p4_pi_star = lorentz_boost_3d(ppi, beta)

    q_star = p4_nu_star[:, 1:4] - p4_mu_star[:, 1:4]
    q_star_mag = np.linalg.norm(q_star, axis=1)
    z_axis = q_star / np.maximum(q_star_mag[:, None], 1e-30)

    y_raw = np.cross(p4_nu_star[:, 1:4], p4_mu_star[:, 1:4])
    y_mag = np.linalg.norm(y_raw, axis=1)
    y_axis = y_raw / np.maximum(y_mag[:, None], 1e-30)

    x_raw = np.cross(y_axis, z_axis)
    x_mag = np.linalg.norm(x_raw, axis=1)
    x_axis = x_raw / np.maximum(x_mag[:, None], 1e-30)

    pi_star = p4_pi_star[:, 1:4]
    pi_star_mag = np.linalg.norm(pi_star, axis=1)
    cos_theta_adler = np.clip(
        np.einsum("ij,ij->i", pi_star, z_axis) / np.maximum(pi_star_mag, 1e-30),
        -1.0,
        1.0,
    )
    x_proj = np.einsum("ij,ij->i", pi_star, x_axis)
    y_proj = np.einsum("ij,ij->i", pi_star, y_axis)
    phi_adler = np.arctan2(y_proj, x_proj)

    valid_adler = valid_boost & (q_star_mag > 1e-12) & (pi_star_mag > 1e-12) & (y_mag > 1e-12)
    return {
        "p_mu": p_mu_mag,
        "cos_theta_mu": cos_th_mu,
        "p_pi": p_pi_mag,
        "cos_theta_pi": cos_th_pi,
        "theta_pi_rad": th_pi_rad,
        "theta_pimu_rad": th_pimu_rad,
        "e_nu_rec": enu_rec,
        "q2_rec": q2_rec,
        "cos_theta_adler": np.where(valid_adler, cos_theta_adler, np.nan),
        "phi_adler": np.where(valid_adler, phi_adler, np.nan),
        "valid_adler": valid_adler,
    }


# ---------------------------------------------------------------------------
# Available Energy (E_avail), Hadronic Mass W_exp & 3-Momentum Transfer q_3
# ---------------------------------------------------------------------------
def compute_wirecell_e_avail(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute MicroBooNE Wire-Cell available energy ``E_avail`` (GeV), PRD 110, 013006 Eq. (17)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    active = active_non_remnant_slots(pdg, final_mask)

    e_part = p4[..., 0]
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)
    abs_pdg = np.abs(pdg)

    is_proton = active & (pdg == PROTON_PDG)
    ke_p = np.where(
        is_proton,
        np.sqrt(pmag * pmag + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
        0.0,
    )
    e_p = np.where(is_proton & (ke_p > WIRECELL_PROTON_KE_THRESH_GEV), ke_p, 0.0)

    is_cpi = active & (abs_pdg == PION_CHARGED_PDG)
    ke_pi = np.where(
        is_cpi,
        np.sqrt(pmag * pmag + PION_CHARGED_MASS_GEV * PION_CHARGED_MASS_GEV) - PION_CHARGED_MASS_GEV,
        0.0,
    )
    e_cpi = np.where(is_cpi & (ke_pi > WIRECELL_PION_KE_THRESH_GEV), ke_pi, 0.0)

    is_excluded = (
        (abs_pdg == MUON_PDG)
        | (abs_pdg == NEUTRON_PDG)
        | (abs_pdg == NU_E_PDG)
        | (abs_pdg == NU_MU_PDG)
        | (abs_pdg == NU_TAU_PDG)
    )
    is_other = active & (~is_proton) & (~is_cpi) & (~is_excluded)
    e_other = np.where(is_other, np.maximum(e_part, 0.0), 0.0)
    return np.sum(e_p + e_cpi + e_other, axis=1)


def compute_minerva_w_exp(
    e_nu_gev: np.ndarray,
    p4_mu: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute experimental hadronic invariant mass ``W_exp`` (GeV) per NuSTEC PRD 105 Eq. (17)."""
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    pmu = np.asarray(p4_mu, dtype=np.float64)
    n = int(e_nu.size)
    if pmu.shape != (n, 4):
        raise ValueError(f"Expected p4_mu shape ({n}, 4), got {pmu.shape}")
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    u_nu = resolve_beam_unit(n, beam_dir)
    e_mu, v_mu = pmu[:, 0], pmu[:, 1:4]
    p_mu_mag = np.linalg.norm(v_mu, axis=1)
    cos_th_mu = np.clip(np.einsum("ij,ij->i", v_mu, u_nu) / np.maximum(p_mu_mag, 1e-30), -1.0, 1.0)
    m_mu_sq = np.maximum(e_mu * e_mu - p_mu_mag * p_mu_mag, 0.0)
    w2 = (
        PROTON_MASS_GEV * PROTON_MASS_GEV
        + m_mu_sq
        - 2.0 * PROTON_MASS_GEV * e_mu
        + 2.0 * e_nu * (PROTON_MASS_GEV - e_mu + p_mu_mag * cos_th_mu)
    )
    return np.where(w2 > 0.0, np.sqrt(np.maximum(w2, 0.0)), np.nan)


def compute_minerva_q3_eavail(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    e_nu_gev: np.ndarray,
    p4_mu: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute MINERvA PRL 116, 071802 three-momentum transfer ``q_3`` and ``E_avail`` (GeV)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    pmu = np.asarray(p4_mu, dtype=np.float64)
    n_ev = int(pdg.shape[0])
    active = active_non_remnant_slots(pdg, slot_mask)

    u_nu = resolve_beam_unit(n_ev, beam_dir)
    e_mu, v_mu = pmu[:, 0], pmu[:, 1:4]
    p_mu_mag = np.linalg.norm(v_mu, axis=1)
    cos_th_mu = np.clip(np.einsum("ij,ij->i", v_mu, u_nu) / np.maximum(p_mu_mag, 1e-30), -1.0, 1.0)
    m_mu_sq = np.maximum(e_mu * e_mu - p_mu_mag * p_mu_mag, 0.0)
    q0 = e_nu - e_mu
    q2 = 2.0 * e_nu * (e_mu - p_mu_mag * cos_th_mu) - m_mu_sq
    q3 = np.sqrt(np.maximum(q2 + q0 * q0, 0.0))

    abs_pdg = np.abs(pdg)
    e_part = p4[..., 0]
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)

    is_prot = active & (pdg == PROTON_PDG)
    ke_prot = np.where(
        is_prot,
        np.sqrt(pmag * pmag + PROTON_MASS_GEV * PROTON_MASS_GEV) - PROTON_MASS_GEV,
        0.0,
    )

    is_cpi = active & (abs_pdg == PI_PLUS_PDG)
    ke_cpi = np.where(
        is_cpi,
        np.sqrt(pmag * pmag + PION_CHARGED_MASS_GEV * PION_CHARGED_MASS_GEV) - PION_CHARGED_MASS_GEV,
        0.0,
    )

    is_em_kaon = active & (
        (pdg == PI_ZERO_PDG)
        | (abs_pdg == ELECTRON_PDG)
        | (pdg == PHOTON_PDG)
        | (abs_pdg == KAON_CHARGED_PDG)
    )
    e_other = np.where(is_em_kaon, np.maximum(e_part, 0.0), 0.0)
    e_avail = np.sum(np.maximum(ke_prot, 0.0) + np.maximum(ke_cpi, 0.0) + e_other, axis=1)

    return {
        "e_mu": e_mu,
        "p_mu": p_mu_mag,
        "cos_theta_mu": cos_th_mu,
        "q0": q0,
        "q2": q2,
        "q3": q3,
        "e_avail": e_avail,
    }
