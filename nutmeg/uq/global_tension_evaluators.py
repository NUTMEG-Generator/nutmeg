"""Global Tension CH Evaluators (T2K CC1pi+, MINERvA CC1pi+/-, MINERvA CCinc q3-Eavail).

Implements vectorized NumPy/SciPy evaluators matching the published NuSTEC
Tensions 2019 benchmark (Phys. Rev. D 105, 092004 / arXiv:2112.09194) for the
three hydrocarbon (``CH = C12 + H1``, 13 nucleons per unit) panels:

  1. **T2K ND280 numu CC1pi+ on CH (Phys. Rev. D 101, 012007 / arXiv:1909.03936):**
     - Primary panel: ``cos(theta_Adler)`` (20 bins in ``[-1, 1]``, ``10^{-38} cm^2 / nucleon``),
       plus ``phi_adler`` (16 bins), ``MomentumPion`` (17 bins), ``Thetapion`` (13 bins),
       ``Thetapimu`` (16 bins), ``Q2`` (16 bins).
     - Exact experimental Adler reference frame following F. Sanchez, PRD 93, 093015 (2016)
       and T2K PRD 101, 012007 Eq. (1) with ``E_bind = 25 MeV``.

  2. **MINERvA LE numu CC1pi+/- theta_pi on CH (2017 Updated Data Release, PRD 92, 092008 + PRD 94, 052005):**
     - ``theta_pi`` (14 bins in ``[0, 180] deg``, ``10^{-38} cm^2 / deg / nucleon``;
       ``Updated_1pi_data.pdf`` with PRD 94, 092005 LE NuMI flux and ``W_exp < 1.4 GeV``).

  3. **MINERvA LE numu CCinc (q_3, E_avail) on CH (PRL 116, 071802 / PRL 121, 209902 / arXiv:1511.05944v4):**
     - 67 active 2D bins in ``q_3 in [0, 0.8] GeV`` x ``E_avail in [0, 0.8] GeV``
       (``10^{-38} cm^2 / GeV^2 / nucleon``) with exact 67x67 covariance matrix and
       ``2.0 < E_nu < 6.0 GeV`` LE NuMI flux.

**CRITICAL CH PHYSICS RULE:**
Unlike ``CC0pi``, ``CC1pi`` and ``CCinc`` have large free-proton cross sections
(``nu_mu + p -> mu- + p + pi+`` / ``mu- + X``). All evaluators here combine independent
``nu14_C12`` and ``nu14_p`` samples using exact nucleon weighting:
    ``sigma_CH_per_nucleon = (sigma_C12 * r_C12 + sigma_p * r_p) / 13.0``
                         ``= (12.0 * sigma_C12_per_nucleon * r_C12 + 1.0 * sigma_p * r_p) / 13.0``
and sum their independent finite-sample Kish MC covariances.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nutmeg.uq.external_ch_experiments import (
    CH_NUCLEONS_PER_UNIT,
    CH_PER_NUCLEON_FROM_C12,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
    MUON_PDG,
    PROTON_MASS_GEV,
    PROTON_PDG,
    ExternalFluxSpectrum,
    ExternalObservableData,
    _bin_1d_strict,
    _indicator_from_bin_ids,
    _resolve_beam_unit,
    compute_shared_event_kish_cov,
    corr_spd_projection,
)
from nutmeg.uq.joint_rate_shape import ExperimentBlockSpec
from nutmeg.uq.microboone_2609_40237 import is_meson_pdg_array

MUON_MASS_GEV: float = 0.1056583755
PION_CHARGED_MASS_GEV: float = 0.13957039
PI_PLUS_PDG: int = 211
PI_MINUS_PDG: int = -211
PI_ZERO_PDG: int = 111
NEUTRON_PDG: int = 2112
KAON_CHARGED_PDG: int = 321

T2K_CC1PI_EBIND_GEV: float = 0.025  # 25 MeV carbon binding energy (PRD 101, 012007 Eq. 1)
T2K_CC1PI_OBSERVABLES: Tuple[str, ...] = (
    "theta_adler",
    "phi_adler",
    "MomentumPion",
    "Thetapion",
    "Thetapimu",
    "Q2",
)

# Reference chi2 values from NuSTEC Tensions 2019 (Phys. Rev. D 105, 092004)
NUSTEC_PRD105_PUBLISHED_CHI2: Dict[str, Dict[str, float]] = {
    "t2k_cc1pi_cos_theta_adler": {
        "ndof": 20,
        "GENIE_G18_02a": 56.78,
        "GENIE_G18_10a": 67.20,
        "GENIE_G18_10b": 76.65,
        "NuWro_19_02": 61.08,
        "NEUT_5_4_0_1": 57.28,
    },
    "t2k_cc1pi_phi_adler": {
        "ndof": 16,
        "GENIE_G18_02a": 25.25,
        "GENIE_G18_10a": 28.97,
        "GENIE_G18_10b": 33.06,
        "NuWro_19_02": 29.55,
        "NEUT_5_4_0_1": 33.35,
    },
    "minerva_cc1pi_theta_pi": {
        "ndof": 14,
        "GENIE_G18_02a": 57.18,
        "GENIE_G18_10a": 63.10,
        "GENIE_G18_10b": 75.59,
        "NuWro_19_02": 82.17,
        "NEUT_5_4_0_1": 56.27,
    },
    "minerva_ccinc_q3_eavail": {
        "ndof": 67,
        "NuWro_19_02": 1196.0,
        "GENIE_G18_10a": 1308.0,
    },
}


# ---------------------------------------------------------------------------
# CH Nucleon-Weighted Mixing Helpers
# ---------------------------------------------------------------------------
def combine_ch_per_nucleon(
    obs_c12_per_nucleon: np.ndarray | float,
    obs_p: np.ndarray | float,
) -> np.ndarray | float:
    """Combine per-nucleon C12 and free-proton H1 observables into CH per-nucleon:

    ``(12.0 * obs_C12_per_nucleon + 1.0 * obs_p) / 13.0``.
    """
    return (12.0 * np.asarray(obs_c12_per_nucleon, dtype=np.float64) + np.asarray(obs_p, dtype=np.float64)) / CH_NUCLEONS_PER_UNIT


def _combine_ch_predictions_and_cov(
    *,
    widths: np.ndarray,
    r_inc_c12: np.ndarray,
    cov_r_c12: np.ndarray,
    sigma_tot_c12_1e38: float,
    r_inc_p: Optional[np.ndarray],
    cov_r_p: Optional[np.ndarray],
    sigma_tot_p_1e38: Optional[float],
    allow_c12_only: bool,
    caller_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact CH per-nucleon differential prediction and independent-sample Kish covariance."""
    sig_c12 = float(sigma_tot_c12_1e38)
    m_raw = np.diag(CH_PER_NUCLEON_FROM_C12 / widths)
    y_c12 = sig_c12 * (m_raw @ r_inc_c12)
    c_bank = (sig_c12 * sig_c12) * (m_raw @ cov_r_c12 @ m_raw.T)

    if r_inc_p is None or sigma_tot_p_1e38 is None:
        if not allow_c12_only:
            raise ValueError(
                f"{caller_name}: CH evaluator requires free-proton (nu14_p) events and "
                "mean_sigma_tot_p_1e38 (set allow_c12_only=True only for explicit C12-only ablations)"
            )
        return y_c12, 0.5 * (c_bank + c_bank.T)

    sig_p = float(sigma_tot_p_1e38)
    assert cov_r_p is not None
    y_p = sig_p * (m_raw @ r_inc_p)
    c_p = (sig_p * sig_p) * (m_raw @ cov_r_p @ m_raw.T)
    y_tot = y_c12 + y_p
    c_tot = 0.5 * ((c_bank + c_p) + (c_bank + c_p).T)
    return y_tot, c_tot


# ---------------------------------------------------------------------------
# 1. T2K ND280 CC1pi+ on CH (PRD 101, 012007 / arXiv:1909.03936)
# ---------------------------------------------------------------------------
def _lorentz_boost_3d(p4: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Vectorized Lorentz boost of ``(N, 4)`` 4-vectors by velocity ``beta (N, 3)`` (c=1)."""
    b2 = np.sum(beta * beta, axis=1)
    b2_safe = np.where(b2 < 1.0 - 1e-12, b2, 0.0)
    beta_safe = np.where((b2 < 1.0 - 1e-12)[:, None], beta, 0.0)
    gamma = 1.0 / np.sqrt(1.0 - b2_safe)
    gamma2 = np.where(b2_safe > 1e-16, (gamma - 1.0) / np.maximum(b2_safe, 1e-16), 0.5)
    e = p4[:, 0]
    p3 = p4[:, 1:4]
    bp = np.einsum("ij,ij->i", beta_safe, p3)
    e_p = gamma * (e + bp)
    p3_p = p3 + (gamma2 * bp + gamma * e)[:, None] * beta_safe
    return np.concatenate([e_p[:, None], p3_p], axis=1)


def compute_t2k_adler_angles(
    p4_mu: np.ndarray,
    p4_pi: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
    e_bind_gev: float = T2K_CC1PI_EBIND_GEV,
) -> Dict[str, np.ndarray]:
    """Compute exact T2K PRD 101, 012007 reconstructed E_nu, Q^2_rec, and Adler angles.

    Matches F. Sanchez, PRD 93, 093015 (2016) & NUISANCE
    ``T2K_CC1pip_CH_XSec_1DCosThAdler_nu`` / ``FitUtils::EnuCC1piprec_T2K_eMB``.
    """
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

    u_nu = _resolve_beam_unit(n, beam_dir)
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

    # Eq. (1) of PRD 101, 012007: reconstructed E_nu assuming stationary proton with E_bind = 25 MeV
    a_p = PROTON_MASS_GEV - float(e_bind_gev) - e_mu - e_pi
    p_sum = v_mu + v_pi
    p_sum_sq = np.sum(p_sum * p_sum, axis=1)
    a_dot = np.einsum("ij,ij->i", u_nu, p_sum)
    denom = 2.0 * (a_p + a_dot)
    enu_rec = np.where(
        np.abs(denom) > 1e-12,
        (PROTON_MASS_GEV * PROTON_MASS_GEV - a_p * a_p + p_sum_sq) / np.where(np.abs(denom) > 1e-12, denom, 1.0),
        np.nan,
    )

    m_mu_sq = np.maximum(e_mu * e_mu - p_mu_mag * p_mu_mag, 0.0)
    q2_rec = -m_mu_sq + 2.0 * enu_rec * (e_mu - p_mu_mag * cos_th_mu)

    # P_res = P_nu_reco + P_init(m_p, 0) - P_mu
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

    p4_nu_star = _lorentz_boost_3d(p4_nu_rec, beta)
    p4_mu_star = _lorentz_boost_3d(pmu, beta)
    p4_pi_star = _lorentz_boost_3d(ppi, beta)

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


def select_t2k_nd280_cc1pi_1909(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Select exact T2K ND280 CC1pi+ topology (PRD 101, 012007 / NUISANCE ``isCC1pip_T2K_arxiv1909_03936``).

    Topology: 1 ``mu-``, 1 ``pi+``, 0 other leptons, 0 other mesons, any number of nucleons.
    Returns base CC1pi+ mask plus observable-specific phase-space masks:
      - ``mask_full_hadronic``: ``p_mu > 0.2, cos(theta_mu) > 0.2, p_pi > 0.2, cos(theta_pi) > 0.2``
        (used by ``theta_adler``, ``phi_adler``, ``Q2``, ``Thetapimu``).
      - ``mask_thetapion``: ``p_mu > 0.2, cos(theta_mu) > 0.2, p_pi > 0.2, cos(theta_pi) > 0.0``.
      - ``mask_momentumpion``: ``p_mu > 0.2, cos(theta_mu) > 0.2, cos(theta_pi) > 0.2``.
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    abs_pdg = np.abs(pdg)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)

    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & (
        (abs_pdg == 11)
        | (abs_pdg == 12)
        | (abs_pdg == 13)
        | (abs_pdg == 14)
        | (abs_pdg == 15)
        | (abs_pdg == 16)
    )
    is_pip = active & (pdg == PI_PLUS_PDG)
    is_meson = active & is_meson_pdg_array(pdg)

    cc1pip_base = (
        (np.sum(is_mu_minus, axis=1) == 1)
        & (np.sum(is_any_lepton, axis=1) == 1)
        & (np.sum(is_pip, axis=1) == 1)
        & (np.sum(is_meson, axis=1) == 1)
    )

    row_idx = np.arange(n_ev, dtype=np.int64)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    pi_slot = np.argmax(np.where(is_pip, pmag, -1.0), axis=1)
    p4_mu = np.where(cc1pip_base[:, None], p4[row_idx, mu_slot], 0.0)
    p4_pi = np.where(cc1pip_base[:, None], p4[row_idx, pi_slot], 0.0)

    kin = compute_t2k_adler_angles(p4_mu, p4_pi, beam_dir=beam_dir)
    mu_hi = cc1pip_base & (kin["p_mu"] > 0.2) & (kin["cos_theta_mu"] > 0.2)
    mask_full_hadronic = mu_hi & (kin["p_pi"] > 0.2) & (kin["cos_theta_pi"] > 0.2) & kin["valid_adler"]
    mask_thetapion = mu_hi & (kin["p_pi"] > 0.2) & (kin["cos_theta_pi"] > 0.0)
    mask_momentumpion = mu_hi & (kin["cos_theta_pi"] > 0.2)

    return {
        "cc1pip_base": cc1pip_base,
        "mask_full_hadronic": mask_full_hadronic,
        "mask_thetapion": mask_thetapion,
        "mask_momentumpion": mask_momentumpion,
        "p4_mu": p4_mu,
        "p4_pi": p4_pi,
        "kinematics": kin,
    }


class T2KND280CC1PiEvaluator:
    """Evaluator for T2K ND280 numu CC1pi+ on CH (PRD 101, 012007 / arXiv:1909.03936)."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        import uproot

        self.data_dir = Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)

        flux_root = self.data_dir / "flux.root"
        if not flux_root.exists():
            raise FileNotFoundError(f"T2K CC1pi+ flux.root not found: {flux_root}")
        with uproot.open(flux_root) as rf:
            h = rf["enu_nd280_numu"]
            vals_50mev = np.asarray(h.values(flow=False), dtype=np.float64)
            edges_f = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
        e_lo_f, e_hi_f = edges_f[:-1], edges_f[1:]
        phi_bin_f = vals_50mev * ((e_hi_f - e_lo_f) / 0.05)
        self.flux = ExternalFluxSpectrum.from_binned_flux(
            name="t2k_nd280_cc1pi_fhc_numu",
            beamline="t2k_nd280_fhc",
            e_lo_full=e_lo_f,
            e_hi_full=e_hi_f,
            phi_bin_full=phi_bin_f,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=None,
            source_file=str(flux_root),
        )

        specs = [
            ("theta_adler", "theta_adler.root", "Theta_Adler", "Theta_AdlerCov", r"$\cos\theta_{\mathrm{Adler}}$", "1e-38 cm^2 / nucleon"),
            ("phi_adler", "phi_adler.root", "Phi_Adler", "Phi_AdlerCov", r"$\phi_{\mathrm{Adler}}$ [rad]", "1e-38 cm^2 / rad / nucleon"),
            ("MomentumPion", "MomentumPion.root", "Momentum_pion", "Momentum_pionCov", r"$p_\pi$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
            ("Thetapion", "Thetapion.root", "Theta_pion", "Theta_pionCov", r"$\theta_\pi$ [rad]", "1e-38 cm^2 / rad / nucleon"),
            ("Thetapimu", "Thetapimu.root", "Theta (pi,mu) (rads)", "Theta (pi,mu) (rads)Cov", r"$\theta_{\pi\mu}$ [rad]", "1e-38 cm^2 / rad / nucleon"),
            ("Q2", "Q2.root", "Q2", "Q2Cov", r"$Q^2_{\mathrm{rec}}$ [GeV$^2$]", "1e-38 cm^2 / GeV^2 / nucleon"),
        ]
        self.observables: Dict[str, ExternalObservableData] = {}
        for name, fname, hkey, ckey, label, unit in specs:
            fpath = self.data_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"T2K CC1pi+ file not found: {fpath}")
            with uproot.open(fpath) as rf:
                h = rf[hkey]
                vals_1e38 = np.asarray(h.values(flow=False), dtype=np.float64)
                errs_1e38 = np.asarray(h.errors(flow=False), dtype=np.float64)
                edges = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
                cov_1e38 = np.asarray(rf[ckey].values(flow=False), dtype=np.float64)
            cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)
            proj = corr_spd_projection(cov_1e38, corr_eig_tol=self.corr_eig_tol)
            widths = np.diff(edges)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.observables[name] = ExternalObservableData(
                experiment="t2k_nd280_cc1pi_1909",
                name=name,
                label=label,
                unit=unit,
                edges=edges,
                widths=widths,
                centers=centers,
                y_data_1e38=vals_1e38,
                err_tot_1e38=errs_1e38,
                err_stat_1e38=None,
                cov_tot_1e38=cov_1e38,
                corr_tot=proj["corr"],
                q_proj=proj["q_proj"],
                c_proj=proj["c_proj"],
                y_proj=proj["q_proj"].T @ vals_1e38,
                corr_eigvals=proj["corr_eigvals"],
                n_null_dropped=proj["n_null_dropped"],
                min_eig_c_proj=proj["min_eig_c_proj"],
                cond_c_proj=proj["cond_c_proj"],
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="prd101_012007",
                source_file=str(fpath),
            )

    @classmethod
    def load(cls, data_dir: str | Path, **kwargs: Any) -> "T2KND280CC1PiEvaluator":
        return cls(data_dir, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return T2K_CC1PI_OBSERVABLES

    def observable(self, name: str) -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Sequence[str] = ("theta_adler",),
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        sel = select_t2k_nd280_cc1pi_1909(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        kin = sel["kinematics"]
        var_and_mask = {
            "theta_adler": (kin["cos_theta_adler"], sel["mask_full_hadronic"]),
            "phi_adler": (kin["phi_adler"], sel["mask_full_hadronic"]),
            "Q2": (kin["q2_rec"], sel["mask_full_hadronic"]),
            "Thetapimu": (kin["theta_pimu_rad"], sel["mask_full_hadronic"]),
            "Thetapion": (kin["theta_pi_rad"], sel["mask_thetapion"]),
            "MomentumPion": (kin["p_pi"], sel["mask_momentumpion"]),
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            vals, mask_o = var_and_mask[oname]
            b_ids = _bin_1d_strict(vals, obs.edges, mask_o)
            ind = _indicator_from_bin_ids(b_ids, obs.n_bins)
            entry: Dict[str, Any] = {
                "indicator": ind,
                "bin_ids": b_ids,
                "n_signal": int(np.sum(mask_o)),
                "n_in_range": int(np.sum(b_ids >= 0)),
            }
            if compute_kish_cov:
                r_inc, cov_r, ess = compute_shared_event_kish_cov(ind, weights=weights)
                entry["r_inc"] = r_inc
                entry["cov_r_inc"] = cov_r
                entry["ess"] = ess
            else:
                if weights is None:
                    entry["r_inc"] = np.mean(ind, axis=0) if ind.shape[0] > 0 else np.zeros(obs.n_bins)
                else:
                    w = np.asarray(weights, dtype=np.float64)
                    entry["r_inc"] = (w @ ind) / max(float(np.sum(w)), 1e-30)
            out_obs[oname] = entry
        return {
            "n_events": int(sel["cc1pip_base"].size),
            "n_signal_full_hadronic": int(np.sum(sel["mask_full_hadronic"])),
            "observables": out_obs,
        }

    def evaluate_events(
        self,
        final_pdg_c12: np.ndarray,
        final_p4_c12: np.ndarray,
        slot_mask_c12: Optional[np.ndarray] = None,
        *,
        final_pdg_p: Optional[np.ndarray] = None,
        final_p4_p: Optional[np.ndarray] = None,
        slot_mask_p: Optional[np.ndarray] = None,
        mean_sigma_tot_c12_1e38: float,
        mean_sigma_tot_p_1e38: Optional[float] = None,
        observable_names: Sequence[str] = ("theta_adler",),
        weights_c12: Optional[np.ndarray] = None,
        weights_p: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        allow_c12_only: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate ``nu14_C12`` + ``nu14_p`` CH events against T2K CC1pi+ observables."""
        inds_c12 = self.event_inclusive_bin_indicators(
            final_pdg_c12,
            final_p4_c12,
            slot_mask_c12,
            observable_names=observable_names,
            weights=weights_c12,
            beam_dir=beam_dir,
            compute_kish_cov=True,
        )
        inds_p = None
        if final_pdg_p is not None and final_p4_p is not None:
            inds_p = self.event_inclusive_bin_indicators(
                final_pdg_p,
                final_p4_p,
                slot_mask_p,
                observable_names=observable_names,
                weights=weights_p,
                beam_dir=beam_dir,
                compute_kish_cov=True,
            )

        results: Dict[str, Any] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            ie_c12 = inds_c12["observables"][oname]
            ie_p = None if inds_p is None else inds_p["observables"][oname]
            y_pred, c_bank = _combine_ch_predictions_and_cov(
                widths=obs.widths,
                r_inc_c12=ie_c12["r_inc"],
                cov_r_c12=ie_c12["cov_r_inc"],
                sigma_tot_c12_1e38=mean_sigma_tot_c12_1e38,
                r_inc_p=None if ie_p is None else ie_p["r_inc"],
                cov_r_p=None if ie_p is None else ie_p["cov_r_inc"],
                sigma_tot_p_1e38=mean_sigma_tot_p_1e38,
                allow_c12_only=allow_c12_only,
                caller_name="T2KND280CC1PiEvaluator",
            )
            sc = obs.score_prediction(y_pred)
            sc["cov"] = obs.cov_tot_1e38
            sc["y_data"] = obs.y_data_1e38
            sc["y_pred"] = y_pred
            sc["c_bank_1e38"] = c_bank
            sc["c_bank_proj"] = 0.5 * ((obs.q_proj.T @ c_bank @ obs.q_proj) + (obs.q_proj.T @ c_bank @ obs.q_proj).T)
            sc["r_inc_c12"] = ie_c12["r_inc"]
            sc["r_inc_p"] = None if ie_p is None else ie_p["r_inc"]
            sc["n_signal_c12"] = ie_c12["n_signal"]
            sc["n_signal_p"] = 0 if ie_p is None else ie_p["n_signal"]
            results[oname] = sc

        return {
            "experiment": "t2k_nd280_cc1pi_1909",
            "n_events_c12": inds_c12["n_events"],
            "n_events_p": 0 if inds_p is None else inds_p["n_events"],
            "mean_sigma_tot_c12_1e38": float(mean_sigma_tot_c12_1e38),
            "mean_sigma_tot_p_1e38": None if mean_sigma_tot_p_1e38 is None else float(mean_sigma_tot_p_1e38),
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "obs": results,
            "observables": results,
        }

    def to_experiment_block_spec(
        self,
        observable_name: str = "theta_adler",
        *,
        beamline: str = "t2k_nd280_fhc",
        channel: str = "nu14_CH",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        return self.observables[observable_name].to_experiment_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
        )


# ---------------------------------------------------------------------------
# 2. MINERvA LE CC1pi+/- theta_pi on CH (2017 Updated Data Release)
# ---------------------------------------------------------------------------
def compute_minerva_w_exp(
    e_nu_gev: np.ndarray,
    p4_mu: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute true experimental hadronic invariant mass ``W_exp`` (GeV) per NuSTEC PRD 105 Eq. (17) / NUISANCE ``FitUtils::Wrec``."""
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    pmu = np.asarray(p4_mu, dtype=np.float64)
    n = int(e_nu.size)
    if pmu.shape != (n, 4):
        raise ValueError(f"Expected p4_mu shape ({n}, 4), got {pmu.shape}")
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    u_nu = _resolve_beam_unit(n, beam_dir)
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


def select_minerva_cc1pi_2017(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    e_nu_gev: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
    e_nu_min_gev: float = 1.5,
    e_nu_max_gev: float = 10.0,
    w_exp_max_gev: float = 1.4,
) -> Dict[str, Any]:
    """Select exact MINERvA 2017 CC1pi+/- signal (NUISANCE ``isCC1pip_MINERvA_2017`` / NuSTEC PRD 105 Sec. VIII).

    Signal cuts:
      - ``1.5 < E_nu < 10.0 GeV``
      - Exactly 1 ``mu-`` (PDG=13), 0 other leptons
      - Exactly 1 charged pion (``PDG in {211, -211}``); any additional baryons and neutral mesons (``pi0``) allowed
      - ``W_exp < 1.4 GeV``
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    if e_nu.shape != (n_ev,):
        raise ValueError(f"e_nu_gev shape {e_nu.shape} != ({n_ev},)")

    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    abs_pdg = np.abs(pdg)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)

    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & (
        (abs_pdg == 11)
        | (abs_pdg == 12)
        | (abs_pdg == 13)
        | (abs_pdg == 14)
        | (abs_pdg == 15)
        | (abs_pdg == 16)
    )
    is_cpi = active & ((pdg == PI_PLUS_PDG) | (pdg == PI_MINUS_PDG))

    topo_ok = (
        (e_nu > float(e_nu_min_gev))
        & (e_nu < float(e_nu_max_gev))
        & (np.sum(is_mu_minus, axis=1) == 1)
        & (np.sum(is_any_lepton, axis=1) == 1)
        & (np.sum(is_cpi, axis=1) == 1)
    )

    row_idx = np.arange(n_ev, dtype=np.int64)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    pi_slot = np.argmax(np.where(is_cpi, pmag, -1.0), axis=1)
    p4_mu = np.where(topo_ok[:, None], p4[row_idx, mu_slot], 0.0)
    p4_pi = np.where(topo_ok[:, None], p4[row_idx, pi_slot], 0.0)

    w_exp = compute_minerva_w_exp(e_nu, p4_mu, beam_dir=beam_dir)
    sig = topo_ok & np.isfinite(w_exp) & (w_exp < float(w_exp_max_gev))

    u_nu = _resolve_beam_unit(n_ev, beam_dir)
    v_pi = p4_pi[:, 1:4]
    p_pi_mag = np.linalg.norm(v_pi, axis=1)
    cos_th_pi = np.clip(np.einsum("ij,ij->i", v_pi, u_nu) / np.maximum(p_pi_mag, 1e-30), -1.0, 1.0)
    theta_pi_deg = np.degrees(np.arccos(cos_th_pi))

    return {
        "signal_mask": sig,
        "w_exp": w_exp,
        "theta_pi_deg": theta_pi_deg,
        "p4_mu": p4_mu,
        "p4_pi": p4_pi,
    }


class MINERvACC1Pi2017Evaluator:
    """Evaluator for MINERvA LE CC1pi+/- ``theta_pi`` on CH (2017 Updated Data Release)."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        flux_subdivide_gev: Optional[float] = 0.1,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)
        self.flux = ExternalFluxSpectrum.load_minerva_le_2016(
            self.data_dir,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=flux_subdivide_gev,
        )

        json_path = self.data_dir / "theta_pi_2017.json"
        if not json_path.exists():
            raise FileNotFoundError(f"MINERvA 2017 theta_pi JSON not found: {json_path}")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        edges = np.asarray(payload["edges_deg"], dtype=np.float64)
        vals_1e38 = np.asarray(payload["y_data_1e38"], dtype=np.float64)
        errs_1e38 = np.asarray(payload["err_tot_1e38"], dtype=np.float64)
        cov_1e38 = np.asarray(payload["cov_tot_1e38"], dtype=np.float64)
        cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)
        proj = corr_spd_projection(cov_1e38, corr_eig_tol=self.corr_eig_tol)
        widths = np.diff(edges)
        centers = 0.5 * (edges[:-1] + edges[1:])

        self.observables: Dict[str, ExternalObservableData] = {
            "theta_pi": ExternalObservableData(
                experiment="minerva_cc1pi_2017update",
                name="theta_pi",
                label=r"$\theta_\pi$ [deg]",
                unit="1e-38 cm^2 / deg / nucleon",
                edges=edges,
                widths=widths,
                centers=centers,
                y_data_1e38=vals_1e38,
                err_tot_1e38=errs_1e38,
                err_stat_1e38=None,
                cov_tot_1e38=cov_1e38,
                corr_tot=proj["corr"],
                q_proj=proj["q_proj"],
                c_proj=proj["c_proj"],
                y_proj=proj["q_proj"].T @ vals_1e38,
                corr_eigvals=proj["corr_eigvals"],
                n_null_dropped=proj["n_null_dropped"],
                min_eig_c_proj=proj["min_eig_c_proj"],
                cond_c_proj=proj["cond_c_proj"],
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="updated_20170311",
                source_file=str(json_path),
            )
        }

    @classmethod
    def load(cls, data_dir: str | Path, **kwargs: Any) -> "MINERvACC1Pi2017Evaluator":
        return cls(data_dir, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return ("theta_pi",)

    def observable(self, name: str = "theta_pi") -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        e_nu_gev: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        sel = select_minerva_cc1pi_2017(final_pdg, final_p4, e_nu_gev, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        obs = self.observables["theta_pi"]
        b_ids = _bin_1d_strict(sel["theta_pi_deg"], obs.edges, sig)
        ind = _indicator_from_bin_ids(b_ids, obs.n_bins)
        entry: Dict[str, Any] = {
            "indicator": ind,
            "bin_ids": b_ids,
            "n_signal": int(np.sum(sig)),
            "n_in_range": int(np.sum(b_ids >= 0)),
        }
        if compute_kish_cov:
            r_inc, cov_r, ess = compute_shared_event_kish_cov(ind, weights=weights)
            entry["r_inc"] = r_inc
            entry["cov_r_inc"] = cov_r
            entry["ess"] = ess
        else:
            if weights is None:
                entry["r_inc"] = np.mean(ind, axis=0) if ind.shape[0] > 0 else np.zeros(obs.n_bins)
            else:
                w = np.asarray(weights, dtype=np.float64)
                entry["r_inc"] = (w @ ind) / max(float(np.sum(w)), 1e-30)
        return {"n_events": int(sig.size), "observables": {"theta_pi": entry}}

    def evaluate_events(
        self,
        final_pdg_c12: np.ndarray,
        final_p4_c12: np.ndarray,
        slot_mask_c12: Optional[np.ndarray] = None,
        *,
        e_nu_c12: np.ndarray,
        final_pdg_p: Optional[np.ndarray] = None,
        final_p4_p: Optional[np.ndarray] = None,
        slot_mask_p: Optional[np.ndarray] = None,
        e_nu_p: Optional[np.ndarray] = None,
        mean_sigma_tot_c12_1e38: float,
        mean_sigma_tot_p_1e38: Optional[float] = None,
        weights_c12: Optional[np.ndarray] = None,
        weights_p: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        allow_c12_only: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate ``nu14_C12`` + ``nu14_p`` CH events against MINERvA 2017 ``theta_pi``."""
        inds_c12 = self.event_inclusive_bin_indicators(
            final_pdg_c12,
            final_p4_c12,
            e_nu_c12,
            slot_mask_c12,
            weights=weights_c12,
            beam_dir=beam_dir,
            compute_kish_cov=True,
        )
        inds_p = None
        if final_pdg_p is not None and final_p4_p is not None:
            if e_nu_p is None:
                raise ValueError("MINERvACC1Pi2017Evaluator: e_nu_p is required when final_pdg_p is provided")
            inds_p = self.event_inclusive_bin_indicators(
                final_pdg_p,
                final_p4_p,
                e_nu_p,
                slot_mask_p,
                weights=weights_p,
                beam_dir=beam_dir,
                compute_kish_cov=True,
            )

        obs = self.observables["theta_pi"]
        ie_c12 = inds_c12["observables"]["theta_pi"]
        ie_p = None if inds_p is None else inds_p["observables"]["theta_pi"]
        y_pred, c_bank = _combine_ch_predictions_and_cov(
            widths=obs.widths,
            r_inc_c12=ie_c12["r_inc"],
            cov_r_c12=ie_c12["cov_r_inc"],
            sigma_tot_c12_1e38=mean_sigma_tot_c12_1e38,
            r_inc_p=None if ie_p is None else ie_p["r_inc"],
            cov_r_p=None if ie_p is None else ie_p["cov_r_inc"],
            sigma_tot_p_1e38=mean_sigma_tot_p_1e38,
            allow_c12_only=allow_c12_only,
            caller_name="MINERvACC1Pi2017Evaluator",
        )
        sc = obs.score_prediction(y_pred)
        sc["cov"] = obs.cov_tot_1e38
        sc["y_data"] = obs.y_data_1e38
        sc["y_pred"] = y_pred
        sc["c_bank_1e38"] = c_bank
        sc["c_bank_proj"] = 0.5 * ((obs.q_proj.T @ c_bank @ obs.q_proj) + (obs.q_proj.T @ c_bank @ obs.q_proj).T)
        sc["r_inc_c12"] = ie_c12["r_inc"]
        sc["r_inc_p"] = None if ie_p is None else ie_p["r_inc"]
        sc["n_signal_c12"] = ie_c12["n_signal"]
        sc["n_signal_p"] = 0 if ie_p is None else ie_p["n_signal"]

        results = {"theta_pi": sc}
        return {
            "experiment": "minerva_cc1pi_2017update",
            "n_events_c12": inds_c12["n_events"],
            "n_events_p": 0 if inds_p is None else inds_p["n_events"],
            "mean_sigma_tot_c12_1e38": float(mean_sigma_tot_c12_1e38),
            "mean_sigma_tot_p_1e38": None if mean_sigma_tot_p_1e38 is None else float(mean_sigma_tot_p_1e38),
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "obs": results,
            "observables": results,
        }

    def to_experiment_block_spec(
        self,
        observable_name: str = "theta_pi",
        *,
        beamline: str = "numi_le_fhc",
        channel: str = "nu14_CH",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        return self.observables[observable_name].to_experiment_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
        )


# ---------------------------------------------------------------------------
# 3. MINERvA LE CCinc (q_3, E_avail) on CH (PRL 116, 071802 / arXiv:1511.05944v4)
# ---------------------------------------------------------------------------
def compute_minerva_q3_eavail(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    e_nu_gev: np.ndarray,
    p4_mu: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute exact MINERvA PRL 116, 071802 ``q_3`` and ``E_avail`` (GeV).

    - ``q_3 = sqrt(Q^2 + q_0^2)`` with ``q_0 = E_nu - E_mu`` and
      ``Q^2 = 2 E_nu (E_mu - p_mu cos(theta_mu)) - m_mu^2``.
    - ``E_avail = sum T_p + sum T_{pi+-} + sum E_{pi0, e+-, gamma, K+-}`` (excludes muons,
      neutrons, neutrinos, and nuclear remnants ``|pdg| >= 1e9``).
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    pmu = np.asarray(p4_mu, dtype=np.float64)
    n_ev = int(pdg.shape[0])
    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    u_nu = _resolve_beam_unit(n_ev, beam_dir)
    e_mu, v_mu = pmu[:, 0], pmu[:, 1:4]
    p_mu_mag = np.linalg.norm(v_mu, axis=1)
    cos_th_mu = np.clip(np.einsum("ij,ij->i", v_mu, u_nu) / np.maximum(p_mu_mag, 1e-30), -1.0, 1.0)
    m_mu_sq = np.maximum(e_mu * e_mu - p_mu_mag * p_mu_mag, 0.0)
    q0 = e_nu - e_mu
    q2 = 2.0 * e_nu * (e_mu - p_mu_mag * cos_th_mu) - m_mu_sq
    q3 = np.sqrt(np.maximum(q2 + q0 * q0, 0.0))

    # Available energy (PRL 116, 071802 & NUISANCE GetErecoil_MINERvA_LowRecoil)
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

    is_em_kaon = active & ((pdg == PI_ZERO_PDG) | (abs_pdg == 11) | (pdg == 22) | (abs_pdg == KAON_CHARGED_PDG))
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


def select_minerva_ccinc_low_recoil(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    e_nu_gev: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
    e_nu_min_gev: float = 2.0,
    e_nu_max_gev: float = 6.0,
    e_mu_min_gev: float = 1.5,
    theta_mu_max_deg: float = 20.0,
) -> Dict[str, Any]:
    """Select exact MINERvA PRL 116, 071802 CC-inclusive low-recoil signal (NUISANCE ``isCCincLowRecoil_MINERvA``)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    if e_nu.shape != (n_ev,):
        raise ValueError(f"e_nu_gev shape {e_nu.shape} != ({n_ev},)")

    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    is_mu_minus = active & (pdg == MUON_PDG)
    has_mu = np.any(is_mu_minus, axis=1)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    row_idx = np.arange(n_ev, dtype=np.int64)
    p4_mu = np.where(has_mu[:, None], p4[row_idx, mu_slot], 0.0)

    kin = compute_minerva_q3_eavail(pdg, p4, e_nu, p4_mu, mask, beam_dir=beam_dir)
    cos_cut = math.cos(math.radians(float(theta_mu_max_deg)))
    sig = (
        has_mu
        & (e_nu > float(e_nu_min_gev))
        & (e_nu < float(e_nu_max_gev))
        & (kin["e_mu"] >= float(e_mu_min_gev))
        & (kin["cos_theta_mu"] >= cos_cut)
    )
    return {
        "signal_mask": sig,
        "p4_mu": p4_mu,
        "kinematics": kin,
    }


@dataclass(frozen=True)
class MINERvACCIncCell:
    flat_idx: int
    ix: int
    iy: int
    q3_lo: float
    q3_hi: float
    eavail_lo: float
    eavail_hi: float
    area: float


class MINERvACCIncEvaluator:
    """Evaluator for MINERvA LE CCinc ``(q_3, E_avail)`` on CH (PRL 116, 071802 / arXiv:1511.05944v4)."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        corr_eig_tol: float = 1e-11,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        import uproot

        self.data_dir = Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)
        root_path = self.data_dir / "supplemental.root"
        if not root_path.exists():
            raise FileNotFoundError(f"MINERvA CCinc supplemental.root not found: {root_path}")

        with uproot.open(root_path) as rf:
            h2 = rf["crossSection"]
            vals2d = np.asarray(h2.values(flow=False), dtype=np.float64)
            vec = np.asarray(rf["crossSectionVector"].member("fElements"), dtype=np.float64)
            cov = np.asarray(rf["covarianceMatrix"].member("fElements"), dtype=np.float64)
            hf = rf["flux"]
            flux_vals = np.asarray(hf.values(flow=False), dtype=np.float64)
            flux_edges = np.asarray(hf.axis().edges(flow=False), dtype=np.float64)

        # Clean 2-decimal rounded edges matching supplemental.txt Table II (removes ROOT float32 .299/.399/.799)
        xe_clean = np.round(np.asarray(h2.axis(0).edges(flow=False), dtype=np.float64), 3)
        ye_clean = np.round(np.asarray(h2.axis(1).edges(flow=False), dtype=np.float64), 3)

        cells: List[MINERvACCIncCell] = []
        cell_lookup = np.full(vals2d.shape, -1, dtype=np.int32)
        for ix in range(vals2d.shape[0]):
            for iy in range(vals2d.shape[1]):
                if vals2d[ix, iy] != 0.0:
                    idx = len(cells)
                    dq3 = float(xe_clean[ix + 1] - xe_clean[ix])
                    dea = float(ye_clean[iy + 1] - ye_clean[iy])
                    cells.append(
                        MINERvACCIncCell(
                            flat_idx=idx,
                            ix=ix,
                            iy=iy,
                            q3_lo=float(xe_clean[ix]),
                            q3_hi=float(xe_clean[ix + 1]),
                            eavail_lo=float(ye_clean[iy]),
                            eavail_hi=float(ye_clean[iy + 1]),
                            area=dq3 * dea,
                        )
                    )
                    cell_lookup[ix, iy] = idx

        n_bins = len(cells)
        if n_bins != 67 or vec.size != 67:
            raise ValueError(f"Expected 67 active bins in MINERvA 1511, got {n_bins} / {vec.size}")

        # Convert cross section & covariance to 10^{-38} cm^2 / GeV^2 / nucleon
        vals_1e38 = vec * 1.0e38
        cov_1e38 = cov.reshape(n_bins, n_bins) * 1.0e76
        cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)
        errs_1e38 = np.sqrt(np.maximum(np.diag(cov_1e38), 0.0))
        areas = np.asarray([c.area for c in cells], dtype=np.float64)

        # Use the exact [2.0, 6.0) GeV flux window (40 bins matching supplemental.txt Table I;
        # supplemental.root carries a boundary artifact bin at [6.0, 6.1) outside 2 < E_nu < 6 GeV)
        e_lo_f = flux_edges[:-1]
        e_hi_f = flux_edges[1:]
        in_win = (e_lo_f >= 2.0 - 1e-9) & (e_hi_f <= 6.0 + 1e-9)
        e_lo_f = e_lo_f[in_win]
        e_hi_f = e_hi_f[in_win]
        phi_cm2_bin = (flux_vals[in_win] * 1.0e-4) * (e_hi_f - e_lo_f)
        self.flux = ExternalFluxSpectrum.from_binned_flux(
            name="minerva_le_ccinc_2_6_gev",
            beamline="numi_le_fhc",
            e_lo_full=e_lo_f,
            e_hi_full=e_hi_f,
            phi_bin_full=phi_cm2_bin,
            e_min_support=2.0,
            e_max_support=6.0,
            subdivide_gev=None,
            source_file=str(root_path),
        )

        self.q3_edges = xe_clean
        self.eavail_edges = ye_clean
        self.cells = cells
        self.cell_lookup = cell_lookup
        self.areas = areas

        proj = corr_spd_projection(cov_1e38, corr_eig_tol=self.corr_eig_tol)
        self.observables: Dict[str, ExternalObservableData] = {
            "q3_eavail": ExternalObservableData(
                experiment="minerva_ccinc_q3_eavail_1511",
                name="q3_eavail",
                label=r"$(q_3, E_{\mathrm{avail}})$ bin",
                unit="1e-38 cm^2 / GeV^2 / nucleon",
                edges=np.arange(n_bins + 1, dtype=np.float64),
                widths=areas,
                centers=np.arange(n_bins, dtype=np.float64) + 0.5,
                y_data_1e38=vals_1e38,
                err_tot_1e38=errs_1e38,
                err_stat_1e38=None,
                cov_tot_1e38=cov_1e38,
                corr_tot=proj["corr"],
                q_proj=proj["q_proj"],
                c_proj=proj["c_proj"],
                y_proj=proj["q_proj"].T @ vals_1e38,
                corr_eigvals=proj["corr_eigvals"],
                n_null_dropped=proj["n_null_dropped"],
                min_eig_c_proj=proj["min_eig_c_proj"],
                cond_c_proj=proj["cond_c_proj"],
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="prl116_erratum_v4",
                source_file=str(root_path),
            )
        }

    @classmethod
    def load(cls, data_dir: str | Path, **kwargs: Any) -> "MINERvACCIncEvaluator":
        return cls(data_dir, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return ("q3_eavail",)

    def observable(self, name: str = "q3_eavail") -> ExternalObservableData:
        return self.observables[name]

    def _bin_2d_cells(self, q3: np.ndarray, e_avail: np.ndarray, sig: np.ndarray) -> np.ndarray:
        n_ev = int(sig.size)
        b_ids = np.full(n_ev, -1, dtype=np.int32)
        valid = sig & np.isfinite(q3) & np.isfinite(e_avail) & (q3 >= 0.0) & (q3 < 0.8) & (e_avail >= 0.0) & (e_avail < 0.8)
        if not np.any(valid):
            return b_ids
        ix = np.searchsorted(self.q3_edges, q3[valid], side="right") - 1
        iy = np.searchsorted(self.eavail_edges, e_avail[valid], side="right") - 1
        in_grid = (ix >= 0) & (ix < self.cell_lookup.shape[0]) & (iy >= 0) & (iy < self.cell_lookup.shape[1])
        cand = np.flatnonzero(valid)
        if np.any(in_grid):
            flat = self.cell_lookup[ix[in_grid], iy[in_grid]]
            hit = flat >= 0
            if np.any(hit):
                b_ids[cand[in_grid][hit]] = flat[hit]
        return b_ids

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        e_nu_gev: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        sel = select_minerva_ccinc_low_recoil(final_pdg, final_p4, e_nu_gev, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        obs = self.observables["q3_eavail"]
        b_ids = self._bin_2d_cells(kin["q3"], kin["e_avail"], sig)
        ind = _indicator_from_bin_ids(b_ids, obs.n_bins)
        entry: Dict[str, Any] = {
            "indicator": ind,
            "bin_ids": b_ids,
            "n_signal": int(np.sum(sig)),
            "n_in_range": int(np.sum(b_ids >= 0)),
        }
        if compute_kish_cov:
            r_inc, cov_r, ess = compute_shared_event_kish_cov(ind, weights=weights)
            entry["r_inc"] = r_inc
            entry["cov_r_inc"] = cov_r
            entry["ess"] = ess
        else:
            if weights is None:
                entry["r_inc"] = np.mean(ind, axis=0) if ind.shape[0] > 0 else np.zeros(obs.n_bins)
            else:
                w = np.asarray(weights, dtype=np.float64)
                entry["r_inc"] = (w @ ind) / max(float(np.sum(w)), 1e-30)
        return {"n_events": int(sig.size), "observables": {"q3_eavail": entry}}

    def evaluate_events(
        self,
        final_pdg_c12: np.ndarray,
        final_p4_c12: np.ndarray,
        slot_mask_c12: Optional[np.ndarray] = None,
        *,
        e_nu_c12: np.ndarray,
        final_pdg_p: Optional[np.ndarray] = None,
        final_p4_p: Optional[np.ndarray] = None,
        slot_mask_p: Optional[np.ndarray] = None,
        e_nu_p: Optional[np.ndarray] = None,
        mean_sigma_tot_c12_1e38: float,
        mean_sigma_tot_p_1e38: Optional[float] = None,
        weights_c12: Optional[np.ndarray] = None,
        weights_p: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        allow_c12_only: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate ``nu14_C12`` + ``nu14_p`` CH events against MINERvA 2016 ``(q_3, E_avail)``."""
        inds_c12 = self.event_inclusive_bin_indicators(
            final_pdg_c12,
            final_p4_c12,
            e_nu_c12,
            slot_mask_c12,
            weights=weights_c12,
            beam_dir=beam_dir,
            compute_kish_cov=True,
        )
        inds_p = None
        if final_pdg_p is not None and final_p4_p is not None:
            if e_nu_p is None:
                raise ValueError("MINERvACCIncEvaluator: e_nu_p is required when final_pdg_p is provided")
            inds_p = self.event_inclusive_bin_indicators(
                final_pdg_p,
                final_p4_p,
                e_nu_p,
                slot_mask_p,
                weights=weights_p,
                beam_dir=beam_dir,
                compute_kish_cov=True,
            )

        obs = self.observables["q3_eavail"]
        ie_c12 = inds_c12["observables"]["q3_eavail"]
        ie_p = None if inds_p is None else inds_p["observables"]["q3_eavail"]
        y_pred, c_bank = _combine_ch_predictions_and_cov(
            widths=obs.widths,
            r_inc_c12=ie_c12["r_inc"],
            cov_r_c12=ie_c12["cov_r_inc"],
            sigma_tot_c12_1e38=mean_sigma_tot_c12_1e38,
            r_inc_p=None if ie_p is None else ie_p["r_inc"],
            cov_r_p=None if ie_p is None else ie_p["cov_r_inc"],
            sigma_tot_p_1e38=mean_sigma_tot_p_1e38,
            allow_c12_only=allow_c12_only,
            caller_name="MINERvACCIncEvaluator",
        )
        sc = obs.score_prediction(y_pred)
        sc["cov"] = obs.cov_tot_1e38
        sc["y_data"] = obs.y_data_1e38
        sc["y_pred"] = y_pred
        sc["c_bank_1e38"] = c_bank
        sc["c_bank_proj"] = 0.5 * ((obs.q_proj.T @ c_bank @ obs.q_proj) + (obs.q_proj.T @ c_bank @ obs.q_proj).T)
        sc["r_inc_c12"] = ie_c12["r_inc"]
        sc["r_inc_p"] = None if ie_p is None else ie_p["r_inc"]
        sc["n_signal_c12"] = ie_c12["n_signal"]
        sc["n_signal_p"] = 0 if ie_p is None else ie_p["n_signal"]

        results = {"q3_eavail": sc}
        return {
            "experiment": "minerva_ccinc_q3_eavail_1511",
            "n_events_c12": inds_c12["n_events"],
            "n_events_p": 0 if inds_p is None else inds_p["n_events"],
            "mean_sigma_tot_c12_1e38": float(mean_sigma_tot_c12_1e38),
            "mean_sigma_tot_p_1e38": None if mean_sigma_tot_p_1e38 is None else float(mean_sigma_tot_p_1e38),
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "obs": results,
            "observables": results,
        }

    def to_experiment_block_spec(
        self,
        observable_name: str = "q3_eavail",
        *,
        beamline: str = "numi_le_fhc",
        channel: str = "nu14_CH",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        return self.observables[observable_name].to_experiment_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
        )
