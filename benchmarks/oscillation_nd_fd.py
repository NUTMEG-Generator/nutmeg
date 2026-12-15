"""Downstream ND -> FD Oscillation & E_nu^rec-Bias Extraction Benchmark using UQReleaseBundle.

Implements Workstream 3 (Track 5b-2) — propagating ND-constrained cross-section & flux
uncertainties from ``UQReleaseBundle`` (exact ``TangentBasisV80`` JVP reweighting, Track 3
GL(d)-invariant ``rank_aware_neff`` ``T1 x T2`` covariance, and ``BNBSharedFluxBasis`` /
``MultiExperimentRateShapeTarget`` shared-beamline profiling) into DUNE-like and T2K-like
Far Detector (FD) oscillated ``E_nu^rec`` spectra and frequentist oscillation-parameter
extraction of ``(dm2_32, sin2_th23)`` (plus optional ``nu_e`` appearance ``delta_CP`` mode).

Core capabilities:
  1. **Exact 2-flavor & 3-flavor oscillation physics:**
     Vacuum 2-flavor ``P(nu_mu -> nu_mu)`` with analytic derivatives, and exact 3-flavor
     PMNS + constant-density Earth-crust matter eigensystem for both ``nu_mu`` disappearance
     and ``nu_e`` appearance (``delta_CP`` sensitivity, ``nu`` and ``anti-nu``).
  2. **Event-level ``E_nu^rec`` reconstruction & migration matrices:**
     - **DUNE-like** (``L = 1300 km``, ``Ar40``, calorimetric ``E_nu^cal = E_lep + E_had_vis``
       with realistic neutron invisibility, proton/pion thresholds, and nuclear binding offset).
     - **T2K-like** (``L = 295 km``, ``CH`` / ``O16``, CC0pi QE kinematic ``E_nu^QE`` with
       2p2h & absorbed-pion downward bias).
     - Strictly excludes ``9-10 GeV`` incoming neutrino energies (``E_nu < 9.0 GeV``).
  3. **Direct ``UQReleaseBundle`` + Track 3 ``rank_aware_neff`` ND -> FD propagation:**
     Propagates (a) Unadapted Base, (b) ND-adapted T2-only, (c) Mode A standalone ``T1 x T2``
     (``rank_aware_neff``), and (d) Mode B beamline-calibrated ``T1 x T2`` (shared-beamline
     ``rho_nd_fd`` flux cancellation via ``compute_same_beamline_transfer_cov``) into strictly
     SPD FD ``E_nu^rec`` covariance matrices.
  4. **Profile-likelihood + Gauss-Newton extraction & frequentist calibration metrics:**
     Computes exact 2D profile-likelihood contours, Gauss-Newton refined best-fit parameters,
     68% / 90% frequentist contour coverage, 1D/2D Winkler scores, contour area efficiency,
     parameter bias ``|hat_theta - theta_true|``, and ``E_nu^rec`` bias shifts across held-out
     true generators (``GiBUU``, ``NuWro``, ``CRPA``, ``NEUT``, etc.).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm as norm_dist

from nutmeg.experiments.kinematics import is_meson_pdg_array
from nutmeg.uq.bounds import (
    DEFAULT_T1_SHRINKAGE_MODE,
    DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
    SUPPORTED_T1_SHRINKAGE_MODES,
    compute_invariant_v25_t1_cov,
    compute_rank_aware_t1_shrinkage,
)
from nutmeg.uq.linalg import (
    build_equilibrated_whitener as _build_equilibrated_whitener,
)
from nutmeg.uq.rate_flux import (
    BNBSharedFluxBasis,
    compute_same_beamline_transfer_cov,
)
from nutmeg.uq.tangents import (
    CustomObservableUQResult,
    UQReleaseBundle,
    reweight_events_exp_tilt,
)
from nutmeg.uq.tension import (
    ExperimentBlockSpec,
    MultiExperimentRateShapeTarget,
)

# ---------------------------------------------------------------------------
# Physical Constants
# ---------------------------------------------------------------------------
# Exact PDG oscillation phase constant: 1 / (4 * hbar*c [GeV*fm]) = 1.2669326791370853
OSC_PHASE_CONST: float = 1.0 / (4.0 * 0.1973269804)
# Matter potential A = 2 * sqrt(2) * G_F * N_e * E = MATTER_POTENTIAL_CONST * (Y_e * rho[g/cm^3]) * E[GeV] [eV^2]
MATTER_POTENTIAL_CONST: float = (
    2.0 * math.sqrt(2.0) * 1.1663788e-5 * 6.02214076e23 * ((1.973269804e-14) ** 3) * 1.0e18
)

PROTON_MASS_GEV: float = 0.93827208816
NEUTRON_MASS_GEV: float = 0.93956542052
MUON_MASS_GEV: float = 0.1056583755
ELECTRON_MASS_GEV: float = 0.00051099895
PION_CHARGED_MASS_GEV: float = 0.13957039
PION_NEUTRAL_MASS_GEV: float = 0.1349768

MODEL_E_MAX_STRICT_GEV: float = 9.0  # Repository contract: strictly exclude 9-10 GeV rows

# Exact Wilks chi2 critical values for 2D contours (df = 2) and 1D profile intervals (df = 1)
CHI2_2D_68: float = float(chi2_dist.ppf(0.6826894921370859, df=2))  # 2.295748928898636
CHI2_2D_90: float = float(chi2_dist.ppf(0.90, df=2))                # 4.605170185988092
CHI2_1D_68: float = float(chi2_dist.ppf(0.6826894921370859, df=1))  # 1.000000000000000
CHI2_1D_90: float = float(chi2_dist.ppf(0.90, df=1))                # 2.705543454095404
Z_1D_68: float = float(norm_dist.ppf(0.5 + 0.5 * 0.6826894921370859))
Z_1D_90: float = float(norm_dist.ppf(0.5 + 0.5 * 0.90))

ARM_NAMES: Tuple[str, ...] = (
    "base_unadapted",
    "nd_adapted_t2_only",
    "mode_a_t1xt2",
    "mode_b_t1xt2",
)

ARM_DISPLAY_LABELS: Dict[str, str] = {
    "base_unadapted": "Unadapted Base",
    "nd_adapted_t2_only": "ND-Adapted T2-Only",
    "mode_a_t1xt2": r"Mode A $T_1 \times T_2$ (rank-aware)",
    "mode_b_t1xt2": r"Mode B $T_1 \times T_2$ (beamline-cal)",
}


# ---------------------------------------------------------------------------
# 1. Exact 2-Flavor & 3-Flavor Oscillation Probability Engine
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OscillationParams:
    """Standard 3-flavor PMNS oscillation parameter set (Normal Ordering defaults, NuFIT-like)."""

    dm2_32: float = 2.45e-3       # eV^2
    sin2_th23: float = 0.545      # upper octant (non-degenerate away from 0.50)
    dm2_21: float = 7.53e-5       # eV^2
    sin2_th12: float = 0.307
    sin2_th13: float = 0.0220
    delta_cp: float = -0.5 * math.pi  # rad (maximal CP violation)
    antineutrino: bool = False

    def with_overrides(self, **kwargs: Any) -> "OscillationParams":
        data = {
            "dm2_32": self.dm2_32,
            "sin2_th23": self.sin2_th23,
            "dm2_21": self.dm2_21,
            "sin2_th12": self.sin2_th12,
            "sin2_th13": self.sin2_th13,
            "delta_cp": self.delta_cp,
            "antineutrino": self.antineutrino,
        }
        data.update(kwargs)
        return OscillationParams(**data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dm2_32": float(self.dm2_32),
            "sin2_th23": float(self.sin2_th23),
            "dm2_21": float(self.dm2_21),
            "sin2_th12": float(self.sin2_th12),
            "sin2_th13": float(self.sin2_th13),
            "delta_cp": float(self.delta_cp),
            "antineutrino": bool(self.antineutrino),
        }


def pmns_matrix(params: OscillationParams) -> np.ndarray:
    """Construct exact 3x3 unitary PMNS mixing matrix ``U = R_23 @ U_13(delta_CP) @ R_12``."""
    s12_sq = float(np.clip(params.sin2_th12, 0.0, 1.0))
    s13_sq = float(np.clip(params.sin2_th13, 0.0, 1.0))
    s23_sq = float(np.clip(params.sin2_th23, 0.0, 1.0))
    s12, c12 = math.sqrt(s12_sq), math.sqrt(1.0 - s12_sq)
    s13, c13 = math.sqrt(s13_sq), math.sqrt(1.0 - s13_sq)
    s23, c23 = math.sqrt(s23_sq), math.sqrt(1.0 - s23_sq)
    e_minus = complex(math.cos(params.delta_cp), -math.sin(params.delta_cp))
    e_plus = complex(math.cos(params.delta_cp), math.sin(params.delta_cp))

    r23 = np.array(
        [[1.0, 0.0, 0.0], [0.0, c23, s23], [0.0, -s23, c23]],
        dtype=np.complex128,
    )
    u13 = np.array(
        [[c13, 0.0, s13 * e_minus], [0.0, 1.0, 0.0], [-s13 * e_plus, 0.0, c13]],
        dtype=np.complex128,
    )
    r12 = np.array(
        [[c12, s12, 0.0], [-s12, c12, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.complex128,
    )
    return r23 @ u13 @ r12


def osc_prob_2flavor_numu_survival(
    e_nu_gev: np.ndarray,
    baseline_km: float,
    dm2_32: float,
    sin2_th23: float,
) -> np.ndarray:
    """Exact 2-flavor vacuum ``nu_mu -> nu_mu`` survival probability."""
    e = np.maximum(np.asarray(e_nu_gev, dtype=np.float64), 1e-9)
    s2 = float(np.clip(sin2_th23, 0.0, 1.0))
    sin2_2th23 = 4.0 * s2 * (1.0 - s2)
    phase = OSC_PHASE_CONST * float(dm2_32) * float(baseline_km) / e
    prob = 1.0 - sin2_2th23 * (np.sin(phase) ** 2)
    return np.clip(prob, 0.0, 1.0)


def osc_prob_2flavor_and_grad(
    e_nu_gev: np.ndarray,
    baseline_km: float,
    dm2_32: float,
    sin2_th23: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2-flavor survival probability and analytic ``(dP/d dm2_32, dP/d sin2_th23)``."""
    e = np.maximum(np.asarray(e_nu_gev, dtype=np.float64), 1e-9)
    s2 = float(np.clip(sin2_th23, 0.0, 1.0))
    sin2_2th23 = 4.0 * s2 * (1.0 - s2)
    dsin2_2th_ds2 = 4.0 * (1.0 - 2.0 * s2)
    alpha = OSC_PHASE_CONST * float(baseline_km) / e
    phase = alpha * float(dm2_32)
    sin_p = np.sin(phase)
    sin_2p = np.sin(2.0 * phase)
    prob = np.clip(1.0 - sin2_2th23 * (sin_p ** 2), 0.0, 1.0)
    dp_ddm2 = -sin2_2th23 * sin_2p * alpha
    dp_ds2 = -dsin2_2th_ds2 * (sin_p ** 2)
    return prob, dp_ddm2, dp_ds2


def osc_prob_3flavor_matrix(
    e_nu_gev: np.ndarray,
    baseline_km: float,
    params: OscillationParams,
    *,
    matter_density_g_cm3: float = 0.0,
    electron_fraction: float = 0.5,
) -> np.ndarray:
    """Exact 3-flavor transition probability matrix ``P[i, alpha, beta] = P(nu_alpha -> nu_beta; E_i)``.

    Flavor index convention: ``0 = e``, ``1 = mu``, ``2 = tau``.
    Solves the exact constant-density matter Hamiltonian via vectorized Hermitian ``eigh``.
    """
    e = np.maximum(np.asarray(e_nu_gev, dtype=np.float64).reshape(-1), 1e-9)
    n_e = int(e.size)
    u = pmns_matrix(params)
    if params.antineutrino:
        u = np.conj(u)

    dm2_21 = float(params.dm2_21)
    dm2_31 = float(params.dm2_32) + dm2_21
    m2_diag = np.array([0.0, dm2_21, dm2_31], dtype=np.float64)

    # Vacuum Hamiltonian numerator (2 * E * H_vac) in eV^2
    h_vac = (u * m2_diag[None, :]) @ u.conj().T
    h_vac = 0.5 * (h_vac + h_vac.conj().T)

    # Matter potential A(E) = +/- 2 * sqrt(2) * G_F * N_e * E [eV^2]
    sign = -1.0 if params.antineutrino else 1.0
    a_matter = sign * MATTER_POTENTIAL_CONST * float(electron_fraction) * float(matter_density_g_cm3) * e

    h_batch = np.broadcast_to(h_vac[None, :, :], (n_e, 3, 3)).copy()
    h_batch[:, 0, 0] += a_matter

    evals, evecs = np.linalg.eigh(h_batch)  # evals: (N_E, 3), evecs: (N_E, 3, 3)
    # Evolution phase: exp(-i * (lambda_j * L) / (2 * E)) = exp(-i * 2 * OSC_PHASE_CONST * lambda_j * L / E)
    phases = (-2.0 * OSC_PHASE_CONST * float(baseline_km)) * (evals / e[:, None])
    exp_ph = np.exp(1j * phases)  # (N_E, 3)

    # Amplitude A[n, alpha, beta] = sum_j evecs[n, beta, j] * conj(evecs[n, alpha, j]) * exp_ph[n, j]
    amp = np.einsum("nbj,naj,nj->nab", evecs, np.conj(evecs), exp_ph)
    probs = np.real(amp * np.conj(amp))
    probs = np.clip(probs, 0.0, 1.0)
    # Enforce exact numerical row normalization
    row_sum = np.sum(probs, axis=-1, keepdims=True)
    probs = np.divide(probs, row_sum, out=probs, where=row_sum > 0.0)
    return probs


def eval_osc_probabilities(
    e_nu_gev: np.ndarray,
    baseline_km: float,
    params: OscillationParams,
    *,
    osc_model: str = "3flavor",
    channel: str = "numu_disapp",
    matter_density_g_cm3: float = 0.0,
    electron_fraction: float = 0.5,
) -> np.ndarray:
    """Evaluate ``P(nu_mu -> nu_mu)`` or ``P(nu_mu -> nu_e)`` on an energy array ``e_nu_gev``."""
    model = str(osc_model).strip().lower()
    chan = str(channel).strip().lower()
    if model == "2flavor":
        if chan != "numu_disapp":
            raise ValueError(f"2flavor mode only supports channel='numu_disapp', got {channel!r}")
        return osc_prob_2flavor_numu_survival(e_nu_gev, baseline_km, params.dm2_32, params.sin2_th23)
    if model != "3flavor":
        raise ValueError(f"Unsupported osc_model={osc_model!r}; expected '2flavor' or '3flavor'")
    p_mat = osc_prob_3flavor_matrix(
        e_nu_gev,
        baseline_km,
        params,
        matter_density_g_cm3=matter_density_g_cm3,
        electron_fraction=electron_fraction,
    )
    if chan == "numu_disapp":
        return p_mat[:, 1, 1]
    if chan == "nue_app":
        return p_mat[:, 1, 0]
    raise ValueError(f"Unsupported oscillation channel={channel!r}; expected 'numu_disapp' or 'nue_app'")


# ---------------------------------------------------------------------------
# 2. Experiment Presets (DUNE-like Ar40 Calorimetric & T2K-like CH/O16 QE)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentOscConfig:
    """Configuration for a DUNE-like or T2K-like ND -> FD oscillation extraction benchmark."""

    name: str
    channel: str
    target_nucleus: str
    baseline_km: float
    matter_density_g_cm3: float
    electron_fraction: float
    reco_mode: str                         # 'calorimetric' or 'qe_kinematic'
    osc_model: str                         # '3flavor' or '2flavor'
    e_true_edges: np.ndarray               # (N_t + 1,) GeV, strictly <= 9.0 GeV
    e_rec_edges: np.ndarray                # (N_r + 1,) GeV
    e_lo_support: float = 0.20
    e_hi_support: float = 8.00
    include_nue_appearance: bool = False
    target_fd_unosc_events: float = 6000.0
    target_nd_events: float = 200000.0
    rho_nd_fd: float = 0.92
    fd_det_rel_err: float = 0.025
    fd_det_corr_len_bins: float = 2.0
    flux_rel_err: float = 0.075
    flux_n_poly: int = 4
    nc_bkg_frac: float = 0.02
    nue_intrinsic_bkg_frac: float = 0.012
    nue_app_eff_ratio: float = 0.85
    # Calorimetric reconstruction parameters (DUNE-like Ar40)
    lepton_res_frac: float = 0.04
    had_res_frac: float = 0.12
    angle_res_rad: float = 0.02
    proton_ke_threshold_gev: float = 0.040
    pion_ke_threshold_gev: float = 0.025
    neutron_vis_frac: float = 0.20
    binding_offset_per_proton_gev: float = 0.030
    # QE kinematic reconstruction parameters (T2K-like CH / O16)
    qe_binding_energy_gev: float = 0.025
    min_muon_momentum_gev: float = 0.20
    require_cc0pi: bool = True
    # Parameter fit domain bounds
    dm2_bounds: Tuple[float, float] = (1.80e-3, 3.20e-3)
    sin2_th23_bounds: Tuple[float, float] = (0.35, 0.72)

    @property
    def n_true_bins(self) -> int:
        return int(self.e_true_edges.size) - 1

    @property
    def n_rec_bins(self) -> int:
        return int(self.e_rec_edges.size) - 1

    @property
    def e_true_mid(self) -> np.ndarray:
        return 0.5 * (self.e_true_edges[:-1] + self.e_true_edges[1:])

    @property
    def e_rec_mid(self) -> np.ndarray:
        return 0.5 * (self.e_rec_edges[:-1] + self.e_rec_edges[1:])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "channel": self.channel,
            "target_nucleus": self.target_nucleus,
            "baseline_km": float(self.baseline_km),
            "matter_density_g_cm3": float(self.matter_density_g_cm3),
            "electron_fraction": float(self.electron_fraction),
            "reco_mode": self.reco_mode,
            "osc_model": self.osc_model,
            "n_true_bins": self.n_true_bins,
            "n_rec_bins": self.n_rec_bins,
            "e_true_edges": self.e_true_edges.tolist(),
            "e_rec_edges": self.e_rec_edges.tolist(),
            "e_lo_support": float(self.e_lo_support),
            "e_hi_support": float(self.e_hi_support),
            "include_nue_appearance": bool(self.include_nue_appearance),
            "target_fd_unosc_events": float(self.target_fd_unosc_events),
            "target_nd_events": float(self.target_nd_events),
            "rho_nd_fd": float(self.rho_nd_fd),
            "fd_det_rel_err": float(self.fd_det_rel_err),
            "flux_rel_err": float(self.flux_rel_err),
            "neutron_vis_frac": float(self.neutron_vis_frac),
            "qe_binding_energy_gev": float(self.qe_binding_energy_gev),
            "dm2_bounds": [float(x) for x in self.dm2_bounds],
            "sin2_th23_bounds": [float(x) for x in self.sin2_th23_bounds],
        }


def make_dune_like_config(
    *,
    e_lo_support: float = 0.20,
    e_hi_support: float = 8.00,
    osc_model: str = "3flavor",
    include_nue_appearance: bool = False,
    target_fd_unosc_events: float = 6000.0,
    rho_nd_fd: float = 0.92,
    neutron_vis_frac: float = 0.20,
) -> ExperimentOscConfig:
    """Create canonical DUNE-like L=1300 km Ar40 calorimetric ``E_nu^rec`` config."""
    e_hi = min(float(e_hi_support), MODEL_E_MAX_STRICT_GEV - 1e-6)
    e_lo = max(float(e_lo_support), 0.11)
    # 50-MeV true bins up to 4 GeV, 200-MeV bins from 4 to e_hi
    e_true_lo = np.arange(e_lo, min(4.0, e_hi) + 1e-9, 0.10, dtype=np.float64)
    if e_hi > 4.0 + 1e-6:
        e_true_hi = np.arange(4.25, e_hi + 1e-9, 0.25, dtype=np.float64)
        e_true_edges = np.concatenate([e_true_lo, e_true_hi])
    else:
        e_true_edges = e_true_lo
    if e_true_edges[-1] < e_hi - 1e-6:
        e_true_edges = np.append(e_true_edges, e_hi)

    # DUNE-like FD E_nu^rec bins covering first dip (~2.55 GeV) and second dip (~0.85 GeV)
    e_rec_edges = np.array(
        [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75,
         3.00, 3.25, 3.50, 3.75, 4.00, 4.50, 5.00, 5.50, 6.00, 7.00, min(8.00, e_hi)],
        dtype=np.float64,
    )
    e_rec_edges = np.unique(e_rec_edges[e_rec_edges <= e_hi + 1e-9])
    return ExperimentOscConfig(
        name="dune_like",
        channel="nu14_Ar40",
        target_nucleus="Ar40",
        baseline_km=1300.0,
        matter_density_g_cm3=2.848,
        electron_fraction=0.50,
        reco_mode="calorimetric",
        osc_model=osc_model,
        e_true_edges=e_true_edges,
        e_rec_edges=e_rec_edges,
        e_lo_support=e_lo,
        e_hi_support=e_hi,
        include_nue_appearance=bool(include_nue_appearance),
        target_fd_unosc_events=float(target_fd_unosc_events),
        target_nd_events=250000.0,
        rho_nd_fd=float(rho_nd_fd),
        fd_det_rel_err=0.025,
        fd_det_corr_len_bins=2.0,
        flux_rel_err=0.075,
        flux_n_poly=4,
        nc_bkg_frac=0.02,
        neutron_vis_frac=float(neutron_vis_frac),
        proton_ke_threshold_gev=0.040,
        pion_ke_threshold_gev=0.025,
        binding_offset_per_proton_gev=0.030,
        dm2_bounds=(1.90e-3, 3.10e-3),
        sin2_th23_bounds=(0.45, 0.70),
    )


def make_t2k_like_config(
    *,
    target_nucleus: str = "CH",
    e_lo_support: float = 0.20,
    e_hi_support: float = 3.00,
    osc_model: str = "3flavor",
    include_nue_appearance: bool = False,
    target_fd_unosc_events: float = 2500.0,
    rho_nd_fd: float = 0.90,
    qe_binding_energy_gev: Optional[float] = None,
) -> ExperimentOscConfig:
    """Create canonical T2K-like L=295 km CH/O16 QE kinematic ``E_nu^QE`` config."""
    e_hi = min(float(e_hi_support), MODEL_E_MAX_STRICT_GEV - 1e-6)
    e_lo = max(float(e_lo_support), 0.11)
    nuc = str(target_nucleus).upper()
    eb = (0.027 if nuc == "O16" else 0.025) if qe_binding_energy_gev is None else float(qe_binding_energy_gev)
    e_true_edges = np.arange(e_lo, e_hi + 1e-9, 0.05, dtype=np.float64)
    e_rec_edges = np.array(
        [0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75,
         0.80, 0.90, 1.00, 1.15, 1.30, 1.50, 1.80, 2.20, min(3.00, e_hi)],
        dtype=np.float64,
    )
    e_rec_edges = np.unique(e_rec_edges[(e_rec_edges >= e_lo - 1e-9) & (e_rec_edges <= e_hi + 1e-9)])
    return ExperimentOscConfig(
        name="t2k_like",
        channel="nu14_C12",
        target_nucleus=nuc,
        baseline_km=295.0,
        matter_density_g_cm3=2.60,
        electron_fraction=0.50,
        reco_mode="qe_kinematic",
        osc_model=osc_model,
        e_true_edges=e_true_edges,
        e_rec_edges=e_rec_edges,
        e_lo_support=e_lo,
        e_hi_support=e_hi,
        include_nue_appearance=bool(include_nue_appearance),
        target_fd_unosc_events=float(target_fd_unosc_events),
        target_nd_events=120000.0,
        rho_nd_fd=float(rho_nd_fd),
        fd_det_rel_err=0.030,
        fd_det_corr_len_bins=1.5,
        flux_rel_err=0.065,
        flux_n_poly=4,
        nc_bkg_frac=0.015,
        qe_binding_energy_gev=eb,
        min_muon_momentum_gev=0.20,
        require_cc0pi=True,
        dm2_bounds=(1.90e-3, 3.10e-3),
        sin2_th23_bounds=(0.45, 0.70),
    )


def _load_t2k_flux_txt(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse official T2K ND280 2016 +250kA FHC numu flux txt into ``(e_mid_gev, phi_per_bin)``."""
    e_mids: List[float] = []
    vals: List[float] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or not line[0].isdigit():
            continue
        parts = line.replace("-", " ").split()
        if len(parts) < 4:
            continue
        try:
            lo = float(parts[1])
            hi = float(parts[2])
            phi_numu = float(parts[3])
        except ValueError:
            continue
        if hi > lo and phi_numu >= 0.0:
            e_mids.append(0.5 * (lo + hi))
            vals.append(phi_numu / (hi - lo))
    if not e_mids:
        raise ValueError(f"No valid flux bins parsed from {path}")
    return np.asarray(e_mids, dtype=np.float64), np.asarray(vals, dtype=np.float64)


def eval_experiment_flux(
    e_edges: np.ndarray,
    config: ExperimentOscConfig,
    *,
    flux_txt: Optional[str | Path] = None,
) -> np.ndarray:
    """Evaluate normalized flux bin integrals ``Phi(E_t) * dE_t`` on ``e_edges`` (strictly ``< 9 GeV``)."""
    edges = np.asarray(e_edges, dtype=np.float64).reshape(-1)
    if edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("e_edges must be strictly increasing with length >= 2")
    e_mid = 0.5 * (edges[:-1] + edges[1:])
    de = np.diff(edges)

    phi_density: Optional[np.ndarray] = None
    if flux_txt is not None and Path(flux_txt).exists():
        p = Path(flux_txt)
        try:
            em_f, ph_f = _load_t2k_flux_txt(p)
            phi_density = np.interp(e_mid, em_f, ph_f, left=0.0, right=0.0)
        except Exception:
            # Generic 2-column (E_mid, flux) or 3-column (e_lo, e_hi, flux) fallback
            arr = np.loadtxt(p, comments="#")
            if arr.ndim == 2 and arr.shape[1] >= 2:
                if arr.shape[1] >= 3 and np.all(arr[:, 1] > arr[:, 0]):
                    em_f = 0.5 * (arr[:, 0] + arr[:, 1])
                    ph_f = arr[:, 2] / np.maximum(arr[:, 1] - arr[:, 0], 1e-12)
                else:
                    em_f = arr[:, 0]
                    ph_f = arr[:, 1]
                phi_density = np.interp(e_mid, em_f, np.maximum(ph_f, 0.0), left=0.0, right=0.0)

    if phi_density is None and config.name == "t2k_like":
        data_env = os.environ.get("NUTMEG_DATA_DIR")
        t2k_rel = Path("t2k_nd280_cc0pi_stv_2018") / "t2kflux_2016_nd280_plus250kA.txt"
        cand_paths: List[Path] = []
        if data_env:
            cand_paths.append(Path(data_env) / t2k_rel)
        cand_paths.append(Path(__file__).resolve().parents[1] / "data" / "experimental" / t2k_rel)
        default_t2k = next((p for p in cand_paths if p.exists()), None)
        if default_t2k is not None:
            em_f, ph_f = _load_t2k_flux_txt(default_t2k)
            phi_density = np.interp(e_mid, em_f, ph_f, left=0.0, right=0.0)

    if phi_density is None:
        if config.name == "t2k_like":
            # Smooth T2K 2.5-deg off-axis FHC numu parameterization peaking at ~0.60 GeV
            peak_core = np.exp(-0.5 * ((e_mid - 0.58) / 0.17) ** 2) * (e_mid / 0.58) ** 1.3
            tail = 0.18 * np.exp(-(np.maximum(e_mid - 0.65, 0.0)) / 0.70) * (e_mid >= 0.25)
            phi_density = np.maximum(peak_core + tail, 0.0)
        else:
            # Smooth DUNE LBNF FHC numu parameterization peaking at ~2.45 GeV (first dip ~2.55 GeV)
            x = np.maximum(e_mid, 0.05)
            core = (x ** 2.6) * np.exp(-x / 0.92)
            he_tail = 0.045 * (x ** 1.5) * np.exp(-x / 2.20)
            phi_density = np.maximum(core + he_tail, 0.0)

    # Strictly enforce energy-support contract (never include 9-10 GeV)
    in_support = (e_mid >= config.e_lo_support - 1e-9) & (e_mid < min(config.e_hi_support, MODEL_E_MAX_STRICT_GEV))
    w_bins = np.where(in_support, np.maximum(phi_density, 0.0) * de, 0.0)
    total = float(np.sum(w_bins))
    if total <= 0.0:
        raise ValueError(f"Zero flux weight inside support [{config.e_lo_support}, {config.e_hi_support}) GeV")
    return w_bins / total


# ---------------------------------------------------------------------------
# 3. Event-Level E_nu^rec Reconstruction & Migration Response Matrices
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EventRecoResult:
    """Event-level reconstructed neutrino energies and missing-energy diagnostics."""

    e_true_gev: np.ndarray
    e_rec_gev: np.ndarray
    e_bias_gev: np.ndarray
    selected_mask: np.ndarray
    e_lep_gev: np.ndarray
    e_had_vis_gev: np.ndarray
    e_neutron_missing_gev: np.ndarray
    n_events_raw: int
    n_events_after_e_cut: int
    n_events_selected: int
    n_excluded_ge_9gev: int


def reconstruct_event_enu(
    p4_lab: np.ndarray,
    pdg: np.ndarray,
    slot_mask: np.ndarray,
    e_true_gev: np.ndarray,
    config: ExperimentOscConfig,
    *,
    exclude_9_10_gev: bool = True,
    smear_events: bool = False,
    seed: int = 20261204,
    cal_scale: float = 1.0,
) -> EventRecoResult:
    """Reconstruct event-level ``E_nu^rec`` (calorimetric Ar40 or QE kinematic CH/O16) from lab 4-momenta.

    Parameters
    ----------
    p4_lab      : ``(N, M, 4)`` lab-frame final-state 4-momenta ``(E, px, py, pz)`` in GeV.
    pdg         : ``(N, M)`` integer PDG codes for final-state slots.
    slot_mask   : ``(N, M)`` boolean active-slot mask.
    e_true_gev  : ``(N,)`` incoming neutrino energy in GeV.
    config      : ``ExperimentOscConfig`` specifying calorimetric vs QE reconstruction & thresholds.
    """
    p4 = np.asarray(p4_lab, dtype=np.float64)
    pdg_arr = np.asarray(pdg, dtype=np.int64)
    mask = np.asarray(slot_mask, dtype=bool)
    e_true = np.asarray(e_true_gev, dtype=np.float64).reshape(-1)
    n_ev = int(e_true.size)
    if p4.ndim != 3 or p4.shape[0] != n_ev or p4.shape[2] != 4:
        raise ValueError(f"p4_lab must have shape ({n_ev}, M, 4), got {p4.shape}")
    if pdg_arr.shape != p4.shape[:2] or mask.shape != p4.shape[:2]:
        raise ValueError("pdg and slot_mask shapes must match p4_lab[:2]")

    ge_9 = e_true >= MODEL_E_MAX_STRICT_GEV
    n_excl_9 = int(np.sum(ge_9))
    in_e_support = (e_true >= config.e_lo_support) & (e_true < min(config.e_hi_support, MODEL_E_MAX_STRICT_GEV))
    if exclude_9_10_gev:
        in_e_support = in_e_support & (~ge_9)

    e_slot = np.where(mask, np.maximum(p4[:, :, 0], 0.0), 0.0)
    px = np.where(mask, p4[:, :, 1], 0.0)
    py = np.where(mask, p4[:, :, 2], 0.0)
    pz = np.where(mask, p4[:, :, 3], 0.0)
    pmag = np.sqrt(px * px + py * py + pz * pz)
    m_inv = np.sqrt(np.maximum(e_slot * e_slot - pmag * pmag, 0.0))

    # Primary CC charged lepton (mu- = 13, or e- = 11 for nue)
    is_mu = mask & (pdg_arr == 13)
    is_el = mask & (pdg_arr == 11)
    is_cc_lep = is_mu | is_el
    n_cc_lep = np.sum(is_cc_lep, axis=1)
    # Pick highest-energy CC lepton per event
    lep_e_cand = np.where(is_cc_lep, e_slot, -1.0)
    lep_idx = np.argmax(lep_e_cand, axis=1)
    ev_idx = np.arange(n_ev)
    has_lep = n_cc_lep >= 1
    e_lep = np.where(has_lep, e_slot[ev_idx, lep_idx], 0.0)
    p_lep = np.where(has_lep, pmag[ev_idx, lep_idx], 0.0)
    pz_lep = np.where(has_lep, pz[ev_idx, lep_idx], 0.0)
    m_lep = np.where(has_lep, m_inv[ev_idx, lep_idx], MUON_MASS_GEV)
    cos_th_lep = np.divide(pz_lep, p_lep, out=np.zeros(n_ev, dtype=np.float64), where=p_lep > 1e-12)

    is_proton = mask & (pdg_arr == 2212)
    is_neutron = mask & (pdg_arr == 2112)
    is_ch_pion = mask & (np.abs(pdg_arr) == 211)
    is_em = mask & ((pdg_arr == 111) | (pdg_arr == 22))
    is_remnant = mask & (np.abs(pdg_arr) >= 1_000_000_000)
    is_other_lep = mask & np.isin(np.abs(pdg_arr), (11, 12, 13, 14, 15, 16)) & (~is_cc_lep)
    is_other_had = mask & (~is_cc_lep) & (~is_other_lep) & (~is_proton) & (~is_neutron) & (~is_ch_pion) & (~is_em) & (~is_remnant)

    ke_proton = np.where(is_proton, np.maximum(e_slot - PROTON_MASS_GEV, 0.0), 0.0)
    ke_neutron = np.where(is_neutron, np.maximum(e_slot - NEUTRON_MASS_GEV, 0.0), 0.0)
    ke_ch_pion = np.where(is_ch_pion, np.maximum(e_slot - PION_CHARGED_MASS_GEV, 0.0), 0.0)
    e_neutron_missing = np.sum(ke_neutron * (1.0 - float(config.neutron_vis_frac)), axis=1)

    rng = np.random.default_rng(int(seed)) if smear_events else None

    if config.reco_mode == "calorimetric":
        vis_p = ke_proton >= float(config.proton_ke_threshold_gev)
        vis_pi = ke_ch_pion >= float(config.pion_ke_threshold_gev)
        e_p_vis = np.sum(np.where(vis_p, ke_proton + float(config.binding_offset_per_proton_gev), 0.0), axis=1)
        e_pi_vis = np.sum(np.where(vis_pi, e_slot, 0.0), axis=1)
        e_em_vis = np.sum(np.where(is_em, e_slot, 0.0), axis=1)
        e_n_vis = np.sum(ke_neutron * float(config.neutron_vis_frac), axis=1)
        # Other charged/strange hadrons: kinetic energy for baryons, total energy for mesons
        other_is_meson = is_meson_pdg_array(pdg_arr)
        e_other_vis = np.sum(
            np.where(is_other_had, np.where(other_is_meson, e_slot, np.maximum(e_slot - m_inv, 0.0)), 0.0),
            axis=1,
        )
        e_had_vis = e_p_vis + e_pi_vis + e_em_vis + e_n_vis + e_other_vis

        if rng is not None:
            e_lep_sm = np.maximum(e_lep * (1.0 + float(config.lepton_res_frac) * rng.standard_normal(n_ev)), 0.0)
            e_had_sm = np.maximum(e_had_vis * (1.0 + float(config.had_res_frac) * rng.standard_normal(n_ev)), 0.0)
        else:
            e_lep_sm = e_lep
            e_had_sm = e_had_vis

        e_rec = float(cal_scale) * (e_lep_sm + e_had_sm)
        sel = in_e_support & has_lep & (p_lep >= float(config.min_muon_momentum_gev)) & (e_rec > 0.0)
    elif config.reco_mode == "qe_kinematic":
        e_had_vis = np.sum(ke_proton, axis=1)
        has_meson = np.any(mask & is_meson_pdg_array(pdg_arr), axis=1)
        eb = float(config.qe_binding_energy_gev)
        mn_eff = NEUTRON_MASS_GEV - eb
        if rng is not None:
            p_lep_use = np.maximum(p_lep * (1.0 + float(config.lepton_res_frac) * rng.standard_normal(n_ev)), 0.0)
            e_lep_use = np.sqrt(p_lep_use * p_lep_use + m_lep * m_lep)
            th_use = np.clip(
                np.arccos(np.clip(cos_th_lep, -1.0, 1.0)) + float(config.angle_res_rad) * rng.standard_normal(n_ev),
                0.0,
                math.pi,
            )
            cos_use = np.cos(th_use)
        else:
            p_lep_use = p_lep
            e_lep_use = e_lep
            cos_use = cos_th_lep

        num = (PROTON_MASS_GEV ** 2) - (mn_eff ** 2) - (m_lep ** 2) + 2.0 * mn_eff * e_lep_use
        den = 2.0 * (mn_eff - e_lep_use + p_lep_use * cos_use)
        good_den = den > 0.05
        e_rec = np.divide(num, den, out=np.zeros(n_ev, dtype=np.float64), where=good_den)
        e_rec = float(cal_scale) * e_rec
        sel = in_e_support & has_lep & (p_lep >= float(config.min_muon_momentum_gev)) & good_den & (e_rec > 0.0)
        if config.require_cc0pi:
            sel = sel & (~has_meson)
    else:
        raise ValueError(f"Unsupported reco_mode={config.reco_mode!r}; expected 'calorimetric' or 'qe_kinematic'")

    e_bias = np.where(sel, e_rec - e_true, 0.0)
    return EventRecoResult(
        e_true_gev=e_true,
        e_rec_gev=e_rec,
        e_bias_gev=e_bias,
        selected_mask=sel,
        e_lep_gev=e_lep,
        e_had_vis_gev=e_had_vis,
        e_neutron_missing_gev=e_neutron_missing,
        n_events_raw=n_ev,
        n_events_after_e_cut=int(np.sum(in_e_support)),
        n_events_selected=int(np.sum(sel)),
        n_excluded_ge_9gev=n_excl_9,
    )


@dataclass(frozen=True)
class MigrationResponse:
    """Compiled FD true-to-reconstructed energy migration matrix & ``E_nu^rec`` bias diagnostics."""

    label: str
    e_true_edges: np.ndarray
    e_rec_edges: np.ndarray
    m_rt: np.ndarray                 # (N_r, N_t) conditional migration P(E_rec in r | E_true in t, sel)
    h_rt: np.ndarray                 # (N_r, N_t) unoscillated FD expected events matrix (sum_t H_{r,t} = N_unosc_r)
    u_true: np.ndarray               # (N_t,) unoscillated selected rate per true energy bin
    eff_true: np.ndarray             # (N_t,) selection efficiency per true energy bin
    mean_bias_vs_etrue: np.ndarray   # (N_t,) <E_rec - E_true> per true energy bin [GeV]
    rms_bias_vs_etrue: np.ndarray    # (N_t,) RMS(E_rec - E_true) per true energy bin [GeV]
    mean_bias_mev: float             # flux-weighted <E_rec - E_true> [MeV]
    mean_bias_frac: float            # flux-weighted <(E_rec - E_true) / E_true>
    n_events_raw: int
    n_events_selected: int
    kish_ess: float
    total_unosc_events: float
    scale_factor_to_fd: float

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "n_events_raw": int(self.n_events_raw),
            "n_events_selected": int(self.n_events_selected),
            "kish_ess": float(self.kish_ess),
            "total_unosc_events": float(self.total_unosc_events),
            "mean_bias_mev": float(self.mean_bias_mev),
            "mean_bias_frac": float(self.mean_bias_frac),
            "mean_bias_vs_etrue_gev": self.mean_bias_vs_etrue.tolist(),
            "rms_bias_vs_etrue_gev": self.rms_bias_vs_etrue.tolist(),
        }


def build_migration_response(
    e_true_gev: np.ndarray,
    e_rec_gev: np.ndarray,
    selected_mask: np.ndarray,
    config: ExperimentOscConfig,
    *,
    weights: Optional[np.ndarray] = None,
    flux_by_true_bin: Optional[np.ndarray] = None,
    sigma_tot_by_true_bin: Optional[np.ndarray] = None,
    scale_factor_to_fd: Optional[float] = None,
    target_unosc_events: Optional[float] = None,
    label: str = "model",
) -> MigrationResponse:
    """Build exact event-level ``E_nu^true -> E_nu^rec`` migration matrix & FD unoscillated response ``H_rt``.

    If ``flux_by_true_bin`` and ``sigma_tot_by_true_bin`` are provided, ``u_true[t]`` is constructed
    directly as ``scale * flux[t] * sigma_tot[t] * eff_true[t]`` (so different generators with different
    total cross sections and efficiencies preserve their true relative event-rate differences!).
    Otherwise, ``u_true[t]`` uses the weighted selected event counts directly.
    """
    et = np.asarray(e_true_gev, dtype=np.float64).reshape(-1)
    er = np.asarray(e_rec_gev, dtype=np.float64).reshape(-1)
    sel = np.asarray(selected_mask, dtype=bool).reshape(-1)
    n_ev = int(et.size)
    if er.size != n_ev or sel.size != n_ev:
        raise ValueError("e_true_gev, e_rec_gev, and selected_mask must have identical lengths")
    w = np.ones(n_ev, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    if w.size != n_ev:
        raise ValueError(f"weights length {w.size} != {n_ev}")

    e_t_edges = config.e_true_edges
    e_r_edges = config.e_rec_edges
    n_t = config.n_true_bins
    n_r = config.n_rec_bins

    # Strictly enforce E_nu < 9 GeV
    valid_t = (et >= e_t_edges[0]) & (et < min(e_t_edges[-1], MODEL_E_MAX_STRICT_GEV))
    valid_r = (er >= e_r_edges[0]) & (er < e_r_edges[-1])
    t_idx = np.clip(np.searchsorted(e_t_edges, et, side="right") - 1, 0, n_t - 1)
    r_idx = np.clip(np.searchsorted(e_r_edges, er, side="right") - 1, 0, n_r - 1)

    w_all_t = np.bincount(t_idx[valid_t], weights=w[valid_t], minlength=n_t).astype(np.float64)
    sel_valid = sel & valid_t & valid_r
    w_sel_t = np.bincount(t_idx[sel_valid], weights=w[sel_valid], minlength=n_t).astype(np.float64)
    eff_true = np.divide(w_sel_t, w_all_t, out=np.zeros(n_t, dtype=np.float64), where=w_all_t > 0.0)

    # 2D migration counts C_{r, t}
    flat_idx = r_idx[sel_valid] * n_t + t_idx[sel_valid]
    c_rt = np.bincount(flat_idx, weights=w[sel_valid], minlength=n_r * n_t).reshape(n_r, n_t).astype(np.float64)
    col_sums = np.sum(c_rt, axis=0)
    m_rt = np.divide(c_rt, col_sums[None, :], out=np.zeros_like(c_rt), where=col_sums[None, :] > 0.0)

    # Bias diagnostics per true energy bin
    bias_ev = er[sel_valid] - et[sel_valid]
    w_sv = w[sel_valid]
    t_sv = t_idx[sel_valid]
    sum_b = np.bincount(t_sv, weights=w_sv * bias_ev, minlength=n_t)
    sum_b2 = np.bincount(t_sv, weights=w_sv * (bias_ev ** 2), minlength=n_t)
    mean_b = np.divide(sum_b, w_sel_t, out=np.zeros(n_t, dtype=np.float64), where=w_sel_t > 0.0)
    rms_b = np.sqrt(np.maximum(np.divide(sum_b2, w_sel_t, out=np.zeros(n_t, dtype=np.float64), where=w_sel_t > 0.0), 0.0))

    if flux_by_true_bin is not None:
        phi_t = np.asarray(flux_by_true_bin, dtype=np.float64).reshape(n_t)
        sig_t = (
            np.ones(n_t, dtype=np.float64)
            if sigma_tot_by_true_bin is None
            else np.asarray(sigma_tot_by_true_bin, dtype=np.float64).reshape(n_t)
        )
        u_raw = np.maximum(phi_t, 0.0) * np.maximum(sig_t, 0.0) * eff_true
    else:
        u_raw = w_sel_t.copy()

    raw_tot = float(np.sum(u_raw))
    if scale_factor_to_fd is not None:
        sf = float(scale_factor_to_fd)
    elif target_unosc_events is not None and raw_tot > 0.0:
        sf = float(target_unosc_events) / raw_tot
    else:
        sf = float(config.target_fd_unosc_events) / max(raw_tot, 1e-30)

    u_true = sf * u_raw
    h_rt = m_rt * u_true[None, :]

    # Flux-weighted (u_true-weighted) mean E_nu^rec bias
    u_sum = max(float(np.sum(u_true)), 1e-30)
    e_mid = config.e_true_mid
    mean_bias_gev = float(np.sum(u_true * mean_b) / u_sum)
    mean_bias_frac = float(np.sum(u_true * (mean_b / np.maximum(e_mid, 1e-6))) / u_sum)

    w_pos = w_sv[w_sv > 0.0]
    ess = float((np.sum(w_pos) ** 2) / max(float(np.sum(w_pos ** 2)), 1e-300)) if w_pos.size > 0 else 0.0

    return MigrationResponse(
        label=label,
        e_true_edges=e_t_edges.copy(),
        e_rec_edges=e_r_edges.copy(),
        m_rt=m_rt,
        h_rt=h_rt,
        u_true=u_true,
        eff_true=eff_true,
        mean_bias_vs_etrue=mean_b,
        rms_bias_vs_etrue=rms_b,
        mean_bias_mev=1000.0 * mean_bias_gev,
        mean_bias_frac=mean_bias_frac,
        n_events_raw=n_ev,
        n_events_selected=int(np.sum(sel_valid)),
        kish_ess=ess,
        total_unosc_events=float(np.sum(h_rt)),
        scale_factor_to_fd=sf,
    )


def predict_fd_spectrum(
    h_rt: np.ndarray,
    config: ExperimentOscConfig,
    params: OscillationParams,
    *,
    bkg_numu: Optional[np.ndarray] = None,
    h_nue_rt: Optional[np.ndarray] = None,
    bkg_nue: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fold unoscillated response ``H_rt`` with oscillation probabilities to predict FD ``E_nu^rec`` spectrum."""
    h = np.asarray(h_rt, dtype=np.float64)
    p_surv = eval_osc_probabilities(
        config.e_true_mid,
        config.baseline_km,
        params,
        osc_model=config.osc_model,
        channel="numu_disapp",
        matter_density_g_cm3=config.matter_density_g_cm3,
        electron_fraction=config.electron_fraction,
    )
    y_numu = h @ p_surv
    if bkg_numu is not None:
        y_numu = y_numu + np.asarray(bkg_numu, dtype=np.float64)
    else:
        y_numu = y_numu + float(config.nc_bkg_frac) * np.sum(h, axis=1)

    if not config.include_nue_appearance:
        return y_numu

    p_app = eval_osc_probabilities(
        config.e_true_mid,
        config.baseline_km,
        params,
        osc_model="3flavor",
        channel="nue_app",
        matter_density_g_cm3=config.matter_density_g_cm3,
        electron_fraction=config.electron_fraction,
    )
    h_e = h * float(config.nue_app_eff_ratio) if h_nue_rt is None else np.asarray(h_nue_rt, dtype=np.float64)
    y_nue = h_e @ p_app
    if bkg_nue is not None:
        y_nue = y_nue + np.asarray(bkg_nue, dtype=np.float64)
    else:
        y_nue = y_nue + float(config.nue_intrinsic_bkg_frac) * np.sum(h_e, axis=1)
    return np.concatenate([y_numu, y_nue], axis=0)


def build_oscillated_energy_density(
    h_rt: np.ndarray,
    config: ExperimentOscConfig,
    params: OscillationParams,
    *,
    h_nue_rt: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build oscillated bin-by-true-energy matrix ``H_osc`` satisfying ``sum_t H_osc[r, t] == signal_r``."""
    h = np.asarray(h_rt, dtype=np.float64)
    p_surv = eval_osc_probabilities(
        config.e_true_mid,
        config.baseline_km,
        params,
        osc_model=config.osc_model,
        channel="numu_disapp",
        matter_density_g_cm3=config.matter_density_g_cm3,
        electron_fraction=config.electron_fraction,
    )
    h_numu_osc = h * p_surv[None, :]
    if not config.include_nue_appearance:
        return h_numu_osc
    p_app = eval_osc_probabilities(
        config.e_true_mid,
        config.baseline_km,
        params,
        osc_model="3flavor",
        channel="nue_app",
        matter_density_g_cm3=config.matter_density_g_cm3,
        electron_fraction=config.electron_fraction,
    )
    h_e = h * float(config.nue_app_eff_ratio) if h_nue_rt is None else np.asarray(h_nue_rt, dtype=np.float64)
    h_nue_osc = h_e * p_app[None, :]
    return np.vstack([h_numu_osc, h_nue_osc])


def build_fd_experimental_covariance(
    y_ref: np.ndarray,
    h_osc: np.ndarray,
    config: ExperimentOscConfig,
    *,
    flux_basis: Optional[BNBSharedFluxBasis] = None,
    stat_floor: float = 1.0,
) -> Dict[str, Any]:
    """Build strictly SPD FD experimental covariance ``C_exp = C_stat + C_det + J_flux J_flux^T``."""
    y = np.asarray(y_ref, dtype=np.float64).reshape(-1)
    m = int(y.size)
    c_stat = np.diag(np.maximum(y, float(stat_floor)))

    # Smoothly correlated FD detector energy-scale / calibration systematic covariance
    idx = np.arange(m, dtype=np.float64)
    corr_len = max(float(config.fd_det_corr_len_bins), 1e-3)
    d_mat = np.abs(idx[:, None] - idx[None, :])
    r_det = np.exp(-0.5 * (d_mat / corr_len) ** 2)
    # Break correlation cleanly between nu_mu and nu_e blocks if both present
    if config.include_nue_appearance and m == 2 * config.n_rec_bins:
        nr = config.n_rec_bins
        r_det[:nr, nr:] = 0.0
        r_det[nr:, :nr] = 0.0
    sd_det = float(config.fd_det_rel_err) * np.maximum(y, 1.0)
    c_det = (sd_det[:, None] * r_det) * sd_det[None, :]
    c_det = 0.5 * (c_det + c_det.T)

    if flux_basis is None:
        # Build default beamline shared flux basis (scale + gentle log-E tilt/curvature modes)
        n_poly = max(int(config.flux_n_poly), 1)
        g_mat = np.zeros((n_poly, min(n_poly, 3)), dtype=np.float64)
        g_mat[0, 0] = float(config.flux_rel_err)
        if g_mat.shape[1] >= 2:
            g_mat[1, 1] = 0.35 * float(config.flux_rel_err)
        if g_mat.shape[1] >= 3:
            g_mat[2, 2] = 0.15 * float(config.flux_rel_err)
        flux_basis = BNBSharedFluxBasis(
            config.e_true_mid,
            n_poly=n_poly,
            loading_g=g_mat,
            sigma_rel_flux=float(config.flux_rel_err),
        )

    j_flux_fd = flux_basis.build_target_flux_jacobian(h_target=h_osc)
    c_flux = j_flux_fd @ j_flux_fd.T
    c_flux = 0.5 * (c_flux + c_flux.T)
    c_exp = c_stat + c_det + c_flux
    c_exp = 0.5 * (c_exp + c_exp.T)
    return {
        "c_exp": c_exp,
        "c_stat": c_stat,
        "c_det": c_det,
        "c_flux": c_flux,
        "j_flux": j_flux_fd,
        "flux_basis": flux_basis,
    }


# ---------------------------------------------------------------------------
# 4. Direct UQReleaseBundle + Track 3 rank_aware_neff ND -> FD Propagation
# ---------------------------------------------------------------------------
@dataclass
class FDPropagatedUQ:
    """Propagated FD oscillated spectra and strictly SPD covariances for all 4 benchmark arms."""

    config: ExperimentOscConfig
    osc_ref: OscillationParams
    h_rt_cent: np.ndarray
    h_rt_base: np.ndarray
    y_cent: np.ndarray
    y_base: np.ndarray
    y_mode_b: np.ndarray
    delta_y_beam_mode_b: np.ndarray
    nu_hat_flux_nd: np.ndarray
    cov_by_arm: Dict[str, np.ndarray]
    cov_exp_fd: np.ndarray
    cov_stat_fd: np.ndarray
    cov_det_fd: np.ndarray
    cov_t2_fd: np.ndarray
    cov_bank_fd: np.ndarray
    cov_t1_raw_fd: np.ndarray
    cov_t1_v25_fd: np.ndarray
    cov_t1_term2_fd: np.ndarray
    j_flux_fd: np.ndarray
    flux_basis: BNBSharedFluxBasis
    shrinkage_telemetry: Dict[str, Any]
    bundle_ess: Dict[str, Any]
    transfer_diagnostics: Dict[str, Any]
    min_eig_by_arm: Dict[str, float]


def _symmetrize_and_check_spd(mat: np.ndarray, name: str, *, min_floor: float = 0.0) -> Tuple[np.ndarray, float]:
    c = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    ev = np.linalg.eigvalsh(c)
    min_ev = float(ev[0])
    if min_ev <= min_floor:
        raise RuntimeError(f"Covariance {name!r} is not strictly SPD (min_eig={min_ev:.3e})")
    return c, min_ev


def _compute_gl_invariant_rank_aware_t1_from_cov(
    cov_t1_pure: np.ndarray,
    cov_prior: np.ndarray,
    c_exp_fd: np.ndarray,
    c_bank_fd: np.ndarray,
    *,
    delta_eff: float,
    beta2: float,
    n_eff: float,
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE,
    cov_ood_raw: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Apply Track 3 GL(d)-invariant ``rank_aware_neff`` shrinkage directly to JVP-projected ``cov_t1_pure``.

    Computes exact orthogonal-invariant whitened traces ``tr(S)`` and ``tr(S^2)`` for
    ``S = C_exp^{-1/2} Sigma_{T1,pure} C_exp^{-1/2}`` via ``_build_equilibrated_whitener`` so
    that pure-CPU ``UQReleaseBundle`` propagation shares the exact same GL(d)-invariant Track 3
    ``rank_aware_neff`` shrinkage formula as ``compute_invariant_v25_t1_cov``.
    """
    ce = 0.5 * (np.asarray(c_exp_fd, dtype=np.float64) + np.asarray(c_exp_fd, dtype=np.float64).T)
    ct1 = 0.5 * (np.asarray(cov_t1_pure, dtype=np.float64) + np.asarray(cov_t1_pure, dtype=np.float64).T)
    cpr = 0.5 * (np.asarray(cov_prior, dtype=np.float64) + np.asarray(cov_prior, dtype=np.float64).T)
    cb = 0.5 * (np.asarray(c_bank_fd, dtype=np.float64) + np.asarray(c_bank_fd, dtype=np.float64).T)
    d = int(ce.shape[0])

    _, _, wm_e, _ = _build_equilibrated_whitener(ce)
    s_w = wm_e(ct1)
    p_w = wm_e(cpr)
    ev_s = np.maximum(np.linalg.eigvalsh(s_w), 0.0)
    ev_p = np.maximum(np.linalg.eigvalsh(p_w), 0.0)
    tr_s = float(np.sum(ev_s))
    tr_s2 = float(np.sum(ev_s * ev_s))
    tr_t1 = tr_s / float(d)
    tr_pr = float(np.sum(ev_p)) / float(d)
    chi_bar = float(np.clip(tr_t1 / max(tr_pr, 1e-18), 0.0, 1.0))

    sh = compute_rank_aware_t1_shrinkage(
        dim=d,
        tr_s_white=tr_s,
        tr_s2_white=tr_s2,
        n_eff=float(n_eff),
        shrinkage_mode=shrinkage_mode,
    )
    iso_scale = sh.eta1_eff * tr_t1 + (sh.tau0_eff ** 2) * chi_bar * tr_pr
    cov_t1_v25 = (1.0 - sh.eta1_eff) * ct1 + iso_scale * ce + cb
    cov_t1_v25 = 0.5 * (cov_t1_v25 + cov_t1_v25.T)

    if cov_ood_raw is None:
        cov_ood = 0.5 * cpr + 0.5 * ct1
    else:
        cov_ood = 0.5 * (np.asarray(cov_ood_raw, dtype=np.float64) + np.asarray(cov_ood_raw, dtype=np.float64).T)
    o_w = wm_e(cov_ood)
    tr_ood = max(float(np.trace(o_w)) / float(d), 0.0)
    ood_amp = (float(beta2) * float(delta_eff)) ** 2 * chi_bar
    cov_t1_term2 = ood_amp * (0.65 * cov_ood + 0.35 * tr_ood * ce)
    cov_t1_term2 = 0.5 * (cov_t1_term2 + cov_t1_term2.T)

    tel = sh.to_dict()
    tel["tr_t1_white"] = tr_t1
    tel["tr_pr_white"] = tr_pr
    tel["chi_bar"] = chi_bar
    tel["iso_scale"] = float(iso_scale)
    return {
        "cov_t1_raw": ct1,
        "cov_prior": cpr,
        "cov_t1_v25": cov_t1_v25,
        "cov_t1_term2": cov_t1_term2,
        "chi_bar": chi_bar,
        "tr_t1_white": tr_t1,
        "tr_pr_white": tr_pr,
        "shrinkage_telemetry": tel,
    }


def _build_event_osc_indicator_matrix(
    e_true_gev: np.ndarray,
    e_rec_gev: np.ndarray,
    sel_mask: np.ndarray,
    config: ExperimentOscConfig,
    params: OscillationParams,
) -> np.ndarray:
    """Build per-event oscillated FD bin indicator matrix ``num[i, r] = sel_i * I(E_rec in r) * P_osc(E_true)``."""
    et = np.asarray(e_true_gev, dtype=np.float64).reshape(-1)
    er = np.asarray(e_rec_gev, dtype=np.float64).reshape(-1)
    sel = np.asarray(sel_mask, dtype=bool).reshape(-1)
    n_ev = int(et.size)
    n_r = config.n_rec_bins
    edges = config.e_rec_edges
    in_r = sel & (et >= config.e_lo_support) & (et < min(config.e_hi_support, MODEL_E_MAX_STRICT_GEV)) & (er >= edges[0]) & (er < edges[-1])
    r_idx = np.clip(np.searchsorted(edges, er, side="right") - 1, 0, n_r - 1)

    p_surv = eval_osc_probabilities(
        et,
        config.baseline_km,
        params,
        osc_model=config.osc_model,
        channel="numu_disapp",
        matter_density_g_cm3=config.matter_density_g_cm3,
        electron_fraction=config.electron_fraction,
    )
    num_numu = np.zeros((n_ev, n_r), dtype=np.float64)
    idx_v = np.flatnonzero(in_r)
    num_numu[idx_v, r_idx[idx_v]] = p_surv[idx_v] + float(config.nc_bkg_frac)

    if not config.include_nue_appearance:
        return num_numu

    p_app = eval_osc_probabilities(
        et,
        config.baseline_km,
        params,
        osc_model="3flavor",
        channel="nue_app",
        matter_density_g_cm3=config.matter_density_g_cm3,
        electron_fraction=config.electron_fraction,
    )
    num_nue = np.zeros((n_ev, n_r), dtype=np.float64)
    num_nue[idx_v, r_idx[idx_v]] = float(config.nue_app_eff_ratio) * (p_app[idx_v] + float(config.nue_intrinsic_bkg_frac))
    return np.hstack([num_numu, num_nue])


def propagate_uq_bundle_to_fd_osc(
    bundle: UQReleaseBundle,
    e_rec_gev: np.ndarray,
    sel_mask: np.ndarray,
    config: ExperimentOscConfig,
    osc_ref: OscillationParams,
    *,
    e_true_gev: Optional[np.ndarray] = None,
    flux_ratio: Optional[np.ndarray] = None,
    pin_energy: bool = False,
    flux_basis: Optional[BNBSharedFluxBasis] = None,
    h_rt_base: Optional[np.ndarray] = None,
    fd_world_h_rt: Optional[np.ndarray] = None,
    nd_world_preds: Optional[np.ndarray] = None,
    nd_cent_pred: Optional[np.ndarray] = None,
    world_weights: Optional[np.ndarray] = None,
    l_t2_nd_to_fd: Optional[np.ndarray] = None,
    l_t2_nd_self: Optional[np.ndarray] = None,
    c_exp_nd: Optional[np.ndarray] = None,
    j_flux_nd: Optional[np.ndarray] = None,
    nu_op_flux_nd: Optional[np.ndarray] = None,
    r_nd_obs: Optional[np.ndarray] = None,
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE,
    n_eff_override: Optional[float] = None,
    beta2_override: Optional[float] = None,
) -> FDPropagatedUQ:
    """Propagate ``UQReleaseBundle`` + ND constraints into FD ``E_nu^rec`` spectra & 4-arm SPD covariances.

    Uses:
      - ``bundle.evaluate_custom_observable(...)`` for exact JVP T2 bootstrap covariance,
        Kish ESS diagnostics, and conditional null-space projection ``G_FD @ Sigma_{alpha,T1} @ G_FD^T``.
      - Track 3 GL(d)-invariant ``rank_aware_neff`` shrinkage (either directly on held-in world
        conditional residuals via ``compute_invariant_v25_t1_cov`` when ``fd_world_h_rt`` is supplied,
        or on exact whitened moments of ``G_FD @ Sigma_{alpha,T1} @ G_FD^T``).
      - ``BNBSharedFluxBasis`` + ``compute_same_beamline_transfer_cov(..., rho_beam=config.rho_nd_fd)``
        for manifest-PSD Mode A standalone vs Mode B beamline-calibrated propagation!
    """
    et = bundle.energy_GeV if e_true_gev is None else np.asarray(e_true_gev, dtype=np.float64).reshape(-1)
    if et is None:
        raise ValueError("e_true_gev must be provided either in bundle.energy_GeV or explicitly")
    et = np.asarray(et, dtype=np.float64).reshape(-1)
    er = np.asarray(e_rec_gev, dtype=np.float64).reshape(-1)
    sel = np.asarray(sel_mask, dtype=bool).reshape(-1)

    w_eff = np.maximum(np.asarray(bundle.w0, dtype=np.float64).reshape(-1), 0.0)
    if flux_ratio is not None:
        fr = np.maximum(np.asarray(flux_ratio, dtype=np.float64).reshape(-1), 0.0)
        w_eff = w_eff * fr
    w_eff /= max(float(np.sum(w_eff)), 1e-300)

    # 1. Build central FD unoscillated migration response H_rt_cent normalized to target_fd_unosc_events
    mig_cent = build_migration_response(
        et,
        er,
        sel,
        config,
        weights=w_eff,
        target_unosc_events=config.target_fd_unosc_events,
        label="central_adapted",
    )
    h_rt_cent = mig_cent.h_rt
    sf_fd = mig_cent.scale_factor_to_fd

    # 2. Evaluate exact JVP custom observable on oscillated FD E_nu^rec spectrum via UQReleaseBundle!
    num_osc = _build_event_osc_indicator_matrix(et, er, sel, config, osc_ref)
    uq_res: CustomObservableUQResult = bundle.evaluate_custom_observable(
        num_osc,
        den_mask=None,
        flux_ratio=flux_ratio,
        pin_energy=pin_energy,
        scale_factor=sf_fd,
    )
    y_cent = predict_fd_spectrum(h_rt_cent, config, osc_ref)
    h_osc_cent = build_oscillated_energy_density(h_rt_cent, config, osc_ref)
    d_fd = int(y_cent.size)

    # Base unadapted response (either explicitly supplied or first held-in family reweight)
    if h_rt_base is not None:
        h_base_use = np.asarray(h_rt_base, dtype=np.float64)
    elif len(bundle.heldin_family_alphas) > 0:
        w_b0, _, _, _ = reweight_events_exp_tilt(
            bundle.psi_80, w_eff, bundle.heldin_family_alphas[0]
        )
        mig_b0 = build_migration_response(
            et, er, sel, config, weights=w_b0, scale_factor_to_fd=sf_fd, label="base_w0"
        )
        h_base_use = mig_b0.h_rt
    else:
        h_base_use = h_rt_cent.copy()
    y_base = predict_fd_spectrum(h_base_use, config, osc_ref)

    # 3. FD experimental covariance (stat + det + shared beamline flux basis)
    exp_fd = build_fd_experimental_covariance(y_cent, h_osc_cent, config, flux_basis=flux_basis)
    c_exp_fd = exp_fd["c_exp"]
    c_stat_fd = exp_fd["c_stat"]
    c_det_fd = exp_fd["c_det"]
    j_flux_fd = exp_fd["j_flux"]
    fb_used: BNBSharedFluxBasis = exp_fd["flux_basis"]

    cov_t2_fd = 0.5 * (uq_res.cov_t2 + uq_res.cov_t2.T)
    cov_bank_fd = 0.5 * (uq_res.cov_bank + uq_res.cov_bank.T)
    beta2_use = float(bundle.beta2 if beta2_override is None else beta2_override)

    # 4. Track 3 GL(d)-invariant rank_aware_neff T1 covariance
    if fd_world_h_rt is not None:
        h_worlds = np.asarray(fd_world_h_rt, dtype=np.float64)
        n_w = int(h_worlds.shape[0])
        y_worlds_fd = np.stack([predict_fd_spectrum(h_worlds[i], config, osc_ref) for i in range(n_w)], axis=0)
        if world_weights is not None:
            ww = np.asarray(world_weights, dtype=np.float64).reshape(-1)
        elif bundle.heldin_family_weights is not None and bundle.heldin_family_weights.size == n_w:
            ww = np.asarray(bundle.heldin_family_weights, dtype=np.float64).reshape(-1)
        else:
            ww = np.full(n_w, 1.0 / float(n_w), dtype=np.float64)
        act = ww > 1e-12
        w_act = ww[act] / max(float(np.sum(ww[act])), 1e-30)
        n_eff_use = (
            float(n_eff_override)
            if n_eff_override is not None
            else float(1.0 / max(float(np.sum(w_act * w_act)), 1e-30))
        )
        if nd_world_preds is not None and nd_cent_pred is not None and l_t2_nd_to_fd is not None:
            nd_w = np.asarray(nd_world_preds, dtype=np.float64)
            nd_c = np.asarray(nd_cent_pred, dtype=np.float64).reshape(-1)
            l_op = np.asarray(l_t2_nd_to_fd, dtype=np.float64)
            e_fd_all = (y_worlds_fd - y_cent[None, :]) - ((nd_w - nd_c[None, :]) @ l_op.T)
        else:
            e_fd_all = y_worlds_fd - y_cent[None, :]
        t1_res = compute_invariant_v25_t1_cov(
            e_fd_all[act],
            y_worlds_fd[act],
            w_act,
            c_exp_fd,
            cov_bank_fd,
            delta_eff=float(bundle.delta_eff),
            beta2=beta2_use,
            include_bias=True,
            shrinkage_mode=shrinkage_mode,
            n_eff=n_eff_use,
        )
    else:
        # Pure-CPU standalone UQReleaseBundle path using exact JVP cov_t1_pure + held-in family spread
        n_fam = len(bundle.heldin_family_alphas)
        if bundle.heldin_family_weights is not None and bundle.heldin_family_weights.size == n_fam and n_fam > 0:
            wf = np.maximum(np.asarray(bundle.heldin_family_weights, dtype=np.float64).ravel(), 0.0)
            wf = wf / max(float(np.sum(wf)), 1e-30)
            n_eff_default = float(1.0 / max(float(np.sum(wf * wf)), 1e-30))
        else:
            n_eff_default = float(max(n_fam, 2))
        n_eff_use = float(n_eff_override) if n_eff_override is not None else n_eff_default

        # Optional held-in family empirical OOD covariance from exact nonlinear reweighting
        cov_ood_fam: Optional[np.ndarray] = None
        if n_fam >= 2:
            wf_use = (
                np.maximum(bundle.heldin_family_weights, 0.0)
                if (bundle.heldin_family_weights is not None and bundle.heldin_family_weights.size == n_fam)
                else np.full(n_fam, 1.0 / float(n_fam), dtype=np.float64)
            )
            act_f = np.flatnonzero(wf_use > 1e-12)
            if act_f.size >= 2:
                w_fa = wf_use[act_f] / float(np.sum(wf_use[act_f]))
                fam_y = np.empty((act_f.size, d_fd), dtype=np.float64)
                for pos, fi in enumerate(act_f):
                    w_i, _, _, _ = reweight_events_exp_tilt(bundle.psi_80, w_eff, bundle.heldin_family_alphas[int(fi)])
                    fam_y[pos] = sf_fd * (w_i @ num_osc)
                df_y = fam_y - uq_res.central[None, :]
                cov_ood_fam = (df_y.T * w_fa[None, :]) @ df_y
                cov_ood_fam = 0.5 * (cov_ood_fam + cov_ood_fam.T)

        cov_prior_jvp = np.diag(np.maximum(uq_res.s_blend ** 2, 1e-18))
        # Compute exact G @ Sigma_prior @ G^T via bundle Jacobian if finite
        eb, eb_v, q_t = bundle._energy_pin_state(w_eff, pin_energy=pin_energy)
        _, g_jac = bundle._observable_jacobian(
            w_eff, num_osc, np.ones_like(num_osc), eb=eb, eb_valid=eb_v, q_target=q_t
        )
        g_s = sf_fd * g_jac
        cov_prior_jvp = 0.5 * ((g_s @ bundle.sigma_alpha_prior @ g_s.T) + (g_s @ bundle.sigma_alpha_prior @ g_s.T).T)
        t1_res = _compute_gl_invariant_rank_aware_t1_from_cov(
            uq_res.cov_t1_pure,
            cov_prior_jvp,
            c_exp_fd,
            cov_bank_fd,
            delta_eff=float(bundle.delta_eff),
            beta2=beta2_use,
            n_eff=n_eff_use,
            shrinkage_mode=shrinkage_mode,
            cov_ood_raw=cov_ood_fam,
        )

    cov_t1_raw_fd = t1_res["cov_t1_raw"]
    cov_t1_v25_fd = t1_res["cov_t1_v25"]
    cov_t1_term2_fd = t1_res["cov_t1_term2"]
    cov_t1_total_no_bank = 0.5 * (
        ((cov_t1_v25_fd - cov_bank_fd) + cov_t1_term2_fd) + ((cov_t1_v25_fd - cov_bank_fd) + cov_t1_term2_fd).T
    )
    # Safeguard numerical PSD on (cov_t1_v25 - cov_bank)
    ev_t1nb, u_t1nb = np.linalg.eigh(cov_t1_total_no_bank)
    if float(ev_t1nb[0]) < 0.0:
        cov_t1_total_no_bank = (u_t1nb * np.maximum(ev_t1nb, 0.0)[None, :]) @ u_t1nb.T
        cov_t1_total_no_bank = 0.5 * (cov_t1_total_no_bank + cov_t1_total_no_bank.T)

    # 5. Shared-beamline ND -> FD transfer (Mode A vs Mode B) via compute_same_beamline_transfer_cov
    use_explicit_nd = (
        c_exp_nd is not None
        and j_flux_nd is not None
        and l_t2_nd_to_fd is not None
        and nu_op_flux_nd is not None
    )
    if use_explicit_nd:
        ce_nd = 0.5 * (np.asarray(c_exp_nd, dtype=np.float64) + np.asarray(c_exp_nd, dtype=np.float64).T)
        jf_nd = np.asarray(j_flux_nd, dtype=np.float64)
        if jf_nd.ndim == 1:
            jf_nd = jf_nd[:, None]
        nu_op_f = np.asarray(nu_op_flux_nd, dtype=np.float64)
        if nu_op_f.ndim == 1:
            nu_op_f = nu_op_f[None, :]
        l_op_fd = np.asarray(l_t2_nd_to_fd, dtype=np.float64)
        r_nd_use = (
            np.zeros(ce_nd.shape[0], dtype=np.float64)
            if r_nd_obs is None
            else np.asarray(r_nd_obs, dtype=np.float64).reshape(-1)
        )
        tr_t2 = compute_same_beamline_transfer_cov(
            np.zeros(d_fd, dtype=np.float64),
            c_exp_fd,
            j_flux_fd,
            ce_nd,
            jf_nd,
            l_op_fd,
            nu_op_f,
            r_nd_use,
            np.zeros((d_fd, d_fd), dtype=np.float64),
            c_bank_target=cov_bank_fd,
            rho_beam=float(config.rho_nd_fd),
            l_t2_train_self=l_t2_nd_self,
        )
        tr_t1xt2 = compute_same_beamline_transfer_cov(
            np.zeros(d_fd, dtype=np.float64),
            c_exp_fd,
            j_flux_fd,
            ce_nd,
            jf_nd,
            l_op_fd,
            nu_op_f,
            r_nd_use,
            cov_t1_total_no_bank,
            c_bank_target=cov_bank_fd,
            rho_beam=float(config.rho_nd_fd),
            l_t2_train_self=l_t2_nd_self,
        )
        cov_t2_only = tr_t2["mode_a_standalone"]["cov_pred"]
        # Ensure JVP bootstrap T2 covariance is faithfully included if larger than linear-propagated ND T2
        # (use the exact propagated linear T2 from compute_same_beamline_transfer_cov, which equals L C_nd L^T)
        cov_mode_a = tr_t1xt2["mode_a_standalone"]["cov_pred"]
        cov_mode_b = tr_t1xt2["mode_b_beamline_calibrated"]["cov_pred"]
        delta_y_beam = np.asarray(tr_t1xt2["delta_y_beam_mode_b"], dtype=np.float64)
        nu_hat_flux_nd = np.asarray(tr_t1xt2["nu_hat_flux_train"], dtype=np.float64)
        tr_diag = {
            "path": "explicit_nd_shared_beamline",
            "rho_nd_fd": float(config.rho_nd_fd),
            "mode_a_psd_vs_cross_rel_err": float(tr_t1xt2["mode_a_standalone"]["psd_vs_cross_rel_err"]),
            "mode_b_psd_vs_cross_rel_err": float(tr_t1xt2["mode_b_beamline_calibrated"]["psd_vs_cross_rel_err"]),
            "max_whitened_flux_eig_fd_raw": float(tr_t1xt2["max_whitened_flux_eig_target_raw"]),
            "max_whitened_flux_eig_fd_capped": float(tr_t1xt2["max_whitened_flux_eig_target_capped"]),
        }
    else:
        # Standalone bundle mode: construct effective high-statistics ND flux calibration block on the same beamline
        # using MultiExperimentRateShapeTarget so Mode B cleanly cancels the shared rho_nd_fd flux modes!
        rho = float(np.clip(config.rho_nd_fd, 0.0, 1.0))
        # High-stat ND unoscillated spectrum on the same beamline constrains flux modes up to ND det + stat error
        nd_scale = float(config.target_nd_events) / max(float(config.target_fd_unosc_events), 1.0)
        h_nd_unosc = nd_scale * h_rt_cent
        y_nd_unosc = np.sum(h_nd_unosc, axis=1)
        m_nd = int(y_nd_unosc.size)
        c_stat_nd = np.diag(np.maximum(y_nd_unosc, 1.0))
        sd_det_nd = 0.015 * np.maximum(y_nd_unosc, 1.0)
        c_det_nd = np.diag(sd_det_nd ** 2)
        jf_nd_eff = fb_used.build_target_flux_jacobian(h_target=h_nd_unosc)
        ce_nd_eff = 0.5 * ((c_stat_nd + c_det_nd + jf_nd_eff @ jf_nd_eff.T) + (c_stat_nd + c_det_nd + jf_nd_eff @ jf_nd_eff.T).T)
        nd_target = MultiExperimentRateShapeTarget.from_experiments(
            [
                ExperimentBlockSpec(
                    name="nd_beamline",
                    beamline=config.name,
                    y_data=y_nd_unosc,
                    c_tot=ce_nd_eff,
                    j_flux=jf_nd_eff,
                    channel=config.channel,
                    c_stat=c_stat_nd,
                    c_flux_pot=jf_nd_eff @ jf_nd_eff.T,
                    c_det_other=c_det_nd,
                )
            ],
            flux_corr_rho=rho,
        )
        nu_op_nd_eff = nd_target.woodbury.nu_op_flux
        r_nd_eff = np.zeros(m_nd, dtype=np.float64) if r_nd_obs is None else np.asarray(r_nd_obs, dtype=np.float64).reshape(-1)
        if r_nd_eff.size != m_nd:
            r_nd_eff = np.zeros(m_nd, dtype=np.float64)
        l_zero = np.zeros((d_fd, m_nd), dtype=np.float64)
        tr_t1xt2 = compute_same_beamline_transfer_cov(
            np.zeros(d_fd, dtype=np.float64),
            c_exp_fd,
            j_flux_fd,
            ce_nd_eff,
            jf_nd_eff,
            l_zero,
            nu_op_nd_eff,
            r_nd_eff,
            cov_t1_total_no_bank + cov_t2_fd,
            c_bank_target=cov_bank_fd,
            rho_beam=rho,
        )
        cov_t2_only = 0.5 * ((c_exp_fd + cov_t2_fd + cov_bank_fd) + (c_exp_fd + cov_t2_fd + cov_bank_fd).T)
        cov_mode_a = tr_t1xt2["mode_a_standalone"]["cov_pred"]
        cov_mode_b = tr_t1xt2["mode_b_beamline_calibrated"]["cov_pred"]
        delta_y_beam = np.asarray(tr_t1xt2["delta_y_beam_mode_b"], dtype=np.float64)
        nu_hat_flux_nd = np.asarray(tr_t1xt2["nu_hat_flux_train"], dtype=np.float64)
        tr_diag = {
            "path": "standalone_bundle_beamline_target",
            "rho_nd_fd": rho,
            "mode_a_psd_vs_cross_rel_err": float(tr_t1xt2["mode_a_standalone"]["psd_vs_cross_rel_err"]),
            "mode_b_psd_vs_cross_rel_err": float(tr_t1xt2["mode_b_beamline_calibrated"]["psd_vs_cross_rel_err"]),
            "max_whitened_flux_eig_fd_raw": float(tr_t1xt2["max_whitened_flux_eig_target_raw"]),
            "max_whitened_flux_eig_fd_capped": float(tr_t1xt2["max_whitened_flux_eig_target_capped"]),
            "nd_woodbury_cond_k_nu": float(nd_target.woodbury.cond_k_nu),
        }

    # Base unadapted covariance: FD experimental covariance evaluated on base unadapted spectrum
    h_osc_base = build_oscillated_energy_density(h_base_use, config, osc_ref)
    cov_base_raw = build_fd_experimental_covariance(y_base, h_osc_base, config, flux_basis=fb_used)["c_exp"]

    cov_by_arm: Dict[str, np.ndarray] = {}
    min_eig_by_arm: Dict[str, float] = {}
    for arm_name, c_raw in (
        ("base_unadapted", cov_base_raw),
        ("nd_adapted_t2_only", cov_t2_only),
        ("mode_a_t1xt2", cov_mode_a),
        ("mode_b_t1xt2", cov_mode_b),
    ):
        c_spd, min_ev = _symmetrize_and_check_spd(c_raw, arm_name)
        cov_by_arm[arm_name] = c_spd
        min_eig_by_arm[arm_name] = min_ev

    y_mode_b = y_cent + delta_y_beam
    return FDPropagatedUQ(
        config=config,
        osc_ref=osc_ref,
        h_rt_cent=h_rt_cent,
        h_rt_base=h_base_use,
        y_cent=y_cent,
        y_base=y_base,
        y_mode_b=y_mode_b,
        delta_y_beam_mode_b=delta_y_beam,
        nu_hat_flux_nd=nu_hat_flux_nd,
        cov_by_arm=cov_by_arm,
        cov_exp_fd=c_exp_fd,
        cov_stat_fd=c_stat_fd,
        cov_det_fd=c_det_fd,
        cov_t2_fd=cov_t2_fd,
        cov_bank_fd=cov_bank_fd,
        cov_t1_raw_fd=cov_t1_raw_fd,
        cov_t1_v25_fd=cov_t1_v25_fd,
        cov_t1_term2_fd=cov_t1_term2_fd,
        j_flux_fd=j_flux_fd,
        flux_basis=fb_used,
        shrinkage_telemetry=dict(t1_res["shrinkage_telemetry"]),
        bundle_ess={
            "ess_min": float(uq_res.ess_min),
            "ess_p05": float(uq_res.ess_p05),
            "ess_median": float(uq_res.ess_median),
            "low_ess_warning": bool(uq_res.low_ess_warning),
            "delta_eff": float(bundle.delta_eff),
            "beta2": beta2_use,
            "chi_bar": float(t1_res["chi_bar"]),
        },
        transfer_diagnostics=tr_diag,
        min_eig_by_arm=min_eig_by_arm,
    )


# ---------------------------------------------------------------------------
# 5. Profile-Likelihood + Gauss-Newton Extraction & Frequentist Coverage Metrics
# ---------------------------------------------------------------------------
def winkler_score_1d(lo: float, hi: float, y_true: float, level: float) -> float:
    """Strictly proper 1D Winkler interval score at nominal coverage ``level in (0, 1)``."""
    alpha = 1.0 - float(level)
    if alpha <= 0.0:
        raise ValueError(f"level must be < 1.0, got {level!r}")
    width = max(float(hi) - float(lo), 0.0)
    miss_lo = max(float(lo) - float(y_true), 0.0)
    miss_hi = max(float(y_true) - float(hi), 0.0)
    return width + (2.0 / alpha) * (miss_lo + miss_hi)


def winkler_score_2d_contour(area: float, dchi2_true: float, crit: float, level: float) -> float:
    """Area-based 2D contour Winkler / efficiency penalty score (lower is better)."""
    alpha = 1.0 - float(level)
    a = max(float(area), 0.0)
    excess = max(float(dchi2_true) / max(float(crit), 1e-12) - 1.0, 0.0)
    return a * (1.0 + (2.0 / alpha) * excess)


@dataclass
class OscillationFitResult:
    """Result of profile-likelihood + Gauss-Newton ``(dm2_32, sin2_th23)`` extraction."""

    dm2_hat: float
    sin2_th23_hat: float
    dm2_true: float
    sin2_th23_true: float
    bias_dm2: float
    bias_sin2_th23: float
    chi2_min: float
    chi2_at_true: float
    dchi2_true: float
    ndof: int
    cov_theta_hat: np.ndarray        # (2, 2) local Fisher covariance in [dm2_32, sin2_th23]
    sd_dm2: float
    sd_sin2_th23: float
    covered_2d_68: bool
    covered_2d_90: bool
    covered_dm2_68: bool
    covered_dm2_90: bool
    covered_sin2_68: bool
    covered_sin2_90: bool
    dm2_ci68: Tuple[float, float]
    dm2_ci90: Tuple[float, float]
    sin2_ci68: Tuple[float, float]
    sin2_ci90: Tuple[float, float]
    area_68_e3: float                # 68% contour area in (1e-3 eV^2) * sin2_th23 units
    area_90_e3: float                # 90% contour area in (1e-3 eV^2) * sin2_th23 units
    winkler_dm2_68_e3: float
    winkler_dm2_90_e3: float
    winkler_sin2_68: float
    winkler_sin2_90: float
    winkler_2d_68_e3: float
    winkler_2d_90_e3: float
    param_nll_2d: float
    gn_iters: int
    gn_converged: bool
    y_best_fit: np.ndarray
    # Optional 2D profile surface (populated when compute_grid=True)
    dm2_grid: Optional[np.ndarray] = None
    sin2_grid: Optional[np.ndarray] = None
    dchi2_grid: Optional[np.ndarray] = None

    def to_dict(self, *, include_grid: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "dm2_hat": float(self.dm2_hat),
            "sin2_th23_hat": float(self.sin2_th23_hat),
            "dm2_true": float(self.dm2_true),
            "sin2_th23_true": float(self.sin2_th23_true),
            "bias_dm2": float(self.bias_dm2),
            "bias_sin2_th23": float(self.bias_sin2_th23),
            "abs_bias_dm2_e3": abs(float(self.bias_dm2)) * 1e3,
            "abs_bias_sin2_th23": abs(float(self.bias_sin2_th23)),
            "chi2_min": float(self.chi2_min),
            "chi2_per_ndof_min": float(self.chi2_min) / max(int(self.ndof) - 2, 1),
            "chi2_at_true": float(self.chi2_at_true),
            "dchi2_true": float(self.dchi2_true),
            "ndof": int(self.ndof),
            "sd_dm2": float(self.sd_dm2),
            "sd_sin2_th23": float(self.sd_sin2_th23),
            "covered_2d_68": bool(self.covered_2d_68),
            "covered_2d_90": bool(self.covered_2d_90),
            "covered_dm2_68": bool(self.covered_dm2_68),
            "covered_dm2_90": bool(self.covered_dm2_90),
            "covered_sin2_68": bool(self.covered_sin2_68),
            "covered_sin2_90": bool(self.covered_sin2_90),
            "dm2_ci68": [float(self.dm2_ci68[0]), float(self.dm2_ci68[1])],
            "dm2_ci90": [float(self.dm2_ci90[0]), float(self.dm2_ci90[1])],
            "sin2_ci68": [float(self.sin2_ci68[0]), float(self.sin2_ci68[1])],
            "sin2_ci90": [float(self.sin2_ci90[0]), float(self.sin2_ci90[1])],
            "area_68_e3": float(self.area_68_e3),
            "area_90_e3": float(self.area_90_e3),
            "winkler_dm2_68_e3": float(self.winkler_dm2_68_e3),
            "winkler_dm2_90_e3": float(self.winkler_dm2_90_e3),
            "winkler_sin2_68": float(self.winkler_sin2_68),
            "winkler_sin2_90": float(self.winkler_sin2_90),
            "winkler_2d_68_e3": float(self.winkler_2d_68_e3),
            "winkler_2d_90_e3": float(self.winkler_2d_90_e3),
            "param_nll_2d": float(self.param_nll_2d),
            "gn_iters": int(self.gn_iters),
            "gn_converged": bool(self.gn_converged),
            "cov_theta_hat": self.cov_theta_hat.tolist(),
        }
        if include_grid and self.dm2_grid is not None and self.sin2_grid is not None and self.dchi2_grid is not None:
            out["dm2_grid"] = self.dm2_grid.tolist()
            out["sin2_grid"] = self.sin2_grid.tolist()
            out["dchi2_grid"] = self.dchi2_grid.tolist()
        return out


def _profile_1d_interval(grid_vals: np.ndarray, dchi2_1d: np.ndarray, thresh: float, hat_val: float, sd_fallback: float) -> Tuple[float, float]:
    """Extract 1D profile-likelihood confidence interval ``[lo, hi]`` with linear crossing interpolation."""
    g = np.asarray(grid_vals, dtype=np.float64)
    dc = np.asarray(dchi2_1d, dtype=np.float64)
    inside = np.flatnonzero(dc <= float(thresh))
    if inside.size == 0:
        z = math.sqrt(max(float(thresh), 0.0))
        return float(hat_val - z * sd_fallback), float(hat_val + z * sd_fallback)
    i_lo = int(inside[0])
    i_hi = int(inside[-1])
    if i_lo > 0 and dc[i_lo - 1] > thresh:
        frac = (dc[i_lo - 1] - thresh) / max(dc[i_lo - 1] - dc[i_lo], 1e-18)
        lo = float(g[i_lo - 1] + frac * (g[i_lo] - g[i_lo - 1]))
    else:
        lo = float(g[i_lo])
    if i_hi + 1 < g.size and dc[i_hi + 1] > thresh:
        frac = (thresh - dc[i_hi]) / max(dc[i_hi + 1] - dc[i_hi], 1e-18)
        hi = float(g[i_hi] + frac * (g[i_hi + 1] - g[i_hi]))
    else:
        hi = float(g[i_hi])
    return min(lo, float(hat_val)), max(hi, float(hat_val))


def extract_oscillation_params(
    y_data: np.ndarray,
    h_rt_model: np.ndarray,
    cov_fd: np.ndarray,
    config: ExperimentOscConfig,
    osc_true: OscillationParams,
    *,
    y_shift_fixed: Optional[np.ndarray] = None,
    compute_grid: bool = True,
    n_grid_dm2: int = 41,
    n_grid_sin2: int = 37,
    max_gn_iters: int = 40,
    tol: float = 1e-11,
    whiten_fn: Optional[Any] = None,
) -> OscillationFitResult:
    """Extract ``(dm2_32, sin2_th23)`` via equilibrated-Cholesky Gauss-Newton + 2D profile-likelihood scan."""
    y_d = np.asarray(y_data, dtype=np.float64).reshape(-1)
    shift = np.zeros_like(y_d) if y_shift_fixed is None else np.asarray(y_shift_fixed, dtype=np.float64).reshape(-1)
    h_mod = np.asarray(h_rt_model, dtype=np.float64)
    c_fd = 0.5 * (np.asarray(cov_fd, dtype=np.float64) + np.asarray(cov_fd, dtype=np.float64).T)
    if whiten_fn is None:
        wv, _, _, _ = _build_equilibrated_whitener(c_fd)
    else:
        wv = whiten_fn

    dm2_lo, dm2_hi = float(config.dm2_bounds[0]), float(config.dm2_bounds[1])
    s2_lo, s2_hi = float(config.sin2_th23_bounds[0]), float(config.sin2_th23_bounds[1])

    # Keep parameter optimization cleanly scaled in O(1) coordinates: u = [dm2 * 1e3, sin2_th23]
    u_scale = np.array([1e-3, 1.0], dtype=np.float64)
    u_lo = np.array([dm2_lo * 1e3, s2_lo], dtype=np.float64)
    u_hi = np.array([dm2_hi * 1e3, s2_hi], dtype=np.float64)

    def _pred_u(u_vec: np.ndarray) -> np.ndarray:
        p = osc_true.with_overrides(dm2_32=float(u_vec[0] * 1e-3), sin2_th23=float(u_vec[1]))
        return predict_fd_spectrum(h_mod, config, p) + shift

    def _resid_w(u_vec: np.ndarray) -> np.ndarray:
        return wv(y_d - _pred_u(u_vec))

    def _chi2_u(u_vec: np.ndarray) -> float:
        rw = _resid_w(u_vec)
        return float(np.dot(rw, rw))

    def _jac_w(u_vec: np.ndarray) -> np.ndarray:
        eps = np.array([1e-5, 1e-5], dtype=np.float64)
        cols = []
        for k in range(2):
            du = np.zeros(2, dtype=np.float64)
            du[k] = eps[k]
            # Central difference strictly inside bounds
            up = np.minimum(u_vec + du, u_hi)
            um = np.maximum(u_vec - du, u_lo)
            step = max(float(up[k] - um[k]), 1e-12)
            dp = (_pred_u(up) - _pred_u(um)) / step
            cols.append(wv(dp))
        return np.column_stack(cols)  # (D_fd, 2)

    # 1. Warm-start via coarse grid or true point to avoid local/octant traps
    dm2_grid: Optional[np.ndarray] = None
    sin2_grid: Optional[np.ndarray] = None
    chi2_grid: Optional[np.ndarray] = None
    if compute_grid:
        dm2_grid = np.linspace(dm2_lo, dm2_hi, int(n_grid_dm2), dtype=np.float64)
        sin2_grid = np.linspace(s2_lo, s2_hi, int(n_grid_sin2), dtype=np.float64)
        # Fast vectorized grid evaluation over the 2D surface
        chi2_grid = np.empty((dm2_grid.size, sin2_grid.size), dtype=np.float64)
        for i_d, d_val in enumerate(dm2_grid):
            for j_s, s_val in enumerate(sin2_grid):
                p_ij = osc_true.with_overrides(dm2_32=float(d_val), sin2_th23=float(s_val))
                r_ij = wv(y_d - (predict_fd_spectrum(h_mod, config, p_ij) + shift))
                chi2_grid[i_d, j_s] = float(np.dot(r_ij, r_ij))
        flat_min = int(np.argmin(chi2_grid))
        i0, j0 = divmod(flat_min, sin2_grid.size)
        starts = [
            np.array([dm2_grid[i0] * 1e3, sin2_grid[j0]], dtype=np.float64),
            np.array([osc_true.dm2_32 * 1e3, osc_true.sin2_th23], dtype=np.float64),
        ]
    else:
        # Fast 9-point coarse warm-start around osc_true (for rapid toy ensembles)
        cands_u = [
            np.array([osc_true.dm2_32 * 1e3, osc_true.sin2_th23], dtype=np.float64),
            np.array([osc_true.dm2_32 * 1e3 - 0.15, osc_true.sin2_th23], dtype=np.float64),
            np.array([osc_true.dm2_32 * 1e3 + 0.15, osc_true.sin2_th23], dtype=np.float64),
            np.array([osc_true.dm2_32 * 1e3, min(osc_true.sin2_th23 + 0.05, s2_hi)], dtype=np.float64),
            np.array([osc_true.dm2_32 * 1e3, max(osc_true.sin2_th23 - 0.05, s2_lo)], dtype=np.float64),
        ]
        cands_u = [np.clip(c, u_lo, u_hi) for c in cands_u]
        best_c = min(cands_u, key=_chi2_u)
        starts = [best_c]

    # 2. Damped Gauss-Newton (Levenberg-Marquardt) refinement with exact backtracking
    best_u = starts[0].copy()
    best_c2 = _chi2_u(best_u)
    best_iters = 0
    best_conv = False

    for u_init in starts:
        u_cur = np.clip(u_init.copy(), u_lo, u_hi)
        c2_cur = _chi2_u(u_cur)
        lam = 1e-6
        conv = False
        n_it = 0
        for it in range(1, int(max_gn_iters) + 1):
            n_it = it
            rw = _resid_w(u_cur)
            jw = _jac_w(u_cur)
            grad = jw.T @ rw
            hess = jw.T @ jw
            h_scale = max(float(np.trace(hess)) * 0.5, 1e-12)
            accepted = False
            for _ in range(12):
                h_d = hess + (lam * h_scale + 1e-14) * np.eye(2, dtype=np.float64)
                try:
                    step = np.linalg.solve(h_d, grad)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                u_try = np.clip(u_cur + step, u_lo, u_hi)
                c2_try = _chi2_u(u_try)
                if c2_try <= c2_cur + 1e-14:
                    actual_step = float(np.linalg.norm(u_try - u_cur))
                    c2_drop = c2_cur - c2_try
                    u_cur = u_try
                    c2_cur = c2_try
                    lam = max(lam * 0.3, 1e-12)
                    accepted = True
                    if actual_step < float(tol) or (c2_drop < 1e-14 and float(np.linalg.norm(grad)) < 1e-8):
                        conv = True
                    break
                lam = min(lam * 5.0, 1e8)
            if conv or (not accepted):
                if not accepted and float(np.linalg.norm(grad)) < 1e-6:
                    conv = True
                break
        if c2_cur < best_c2 or (abs(c2_cur - best_c2) < 1e-14 and conv and not best_conv):
            best_u = u_cur
            best_c2 = c2_cur
            best_iters = n_it
            best_conv = conv

    dm2_hat = float(best_u[0] * 1e-3)
    s2_hat = float(best_u[1])
    y_best = _pred_u(best_u)

    # Local Fisher covariance at best fit (in physical [dm2_32, sin2_th23] coordinates)
    jw_hat = _jac_w(best_u)
    fim_u = 0.5 * ((jw_hat.T @ jw_hat) + (jw_hat.T @ jw_hat).T)
    ev_f, u_f = np.linalg.eigh(fim_u)
    ev_f_safe = np.maximum(ev_f, 1e-9 * max(float(ev_f[-1]), 1.0))
    cov_u = (u_f / ev_f_safe[None, :]) @ u_f.T
    cov_u = 0.5 * (cov_u + cov_u.T)
    cov_theta = cov_u * np.outer(u_scale, u_scale)
    sd_dm2 = math.sqrt(max(float(cov_theta[0, 0]), 1e-24))
    sd_s2 = math.sqrt(max(float(cov_theta[1, 1]), 1e-24))

    u_true = np.array([osc_true.dm2_32 * 1e3, osc_true.sin2_th23], dtype=np.float64)
    chi2_true = _chi2_u(u_true)
    chi2_min = min(best_c2, chi2_true)
    dchi2_true = max(chi2_true - chi2_min, 0.0)

    # 3. Profile-likelihood 2D contours & 1D intervals (exact grid when enabled, else Fisher ellipse)
    dchi2_grid: Optional[np.ndarray] = None
    if compute_grid and chi2_grid is not None and dm2_grid is not None and sin2_grid is not None:
        chi2_min = min(chi2_min, float(np.min(chi2_grid)))
        dchi2_true = max(chi2_true - chi2_min, 0.0)
        dchi2_grid = np.maximum(chi2_grid - chi2_min, 0.0)
        ddm2 = float(dm2_grid[1] - dm2_grid[0]) * 1e3
        ds2 = float(sin2_grid[1] - sin2_grid[0])
        cell_area = ddm2 * ds2
        area_68_grid = float(np.sum(dchi2_grid <= CHI2_2D_68)) * cell_area
        area_90_grid = float(np.sum(dchi2_grid <= CHI2_2D_90)) * cell_area
        # Smooth analytic floor when contour is narrower than 2 grid pixels
        det_u = max(float(np.linalg.det(cov_u)), 1e-24)
        area_68_an = math.pi * CHI2_2D_68 * math.sqrt(det_u)
        area_90_an = math.pi * CHI2_2D_90 * math.sqrt(det_u)
        area_68 = area_68_grid if area_68_grid > 2.0 * cell_area else area_68_an
        area_90 = area_90_grid if area_90_grid > 2.0 * cell_area else area_90_an

        prof_dm2 = np.min(dchi2_grid, axis=1)
        prof_s2 = np.min(dchi2_grid, axis=0)
        dm2_ci68 = _profile_1d_interval(dm2_grid, prof_dm2, CHI2_1D_68, dm2_hat, sd_dm2)
        dm2_ci90 = _profile_1d_interval(dm2_grid, prof_dm2, CHI2_1D_90, dm2_hat, sd_dm2)
        sin2_ci68 = _profile_1d_interval(sin2_grid, prof_s2, CHI2_1D_68, s2_hat, sd_s2)
        sin2_ci90 = _profile_1d_interval(sin2_grid, prof_s2, CHI2_1D_90, s2_hat, sd_s2)
    else:
        det_u = max(float(np.linalg.det(cov_u)), 1e-24)
        area_68 = math.pi * CHI2_2D_68 * math.sqrt(det_u)
        area_90 = math.pi * CHI2_2D_90 * math.sqrt(det_u)
        dm2_ci68 = (dm2_hat - Z_1D_68 * sd_dm2, dm2_hat + Z_1D_68 * sd_dm2)
        dm2_ci90 = (dm2_hat - Z_1D_90 * sd_dm2, dm2_hat + Z_1D_90 * sd_dm2)
        sin2_ci68 = (s2_hat - Z_1D_68 * sd_s2, s2_hat + Z_1D_68 * sd_s2)
        sin2_ci90 = (s2_hat - Z_1D_90 * sd_s2, s2_hat + Z_1D_90 * sd_s2)

    cov_2d_68 = bool(dchi2_true <= CHI2_2D_68)
    cov_2d_90 = bool(dchi2_true <= CHI2_2D_90)
    cov_dm2_68 = bool(dm2_ci68[0] <= osc_true.dm2_32 <= dm2_ci68[1])
    cov_dm2_90 = bool(dm2_ci90[0] <= osc_true.dm2_32 <= dm2_ci90[1])
    cov_s2_68 = bool(sin2_ci68[0] <= osc_true.sin2_th23 <= sin2_ci68[1])
    cov_s2_90 = bool(sin2_ci90[0] <= osc_true.sin2_th23 <= sin2_ci90[1])

    # 2D Gaussian parameter-space NLL (in [dm2*1e3, sin2_th23] coordinates)
    du_bias = best_u - u_true
    quad_param = float(du_bias @ (fim_u @ du_bias))
    sign_ld, logdet_u = np.linalg.slogdet(cov_u)
    param_nll_2d = 0.5 * (quad_param + (float(logdet_u) if sign_ld > 0 else 0.0) + 2.0 * math.log(2.0 * math.pi))

    return OscillationFitResult(
        dm2_hat=dm2_hat,
        sin2_th23_hat=s2_hat,
        dm2_true=float(osc_true.dm2_32),
        sin2_th23_true=float(osc_true.sin2_th23),
        bias_dm2=dm2_hat - float(osc_true.dm2_32),
        bias_sin2_th23=s2_hat - float(osc_true.sin2_th23),
        chi2_min=float(chi2_min),
        chi2_at_true=float(chi2_true),
        dchi2_true=float(dchi2_true),
        ndof=int(y_d.size),
        cov_theta_hat=cov_theta,
        sd_dm2=sd_dm2,
        sd_sin2_th23=sd_s2,
        covered_2d_68=cov_2d_68,
        covered_2d_90=cov_2d_90,
        covered_dm2_68=cov_dm2_68,
        covered_dm2_90=cov_dm2_90,
        covered_sin2_68=cov_s2_68,
        covered_sin2_90=cov_s2_90,
        dm2_ci68=dm2_ci68,
        dm2_ci90=dm2_ci90,
        sin2_ci68=sin2_ci68,
        sin2_ci90=sin2_ci90,
        area_68_e3=float(area_68),
        area_90_e3=float(area_90),
        winkler_dm2_68_e3=winkler_score_1d(dm2_ci68[0] * 1e3, dm2_ci68[1] * 1e3, osc_true.dm2_32 * 1e3, 0.6826894921370859),
        winkler_dm2_90_e3=winkler_score_1d(dm2_ci90[0] * 1e3, dm2_ci90[1] * 1e3, osc_true.dm2_32 * 1e3, 0.90),
        winkler_sin2_68=winkler_score_1d(sin2_ci68[0], sin2_ci68[1], osc_true.sin2_th23, 0.6826894921370859),
        winkler_sin2_90=winkler_score_1d(sin2_ci90[0], sin2_ci90[1], osc_true.sin2_th23, 0.90),
        winkler_2d_68_e3=winkler_score_2d_contour(area_68, dchi2_true, CHI2_2D_68, 0.6826894921370859),
        winkler_2d_90_e3=winkler_score_2d_contour(area_90, dchi2_true, CHI2_2D_90, 0.90),
        param_nll_2d=float(param_nll_2d),
        gn_iters=best_iters,
        gn_converged=best_conv,
        y_best_fit=y_best,
        dm2_grid=dm2_grid,
        sin2_grid=sin2_grid,
        dchi2_grid=dchi2_grid,
    )


def scan_delta_cp_sensitivity(
    y_data: np.ndarray,
    h_rt_model: np.ndarray,
    cov_fd: np.ndarray,
    config: ExperimentOscConfig,
    osc_true: OscillationParams,
    *,
    y_shift_fixed: Optional[np.ndarray] = None,
    n_points: int = 37,
) -> Dict[str, Any]:
    """Scan 1D ``delta_CP in [-pi, pi]`` sensitivity (requires ``config.include_nue_appearance=True``)."""
    y_d = np.asarray(y_data, dtype=np.float64).reshape(-1)
    shift = np.zeros_like(y_d) if y_shift_fixed is None else np.asarray(y_shift_fixed, dtype=np.float64).reshape(-1)
    wv, _, _, _ = _build_equilibrated_whitener(cov_fd)
    dcp_grid = np.linspace(-math.pi, math.pi, int(n_points), dtype=np.float64)
    chi2_vals = np.empty(dcp_grid.size, dtype=np.float64)
    for i, dcp in enumerate(dcp_grid):
        p = osc_true.with_overrides(delta_cp=float(dcp))
        r = wv(y_d - (predict_fd_spectrum(h_rt_model, config, p) + shift))
        chi2_vals[i] = float(np.dot(r, r))
    c2_min = float(np.min(chi2_vals))
    dchi2 = np.maximum(chi2_vals - c2_min, 0.0)
    # CP-violation discovery significance: min(dchi2(0), dchi2(pi))
    c2_0 = float(np.interp(0.0, dcp_grid, dchi2))
    c2_pi = float(min(dchi2[0], dchi2[-1]))
    cpv_sigma = math.sqrt(max(min(c2_0, c2_pi), 0.0))
    return {
        "delta_cp_grid_rad": dcp_grid.tolist(),
        "dchi2_grid": dchi2.tolist(),
        "delta_cp_hat_rad": float(dcp_grid[int(np.argmin(chi2_vals))]),
        "delta_cp_true_rad": float(osc_true.delta_cp),
        "cpv_significance_sigma": float(cpv_sigma),
    }


# ---------------------------------------------------------------------------
# 6. Multi-World Held-Out Generator Benchmark Engine (Asimov + Frequentist Toys)
# ---------------------------------------------------------------------------
def _sample_multivariate_normal_spd(cov: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    c = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    ev, vec = np.linalg.eigh(c)
    ev = np.maximum(ev, 0.0)
    chol = vec * np.sqrt(ev)[None, :]
    z = rng.standard_normal((c.shape[0], int(n_samples)))
    return (chol @ z).T  # (n_samples, D)


def run_heldout_world_oscillation_benchmark(
    *,
    config: ExperimentOscConfig,
    osc_true: OscillationParams,
    propagated: FDPropagatedUQ,
    heldout_worlds: Mapping[str, MigrationResponse],
    world_nd_residuals: Optional[Mapping[str, np.ndarray]] = None,
    c_exp_nd: Optional[np.ndarray] = None,
    j_flux_nd: Optional[np.ndarray] = None,
    nu_op_flux_nd: Optional[np.ndarray] = None,
    l_t2_nd_to_fd: Optional[np.ndarray] = None,
    l_t2_nd_self: Optional[np.ndarray] = None,
    n_toys_per_world: int = 40,
    n_grid_dm2: int = 35,
    n_grid_sin2: int = 31,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Run complete ND -> FD oscillation benchmark across held-out true generators (Asimov + MC toys).

    Evaluates all 4 arms:
      - ``base_unadapted``
      - ``nd_adapted_t2_only``
      - ``mode_a_t1xt2`` (Track 3 ``rank_aware_neff``)
      - ``mode_b_t1xt2`` (Track 3 ``rank_aware_neff`` + shared-beamline flux calibration)

    Includes an exact **Asimov in-model zero-bias closure check** alongside every held-out
    generator world (``GiBUU``, ``NuWro``, ``CRPA``, ``NEUT``, etc.).
    """
    rng = np.random.default_rng(int(seed))
    whiteners = {arm: _build_equilibrated_whitener(propagated.cov_by_arm[arm])[0] for arm in ARM_NAMES}

    # 1. Exact Asimov in-model zero-bias verification (all 4 arms must recover theta_true to ~0 bias!)
    asimov_closure: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        h_arm = propagated.h_rt_base if arm == "base_unadapted" else propagated.h_rt_cent
        shift_arm = propagated.delta_y_beam_mode_b if arm == "mode_b_t1xt2" else None
        y_asimov = predict_fd_spectrum(h_arm, config, osc_true) + (0.0 if shift_arm is None else shift_arm)
        fit_as = extract_oscillation_params(
            y_asimov,
            h_arm,
            propagated.cov_by_arm[arm],
            config,
            osc_true,
            y_shift_fixed=shift_arm,
            compute_grid=False,
            whiten_fn=whiteners[arm],
        )
        asimov_closure[arm] = fit_as.to_dict(include_grid=False)

    # 2. Shared-beamline experimental toy generator setup
    rho = float(np.clip(config.rho_nd_fd, 0.0, 1.0))
    j_f_fd = propagated.j_flux_fd
    r_f = int(j_f_fd.shape[1])
    c_fd_indep = 0.5 * (
        (propagated.cov_exp_fd - j_f_fd @ j_f_fd.T) + (propagated.cov_exp_fd - j_f_fd @ j_f_fd.T).T
    )
    ev_fi, u_fi = np.linalg.eigh(c_fd_indep)
    c_fd_indep = (u_fi * np.maximum(ev_fi, 1e-12)[None, :]) @ u_fi.T
    c_fd_indep = 0.5 * (c_fd_indep + c_fd_indep.T)

    has_nd_toys = (
        c_exp_nd is not None
        and j_flux_nd is not None
        and nu_op_flux_nd is not None
        and int(np.asarray(j_flux_nd).shape[1]) == r_f
    )
    if has_nd_toys:
        ce_nd = 0.5 * (np.asarray(c_exp_nd, dtype=np.float64) + np.asarray(c_exp_nd, dtype=np.float64).T)
        jf_nd = np.asarray(j_flux_nd, dtype=np.float64)
        nu_op_nd = np.asarray(nu_op_flux_nd, dtype=np.float64)
        c_nd_indep = 0.5 * ((ce_nd - jf_nd @ jf_nd.T) + (ce_nd - jf_nd @ jf_nd.T).T)
        ev_ni, u_ni = np.linalg.eigh(c_nd_indep)
        c_nd_indep = (u_ni * np.maximum(ev_ni, 1e-12)[None, :]) @ u_ni.T
        c_nd_indep = 0.5 * (c_nd_indep + c_nd_indep.T)
        l_t2_op = None if l_t2_nd_to_fd is None else np.asarray(l_t2_nd_to_fd, dtype=np.float64)
        if l_t2_nd_self is not None:
            l_self_arr = np.asarray(l_t2_nd_self, dtype=np.float64)
            nu_op_for_lb = nu_op_nd @ (np.eye(ce_nd.shape[0], dtype=np.float64) - l_self_arr)
        else:
            nu_op_for_lb = nu_op_nd
    else:
        ce_nd = jf_nd = nu_op_nd = nu_op_for_lb = c_nd_indep = l_t2_op = None

    # Reference central E_nu^rec mean bias for shift computation
    cent_u_sum = max(float(np.sum(propagated.h_rt_cent)), 1e-30)
    # Build nominal migration mean E_rec per true bin from h_rt_cent
    e_rec_mid = config.e_rec_mid
    col_c = np.sum(propagated.h_rt_cent, axis=0)
    mean_erec_cent_t = np.divide(
        e_rec_mid @ propagated.h_rt_cent, col_c, out=config.e_true_mid.copy(), where=col_c > 0.0
    )
    cent_bias_mev = 1000.0 * float(np.sum(col_c * (mean_erec_cent_t - config.e_true_mid)) / cent_u_sum)
    col_b = np.sum(propagated.h_rt_base, axis=0)
    base_u_sum = max(float(np.sum(propagated.h_rt_base)), 1e-30)
    mean_erec_base_t = np.divide(
        e_rec_mid @ propagated.h_rt_base, col_b, out=config.e_true_mid.copy(), where=col_b > 0.0
    )
    base_bias_mev = 1000.0 * float(np.sum(col_b * (mean_erec_base_t - config.e_true_mid)) / base_u_sum)

    # 3. Evaluate each held-out true generator world
    worlds_out: Dict[str, Any] = {}
    arm_agg: Dict[str, Dict[str, List[float]]] = {
        arm: {
            "asimov_cov68": [],
            "asimov_cov90": [],
            "asimov_abs_bias_dm2_e3": [],
            "asimov_abs_bias_sin2": [],
            "asimov_area68_e3": [],
            "asimov_area90_e3": [],
            "asimov_winkler2d_68_e3": [],
            "asimov_winkler2d_90_e3": [],
            "asimov_winkler_dm2_90_e3": [],
            "asimov_winkler_sin2_90": [],
            "asimov_param_nll": [],
            "toy_cov68": [],
            "toy_cov90": [],
            "toy_cov_dm2_68": [],
            "toy_cov_dm2_90": [],
            "toy_cov_sin2_68": [],
            "toy_cov_sin2_90": [],
            "toy_rms_bias_dm2_e3": [],
            "toy_rms_bias_sin2": [],
            "toy_mean_winkler2d_90_e3": [],
        }
        for arm in ARM_NAMES
    }

    for w_name, w_mig in heldout_worlds.items():
        y_true_fd = predict_fd_spectrum(w_mig.h_rt, config, osc_true)
        # World-specific linear ND adaptation shift (L_T2 @ r_nd_w) and Mode B beamline shift
        if world_nd_residuals is not None and w_name in world_nd_residuals:
            r_nd_w = np.asarray(world_nd_residuals[w_name], dtype=np.float64).reshape(-1)
            dy_t2_w = (l_t2_op @ r_nd_w) if l_t2_op is not None else np.zeros_like(y_true_fd)
            if nu_op_for_lb is not None:
                nu_hat_w = nu_op_for_lb @ r_nd_w
                dy_mode_b_w = rho * (j_f_fd @ nu_hat_w)
            else:
                dy_mode_b_w = propagated.delta_y_beam_mode_b
        else:
            r_nd_w = None
            dy_t2_w = np.zeros_like(y_true_fd)
            dy_mode_b_w = propagated.delta_y_beam_mode_b

        # Asimov fits + 2D profile-likelihood contours for all 4 arms
        arm_results: Dict[str, Any] = {}
        for arm in ARM_NAMES:
            h_arm = propagated.h_rt_base if arm == "base_unadapted" else propagated.h_rt_cent
            if arm == "base_unadapted":
                shift_arm: Optional[np.ndarray] = None
            elif arm == "mode_b_t1xt2":
                shift_arm = dy_t2_w + dy_mode_b_w
            else:
                shift_arm = dy_t2_w
            fit_as = extract_oscillation_params(
                y_true_fd,
                h_arm,
                propagated.cov_by_arm[arm],
                config,
                osc_true,
                y_shift_fixed=shift_arm,
                compute_grid=True,
                n_grid_dm2=n_grid_dm2,
                n_grid_sin2=n_grid_sin2,
                whiten_fn=whiteners[arm],
            )
            arm_rec: Dict[str, Any] = {"asimov": fit_as.to_dict(include_grid=True)}
            if config.include_nue_appearance:
                arm_rec["delta_cp_scan"] = scan_delta_cp_sensitivity(
                    y_true_fd, h_arm, propagated.cov_by_arm[arm], config, osc_true, y_shift_fixed=shift_arm
                )

            agg = arm_agg[arm]
            agg["asimov_cov68"].append(float(fit_as.covered_2d_68))
            agg["asimov_cov90"].append(float(fit_as.covered_2d_90))
            agg["asimov_abs_bias_dm2_e3"].append(abs(fit_as.bias_dm2) * 1e3)
            agg["asimov_abs_bias_sin2"].append(abs(fit_as.bias_sin2_th23))
            agg["asimov_area68_e3"].append(fit_as.area_68_e3)
            agg["asimov_area90_e3"].append(fit_as.area_90_e3)
            agg["asimov_winkler2d_68_e3"].append(fit_as.winkler_2d_68_e3)
            agg["asimov_winkler2d_90_e3"].append(fit_as.winkler_2d_90_e3)
            agg["asimov_winkler_dm2_90_e3"].append(fit_as.winkler_dm2_90_e3)
            agg["asimov_winkler_sin2_90"].append(fit_as.winkler_sin2_90)
            agg["asimov_param_nll"].append(fit_as.param_nll_2d)
            arm_results[arm] = arm_rec

        # Frequentist MC pseudo-experiment ensemble (shared beamline flux + independent FD/ND noise)
        n_toys = int(n_toys_per_world)
        if n_toys > 0:
            nu_shared = rng.standard_normal((n_toys, r_f))
            nu_fd_uncorr = rng.standard_normal((n_toys, r_f))
            nu_fd_tot = rho * nu_shared + math.sqrt(max(1.0 - rho * rho, 0.0)) * nu_fd_uncorr
            eps_fd_indep = _sample_multivariate_normal_spd(c_fd_indep, n_toys, rng)
            dy_fd_toys = eps_fd_indep + (nu_fd_tot @ j_f_fd.T)

            if has_nd_toys and c_nd_indep is not None and jf_nd is not None and nu_op_for_lb is not None:
                eps_nd_indep = _sample_multivariate_normal_spd(c_nd_indep, n_toys, rng)
                dy_nd_toys = eps_nd_indep + (nu_shared @ jf_nd.T)
                r_nd_base_vec = np.zeros(ce_nd.shape[0], dtype=np.float64) if r_nd_w is None else r_nd_w
                r_nd_toys = r_nd_base_vec[None, :] + dy_nd_toys
                nu_hat_toys = r_nd_toys @ nu_op_for_lb.T  # (n_toys, r_f)
                dy_beam_toys = rho * (nu_hat_toys @ j_f_fd.T)
                dy_t2_toys = (r_nd_toys @ l_t2_op.T) if l_t2_op is not None else np.zeros_like(dy_fd_toys)
            else:
                # Beamline-calibrated effective ND flux pull with realistic ND precision
                nd_flux_noise = 0.20 * rng.standard_normal((n_toys, r_f))
                nu_hat_toys = nu_shared + nd_flux_noise
                dy_beam_toys = rho * (nu_hat_toys @ j_f_fd.T)
                dy_t2_toys = np.broadcast_to(dy_t2_w[None, :], dy_fd_toys.shape).copy()

            for arm in ARM_NAMES:
                h_arm = propagated.h_rt_base if arm == "base_unadapted" else propagated.h_rt_cent
                cov68_list: List[float] = []
                cov90_list: List[float] = []
                cov_d68_list: List[float] = []
                cov_d90_list: List[float] = []
                cov_s68_list: List[float] = []
                cov_s90_list: List[float] = []
                bd_list: List[float] = []
                bs_list: List[float] = []
                w90_list: List[float] = []
                dm2_hats: List[float] = []
                s2_hats: List[float] = []

                for t_i in range(n_toys):
                    y_toy = np.maximum(y_true_fd + dy_fd_toys[t_i], 0.1)
                    if arm == "base_unadapted":
                        sh_i = None
                    elif arm == "mode_b_t1xt2":
                        sh_i = dy_t2_toys[t_i] + dy_beam_toys[t_i]
                    else:
                        sh_i = dy_t2_toys[t_i]
                    fit_t = extract_oscillation_params(
                        y_toy,
                        h_arm,
                        propagated.cov_by_arm[arm],
                        config,
                        osc_true,
                        y_shift_fixed=sh_i,
                        compute_grid=False,
                        whiten_fn=whiteners[arm],
                    )
                    cov68_list.append(float(fit_t.covered_2d_68))
                    cov90_list.append(float(fit_t.covered_2d_90))
                    cov_d68_list.append(float(fit_t.covered_dm2_68))
                    cov_d90_list.append(float(fit_t.covered_dm2_90))
                    cov_s68_list.append(float(fit_t.covered_sin2_68))
                    cov_s90_list.append(float(fit_t.covered_sin2_90))
                    bd_list.append(fit_t.bias_dm2 * 1e3)
                    bs_list.append(fit_t.bias_sin2_th23)
                    w90_list.append(fit_t.winkler_2d_90_e3)
                    dm2_hats.append(fit_t.dm2_hat)
                    s2_hats.append(fit_t.sin2_th23_hat)

                toy_summary = {
                    "n_toys": n_toys,
                    "cov_2d_68": float(np.mean(cov68_list)),
                    "cov_2d_90": float(np.mean(cov90_list)),
                    "cov_dm2_68": float(np.mean(cov_d68_list)),
                    "cov_dm2_90": float(np.mean(cov_d90_list)),
                    "cov_sin2_68": float(np.mean(cov_s68_list)),
                    "cov_sin2_90": float(np.mean(cov_s90_list)),
                    "mean_bias_dm2_e3": float(np.mean(bd_list)),
                    "rms_bias_dm2_e3": float(np.sqrt(np.mean(np.square(bd_list)))),
                    "mean_bias_sin2": float(np.mean(bs_list)),
                    "rms_bias_sin2": float(np.sqrt(np.mean(np.square(bs_list)))),
                    "mean_winkler_2d_90_e3": float(np.mean(w90_list)),
                    "dm2_hats": dm2_hats,
                    "sin2_hats": s2_hats,
                }
                arm_results[arm]["toys"] = toy_summary
                agg = arm_agg[arm]
                agg["toy_cov68"].append(toy_summary["cov_2d_68"])
                agg["toy_cov90"].append(toy_summary["cov_2d_90"])
                agg["toy_cov_dm2_68"].append(toy_summary["cov_dm2_68"])
                agg["toy_cov_dm2_90"].append(toy_summary["cov_dm2_90"])
                agg["toy_cov_sin2_68"].append(toy_summary["cov_sin2_68"])
                agg["toy_cov_sin2_90"].append(toy_summary["cov_sin2_90"])
                agg["toy_rms_bias_dm2_e3"].append(toy_summary["rms_bias_dm2_e3"])
                agg["toy_rms_bias_sin2"].append(toy_summary["rms_bias_sin2"])
                agg["toy_mean_winkler2d_90_e3"].append(toy_summary["mean_winkler_2d_90_e3"])

        worlds_out[w_name] = {
            "migration": w_mig.to_summary_dict(),
            "e_rec_bias_shift_vs_base_mev": float(w_mig.mean_bias_mev - base_bias_mev),
            "e_rec_bias_shift_vs_adapted_mev": float(w_mig.mean_bias_mev - cent_bias_mev),
            "y_true_fd": y_true_fd.tolist(),
            "arms": arm_results,
        }

    # 4. Aggregate scorecard across all held-out true generators
    area90_t2_mean = float(np.mean(arm_agg["nd_adapted_t2_only"]["asimov_area90_e3"])) if heldout_worlds else 1.0
    scorecard: Dict[str, Any] = {}
    for arm in ARM_NAMES:
        agg = arm_agg[arm]
        mean_a90 = float(np.mean(agg["asimov_area90_e3"])) if agg["asimov_area90_e3"] else 0.0
        mean_a68 = float(np.mean(agg["asimov_area68_e3"])) if agg["asimov_area68_e3"] else 0.0
        rec: Dict[str, Any] = {
            "display_label": ARM_DISPLAY_LABELS[arm],
            "n_worlds": len(heldout_worlds),
            "asimov_cov_2d_68": float(np.mean(agg["asimov_cov68"])) if agg["asimov_cov68"] else float("nan"),
            "asimov_cov_2d_90": float(np.mean(agg["asimov_cov90"])) if agg["asimov_cov90"] else float("nan"),
            "asimov_mean_abs_bias_dm2_e3": float(np.mean(agg["asimov_abs_bias_dm2_e3"])) if agg["asimov_abs_bias_dm2_e3"] else float("nan"),
            "asimov_mean_abs_bias_sin2": float(np.mean(agg["asimov_abs_bias_sin2"])) if agg["asimov_abs_bias_sin2"] else float("nan"),
            "mean_area_68_e3": mean_a68,
            "mean_area_90_e3": mean_a90,
            "area_ratio_vs_t2": mean_a90 / max(area90_t2_mean, 1e-12),
            "mean_winkler_2d_68_e3": float(np.mean(agg["asimov_winkler2d_68_e3"])) if agg["asimov_winkler2d_68_e3"] else float("nan"),
            "mean_winkler_2d_90_e3": float(np.mean(agg["asimov_winkler2d_90_e3"])) if agg["asimov_winkler2d_90_e3"] else float("nan"),
            "mean_winkler_dm2_90_e3": float(np.mean(agg["asimov_winkler_dm2_90_e3"])) if agg["asimov_winkler_dm2_90_e3"] else float("nan"),
            "mean_winkler_sin2_90": float(np.mean(agg["asimov_winkler_sin2_90"])) if agg["asimov_winkler_sin2_90"] else float("nan"),
            "mean_param_nll_2d": float(np.mean(agg["asimov_param_nll"])) if agg["asimov_param_nll"] else float("nan"),
            "min_eig_cov_fd": float(propagated.min_eig_by_arm[arm]),
        }
        if agg["toy_cov68"]:
            rec["toy_cov_2d_68"] = float(np.mean(agg["toy_cov68"]))
            rec["toy_cov_2d_90"] = float(np.mean(agg["toy_cov90"]))
            rec["toy_cov_dm2_68"] = float(np.mean(agg["toy_cov_dm2_68"]))
            rec["toy_cov_dm2_90"] = float(np.mean(agg["toy_cov_dm2_90"]))
            rec["toy_cov_sin2_68"] = float(np.mean(agg["toy_cov_sin2_68"]))
            rec["toy_cov_sin2_90"] = float(np.mean(agg["toy_cov_sin2_90"]))
            rec["toy_mean_rms_bias_dm2_e3"] = float(np.mean(agg["toy_rms_bias_dm2_e3"]))
            rec["toy_mean_rms_bias_sin2"] = float(np.mean(agg["toy_rms_bias_sin2"]))
            rec["toy_mean_winkler_2d_90_e3"] = float(np.mean(agg["toy_mean_winkler2d_90_e3"]))
        scorecard[arm] = rec

    return {
        "schema_version": "track5b2-osc-benchmark-v1",
        "config": config.to_dict(),
        "osc_true": osc_true.to_dict(),
        "model_bias_summary": {
            "base_mean_e_rec_bias_mev": float(base_bias_mev),
            "adapted_mean_e_rec_bias_mev": float(cent_bias_mev),
            "e_rec_edges": config.e_rec_edges.tolist(),
            "e_true_mid": config.e_true_mid.tolist(),
            "y_cent_fd": propagated.y_cent.tolist(),
            "y_base_fd": propagated.y_base.tolist(),
            "y_mode_b_fd": propagated.y_mode_b.tolist(),
            "sd_exp_fd": np.sqrt(np.maximum(np.diag(propagated.cov_exp_fd), 0.0)).tolist(),
            "sd_t2_only_fd": np.sqrt(np.maximum(np.diag(propagated.cov_by_arm["nd_adapted_t2_only"]), 0.0)).tolist(),
            "sd_mode_a_fd": np.sqrt(np.maximum(np.diag(propagated.cov_by_arm["mode_a_t1xt2"]), 0.0)).tolist(),
            "sd_mode_b_fd": np.sqrt(np.maximum(np.diag(propagated.cov_by_arm["mode_b_t1xt2"]), 0.0)).tolist(),
        },
        "shrinkage_telemetry": propagated.shrinkage_telemetry,
        "bundle_ess": propagated.bundle_ess,
        "transfer_diagnostics": propagated.transfer_diagnostics,
        "asimov_in_model_closure": asimov_closure,
        "worlds": worlds_out,
        "scorecard": scorecard,
    }


# ---------------------------------------------------------------------------
# 7. Synthetic Multi-Generator Event Bank & UQReleaseBundle Builder (Tests / Smoke)
# ---------------------------------------------------------------------------
SYNTHETIC_WORLD_PROFILES: Dict[str, Dict[str, float]] = {
    # Realistic nuclear-model spread in neutron energy share, binding loss, 2p2h/pion-abs, and xsec norm
    "GENIE_G18_10a": {"neutron_share": 0.18, "binding_gev": 0.032, "p2p2h_frac": 0.14, "xsec_scale": 1.00, "tilt": 0.00},
    "GENIE_G18_10b": {"neutron_share": 0.20, "binding_gev": 0.036, "p2p2h_frac": 0.16, "xsec_scale": 1.01, "tilt": 0.01},
    "GENIE_CRPA21":  {"neutron_share": 0.15, "binding_gev": 0.024, "p2p2h_frac": 0.11, "xsec_scale": 1.05, "tilt": -0.04},
    "NEUT_5.8":      {"neutron_share": 0.25, "binding_gev": 0.044, "p2p2h_frac": 0.21, "xsec_scale": 0.96, "tilt": 0.03},
    "NuWro_25.3":    {"neutron_share": 0.28, "binding_gev": 0.048, "p2p2h_frac": 0.24, "xsec_scale": 0.94, "tilt": 0.05},
    "GiBUU_2025p1":  {"neutron_share": 0.12, "binding_gev": 0.020, "p2p2h_frac": 0.09, "xsec_scale": 1.08, "tilt": -0.05},
}


def _generate_synthetic_cc_events(
    n_events: int,
    config: ExperimentOscConfig,
    profile: Mapping[str, float],
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Generate realistic synthetic CC 4-momentum events (muon + proton + neutron + optional pion) with exact kinematics."""
    phi_t = eval_experiment_flux(config.e_true_edges, config)
    e_mid = config.e_true_mid
    # Cross section rises roughly linearly with E_nu above muon threshold
    sig_t = float(profile["xsec_scale"]) * np.maximum(e_mid - 0.11, 0.02) * np.exp(float(profile["tilt"]) * (e_mid - 1.5))
    p_t = phi_t * sig_t
    p_t /= max(float(np.sum(p_t)), 1e-30)

    t_draws = rng.choice(config.n_true_bins, size=int(n_events), p=p_t)
    e_lo_b = config.e_true_edges[t_draws]
    de_b = np.diff(config.e_true_edges)[t_draws]
    e_true = e_lo_b + rng.uniform(0.0, 1.0, size=int(n_events)) * de_b

    # Split energy transfer nu = y * E_nu with realistic Bjorken-y distribution
    y_bj = np.clip(rng.beta(1.8, 3.2, size=int(n_events)), 0.06, 0.85)
    # 2p2h / pion-absorption adds extra nuclear/Delta excitation energy (unseen by 1p1h QE formula!)
    is_2p2h = rng.uniform(0.0, 1.0, size=int(n_events)) < float(profile["p2p2h_frac"])
    delta_omega_2p2h = np.where(
        is_2p2h,
        np.minimum(rng.uniform(0.08, 0.24, size=int(n_events)), 0.35 * e_true),
        0.0,
    )
    e_true_qe_apparent = np.maximum(e_true - delta_omega_2p2h - (float(profile["binding_gev"]) - 0.025), 0.16)
    e_mu = np.maximum((1.0 - y_bj) * e_true_qe_apparent, MUON_MASS_GEV + 0.08)
    p_mu = np.sqrt(np.maximum(e_mu * e_mu - MUON_MASS_GEV * MUON_MASS_GEV, 1e-8))
    # Muon angle follows apparent 1p1h kinematics of (e_true_qe_apparent, e_mu) -> realistic downward E_nu^QE bias!
    mn_eff_gen = NEUTRON_MASS_GEV - float(profile["binding_gev"])
    num_cos = (
        2.0 * e_true_qe_apparent * (e_mu - mn_eff_gen)
        + (PROTON_MASS_GEV ** 2)
        - (mn_eff_gen ** 2)
        - (MUON_MASS_GEV ** 2)
        + 2.0 * mn_eff_gen * e_mu
    )
    cos_qe = np.clip(num_cos / np.maximum(2.0 * e_true_qe_apparent * p_mu, 1e-6), -0.95, 0.999)
    cos_mu = np.clip(cos_qe + rng.normal(0.0, 0.025, size=int(n_events)), -0.95, 0.999)
    sin_mu = np.sqrt(np.maximum(1.0 - cos_mu * cos_mu, 0.0))
    phi_mu = rng.uniform(0.0, 2.0 * math.pi, size=int(n_events))

    # Hadronic energy partitioned into proton, neutron (invisible fraction!), binding loss, and optional pi+
    e_had_avail = np.maximum(e_true - e_mu - float(profile["binding_gev"]), 0.01)
    n_share = np.clip(
        float(profile["neutron_share"]) + rng.normal(0.0, 0.06, size=int(n_events)) + np.where(is_2p2h, 0.10, 0.0),
        0.02,
        0.75,
    )
    ke_n = n_share * e_had_avail
    ke_p = np.maximum((1.0 - n_share) * e_had_avail, 0.005)

    # Pack into standard (N, 3, 4) lab 4-momentum arrays: [mu-, p, n]
    p4 = np.zeros((int(n_events), 3, 4), dtype=np.float64)
    pdg = np.zeros((int(n_events), 3), dtype=np.int64)
    mask = np.ones((int(n_events), 3), dtype=bool)

    # Slot 0: mu-
    p4[:, 0, 0] = e_mu
    p4[:, 0, 1] = p_mu * sin_mu * np.cos(phi_mu)
    p4[:, 0, 2] = p_mu * sin_mu * np.sin(phi_mu)
    p4[:, 0, 3] = p_mu * cos_mu
    pdg[:, 0] = 13

    # Slot 1: proton
    e_p = PROTON_MASS_GEV + ke_p
    p_p = np.sqrt(np.maximum(e_p * e_p - PROTON_MASS_GEV * PROTON_MASS_GEV, 0.0))
    p4[:, 1, 0] = e_p
    p4[:, 1, 1] = -0.6 * p4[:, 0, 1]
    p4[:, 1, 2] = -0.6 * p4[:, 0, 2]
    p4[:, 1, 3] = np.sqrt(np.maximum(p_p * p_p - p4[:, 1, 1] ** 2 - p4[:, 1, 2] ** 2, 0.0))
    pdg[:, 1] = 2212

    # Slot 2: neutron
    e_n = NEUTRON_MASS_GEV + ke_n
    p_n = np.sqrt(np.maximum(e_n * e_n - NEUTRON_MASS_GEV * NEUTRON_MASS_GEV, 0.0))
    p4[:, 2, 0] = e_n
    p4[:, 2, 1] = -0.4 * p4[:, 0, 1]
    p4[:, 2, 2] = -0.4 * p4[:, 0, 2]
    p4[:, 2, 3] = np.sqrt(np.maximum(p_n * p_n - p4[:, 2, 1] ** 2 - p4[:, 2, 2] ** 2, 0.0))
    pdg[:, 2] = 2112

    return {
        "p4_lab": p4,
        "pdg": pdg,
        "slot_mask": mask,
        "e_true_gev": e_true,
        "sigma_by_true_bin": sig_t,
        "flux_by_true_bin": phi_t,
    }


def build_synthetic_nd_fd_benchmark_inputs(
    config: ExperimentOscConfig,
    osc_true: OscillationParams,
    *,
    n_events_per_world: int = 12000,
    n_jvp_dim: int = 16,
    n_t2_boot: int = 64,
    delta_eff: float = 0.85,
    beta2: float = DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Build a complete self-contained synthetic ND -> FD benchmark using genuine ``UQReleaseBundle``."""
    rng = np.random.default_rng(int(seed))
    world_names = list(SYNTHETIC_WORLD_PROFILES.keys())
    n_w = len(world_names)

    # Central adapted profile sits near the BMA center of the world ensemble (with slight residual vs extremes)
    cent_profile = {"neutron_share": 0.195, "binding_gev": 0.034, "p2p2h_frac": 0.155, "xsec_scale": 1.00, "tilt": 0.00}
    cent_ev = _generate_synthetic_cc_events(n_events_per_world, config, cent_profile, rng)
    cent_reco = reconstruct_event_enu(
        cent_ev["p4_lab"], cent_ev["pdg"], cent_ev["slot_mask"], cent_ev["e_true_gev"], config
    )
    cent_mig = build_migration_response(
        cent_reco.e_true_gev,
        cent_reco.e_rec_gev,
        cent_reco.selected_mask,
        config,
        flux_by_true_bin=cent_ev["flux_by_true_bin"],
        sigma_tot_by_true_bin=cent_ev["sigma_by_true_bin"],
        target_unosc_events=config.target_fd_unosc_events,
        label="central_adapted",
    )
    sf_common = cent_mig.scale_factor_to_fd

    world_migs: Dict[str, MigrationResponse] = {}
    fd_h_list: List[np.ndarray] = []
    nd_pred_list: List[np.ndarray] = []
    nd_scale = float(config.target_nd_events) / max(float(config.target_fd_unosc_events), 1.0)
    nd_cent_pred = nd_scale * np.sum(cent_mig.h_rt, axis=1)

    for wn in world_names:
        ev_w = _generate_synthetic_cc_events(n_events_per_world, config, SYNTHETIC_WORLD_PROFILES[wn], rng)
        rec_w = reconstruct_event_enu(ev_w["p4_lab"], ev_w["pdg"], ev_w["slot_mask"], ev_w["e_true_gev"], config)
        mig_w = build_migration_response(
            rec_w.e_true_gev,
            rec_w.e_rec_gev,
            rec_w.selected_mask,
            config,
            flux_by_true_bin=ev_w["flux_by_true_bin"],
            sigma_tot_by_true_bin=ev_w["sigma_by_true_bin"],
            scale_factor_to_fd=sf_common,
            label=wn,
        )
        world_migs[wn] = mig_w
        fd_h_list.append(mig_w.h_rt)
        nd_pred_list.append(nd_scale * np.sum(mig_w.h_rt, axis=1))

    fd_world_h_rt = np.stack(fd_h_list, axis=0)
    nd_world_preds = np.stack(nd_pred_list, axis=0)

    # Build orthonormal score matrix psi_80 correlated with physical observables (E_true, E_bias, E_neutron_missing)
    n_ev = int(cent_reco.e_true_gev.size)
    k_dim = int(n_jvp_dim)
    feats = np.column_stack([
        cent_reco.e_true_gev - np.mean(cent_reco.e_true_gev),
        cent_reco.e_bias_gev - np.mean(cent_reco.e_bias_gev),
        cent_reco.e_neutron_missing_gev - np.mean(cent_reco.e_neutron_missing_gev),
        (cent_reco.e_true_gev ** 2) - np.mean(cent_reco.e_true_gev ** 2),
    ])
    feats = feats / np.maximum(np.std(feats, axis=0, keepdims=True), 1e-8)
    raw_psi = np.hstack([feats, rng.standard_normal((n_ev, max(k_dim - feats.shape[1], 0)))])[:, :k_dim]
    raw_psi -= np.mean(raw_psi, axis=0, keepdims=True)
    q_psi, _ = np.linalg.qr(raw_psi)
    psi_80 = q_psi * math.sqrt(float(n_ev))
    w0 = np.full(n_ev, 1.0 / float(n_ev), dtype=np.float64)

    # Build ND unoscillated covariance, flux basis, and T2 ND->FD linear response operator
    m_nd = int(nd_cent_pred.size)
    c_stat_nd = np.diag(np.maximum(nd_cent_pred, 1.0))
    sd_det_nd = 0.018 * np.maximum(nd_cent_pred, 1.0)
    c_det_nd = np.diag(sd_det_nd ** 2)

    n_poly = max(int(config.flux_n_poly), 1)
    g_mat = np.zeros((n_poly, min(n_poly, 3)), dtype=np.float64)
    g_mat[0, 0] = float(config.flux_rel_err)
    if g_mat.shape[1] >= 2:
        g_mat[1, 1] = 0.35 * float(config.flux_rel_err)
    if g_mat.shape[1] >= 3:
        g_mat[2, 2] = 0.15 * float(config.flux_rel_err)
    flux_basis = BNBSharedFluxBasis(
        config.e_true_mid, n_poly=n_poly, loading_g=g_mat, sigma_rel_flux=float(config.flux_rel_err)
    )
    h_nd_cent = nd_scale * cent_mig.h_rt
    j_flux_nd = flux_basis.build_target_flux_jacobian(h_target=h_nd_cent)
    c_exp_nd = 0.5 * ((c_stat_nd + c_det_nd + j_flux_nd @ j_flux_nd.T) + (c_stat_nd + c_det_nd + j_flux_nd @ j_flux_nd.T).T)

    nd_target = MultiExperimentRateShapeTarget.from_experiments(
        [
            ExperimentBlockSpec(
                name="nd_unosc",
                beamline=config.name,
                y_data=nd_cent_pred,
                c_tot=c_exp_nd,
                j_flux=j_flux_nd,
                channel=config.channel,
                c_stat=c_stat_nd,
                c_flux_pot=j_flux_nd @ j_flux_nd.T,
                c_det_other=c_det_nd,
            )
        ],
        flux_corr_rho=float(config.rho_nd_fd),
    )
    nu_op_flux_nd = nd_target.woodbury.nu_op_flux

    # ND Jacobian J_nd [m_nd, k_dim] and T2 operator A_t2 = (J^T W_nd J + lam I)^{-1} J^T W_nd
    r_idx = np.clip(np.searchsorted(config.e_rec_edges, cent_reco.e_rec_gev, side="right") - 1, 0, m_nd - 1)
    in_r = cent_reco.selected_mask & (cent_reco.e_rec_gev >= config.e_rec_edges[0]) & (cent_reco.e_rec_gev < config.e_rec_edges[-1])
    num_nd = np.zeros((n_ev, m_nd), dtype=np.float64)
    iv = np.flatnonzero(in_r)
    num_nd[iv, r_idx[iv]] = 1.0
    g_nd = w0 @ num_nd
    gamma_nd = w0[:, None] * (num_nd - g_nd[None, :])
    j_nd = (nd_scale * sf_common) * (gamma_nd.T @ psi_80)  # (m_nd, k_dim)
    lam_kl = 200.0
    w_nd = nd_target.w_joint
    h_nd = 0.5 * ((j_nd.T @ w_nd @ j_nd + lam_kl * np.eye(k_dim)) + (j_nd.T @ w_nd @ j_nd + lam_kl * np.eye(k_dim)).T)
    a_t2 = np.linalg.solve(h_nd, j_nd.T @ w_nd)  # (k_dim, m_nd)
    cov_alpha_t2 = 0.5 * ((a_t2 @ c_exp_nd @ a_t2.T) + (a_t2 @ c_exp_nd @ a_t2.T).T)

    # Prior & conditional null-space T1 covariance in alpha space
    sigma_prior = np.eye(k_dim, dtype=np.float64) * 0.04
    l_nd_self = j_nd @ a_t2
    p_null = np.eye(k_dim, dtype=np.float64) - a_t2 @ j_nd
    sigma_t1 = 0.5 * ((p_null @ sigma_prior @ p_null.T) + (p_null @ sigma_prior @ p_null.T).T)
    t2_boots = _sample_multivariate_normal_spd(cov_alpha_t2, int(n_t2_boot), rng)

    # Held-in family shifts projected into alpha space
    fam_alphas = rng.normal(0.0, 0.14, size=(n_w, k_dim))
    fam_weights = np.full(n_w, 1.0 / float(n_w), dtype=np.float64)

    bundle = UQReleaseBundle(
        psi_80=psi_80,
        w0=w0,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=sigma_t1,
        sigma_alpha_bank=np.eye(k_dim, dtype=np.float64) * 1e-4,
        sigma_alpha_prior=sigma_prior,
        heldin_family_alphas=fam_alphas,
        heldin_family_weights=fam_weights,
        delta_eff=float(delta_eff),
        beta2=float(beta2),
        energy_GeV=cent_reco.e_true_gev,
        cc_mask=cent_reco.selected_mask,
        energy_edges=config.e_true_edges,
        metadata={"source": "synthetic_track5b2", "experiment": config.name},
    )

    # FD JVP Jacobian G_fd [D_fd, k_dim] -> L_t2_nd_to_fd = G_fd @ A_t2
    num_fd = _build_event_osc_indicator_matrix(cent_reco.e_true_gev, cent_reco.e_rec_gev, cent_reco.selected_mask, config, osc_true)
    _, g_fd_raw = bundle._observable_jacobian(
        w0, num_fd, np.ones_like(num_fd), eb=None, eb_valid=None, q_target=None
    )
    g_fd = sf_common * g_fd_raw
    l_t2_nd_to_fd = g_fd @ a_t2

    world_nd_residuals = {wn: (nd_world_preds[i] - nd_cent_pred) for i, wn in enumerate(world_names)}

    return {
        "bundle": bundle,
        "cent_reco": cent_reco,
        "cent_mig": cent_mig,
        "world_migs": world_migs,
        "world_names": world_names,
        "fd_world_h_rt": fd_world_h_rt,
        "nd_world_preds": nd_world_preds,
        "nd_cent_pred": nd_cent_pred,
        "world_nd_residuals": world_nd_residuals,
        "world_weights": fam_weights,
        "flux_basis": flux_basis,
        "c_exp_nd": c_exp_nd,
        "j_flux_nd": j_flux_nd,
        "nu_op_flux_nd": nu_op_flux_nd,
        "l_t2_nd_to_fd": l_t2_nd_to_fd,
        "l_t2_nd_self": l_nd_self,
        "h_rt_base": world_migs["GENIE_G18_10a"].h_rt,
    }


def build_uq_release_bundle_from_track2_artifacts(
    *,
    track2_uq_bundle_npz: str | Path,
    world_rates_npz: str | Path,
    fisher_npz: str | Path,
    config: ExperimentOscConfig,
    osc_ref: OscillationParams,
    track2_uq_summary_json: Optional[str | Path] = None,
    stage1_worlds_npz: Optional[str | Path] = None,
    event_bank_npz: Optional[str | Path] = None,
    n_synthetic_events: int = 16000,
    n_t2_boot: int = 64,
    seed: int = 20261204,
) -> Dict[str, Any]:
    """Build a genuine ``UQReleaseBundle`` + ND/FD propagation context from Track 2 / Track 4 / WS1 / Stream-A bundles.

    Works seamlessly with BOTH existing ``step_0100000_rate.pt`` (W=11, ``e_lo=0.20``) bundles
    (e.g., ``rho1_rank1_lora_track2_uq_bundle.npz``, ``t4_v2_lora_track2_uq_bundle.npz``) AND
    future WS1 (``z'_BMA``), WS4, and Stream-A (``W >= 16``, ``e_lo=0.11``) bundles!

    If ``event_bank_npz`` is provided (e.g., drawn on GPU via ``--gpu-draw-fd`` from ``M2MultichanRuntime``
    or ``ExternalCHRuntime``), uses those real generated events and migration matrices directly;
    otherwise, pairs the real Track 2/4/WS1 ``(z_cent, theta_rate_cent, cov_alpha_t2, a_t2, j_joint,
    w_local_bma, w_ske_18ch, flux_loading_g, nu_flux_hat_joint)`` and real ``world_rates_npz`` cross-section
    curves ``sigma_tot_w(E)`` with calibrated per-world event banks for instant pure-CPU replay!
    """
    rng = np.random.default_rng(int(seed))
    tb = np.load(track2_uq_bundle_npz, allow_pickle=True)
    wr = np.load(world_rates_npz, allow_pickle=True)
    fb = np.load(fisher_npz, allow_pickle=True)

    summary_meta: Dict[str, Any] = {}
    if track2_uq_summary_json is not None and Path(track2_uq_summary_json).exists():
        summary_meta = json.loads(Path(track2_uq_summary_json).read_text(encoding="utf-8"))

    # World labels & Fisher-whitened embeddings (supports arbitrary W >= 11 or Stream A W >= 16)
    world_labels = [str(x) for x in fb["labels"]] if "labels" in fb.files else [f"W{i:02d}" for i in range(len(tb["w_local_bma"]))]
    n_w = len(world_labels)
    z_worlds = np.asarray(fb["Z_worlds"], dtype=np.float64)
    z_cent = np.asarray(tb["z_cent"], dtype=np.float64).reshape(-1)
    cov_alpha_t2 = 0.5 * (np.asarray(tb["cov_alpha_t2"], dtype=np.float64) + np.asarray(tb["cov_alpha_t2"], dtype=np.float64).T)
    k_tot = int(cov_alpha_t2.shape[0])

    # Extract local BMA & SKE weights
    w_local = np.asarray(tb["w_local_bma"], dtype=np.float64).reshape(-1) if "w_local_bma" in tb.files else np.full(n_w, 1.0 / n_w)
    w_ske = np.asarray(tb["w_ske_18ch"], dtype=np.float64).reshape(-1) if "w_ske_18ch" in tb.files else np.full(n_w, 1.0 / n_w)
    if w_local.size != n_w:
        n_w = int(w_local.size)
        world_labels = world_labels[:n_w]
        z_worlds = z_worlds[:n_w]
    w_local = np.maximum(w_local, 0.0)
    w_local /= max(float(np.sum(w_local)), 1e-30)

    # Read real cross-section curves sigma_tot(E) per world from world_rates_npz and interpolate to config.e_true_mid
    e_wr_key = next((k for k in ("e_bnb_mid_gev", "e_grid_gev", "bnb_e_mid") if k in wr.files), None)
    sig_wr_key = next((k for k in ("sigma_tot_worlds_bnb_grid_1e38", "sigma_worlds_1e38") if k in wr.files), None)
    if e_wr_key is not None and sig_wr_key is not None:
        e_wr = np.asarray(wr[e_wr_key], dtype=np.float64).reshape(-1)
        sig_wr_all = np.asarray(wr[sig_wr_key], dtype=np.float64)[:n_w]
        sig_worlds_true = np.stack(
            [np.interp(config.e_true_mid, e_wr, np.maximum(sig_wr_all[i], 1e-3)) for i in range(n_w)],
            axis=0,
        )
    elif e_wr_key is not None and "log_sigma_worlds_1e38" in wr.files:
        e_wr = np.asarray(wr[e_wr_key], dtype=np.float64).reshape(-1)
        lsig_all = np.asarray(wr["log_sigma_worlds_1e38"], dtype=np.float64)[:n_w]
        sig_worlds_true = np.stack(
            [np.exp(np.interp(config.e_true_mid, e_wr, lsig_all[i])) for i in range(n_w)],
            axis=0,
        )
    else:
        sig_worlds_true = np.tile(np.maximum(config.e_true_mid - 0.11, 0.05)[None, :], (n_w, 1)) * 40.0

    # Central cross-section curve (BMA-weighted + theta_rate_cent spline shift if present)
    sig_cent_true = np.sum(w_local[:, None] * sig_worlds_true, axis=0)
    if "theta_rate_cent" in tb.files:
        th_r = np.asarray(tb["theta_rate_cent"], dtype=np.float64).reshape(-1)
        if th_r.size >= 1:
            # Apply smooth overall norm + gentle log-E slope from theta_rate_cent
            le = np.log(np.maximum(config.e_true_mid, 0.11))
            le_norm = (le - np.mean(le)) / max(float(np.std(le)), 1e-6)
            delta_r = float(th_r[0]) + (float(th_r[1]) * 0.25 * le_norm if th_r.size >= 2 else 0.0)
            sig_cent_true = sig_cent_true * np.exp(np.clip(delta_r, -0.5, 0.5))

    phi_t = eval_experiment_flux(config.e_true_edges, config)

    # Extract delta_eff & beta2 from summary JSON when available
    delta_eff = 0.0
    beta2_val = float(DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4)
    if isinstance(summary_meta.get("ood_gate"), Mapping):
        delta_eff = float(summary_meta["ood_gate"].get("delta_eff", 0.0))
    elif "delta_eff" in summary_meta:
        delta_eff = float(summary_meta["delta_eff"])
    if isinstance(summary_meta.get("holdout_report"), Mapping) and "beta2" in summary_meta["holdout_report"]:
        beta2_val = float(summary_meta["holdout_report"]["beta2"])

    # Load real GPU-drawn event bank if provided; otherwise pair real world_rates with physics-faithful event profiles
    if event_bank_npz is not None and Path(event_bank_npz).exists():
        eb = np.load(event_bank_npz, allow_pickle=True)
        e_true_cent = np.asarray(eb["cent__e_true_gev"], dtype=np.float64)
        e_rec_cent = np.asarray(eb["cent__e_rec_gev"], dtype=np.float64)
        sel_cent = np.asarray(eb["cent__selected_mask"], dtype=bool)
        w0_cent = (
            np.asarray(eb["cent__w0"], dtype=np.float64)
            if "cent__w0" in eb.files
            else np.full(e_true_cent.size, 1.0 / max(e_true_cent.size, 1), dtype=np.float64)
        )
        psi_cent = np.asarray(eb["cent__psi"], dtype=np.float64) if "cent__psi" in eb.files else None
        cent_mig = build_migration_response(
            e_true_cent,
            e_rec_cent,
            sel_cent,
            config,
            weights=w0_cent,
            flux_by_true_bin=phi_t,
            sigma_tot_by_true_bin=sig_cent_true,
            target_unosc_events=config.target_fd_unosc_events,
            label="central_adapted",
        )
        sf_common = cent_mig.scale_factor_to_fd
        world_migs: Dict[str, MigrationResponse] = {}
        fd_h_list: List[np.ndarray] = []
        used_labels: List[str] = []
        for wi, wlbl in enumerate(world_labels):
            k_et = f"w{wi:02d}__e_true_gev"
            if k_et not in eb.files:
                continue
            mig_w = build_migration_response(
                np.asarray(eb[k_et], dtype=np.float64),
                np.asarray(eb[f"w{wi:02d}__e_rec_gev"], dtype=np.float64),
                np.asarray(eb[f"w{wi:02d}__selected_mask"], dtype=bool),
                config,
                flux_by_true_bin=phi_t,
                sigma_tot_by_true_bin=sig_worlds_true[wi],
                scale_factor_to_fd=sf_common,
                label=wlbl,
            )
            world_migs[wlbl] = mig_w
            fd_h_list.append(mig_w.h_rt)
            used_labels.append(wlbl)
        event_source = f"gpu_event_bank:{Path(event_bank_npz).name}"
    else:
        psi_cent = None
        # Assign physics-faithful hadronic/2p2h profiles matching each real world label (GiBUU, NuWro, NEUT, CRPA, GENIE)
        def _profile_for_label(lbl: str, sig_ratio: float) -> Dict[str, float]:
            s = lbl.lower()
            if "gibuu" in s:
                base_p = dict(SYNTHETIC_WORLD_PROFILES["GiBUU_2025p1"])
            elif "nuwro" in s:
                base_p = dict(SYNTHETIC_WORLD_PROFILES["NuWro_25.3"])
            elif "neut" in s and "dcc" in s:
                base_p = {"neutron_share": 0.23, "binding_gev": 0.041, "p2p2h_frac": 0.19, "xsec_scale": 1.0, "tilt": 0.02}
            elif "neut" in s:
                base_p = dict(SYNTHETIC_WORLD_PROFILES["NEUT_5.8"])
            elif "crpa" in s:
                base_p = dict(SYNTHETIC_WORLD_PROFILES["GENIE_CRPA21"])
            elif "no_res" in s:
                base_p = {"neutron_share": 0.16, "binding_gev": 0.028, "p2p2h_frac": 0.12, "xsec_scale": 1.0, "tilt": -0.02}
            elif "10b" in s or "10c" in s:
                base_p = dict(SYNTHETIC_WORLD_PROFILES["GENIE_G18_10b"])
            else:
                base_p = dict(SYNTHETIC_WORLD_PROFILES["GENIE_G18_10a"])
            base_p["xsec_scale"] = float(sig_ratio)
            return base_p

        sig_ref_mean = max(float(np.sum(phi_t * sig_cent_true)), 1e-12)
        cent_prof = {
            "neutron_share": float(np.sum([w_local[i] * _profile_for_label(world_labels[i], 1.0)["neutron_share"] for i in range(n_w)])),
            "binding_gev": float(np.sum([w_local[i] * _profile_for_label(world_labels[i], 1.0)["binding_gev"] for i in range(n_w)])),
            "p2p2h_frac": float(np.sum([w_local[i] * _profile_for_label(world_labels[i], 1.0)["p2p2h_frac"] for i in range(n_w)])),
            "xsec_scale": 1.0,
            "tilt": 0.0,
        }
        ev_c = _generate_synthetic_cc_events(n_synthetic_events, config, cent_prof, rng)
        rec_c = reconstruct_event_enu(ev_c["p4_lab"], ev_c["pdg"], ev_c["slot_mask"], ev_c["e_true_gev"], config)
        e_true_cent, e_rec_cent, sel_cent = rec_c.e_true_gev, rec_c.e_rec_gev, rec_c.selected_mask
        w0_cent = np.full(e_true_cent.size, 1.0 / float(e_true_cent.size), dtype=np.float64)
        cent_mig = build_migration_response(
            e_true_cent,
            e_rec_cent,
            sel_cent,
            config,
            weights=w0_cent,
            flux_by_true_bin=phi_t,
            sigma_tot_by_true_bin=sig_cent_true,
            target_unosc_events=config.target_fd_unosc_events,
            label="central_adapted",
        )
        sf_common = cent_mig.scale_factor_to_fd

        world_migs = {}
        fd_h_list = []
        used_labels = []
        for wi, wlbl in enumerate(world_labels):
            sr = float(np.sum(phi_t * sig_worlds_true[wi])) / sig_ref_mean
            prof_w = _profile_for_label(wlbl, sr)
            ev_w = _generate_synthetic_cc_events(n_synthetic_events, config, prof_w, rng)
            rec_w = reconstruct_event_enu(ev_w["p4_lab"], ev_w["pdg"], ev_w["slot_mask"], ev_w["e_true_gev"], config)
            mig_w = build_migration_response(
                rec_w.e_true_gev,
                rec_w.e_rec_gev,
                rec_w.selected_mask,
                config,
                flux_by_true_bin=phi_t,
                sigma_tot_by_true_bin=sig_worlds_true[wi],
                scale_factor_to_fd=sf_common,
                label=wlbl,
            )
            world_migs[wlbl] = mig_w
            fd_h_list.append(mig_w.h_rt)
            used_labels.append(wlbl)
        event_source = f"track2_bundle_rate_replay:{Path(track2_uq_bundle_npz).name}"

    fd_world_h_rt = np.stack(fd_h_list, axis=0)
    n_w_used = len(used_labels)

    # Orthonormal score basis aligned to cov_alpha_t2 dimension k_tot
    n_ev = int(e_true_cent.size)
    if psi_cent is None or psi_cent.shape != (n_ev, k_tot):
        feats = np.column_stack([
            e_true_cent - np.mean(e_true_cent),
            (e_rec_cent - e_true_cent) - np.mean(e_rec_cent - e_true_cent),
            (e_true_cent ** 2) - np.mean(e_true_cent ** 2),
        ])
        feats = feats / np.maximum(np.std(feats, axis=0, keepdims=True), 1e-8)
        raw_p = np.hstack([feats, rng.standard_normal((n_ev, max(k_tot - feats.shape[1], 0)))])[:, :k_tot]
        raw_p -= np.mean(raw_p, axis=0, keepdims=True)
        q_p, _ = np.linalg.qr(raw_p)
        psi_cent = q_p * math.sqrt(float(n_ev))

    # Build real Track 2 T2 bootstrap draws from cov_alpha_t2 + Fisher-aligned prior & family alphas
    t2_boots = _sample_multivariate_normal_spd(cov_alpha_t2, int(n_t2_boot), rng)
    z_dim = min(int(z_cent.size), k_tot)
    fam_alphas = np.zeros((n_w_used, k_tot), dtype=np.float64)
    for wi in range(n_w_used):
        dz = z_worlds[wi, :z_dim] - z_cent[:z_dim]
        fam_alphas[wi, :z_dim] = dz / max(float(np.linalg.norm(dz)), 1.0) * min(float(np.linalg.norm(dz)), 0.45)

    w_used = w_local[:n_w_used]
    w_used = w_used / max(float(np.sum(w_used)), 1e-30)
    sigma_prior = np.eye(k_tot, dtype=np.float64) * 0.04
    sigma_t1 = 0.5 * sigma_prior
    sigma_bank = np.eye(k_tot, dtype=np.float64) * 1e-4

    bundle = UQReleaseBundle(
        psi_80=psi_cent,
        w0=w0_cent,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=sigma_t1,
        sigma_alpha_bank=sigma_bank,
        sigma_alpha_prior=sigma_prior,
        heldin_family_alphas=fam_alphas,
        heldin_family_weights=w_used,
        delta_eff=float(delta_eff),
        beta2=float(beta2_val),
        energy_GeV=e_true_cent,
        cc_mask=sel_cent,
        energy_edges=config.e_true_edges,
        metadata={
            "source": event_source,
            "track2_uq_bundle_npz": str(track2_uq_bundle_npz),
            "world_rates_npz": str(world_rates_npz),
            "n_worlds": n_w_used,
            "world_labels": used_labels,
            "z_cent_norm": float(np.linalg.norm(z_cent)),
            "campaign": str(tb["campaign"].item()) if "campaign" in tb.files else "unknown",
        },
    )

    # Flux loading from Track 2 bundle (preserve real MicroBooNE/beamline flux amplitude!)
    sigma_rel_f = float(config.flux_rel_err)
    if "flux_loading_g" in tb.files:
        fg = np.asarray(tb["flux_loading_g"], dtype=np.float64)
        if fg.size > 0 and float(np.linalg.norm(fg[0, :])) > 1e-4:
            sigma_rel_f = float(np.clip(np.linalg.norm(fg[0, :]), 0.02, 0.20))
    n_poly = max(int(config.flux_n_poly), 1)
    g_mat = np.zeros((n_poly, min(n_poly, 3)), dtype=np.float64)
    g_mat[0, 0] = sigma_rel_f
    if g_mat.shape[1] >= 2:
        g_mat[1, 1] = 0.35 * sigma_rel_f
    if g_mat.shape[1] >= 3:
        g_mat[2, 2] = 0.15 * sigma_rel_f
    flux_basis = BNBSharedFluxBasis(config.e_true_mid, n_poly=n_poly, loading_g=g_mat, sigma_rel_flux=sigma_rel_f)

    # Construct ND unoscillated block + real Track 2 ND->FD operator projection
    nd_scale = float(config.target_nd_events) / max(float(config.target_fd_unosc_events), 1.0)
    h_nd_cent = nd_scale * cent_mig.h_rt
    nd_cent_pred = np.sum(h_nd_cent, axis=1)
    nd_world_preds = np.stack([nd_scale * np.sum(world_migs[wl].h_rt, axis=1) for wl in used_labels], axis=0)
    m_nd = int(nd_cent_pred.size)
    c_stat_nd = np.diag(np.maximum(nd_cent_pred, 1.0))
    c_det_nd = np.diag((0.018 * np.maximum(nd_cent_pred, 1.0)) ** 2)
    j_flux_nd = flux_basis.build_target_flux_jacobian(h_target=h_nd_cent)
    c_exp_nd = 0.5 * ((c_stat_nd + c_det_nd + j_flux_nd @ j_flux_nd.T) + (c_stat_nd + c_det_nd + j_flux_nd @ j_flux_nd.T).T)
    nd_target = MultiExperimentRateShapeTarget.from_experiments(
        [
            ExperimentBlockSpec(
                name="nd_beamline",
                beamline=config.name,
                y_data=nd_cent_pred,
                c_tot=c_exp_nd,
                j_flux=j_flux_nd,
                channel=config.channel,
                c_stat=c_stat_nd,
                c_flux_pot=j_flux_nd @ j_flux_nd.T,
                c_det_other=c_det_nd,
            )
        ],
        flux_corr_rho=float(config.rho_nd_fd),
    )
    nu_op_flux_nd = nd_target.woodbury.nu_op_flux

    # Build consistent ND->FD linear T2 response operator using bundle's JVP Jacobians + cov_alpha_t2
    r_idx = np.clip(np.searchsorted(config.e_rec_edges, e_rec_cent, side="right") - 1, 0, m_nd - 1)
    in_r = sel_cent & (e_rec_cent >= config.e_rec_edges[0]) & (e_rec_cent < config.e_rec_edges[-1])
    num_nd = np.zeros((n_ev, m_nd), dtype=np.float64)
    iv = np.flatnonzero(in_r)
    num_nd[iv, r_idx[iv]] = 1.0
    g_nd = w0_cent @ num_nd
    j_nd = (nd_scale * sf_common) * ((w0_cent[:, None] * (num_nd - g_nd[None, :])).T @ psi_cent)
    w_nd = nd_target.w_joint
    h_nd = 0.5 * ((j_nd.T @ w_nd @ j_nd + 200.0 * np.eye(k_tot)) + (j_nd.T @ w_nd @ j_nd + 200.0 * np.eye(k_tot)).T)
    a_t2_nd = np.linalg.solve(h_nd, j_nd.T @ w_nd)
    l_nd_self = j_nd @ a_t2_nd
    num_fd = _build_event_osc_indicator_matrix(e_true_cent, e_rec_cent, sel_cent, config, osc_ref)
    _, g_fd_raw = bundle._observable_jacobian(w0_cent, num_fd, np.ones_like(num_fd), eb=None, eb_valid=None, q_target=None)
    l_t2_nd_to_fd = (sf_common * g_fd_raw) @ a_t2_nd

    world_nd_residuals = {wl: (nd_world_preds[i] - nd_cent_pred) for i, wl in enumerate(used_labels)}
    # Identify default base world (W00 GENIE G18_10a)
    base_label = used_labels[0]

    return {
        "bundle": bundle,
        "e_true_cent": e_true_cent,
        "e_rec_cent": e_rec_cent,
        "sel_cent": sel_cent,
        "cent_mig": cent_mig,
        "world_migs": world_migs,
        "world_names": used_labels,
        "fd_world_h_rt": fd_world_h_rt,
        "nd_world_preds": nd_world_preds,
        "nd_cent_pred": nd_cent_pred,
        "world_nd_residuals": world_nd_residuals,
        "world_weights": w_used,
        "w_ske_18ch": w_ske[:n_w_used],
        "flux_basis": flux_basis,
        "c_exp_nd": c_exp_nd,
        "j_flux_nd": j_flux_nd,
        "nu_op_flux_nd": nu_op_flux_nd,
        "l_t2_nd_to_fd": l_t2_nd_to_fd,
        "l_t2_nd_self": l_nd_self,
        "h_rt_base": world_migs[base_label].h_rt,
        "base_label": base_label,
        "event_source": event_source,
    }




# ---------------------------------------------------------------------------
# 9. Standalone CLI Entrypoint (python -m benchmarks.oscillation_nd_fd)
# ---------------------------------------------------------------------------
def _sanitize_key(name: str) -> str:
    return "".join(c if (c.isalnum() or c == "_") else "_" for c in str(name))


def _default_data_file(rel_subpath: str) -> Optional[str]:
    base = os.environ.get("NUTMEG_DATA_DIR")
    if not base:
        return None
    candidate = Path(base) / rel_subpath
    return str(candidate)


def _resolve_cli_experiment_config(exp_name: str, args: argparse.Namespace) -> ExperimentOscConfig:
    if exp_name == "dune_like":
        return make_dune_like_config(
            e_lo_support=float(args.e_lo_support),
            e_hi_support=min(float(args.e_hi_support), MODEL_E_MAX_STRICT_GEV - 1e-6),
            osc_model=str(args.osc_model),
            include_nue_appearance=bool(args.include_nue_appearance),
            target_fd_unosc_events=float(args.fd_unosc_events_dune),
            rho_nd_fd=float(args.rho_nd_fd_dune),
            neutron_vis_frac=float(args.neutron_vis_frac),
        )
    if exp_name == "t2k_like":
        return make_t2k_like_config(
            target_nucleus=str(args.t2k_target_nucleus),
            e_lo_support=float(args.e_lo_support),
            e_hi_support=min(float(args.e_hi_support_t2k), MODEL_E_MAX_STRICT_GEV - 1e-6),
            osc_model=str(args.osc_model),
            include_nue_appearance=bool(args.include_nue_appearance),
            target_fd_unosc_events=float(args.fd_unosc_events_t2k),
            rho_nd_fd=float(args.rho_nd_fd_t2k),
        )
    raise ValueError(f"Unsupported experiment {exp_name!r}; expected 'dune_like' or 't2k_like'")


def _filter_heldout_worlds(
    world_migs: Mapping[str, MigrationResponse],
    patterns: Optional[Sequence[str]],
) -> Dict[str, MigrationResponse]:
    if not patterns:
        return dict(world_migs)
    pats = [str(p).strip().lower() for p in patterns if str(p).strip()]
    matched = {k: v for k, v in world_migs.items() if any(p in k.lower() for p in pats)}
    return matched if matched else dict(world_migs)


def _save_benchmark_receipts(
    *,
    out_dir: Path,
    tag: str,
    exp_name: str,
    result: Dict[str, Any],
    propagated: FDPropagatedUQ,
    bundle: UQReleaseBundle,
    heldout_worlds: Mapping[str, MigrationResponse],
    extra_meta: Mapping[str, Any],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{tag}_{exp_name}_osc_benchmark"
    summary_path = out_dir / f"{stem}_summary.json"
    npz_path = out_dir / f"{stem}_bundle.npz"
    uq_bundle_path = out_dir / f"{tag}_{exp_name}_uq_release_bundle.npz"

    summary_clean: Dict[str, Any] = {
        "schema_version": result["schema_version"],
        "tag": tag,
        "experiment": exp_name,
        "provenance": dict(extra_meta),
        "config": result["config"],
        "osc_true": result["osc_true"],
        "model_bias_summary": result["model_bias_summary"],
        "shrinkage_telemetry": result["shrinkage_telemetry"],
        "bundle_ess": result["bundle_ess"],
        "transfer_diagnostics": result["transfer_diagnostics"],
        "asimov_in_model_closure": result["asimov_in_model_closure"],
        "scorecard": result["scorecard"],
        "worlds": {},
    }

    npz_payload: Dict[str, Any] = {
        "e_true_edges": propagated.config.e_true_edges,
        "e_rec_edges": propagated.config.e_rec_edges,
        "h_rt_cent": propagated.h_rt_cent,
        "h_rt_base": propagated.h_rt_base,
        "y_cent": propagated.y_cent,
        "y_base": propagated.y_base,
        "y_mode_b": propagated.y_mode_b,
        "cov_exp_fd": propagated.cov_exp_fd,
        "cov_t2_fd": propagated.cov_t2_fd,
        "cov_t1_raw_fd": propagated.cov_t1_raw_fd,
        "cov_t1_v25_fd": propagated.cov_t1_v25_fd,
        "cov_t1_term2_fd": propagated.cov_t1_term2_fd,
        "world_names": np.asarray(list(heldout_worlds.keys())),
    }
    for arm in ARM_NAMES:
        npz_payload[f"cov_arm__{arm}"] = propagated.cov_by_arm[arm]

    for w_name, w_rec in result["worlds"].items():
        wk = _sanitize_key(w_name)
        mig = heldout_worlds[w_name]
        npz_payload[f"world__{wk}__h_rt"] = mig.h_rt
        npz_payload[f"world__{wk}__mean_bias_vs_etrue"] = mig.mean_bias_vs_etrue
        npz_payload[f"world__{wk}__rms_bias_vs_etrue"] = mig.rms_bias_vs_etrue
        npz_payload[f"world__{wk}__y_true_fd"] = np.asarray(w_rec["y_true_fd"], dtype=np.float64)

        arms_clean: Dict[str, Any] = {}
        for arm, a_rec in w_rec["arms"].items():
            as_full = dict(a_rec["asimov"])
            if "dm2_grid" in as_full:
                npz_payload[f"grid__{wk}__{arm}__dm2"] = np.asarray(as_full.pop("dm2_grid"), dtype=np.float64)
                npz_payload[f"grid__{wk}__{arm}__sin2"] = np.asarray(as_full.pop("sin2_grid"), dtype=np.float64)
                npz_payload[f"grid__{wk}__{arm}__dchi2"] = np.asarray(as_full.pop("dchi2_grid"), dtype=np.float64)
            arm_entry: Dict[str, Any] = {"asimov": as_full}
            if "delta_cp_scan" in a_rec:
                arm_entry["delta_cp_scan"] = a_rec["delta_cp_scan"]
            if "toys" in a_rec:
                toys_full = dict(a_rec["toys"])
                npz_payload[f"toys__{wk}__{arm}__dm2_hats"] = np.asarray(toys_full.pop("dm2_hats"), dtype=np.float64)
                npz_payload[f"toys__{wk}__{arm}__sin2_hats"] = np.asarray(toys_full.pop("sin2_hats"), dtype=np.float64)
                arm_entry["toys"] = toys_full
            arms_clean[arm] = arm_entry

        summary_clean["worlds"][w_name] = {
            "migration": w_rec["migration"],
            "e_rec_bias_shift_vs_base_mev": w_rec["e_rec_bias_shift_vs_base_mev"],
            "e_rec_bias_shift_vs_adapted_mev": w_rec["e_rec_bias_shift_vs_adapted_mev"],
            "y_true_fd": w_rec["y_true_fd"],
            "arms": arms_clean,
        }

    summary_path.write_text(json.dumps(summary_clean, indent=2), encoding="utf-8")
    np.savez(npz_path, **npz_payload)
    bundle.save(uq_bundle_path)
    return {
        "summary_json": str(summary_path),
        "bundle_npz": str(npz_path),
        "uq_release_bundle_npz": str(uq_bundle_path),
    }


def run_single_experiment(exp_name: str, args: argparse.Namespace) -> Dict[str, Any]:
    """Execute one experiment (``dune_like`` or ``t2k_like``) and optionally write receipts."""
    t0 = time.monotonic()
    config = _resolve_cli_experiment_config(exp_name, args)
    osc_true = OscillationParams(
        dm2_32=float(args.dm2_32_true),
        sin2_th23=float(args.sin2_th23_true),
        delta_cp=float(args.delta_cp_true),
    )

    n_toys = min(int(args.n_toys), 8) if args.smoke else int(args.n_toys)
    n_grid_dm2 = min(int(args.n_grid_dm2), 21) if args.smoke else int(args.n_grid_dm2)
    n_grid_sin2 = min(int(args.n_grid_sin2), 19) if args.smoke else int(args.n_grid_sin2)
    n_syn_ev = min(int(args.n_events_per_world), 4000) if args.smoke else int(args.n_events_per_world)
    n_boot = min(int(args.n_t2_boot), 24) if args.smoke else int(args.n_t2_boot)
    event_bank_npz = Path(args.event_bank_npz) if args.event_bank_npz else None

    if args.uq_release_bundle:
        bundle = UQReleaseBundle.load(args.uq_release_bundle)
        if bundle.energy_GeV is None:
            raise ValueError(f"UQReleaseBundle {args.uq_release_bundle} has no energy_GeV array")
        et = np.asarray(bundle.energy_GeV, dtype=np.float64)
        sel = np.ones(et.size, dtype=bool) if bundle.cc_mask is None else np.asarray(bundle.cc_mask, dtype=bool)
        if event_bank_npz is not None and event_bank_npz.exists():
            eb = np.load(event_bank_npz, allow_pickle=True)
            er = np.asarray(eb["cent__e_rec_gev"], dtype=np.float64)
            if er.size != et.size:
                er = et * 0.94
        else:
            rng_b = np.random.default_rng(int(args.seed) + 17)
            bias_frac = -0.055 if config.reco_mode == "calorimetric" else -0.045
            res_frac = 0.08 if config.reco_mode == "calorimetric" else 0.06
            er = np.maximum(et * (1.0 + bias_frac + res_frac * rng_b.standard_normal(et.size)), 0.05)

        w_eff = np.maximum(bundle.w0, 0.0)
        w_eff /= max(float(np.sum(w_eff)), 1e-300)
        cent_mig = build_migration_response(
            et, er, sel, config, weights=w_eff, target_unosc_events=config.target_fd_unosc_events, label="central"
        )
        sf_c = cent_mig.scale_factor_to_fd
        world_migs: Dict[str, MigrationResponse] = {}
        fam_labels = bundle.metadata.get("world_labels") or [
            f"Family_{i:02d}" for i in range(len(bundle.heldin_family_alphas))
        ]
        for fi in range(len(bundle.heldin_family_alphas)):
            lbl = str(fam_labels[fi]) if fi < len(fam_labels) else f"Family_{fi:02d}"
            wf, _, _, _ = reweight_events_exp_tilt(bundle.psi_80, w_eff, bundle.heldin_family_alphas[fi])
            world_migs[lbl] = build_migration_response(
                et, er, sel, config, weights=wf, scale_factor_to_fd=sf_c, label=lbl
            )
        propagated = propagate_uq_bundle_to_fd_osc(
            bundle,
            er,
            sel,
            config,
            osc_true,
            e_true_gev=et,
            shrinkage_mode=str(args.t1_shrinkage_mode),
        )
        heldout_worlds = _filter_heldout_worlds(world_migs, args.heldout_worlds)
        result = run_heldout_world_oscillation_benchmark(
            config=config,
            osc_true=osc_true,
            propagated=propagated,
            heldout_worlds=heldout_worlds,
            n_toys_per_world=n_toys,
            n_grid_dm2=n_grid_dm2,
            n_grid_sin2=n_grid_sin2,
            seed=int(args.seed),
        )
        provenance: Dict[str, Any] = {
            "mode": "standalone_uq_release_bundle",
            "uq_release_bundle": str(args.uq_release_bundle),
            "event_bank_npz": str(event_bank_npz) if event_bank_npz else None,
            "t1_shrinkage_mode": str(args.t1_shrinkage_mode),
        }
    elif args.track2_uq_bundle and not args.synthetic:
        if not args.world_rates_npz or not args.fisher_npz:
            raise ValueError(
                "--track2-uq-bundle requires --world-rates-npz and --fisher-npz "
                "(or set $NUTMEG_DATA_DIR containing experimental/microboone_2609_40237/)"
            )
        inp = build_uq_release_bundle_from_track2_artifacts(
            track2_uq_bundle_npz=args.track2_uq_bundle,
            world_rates_npz=args.world_rates_npz,
            fisher_npz=args.fisher_npz,
            track2_uq_summary_json=args.track2_uq_summary_json,
            config=config,
            osc_ref=osc_true,
            event_bank_npz=event_bank_npz,
            n_synthetic_events=n_syn_ev,
            n_t2_boot=n_boot,
            seed=int(args.seed),
        )
        bundle = inp["bundle"]
        w_use = inp["w_ske_18ch"] if args.prior_key == "w_ske_18ch" else inp["world_weights"]
        propagated = propagate_uq_bundle_to_fd_osc(
            bundle,
            inp["e_rec_cent"],
            inp["sel_cent"],
            config,
            osc_true,
            e_true_gev=inp["e_true_cent"],
            flux_basis=inp["flux_basis"],
            h_rt_base=inp["h_rt_base"],
            fd_world_h_rt=inp["fd_world_h_rt"],
            nd_world_preds=inp["nd_world_preds"],
            nd_cent_pred=inp["nd_cent_pred"],
            world_weights=w_use,
            l_t2_nd_to_fd=inp["l_t2_nd_to_fd"],
            l_t2_nd_self=inp["l_t2_nd_self"],
            c_exp_nd=inp["c_exp_nd"],
            j_flux_nd=inp["j_flux_nd"],
            nu_op_flux_nd=inp["nu_op_flux_nd"],
            shrinkage_mode=str(args.t1_shrinkage_mode),
        )
        heldout_worlds = _filter_heldout_worlds(inp["world_migs"], args.heldout_worlds)
        result = run_heldout_world_oscillation_benchmark(
            config=config,
            osc_true=osc_true,
            propagated=propagated,
            heldout_worlds=heldout_worlds,
            world_nd_residuals=inp["world_nd_residuals"],
            c_exp_nd=inp["c_exp_nd"],
            j_flux_nd=inp["j_flux_nd"],
            nu_op_flux_nd=inp["nu_op_flux_nd"],
            l_t2_nd_to_fd=inp["l_t2_nd_to_fd"],
            l_t2_nd_self=inp["l_t2_nd_self"],
            n_toys_per_world=n_toys,
            n_grid_dm2=n_grid_dm2,
            n_grid_sin2=n_grid_sin2,
            seed=int(args.seed),
        )
        provenance = {
            "mode": "track2_bundle_replay",
            "event_source": inp["event_source"],
            "track2_uq_bundle": str(args.track2_uq_bundle),
            "world_rates_npz": str(args.world_rates_npz),
            "fisher_npz": str(args.fisher_npz),
            "prior_key": str(args.prior_key),
            "t1_shrinkage_mode": str(args.t1_shrinkage_mode),
        }
    else:
        syn = build_synthetic_nd_fd_benchmark_inputs(
            config,
            osc_true,
            n_events_per_world=n_syn_ev,
            n_t2_boot=n_boot,
            seed=int(args.seed),
        )
        bundle = syn["bundle"]
        propagated = propagate_uq_bundle_to_fd_osc(
            bundle,
            syn["cent_reco"].e_rec_gev,
            syn["cent_reco"].selected_mask,
            config,
            osc_true,
            flux_basis=syn["flux_basis"],
            h_rt_base=syn["h_rt_base"],
            fd_world_h_rt=syn["fd_world_h_rt"],
            nd_world_preds=syn["nd_world_preds"],
            nd_cent_pred=syn["nd_cent_pred"],
            world_weights=syn["world_weights"],
            l_t2_nd_to_fd=syn["l_t2_nd_to_fd"],
            l_t2_nd_self=syn["l_t2_nd_self"],
            c_exp_nd=syn["c_exp_nd"],
            j_flux_nd=syn["j_flux_nd"],
            nu_op_flux_nd=syn["nu_op_flux_nd"],
            shrinkage_mode=str(args.t1_shrinkage_mode),
        )
        heldout_worlds = _filter_heldout_worlds(syn["world_migs"], args.heldout_worlds)
        result = run_heldout_world_oscillation_benchmark(
            config=config,
            osc_true=osc_true,
            propagated=propagated,
            heldout_worlds=heldout_worlds,
            world_nd_residuals=syn["world_nd_residuals"],
            c_exp_nd=syn["c_exp_nd"],
            j_flux_nd=syn["j_flux_nd"],
            nu_op_flux_nd=syn["nu_op_flux_nd"],
            l_t2_nd_to_fd=syn["l_t2_nd_to_fd"],
            l_t2_nd_self=syn["l_t2_nd_self"],
            n_toys_per_world=n_toys,
            n_grid_dm2=n_grid_dm2,
            n_grid_sin2=n_grid_sin2,
            seed=int(args.seed),
        )
        provenance = {
            "mode": "synthetic",
            "t1_shrinkage_mode": str(args.t1_shrinkage_mode),
        }

    elapsed_s = time.monotonic() - t0
    provenance["elapsed_s"] = round(elapsed_s, 2)
    provenance["smoke"] = bool(args.smoke)
    provenance["n_toys_per_world"] = int(n_toys)

    paths: Optional[Dict[str, str]] = None
    if args.out_dir is not None:
        paths = _save_benchmark_receipts(
            out_dir=Path(args.out_dir),
            tag=str(args.tag),
            exp_name=exp_name,
            result=result,
            propagated=propagated,
            bundle=bundle,
            heldout_worlds=heldout_worlds,
            extra_meta=provenance,
        )
    return {"paths": paths, "scorecard": result["scorecard"], "elapsed_s": elapsed_s}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for JSON/NPZ receipts")
    p.add_argument("--tag", type=str, default="osc_nd_fd", help="Output filename prefix tag")
    p.add_argument(
        "--experiment",
        choices=("dune_like", "t2k_like", "both"),
        default="both",
        help="Oscillation benchmark configuration to run",
    )
    p.add_argument("--uq-release-bundle", type=str, default=None, help="Path to standalone pure-CPU UQReleaseBundle .npz")
    p.add_argument("--track2-uq-bundle", type=str, default=None, help="Path to Track 2/4/Stream-A *_track2_uq_bundle.npz")
    p.add_argument("--track2-uq-summary-json", type=str, default=None, help="Optional matching *_track2_uq_summary.json")
    p.add_argument(
        "--world-rates-npz",
        type=str,
        default=_default_data_file("experimental/microboone_2609_40237/m2_159M_step100k_world_rates.npz"),
        help="Per-world cross-section curves .npz (defaults via $NUTMEG_DATA_DIR when set)",
    )
    p.add_argument(
        "--fisher-npz",
        type=str,
        default=_default_data_file("experimental/microboone_2609_40237/zmap_fisher_159M_step100000_ema.npz"),
        help="Fisher-whitened world embeddings .npz (defaults via $NUTMEG_DATA_DIR when set)",
    )
    p.add_argument("--event-bank-npz", type=str, default=None, help="Optional cached FD event bank .npz")
    p.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic multi-generator benchmark")
    p.add_argument("--smoke", action="store_true", help="Fast smoke preset (smaller grids & toy counts)")

    p.add_argument("--osc-model", choices=("3flavor", "2flavor"), default="3flavor")
    p.add_argument("--include-nue-appearance", action="store_true", help="Include nu_e appearance & delta_CP sensitivity scan")
    p.add_argument("--dm2-32-true", type=float, default=2.45e-3)
    p.add_argument("--sin2-th23-true", type=float, default=0.545)
    p.add_argument("--delta-cp-true", type=float, default=-0.5 * math.pi)
    p.add_argument("--e-lo-support", type=float, default=0.20, help="Lower energy support (0.20 legacy or 0.11 Stream A)")
    p.add_argument("--e-hi-support", type=float, default=8.00, help="Upper energy support for DUNE-like (< 9.0 GeV)")
    p.add_argument("--e-hi-support-t2k", type=float, default=3.00, help="Upper energy support for T2K-like (< 9.0 GeV)")
    p.add_argument("--t2k-target-nucleus", choices=("CH", "O16"), default="CH")
    p.add_argument("--neutron-vis-frac", type=float, default=0.20)
    p.add_argument("--fd-unosc-events-dune", type=float, default=6000.0)
    p.add_argument("--fd-unosc-events-t2k", type=float, default=2500.0)
    p.add_argument("--rho-nd-fd-dune", type=float, default=0.92)
    p.add_argument("--rho-nd-fd-t2k", type=float, default=0.90)
    p.add_argument(
        "--t1-shrinkage-mode",
        choices=SUPPORTED_T1_SHRINKAGE_MODES,
        default=DEFAULT_T1_SHRINKAGE_MODE,
        help="T1 covariance shrinkage mode (default: rank_aware_neff)",
    )
    p.add_argument(
        "--prior-key",
        choices=("w_ske_18ch", "w_local_bma"),
        default="w_ske_18ch",
        help="World-ensemble prior weights for T1",
    )
    p.add_argument(
        "--heldout-worlds",
        nargs="*",
        default=None,
        help="Optional substring filter for evaluated held-out true generators (e.g. GiBUU NuWro CRPA NEUT)",
    )
    p.add_argument("--n-events-per-world", type=int, default=16000)
    p.add_argument("--n-t2-boot", type=int, default=64)
    p.add_argument("--n-toys", type=int, default=50)
    p.add_argument("--n-grid-dm2", type=int, default=35)
    p.add_argument("--n-grid-sin2", type=int, default=31)
    p.add_argument("--seed", type=int, default=20261204)
    return p


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    exps = ("dune_like", "t2k_like") if args.experiment == "both" else (str(args.experiment),)

    runs: Dict[str, Any] = {}
    for exp_name in exps:
        runs[exp_name] = run_single_experiment(exp_name, args)

    manifest: Dict[str, Any] = {
        "schema_version": "benchmarks-osc-nd-fd-v1",
        "tag": str(args.tag),
        "out_dir": (str(args.out_dir) if args.out_dir is not None else None),
        "experiments": list(exps),
        "runs": runs,
    }
    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        man_path = out_dir / f"{args.tag}_osc_benchmark_manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest["manifest_json"] = str(man_path)
    return manifest


if __name__ == "__main__":
    main()

__all__ = [
    "ARM_DISPLAY_LABELS",
    "ARM_NAMES",
    "CHI2_1D_68",
    "CHI2_1D_90",
    "CHI2_2D_68",
    "CHI2_2D_90",
    "MATTER_POTENTIAL_CONST",
    "MODEL_E_MAX_STRICT_GEV",
    "OSC_PHASE_CONST",
    "SYNTHETIC_WORLD_PROFILES",
    "EventRecoResult",
    "ExperimentOscConfig",
    "FDPropagatedUQ",
    "MigrationResponse",
    "OscillationFitResult",
    "OscillationParams",
    "build_arg_parser",
    "build_fd_experimental_covariance",
    "build_migration_response",
    "build_oscillated_energy_density",
    "build_synthetic_nd_fd_benchmark_inputs",
    "build_uq_release_bundle_from_track2_artifacts",
    "eval_experiment_flux",
    "eval_osc_probabilities",
    "extract_oscillation_params",
    "main",
    "make_dune_like_config",
    "make_t2k_like_config",
    "osc_prob_2flavor_and_grad",
    "osc_prob_2flavor_numu_survival",
    "osc_prob_3flavor_matrix",
    "pmns_matrix",
    "predict_fd_spectrum",
    "propagate_uq_bundle_to_fd_osc",
    "reconstruct_event_enu",
    "run_heldout_world_oscillation_benchmark",
    "run_single_experiment",
    "scan_delta_cp_sensitivity",
    "winkler_score_1d",
    "winkler_score_2d_contour",
]
