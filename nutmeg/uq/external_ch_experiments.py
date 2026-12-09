"""External Hydrocarbon (CH) Experiment Evaluators & Cross-Experiment UQ Engine.

Provides vectorized NumPy/SciPy evaluators for zero-retraining out-of-the-box evaluation of
MicroBooNE-tuned ``m2_multichan`` models on independent-beamline (``rho = 0``) CH datasets:

  1. **T2K ND280 numu CC0pi + >=1p STV on CH (Phys. Rev. D 98, 032003 / 2018):**
     - Observables: ``dpt`` (8 bins, GeV/c), ``dat`` (8 bins, rad), ``dphit`` (8 bins, rad)
       in both unregularized (``_noreg.root``, recommended for quantitative chi2/UQ) and
       regularized (``.root``) variants.
     - Flux: Official T2K 2016 ND280 ``+250 kA`` FHC numu flux (``t2kflux_2016_plus250kA.root``).
     - Signal cuts (Table I of PRD 98, 032003; NUISANCE ``isT2K_CC0pi_STV``):
       1 mu- (PDG=13), 0 other leptons, 0 final-state mesons, >=1 final-state proton;
       ``p_mu > 0.25 GeV/c``, ``cos(theta_mu) > -0.6``; overall highest-momentum proton
       satisfies ``0.45 < p_p < 1.0 GeV/c`` and ``cos(theta_p) > 0.4``.

  2. **MINERvA LE numu CC0pi + >=1p STV on CH (PRL 121, 022504 / PRD 101, 092001):**
     - Observables: ``dpt`` (24 bins, GeV/c), ``dalphat`` (12 bins, deg), ``dphit`` (23 bins, deg),
       ``pn`` (24 bins, GeV/c), plus ``dpTx`` (32 bins) & ``dpTy`` (33 bins) from the official
       updated PRD 101, 092001 ROOT release (and optional PRL 121 original text release).
     - Flux: Official MINERvA LE FHC NuMI numu flux (PRD 94, 092005, ``numuFHC_PRD94_092005.txt``).
     - Signal cuts (PRL 121 Eqs. 10-11; PRD 101 Eqs. 20-21; NUISANCE ``isCC0piNp_MINERvA_STV``):
       1 mu- (PDG=13), 0 other leptons, 0 final-state mesons, >=1 final-state proton passing
       ``0.45 < p_p < 1.2 GeV/c`` and ``theta_p < 70 deg`` (using the highest-momentum proton
       inside that window), and ``1.5 < p_mu < 10.0 GeV/c``, ``theta_mu < 20 deg``.

  3. **CH Target Composition & Units:**
     - Both releases report cross sections **per target nucleon** on hydrocarbon (``CH = C12 + H1``,
       13 nucleons per unit).
     - For ``nu_mu CC0pi``, charge conservation forbids ``nu_mu + p -> mu- + p`` with 0 mesons,
       so signal originates on ``nu14_C12`` scaled by ``1 / 13`` from ``10^{-38} cm^2 / C12`` to
       ``10^{-38} cm^2 / nucleon`` (with an explicit ``verify_nu14_p_cc0pi_null_signal`` hook).

  4. **Cross-Experiment Mode A (``rho = 0``) ``T1 x T2`` & Dataset-Tension Engine:**
     - Scale-free ``Corr(C)`` SPD rank projection, exact shared-event Kish ``C_bank``, pure-physics
       ``W_phys``, carried ``Ar40`` B-spline interpolation onto target flux grids, Mode A standalone
       (``rho = 0``) predictive covariance & canonical/marginal coverage, and exact shift-invariant
       dataset-tension diagnostic (``compute_dataset_tension_diagnostic`` from ``joint_rate_shape.py``).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nutmeg.uq.joint_rate_shape import (
    DatasetTensionResult,
    ExperimentBlockSpec,
    MultiExperimentRateShapeTarget,
    compute_dataset_tension_diagnostic,
    inflate_t1_cov_for_tension,
)
from nutmeg.uq.microboone_2609_40237 import is_meson_pdg_array
from nutmeg.uq.rate_flux import (
    BLogSplineRateModel,
    _build_equilibrated_whitener,
    compute_same_beamline_transfer_cov,
)
from nutmeg.uq.t1_bounds import (
    DEFAULT_T1_SHRINKAGE_MODE,
    DEFAULT_T1XT2_V25_MIN_DELTA_CAL,
    calibrate_term2_logfo,
    compute_invariant_v25_t1_cov,
)

# ---------------------------------------------------------------------------
# Physical Constants & Canonical Target Composition
# ---------------------------------------------------------------------------
C12_MASS_GEV: float = 11.1748628616333  # Matches m2_multichan/channels.py TARGET_INFO[CARBON].mass
PROTON_MASS_GEV: float = 0.93827208816
NEUTRON_MASS_GEV: float = 0.93956542052
MUON_PDG: int = 13
PROTON_PDG: int = 2212

# Exact NUISANCE MINERvAUtils::Get_pn_reco_C_MINERvAPS constants (arXiv:1805.05486 / PhysRevC.95.065501)
MINERVA_C12_MA_GEV: float = 6.0 * NEUTRON_MASS_GEV + 6.0 * PROTON_MASS_GEV - 0.09216
MINERVA_C12_EXCITATION_B_GEV: float = 0.02713
MINERVA_C12_MAPRIME_GEV: float = MINERVA_C12_MA_GEV - NEUTRON_MASS_GEV + MINERVA_C12_EXCITATION_B_GEV

CH_NUCLEONS_PER_UNIT: float = 13.0   # 12 (C12) + 1 (H1)
C12_NUCLEONS_PER_UNIT: float = 12.0
CH_PER_NUCLEON_FROM_C12: float = 1.0 / CH_NUCLEONS_PER_UNIT
C12_PER_NUCLEON_FROM_C12: float = 1.0 / C12_NUCLEONS_PER_UNIT

MODEL_E_MIN_GEV: float = 0.2
MODEL_E_MAX_GEV: float = 9.0  # Strictly excludes 9-10 GeV per repository energy-support contract

T2K_STV_OBSERVABLES: Tuple[str, ...] = ("dpt", "dat", "dphit")
MINERVA_STV_HEADLINE_OBSERVABLES: Tuple[str, ...] = ("dpt", "dalphat", "dphit", "pn")
MINERVA_STV_OBSERVABLES: Tuple[str, ...] = ("dpt", "dalphat", "dphit", "pn", "dpTx", "dpTy")

# Published generator reference chi2 values from PRD 98, 032003 (T2K) and PRD 101, 092001 (MINERvA)
T2K_PUBLISHED_GENERATOR_CHI2: Dict[str, Dict[str, float]] = {
    "dpt": {
        "ndof": 8,
        "NEUT_5.3.2.2_SF_2p2h": 30.3,
        "NEUT_5.3.2.2_SF_no2p2h": 91.5,
        "NEUT_5.3.2.2_SF_noFSI": 111.6,
        "NEUT_5.4.0_LFG_2p2h": 20.8,
        "NuWro_11q_SF_2p2h": 18.0,
        "NuWro_11q_LFG_RPA_2p2h": 43.6,
        "NuWro_11q_RFG_RPA_2p2h": 57.5,
        "GiBUU_2016_2p2h": 33.7,
    },
    "dat": {
        "ndof": 8,
        "NEUT_5.3.2.2_SF_2p2h": 23.0,
        "NEUT_5.3.2.2_SF_no2p2h": 19.5,
        "NEUT_5.3.2.2_SF_noFSI": 48.2,
        "NuWro_11q_SF_2p2h": 16.6,
    },
    "dphit": {
        "ndof": 8,
        "NEUT_5.3.2.2_SF_2p2h": 17.0,
        "NEUT_5.3.2.2_SF_no2p2h": 61.0,
        "NEUT_5.3.2.2_SF_noFSI": 81.4,
        "NuWro_11q_SF_2p2h": 9.7,
    },
}

MINERVA_PUBLISHED_GENERATOR_CHI2: Dict[str, Dict[str, float]] = {
    "dpt": {"ndof": 24, "MnvGENIE_v1_0_1": 30.0},
    "dalphat": {"ndof": 12, "MnvGENIE_v1_0_1": 26.4},
    "dphit": {"ndof": 23, "MnvGENIE_v1_0_1": 77.1},
    "pn": {"ndof": 24, "MnvGENIE_v1_0_1": 96.8},
    "dpTx": {
        "ndof_window": 28,
        "GENIE_Nominal": 69.5,
        "MnvGENIE_v1_0_1": 67.2,
        "NuWro_LFG": 132.0,
        "NuWro_SF": 63.0,
        "NEUT_5.40_LFG": 75.9,
        "NEUT_5.40_SF": 54.0,
        "GiBUU": 45.0,
    },
    "dpTy": {
        "ndof_window": 28,
        "GENIE_Nominal": 69.5,
        "MnvGENIE_v1_0_1": 72.5,
        "NuWro_LFG": 131.0,
        "NuWro_SF": 60.0,
        "NEUT_5.40_LFG": 75.9,
        "NEUT_5.40_SF": 54.3,
        "GiBUU": 45.0,
    },
}


# ---------------------------------------------------------------------------
# Scale-Free Corr(C) SPD Projection & Whitened Scoring Primitives
# ---------------------------------------------------------------------------
def apply_unfold_corr_floor(
    cov: np.ndarray,
    eta_unfold: float = 0.02,
) -> np.ndarray:
    """Apply a soft spectral floor to an unfolded covariance matrix's correlation matrix.

    Forms ``corr_reg = (1 - eta_unfold) * corr + eta_unfold * I`` and rescales by
    ``np.outer(sd, sd)`` so diagonal variances remain unchanged while ill-conditioned
    unfolding correlation eigenvectors are bounded below by ``eta_unfold``. Returns an
    exact copy when ``eta_unfold <= 0.0``.
    """
    c = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or c.shape[0] == 0:
        raise ValueError(f"cov must be a non-empty square 2-D matrix, got shape {c.shape}")
    eta = float(eta_unfold)
    if not math.isfinite(eta) or eta > 1.0:
        raise ValueError(f"eta_unfold must be finite and <= 1.0, got {eta_unfold!r}")
    if eta <= 0.0:
        return c.copy()
    diag = np.maximum(np.diag(c), 0.0)
    sd = np.sqrt(diag)
    inv_sd = np.where(sd > 0.0, 1.0 / np.maximum(sd, 1e-300), 0.0)
    corr = (c * inv_sd[:, None]) * inv_sd[None, :]
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, np.where(sd > 0.0, 1.0, 0.0))
    corr_reg = (1.0 - eta) * corr + eta * np.eye(c.shape[0], dtype=np.float64)
    c_reg = corr_reg * np.outer(sd, sd)
    return 0.5 * (c_reg + c_reg.T)


def corr_spd_projection(
    cov: np.ndarray,
    *,
    corr_eig_tol: float = 1e-11,
) -> Dict[str, Any]:
    """Scale-free correlation-matrix rank filtering + manifestly-SPD QR projection.

    Filters modes using eigenvalues of ``Corr(C)`` (invariant to diagonal rescaling),
    retains all modes with ``lambda_corr > corr_eig_tol * max(lambda_corr)``, and builds
    orthonormal ``Q_proj`` via QR on ``diag(sd) @ V_+`` so ``C_proj = Q_proj^T C Q_proj``
    is guaranteed symmetric strictly SPD.
    """
    c = 0.5 * (np.asarray(cov, dtype=np.float64) + np.asarray(cov, dtype=np.float64).T)
    m = int(c.shape[0])
    if c.ndim != 2 or c.shape != (m, m) or m == 0:
        raise ValueError(f"cov must be a non-empty square 2-D matrix, got shape {c.shape}")

    diag = np.diag(c)
    if np.any(diag <= 0.0):
        raise ValueError(f"Covariance matrix has non-positive diagonal entries: min={float(np.min(diag)):.3e}")
    sd = np.sqrt(diag)
    corr = c / np.outer(sd, sd)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    ev_corr, vec_corr = np.linalg.eigh(corr)
    ev_max = float(np.max(ev_corr))
    thresh = max(float(corr_eig_tol) * ev_max, 0.0)
    keep = ev_corr > thresh
    n_keep = int(np.sum(keep))
    n_drop = int(m - n_keep)
    n_neg = int(np.sum(ev_corr < 0.0))
    if n_keep == 0:
        raise ValueError(f"All {m} correlation eigenvalues fell below tol={corr_eig_tol}")

    if n_keep == m:
        q_proj = np.eye(m, dtype=np.float64)
        c_proj = c.copy()
    else:
        ev_k = ev_corr[keep]
        v_k = vec_corr[:, keep]
        # Manifestly-SPD factor: C_pos = F F^T where F = diag(sd) @ V_+ @ diag(sqrt(ev_+))
        f_pos = (sd[:, None] * v_k) * np.sqrt(ev_k)[None, :]
        q_proj, r_tri = np.linalg.qr(f_pos, mode="reduced")
        # Canonical sign fix on columns of q_proj
        for col in range(n_keep):
            idx_m = int(np.argmax(np.abs(q_proj[:, col])))
            if q_proj[idx_m, col] < 0.0:
                q_proj[:, col] = -q_proj[:, col]
                r_tri[col, :] = -r_tri[col, :]
        c_proj = r_tri @ r_tri.T
        c_proj = 0.5 * (c_proj + c_proj.T)

    ev_proj = np.linalg.eigvalsh(c_proj)
    min_eig_proj = float(ev_proj[0])
    max_eig_proj = float(ev_proj[-1])
    if min_eig_proj <= 0.0:
        raise RuntimeError(f"Projected covariance lost strict SPD: min_eig={min_eig_proj:.3e}")

    return {
        "q_proj": q_proj,
        "c_proj": c_proj,
        "corr": corr,
        "corr_eigvals": ev_corr,
        "ndof": n_keep,
        "n_null_dropped": n_drop,
        "n_neg_corr_eigs": n_neg,
        "min_kept_corr_eig_rel": float(np.min(ev_corr[keep]) / max(ev_max, 1e-30)),
        "min_eig_c_proj": min_eig_proj,
        "cond_c_proj": float(max_eig_proj / max(min_eig_proj, 1e-300)),
    }


def whitened_quad_nll_and_coverage(
    residual: np.ndarray,
    c_exp: np.ndarray,
    c_add: Optional[np.ndarray] = None,
    *,
    residual_phys: Optional[np.ndarray] = None,
    sd_pred_phys: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact GL(d)-invariant equilibrated Cholesky chi2, Gaussian NLL, canonical & marginal coverage."""
    rv = np.asarray(residual, dtype=np.float64).reshape(-1)
    d = int(rv.size)
    ce = 0.5 * (np.asarray(c_exp, dtype=np.float64) + np.asarray(c_exp, dtype=np.float64).T)
    wv_e, _, wm_e, logdet_e = _build_equilibrated_whitener(ce)
    r_w = wv_e(rv)

    if c_add is None:
        chi2_val = float(np.sum(r_w * r_w))
        logdet_val = logdet_e
        z_canon = np.abs(r_w)
        c_tot = ce
    else:
        ca = 0.5 * (np.asarray(c_add, dtype=np.float64) + np.asarray(c_add, dtype=np.float64).T)
        m_w = wm_e(ca)
        s_w = np.eye(d, dtype=np.float64) + 0.5 * (m_w + m_w.T)
        lam, u_w = np.linalg.eigh(s_w)
        lam = np.maximum(lam, 1e-12)
        proj = u_w.T @ r_w
        chi2_val = float(np.sum((proj * proj) / lam))
        logdet_val = logdet_e + float(np.sum(np.log(lam)))
        z_canon = np.abs(proj) / np.sqrt(lam)
        c_tot = 0.5 * ((ce + ca) + (ce + ca).T)

    nll_val = 0.5 * (chi2_val + logdet_val + float(d) * math.log(2.0 * math.pi))

    if residual_phys is not None and sd_pred_phys is not None:
        rp = np.asarray(residual_phys, dtype=np.float64).reshape(-1)
        sp = np.asarray(sd_pred_phys, dtype=np.float64).reshape(-1)
        z_marg = np.abs(rp) / np.maximum(sp, 1e-30)
    else:
        sd_tot = np.sqrt(np.maximum(np.diag(c_tot), 1e-30))
        z_marg = np.abs(rv) / sd_tot

    return {
        "ndof": d,
        "chi2": chi2_val,
        "chi2_per_ndof": chi2_val / float(max(d, 1)),
        "logdet": logdet_val,
        "nll": nll_val,
        "z_canon": z_canon,
        "z_marginal": z_marg,
        "cov68_canon": float(np.mean(z_canon <= 1.0)),
        "cov90_canon": float(np.mean(z_canon <= 1.64485)),
        "cov68_marginal": float(np.mean(z_marg <= 1.0)),
        "cov90_marginal": float(np.mean(z_marg <= 1.64485)),
    }


def compute_shared_event_kish_cov(
    indicator: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    chunk_size: int = 32768,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact shared-event Kish ratio-estimator covariance for bin indicators ``(N, M)``.

    Computes:
        r_hat = sum_n w_tilde_n I_n
        Cov_Kish(r_hat) = sum_n w_tilde_n^2 (I_n - r_hat)(I_n - r_hat)^T
    where ``w_tilde_n = w_n / sum_m w_m`` (uniform ``1/N`` when ``weights is None``).
    Matches brute-force evaluation to ``< 1e-13`` relative Frobenius error.
    """
    ind = np.asarray(indicator, dtype=np.float64)
    if ind.ndim != 2:
        raise ValueError(f"Expected 2-D indicator array (N, M), got shape {ind.shape}")
    n_ev, m_bins = int(ind.shape[0]), int(ind.shape[1])
    if n_ev == 0:
        return np.zeros(m_bins, dtype=np.float64), np.zeros((m_bins, m_bins), dtype=np.float64), 0.0

    if weights is None:
        w = np.ones(n_ev, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape != (n_ev,):
            raise ValueError(f"weights shape {w.shape} != ({n_ev},)")
        w = np.where(w > 0.0, w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("weights must have positive total sum")
    w_tilde = w / w_sum
    w2_tilde = w_tilde * w_tilde
    w2_sum = float(np.sum(w2_tilde))
    ess = float(1.0 / max(w2_sum, 1e-300))

    r_hat = np.zeros(m_bins, dtype=np.float64)
    w2_mean = np.zeros(m_bins, dtype=np.float64)
    gram = np.zeros((m_bins, m_bins), dtype=np.float64)

    cs = max(int(chunk_size), 1)
    for lo in range(0, n_ev, cs):
        hi = min(lo + cs, n_ev)
        z_c = ind[lo:hi]
        wt_c = w_tilde[lo:hi]
        w2_c = w2_tilde[lo:hi]
        r_hat += wt_c @ z_c
        w2_mean += w2_c @ z_c
        gram += (z_c.T * w2_c[None, :]) @ z_c

    cov = gram - np.outer(w2_mean, r_hat) - np.outer(r_hat, w2_mean) + w2_sum * np.outer(r_hat, r_hat)
    cov = 0.5 * (cov + cov.T)
    return r_hat, cov, ess


def compute_shared_event_kish_cov_from_bin_ids(
    bin_ids: np.ndarray,
    n_bins: int,
    *,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact O(N) 1-hot Kish ratio-estimator covariance from ``bin_ids`` (zero dense ``(N, M)`` matrix)."""
    b = np.asarray(bin_ids, dtype=np.int64).reshape(-1)
    n_ev = int(b.shape[0])
    m_bins = int(n_bins)
    if n_ev == 0:
        return np.zeros(m_bins, dtype=np.float64), np.zeros((m_bins, m_bins), dtype=np.float64), 0.0

    if weights is None:
        w = np.ones(n_ev, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape != (n_ev,):
            raise ValueError(f"weights shape {w.shape} != ({n_ev},)")
        w = np.where(w > 0.0, w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("weights must have positive total sum")
    w_tilde = w / w_sum
    w2_tilde = w_tilde * w_tilde
    w2_sum = float(np.sum(w2_tilde))
    ess = float(1.0 / max(w2_sum, 1e-300))

    valid = (b >= 0) & (b < m_bins)
    if np.any(valid):
        b_v = b[valid]
        r_hat = np.bincount(b_v, weights=w_tilde[valid], minlength=m_bins).astype(np.float64, copy=False)
        w2_mean = np.bincount(b_v, weights=w2_tilde[valid], minlength=m_bins).astype(np.float64, copy=False)
    else:
        r_hat = np.zeros(m_bins, dtype=np.float64)
        w2_mean = np.zeros(m_bins, dtype=np.float64)

    cov = np.diag(w2_mean) - np.outer(w2_mean, r_hat) - np.outer(r_hat, w2_mean) + w2_sum * np.outer(r_hat, r_hat)
    cov = 0.5 * (cov + cov.T)
    return r_hat, cov, ess


# ---------------------------------------------------------------------------
# Flux Spectrum Loader (with [0.2, 9.0) GeV Model Support & Truncation Audit)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExternalFluxSpectrum:
    """Binned neutrino flux restricted to ``[e_min_support, e_max_support)`` with full-flux audit."""

    name: str
    beamline: str
    e_lo_full: np.ndarray
    e_hi_full: np.ndarray
    phi_bin_full: np.ndarray
    phi_total_full: float
    e_min_support: float
    e_max_support: float
    e_lo: np.ndarray
    e_hi: np.ndarray
    e_mid: np.ndarray
    de: np.ndarray
    phi_bin: np.ndarray
    phi_over_phi_tot: np.ndarray
    phi_over_phi_support: np.ndarray
    phi_frac_lt_support: float
    phi_frac_in_support: float
    phi_frac_ge_support: float
    phi_frac_90_100: float
    mean_e_full_gev: float
    mean_e_support_gev: float
    source_file: str

    @classmethod
    def from_binned_flux(
        cls,
        *,
        name: str,
        beamline: str,
        e_lo_full: np.ndarray,
        e_hi_full: np.ndarray,
        phi_bin_full: np.ndarray,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        subdivide_gev: Optional[float] = None,
        source_file: str = "",
    ) -> "ExternalFluxSpectrum":
        lo_f = np.asarray(e_lo_full, dtype=np.float64).reshape(-1)
        hi_f = np.asarray(e_hi_full, dtype=np.float64).reshape(-1)
        phi_f = np.asarray(phi_bin_full, dtype=np.float64).reshape(-1)
        if not (lo_f.size == hi_f.size == phi_f.size and lo_f.size > 0):
            raise ValueError("Flux arrays must be non-empty and equal length")
        w_f = hi_f - lo_f
        if np.any(w_f <= 0.0):
            raise ValueError("Flux bin widths must be strictly positive")
        if np.any(phi_f < 0.0):
            raise ValueError("Flux bin contents must be non-negative")
        phi_tot = float(np.sum(phi_f))
        if phi_tot <= 0.0:
            raise ValueError("Total integrated flux must be strictly positive")

        emin = float(e_min_support)
        emax = float(e_max_support)
        if not (0.0 <= emin < emax):
            raise ValueError(f"Invalid support [{emin}, {emax})")

        # Exact piecewise-constant overlap fractions for truncation audit
        ov_lt = np.maximum(0.0, np.minimum(hi_f, emin) - np.maximum(lo_f, 0.0)) / w_f
        ov_in = np.maximum(0.0, np.minimum(hi_f, emax) - np.maximum(lo_f, emin)) / w_f
        ov_ge = np.maximum(0.0, hi_f - np.maximum(lo_f, emax)) / w_f
        ov_90_100 = np.maximum(0.0, np.minimum(hi_f, 10.0) - np.maximum(lo_f, 9.0)) / w_f

        frac_lt = float(np.sum(phi_f * ov_lt) / phi_tot)
        frac_in = float(np.sum(phi_f * ov_in) / phi_tot)
        frac_ge = float(np.sum(phi_f * ov_ge) / phi_tot)
        frac_90_100 = float(np.sum(phi_f * ov_90_100) / phi_tot)

        mid_f = 0.5 * (lo_f + hi_f)
        mean_e_full = float(np.sum(phi_f * mid_f) / phi_tot)

        # Build exact clipped bins strictly inside [emin, emax) with optional smooth sub-binning
        lo_s_list: List[float] = []
        hi_s_list: List[float] = []
        phi_s_list: List[float] = []
        for a, b, val in zip(lo_f, hi_f, phi_f):
            ca = max(float(a), emin)
            cb = min(float(b), emax)
            if cb <= ca + 1e-12 or val <= 0.0:
                continue
            density = float(val) / float(b - a)
            if subdivide_gev is not None and subdivide_gev > 0.0 and (cb - ca) > float(subdivide_gev) * 1.05:
                n_sub = max(int(round((cb - ca) / float(subdivide_gev))), 1)
                sub_edges = np.linspace(ca, cb, n_sub + 1, dtype=np.float64)
                for sa, sb in zip(sub_edges[:-1], sub_edges[1:]):
                    lo_s_list.append(float(sa))
                    hi_s_list.append(float(sb))
                    phi_s_list.append(density * float(sb - sa))
            else:
                lo_s_list.append(ca)
                hi_s_list.append(cb)
                phi_s_list.append(density * (cb - ca))

        lo_s = np.asarray(lo_s_list, dtype=np.float64)
        hi_s = np.asarray(hi_s_list, dtype=np.float64)
        phi_s = np.asarray(phi_s_list, dtype=np.float64)
        if lo_s.size == 0 or float(np.sum(phi_s)) <= 0.0:
            raise ValueError(f"Zero flux inside support [{emin}, {emax}) GeV for {name!r}")
        mid_s = 0.5 * (lo_s + hi_s)
        de_s = hi_s - lo_s
        phi_sup_sum = float(np.sum(phi_s))
        mean_e_sup = float(np.sum(phi_s * mid_s) / phi_sup_sum)

        return cls(
            name=name,
            beamline=beamline,
            e_lo_full=lo_f,
            e_hi_full=hi_f,
            phi_bin_full=phi_f,
            phi_total_full=phi_tot,
            e_min_support=emin,
            e_max_support=emax,
            e_lo=lo_s,
            e_hi=hi_s,
            e_mid=mid_s,
            de=de_s,
            phi_bin=phi_s,
            phi_over_phi_tot=phi_s / phi_tot,
            phi_over_phi_support=phi_s / phi_sup_sum,
            phi_frac_lt_support=frac_lt,
            phi_frac_in_support=frac_in,
            phi_frac_ge_support=frac_ge,
            phi_frac_90_100=frac_90_100,
            mean_e_full_gev=mean_e_full,
            mean_e_support_gev=mean_e_sup,
            source_file=str(source_file),
        )

    @classmethod
    def load_t2k_2016(
        cls,
        data_dir: str | Path,
        *,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
    ) -> "ExternalFluxSpectrum":
        """Load official T2K 2016 ND280 +250kA FHC numu flux (``enu_nd280_numu``).

        Raw TH1D stores flux density per 50 MeV (``/cm^2/1e21POT/50MeV``), so each bin's
        integrated flux is ``val * (dE_GeV / 0.05)`` (identical to ``val`` on 0..10 GeV where
        ``dE = 0.05`` GeV, and ``20 * val`` on 10..30 GeV where ``dE = 1.0`` GeV).
        """
        import uproot

        root_path = Path(data_dir) / "t2kflux_2016_plus250kA.root"
        if not root_path.exists():
            raise FileNotFoundError(f"T2K 2016 flux ROOT file not found: {root_path}")
        with uproot.open(root_path) as f:
            h = f["enu_nd280_numu"]
            vals_per_50mev = np.asarray(h.values(flow=False), dtype=np.float64)
            edges = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
        e_lo_f = edges[:-1]
        e_hi_f = edges[1:]
        phi_bin_f = vals_per_50mev * ((e_hi_f - e_lo_f) / 0.05)
        return cls.from_binned_flux(
            name="t2k_nd280_2016_fhc_numu",
            beamline="t2k_nd280_fhc",
            e_lo_full=e_lo_f,
            e_hi_full=e_hi_f,
            phi_bin_full=phi_bin_f,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=None,
            source_file=str(root_path),
        )

    @classmethod
    def load_minerva_le_2016(
        cls,
        data_dir: str | Path,
        *,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        subdivide_gev: Optional[float] = 0.1,
    ) -> "ExternalFluxSpectrum":
        """Load official MINERvA LE FHC NuMI numu flux (PRD 94, 092005, ``numuFHC_PRD94_092005.txt``).

        First row stores flux in ``nu_mu / m^2 / POT`` across 200 uniform 0.5-GeV bins on
        ``[0, 100] GeV``; converts to ``/cm^2/POT`` via ``1e-4`` and subdivides inside
        ``[0.2, 9.0) GeV`` (default ``0.1 GeV``) preserving exact bin integrals.
        """
        txt_path = Path(data_dir) / "numuFHC_PRD94_092005.txt"
        if not txt_path.exists():
            raise FileNotFoundError(f"MINERvA LE flux file not found: {txt_path}")
        first_line = ""
        with txt_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    first_line = line
                    break
        phi_m2 = np.fromstring(first_line, sep=" ", dtype=np.float64)
        if phi_m2.size != 200:
            raise ValueError(f"Expected 200 0.5-GeV bins in {txt_path}, got {phi_m2.size}")
        edges = np.linspace(0.0, 100.0, phi_m2.size + 1, dtype=np.float64)
        phi_cm2 = phi_m2 * 1.0e-4
        return cls.from_binned_flux(
            name="minerva_le_2016_fhc_numu",
            beamline="numi_le_fhc",
            e_lo_full=edges[:-1],
            e_hi_full=edges[1:],
            phi_bin_full=phi_cm2,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=subdivide_gev,
            source_file=str(txt_path),
        )

    def to_truncation_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "beamline": self.beamline,
            "e_min_support_GeV": float(self.e_min_support),
            "e_max_support_GeV": float(self.e_max_support),
            "n_bins_full": int(self.phi_bin_full.size),
            "n_bins_support": int(self.phi_bin.size),
            "phi_total_full": float(self.phi_total_full),
            "phi_frac_lt_support": float(self.phi_frac_lt_support),
            "phi_frac_in_support": float(self.phi_frac_in_support),
            "phi_frac_ge_support": float(self.phi_frac_ge_support),
            "phi_frac_90_100": float(self.phi_frac_90_100),
            "mean_e_full_GeV": float(self.mean_e_full_gev),
            "mean_e_support_GeV": float(self.mean_e_support_gev),
            "source_file": self.source_file,
        }


def clip_bnb_flux_support(
    flux_bnb: Any,
    *,
    e_lo: float = MODEL_E_MIN_GEV,
    e_hi: float = MODEL_E_MAX_GEV,
    allow_high_e_beyond_9_gev: bool = False,
) -> Dict[str, np.ndarray]:
    """Slice a ``BNBFluxSpectrum`` onto ``[e_lo, e_hi)`` matching ``extract_m2_world_rates.load_bnb_flux_grids``.

    - For legacy ``(0.20, 9.0)``: yields exact ``176`` total bins (``138`` positive-flux bins),
      bit-for-bit identical to ``(e_lo >= 0.2 - 1e-12) & (e_hi <= 9.0 + 1e-12)``.
    - For Stream A ``(0.11, 9.0)``: yields exact ``178`` total bins (``140`` positive-flux bins),
      clipping the ``[0.10, 0.15)`` left edge to ``0.11`` GeV and scaling the bin integral by
      exact piecewise-constant overlap ``de_clipped * flux_density``.
    - Strict ``e_hi <= 9.0`` GeV exclusion is enforced unless ``allow_high_e_beyond_9_gev=True`` is explicitly set.
    """
    emin = float(e_lo)
    emax = float(e_hi)
    if not (math.isfinite(emin) and math.isfinite(emax)) or emin <= 0.0 or emin >= emax:
        raise ValueError(f"Invalid BNB energy support: ({e_lo}, {e_hi})")
    if not allow_high_e_beyond_9_gev and emax > MODEL_E_MAX_GEV + 1e-12:
        raise ValueError(
            f"BNB upper energy bound e_hi={emax} GeV violates strict 9-10 GeV exclusion (max {MODEL_E_MAX_GEV} GeV)"
        )
    lo_raw = np.asarray(flux_bnb.e_lo, dtype=np.float64)
    hi_raw = np.asarray(flux_bnb.e_hi, dtype=np.float64)
    fbin_raw = np.asarray(flux_bnb.flux_bin, dtype=np.float64)
    fdens_raw = np.asarray(flux_bnb.flux_density, dtype=np.float64)

    m_sup = (hi_raw > emin + 1e-12) & (lo_raw < emax - 1e-12)
    e_lo_all = np.maximum(lo_raw[m_sup], emin)
    e_hi_all = np.minimum(hi_raw[m_sup], emax)
    de_all = e_hi_all - e_lo_all
    e_mid_all = 0.5 * (e_lo_all + e_hi_all)
    pos_mask_all = fbin_raw[m_sup] > 0.0
    phi_de_all = fdens_raw[m_sup] * de_all

    return {
        "e_lo_all": e_lo_all,
        "e_hi_all": e_hi_all,
        "e_mid_all": e_mid_all,
        "de_all": de_all,
        "pos_mask_all": pos_mask_all,
        "e_lo_pos": e_lo_all[pos_mask_all],
        "e_hi_pos": e_hi_all[pos_mask_all],
        "e_mid_pos": e_mid_all[pos_mask_all],
        "de_pos": de_all[pos_mask_all],
        "phi_de_pos": phi_de_all[pos_mask_all],
        "log_phi_de_pos": np.log(np.maximum(phi_de_all[pos_mask_all], 1e-300)),
    }


# ---------------------------------------------------------------------------
# Vectorized Lab-Frame STV Kinematics & Exact Experimental Selections
# ---------------------------------------------------------------------------
def _resolve_beam_unit(n_events: int, beam_dir: Optional[np.ndarray]) -> np.ndarray:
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


def compute_stv_kinematics(
    p4_mu: np.ndarray,
    p4_p: np.ndarray,
    *,
    beam_dir: Optional[np.ndarray] = None,
    m_a_gev: float = MINERVA_C12_MA_GEV,
    m_a_prime_gev: float = MINERVA_C12_MAPRIME_GEV,
) -> Dict[str, np.ndarray]:
    """Vectorized lab-frame Single Transverse Variables & reconstructed neutron momentum ``p_n``.

    Parameters
    ----------
    p4_mu, p4_p : ``(N, 4)`` arrays ``[E, px, py, pz]`` in GeV.
    beam_dir    : optional ``(3,)`` or ``(N, 3)`` incoming neutrino direction (default ``(0, 0, 1)``).

    Returns exact:
      - ``dpt`` (GeV/c) = ``|p_T^mu + p_T^p|``
      - ``dalphat_rad`` in ``[0, pi]``, ``dalphat_deg`` in ``[0, 180]``
      - ``dphit_rad`` in ``[0, pi]``, ``dphit_deg`` in ``[0, 180]``
      - ``dpTx`` = ``(p_hat_nu x p_hat_T^mu) . delta_p_T`` (PRD 101 Eq. 12)
      - ``dpTy`` = ``-p_hat_T^mu . delta_p_T`` (PRD 101 Eq. 12; satisfies ``dpTy = dpt * cos(dalphat)``)
      - ``pn`` (GeV/c) = ``sqrt(dpt^2 + dpl^2)`` (PRL 121 Eqs. 7-9; NUISANCE ``Get_pn_reco_C_MINERvAPS``)
    """
    pmu = np.asarray(p4_mu, dtype=np.float64)
    pp = np.asarray(p4_p, dtype=np.float64)
    if pmu.ndim != 2 or pp.ndim != 2 or pmu.shape != pp.shape or pmu.shape[1] != 4:
        raise ValueError(f"Expected p4_mu and p4_p of shape (N, 4), got {pmu.shape} and {pp.shape}")
    n = int(pmu.shape[0])
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            k: empty.copy()
            for k in (
                "p_mu", "cos_theta_mu", "theta_mu_deg",
                "p_p", "cos_theta_p", "theta_p_deg",
                "dpt", "dalphat_rad", "dalphat_deg",
                "dphit_rad", "dphit_deg", "dpTx", "dpTy", "dpl", "pn",
            )
        }

    u_nu = _resolve_beam_unit(n, beam_dir)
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

    # Transverse unit frame (PRD 101 Fig. 2 & Eq. 12): y_hat = -p_hat_T^mu, x_hat = p_hat_nu x p_hat_T^mu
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

    # Initial neutron momentum p_n (PRL 121 Eqs. 7-9 / NUISANCE Get_pn_reco_C_MINERvAPS)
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


def select_cc0pi_base(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select exact numu CC0pi events (1 mu-, 0 other leptons, 0 final-state mesons).

    Nuclear remnants (``|pdg| >= 1e9``) and masked/zero slots are ignored cleanly.
    Returns ``(cc0pi_mask [N], p4_mu [N, 4])``.
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    abs_pdg = np.abs(pdg)
    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & (
        (abs_pdg == 11) | (abs_pdg == 12) | (abs_pdg == 13)
        | (abs_pdg == 14) | (abs_pdg == 15) | (abs_pdg == 16)
    )
    is_meson = active & is_meson_pdg_array(pdg)

    n_mu = np.sum(is_mu_minus, axis=1)
    n_lep = np.sum(is_any_lepton, axis=1)
    n_mes = np.sum(is_meson, axis=1)
    cc0pi = (n_mu == 1) & (n_lep == 1) & (n_mes == 0)

    # Extract muon 4-vector (highest-momentum mu- when present; zeros otherwise)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)
    mu_score = np.where(is_mu_minus, pmag, -1.0)
    mu_slot = np.argmax(mu_score, axis=1)
    row_idx = np.arange(pdg.shape[0], dtype=np.int64)
    p4_mu = np.where(cc0pi[:, None], p4[row_idx, mu_slot], 0.0)
    return cc0pi, p4_mu


def select_t2k_nd280_stv(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact T2K ND280 PRD 98, 032003 STV selection & kinematics (NUISANCE ``isT2K_CC0pi_STV``).

    Cuts:
      - ``CC0pi`` (1 mu-, 0 other leptons, 0 mesons), >=1 final-state proton
      - Muon: ``p_mu > 0.25 GeV/c``, ``cos(theta_mu) > -0.6``
      - Overall highest-momentum proton: ``0.45 < p_p < 1.0 GeV/c``, ``cos(theta_p) > 0.4``
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    n_ev = int(pdg.shape[0])
    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    cc0pi, p4_mu = select_cc0pi_base(pdg, p4, mask)
    is_prot = active & (pdg == PROTON_PDG)
    has_prot = np.any(is_prot, axis=1)

    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)
    p_score = np.where(is_prot, pmag, -1.0)
    p_slot = np.argmax(p_score, axis=1)
    row_idx = np.arange(n_ev, dtype=np.int64)
    p4_p = np.where(has_prot[:, None], p4[row_idx, p_slot], 0.0)

    kin = compute_stv_kinematics(p4_mu, p4_p, beam_dir=beam_dir)
    sig = (
        cc0pi
        & has_prot
        & (kin["p_mu"] > 0.25)
        & (kin["cos_theta_mu"] > -0.6)
        & (kin["p_p"] > 0.45)
        & (kin["p_p"] < 1.0)
        & (kin["cos_theta_p"] > 0.4)
    )
    return {
        "signal_mask": sig,
        "cc0pi_mask": cc0pi,
        "p4_mu": p4_mu,
        "p4_p": p4_p,
        "kinematics": kin,
    }


def select_minerva_le_stv(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact MINERvA LE PRL 121 / PRD 101 STV selection & kinematics (NUISANCE ``isCC0piNp_MINERvA_STV``).

    Cuts:
      - ``CC0pi`` (1 mu-, 0 other leptons, 0 mesons)
      - Muon: ``1.5 < p_mu < 10.0 GeV/c``, ``theta_mu < 20 deg``
      - Proton: highest-momentum final-state proton INSIDE ``0.45 < p_p < 1.2 GeV/c``
        and ``theta_p < 70 deg`` (matching ``MINERvAUtils::GetProtonInRange``).
    """
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    n_ev = int(pdg.shape[0])
    mask = (pdg != 0) if slot_mask is None else np.asarray(slot_mask, dtype=bool)
    active = mask & (pdg != 0) & (np.abs(pdg) < 1_000_000_000)

    cc0pi, p4_mu = select_cc0pi_base(pdg, p4, mask)
    u_nu = _resolve_beam_unit(n_ev, beam_dir)

    v_all = p4[..., 1:4]
    pmag_all = np.linalg.norm(v_all, axis=-1)
    pl_all = np.einsum("ijk,ik->ij", v_all, u_nu)
    cos_all = np.clip(pl_all / np.maximum(pmag_all, 1e-30), -1.0, 1.0)

    cos_70 = math.cos(math.radians(70.0))
    cos_20 = math.cos(math.radians(20.0))

    prot_in_win = (
        active
        & (pdg == PROTON_PDG)
        & (pmag_all > 0.45)
        & (pmag_all < 1.2)
        & (cos_all > cos_70)
    )
    has_prot_win = np.any(prot_in_win, axis=1)
    p_score = np.where(prot_in_win, pmag_all, -1.0)
    p_slot = np.argmax(p_score, axis=1)
    row_idx = np.arange(n_ev, dtype=np.int64)
    p4_p = np.where(has_prot_win[:, None], p4[row_idx, p_slot], 0.0)

    kin = compute_stv_kinematics(p4_mu, p4_p, beam_dir=beam_dir)
    sig = (
        cc0pi
        & has_prot_win
        & (kin["p_mu"] > 1.5)
        & (kin["p_mu"] < 10.0)
        & (kin["cos_theta_mu"] > cos_20)
    )
    return {
        "signal_mask": sig,
        "cc0pi_mask": cc0pi,
        "p4_mu": p4_mu,
        "p4_p": p4_p,
        "kinematics": kin,
    }


def verify_nu14_p_cc0pi_null_signal(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
    raise_on_nonzero: bool = False,
) -> Dict[str, Any]:
    """Explicit verification hook confirming free-proton ``nu14_p`` CC0pi signal vanishes.

    By electric-charge and baryon-number conservation, ``nu_mu + p -> mu- + X`` leaves hadronic
    ``(Q=+2, B=+1)``, which cannot form a 0-meson single-baryon final state (every standard CC0pi
    channel requires at least a ``pi+`` or ``K+``; only rare high-energy ``p + p + nbar`` above
    ~3.8 GeV could satisfy ``Q=+2, B=+1`` with 0 mesons).
    """
    n_ev = int(np.asarray(final_pdg).shape[0])
    t2k_sel = select_t2k_nd280_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
    min_sel = select_minerva_le_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
    n_cc0pi = int(np.sum(t2k_sel["cc0pi_mask"]))
    n_t2k = int(np.sum(t2k_sel["signal_mask"]))
    n_minerva = int(np.sum(min_sel["signal_mask"]))
    denom = float(max(n_ev, 1))
    res = {
        "n_events": n_ev,
        "n_cc0pi_any": n_cc0pi,
        "frac_cc0pi_any": n_cc0pi / denom,
        "n_t2k_stv_signal": n_t2k,
        "frac_t2k_stv_signal": n_t2k / denom,
        "n_minerva_stv_signal": n_minerva,
        "frac_minerva_stv_signal": n_minerva / denom,
        "strictly_zero_stv": bool(n_t2k == 0 and n_minerva == 0),
        "strictly_zero_cc0pi": bool(n_cc0pi == 0),
    }
    if raise_on_nonzero and not res["strictly_zero_cc0pi"]:
        raise AssertionError(
            f"nu14_p charge-conservation check failed: n_cc0pi_any={n_cc0pi}, "
            f"n_t2k_stv_signal={n_t2k}, n_minerva_stv_signal={n_minerva} out of {n_ev} events"
        )
    return res


# ---------------------------------------------------------------------------
# Observable Container & Experiment Evaluators (T2K ND280 & MINERvA LE)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NormShapeBlockTransform:
    """Block-diagonal Norm-Shape (``NSbd``) coordinate transform for a published differential spectrum.

    Maps a bin-wise differential prediction ``y`` (``M,`` in ``10^{-38} cm^2 / unit / nucleon``) to
    ``u(y) = [log S(y), Q_shape^T (y / S(y))]``, where ``S(y) = sum_i w_i y_i`` is the integrated cross
    section and ``Q_shape`` spans the strictly positive shape eigenspace of
    ``C_p = J_p(y_d) C_tot J_p(y_d)^T``. Because ``p(alpha y) = p(y)`` is scale-invariant and ``C_NSbd``
    is block-diagonal between norm and shape, rescaling ``y -> alpha y`` has unique minimum ``alpha* == 1``
    when ``S(y) = S(y_d)``, eliminating Additive/Norm-Shape Peelle's Pertinent Puzzle (PPP).
    """

    widths: np.ndarray
    y_data: np.ndarray
    s_data: float
    p_data: np.ndarray
    q_shape: np.ndarray
    u_data: np.ndarray
    sigma_log_s2: float
    c_shape: np.ndarray
    c_nsbd: np.ndarray
    c_full_ns: np.ndarray

    @property
    def n_bins(self) -> int:
        return int(self.widths.size)

    @property
    def ndof(self) -> int:
        return int(self.u_data.size)

    @property
    def ndof_shape(self) -> int:
        return int(self.q_shape.shape[1])

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Map ``(M,)`` or ``(..., M)`` differential spectra into ``(1 + r_sh,)`` or ``(..., 1 + r_sh)``."""
        arr = np.asarray(y, dtype=np.float64)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        if arr.shape[-1] != self.n_bins:
            raise ValueError(f"Expected last axis length {self.n_bins}, got {arr.shape}")
        s = np.maximum(arr @ self.widths, 1e-12 * max(self.s_data, 1e-30))
        p = arr / s[..., None]
        u_shape = p @ self.q_shape
        u = np.concatenate([np.log(s)[..., None], u_shape], axis=-1)
        return u[0] if was_1d else u

    def jacobian(self, y: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian ``du / dy`` of shape ``(1 + r_sh, M)`` at differential spectrum ``y``."""
        yv = np.asarray(y, dtype=np.float64).reshape(-1)
        if yv.shape != (self.n_bins,):
            raise ValueError(f"Expected shape ({self.n_bins},), got {yv.shape}")
        s_floor = 1e-12 * max(self.s_data, 1e-30)
        s_raw = float(np.dot(self.widths, yv))
        if s_raw <= s_floor:
            j = np.zeros((self.ndof, self.n_bins), dtype=np.float64)
            if self.ndof_shape > 0:
                j[1:, :] = self.q_shape.T / s_floor
            return j
        s = s_raw
        p = yv / s
        j = np.empty((self.ndof, self.n_bins), dtype=np.float64)
        j[0, :] = self.widths / s
        if self.ndof_shape > 0:
            q_p = self.q_shape.T @ p
            j[1:, :] = (self.q_shape.T - np.outer(q_p, self.widths)) / s
        return j

    def score(self, y: np.ndarray) -> Dict[str, Any]:
        """Compute separated norm, shape, and total ``chi2_NSbd`` diagnostics for ``y``."""
        yv = np.asarray(y, dtype=np.float64).reshape(self.n_bins)
        u = self.transform(yv)
        r = self.u_data - u
        r_norm = float(r[0])
        chi2_norm = float((r_norm * r_norm) / max(self.sigma_log_s2, 1e-30))
        r_sh = r[1:]
        if self.ndof_shape > 0:
            chi2_shape = float(r_sh @ np.linalg.solve(self.c_shape, r_sh))
        else:
            chi2_shape = 0.0
        int_pred = float(np.dot(self.widths, yv))
        return {
            "chi2_nsbd": float(chi2_norm + chi2_shape),
            "ndof_nsbd": int(self.ndof),
            "chi2_norm": chi2_norm,
            "chi2_shape": chi2_shape,
            "ndof_shape": int(self.ndof_shape),
            "log_rate_ratio": float(-r_norm),
            "sigma_log_rate": float(math.sqrt(max(self.sigma_log_s2, 0.0))),
            "rate_ratio": float(int_pred / max(self.s_data, 1e-30)),
        }


def build_norm_shape_block_transform(
    widths: np.ndarray,
    y_data: np.ndarray,
    cov_tot: np.ndarray,
    *,
    shape_eig_tol: float = 1e-10,
    eta_unfold: float = 0.0,
    label: str = "",
) -> NormShapeBlockTransform:
    """Build Block-Diagonal Norm-Shape (``NSbd``) transform + covariances around ``y_data``."""
    w = np.asarray(widths, dtype=np.float64).reshape(-1)
    y_d = np.asarray(y_data, dtype=np.float64).reshape(-1)
    n_bins = int(y_d.size)
    if w.shape != (n_bins,):
        raise ValueError(f"{label}: widths shape {w.shape} != ({n_bins},)")
    c_tot_raw = 0.5 * (np.asarray(cov_tot, dtype=np.float64) + np.asarray(cov_tot, dtype=np.float64).T)
    if c_tot_raw.shape != (n_bins, n_bins):
        raise ValueError(f"{label}: cov_tot shape {c_tot_raw.shape} != ({n_bins}, {n_bins})")
    s_d = float(np.dot(w, y_d))
    if not (s_d > 0.0 and math.isfinite(s_d)):
        raise ValueError(f"{label}: non-positive integrated data S_d={s_d}")
    p_d = y_d / s_d
    j_p = (np.eye(n_bins, dtype=np.float64) - np.outer(p_d, w)) / s_d
    # Keep shape basis q_sh fixed to raw cov_tot so eta_unfold regularization stays in the exact same coordinates.
    c_p_raw = 0.5 * (j_p @ c_tot_raw @ j_p.T + (j_p @ c_tot_raw @ j_p.T).T)
    evals, evecs = np.linalg.eigh(c_p_raw)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    lam_max = max(float(evals[0]) if evals.size > 0 else 0.0, 1e-30)
    keep = evals > float(shape_eig_tol) * lam_max
    q_sh = evecs[:, keep] if np.any(keep) else np.zeros((n_bins, 0), dtype=np.float64)

    c_tot = apply_unfold_corr_floor(c_tot_raw, eta_unfold=float(eta_unfold)) if float(eta_unfold) > 0.0 else c_tot_raw
    c_p = 0.5 * (j_p @ c_tot @ j_p.T + (j_p @ c_tot @ j_p.T).T)
    c_sh = 0.5 * (q_sh.T @ c_p @ q_sh + (q_sh.T @ c_p @ q_sh).T)

    sigma_log_s2 = float((w @ c_tot @ w) / (s_d * s_d))
    if sigma_log_s2 <= 0.0:
        sigma_log_s2 = 1e-18
    u_d = np.concatenate([[math.log(s_d)], q_sh.T @ p_d], axis=0)
    nd = int(u_d.size)
    c_nsbd = np.zeros((nd, nd), dtype=np.float64)
    c_nsbd[0, 0] = sigma_log_s2
    if q_sh.shape[1] > 0:
        c_nsbd[1:, 1:] = c_sh

    j_d = np.empty((nd, n_bins), dtype=np.float64)
    j_d[0, :] = w / s_d
    if q_sh.shape[1] > 0:
        j_d[1:, :] = q_sh.T @ j_p
    c_full = 0.5 * (j_d @ c_tot @ j_d.T + (j_d @ c_tot @ j_d.T).T)
    return NormShapeBlockTransform(
        widths=w.copy(),
        y_data=y_d.copy(),
        s_data=s_d,
        p_data=p_d,
        q_shape=q_sh,
        u_data=u_d,
        sigma_log_s2=sigma_log_s2,
        c_shape=c_sh,
        c_nsbd=c_nsbd,
        c_full_ns=c_full,
    )


def build_wphys_nsbd_from_var_d(
    ns: NormShapeBlockTransform,
    var_d: np.ndarray,
    *,
    pure_shape: bool = True,
) -> np.ndarray:
    """Push diagonal Poisson reference variance ``var_d`` into ``NSbd`` precision ``W_phys_u``.

    When ``pure_shape=True`` (default), inverts ONLY the marginal ``(d-1) x (d-1)`` shape block
    ``c_phys_u[1:, 1:]`` directly and zeroes row/column ``0`` so ``W_phys_ns`` is strictly
    invariant to overall cross-section normalization shifts.
    """
    vd = np.asarray(var_d, dtype=np.float64).reshape(ns.n_bins)
    j_d = ns.jacobian(ns.y_data)
    c_phys_u = (j_d * vd[None, :]) @ j_d.T
    c_phys_u = 0.5 * (c_phys_u + c_phys_u.T)
    d_u = int(c_phys_u.shape[0])
    if d_u == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if pure_shape:
        w_u = np.zeros((d_u, d_u), dtype=np.float64)
        if d_u > 1:
            c_ss = 0.5 * (c_phys_u[1:, 1:] + c_phys_u[1:, 1:].T)
            try:
                l_ss = np.linalg.cholesky(c_ss)
            except np.linalg.LinAlgError:
                ridge = 1e-12 * max(float(np.max(np.diag(c_ss))), 1e-30)
                l_ss = np.linalg.cholesky(c_ss + ridge * np.eye(d_u - 1, dtype=np.float64))
            inv_l = np.linalg.solve(l_ss, np.eye(d_u - 1, dtype=np.float64))
            w_ss = inv_l.T @ inv_l
            w_u[1:, 1:] = 0.5 * (w_ss + w_ss.T)
        return w_u
    if d_u == 1:
        denom = max(float(c_phys_u[0, 0]), 1e-30)
        return np.array([[1.0 / denom]], dtype=np.float64)
    try:
        l_cp = np.linalg.cholesky(c_phys_u)
    except np.linalg.LinAlgError:
        ridge = 1e-12 * max(float(np.max(np.diag(c_phys_u))), 1e-30)
        l_cp = np.linalg.cholesky(c_phys_u + ridge * np.eye(d_u, dtype=np.float64))
    inv_l = np.linalg.solve(l_cp, np.eye(d_u, dtype=np.float64))
    w_u = inv_l.T @ inv_l
    return 0.5 * (w_u + w_u.T)


@dataclass(frozen=True)
class ExternalObservableData:
    """Single published differential cross-section observable in ``10^{-38} cm^2 / unit / nucleon``."""

    experiment: str
    name: str
    label: str
    unit: str
    edges: np.ndarray
    widths: np.ndarray
    centers: np.ndarray
    y_data_1e38: np.ndarray
    err_tot_1e38: np.ndarray
    err_stat_1e38: Optional[np.ndarray]
    cov_tot_1e38: np.ndarray
    corr_tot: np.ndarray
    q_proj: np.ndarray
    c_proj: np.ndarray
    y_proj: np.ndarray
    corr_eigvals: np.ndarray
    n_null_dropped: int
    min_eig_c_proj: float
    cond_c_proj: float
    per_nucleon_scale: float
    normalization_kind: str
    release_variant: str
    source_file: str

    @property
    def n_bins(self) -> int:
        return int(self.y_data_1e38.size)

    @property
    def ndof(self) -> int:
        return int(self.y_proj.size)

    def m_diff_from_inc_prob(self) -> np.ndarray:
        """Linear map ``(M, M)`` converting ``<sigma_C12> * r_inc`` -> ``dsigma/dX`` (per nucleon)."""
        return np.diag(self.per_nucleon_scale / self.widths)

    def m_proj_from_inc_prob(self) -> np.ndarray:
        """Linear map ``(ndof, M)`` into ``Q_proj`` SPD space."""
        return self.q_proj.T @ self.m_diff_from_inc_prob()

    def build_wphys_matrix(self, *, n_ref: float = 10000.0, pure_shape: bool = True) -> np.ndarray:
        """Exposure- and C_syst-invariant pure-physics Poisson ``W_phys`` in ``Q_proj`` space."""
        var_d = self._poisson_ref_var_d(n_ref=n_ref)
        if pure_shape and self.n_bins > 1:
            ns = self.norm_shape_transform()
            w_u = build_wphys_nsbd_from_var_d(ns, var_d, pure_shape=True)
            j_q = ns.jacobian(self.y_data_1e38) @ self.q_proj
            w_q = j_q.T @ w_u @ j_q
            return 0.5 * (w_q + w_q.T)
        w_raw_diag = 1.0 / np.maximum(var_d, 1e-30)
        w_q = (self.q_proj.T * w_raw_diag[None, :]) @ self.q_proj
        return 0.5 * (w_q + w_q.T)

    def _poisson_ref_var_d(self, *, n_ref: float = 10000.0) -> np.ndarray:
        y = np.asarray(self.y_data_1e38, dtype=np.float64).reshape(-1)
        bw = np.maximum(np.asarray(self.widths, dtype=np.float64).reshape(-1), 1e-12)
        s_raw = np.maximum(y, 0.0) * bw
        sum_ref = max(float(np.sum(s_raw)), float(np.sum(np.abs(y) * bw)), 1e-12)
        s_pos = np.maximum(s_raw, 0.05 * sum_ref / max(y.size, 1))
        p_b = s_pos / float(np.sum(s_pos))
        return (p_b * (sum_ref * sum_ref) / float(n_ref)) / (bw * bw)

    def norm_shape_transform(
        self,
        *,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> NormShapeBlockTransform:
        """Build Block-Diagonal Norm-Shape (``NSbd``) transform + covariances around ``y_data_1e38``."""
        return build_norm_shape_block_transform(
            self.widths,
            self.y_data_1e38,
            self.cov_tot_1e38,
            shape_eig_tol=shape_eig_tol,
            eta_unfold=eta_unfold,
            label=f"{self.experiment}/{self.name}",
        )

    def build_wphys_nsbd_matrix(
        self,
        *,
        n_ref: float = 10000.0,
        shape_eig_tol: float = 1e-10,
        pure_shape: bool = True,
    ) -> np.ndarray:
        """Pure-physics Poisson precision ``W_phys`` pushed forward into ``NSbd`` coordinates."""
        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol)
        return build_wphys_nsbd_from_var_d(ns, self._poisson_ref_var_d(n_ref=n_ref), pure_shape=pure_shape)

    def to_norm_shape_block_spec(
        self,
        *,
        beamline: str,
        channel: str = "nu14_C12",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> ExperimentBlockSpec:
        """Convert to Block-Diagonal Norm-Shape (``NSbd``) ``ExperimentBlockSpec`` (PPP-immune)."""
        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol, eta_unfold=eta_unfold)
        return ExperimentBlockSpec(
            name=block_name or f"{self.experiment}_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=ns.u_data.copy(),
            c_tot=ns.c_nsbd.copy(),
            j_flux=None,
            w_phys=self.build_wphys_nsbd_matrix(n_ref=n_ref_wphys, shape_eig_tol=shape_eig_tol),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": self.experiment,
                "observable": self.name,
                "unit": self.unit,
                "release_variant": self.release_variant,
                "normalization_kind": self.normalization_kind,
                "per_nucleon_scale": self.per_nucleon_scale,
                "objective_mode": "norm_shape_bd",
                "ndof_shape": int(ns.ndof_shape),
                "sigma_log_rate": float(math.sqrt(max(ns.sigma_log_s2, 0.0))),
                "eta_unfold": float(eta_unfold),
            },
        )

    def score_prediction(self, y_pred_1e38: np.ndarray) -> Dict[str, Any]:
        """Score differential prediction ``(M,)`` in ``10^{-38} cm^2 / unit / nucleon`` against data."""
        yp = np.asarray(y_pred_1e38, dtype=np.float64).reshape(-1)
        if yp.shape != (self.n_bins,):
            raise ValueError(f"{self.experiment}/{self.name}: expected shape ({self.n_bins},), got {yp.shape}")
        r_phys = self.y_data_1e38 - yp
        r_q = self.q_proj.T @ r_phys
        sc = whitened_quad_nll_and_coverage(
            r_q,
            self.c_proj,
            None,
            residual_phys=r_phys,
            sd_pred_phys=self.err_tot_1e38,
        )
        int_data = float(np.sum(self.y_data_1e38 * self.widths))
        int_pred = float(np.sum(yp * self.widths))
        sc.update(
            {
                "experiment": self.experiment,
                "observable": self.name,
                "n_bins": self.n_bins,
                "integrated_data_1e38": int_data,
                "integrated_pred_1e38": int_pred,
                "rate_ratio": int_pred / max(int_data, 1e-30),
                "y_pred_1e38": yp,
                "y_pred_proj": self.q_proj.T @ yp,
            }
        )
        return sc

    def to_experiment_block_spec(
        self,
        *,
        beamline: str,
        channel: str = "nu14_C12",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        """Convert to ``ExperimentBlockSpec`` (``j_flux=None``, independent beamline ``rho = 0``)."""
        return ExperimentBlockSpec(
            name=block_name or f"{self.experiment}_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=self.y_proj.copy(),
            c_tot=self.c_proj.copy(),
            j_flux=None,
            w_phys=self.build_wphys_matrix(n_ref=n_ref_wphys),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": self.experiment,
                "observable": self.name,
                "unit": self.unit,
                "release_variant": self.release_variant,
                "normalization_kind": self.normalization_kind,
                "per_nucleon_scale": self.per_nucleon_scale,
            },
        )


def _bin_1d_strict(vals: np.ndarray, edges: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Assign each event to ``[0, M-1]`` if ``mask`` and inside ``[edges[0], edges[-1]]``, else ``-1``."""
    v = np.asarray(vals, dtype=np.float64).reshape(-1)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    n_bins = int(edges.size - 1)
    out = np.full(v.size, -1, dtype=np.int32)
    valid = m & np.isfinite(v) & (v >= edges[0]) & (v <= edges[-1])
    if not np.any(valid):
        return out
    idx = np.searchsorted(edges, v[valid], side="right") - 1
    # Include exact right endpoint edges[-1] in last bin
    idx = np.where(v[valid] == edges[-1], n_bins - 1, idx)
    in_rng = (idx >= 0) & (idx < n_bins)
    out_v = np.where(in_rng, idx, -1).astype(np.int32)
    out[valid] = out_v
    return out


def _indicator_from_bin_ids(bin_ids: np.ndarray, n_bins: int) -> np.ndarray:
    """Build dense binary ``(N, n_bins)`` indicator matrix from ``bin_ids`` in ``{-1, 0..n_bins-1}``."""
    n_ev = int(bin_ids.size)
    ind = np.zeros((n_ev, int(n_bins)), dtype=np.float64)
    hit = bin_ids >= 0
    if np.any(hit):
        ind[np.flatnonzero(hit), bin_ids[hit]] = 1.0
    return ind


class T2KND280STVEvaluator:
    """Evaluator for T2K ND280 numu CC0pi + >=1p STV on CH (PRD 98, 032003 / 2018)."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        variant: str = "unregularized",
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        import uproot

        self.data_dir = Path(data_dir)
        v_norm = str(variant).strip().lower()
        if v_norm not in ("unregularized", "regularized"):
            raise ValueError(f"Unsupported T2K variant={variant!r}; expected 'unregularized' or 'regularized'")
        self.variant = v_norm
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)
        self.flux = ExternalFluxSpectrum.load_t2k_2016(
            self.data_dir,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
        )

        suffix = "_noreg" if v_norm == "unregularized" else ""
        specs = [
            ("dpt", f"dptResults{suffix}.root", r"$\delta p_T$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
            ("dat", f"datResults{suffix}.root", r"$\delta \alpha_T$ [rad]", "1e-38 cm^2 / rad / nucleon"),
            ("dphit", f"dphitResults{suffix}.root", r"$\delta \phi_T$ [rad]", "1e-38 cm^2 / rad / nucleon"),
        ]
        self.observables: Dict[str, ExternalObservableData] = {}
        for name, fname, label, unit in specs:
            fpath = self.data_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"T2K STV ROOT file missing: {fpath}")
            with uproot.open(fpath) as f:
                h = f["Result"]
                vals_1e38 = np.asarray(h.values(flow=False), dtype=np.float64) * 1.0e38
                errs_1e38 = np.asarray(h.errors(flow=False), dtype=np.float64) * 1.0e38
                edges = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
                cov_1e38 = np.asarray(f["Covariance_Matrix"].values(flow=False), dtype=np.float64)
                cor = np.asarray(f["Correlation_Matrix"].values(flow=False), dtype=np.float64)
            cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)
            cor = 0.5 * (cor + cor.T)
            # Verify published Covariance_Matrix matches 1e76 * Correlation * outer(err, err)
            cov_check = cor * np.outer(errs_1e38, errs_1e38)
            rel_diff = float(np.linalg.norm(cov_1e38 - cov_check) / max(float(np.linalg.norm(cov_1e38)), 1e-30))
            if rel_diff > 1e-6:
                raise ValueError(f"T2K {fname}: Covariance_Matrix vs Correlation*err mismatch ({rel_diff:.3e})")

            proj = corr_spd_projection(cov_1e38, corr_eig_tol=self.corr_eig_tol)
            widths = np.diff(edges)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.observables[name] = ExternalObservableData(
                experiment="t2k_nd280_stv_2018",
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
                release_variant=v_norm,
                source_file=str(fpath),
            )

    @classmethod
    def load(cls, data_dir: str | Path, **kwargs: Any) -> "T2KND280STVEvaluator":
        return cls(data_dir, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return T2K_STV_OBSERVABLES

    def observable(self, name: str) -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Sequence[str] = T2K_STV_OBSERVABLES,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
        return_indicator: bool = True,
    ) -> Dict[str, Any]:
        """Compute per-event binary bin indicators ``(N_inc, M_k)`` and exact Kish covariances."""
        sel = select_t2k_nd280_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        var_map = {
            "dpt": kin["dpt"],
            "dat": kin["dalphat_rad"],
            "dphit": kin["dphit_rad"],
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        w_norm = None
        if (not compute_kish_cov) and (weights is not None):
            w_arr = np.where(np.asarray(weights, dtype=np.float64).reshape(-1) > 0.0, np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
            w_norm = w_arr / max(float(np.sum(w_arr)), 1e-30)
        for oname in observable_names:
            obs = self.observables[oname]
            b_ids = _bin_1d_strict(var_map[oname], obs.edges, sig)
            entry: Dict[str, Any] = {"bin_ids": b_ids, "n_in_range": int(np.sum(b_ids >= 0))}
            if return_indicator:
                entry["indicator"] = _indicator_from_bin_ids(b_ids, obs.n_bins)
            if compute_kish_cov:
                r_inc, cov_r, ess = compute_shared_event_kish_cov_from_bin_ids(b_ids, obs.n_bins, weights=weights)
                entry["r_inc"] = r_inc
                entry["cov_r_inc"] = cov_r
                entry["ess"] = ess
            else:
                n_ev = int(b_ids.shape[0])
                if n_ev == 0:
                    entry["r_inc"] = np.zeros(obs.n_bins, dtype=np.float64)
                else:
                    valid = (b_ids >= 0) & (b_ids < obs.n_bins)
                    if w_norm is None:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], minlength=obs.n_bins).astype(np.float64) / float(n_ev)
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
                    else:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], weights=w_norm[valid], minlength=obs.n_bins).astype(np.float64, copy=False)
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
            out_obs[oname] = entry
        return {
            "n_events": int(sig.size),
            "n_signal": int(np.sum(sig)),
            "signal_fraction": float(np.mean(sig)) if sig.size > 0 else 0.0,
            "signal_mask": sig,
            "observables": out_obs,
        }

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray],
        *,
        mean_sigma_tot_c12_1e38: float,
        observable_names: Sequence[str] = T2K_STV_OBSERVABLES,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Evaluate unweighted/weighted ``nu14_C12`` events against all T2K STV observables."""
        inds = self.event_inclusive_bin_indicators(
            final_pdg,
            final_p4,
            slot_mask,
            observable_names=observable_names,
            weights=weights,
            beam_dir=beam_dir,
            compute_kish_cov=True,
            return_indicator=False,
        )
        sig_c12 = float(mean_sigma_tot_c12_1e38)
        results: Dict[str, Any] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            ie = inds["observables"][oname]
            m_diff = obs.m_diff_from_inc_prob()
            y_pred = sig_c12 * (m_diff @ ie["r_inc"])
            c_bank = (sig_c12 * sig_c12) * (m_diff @ ie["cov_r_inc"] @ m_diff.T)
            c_bank = 0.5 * (c_bank + c_bank.T)
            c_bank_q = obs.q_proj.T @ c_bank @ obs.q_proj
            c_bank_q = 0.5 * (c_bank_q + c_bank_q.T)
            sc = obs.score_prediction(y_pred)
            sc["c_bank_1e38"] = c_bank
            sc["c_bank_proj"] = c_bank_q
            sc["r_inc"] = ie["r_inc"]
            sc["n_in_range"] = ie["n_in_range"]
            sc["ess"] = ie["ess"]
            results[oname] = sc
        return {
            "experiment": "t2k_nd280_stv_2018",
            "variant": self.variant,
            "n_events": inds["n_events"],
            "n_signal": inds["n_signal"],
            "signal_fraction": inds["signal_fraction"],
            "mean_sigma_tot_c12_1e38": sig_c12,
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "observables": results,
        }


def _parse_prl121_group(text: str, grp: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse one table group (E/F/G/H) from ``PRL121_022504_SupplementalMaterial2.txt``."""
    parts = re.split(rf"(?=Table {grp}\.\d:)", text)
    sec: Dict[int, str] = {}
    for p in parts[1:]:
        m = re.match(rf"Table {grp}\.(\d):", p)
        if m:
            sec[int(m.group(1))] = p.split("\nTable ")[0]

    def _exp(s: str) -> int:
        m_e = re.search(r"10\$\^\{-(\d+)\}\$", s)
        if m_e is None:
            raise ValueError(f"Could not parse 10^-k scale in PRL121 group {grp}")
        return int(m_e.group(1))

    s1 = sec[1]
    dash_first = s1.find("----")
    dash_last = s1.rfind("----")
    edges_blk = s1[:dash_first].split("\n\n")[-1]
    edges = np.array([float(x) for x in edges_blk.split()], dtype=np.float64)
    vals = np.array([float(x) for x in s1[dash_last:].split("\n", 1)[1].split()], dtype=np.float64)
    vals_1e38 = vals * (10.0 ** (38 - _exp(s1)))

    s2 = sec[2]
    errs = np.array([float(x) for x in s2[s2.rfind("----"):].split("\n", 1)[1].split()], dtype=np.float64)
    errs_1e38 = errs * (10.0 ** (38 - _exp(s2)))

    s3 = sec[3]
    u_raw = np.array([float(x) for x in s3.split("its transpose.")[1].split()], dtype=np.float64)
    u_1e38 = u_raw.reshape(vals_1e38.size, vals_1e38.size) * (10.0 ** (38 - _exp(s3)))
    cov_1e38 = u_1e38.T @ u_1e38
    cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)
    return edges, vals_1e38, errs_1e38, cov_1e38


class MINERvALESTVEvaluator:
    """Evaluator for MINERvA LE numu CC0pi + >=1p STV on CH (PRL 121, 022504 / PRD 101, 092001)."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        release_variant: str = "prd101_updated",
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        flux_subdivide_gev: Optional[float] = 0.1,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        self.data_dir = Path(data_dir)
        v_norm = str(release_variant).strip().lower()
        if v_norm not in ("prd101_updated", "prl121_original"):
            raise ValueError(
                f"Unsupported MINERvA release_variant={release_variant!r}; "
                "expected 'prd101_updated' or 'prl121_original'"
            )
        self.release_variant = v_norm
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)
        self.flux = ExternalFluxSpectrum.load_minerva_le_2016(
            self.data_dir,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=flux_subdivide_gev,
        )

        self.observables: Dict[str, ExternalObservableData] = {}
        if v_norm == "prd101_updated":
            self._load_prd101_root()
        else:
            self._load_prl121_txt()

    def _load_prd101_root(self) -> None:
        import uproot

        rpath = self.data_dir / "PRD101_092001_MINERvA_DataRelease_Updated.root"
        if not rpath.exists():
            raise FileNotFoundError(f"MINERvA PRD 101 updated ROOT file not found: {rpath}")
        specs = [
            ("dpt", "dpt", r"$\delta p_T$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
            ("dalphat", "dalphat", r"$\delta \alpha_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
            ("dphit", "dphit", r"$\delta \phi_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
            ("pn", "neutronmomentum", r"$p_n$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
            ("dpTx", "dpTx", r"$\delta p_{Tx}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
            ("dpTy", "dpTy", r"$\delta p_{Ty}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
        ]
        with uproot.open(rpath) as rf:
            for name, rkey, label, unit in specs:
                tlist = rf[rkey]
                h_tot, h_stat, cov_obj = tlist[0], tlist[1], tlist[2]
                v_raw = np.asarray(h_tot.values(flow=False), dtype=np.float64)
                e_raw = np.asarray(h_tot.errors(flow=False), dtype=np.float64)
                es_raw = np.asarray(h_stat.errors(flow=False), dtype=np.float64)
                edges_raw = np.asarray(h_tot.axis().edges(flow=False), dtype=np.float64)

                nr, nc = int(cov_obj.member("fNrows")), int(cov_obj.member("fNcols"))
                cov_full = np.asarray(cov_obj.member("fElements"), dtype=np.float64).reshape(nr, nc)
                if nr == v_raw.size + 2 and nc == v_raw.size + 2:
                    cov_inner = cov_full[1:-1, 1:-1]
                elif nr == v_raw.size and nc == v_raw.size:
                    cov_inner = cov_full
                else:
                    raise ValueError(f"MINERvA {rkey}: unexpected TMatrixD shape ({nr}, {nc}) for {v_raw.size} bins")

                # Strip zero-error dummy underflow/overflow padding bins inside histogram
                active = e_raw > 0.0
                act_idx = np.flatnonzero(active)
                if act_idx.size == 0 or not np.array_equal(act_idx, np.arange(act_idx[0], act_idx[-1] + 1)):
                    raise ValueError(f"MINERvA {rkey}: active bins are not contiguous: {act_idx.tolist()}")

                edges = np.concatenate([edges_raw[act_idx], [edges_raw[act_idx[-1] + 1]]])
                vals_1e38 = v_raw[active] * 1.0e38
                errs_1e38 = e_raw[active] * 1.0e38
                err_stat_1e38 = es_raw[active] * 1.0e38
                cov_1e38 = cov_inner[np.ix_(active, active)] * 1.0e76
                cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)

                diag_sd = np.sqrt(np.maximum(np.diag(cov_1e38), 0.0))
                rel_diag = float(np.max(np.abs(diag_sd - errs_1e38) / np.maximum(errs_1e38, 1e-30)))
                if rel_diag > 1e-5:
                    raise ValueError(f"MINERvA {rkey}: sqrt(diag(cov)) disagrees with TH1D errors ({rel_diag:.3e})")

                proj = corr_spd_projection(cov_1e38, corr_eig_tol=self.corr_eig_tol)
                widths = np.diff(edges)
                centers = 0.5 * (edges[:-1] + edges[1:])
                self.observables[name] = ExternalObservableData(
                    experiment="minerva_le_stv_ch",
                    name=name,
                    label=label,
                    unit=unit,
                    edges=edges,
                    widths=widths,
                    centers=centers,
                    y_data_1e38=vals_1e38,
                    err_tot_1e38=errs_1e38,
                    err_stat_1e38=err_stat_1e38,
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
                    release_variant="prd101_updated",
                    source_file=str(rpath),
                )

    def _load_prl121_txt(self) -> None:
        tpath = self.data_dir / "PRL121_022504_SupplementalMaterial2.txt"
        if not tpath.exists():
            raise FileNotFoundError(f"MINERvA PRL 121 text release not found: {tpath}")
        txt = tpath.read_text(encoding="utf-8")
        specs = [
            ("dpt", "G", r"$\delta p_T$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
            ("dalphat", "F", r"$\delta \alpha_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
            ("dphit", "H", r"$\delta \phi_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
            ("pn", "E", r"$p_n$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
        ]
        for name, grp, label, unit in specs:
            edges, vals_1e38, _errs_table, cov_1e38 = _parse_prl121_group(txt, grp)
            errs_1e38 = np.sqrt(np.maximum(np.diag(cov_1e38), 0.0))
            proj = corr_spd_projection(cov_1e38, corr_eig_tol=self.corr_eig_tol)
            widths = np.diff(edges)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.observables[name] = ExternalObservableData(
                experiment="minerva_le_stv_ch",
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
                release_variant="prl121_original",
                source_file=str(tpath),
            )

    @classmethod
    def load(cls, data_dir: str | Path, **kwargs: Any) -> "MINERvALESTVEvaluator":
        return cls(data_dir, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return tuple(self.observables.keys())

    def observable(self, name: str) -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Optional[Sequence[str]] = None,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
        return_indicator: bool = True,
    ) -> Dict[str, Any]:
        """Compute per-event binary bin indicators ``(N_inc, M_k)`` and exact Kish covariances."""
        names = tuple(self.observables.keys()) if observable_names is None else tuple(observable_names)
        sel = select_minerva_le_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        var_map = {
            "dpt": kin["dpt"],
            "dalphat": kin["dalphat_deg"],
            "dphit": kin["dphit_deg"],
            "pn": kin["pn"],
            "dpTx": kin["dpTx"],
            "dpTy": kin["dpTy"],
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        w_norm = None
        if (not compute_kish_cov) and (weights is not None):
            w_arr = np.where(np.asarray(weights, dtype=np.float64).reshape(-1) > 0.0, np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
            w_norm = w_arr / max(float(np.sum(w_arr)), 1e-30)
        for oname in names:
            obs = self.observables[oname]
            b_ids = _bin_1d_strict(var_map[oname], obs.edges, sig)
            entry: Dict[str, Any] = {"bin_ids": b_ids, "n_in_range": int(np.sum(b_ids >= 0))}
            if return_indicator:
                entry["indicator"] = _indicator_from_bin_ids(b_ids, obs.n_bins)
            if compute_kish_cov:
                r_inc, cov_r, ess = compute_shared_event_kish_cov_from_bin_ids(b_ids, obs.n_bins, weights=weights)
                entry["r_inc"] = r_inc
                entry["cov_r_inc"] = cov_r
                entry["ess"] = ess
            else:
                n_ev = int(b_ids.shape[0])
                if n_ev == 0:
                    entry["r_inc"] = np.zeros(obs.n_bins, dtype=np.float64)
                else:
                    valid = (b_ids >= 0) & (b_ids < obs.n_bins)
                    if w_norm is None:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], minlength=obs.n_bins).astype(np.float64) / float(n_ev)
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
                    else:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], weights=w_norm[valid], minlength=obs.n_bins).astype(np.float64, copy=False)
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
            out_obs[oname] = entry
        return {
            "n_events": int(sig.size),
            "n_signal": int(np.sum(sig)),
            "signal_fraction": float(np.mean(sig)) if sig.size > 0 else 0.0,
            "signal_mask": sig,
            "observables": out_obs,
        }

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray],
        *,
        mean_sigma_tot_c12_1e38: float,
        observable_names: Optional[Sequence[str]] = None,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Evaluate unweighted/weighted ``nu14_C12`` events against MINERvA LE STV observables."""
        names = tuple(self.observables.keys()) if observable_names is None else tuple(observable_names)
        inds = self.event_inclusive_bin_indicators(
            final_pdg,
            final_p4,
            slot_mask,
            observable_names=names,
            weights=weights,
            beam_dir=beam_dir,
            compute_kish_cov=True,
            return_indicator=False,
        )
        sig_c12 = float(mean_sigma_tot_c12_1e38)
        results: Dict[str, Any] = {}
        for oname in names:
            obs = self.observables[oname]
            ie = inds["observables"][oname]
            m_diff = obs.m_diff_from_inc_prob()
            y_pred = sig_c12 * (m_diff @ ie["r_inc"])
            c_bank = (sig_c12 * sig_c12) * (m_diff @ ie["cov_r_inc"] @ m_diff.T)
            c_bank = 0.5 * (c_bank + c_bank.T)
            c_bank_q = obs.q_proj.T @ c_bank @ obs.q_proj
            c_bank_q = 0.5 * (c_bank_q + c_bank_q.T)
            sc = obs.score_prediction(y_pred)
            sc["c_bank_1e38"] = c_bank
            sc["c_bank_proj"] = c_bank_q
            sc["r_inc"] = ie["r_inc"]
            sc["n_in_range"] = ie["n_in_range"]
            sc["ess"] = ie["ess"]
            results[oname] = sc
        return {
            "experiment": "minerva_le_stv_ch",
            "release_variant": self.release_variant,
            "n_events": inds["n_events"],
            "n_signal": inds["n_signal"],
            "signal_fraction": inds["signal_fraction"],
            "mean_sigma_tot_c12_1e38": sig_c12,
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "observables": results,
        }


# ---------------------------------------------------------------------------
# Carried Ar40 B-Spline Rate Shift Interpolation onto Target Flux Grid
# ---------------------------------------------------------------------------
def interpolate_ar40_spline_delta_to_grid(
    rate_model: BLogSplineRateModel,
    theta_rate: np.ndarray,
    target_e_gev: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate MicroBooNE's ``BLogSplineRateModel`` shift ``delta_rate_Ar40(E; theta_rate)`` on any energy grid.

    Interpolates each orthogonal log-E basis column linearly in ``log(E)`` over ``rate_model.e_grid_gev``
    and clamps smoothly at the BNB boundary endpoints so high-E MINERvA bins suffer zero polynomial blowup.

    Returns ``(delta_rate_target [B_tgt], basis_target [B_tgt, K])`` satisfying
    ``delta_rate_target == basis_target @ theta_rate`` identically.
    """
    e_tgt = np.asarray(target_e_gev, dtype=np.float64).reshape(-1)
    if e_tgt.size == 0 or np.any(e_tgt <= 0.0):
        raise ValueError("target_e_gev must be a non-empty array of positive energies")
    th = rate_model.project_theta_rate(theta_rate)
    k = int(rate_model.n_knots)
    if k == 0:
        return np.zeros(e_tgt.size, dtype=np.float64), np.zeros((e_tgt.size, 0), dtype=np.float64)

    log_e_src = np.log(np.asarray(rate_model.e_grid_gev, dtype=np.float64))
    log_e_tgt = np.log(e_tgt)
    order = np.argsort(log_e_src)
    x_src = log_e_src[order]
    b_src = np.asarray(rate_model.basis_matrix, dtype=np.float64)[order, :]

    b_tgt = np.empty((e_tgt.size, k), dtype=np.float64)
    for j in range(k):
        b_tgt[:, j] = np.interp(log_e_tgt, x_src, b_src[:, j])
    if rate_model.lock_norm_offset and k >= 1:
        b_tgt[:, 0] = 0.0
    delta_tgt = b_tgt @ th
    return delta_tgt, b_tgt


# ---------------------------------------------------------------------------
# Pure-NumPy Cross-Experiment Mode A (rho = 0) T1 x T2 & Tension Engine
# ---------------------------------------------------------------------------
def compute_shape_subspace_v25_t1_cov(
    e_w_q: np.ndarray,
    y_w_q: np.ndarray,
    y_c_q: np.ndarray,
    weights: np.ndarray,
    c_exp_q: np.ndarray,
    c_bank_q: np.ndarray,
    widths: np.ndarray,
    q_proj: np.ndarray,
    *,
    delta_eff: float = 0.0,
    beta2: float = 0.50,
    eta1: Optional[float] = None,
    tau0: Optional[float] = None,
    include_bias: bool = True,
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE,
    n_eff: Optional[float] = None,
) -> Dict[str, Any]:
    """Width-orthogonal, cross-covariance-preserving V2.5 Term 1 + Term 2 ``T1`` covariance.

    Decomposes ``Q_proj`` via the exact invertible oblique basis ``T = [w_unit^T; Q_perp^T (I - e_0 w_unit^T)]``
    with ``T^{-1} = [e_0, Q_perp]`` where ``e_0 = y_c_q / (w_unit^T y_c_q)`` and ``w_unit^T Q_perp = 0``.
    Coord ``0`` captures physical total-cross-section scaling ``y -> alpha y`` (zero projection into
    coords ``1..d-1``), while coords ``1..d-1`` span pure-shape perturbations ``w_q^T dy == 0``.
    Shrinkage is applied separately to the 1D norm block and ``(d-1)``-D shape block while preserving
    the PSD norm-shape cross-block scaled by ``sqrt((1 - eta1_n) * (1 - eta1_s))`` so ``shrinkage_mode='raw'``
    recovers ``cov_t1_raw`` exactly.
    """
    ea = np.asarray(e_w_q, dtype=np.float64)
    ga = np.asarray(y_w_q, dtype=np.float64)
    yc = np.asarray(y_c_q, dtype=np.float64).reshape(-1)
    wa = np.asarray(weights, dtype=np.float64).reshape(-1)
    wa = wa / max(float(np.sum(wa)), 1e-30)
    ce = 0.5 * (np.asarray(c_exp_q, dtype=np.float64) + np.asarray(c_exp_q, dtype=np.float64).T)
    cb = 0.5 * (np.asarray(c_bank_q, dtype=np.float64) + np.asarray(c_bank_q, dtype=np.float64).T)
    w_phys = np.asarray(widths, dtype=np.float64).reshape(-1)
    qp = np.asarray(q_proj, dtype=np.float64)

    d_proj = int(ce.shape[0])
    w_q = qp.T @ w_phys
    norm_wq = float(np.linalg.norm(w_q))
    norm_yc = float(np.linalg.norm(yc))
    wy = float(np.dot(w_q, yc))

    if d_proj <= 1 or norm_wq <= 1e-30 or norm_yc <= 1e-30 or abs(wy) <= 0.05 * norm_wq * norm_yc:
        res = compute_invariant_v25_t1_cov(
            ea,
            ga,
            wa,
            ce,
            cb,
            delta_eff=float(delta_eff),
            beta2=float(beta2),
            eta1=eta1,
            tau0=tau0,
            include_bias=bool(include_bias),
            shrinkage_mode=str(shrinkage_mode),
            n_eff=n_eff,
        )
        res["shrinkage_telemetry"] = {**res["shrinkage_telemetry"], "shape_subspace_t1": False}
        return res

    w_unit = w_q / norm_wq
    wy_unit = wy / norm_wq
    e_0 = yc / wy_unit

    u_h = w_unit.copy()
    u_h[0] += 1.0 if w_unit[0] >= 0.0 else -1.0
    h_mat = np.eye(d_proj, dtype=np.float64) - (2.0 / max(float(np.dot(u_h, u_h)), 1e-30)) * np.outer(u_h, u_h)
    q_perp = h_mat[:, 1:]

    t_mat = np.empty((d_proj, d_proj), dtype=np.float64)
    t_mat[0, :] = w_unit
    t_mat[1:, :] = q_perp.T - np.outer(q_perp.T @ e_0, w_unit)
    t_inv = np.column_stack([e_0, q_perp])

    e_t = ea @ t_mat.T
    g_t = ga @ t_mat.T
    c_t = t_mat @ ce @ t_mat.T
    c_t = 0.5 * (c_t + c_t.T)

    e_mean_t = wa @ e_t
    e_use_t = e_t if include_bias else (e_t - e_mean_t[None, :])
    cov_raw_t = (e_use_t.T * wa[None, :]) @ e_use_t
    cov_raw_t = 0.5 * (cov_raw_t + cov_raw_t.T)

    g_mean_t = wa @ g_t
    g_c_t = g_t - g_mean_t[None, :]
    cov_prior_t = (g_c_t.T * wa[None, :]) @ g_c_t
    cov_prior_t = 0.5 * (cov_prior_t + cov_prior_t.T)

    t1_n = compute_invariant_v25_t1_cov(
        e_t[:, :1],
        g_t[:, :1],
        wa,
        c_t[:1, :1],
        np.zeros((1, 1), dtype=np.float64),
        delta_eff=float(delta_eff),
        beta2=float(beta2),
        eta1=eta1,
        tau0=tau0,
        include_bias=bool(include_bias),
        shrinkage_mode=str(shrinkage_mode),
        n_eff=n_eff,
    )
    t1_s = compute_invariant_v25_t1_cov(
        e_t[:, 1:],
        g_t[:, 1:],
        wa,
        c_t[1:, 1:],
        np.zeros((d_proj - 1, d_proj - 1), dtype=np.float64),
        delta_eff=float(delta_eff),
        beta2=float(beta2),
        eta1=eta1,
        tau0=tau0,
        include_bias=bool(include_bias),
        shrinkage_mode=str(shrinkage_mode),
        n_eff=n_eff,
    )

    eta1_n = float(t1_n["eta1_eff"])
    eta1_s = float(t1_s["eta1_eff"])
    cross_v25 = math.sqrt(max((1.0 - eta1_n) * (1.0 - eta1_s), 0.0))

    cov_v25_t = np.zeros((d_proj, d_proj), dtype=np.float64)
    cov_v25_t[:1, :1] = t1_n["cov_t1_v25"]
    cov_v25_t[1:, 1:] = t1_s["cov_t1_v25"]
    cov_v25_t[:1, 1:] = cross_v25 * cov_raw_t[:1, 1:]
    cov_v25_t[1:, :1] = cov_v25_t[:1, 1:].T

    cov_e2_uncent_t = (e_t.T * wa[None, :]) @ e_t
    cov_e2_uncent_t = 0.5 * (cov_e2_uncent_t + cov_e2_uncent_t.T)
    cov_ood_raw_t = 0.5 * cov_prior_t + 0.5 * cov_e2_uncent_t
    chi_n = float(t1_n["chi_bar"])
    chi_s = float(t1_s["chi_bar"])
    cross_t2 = 0.65 * ((float(beta2) * float(delta_eff)) ** 2) * math.sqrt(max(chi_n * chi_s, 0.0))

    cov_term2_t = np.zeros((d_proj, d_proj), dtype=np.float64)
    cov_term2_t[:1, :1] = t1_n["cov_t1_term2"]
    cov_term2_t[1:, 1:] = t1_s["cov_t1_term2"]
    cov_term2_t[:1, 1:] = cross_t2 * cov_ood_raw_t[:1, 1:]
    cov_term2_t[1:, :1] = cov_term2_t[:1, 1:].T

    cov_t1_raw = 0.5 * ((t_inv @ cov_raw_t @ t_inv.T) + (t_inv @ cov_raw_t @ t_inv.T).T)
    cov_prior = 0.5 * ((t_inv @ cov_prior_t @ t_inv.T) + (t_inv @ cov_prior_t @ t_inv.T).T)
    cov_t1_v25 = 0.5 * ((t_inv @ cov_v25_t @ t_inv.T) + (t_inv @ cov_v25_t @ t_inv.T).T) + cb
    cov_t1_v25 = 0.5 * (cov_t1_v25 + cov_t1_v25.T)
    cov_t1_term2 = 0.5 * ((t_inv @ cov_term2_t @ t_inv.T) + (t_inv @ cov_term2_t @ t_inv.T).T)

    telemetry = {
        **t1_s["shrinkage_telemetry"],
        "shape_subspace_t1": True,
        "norm_shrinkage_telemetry": t1_n["shrinkage_telemetry"],
    }
    return {
        "cov_t1_raw": cov_t1_raw,
        "cov_prior": cov_prior,
        "cov_t1_v25": cov_t1_v25,
        "cov_t1_term2": cov_t1_term2,
        "chi_bar": float(t1_s["chi_bar"]),
        "tr_t1_white": float(t1_s["tr_t1_white"]),
        "tr_pr_white": float(t1_s["tr_pr_white"]),
        "e_mean_chi2_exp": float(t1_s["e_mean_chi2_exp"]),
        "shrinkage_mode": str(t1_s["shrinkage_mode"]),
        "eta1_eff": float(t1_s["eta1_eff"]),
        "tau0_eff": float(t1_s["tau0_eff"]),
        "n_eff": float(t1_s["n_eff"]),
        "n_eff_simpson": float(t1_s["n_eff_simpson"]),
        "r_eff": float(t1_s["r_eff"]),
        "rank_deficiency_frac": float(t1_s["rank_deficiency_frac"]),
        "rho_oas": float(t1_s["rho_oas"]),
        "rho_lw": float(t1_s["rho_lw"]),
        "iso_scale": float(t1_s["iso_scale"]),
        "shrinkage_telemetry": telemetry,
    }


def _build_invariant_v25_t1_cov_local(
    e_act: np.ndarray,
    g_act: np.ndarray,
    w_act: np.ndarray,
    c_exp: np.ndarray,
    c_bank: np.ndarray,
    *,
    delta_eff: float = 0.0,
    beta2: float = 0.50,
    eta1: float = 0.10,
    tau0: float = 0.10,
    include_bias: bool = True,
) -> Dict[str, Any]:
    """Exact GL(d)-invariant V2.5 Term 1 + Term 2 T1 covariance (parity with Track 1/2/5a)."""
    ea = np.asarray(e_act, dtype=np.float64)
    ga = np.asarray(g_act, dtype=np.float64)
    wa = np.asarray(w_act, dtype=np.float64).reshape(-1)
    wa = wa / max(float(np.sum(wa)), 1e-30)
    ce = 0.5 * (np.asarray(c_exp, dtype=np.float64) + np.asarray(c_exp, dtype=np.float64).T)
    cb = 0.5 * (np.asarray(c_bank, dtype=np.float64) + np.asarray(c_bank, dtype=np.float64).T)

    e_mean = wa @ ea
    e_use = ea if include_bias else (ea - e_mean[None, :])
    cov_t1_raw = (e_use.T * wa[None, :]) @ e_use
    cov_t1_raw = 0.5 * (cov_t1_raw + cov_t1_raw.T)

    g_mean = wa @ ga
    g_c = ga - g_mean[None, :]
    cov_prior = (g_c.T * wa[None, :]) @ g_c
    cov_prior = 0.5 * (cov_prior + cov_prior.T)

    wv_e, _, _, _ = _build_equilibrated_whitener(ce)
    e_use_w = wv_e(e_use.T).T
    g_c_w = wv_e(g_c.T).T
    ea_w = wv_e(ea.T).T

    tr_t1 = max(float(np.mean(np.sum(wa[:, None] * (e_use_w * e_use_w), axis=0))), 0.0)
    tr_pr = max(float(np.mean(np.sum(wa[:, None] * (g_c_w * g_c_w), axis=0))), 0.0)
    chi_bar = float(np.clip(tr_t1 / max(tr_pr, 1e-18), 0.0, 1.0))

    iso_scale = float(eta1) * tr_t1 + (float(tau0) ** 2) * chi_bar * tr_pr
    cov_t1_v25 = (1.0 - float(eta1)) * cov_t1_raw + iso_scale * ce + cb
    cov_t1_v25 = 0.5 * (cov_t1_v25 + cov_t1_v25.T)

    cov_e2_uncent = (ea.T * wa[None, :]) @ ea
    cov_e2_uncent = 0.5 * (cov_e2_uncent + cov_e2_uncent.T)
    cov_ood_raw = 0.5 * cov_prior + 0.5 * cov_e2_uncent
    tr_e2_uncent = max(float(np.mean(np.sum(wa[:, None] * (ea_w * ea_w), axis=0))), 0.0)
    tr_ood = 0.5 * tr_pr + 0.5 * tr_e2_uncent
    ood_amp = (float(beta2) * float(delta_eff)) ** 2 * chi_bar
    cov_t1_term2 = ood_amp * (0.65 * cov_ood_raw + 0.35 * tr_ood * ce)
    cov_t1_term2 = 0.5 * (cov_t1_term2 + cov_t1_term2.T)

    return {
        "cov_t1_raw": cov_t1_raw,
        "cov_prior": cov_prior,
        "cov_t1_v25": cov_t1_v25,
        "cov_t1_term2": cov_t1_term2,
        "chi_bar": chi_bar,
        "tr_t1_white": tr_t1,
        "tr_pr_white": tr_pr,
    }


def _calibrate_beta2_external(
    *,
    d_phys_loo: Optional[np.ndarray],
    y_w_mb: np.ndarray,
    y_w_ch: np.ndarray,
    c_exp_ch: np.ndarray,
    w_prior: np.ndarray,
    a_t2: np.ndarray,
    j_ch: np.ndarray,
    delta0: float,
    default_beta2: float = 0.50,
    min_delta_cal: float = float(DEFAULT_T1XT2_V25_MIN_DELTA_CAL),
) -> Tuple[float, str]:
    """LOO calibration of Term 2 ``beta2`` onto an external CH observable using MicroBooNE LOO ``d_phys``."""
    if d_phys_loo is None:
        return float(default_beta2), "default_no_loo_dphys"
    d_arr = np.asarray(d_phys_loo, dtype=np.float64).reshape(-1)
    n_w = int(y_w_mb.shape[0])
    if d_arr.size != n_w:
        return float(default_beta2), "fallback_len_mismatch"
    deff_arr = np.sqrt(np.maximum(d_arr * d_arr - float(delta0) ** 2, 0.0))
    if int(np.sum(deff_arr >= float(min_delta_cal))) < 3:
        return float(default_beta2), "fallback_insufficient_ood_worlds"

    ce_t = 0.5 * (np.asarray(c_exp_ch, dtype=np.float64) + np.asarray(c_exp_ch, dtype=np.float64).T)
    wv_t, _, _, _ = _build_equilibrated_whitener(ce_t)
    w_pr = np.asarray(w_prior, dtype=np.float64).reshape(-1)

    abs_errs, s1_list, chi_list, sc_list, wt_list, names_list = [], [], [], [], [], []
    for i in range(n_w):
        others = [j for j in range(n_w) if j != i]
        w_o = w_pr[others]
        w_o = w_o / max(float(np.sum(w_o)), 1e-30)
        y_mb_o = w_o @ y_w_mb[others]
        y_ch_o = w_o @ y_w_ch[others]

        g_hat_i = y_ch_o + j_ch @ (a_t2 @ (y_w_mb[i] - y_mb_o))
        err_w = wv_t(y_w_ch[i] - g_hat_i)
        err_rms = float(np.sqrt(np.mean(err_w * err_w)))

        e_o = (y_w_ch[others] - y_ch_o[None, :]) - ((y_w_mb[others] - y_mb_o[None, :]) @ a_t2.T @ j_ch.T)
        e_ow = wv_t(e_o.T).T
        g_ow = wv_t((y_w_ch[others] - y_ch_o[None, :]).T).T
        v_t1 = float(np.mean(np.sum(w_o[:, None] * (e_ow * e_ow), axis=0)))
        v_pr = max(float(np.mean(np.sum(w_o[:, None] * (g_ow * g_ow), axis=0))), 1e-12)
        chi_i = float(np.clip(v_t1 / v_pr, 0.0, 1.0))
        s_blend_i = math.sqrt(max(0.5 * v_pr + 0.5 * v_t1, 1e-12))

        abs_errs.append(err_rms)
        s1_list.append(math.sqrt(max(v_t1, 1e-12)))
        chi_list.append(chi_i)
        sc_list.append(s_blend_i)
        wt_list.append(float(w_pr[i]))
        names_list.append(f"W{i:02d}")

    cal = calibrate_term2_logfo(
        np.asarray(abs_errs, dtype=np.float64),
        np.asarray(s1_list, dtype=np.float64),
        d_arr,
        np.asarray(chi_list, dtype=np.float64),
        np.asarray(sc_list, dtype=np.float64),
        families=None,
        d0=float(delta0),
        method="rms_excess",
        sample_weights=np.asarray(wt_list, dtype=np.float64),
        delta_eff=deff_arr,
        min_delta_cal=float(min_delta_cal),
        world_names=names_list,
        min_beta2=0.10,
    )
    return float(np.clip(cal.median_beta2, 0.10, 1.50)), "loo_calibrate_term2_logfo"


def evaluate_external_ch_transfer_uq(
    *,
    obs: ExternalObservableData,
    beamline_ch: str,
    y_cent_ch: np.ndarray,
    y_worlds_ch: np.ndarray,
    j_ch: np.ndarray,
    c_bank_ch: np.ndarray,
    # MicroBooNE Track 2 training state
    y_data_mb: np.ndarray,
    c_joint_mb: np.ndarray,
    w_phys_mb: np.ndarray,
    y_cent_mb: np.ndarray,
    y_worlds_mb: np.ndarray,
    j_mb: np.ndarray,
    a_t2: np.ndarray,
    cov_alpha_t2: np.ndarray,
    r_t2: np.ndarray,
    w_local_bma: np.ndarray,
    w_ske_18ch: np.ndarray,
    delta_eff_mb: float = 0.0,
    delta0_mb: float = 0.0,
    d_phys_loo_mb: Optional[np.ndarray] = None,
    eta1: float = 0.10,
    tau0: float = 0.10,
    tension_p_threshold: float = 0.01,
    shape_subspace_t1: bool = True,
    tension_train: Optional[DatasetTensionResult] = None,
) -> Dict[str, Any]:
    """Compute Mode A (``rho = 0``) ``T1 x T2`` UQ & shift-invariant tension for MicroBooNE -> External CH.

    Evaluates:
      1. Exact Mode A standalone (``rho = 0``, zero beamline cross-covariance) predictive covariance
         propagating Track 2's ``(a_t2, cov_alpha_t2)`` onto ``J_CH``.
      2. Side-by-side comparison of ``w_local_bma`` (MicroBooNE-local ``exact_chi2_k200`` weights)
         vs ``w_ske_18ch`` (global 18-channel Fisher SKE weights) for ``T1``.
      3. Exact shift-invariant dataset-tension diagnostic (``compute_dataset_tension_diagnostic``)
         between MicroBooNE (``2609 + 2402``, ``Ar40``, BNB) and the external CH observable at
         ``rho = 0``, plus structural tension-inflated ``T1 x T2`` metrics and ``t1_inflation_trace_ratio``.
    """
    y_c = np.asarray(y_cent_ch, dtype=np.float64).reshape(obs.n_bins)
    y_w_c = np.asarray(y_worlds_ch, dtype=np.float64)
    if y_w_c.ndim != 2 or y_w_c.shape[1] != obs.n_bins:
        raise ValueError(f"y_worlds_ch shape {y_w_c.shape} incompatible with n_bins={obs.n_bins}")
    j_c_phys = np.asarray(j_ch, dtype=np.float64)
    if j_c_phys.ndim != 2 or j_c_phys.shape[0] != obs.n_bins:
        raise ValueError(f"j_ch shape {j_c_phys.shape} incompatible with n_bins={obs.n_bins}")
    cb_phys = 0.5 * (np.asarray(c_bank_ch, dtype=np.float64) + np.asarray(c_bank_ch, dtype=np.float64).T)

    # Project CH quantities into SPD Q_proj space
    q_p = obs.q_proj
    y_c_q = q_p.T @ y_c
    y_w_c_q = (q_p.T @ y_w_c.T).T
    j_c_q = q_p.T @ j_c_phys
    cb_q = 0.5 * ((q_p.T @ cb_phys @ q_p) + (q_p.T @ cb_phys @ q_p).T)
    r_c_phys = obs.y_data_1e38 - y_c
    r_c_q = obs.y_proj - y_c_q

    # MicroBooNE training residuals & linear T2 response L_T2 = J_CH @ A_T2
    r_mb = np.asarray(y_data_mb, dtype=np.float64).reshape(-1) - np.asarray(y_cent_mb, dtype=np.float64).reshape(-1)
    c_mb = 0.5 * (np.asarray(c_joint_mb, dtype=np.float64) + np.asarray(c_joint_mb, dtype=np.float64).T)
    j_mb_arr = np.asarray(j_mb, dtype=np.float64)
    a_t2_arr = np.asarray(a_t2, dtype=np.float64)
    cov_a = 0.5 * (np.asarray(cov_alpha_t2, dtype=np.float64) + np.asarray(cov_alpha_t2, dtype=np.float64).T)
    r_t2_arr = 0.5 * (np.asarray(r_t2, dtype=np.float64) + np.asarray(r_t2, dtype=np.float64).T)

    l_t2_q = j_c_q @ a_t2_arr
    cov_t2_q = 0.5 * ((j_c_q @ cov_a @ j_c_q.T) + (j_c_q @ cov_a @ j_c_q.T).T)
    cov_t2_phys = 0.5 * ((j_c_phys @ cov_a @ j_c_phys.T) + (j_c_phys @ cov_a @ j_c_phys.T).T)

    # Exact shift-invariant 2-experiment Dataset-Tension Diagnostic at rho = 0 (MicroBooNE Ar40 vs External CH).
    # Computed strictly for post-hoc telemetry; T1 inflation MUST be driven solely by causal `tension_train`!
    spec_mb = ExperimentBlockSpec(
        name="microboone_2609_2402",
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=np.asarray(y_data_mb, dtype=np.float64).reshape(-1),
        c_tot=c_mb,
        j_flux=None,
        w_phys=np.asarray(w_phys_mb, dtype=np.float64),
        unit_scale_to_1e38=1.0,
    )
    spec_ch = obs.to_experiment_block_spec(beamline=beamline_ch, channel="nu14_C12")
    pair_target = MultiExperimentRateShapeTarget.from_experiments([spec_mb, spec_ch], flux_corr_rho=0.0)
    r_pair = np.concatenate([r_mb, r_c_q], axis=0)
    j_pair = np.vstack([j_mb_arr, j_c_q])
    tension = compute_dataset_tension_diagnostic(
        pair_target,
        r_pair,
        j_pair,
        r_t2_arr,
        p_threshold=float(tension_p_threshold),
    )
    tension_train_use: Optional[DatasetTensionResult] = tension_train

    # Standalone exp_only and T2-only Mode A scores (rho = 0)
    zero_jf_ch = np.zeros((obs.ndof, 1), dtype=np.float64)
    zero_jf_mb = np.zeros((int(r_mb.size), 1), dtype=np.float64)
    zero_nu_op = np.zeros((1, int(r_mb.size)), dtype=np.float64)

    m_exp = whitened_quad_nll_and_coverage(
        r_c_q, obs.c_proj, None, residual_phys=r_c_phys, sd_pred_phys=obs.err_tot_1e38
    )
    tr_t2 = compute_same_beamline_transfer_cov(
        r_c_q,
        obs.c_proj,
        zero_jf_ch,
        c_mb,
        zero_jf_mb,
        l_t2_q,
        zero_nu_op,
        r_mb,
        np.zeros_like(obs.c_proj),
        c_bank_target=cb_q,
        rho_beam=0.0,
        l_t2_train_self=j_mb_arr @ a_t2_arr,
    )
    sd_t2_pred_phys = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + cb_phys), 1e-30))
    m_t2 = whitened_quad_nll_and_coverage(
        r_c_q, obs.c_proj, cov_t2_q + cb_q, residual_phys=r_c_phys, sd_pred_phys=sd_t2_pred_phys
    )

    # Base-world T1 residuals on CH after linear T2 transfer from MicroBooNE
    y_w_mb_arr = np.asarray(y_worlds_mb, dtype=np.float64)
    n_w_ch = int(y_w_c.shape[0])
    if y_w_mb_arr.ndim != 2 or int(y_w_mb_arr.shape[0]) != n_w_ch:
        raise ValueError(
            f"World-count mismatch between y_worlds_ch ({y_w_c.shape}) and y_worlds_mb ({y_w_mb_arr.shape})"
        )
    if np.asarray(w_local_bma).reshape(-1).size != n_w_ch or np.asarray(w_ske_18ch).reshape(-1).size != n_w_ch:
        raise ValueError(
            f"Prior weight lengths ({np.asarray(w_local_bma).size}, {np.asarray(w_ske_18ch).size}) "
            f"must match n_worlds={n_w_ch}"
        )
    e_w_q = (y_w_c_q - y_c_q[None, :]) - ((y_w_mb_arr - np.asarray(y_cent_mb)[None, :]) @ l_t2_q.T)

    # Evaluate BOTH weighting schemes: MicroBooNE-local w_local_bma vs global 18ch w_ske_18ch
    prior_variants: Dict[str, Any] = {}
    band_arrays: Dict[str, np.ndarray] = {
        "y_data": obs.y_data_1e38.copy(),
        "err_exp": obs.err_tot_1e38.copy(),
        "y_cent": y_c.copy(),
        "y_worlds": y_w_c.copy(),
        "edges": obs.edges.copy(),
        "sd_t2": np.sqrt(np.maximum(np.diag(cov_t2_phys), 0.0)),
        "sd_bank": np.sqrt(np.maximum(np.diag(cb_phys), 0.0)),
        "cov_t2_proj": cov_t2_q.copy(),
        "c_bank_proj": cb_q.copy(),
        "j_ch_phys": j_c_phys.copy(),
    }

    for w_name, w_vec in (("w_local_bma", w_local_bma), ("w_ske_18ch", w_ske_18ch)):
        wv = np.asarray(w_vec, dtype=np.float64).reshape(-1)
        act = wv > 1e-12
        if not np.any(act):
            raise ValueError(f"Weighting {w_name!r} has no active positive weights")
        w_act = wv[act] / float(np.sum(wv[act]))
        ess_w = float(1.0 / max(float(np.sum(w_act * w_act)), 1e-30))

        beta2_val, beta2_src = _calibrate_beta2_external(
            d_phys_loo=d_phys_loo_mb,
            y_w_mb=y_w_mb_arr,
            y_w_ch=y_w_c_q,
            c_exp_ch=obs.c_proj,
            w_prior=wv,
            a_t2=a_t2_arr,
            j_ch=j_c_q,
            delta0=float(delta0_mb),
        )

        # Raw un-shrunk T1 vs LW(eta1, tau0) V2.5 T1 (both in Q_proj space)
        if bool(shape_subspace_t1):
            t1_raw = compute_shape_subspace_v25_t1_cov(
                e_w_q[act],
                y_w_c_q[act],
                y_c_q,
                w_act,
                obs.c_proj,
                np.zeros_like(cb_q),
                obs.widths,
                obs.q_proj,
                delta_eff=float(delta_eff_mb),
                beta2=beta2_val,
                include_bias=True,
                shrinkage_mode="raw",
            )
            t1_lw = compute_shape_subspace_v25_t1_cov(
                e_w_q[act],
                y_w_c_q[act],
                y_c_q,
                w_act,
                obs.c_proj,
                np.zeros_like(cb_q),
                obs.widths,
                obs.q_proj,
                delta_eff=float(delta_eff_mb),
                beta2=beta2_val,
                eta1=float(eta1),
                tau0=float(tau0),
                include_bias=True,
                shrinkage_mode="fixed",
            )
        else:
            t1_raw = _build_invariant_v25_t1_cov_local(
                e_w_q[act], y_w_c_q[act], w_act, obs.c_proj, np.zeros_like(cb_q),
                delta_eff=float(delta_eff_mb), beta2=beta2_val, eta1=0.0, tau0=0.0, include_bias=True,
            )
            t1_lw = _build_invariant_v25_t1_cov_local(
                e_w_q[act], y_w_c_q[act], w_act, obs.c_proj, np.zeros_like(cb_q),
                delta_eff=float(delta_eff_mb), beta2=beta2_val, eta1=float(eta1), tau0=float(tau0), include_bias=True,
            )
        sig_t1_raw_q = 0.5 * ((t1_raw["cov_t1_v25"] + t1_raw["cov_t1_term2"]) + (t1_raw["cov_t1_v25"] + t1_raw["cov_t1_term2"]).T)
        sig_t1_lw_q = 0.5 * ((t1_lw["cov_t1_v25"] + t1_lw["cov_t1_term2"]) + (t1_lw["cov_t1_v25"] + t1_lw["cov_t1_term2"]).T)

        # Causal tension-inflated T1 (driven strictly by causal `tension_train_use`; EXACT IDENTITY when None!)
        if tension_train_use is not None:
            infl_lw = inflate_t1_cov_for_tension(
                sig_t1_lw_q,
                tension_train_use,
                j_target=j_c_q,
                cov_prior_target=t1_lw["cov_prior"],
                c_exp_target=obs.c_proj,
                chi_bar_target=float(t1_lw["chi_bar"]),
            )
            sig_t1_lw_infl_q = infl_lw["cov_t1_inflated"]
            infl_active = bool(infl_lw["inflation_active"])
            infl_trace_ratio = float(infl_lw["trace_ratio_vs_base"])
        else:
            sig_t1_lw_infl_q = sig_t1_lw_q
            infl_active = False
            infl_trace_ratio = 1.0

        # Exact Mode A (rho = 0) transfer verification via compute_same_beamline_transfer_cov
        tr_raw = compute_same_beamline_transfer_cov(
            r_c_q, obs.c_proj, zero_jf_ch, c_mb, zero_jf_mb, l_t2_q, zero_nu_op, r_mb,
            sig_t1_raw_q, c_bank_target=cb_q, rho_beam=0.0, l_t2_train_self=j_mb_arr @ a_t2_arr,
        )
        tr_lw = compute_same_beamline_transfer_cov(
            r_c_q, obs.c_proj, zero_jf_ch, c_mb, zero_jf_mb, l_t2_q, zero_nu_op, r_mb,
            sig_t1_lw_q, c_bank_target=cb_q, rho_beam=0.0, l_t2_train_self=j_mb_arr @ a_t2_arr,
        )
        tr_lw_infl = compute_same_beamline_transfer_cov(
            r_c_q, obs.c_proj, zero_jf_ch, c_mb, zero_jf_mb, l_t2_q, zero_nu_op, r_mb,
            sig_t1_lw_infl_q, c_bank_target=cb_q, rho_beam=0.0, l_t2_train_self=j_mb_arr @ a_t2_arr,
        )

        # Physical-bin uncertainty bands for plotting & marginal coverage (exact when q_proj == I!)
        sig_t1_raw_phys = q_p @ sig_t1_raw_q @ q_p.T
        sig_t1_lw_phys = q_p @ sig_t1_lw_q @ q_p.T
        sig_t1_infl_phys = q_p @ sig_t1_lw_infl_q @ q_p.T

        sd_raw_pred = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + sig_t1_raw_phys + cb_phys), 1e-30))
        sd_lw_pred = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + sig_t1_lw_phys + cb_phys), 1e-30))
        sd_infl_pred = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + sig_t1_infl_phys + cb_phys), 1e-30))

        m_raw = whitened_quad_nll_and_coverage(
            r_c_q, obs.c_proj, cov_t2_q + sig_t1_raw_q + cb_q, residual_phys=r_c_phys, sd_pred_phys=sd_raw_pred
        )
        m_lw = whitened_quad_nll_and_coverage(
            r_c_q, obs.c_proj, cov_t2_q + sig_t1_lw_q + cb_q, residual_phys=r_c_phys, sd_pred_phys=sd_lw_pred
        )
        m_infl = whitened_quad_nll_and_coverage(
            r_c_q, obs.c_proj, cov_t2_q + sig_t1_lw_infl_q + cb_q, residual_phys=r_c_phys, sd_pred_phys=sd_infl_pred
        )

        # Verify exact rho=0 zero cross-covariance & zero Mode B shift
        mode_a_lw = tr_lw["mode_a_standalone"]
        mode_b_lw = tr_lw["mode_b_beamline_calibrated"]
        rho0_mode_a_vs_b_diff = abs(float(mode_a_lw["chi2"]) - float(mode_b_lw["chi2"]))
        rho0_beam_shift_norm = float(np.linalg.norm(tr_lw["delta_y_beam_mode_b"]))

        def _pack_m(md: Dict[str, Any]) -> Dict[str, float]:
            return {
                "ndof": int(md["ndof"]),
                "chi2": float(md["chi2"]),
                "chi2_per_ndof": float(md["chi2_per_ndof"]),
                "nll": float(md["nll"]),
                "cov68_canon": float(md["cov68_canon"]),
                "cov90_canon": float(md["cov90_canon"]),
                "cov68_marginal": float(md["cov68_marginal"]),
                "cov90_marginal": float(md["cov90_marginal"]),
            }

        prior_variants[w_name] = {
            "weights": wv.tolist(),
            "ess_weights": ess_w,
            "beta2": float(beta2_val),
            "beta2_source": beta2_src,
            "chi_bar": float(t1_lw["chi_bar"]),
            "tr_t1_white": float(t1_lw["tr_t1_white"]),
            "tr_pr_white": float(t1_lw["tr_pr_white"]),
            "t1xt2_raw": _pack_m(m_raw),
            "t1xt2_lw": _pack_m(m_lw),
            "t1xt2_lw_tension_inflated": _pack_m(m_infl),
            "tension_inflation_active": infl_active,
            "t1_inflation_trace_ratio": infl_trace_ratio,
            "rho0_mode_a_vs_b_chi2_diff": float(rho0_mode_a_vs_b_diff),
            "rho0_beam_shift_l2": float(rho0_beam_shift_norm),
            "psd_vs_cross_rel_err_lw": float(mode_a_lw["psd_vs_cross_rel_err"]),
            "psd_vs_cross_rel_err_raw": float(tr_raw["mode_a_standalone"]["psd_vs_cross_rel_err"]),
            "psd_vs_cross_rel_err_infl": float(tr_lw_infl["mode_a_standalone"]["psd_vs_cross_rel_err"]),
        }

        band_arrays[f"{w_name}__sd_t1_raw"] = np.sqrt(np.maximum(np.diag(sig_t1_raw_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_t1_lw"] = np.sqrt(np.maximum(np.diag(sig_t1_lw_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_t1_infl"] = np.sqrt(np.maximum(np.diag(sig_t1_infl_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_tot_lw"] = np.sqrt(np.maximum(np.diag(cov_t2_phys + sig_t1_lw_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_tot_infl"] = np.sqrt(np.maximum(np.diag(cov_t2_phys + sig_t1_infl_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__cov_pred_lw_proj"] = tr_lw["mode_a_standalone"]["cov_pred"]
        band_arrays[f"{w_name}__cov_pred_infl_proj"] = tr_lw_infl["mode_a_standalone"]["cov_pred"]
        band_arrays[f"{w_name}__z_canon_lw"] = m_lw["z_canon"]
        band_arrays[f"{w_name}__z_canon_infl"] = m_infl["z_canon"]

    int_data = float(np.sum(obs.y_data_1e38 * obs.widths))
    int_pred = float(np.sum(y_c * obs.widths))
    tension_dict = tension.to_dict()
    tension_dict["t1_inflation_trace_ratio_local_bma"] = float(prior_variants["w_local_bma"]["t1_inflation_trace_ratio"])
    tension_dict["t1_inflation_trace_ratio_ske_18ch"] = float(prior_variants["w_ske_18ch"]["t1_inflation_trace_ratio"])
    tension_dict["tension_inflation_source"] = "tension_train" if tension_train_use is not None else "none"

    y_cent_v = np.asarray(y_c, dtype=np.float64).reshape(-1)
    y_data_raw = np.asarray(obs.y_data_1e38, dtype=np.float64).reshape(-1)
    cov_raw = np.asarray(obs.cov_tot_1e38, dtype=np.float64)
    chi2_diag_raw = float(np.sum(((y_cent_v - y_data_raw) ** 2) / np.maximum(np.diag(cov_raw), 1e-30)))
    chi2_diag_ndof = float(chi2_diag_raw / float(max(int(y_data_raw.size), 1)))
    ns_decomp: Optional[Dict[str, float]] = None
    if hasattr(obs, "norm_shape_transform"):
        try:
            ns_sc = obs.norm_shape_transform().score(y_cent_v)
            ns_decomp = {
                "chi2_nsbd": float(ns_sc["chi2_nsbd"]),
                "ndof_nsbd": int(ns_sc["ndof_nsbd"]),
                "chi2_nsbd_per_ndof": float(ns_sc["chi2_nsbd"] / max(int(ns_sc["ndof_nsbd"]), 1)),
                "chi2_norm": float(ns_sc["chi2_norm"]),
                "chi2_shape": float(ns_sc["chi2_shape"]),
                "ndof_shape": int(ns_sc["ndof_shape"]),
                "chi2_shape_per_ndof": float(ns_sc["chi2_shape"] / max(int(ns_sc["ndof_shape"]), 1)),
                "log_rate_ratio": float(ns_sc["log_rate_ratio"]),
                "sigma_log_rate": float(ns_sc["sigma_log_rate"]),
            }
        except Exception:
            ns_decomp = None

    summary = {
        "experiment": obs.experiment,
        "observable": obs.name,
        "beamline": beamline_ch,
        "rho_beamline": 0.0,
        "n_bins": obs.n_bins,
        "ndof": obs.ndof,
        "integrated_data_1e38": int_data,
        "integrated_pred_1e38": int_pred,
        "rate_ratio": int_pred / max(int_data, 1e-30),
        "exp_only": {
            "ndof": int(m_exp["ndof"]),
            "chi2": float(m_exp["chi2"]),
            "chi2_per_ndof": float(m_exp["chi2_per_ndof"]),
            "chi2_diag": chi2_diag_raw,
            "chi2_diag_per_ndof": chi2_diag_ndof,
            "full_to_diag_ratio": float(m_exp["chi2"]) / max(chi2_diag_raw, 1e-30),
            "norm_shape_decomp": ns_decomp,
            "nll": float(m_exp["nll"]),
            "cov68_canon": float(m_exp["cov68_canon"]),
            "cov90_canon": float(m_exp["cov90_canon"]),
            "cov68_marginal": float(m_exp["cov68_marginal"]),
            "cov90_marginal": float(m_exp["cov90_marginal"]),
        },
        "t2_only": {
            "ndof": int(m_t2["ndof"]),
            "chi2": float(m_t2["chi2"]),
            "chi2_per_ndof": float(m_t2["chi2_per_ndof"]),
            "nll": float(m_t2["nll"]),
            "cov68_canon": float(m_t2["cov68_canon"]),
            "cov90_canon": float(m_t2["cov90_canon"]),
            "cov68_marginal": float(m_t2["cov68_marginal"]),
            "cov90_marginal": float(m_t2["cov90_marginal"]),
            "rho0_mode_a_vs_b_chi2_diff": abs(
                float(tr_t2["mode_a_standalone"]["chi2"]) - float(tr_t2["mode_b_beamline_calibrated"]["chi2"])
            ),
        },
        "prior_variants": prior_variants,
        "dataset_tension": tension_dict,
        "tension_train": (tension_train_use.to_dict() if tension_train_use is not None else None),
        "tension_inflation_source": ("tension_train" if tension_train_use is not None else "none"),
    }
    return {"summary": summary, "arrays": band_arrays, "tension_result": tension}


__all__ = [
    "C12_MASS_GEV",
    "C12_NUCLEONS_PER_UNIT",
    "C12_PER_NUCLEON_FROM_C12",
    "CH_NUCLEONS_PER_UNIT",
    "CH_PER_NUCLEON_FROM_C12",
    "ExternalFluxSpectrum",
    "ExternalObservableData",
    "MINERVA_C12_EXCITATION_B_GEV",
    "MINERVA_C12_MAPRIME_GEV",
    "MINERVA_C12_MA_GEV",
    "MINERVA_PUBLISHED_GENERATOR_CHI2",
    "MINERVA_STV_HEADLINE_OBSERVABLES",
    "MINERVA_STV_OBSERVABLES",
    "MINERvALESTVEvaluator",
    "MODEL_E_MAX_GEV",
    "MODEL_E_MIN_GEV",
    "MUON_PDG",
    "NEUTRON_MASS_GEV",
    "PROTON_MASS_GEV",
    "PROTON_PDG",
    "T2KND280STVEvaluator",
    "T2K_PUBLISHED_GENERATOR_CHI2",
    "T2K_STV_OBSERVABLES",
    "apply_unfold_corr_floor",
    "build_norm_shape_block_transform",
    "build_wphys_nsbd_from_var_d",
    "clip_bnb_flux_support",
    "compute_shared_event_kish_cov",
    "compute_shared_event_kish_cov_from_bin_ids",
    "compute_shape_subspace_v25_t1_cov",
    "compute_stv_kinematics",
    "corr_spd_projection",
    "evaluate_external_ch_transfer_uq",
    "interpolate_ar40_spline_delta_to_grid",
    "select_cc0pi_base",
    "select_minerva_le_stv",
    "select_t2k_nd280_stv",
    "verify_nu14_p_cc0pi_null_signal",
    "whitened_quad_nll_and_coverage",
]
