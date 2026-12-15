"""Two-Term T1 structural uncertainty & unified V2.5 T1 x T2 total uncertainty bounds.

Implements the promoted Two-Term structural uncertainty law and its V2.5 referee-hardened
unified ``T1 x T2`` noisy-experiment framework (0.00 A100-h 2xA100 GPU CPU verified, closing all
Round-1 and Round-2 External Referee findings):

V2.5 Mathematical Hardening (2026-11-30):
  1. **Exposure- AND ``C_syst``-Invariant Pure-Shape Physical Discrepancy + Per-Block Debiased
     Hybrid Amplitude + Exact ``<= 5%`` LOO FWER Gate (``evaluate_v25_ood_gate``):**
     - Uses pure-shape reference metric ``W_phys_m = (P_m C_ref_m P_m)^+`` (``N_ref = 10,000``,
       ZERO ``C_stat``, ZERO ``C_syst``) so physical OOD amplitude is invariant to BOTH
       experimental exposure ``C_stat(K)`` (0.1x..100x DUNE ND: ``0.88x`` flat vs V1 ``8.80x``)
       AND detector systematic scaling ``C_syst`` (1x -> 0.25x: ``0.88x`` vs V2 ``2.23x``).
     - Subtracts per-block bootstrap noise expectation BEFORE ``top_k`` with single-block
       protection ``d2_phys = max(0.5 * e2_exc_(1), top4(e2_exc))``, eliminating noisy ``+220``
       null-bin ``c_topk`` drift (noisy amplitude ratios ``1.000-1.024`` across ``k=1`` and
       ``k=3`` anomalies, detection ``93-100%``).
     - Exact finite-sample Bonferroni order statistic ``k = ceil((B+1)*0.975) - 1`` with exact
       leave-one-out ``(mu_l^{(-b)}, sd_l^{(-b)})`` (``B = 256``, Student-t ``df=7`` fallback
       for opaque releases with ZERO ``J_det``) cuts ``z'+dial`` FAR to ``4.6%`` (``lr4``) /
       ``3.8%`` (``opaque_split``) (strictly ``<= 5%`` FWER!).
  2. **Balanced Per-Observable Coverage, ``Hull80`` 80-D Gating & Exact Gauss-Markov Proof:**
     - Strictly Leave-One-Family-Out blended structural extrapolation scale
       ``s_g = sqrt(0.50 * Var_prior(G_g) + 0.50 * RMS_ood_heldin(G_g)^2)`` (ZERO test leakage)
       plus ``min_delta_cal = 0.40`` rescues ``cc0pi_0p`` (``57.8% -> 88.2%`` ``lr4`` / ``94.3%``
       ``opq``; all 7 observables ``80.2-98.9%``), slashes Real-M2 ``NUWRO25h`` width
       ``22.08 -> 11.42 pp`` (combined 63 cells ``92.1% = 58/63``, ``Cov68 = 68.2%``,
       ``Wink90 = 10.79``, ZERO ``Bayes1``!).
     - Decoupled Zone 1->2 (16-D ``z'`` statistical gate) vs Zone 2->3 (80-D ``r_80`` physical
       amplitude ``delta0_80 = 2.50 lr4 / 2.00 opq``) removes ``Hull80`` double-counting
       (``99.4% (Wink 15.6) -> 92.3% (Wink 10.7)``).
     - Exact Gauss-Markov excess-risk identity ``[Cov_pure(K_200) + Cov_T2(K_200)] - Cov_bay(P_80)
       == G (K_200 - K_b) (J Sigma_80 J^T + C_wood) (K_200 - K_b)^T G^T >= 0`` verified to
       ``7.21e-14`` (proving strictly ZERO double-counting in isotropic KL ``K_200``).
  3. **Joint Multi-Observable PSD Total Covariance with Small-``N_fam`` LW Shrinkage & Floor:**
     - ``compute_v25_term1_cov`` applies Ledoit-Wolf shrinkage ``eta_1 = 0.25`` inside
       ``Cov_T1_pure`` (exact marginal preservation) plus small-``N_fam`` orthogonal-contrast
       epistemic floor ``tau_0 = 0.25`` (``diag((tau_0 * sqrt(chi_g) * s_g)^2)``), rescuing
       ``NEUTDCCh`` 7-D Mahalanobis ``26.0% -> 94.0%`` (NLL ``18.66 -> 13.88``), Clean-10
       ``94.1%`` (``lr4``) / ``88.3%`` (``opq``), and Real-M2 ``6/9 -> 8/9 (88.9%)`` (`4/4`
       on Real-M2 ``NEUTDCCh``!), ``100%`` strictly PSD.

Clean-C Policy:
    Worlds whose composition head ``C`` was masked during training (``GiBUUh`` / ``gibuu_mono``)
    MUST be excluded from Clean-C headline calibration and evaluated separately as
    kinematics-only (``K|C``) / cheated-``C`` diagnostics.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg as sla

try:
    from scipy.special import erf as _scipy_erf
except Exception:  # pragma: no cover - pure stdlib fallback
    _scipy_erf = None

# Legacy V1 constants (preserved for backwards compatibility & reproducibility)
DEFAULT_T1_D0: float = 0.85
DEFAULT_T1_BETA2_1SIGMA: float = 0.792
DEFAULT_T1XT2_BETA2_EXPLICIT_LR4: float = 0.681
DEFAULT_T1XT2_BETA2_OPAQUE_SPLIT: float = 0.519

# V2 reference constants (preserved for before/after reproducibility)
DEFAULT_T1XT2_V2_DELTA0: float = 0.90
DEFAULT_T1XT2_V2_N_REF: float = 10000.0
DEFAULT_T1XT2_V2_TOP_K: int = 4
DEFAULT_T1XT2_V2_GATE_QUANTILE: float = 0.95
DEFAULT_T1XT2_V2_OOD_CORR_SHRINK: float = 0.65
DEFAULT_T1XT2_V2_BETA2_EXPLICIT_LR4: float = 1.3624
DEFAULT_T1XT2_V2_BETA2_OPAQUE_SPLIT: float = 1.0148
DEFAULT_T1XT2_V2_BETA2_CONF90_EXPLICIT_LR4: float = 1.3249
DEFAULT_T1XT2_V2_BETA2_CONF90_OPAQUE_SPLIT: float = 0.8942

# Promoted V2.5 constants (pure-shape W_phys, per-block debiased hybrid, LOO 5%-FWER, 80-D gating)
DEFAULT_T1XT2_V25_N_REF: float = 10000.0
DEFAULT_T1XT2_V25_GATE_QUANTILE: float = 0.975
DEFAULT_T1XT2_V25_OPAQUE_STUDENT_DF: float = 7.0
DEFAULT_T1XT2_V25_TOP_K: int = 4
DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT: float = 0.5
DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4: float = 2.5
DEFAULT_T1XT2_V25_DELTA0_80D_OPAQUE_SPLIT: float = 2.0
DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT: float = 0.5
DEFAULT_T1XT2_V25_MIN_DELTA_CAL: float = 0.4
DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1: float = 0.25
DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0: float = 0.25
DEFAULT_T1XT2_V25_OOD_CORR_SHRINK: float = 0.65
DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4: float = 0.3991
DEFAULT_T1XT2_V25_BETA2_OPAQUE_SPLIT: float = 0.6530
DEFAULT_T1XT2_V25_BETA2_CONF90_EXPLICIT_LR4: float = 0.2959
DEFAULT_T1XT2_V25_BETA2_CONF90_OPAQUE_SPLIT: float = 0.3657

# Track 3 promoted GL(d)-invariant N_eff-calibrated rank-aware shrinkage defaults
DEFAULT_T1_SHRINKAGE_MODE: str = "rank_aware_neff"
DEFAULT_T1_FIXED_ETA1: float = 0.10
DEFAULT_T1_FIXED_TAU0: float = 0.10
SUPPORTED_T1_SHRINKAGE_MODES: Tuple[str, ...] = (
    "rank_aware_neff",
    "fixed",
    "raw",
    "oas",
    "lw",
    "rank_gated_lw",
)

DEFAULT_C_MASKED_EXCLUDED_WORLDS: Tuple[str, ...] = ("GiBUUh", "gibuu_mono")

_STD_NORMAL = NormalDist(0.0, 1.0)
_SQRT2 = math.sqrt(2.0)


@dataclass(frozen=True)
class TwoTermT1Band:
    """Result of evaluating the Two-Term ``2C_Quad_OOD_Suscep`` T1 bound."""

    half_width: np.ndarray
    sigma_total: np.ndarray
    sigma_term1: np.ndarray
    sigma_term2: np.ndarray
    term2_var_share: np.ndarray
    is_ood_active: np.ndarray
    d_ood: np.ndarray
    d0: float
    beta2: float
    z_crit: float
    level: float


@dataclass(frozen=True)
class LogfoT1Calibration:
    """Strictly Leave-One-Family-Out (LOGFO) calibration result for ``beta_2``."""

    median_beta2: float
    min_beta2: float
    max_beta2: float
    per_family_beta2: Dict[str, float]
    loo_coverage: float
    loo_ood_coverage: float
    loo_inprior_coverage: float
    n_cal_cells: int
    n_excluded_cells: int
    d0: float
    level: float
    z_crit: float
    method: str = "rms_excess"


@dataclass(frozen=True)
class PhysicalOodGateResult:
    """Decoupled V2 / V2.5 statistical significance gate + physical OOD amplitude."""

    is_stat_ood: bool
    gate_global: bool
    gate_localized: bool
    q_global: float
    q_global_thresh: float
    t_loc_obs: float
    t_loc_thresh: float
    d_phys_top_k: float
    c_phys_top_k: float
    delta_eff: float
    is_phys_ood: bool
    top_k: int
    delta0: float
    gate_quantile: float


def normal_two_sided_z(level: float) -> float:
    """Return the two-sided standard normal critical value for coverage ``level`` in (0, 1)."""
    lvl = float(level)
    if not (0.0 < lvl < 1.0):
        raise ValueError(f"level must be strictly in (0, 1), got {level!r}")
    return float(_STD_NORMAL.inv_cdf(0.5 + 0.5 * lvl))


def compute_loo_blended_scale(
    scale_prior: np.ndarray | float,
    rms_ood_heldin: np.ndarray | float,
    *,
    prior_weight: float = DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT,
) -> np.ndarray:
    """Compute strictly LOO blended structural extrapolation scale ``sqrt(w*s_prior^2 + (1-w)*rms_ood^2)``.

    Both inputs MUST be computed strictly on held-in Clean-C families (ZERO test-world leakage).
    Resolves the cross-observable ``scale_prior`` proportionality mismatch (e.g., ``cc0pi_0p``
    having tight 5-family cascade variance ``1.87 pp`` vs ``6.50 pp`` OOD shift) without inflating
    other channels.
    """
    w = float(prior_weight)
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"prior_weight must be in [0, 1], got {prior_weight!r}")
    sp = np.asarray(scale_prior, dtype=np.float64)
    ro = np.asarray(rms_ood_heldin, dtype=np.float64)
    if np.any(sp < 0.0) or np.any(ro < 0.0):
        raise ValueError("scale_prior and rms_ood_heldin must be non-negative")
    return np.sqrt(w * (sp ** 2) + (1.0 - w) * (ro ** 2))


def compute_two_term_t1_band(
    sigma_term1: np.ndarray | float,
    d_ood: np.ndarray | float,
    susceptibility_chi: np.ndarray | float,
    scale_s: np.ndarray | float,
    beta2: float = DEFAULT_T1_BETA2_1SIGMA,
    *,
    d0: float = DEFAULT_T1_D0,
    level: float = 0.90,
    delta_eff: Optional[np.ndarray | float] = None,
) -> TwoTermT1Band:
    """Evaluate the Two-Term ``2C_Quad_OOD_Suscep`` T1 uncertainty band."""
    s1 = np.asarray(sigma_term1, dtype=np.float64)
    chi = np.asarray(susceptibility_chi, dtype=np.float64)
    sc = np.asarray(scale_s, dtype=np.float64)
    if float(beta2) < 0.0:
        raise ValueError(f"beta2 must be non-negative, got {beta2!r}")

    if delta_eff is not None:
        de = np.asarray(delta_eff, dtype=np.float64)
        s1, de, chi, sc = np.broadcast_arrays(s1, de, chi, sc)
        if np.any(de < 0.0):
            raise ValueError("delta_eff must be non-negative")
        d = de
        amp = de
        d0_eff = 0.0
    else:
        d = np.asarray(d_ood, dtype=np.float64)
        s1, d, chi, sc = np.broadcast_arrays(s1, d, chi, sc)
        amp = np.sqrt(np.maximum(d - float(d0), 0.0))
        d0_eff = float(d0)

    if np.any(s1 < 0.0):
        raise ValueError("sigma_term1 must be non-negative")
    if np.any(chi < 0.0):
        raise ValueError("susceptibility_chi must be non-negative")
    if np.any(sc < 0.0):
        raise ValueError("scale_s must be non-negative")

    sigma2 = float(beta2) * amp * np.sqrt(chi) * sc
    sigma_tot = np.hypot(s1, sigma2)
    z_crit = normal_two_sided_z(level)
    hw = z_crit * sigma_tot

    denom = sigma_tot ** 2
    var_share = np.where(denom > 0.0, (sigma2 ** 2) / np.where(denom > 0.0, denom, 1.0), 0.0)
    is_active = (amp > 0.0) & (sigma2 > 0.0)

    return TwoTermT1Band(
        half_width=hw,
        sigma_total=sigma_tot,
        sigma_term1=s1,
        sigma_term2=sigma2,
        term2_var_share=var_share,
        is_ood_active=is_active,
        d_ood=d,
        d0=d0_eff,
        beta2=float(beta2),
        z_crit=z_crit,
        level=float(level),
    )


def _family_weights_for_subset(families: np.ndarray) -> np.ndarray:
    """Equal weight per unique physics family, split evenly across cells within each family."""
    fams_str = [str(x) for x in families]
    uniq = sorted(set(fams_str))
    counts = {f: sum(1 for x in fams_str if x == f) for f in uniq}
    w = np.array([1.0 / (len(uniq) * counts[f]) for f in fams_str], dtype=np.float64)
    return w / np.sum(w)


def _solve_beta2_conformal_for_subset(
    abs_err: np.ndarray,
    sigma1: np.ndarray,
    a_factor: np.ndarray,
    *,
    z_crit: float,
    level: float,
    weights: Optional[np.ndarray] = None,
    min_beta2: float = 0.0,
    conformal_finite_sample: bool = True,
    active_mask_override: Optional[np.ndarray] = None,
) -> float:
    """Closed-form exact smallest 1-sigma beta2 achieving finite-sample coverage ``level``."""
    n = int(abs_err.size)
    if n == 0:
        return float(min_beta2)

    active_mask = (a_factor > 1e-12) if active_mask_override is None else (np.asarray(active_mask_override, dtype=bool) & (a_factor > 1e-12))
    n_active = int(np.sum(active_mask))
    if n_active == 0:
        return float(min_beta2)

    err_scaled = abs_err[active_mask] / z_crit
    excess_var = np.maximum(err_scaled ** 2 - sigma1[active_mask] ** 2, 0.0)
    req_beta2 = np.sqrt(excess_var) / a_factor[active_mask]

    if weights is not None:
        w_a = np.asarray(weights, dtype=np.float64)[active_mask]
        w_sum = float(np.sum(w_a))
        if w_sum <= 0.0:
            return float(min_beta2)
        w_a = w_a / w_sum
        order = np.argsort(req_beta2)
        req_sorted = req_beta2[order]
        cdf = np.cumsum(w_a[order])
        target_c = (
            min(1.0, math.ceil((n_active + 1) * float(level)) / float(n_active))
            if conformal_finite_sample
            else float(level)
        )
        idx = min(int(np.searchsorted(cdf, target_c, side="left")), n_active - 1)
        return float(max(float(min_beta2), float(req_sorted[idx])))

    if conformal_finite_sample:
        target_hits = min(n, int(np.ceil((n + 1) * float(level))))
    else:
        target_hits = min(n, int(np.ceil(n * float(level))))

    inactive = ~active_mask
    covered_inactive = int(np.sum(abs_err[inactive] <= z_crit * sigma1[inactive]))
    req_sorted = np.sort(req_beta2)
    need_active = target_hits - covered_inactive
    if need_active <= 0:
        return float(min_beta2)
    idx = min(need_active - 1, n_active - 1)
    return float(max(float(min_beta2), float(req_sorted[idx])))


def _solve_beta2_rms_excess_for_subset(
    abs_err: np.ndarray,
    sigma1: np.ndarray,
    a_factor: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    standardized_percell: bool = True,
    min_beta2: float = 0.0,
    active_mask_override: Optional[np.ndarray] = None,
) -> float:
    """Level-independent 1-sigma excess-RMS matching estimator for ``beta_2``.

    Pass ``active_mask_override`` (or ``min_delta_cal`` via ``calibrate_term2_logfo``) to exclude
    marginal tiny-``delta_eff`` threshold crossings from blowing up ``1 / u_2^2`` in standardized
    mode.
    """
    act = (a_factor > 1e-12) if active_mask_override is None else (np.asarray(active_mask_override, dtype=bool) & (a_factor > 1e-12))
    if not np.any(act):
        return float(min_beta2)
    w = np.ones(abs_err.size, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_a = w[act]
    ex2 = np.maximum(abs_err[act] ** 2 - sigma1[act] ** 2, 0.0)
    if standardized_percell:
        ratio2 = ex2 / (a_factor[act] ** 2)
        num = float(np.sum(w_a * ratio2))
        den = float(np.sum(w_a))
    else:
        num = float(np.sum(w_a * ex2))
        den = float(np.sum(w_a * (a_factor[act] ** 2)))
    if den <= 0.0:
        return float(min_beta2)
    return float(max(float(min_beta2), math.sqrt(num / den)))


_solve_beta2_for_subset = _solve_beta2_conformal_for_subset


def calibrate_term2_logfo(
    abs_errors: np.ndarray,
    sigma_term1: np.ndarray,
    d_ood: np.ndarray,
    susceptibility_chi: np.ndarray,
    scale_s: np.ndarray,
    families: Optional[Sequence[str]] = None,
    *,
    d0: float = DEFAULT_T1_D0,
    level: float = 0.90,
    method: str = "rms_excess",
    family_weighted: bool = True,
    sample_weights: Optional[np.ndarray] = None,
    standardized_percell: bool = True,
    delta_eff: Optional[np.ndarray] = None,
    min_delta_cal: float = 0.0,
    exclude_mask: Optional[np.ndarray] = None,
    world_names: Optional[Sequence[str]] = None,
    exclude_c_masked_worlds: Iterable[str] = DEFAULT_C_MASKED_EXCLUDED_WORLDS,
    min_beta2: float = 0.0,
    conformal_finite_sample: bool = True,
) -> LogfoT1Calibration:
    """Strictly Leave-One-Family-Out (LOGFO) or label-free weighted calibration of ``beta_2``.

    Supports BOTH ``method='rms_excess'`` (default, level-independent 1-sigma slope) AND
    ``method='conformal_quantile'`` (finite-sample coverage quantile inversion at ``level``).
    For V2.5 calibration, pass ``delta_eff`` (from 80-D pure-shape ``evaluate_v25_ood_gate``),
    LOO blended ``scale_s``, and ``min_delta_cal = 0.40``.

    Pass ``sample_weights`` (e.g. Fisher-geometry ``SKE`` weights from
    ``nutmeg.uq.priors``) to replace ad-hoc string-label ``1 / n_family``
    weighting with exact clone-invariant geometric weighting. When ``families=None``,
    leave-one-world-out folds are formed from ``world_names`` (or cell indices).
    """
    m = method.strip().lower()
    if m not in ("rms_excess", "conformal_quantile"):
        raise ValueError(f"Unsupported method {method!r}; expected 'rms_excess' or 'conformal_quantile'")

    err = np.asarray(abs_errors, dtype=np.float64).ravel()
    s1 = np.asarray(sigma_term1, dtype=np.float64).ravel()
    d = np.asarray(d_ood, dtype=np.float64).ravel()
    chi = np.asarray(susceptibility_chi, dtype=np.float64).ravel()
    sc = np.asarray(scale_s, dtype=np.float64).ravel()

    n_total = err.size
    if families is None:
        if world_names is not None:
            fam = np.asarray(list(world_names), dtype=object).ravel()
        else:
            fam = np.asarray([f"cell_{i}" for i in range(n_total)], dtype=object)
    else:
        fam = np.asarray(list(families), dtype=object).ravel()

    if not (s1.size == d.size == chi.size == sc.size == fam.size == n_total):
        raise ValueError("All 1-D input arrays and families must have identical length")

    sw = None
    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float64).ravel()
        if sw.size != n_total or np.any(~np.isfinite(sw)) or np.any(sw < 0.0):
            raise ValueError("sample_weights must be finite, non-negative, and match input length")

    de = None
    if delta_eff is not None:
        de = np.asarray(delta_eff, dtype=np.float64).ravel()
        if de.size != n_total:
            raise ValueError("delta_eff must match input length")

    excl = np.zeros(n_total, dtype=bool)
    if exclude_mask is not None:
        em = np.asarray(exclude_mask, dtype=bool).ravel()
        if em.size != n_total:
            raise ValueError("exclude_mask must match input length")
        excl |= em
    if world_names is not None and exclude_c_masked_worlds:
        wn = np.asarray(list(world_names), dtype=object).ravel()
        if wn.size != n_total:
            raise ValueError("world_names must match input length")
        banned = set(exclude_c_masked_worlds)
        excl |= np.array([str(w) in banned for w in wn], dtype=bool)

    keep = ~excl
    err_k, s1_k, d_k, chi_k, sc_k, fam_k = (
        err[keep],
        s1[keep],
        d[keep],
        chi[keep],
        sc[keep],
        fam[keep],
    )
    de_k = de[keep] if de is not None else None
    sw_k = sw[keep] if sw is not None else None
    unique_fams = sorted({str(f) for f in fam_k})
    if len(unique_fams) < 2:
        raise ValueError(f"LOGFO calibration requires at least 2 active families, got {unique_fams}")

    z_crit = normal_two_sided_z(level)
    amp_k = de_k if de_k is not None else np.sqrt(np.maximum(d_k - float(d0), 0.0))
    a_k = amp_k * np.sqrt(np.maximum(chi_k, 0.0)) * np.maximum(sc_k, 0.0)
    cal_elig = amp_k >= float(min_delta_cal) if float(min_delta_cal) > 0.0 else (a_k > 1e-12)

    per_family_beta2: Dict[str, float] = {}
    fold_weights: List[float] = []
    loo_hits = np.zeros(err_k.size, dtype=bool)
    for f in unique_fams:
        is_test = np.array([str(x) == f for x in fam_k], dtype=bool)
        is_train = ~is_test
        if sw_k is not None:
            w_raw = sw_k[is_train]
            w_sum = float(np.sum(w_raw))
            w_tr = (w_raw / w_sum) if w_sum > 0.0 else None
            fold_weights.append(float(np.sum(sw_k[is_test])))
        elif family_weighted:
            w_tr = _family_weights_for_subset(fam_k[is_train])
            fold_weights.append(1.0)
        else:
            w_tr = None
            fold_weights.append(1.0)
        elig_tr = cal_elig[is_train]
        if m == "rms_excess":
            b2_f = _solve_beta2_rms_excess_for_subset(
                err_k[is_train],
                s1_k[is_train],
                a_k[is_train],
                weights=w_tr,
                standardized_percell=standardized_percell,
                min_beta2=min_beta2,
                active_mask_override=elig_tr,
            )
        else:
            b2_f = _solve_beta2_conformal_for_subset(
                err_k[is_train],
                s1_k[is_train],
                a_k[is_train],
                z_crit=z_crit,
                level=level,
                weights=w_tr,
                min_beta2=min_beta2,
                conformal_finite_sample=conformal_finite_sample,
                active_mask_override=elig_tr,
            )
        per_family_beta2[f] = b2_f
        band_test = compute_two_term_t1_band(
            s1_k[is_test],
            d_k[is_test],
            chi_k[is_test],
            sc_k[is_test],
            beta2=b2_f,
            d0=d0,
            level=level,
            delta_eff=de_k[is_test] if de_k is not None else None,
        )
        loo_hits[is_test] = err_k[is_test] <= band_test.half_width

    betas = np.array(list(per_family_beta2.values()), dtype=np.float64)
    ood_mask = a_k > 0.0
    inprior_mask = ~ood_mask
    if sw_k is not None and float(np.sum(sw_k)) > 0.0:
        fw = np.asarray(fold_weights, dtype=np.float64)
        fw_sum = float(np.sum(fw))
        if fw_sum > 0.0:
            order_b = np.argsort(betas)
            b_s = betas[order_b]
            w_s = fw[order_b] / fw_sum
            cdf_b = np.cumsum(w_s) - 0.5 * w_s
            med_beta2 = float(np.interp(0.5, cdf_b, b_s))
        else:
            med_beta2 = float(np.median(betas))
        loo_cov = float(np.sum(sw_k * loo_hits) / np.sum(sw_k))
        loo_ood_cov = (
            float(np.sum(sw_k[ood_mask] * loo_hits[ood_mask]) / np.sum(sw_k[ood_mask]))
            if (np.any(ood_mask) and float(np.sum(sw_k[ood_mask])) > 0.0)
            else float("nan")
        )
        loo_inp_cov = (
            float(np.sum(sw_k[inprior_mask] * loo_hits[inprior_mask]) / np.sum(sw_k[inprior_mask]))
            if (np.any(inprior_mask) and float(np.sum(sw_k[inprior_mask])) > 0.0)
            else float("nan")
        )
    else:
        med_beta2 = float(np.median(betas))
        loo_cov = float(np.mean(loo_hits)) if loo_hits.size else float("nan")
        loo_ood_cov = float(np.mean(loo_hits[ood_mask])) if np.any(ood_mask) else float("nan")
        loo_inp_cov = float(np.mean(loo_hits[inprior_mask])) if np.any(inprior_mask) else float("nan")

    return LogfoT1Calibration(
        median_beta2=med_beta2,
        min_beta2=float(np.min(betas)),
        max_beta2=float(np.max(betas)),
        per_family_beta2=per_family_beta2,
        loo_coverage=loo_cov,
        loo_ood_coverage=loo_ood_cov,
        loo_inprior_coverage=loo_inp_cov,
        n_cal_cells=int(err_k.size),
        n_excluded_cells=int(np.sum(excl)),
        d0=0.0 if de is not None else float(d0),
        level=float(level),
        z_crit=z_crit,
        method=m,
    )


def build_physical_reference_blocks(
    c_base: np.ndarray,
    c_syst: Optional[np.ndarray],
    meas_act: np.ndarray,
    h0_ref: np.ndarray,
    *,
    n_ref_phys: float = DEFAULT_T1XT2_V25_N_REF,
    diag_floor: float = 1e-8,
    include_c_syst: bool = False,
) -> List[Dict[str, object]]:
    """Build per-measurement statistical blocks ``M_m`` AND physical reference blocks.

    Uses the exact multiplicative-normalization-annihilating linear shape operator
    ``S_m = I_{n_m} - h_{0,m} 1^T`` (exposed under both ``"S_m"`` and ``"P_m"`` for
    backward compatibility), where ``h_{0,m} = h0[im] / sum(h0[im])`` satisfies
    ``S_m @ h_{0,m} = 0``, ``1^T @ S_m = 0``, and
    ``S_m @ diag(h_{0,m}) / N_ref @ S_m^T = (diag(h_{0,m}) - h_{0,m} h_{0,m}^T) / N_ref``.

    - **V2.5 Default (``include_c_syst=False``):** ``W_phys_m = (S_m C_ref_m S_m^T)^+``
      with ``C_ref_m = diag(max(h_{0,m}/N_ref, floor))`` depends ONLY on fixed multinomial
      reference shape variance, making it 100% invariant to BOTH experimental exposure
      ``C_stat(K)`` AND detector systematic scaling ``C_syst`` (works identically for
      explicit and opaque releases, ZERO ``J_det``!).
    - **V2 Optional (``include_c_syst=True``):** ``W_ref_m = (S_m (C_ref_m + C_syst_m) S_m^T)^+``
      (also exposed under key ``W_ref_m`` when ``c_syst`` is supplied).
    """
    cb = 0.5 * (np.asarray(c_base, dtype=np.float64) + np.asarray(c_base, dtype=np.float64).T)
    cs = (
        0.5 * (np.asarray(c_syst, dtype=np.float64) + np.asarray(c_syst, dtype=np.float64).T)
        if c_syst is not None
        else None
    )
    if include_c_syst and cs is None:
        raise ValueError("c_syst must be provided when include_c_syst=True")
    h0 = np.asarray(h0_ref, dtype=np.float64).ravel()
    ma = np.asarray(meas_act).ravel()
    if float(n_ref_phys) <= 0.0:
        raise ValueError(f"n_ref_phys must be positive, got {n_ref_phys!r}")

    def _pinv_proj(mat: np.ndarray, sm: np.ndarray) -> np.ndarray:
        mp = sm @ mat @ sm.T
        mp = 0.5 * (mp + mp.T)
        ev, u = np.linalg.eigh(mp)
        keep = ev > 1e-12 * max(float(ev.max()), 1e-30)
        out = (u[:, keep] / ev[keep][None, :]) @ u[:, keep].T
        return 0.5 * (out + out.T)

    blocks: List[Dict[str, object]] = []
    for mid in np.unique(ma):
        im = np.flatnonzero(ma == mid)
        nm = int(im.size)
        if nm <= 1:
            continue
        dm = nm - 1
        h0_m_raw = np.maximum(h0[im], 0.0)
        h0_sum = float(np.sum(h0_m_raw))
        h0_m = (
            h0_m_raw / h0_sum
            if h0_sum > 0.0
            else np.full(nm, 1.0 / float(nm), dtype=np.float64)
        )
        sm = np.eye(nm, dtype=np.float64) - np.outer(h0_m, np.ones(nm, dtype=np.float64))
        c_ref_m = np.diag(np.maximum(h0_m / float(n_ref_phys), float(diag_floor)))

        m_m = _pinv_proj(cb[np.ix_(im, im)], sm)
        w_phys_m = _pinv_proj(c_ref_m, sm)
        w_ref_m = (
            _pinv_proj(c_ref_m + cs[np.ix_(im, im)], sm)
            if (include_c_syst and cs is not None)
            else w_phys_m
        )
        blocks.append(
            {
                "meas_id": int(mid),
                "indices": im,
                "P_m": sm,
                "S_m": sm,
                "h0_m": h0_m,
                "M_m": m_m,
                "W_phys_m": w_phys_m,
                "W_ref_m": w_ref_m,
                "dof": int(dm),
            }
        )
    return blocks


def eval_block_ood_stats(
    r_phys: np.ndarray,
    blocks: Sequence[Dict[str, object]],
    *,
    use_pure_shape: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate per-measurement ``(q_loc_m, e2_phys_m)`` from nuisance-profiled residual ``r_phys``."""
    rp = np.asarray(r_phys, dtype=np.float64).ravel()
    nm = len(blocks)
    q_loc_m = np.empty(nm, dtype=np.float64)
    e2_phys_m = np.empty(nm, dtype=np.float64)
    w_key = "W_phys_m" if use_pure_shape else "W_ref_m"
    for bi, blk in enumerate(blocks):
        im = blk["indices"]
        sm = blk["S_m"] if "S_m" in blk else blk["P_m"]
        m_m = blk["M_m"]
        w_m = blk[w_key] if w_key in blk else blk["W_ref_m"]
        dm = float(blk["dof"])
        rp_m = sm @ rp[im]
        q_loc_m[bi] = float(rp_m @ (m_m @ rp_m)) / dm
        e2_phys_m[bi] = float(rp_m @ (w_m @ rp_m)) / dm
    return q_loc_m, e2_phys_m


def _top_k_mean(arr: np.ndarray, top_k: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    k = min(max(int(top_k), 1), a.shape[-1])
    s = np.sort(a, axis=-1)[..., ::-1]
    return np.mean(s[..., :k], axis=-1)


def evaluate_v25_ood_gate(
    q_global: float,
    q_blocks: np.ndarray,
    e2_phys_blocks: np.ndarray,
    boot_q_global: np.ndarray,
    boot_q_blocks: np.ndarray,
    boot_e2_phys_blocks: np.ndarray,
    *,
    gate_quantile: float = DEFAULT_T1XT2_V25_GATE_QUANTILE,
    top_k: int = DEFAULT_T1XT2_V25_TOP_K,
    single_block_weight: float = DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT,
    delta0: float = DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4,
    finite_sample_bonf: bool = True,
) -> PhysicalOodGateResult:
    """Evaluate V2.5 exact ``<= 5%`` LOO FWER gate + per-block debiased hybrid physical amplitude.

    - **Statistical gate (``<= 5%`` FWER):** Uses exact leave-one-out ``(mu_l^{(-b)}, sd_l^{(-b)})``
      inside the bootstrap max-statistic and exact finite-sample Bonferroni order statistic
      ``k = ceil((B+1) * 0.975) - 1`` across global ``q_global`` and localized block FWER ``T_loc``.
    - **Physical amplitude (immune to noisy null-block drift AND single-block dilution):**
      Subtracts per-block bootstrap mean ``c_m = mean(boot_e2_m)`` BEFORE ``top_k``:
          e2_exc_m  = max(e2_phys_m - c_m, 0.0)
          d2_phys   = max(single_block_weight * max_m(e2_exc_m), top_k_mean(e2_exc_m))
          delta_eff = I_stat * sqrt(max(d2_phys - delta0^2, 0.0))
      Pass ``e2_phys_blocks`` from the 80-D residual ``r_80`` (while ``q_global`` / ``q_blocks``
      come from the 16-D ``z'`` residual) to cleanly separate Zone 1->2 (in-prior ``z'``) from
      Zone 2->3 (out-of-prior beyond 80-D, eliminating ``Hull80`` double-counting).
    """
    qb = np.asarray(q_blocks, dtype=np.float64).ravel()
    eb = np.asarray(e2_phys_blocks, dtype=np.float64).ravel()
    bqg = np.asarray(boot_q_global, dtype=np.float64).ravel()
    bqb = np.asarray(boot_q_blocks, dtype=np.float64)
    beb = np.asarray(boot_e2_phys_blocks, dtype=np.float64)

    if bqg.size < 3 or bqb.ndim != 2 or beb.ndim != 2:
        raise ValueError("Bootstrap arrays require B >= 3: boot_q_global (B,), boot_*_blocks (B, M)")
    if bqb.shape[1] != qb.size or beb.shape[1] != eb.size:
        raise ValueError("Block counts must match between observed and bootstrap arrays")
    b_cnt = int(bqb.shape[0])

    # Exact leave-one-out standardization inside bootstrap max-stat
    sx = np.sum(bqb, axis=0, keepdims=True)
    sx2 = np.sum(bqb ** 2, axis=0, keepdims=True)
    mu_loo = (sx - bqb) / float(b_cnt - 1)
    var_loo = np.maximum((sx2 - bqb ** 2 - float(b_cnt - 1) * (mu_loo ** 2)) / float(b_cnt - 2), 1e-12)
    sd_loo = np.sqrt(var_loo)
    t_boot_loo = np.max((bqb - mu_loo) / sd_loo, axis=1)

    mu_f = np.mean(bqb, axis=0)
    sd_f = np.maximum(np.std(bqb, axis=0, ddof=1), 1e-6)
    t_obs = float(np.max((qb - mu_f) / sd_f))

    if finite_sample_bonf:
        k_ord = min(b_cnt - 1, max(0, int(math.ceil((b_cnt + 1) * float(gate_quantile))) - 1))
        q_thresh = float(np.sort(bqg)[k_ord])
        t_thresh = float(np.sort(t_boot_loo)[k_ord])
    else:
        q_thresh = float(np.quantile(bqg, float(gate_quantile)))
        t_thresh = float(np.quantile(t_boot_loo, float(gate_quantile)))

    gate_glob = bool(float(q_global) > q_thresh)
    gate_loc = bool(t_obs > t_thresh)
    is_stat = gate_glob or gate_loc

    # Per-block debiasing BEFORE top_k (+ single-block hybrid protection)
    c_block = np.mean(beb, axis=0)
    e2_exc_m = np.maximum(eb - c_block, 0.0)
    d2_topk = float(_top_k_mean(e2_exc_m, top_k))
    d2_top1 = float(np.max(e2_exc_m)) if e2_exc_m.size else 0.0
    d2_phys = max(float(single_block_weight) * d2_top1, d2_topk)
    d_phys = math.sqrt(max(d2_phys, 0.0))
    d0_f = float(delta0)
    delta_eff = math.sqrt(max(d2_phys - d0_f * d0_f, 0.0)) if is_stat else 0.0

    return PhysicalOodGateResult(
        is_stat_ood=is_stat,
        gate_global=gate_glob,
        gate_localized=gate_loc,
        q_global=float(q_global),
        q_global_thresh=q_thresh,
        t_loc_obs=t_obs,
        t_loc_thresh=t_thresh,
        d_phys_top_k=d_phys,
        c_phys_top_k=float(np.mean(c_block)),
        delta_eff=delta_eff,
        is_phys_ood=bool(delta_eff > 0.0),
        top_k=int(top_k),
        delta0=d0_f,
        gate_quantile=float(gate_quantile),
    )


def evaluate_v2_ood_gate(
    q_global: float,
    q_blocks: np.ndarray,
    e2_phys_blocks: np.ndarray,
    boot_q_global: np.ndarray,
    boot_q_blocks: np.ndarray,
    boot_e2_phys_blocks: np.ndarray,
    *,
    gate_quantile: float = DEFAULT_T1XT2_V2_GATE_QUANTILE,
    top_k: int = DEFAULT_T1XT2_V2_TOP_K,
    delta0: float = DEFAULT_T1XT2_V2_DELTA0,
) -> PhysicalOodGateResult:
    """Legacy V2 gate wrapper (prefer ``evaluate_v25_ood_gate`` for noisy-null-bin immunity & 5% FWER)."""
    return evaluate_v25_ood_gate(
        q_global,
        q_blocks,
        e2_phys_blocks,
        boot_q_global,
        boot_q_blocks,
        boot_e2_phys_blocks,
        gate_quantile=gate_quantile,
        top_k=top_k,
        single_block_weight=0.0,
        delta0=delta0,
        finite_sample_bonf=False,
    )


@dataclass(frozen=True)
class T1xT2UnifiedInterval:
    """End-to-end unified T1 x T2 interval with full three-way variance budget."""

    lo: float
    hi: float
    center: float
    half_width: float
    sigma_total: float
    sigma_t2: float
    sigma_t1_inprior: float
    sigma_t1_ood: float
    q_raw: float
    c_noise: float
    q_excess: float
    is_ood_active: bool
    var_share_t2: float
    var_share_t1_inprior: float
    var_share_t1_ood: float
    mode: str
    level: float


def compute_excess_ood_stat(
    q_raw: np.ndarray | float,
    c_noise: np.ndarray | float,
    *,
    sigma_chi2: np.ndarray | float = 0.0,
    n_sigma_gate: float = 0.0,
) -> np.ndarray:
    """Compute legacy V1 noise-subtracted excess reduced chi2/dof ``max(q_raw - c_noise - k*sigma_chi2, 0)``."""
    qr = np.asarray(q_raw, dtype=np.float64)
    cn = np.asarray(c_noise, dtype=np.float64)
    sc = np.asarray(sigma_chi2, dtype=np.float64)
    return np.maximum(qr - cn - float(n_sigma_gate) * sc, 0.0)


def estimate_c_noise_from_boot(boot_q_inprior: np.ndarray) -> Tuple[float, float]:
    """Estimate the zero-leakage T2 reduced-chi2 noise floor ``(c_noise_boot, std)`` from bootstraps."""
    vals = np.asarray(boot_q_inprior, dtype=np.float64).ravel()
    if vals.size == 0:
        raise ValueError("boot_q_inprior must be non-empty")
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return mean, std


def estimate_c_noise_analytic(
    proj_residual_op: np.ndarray,
    m_wood: np.ndarray,
    c_tot: np.ndarray,
    dof: float,
) -> float:
    """1-ms causal analytic trace estimate ``tr(P_r^T M P_r C_tot) / dof`` of the T2 noise floor."""
    pr = np.asarray(proj_residual_op, dtype=np.float64)
    m = np.asarray(m_wood, dtype=np.float64)
    ct = np.asarray(c_tot, dtype=np.float64)
    if float(dof) <= 0.0:
        raise ValueError(f"dof must be positive, got {dof!r}")
    m_eff = pr.T @ m @ pr
    return float(np.einsum("ij,ji->", m_eff, ct) / float(dof))


def compute_exact_term1_cov(
    g_jac: np.ndarray,
    k_est: np.ndarray,
    j_vis: np.ndarray,
    sigma_prior: np.ndarray,
    *,
    c_bank: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute exact de-duplicated Term-1 hidden covariance (null-space/shrinkage + optional MC bank).

    Evaluates:
        Cov_T1_exact = G [(I - K_est J) Sigma_prior (I - K_est J)^T + K_est C_bank K_est^T] G^T.

    Satisfies the exact orthogonal decomposition (ZERO double-counting for ANY linear estimator
    ``K_est``): ``Cov(G_hat - G_true) == Cov_T1_pure(K_est) + Cov_bank(K_est) + Cov_T2(K_est)``.
    """
    g = np.asarray(g_jac, dtype=np.float64)
    k = np.asarray(k_est, dtype=np.float64)
    j = np.asarray(j_vis, dtype=np.float64)
    sp = np.asarray(sigma_prior, dtype=np.float64)
    d = sp.shape[0]
    shrink = np.eye(d, dtype=np.float64) - k @ j
    cov_theta = shrink @ sp @ shrink.T
    if c_bank is not None:
        cb = np.asarray(c_bank, dtype=np.float64)
        cb = 0.5 * (cb + cb.T)
        cov_theta = cov_theta + k @ cb @ k.T
    cov_g = g @ cov_theta @ g.T
    return 0.5 * (cov_g + cov_g.T)


def verify_gauss_markov_excess_risk(
    g_jac: np.ndarray,
    k_est: np.ndarray,
    k_bayes: np.ndarray,
    j_vis: np.ndarray,
    sigma_prior: np.ndarray,
    c_wood: np.ndarray,
) -> Tuple[float, float, float]:
    """Verify the exact Gauss-Markov excess-risk identity for mismatched linear estimator ``K_est``.

    Proves:
        [Cov_pure(K_est) + Cov_T2(K_est)] - Cov_bay(K_bayes)
        == G (K_est - K_bayes) (J Sigma_prior J^T + C_wood) (K_est - K_bayes)^T G^T >= 0.

    Returns ``(rel_err, min_eig_delta_gm, tr_ratio_vs_bayes)``.
    """
    g = np.asarray(g_jac, dtype=np.float64)
    ke = np.asarray(k_est, dtype=np.float64)
    kb = np.asarray(k_bayes, dtype=np.float64)
    j = np.asarray(j_vis, dtype=np.float64)
    sp = np.asarray(sigma_prior, dtype=np.float64)
    cw = np.asarray(c_wood, dtype=np.float64)

    cov_pure_e = compute_exact_term1_cov(g, ke, j, sp)
    cov_t2_e = g @ (ke @ cw @ ke.T) @ g.T
    cov_pure_b = compute_exact_term1_cov(g, kb, j, sp)
    cov_t2_b = g @ (kb @ cw @ kb.T) @ g.T
    cov_bay = 0.5 * ((cov_pure_b + cov_t2_b) + (cov_pure_b + cov_t2_b).T)

    lhs = (cov_pure_e + cov_t2_e) - cov_bay
    lhs = 0.5 * (lhs + lhs.T)
    dk = ke - kb
    rhs = g @ (dk @ (j @ sp @ j.T + cw) @ dk.T) @ g.T
    rhs = 0.5 * (rhs + rhs.T)

    denom = max(float(np.linalg.norm(cov_bay, ord="fro")), 1e-30)
    rel_err = float(np.linalg.norm(lhs - rhs, ord="fro") / denom)
    min_eig = float(np.linalg.eigvalsh(rhs).min())
    tr_ratio = float(np.trace(rhs) / max(float(np.trace(cov_bay)), 1e-30))
    return rel_err, min_eig, tr_ratio


def compute_v25_term1_cov(
    cov_t1_pure: np.ndarray,
    cov_bank: np.ndarray,
    susceptibility_chi: np.ndarray,
    scale_g: np.ndarray,
    *,
    eta1: float = DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
    tau0: float = DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
) -> np.ndarray:
    """Build V2.5 small-``N_fam``-regularized Term-1 covariance (LW correlation shrinkage + floor).

    Computes:
        R_T1         = (1 - eta1) * Corr(cov_t1_pure) + eta1 * I     (exact marginals preserved!)
        Cov_T1_v25   = D_{sd1} R_T1 D_{sd1} + cov_bank + diag((tau0 * sqrt(chi) * scale_g)^2)

    Prevents a rank-5 held-in family prior from locking unmeasured channel contrasts to
    impossible ``+-0.3 pp`` certainty when Term 2 is inactive (rescuing ``NEUTDCCh`` 7-D
    Mahalanobis ``26.0% -> 94.0%`` and Real-M2 ``6/9 -> 8/9`` while improving 7-D NLL).
    """
    cp = np.asarray(cov_t1_pure, dtype=np.float64)
    cb = np.asarray(cov_bank, dtype=np.float64)
    chi = np.asarray(susceptibility_chi, dtype=np.float64).ravel()
    sc = np.asarray(scale_g, dtype=np.float64).ravel()
    n = chi.size
    if cp.shape != (n, n) or cb.shape != (n, n) or sc.size != n:
        raise ValueError(f"Expected ({n}, {n}) matrices, got pure={cp.shape}, bank={cb.shape}")
    if not (0.0 <= float(eta1) <= 1.0):
        raise ValueError(f"eta1 must be in [0, 1], got {eta1!r}")
    if float(tau0) < 0.0:
        raise ValueError(f"tau0 must be non-negative, got {tau0!r}")

    cp = 0.5 * (cp + cp.T)
    sd = np.sqrt(np.maximum(np.diag(cp), 1e-30))
    r_mat = cp / np.outer(sd, sd)
    r_mat = 0.5 * (r_mat + r_mat.T)
    np.fill_diagonal(r_mat, 1.0)
    r_sh = (1.0 - float(eta1)) * r_mat + float(eta1) * np.eye(n, dtype=np.float64)
    np.fill_diagonal(r_sh, 1.0)
    cp_sh = r_sh * np.outer(sd, sd)

    floor_d = (float(tau0) * np.sqrt(np.maximum(chi, 0.0)) * np.maximum(sc, 0.0)) ** 2
    out = cp_sh + 0.5 * (cb + cb.T) + np.diag(floor_d)
    return 0.5 * (out + out.T)


def compute_pure_nullspace_term1_sigma(
    g_jac: np.ndarray,
    k_est: np.ndarray,
    j_vis: np.ndarray,
    sigma_prior: np.ndarray,
    *,
    c_bank: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute de-duplicated pure null-space (+ optional finite-MC-bank) Term-1 marginal SDs."""
    cov_g = compute_exact_term1_cov(g_jac, k_est, j_vis, sigma_prior, c_bank=c_bank)
    return np.sqrt(np.maximum(np.diag(cov_g), 0.0))


def compute_t1xt2_joint_covariance(
    cov_t2: np.ndarray,
    cov_t1_exact: np.ndarray,
    sigma_t1_ood: np.ndarray,
    corr_g_given_f: np.ndarray,
    *,
    ood_corr_shrink: float = DEFAULT_T1XT2_V25_OOD_CORR_SHRINK,
    min_eig: float = 1e-12,
) -> np.ndarray:
    """Construct the full guaranteed-PSD joint multi-observable total covariance ``Sigma_{G,tot}``."""
    c2 = np.asarray(cov_t2, dtype=np.float64)
    c1 = np.asarray(cov_t1_exact, dtype=np.float64)
    s2 = np.asarray(sigma_t1_ood, dtype=np.float64).ravel()
    r_gf = np.asarray(corr_g_given_f, dtype=np.float64)
    n = s2.size
    if c2.shape != (n, n) or c1.shape != (n, n) or r_gf.shape != (n, n):
        raise ValueError(f"Expected ({n}, {n}) matrices, got cov_t2={c2.shape}, cov_t1={c1.shape}, corr={r_gf.shape}")
    if np.any(s2 < 0.0):
        raise ValueError("sigma_t1_ood must be non-negative")
    lam = float(ood_corr_shrink)
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"ood_corr_shrink must be in [0, 1], got {ood_corr_shrink!r}")

    c2 = 0.5 * (c2 + c2.T)
    c1 = 0.5 * (c1 + c1.T)
    r_gf = 0.5 * (r_gf + r_gf.T)

    ev_r, u_r = np.linalg.eigh(r_gf)
    if float(ev_r.min()) < 0.0:
        ev_r = np.maximum(ev_r, 0.0)
        r_gf = (u_r * ev_r[None, :]) @ u_r.T
        d_r = np.sqrt(np.maximum(np.diag(r_gf), 1e-30))
        r_gf = r_gf / np.outer(d_r, d_r)
        r_gf = 0.5 * (r_gf + r_gf.T)
    np.fill_diagonal(r_gf, 1.0)

    r_ood = lam * r_gf + (1.0 - lam) * np.eye(n, dtype=np.float64)
    np.fill_diagonal(r_ood, 1.0)
    cov_ood = np.outer(s2, s2) * r_ood

    cov_tot = c2 + c1 + cov_ood
    cov_tot = 0.5 * (cov_tot + cov_tot.T)
    if min_eig > 0.0:
        ev_t, u_t = np.linalg.eigh(cov_tot)
        if float(ev_t.min()) < float(min_eig):
            ev_t = np.maximum(ev_t, float(min_eig))
            cov_tot = (u_t * ev_t[None, :]) @ u_t.T
            cov_tot = 0.5 * (cov_tot + cov_tot.T)
    return cov_tot


def _norm_cdf_array(z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float64)
    if _scipy_erf is not None:
        return 0.5 * (1.0 + _scipy_erf(arr / _SQRT2))
    return np.array([0.5 * (1.0 + math.erf(float(v) / _SQRT2)) for v in arr], dtype=np.float64)


def convolve_signed_boot_with_gaussian(
    boot_draws: np.ndarray,
    sigma_add: float,
    *,
    level: float = 0.90,
    center: Optional[float] = None,
    tol: float = 1e-10,
) -> Tuple[float, float]:
    """Exact deterministic quantile inversion of centered T2 signed-bootstrap convolved with N(0, sigma_add^2)."""
    x = np.asarray(boot_draws, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("boot_draws must be non-empty")
    if center is not None:
        x = float(center) + (x - float(np.mean(x)))
    alpha = 1.0 - float(level)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"level must be strictly in (0, 1), got {level!r}")
    sig = float(sigma_add)
    if sig < 0.0:
        raise ValueError(f"sigma_add must be non-negative, got {sigma_add!r}")
    if sig == 0.0:
        return float(np.quantile(x, 0.5 * alpha)), float(np.quantile(x, 1.0 - 0.5 * alpha))

    z_pad = max(normal_two_sided_z(level) + 4.0, 8.0) * sig
    x_min, x_max = float(np.min(x)), float(np.max(x))
    scale_floor = max(sig, x_max - x_min, 1e-12)

    def invert_cdf(target_p: float) -> float:
        lo = x_min - z_pad
        hi = x_max + z_pad
        for _ in range(96):
            mid = 0.5 * (lo + hi)
            cdf = float(np.mean(_norm_cdf_array((mid - x) / sig)))
            if cdf < target_p:
                lo = mid
            else:
                hi = mid
            if (hi - lo) <= tol * max(scale_floor, abs(mid)):
                break
        return 0.5 * (lo + hi)

    return invert_cdf(0.5 * alpha), invert_cdf(1.0 - 0.5 * alpha)


def compute_t1xt2_unified_interval(
    center: float,
    sigma_t1_inprior: float,
    q_raw: float,
    c_noise: float,
    susceptibility_chi: float,
    scale_s: float,
    *,
    boot_draws: Optional[np.ndarray] = None,
    sigma_t2: Optional[float] = None,
    beta2: Optional[float] = None,
    d0: float = DEFAULT_T1_D0,
    delta_eff: Optional[float] = None,
    sigma_chi2: float = 0.0,
    n_sigma_gate: float = 0.0,
    level: float = 0.90,
    mode: str = "auto",
) -> T1xT2UnifiedInterval:
    """Compute the promoted end-to-end unified T1 x T2 interval and three-way variance budget.

    - **V2.5 Recommended Path:** supply pure-shape ``delta_eff`` (from ``evaluate_v25_ood_gate``)
      and LOO blended structural scale ``scale_s``; defaults ``beta2`` to
      ``DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4 = 0.3991`` (pass ``0.6530`` for ``opaque_split``).
    - **Legacy V1 Path:** leave ``delta_eff=None`` to evaluate noise-subtracted
      ``q_excess = max(q_raw - c_noise - n_sigma_gate * sigma_chi2, 0)`` with default
      ``beta2 = DEFAULT_T1XT2_BETA2_EXPLICIT_LR4 = 0.681``.
    """
    m = mode.strip().lower()
    if m == "auto":
        m = "signed_boot" if boot_draws is not None else "quad"
    if m not in ("signed_boot", "quad"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'signed_boot', or 'quad'")

    if boot_draws is not None:
        b = np.asarray(boot_draws, dtype=np.float64).ravel()
        if b.size == 0:
            raise ValueError("boot_draws must be non-empty when supplied")
        s_t2 = float(np.std(b, ddof=1)) if b.size > 1 else 0.0
    elif sigma_t2 is not None:
        s_t2 = float(sigma_t2)
        if s_t2 < 0.0:
            raise ValueError(f"sigma_t2 must be non-negative, got {sigma_t2!r}")
        b = None
    else:
        raise ValueError("Must supply either boot_draws or sigma_t2")

    if beta2 is None:
        b2_eff = (
            DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4
            if delta_eff is not None
            else DEFAULT_T1XT2_BETA2_EXPLICIT_LR4
        )
    else:
        b2_eff = float(beta2)

    q_exc = (
        float(delta_eff)
        if delta_eff is not None
        else float(compute_excess_ood_stat(q_raw, c_noise, sigma_chi2=sigma_chi2, n_sigma_gate=n_sigma_gate))
    )
    t1_band = compute_two_term_t1_band(
        float(sigma_t1_inprior),
        q_exc,
        float(susceptibility_chi),
        float(scale_s),
        beta2=b2_eff,
        d0=float(d0),
        level=float(level),
        delta_eff=float(delta_eff) if delta_eff is not None else None,
    )
    s_t1_in = float(t1_band.sigma_term1)
    s_t1_ood = float(t1_band.sigma_term2)
    s_t1_tot = float(t1_band.sigma_total)
    s_tot = float(math.sqrt(s_t2 * s_t2 + s_t1_tot * s_t1_tot))

    if m == "signed_boot":
        if b is None:
            raise ValueError("mode='signed_boot' requires boot_draws")
        lo, hi = convolve_signed_boot_with_gaussian(b, s_t1_tot, level=float(level), center=float(center))
    else:
        hw = t1_band.z_crit * s_tot
        lo, hi = float(center) - hw, float(center) + hw

    var_tot = s_tot * s_tot
    if var_tot > 0.0:
        sh_t2 = (s_t2 * s_t2) / var_tot
        sh_in = (s_t1_in * s_t1_in) / var_tot
        sh_ood = (s_t1_ood * s_t1_ood) / var_tot
    else:
        sh_t2 = sh_in = sh_ood = 0.0

    return T1xT2UnifiedInterval(
        lo=lo,
        hi=hi,
        center=float(center),
        half_width=0.5 * (hi - lo),
        sigma_total=s_tot,
        sigma_t2=s_t2,
        sigma_t1_inprior=s_t1_in,
        sigma_t1_ood=s_t1_ood,
        q_raw=float(q_raw),
        c_noise=float(c_noise),
        q_excess=q_exc,
        is_ood_active=bool(t1_band.is_ood_active),
        var_share_t2=sh_t2,
        var_share_t1_inprior=sh_in,
        var_share_t1_ood=sh_ood,
        mode=m,
        level=float(level),
    )


# ---------------------------------------------------------------------------
# Track 3: GL(d)-Invariant N_eff-Calibrated Rank-Aware Shrinkage
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RankAwareShrinkageResult:
    """Telemetry and effective shrinkage coefficients from ``compute_rank_aware_t1_shrinkage``."""

    eta1_eff: float
    tau0_eff: float
    n_eff: float
    n_eff_simpson: float
    r_eff: float
    rank_deficiency_frac: float
    tr_t1_white: float
    tr_s_white: float
    tr_s2_white: float
    rho_oas: float
    rho_lw: float
    h_def: float
    fill_frac: float
    dim: int
    shrinkage_mode: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "shrinkage_mode": str(self.shrinkage_mode),
            "eta1_eff": float(self.eta1_eff),
            "tau0_eff": float(self.tau0_eff),
            "n_eff": float(self.n_eff),
            "n_eff_simpson": float(self.n_eff_simpson),
            "r_eff": float(self.r_eff),
            "rank_deficiency_frac": float(self.rank_deficiency_frac),
            "tr_t1_white": float(self.tr_t1_white),
            "tr_s_white": float(self.tr_s_white),
            "tr_s2_white": float(self.tr_s2_white),
            "rho_oas": float(self.rho_oas),
            "rho_lw": float(self.rho_lw),
            "h_def": float(self.h_def),
            "fill_frac": float(self.fill_frac),
            "dim": int(self.dim),
        }


def compute_rank_aware_t1_shrinkage(
    e_white: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    *,
    n_eff: Optional[float] = None,
    dim: Optional[int] = None,
    tr_s_white: Optional[float] = None,
    tr_s2_white: Optional[float] = None,
    norms4_white: Optional[float] = None,
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE,
    fixed_eta1: float = DEFAULT_T1_FIXED_ETA1,
    fixed_tau0: float = DEFAULT_T1_FIXED_TAU0,
) -> RankAwareShrinkageResult:
    """Compute GL(d)-invariant, N_eff-calibrated, rank-aware shrinkage ``(eta1_eff, tau0_eff)``.

    Operates strictly on orthogonal-invariant whitened scatter moments of
    ``S = sum_w w_w e_tilde_w e_tilde_w^T`` (with ``e_tilde_w = C_exp^{-1/2} e_w``):
        r_eff = clip(tr(S)^2 / tr(S^2), 1, d)
        f_def = clip(1 - r_eff / d, 0, 1)
        h_def = log(d / r_eff) / (log(d / r_eff) + 1)
        fill  = r_eff / (N_eff + r_eff)
        rho_OAS = clip(((1 - 2/d) tr(S^2) + tr(S)^2) / ((N_eff + 1 - 2/d) (tr(S^2) - tr(S)^2/d)), 0, 1)

    Promoted default ``shrinkage_mode='rank_aware_neff'`` (zero tuned hyperparameters):
        eta1_eff = rho_OAS * f_def * h_def * fill^2
        tau0_eff = (f_def * h_def) / (N_eff + 2)

    Guaranteed exact properties:
      1. Exact ``GL(d)`` invariance (depends only on ``tr(S), tr(S^2), d, N_eff``).
      2. ``N_eff -> inf  =>  (eta1_eff, tau0_eff) -> (0, 0)`` for every spectrum.
      3. ``r_eff -> d    =>  f_def -> 0, h_def -> 0  =>  (eta1_eff, tau0_eff) -> (0, 0)``.
      4. Prevents unmodified OAS/LW ``eta1 -> 1.0`` collapse at small ``N_eff`` and spiked low-rank
         physics spectra (avoiding moderate-``d`` tail over-inflation while preventing rank-deficiency
         collapse at ``d = 210..621``).
    """
    mode = str(shrinkage_mode).strip().lower()
    if mode not in SUPPORTED_T1_SHRINKAGE_MODES:
        raise ValueError(
            f"Unsupported shrinkage_mode={shrinkage_mode!r}; expected one of {SUPPORTED_T1_SHRINKAGE_MODES}"
        )
    if not (0.0 <= float(fixed_eta1) <= 1.0):
        raise ValueError(f"fixed_eta1 must lie in [0, 1], got {fixed_eta1!r}")
    if float(fixed_tau0) < 0.0:
        raise ValueError(f"fixed_tau0 must be non-negative, got {fixed_tau0!r}")

    if e_white is not None:
        ew = np.asarray(e_white, dtype=np.float64)
        if ew.ndim != 2 or ew.shape[0] == 0 or ew.shape[1] == 0:
            raise ValueError(f"e_white must be non-empty 2-D (W, d), got shape {ew.shape}")
        nw, d_val = int(ew.shape[0]), int(ew.shape[1])
        if weights is None:
            wa = np.full(nw, 1.0 / float(nw), dtype=np.float64)
        else:
            wa = np.asarray(weights, dtype=np.float64).reshape(-1)
            if wa.size != nw or np.any(~np.isfinite(wa)) or np.any(wa < 0.0):
                raise ValueError("weights must be finite, non-negative, and match e_white.shape[0]")
            w_sum = float(np.sum(wa))
            if w_sum <= 0.0:
                raise ValueError("weights must have positive sum")
            wa = wa / w_sum
        n_eff_simp = float(1.0 / max(float(np.sum(wa * wa)), 1e-30))
        # Exact O(W^2 d) Gram matrix for GL(d)-invariant tr(S) and tr(S^2) without forming (d, d)
        a_mat = ew * np.sqrt(wa)[:, None]
        gram = a_mat @ a_mat.T
        tr_s = max(float(np.trace(gram)), 0.0)
        tr_s2 = max(float(np.sum(gram * gram)), 0.0)
        row_sq = np.sum(ew * ew, axis=1)
        n4_val: Optional[float] = max(float(np.sum(wa * (row_sq * row_sq))), 0.0)
    else:
        if dim is None or tr_s_white is None or tr_s2_white is None:
            raise ValueError("Must supply either e_white or (dim, tr_s_white, tr_s2_white)")
        d_val = int(dim)
        if d_val <= 0:
            raise ValueError(f"dim must be positive, got {dim!r}")
        tr_s = max(float(tr_s_white), 0.0)
        tr_s2 = max(float(tr_s2_white), 0.0)
        n4_val = None if norms4_white is None else max(float(norms4_white), 0.0)
        if weights is not None:
            wa = np.asarray(weights, dtype=np.float64).reshape(-1)
            w_sum = float(np.sum(wa))
            if w_sum <= 0.0:
                raise ValueError("weights must have positive sum")
            wa = wa / w_sum
            n_eff_simp = float(1.0 / max(float(np.sum(wa * wa)), 1e-30))
        elif n_eff is not None:
            n_eff_simp = float(n_eff)
        else:
            raise ValueError("Must supply n_eff or weights when e_white is None")

    if n_eff is not None:
        n_eff_use = float(n_eff)
        if not math.isfinite(n_eff_use) or n_eff_use <= 0.0:
            raise ValueError(f"n_eff must be finite and positive, got {n_eff!r}")
    else:
        n_eff_use = n_eff_simp

    tr_t1 = tr_s / float(d_val)
    if tr_s > 0.0 and tr_s2 > 0.0:
        r_eff = float(np.clip((tr_s * tr_s) / tr_s2, 1.0, float(d_val)))
    else:
        r_eff = 1.0

    f_def = float(np.clip(1.0 - r_eff / float(d_val), 0.0, 1.0)) if d_val > 1 else 0.0
    log_def = math.log(max(float(d_val) / max(r_eff, 1.0), 1.0)) if d_val > 1 else 0.0
    h_def = (log_def / (log_def + 1.0)) if log_def > 0.0 else 0.0
    fill_frac = r_eff / (n_eff_use + r_eff)

    if d_val <= 1 or f_def <= 1e-12 or tr_s <= 0.0 or tr_s2 <= 0.0:
        rho_oas = 0.0
        rho_lw = 0.0
    else:
        delta2 = max(tr_s2 - (tr_s * tr_s) / float(d_val), 1e-30)
        num_oas = (1.0 - 2.0 / float(d_val)) * tr_s2 + (tr_s * tr_s)
        den_oas = max((n_eff_use + 1.0 - 2.0 / float(d_val)) * delta2, 1e-30)
        rho_oas = float(np.clip(num_oas / den_oas, 0.0, 1.0))
        if n4_val is not None:
            beta2_lw = max(n4_val - tr_s2, 0.0) / n_eff_use
            rho_lw = float(np.clip(beta2_lw / delta2, 0.0, 1.0))
        else:
            rho_lw = rho_oas

    tau0_rank = (f_def * h_def) / (n_eff_use + 2.0) if (d_val > 1 and f_def > 1e-12) else 0.0

    if mode == "rank_aware_neff":
        eta1_eff = float(np.clip(rho_oas * f_def * h_def * (fill_frac * fill_frac), 0.0, 1.0))
        tau0_eff = float(tau0_rank)
    elif mode == "fixed":
        eta1_eff = float(fixed_eta1)
        tau0_eff = float(fixed_tau0)
    elif mode == "raw":
        eta1_eff = 0.0
        tau0_eff = 0.0
    elif mode == "oas":
        eta1_eff = float(rho_oas)
        tau0_eff = float(tau0_rank)
    elif mode == "lw":
        eta1_eff = float(rho_lw)
        tau0_eff = float(tau0_rank)
    elif mode == "rank_gated_lw":
        eta1_eff = float(np.clip(rho_lw * f_def * h_def * (fill_frac * fill_frac), 0.0, 1.0))
        tau0_eff = float(tau0_rank)
    else:  # pragma: no cover - guarded above
        raise ValueError(f"Unsupported shrinkage_mode={shrinkage_mode!r}")

    return RankAwareShrinkageResult(
        eta1_eff=eta1_eff,
        tau0_eff=tau0_eff,
        n_eff=n_eff_use,
        n_eff_simpson=n_eff_simp,
        r_eff=r_eff,
        rank_deficiency_frac=f_def,
        tr_t1_white=tr_t1,
        tr_s_white=tr_s,
        tr_s2_white=tr_s2,
        rho_oas=rho_oas,
        rho_lw=rho_lw,
        h_def=h_def,
        fill_frac=fill_frac,
        dim=d_val,
        shrinkage_mode=mode,
    )


def compute_invariant_v25_t1_cov(
    e_act: np.ndarray,
    g_act: np.ndarray,
    w_act: np.ndarray,
    c_exp: np.ndarray,
    c_bank: np.ndarray,
    *,
    delta_eff: float = 0.0,
    beta2: float = 0.50,
    eta1: Optional[float] = None,
    tau0: Optional[float] = None,
    include_bias: bool = True,
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE,
    n_eff: Optional[float] = None,
) -> Dict[str, Any]:
    """Build exact GL(d)- and rotation-invariant V2.5 Term 1 + Term 2 covariance in ``c_exp`` metric.

    Uses ``_build_equilibrated_whitener(c_exp)`` in single-factor ``c_exp^{-1/2}`` space so whitened
    traces and effective-rank shrinkage remain strictly invariant under arbitrary ``GL(d)``
    transformations even at ``kappa(c_exp) ~ 1e13``:
        tr_t1   = tr(c_exp^{-1} Sigma_{T1,raw}) / d
        tr_pr   = tr(c_exp^{-1} Sigma_{prior})  / d
        chi_bar = clip(tr_t1 / tr_pr, 0, 1)
        Sigma_{T1,v25}   = (1 - eta1_eff) Sigma_{T1,raw} + (eta1_eff * tr_t1 + tau0_eff^2 * chi_bar * tr_pr) c_exp + c_bank
        Sigma_{T1,Term2} = (beta2 * delta_eff)^2 * chi_bar * (0.65 Sigma_{ood,raw} + 0.35 tr_ood c_exp)

    When ``shrinkage_mode='rank_aware_neff'`` (default) and ``eta1/tau0`` are left ``None``,
    ``(eta1_eff, tau0_eff)`` are computed via ``compute_rank_aware_t1_shrinkage`` using ``n_eff``
    (kernel-diversity ESS when passed, else Simpson ``1 / sum(w^2)``). Pass ``shrinkage_mode='fixed'``
    (or explicit ``eta1``/``tau0`` overrides) for exact legacy ``LW(0.10, 0.10)`` or Raw ``(0, 0)``
    reproducibility.
    """
    from nutmeg.uq.linalg import build_equilibrated_whitener as _build_equilibrated_whitener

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

    # Exact GL(d)-safe traces & whitened scatter in single-factor equilibrated c_exp^{-1/2} space
    wv_e, _, _, _ = _build_equilibrated_whitener(ce)
    e_use_w = wv_e(e_use.T).T
    g_c_w = wv_e(g_c.T).T
    ea_w = wv_e(ea.T).T

    tr_t1 = max(float(np.mean(np.sum(wa[:, None] * (e_use_w * e_use_w), axis=0))), 0.0)
    tr_pr = max(float(np.mean(np.sum(wa[:, None] * (g_c_w * g_c_w), axis=0))), 0.0)
    chi_bar = float(np.clip(tr_t1 / max(tr_pr, 1e-18), 0.0, 1.0))

    mode_str = str(shrinkage_mode).strip().lower()
    sh = compute_rank_aware_t1_shrinkage(
        e_use_w,
        wa,
        n_eff=n_eff,
        shrinkage_mode=mode_str,
        fixed_eta1=DEFAULT_T1_FIXED_ETA1 if eta1 is None else float(eta1),
        fixed_tau0=DEFAULT_T1_FIXED_TAU0 if tau0 is None else float(tau0),
    )
    eta1_eff = float(sh.eta1_eff) if (mode_str == "fixed" or eta1 is None) else float(eta1)
    tau0_eff = float(sh.tau0_eff) if (mode_str == "fixed" or tau0 is None) else float(tau0)
    if not (0.0 <= eta1_eff <= 1.0):
        raise ValueError(f"Effective eta1 must lie in [0, 1], got {eta1_eff!r}")
    if tau0_eff < 0.0:
        raise ValueError(f"Effective tau0 must be non-negative, got {tau0_eff!r}")

    iso_scale = eta1_eff * tr_t1 + (tau0_eff ** 2) * chi_bar * tr_pr
    cov_t1_v25 = (1.0 - eta1_eff) * cov_t1_raw + iso_scale * ce + cb
    cov_t1_v25 = 0.5 * (cov_t1_v25 + cov_t1_v25.T)

    cov_e2_uncent = (ea.T * wa[None, :]) @ ea
    cov_e2_uncent = 0.5 * (cov_e2_uncent + cov_e2_uncent.T)
    cov_ood_raw = 0.5 * cov_prior + 0.5 * cov_e2_uncent
    tr_e2_uncent = max(float(np.mean(np.sum(wa[:, None] * (ea_w * ea_w), axis=0))), 0.0)
    tr_ood = 0.5 * tr_pr + 0.5 * tr_e2_uncent
    ood_amp = (float(beta2) * float(delta_eff)) ** 2 * chi_bar
    cov_t1_term2 = ood_amp * (0.65 * cov_ood_raw + 0.35 * tr_ood * ce)
    cov_t1_term2 = 0.5 * (cov_t1_term2 + cov_t1_term2.T)

    e_mean_w = wv_e(e_mean)
    e_mean_chi2_exp = float(np.sum(e_mean_w * e_mean_w))

    telemetry = sh.to_dict()
    telemetry["eta1_eff"] = eta1_eff
    telemetry["tau0_eff"] = tau0_eff
    telemetry["tr_t1_white"] = tr_t1
    telemetry["tr_pr_white"] = tr_pr
    telemetry["chi_bar"] = chi_bar
    telemetry["iso_scale"] = float(iso_scale)

    return {
        "cov_t1_raw": cov_t1_raw,
        "cov_prior": cov_prior,
        "cov_t1_v25": cov_t1_v25,
        "cov_t1_term2": cov_t1_term2,
        "chi_bar": chi_bar,
        "tr_t1_white": tr_t1,
        "tr_pr_white": tr_pr,
        "e_mean_chi2_exp": e_mean_chi2_exp,
        "shrinkage_mode": mode_str,
        "eta1_eff": eta1_eff,
        "tau0_eff": tau0_eff,
        "n_eff": float(sh.n_eff),
        "n_eff_simpson": float(sh.n_eff_simpson),
        "r_eff": float(sh.r_eff),
        "rank_deficiency_frac": float(sh.rank_deficiency_frac),
        "rho_oas": float(sh.rho_oas),
        "rho_lw": float(sh.rho_lw),
        "iso_scale": float(iso_scale),
        "shrinkage_telemetry": telemetry,
    }


# ---------------------------------------------------------------------------
# Track 3: Exposure-Invariant Frozen-Reference Nuisance Projector & OOD Gate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NuisanceProjectorResult:
    """Frozen-reference nuisance profiling operator ``P_prof = I - J_nuis K_{nu,ref}``."""

    p_prof: np.ndarray
    k_nu_ref: Optional[np.ndarray]
    mode: str
    rank_c_ref: int
    dim: int
    n_nuis: int
    eig_rel_tol: float


def build_exposure_invariant_nuisance_projector(
    c_ref: np.ndarray,
    *,
    j_nuis: Optional[np.ndarray] = None,
    c_syst: Optional[np.ndarray] = None,
    eig_rel_tol: float = 1e-12,
) -> NuisanceProjectorResult:
    """Build the exposure-invariant frozen-reference nuisance projector at fixed ``C_ref(N_ref)``.

    Replaces exposure-dependent ``C_stat C_tot^{-1}`` (which collapses at high DUNE-ND exposure
    ``C_stat -> 0``) with the frozen-reference nuisance profiler:
        K_{nu,ref} = (I + J_nuis^T C_ref^+ J_nuis)^{-1} J_nuis^T C_ref^+
        P_prof     = I - J_nuis K_{nu,ref}

    Supports BOTH:
      - **Explicit ``j_nuis`` (e.g. ``[J_flux, J_det]``):** solves ``(I + B^T B)`` via Cholesky on
        the active range ``C_ref = U Lambda U^T`` (handling rank-deficient shape ``C_ref`` cleanly).
      - **Opaque ``c_syst`` (zero ``J_nuis``):** evaluates
        ``P_prof = I - C_syst U (Lambda + U^T C_syst U)^{-1} U^T``, which reduces to
        ``C_ref (C_ref + C_syst)^{-1}`` when ``C_ref`` is full-rank AND equals
        ``I - J_nuis K_{nu,ref}`` algebraically to ``< 1e-12`` whenever ``C_syst = J_nuis J_nuis^T``,
        including when ``C_ref`` is rank-deficient.
    """
    cr = np.asarray(c_ref, dtype=np.float64)
    if cr.ndim != 2 or cr.shape[0] != cr.shape[1] or cr.shape[0] == 0:
        raise ValueError(f"c_ref must be a non-empty square 2-D matrix, got shape {cr.shape}")
    cr = 0.5 * (cr + cr.T)
    d = int(cr.shape[0])

    ev, u_mat = np.linalg.eigh(cr)
    ev_max = float(ev[-1])
    if ev_max <= 0.0:
        return NuisanceProjectorResult(
            p_prof=np.eye(d, dtype=np.float64),
            k_nu_ref=None,
            mode="identity",
            rank_c_ref=0,
            dim=d,
            n_nuis=0,
            eig_rel_tol=float(eig_rel_tol),
        )
    keep = ev > float(eig_rel_tol) * max(ev_max, 1e-30)
    u_k = u_mat[:, keep]
    lam_k = ev[keep]
    rank_r = int(lam_k.size)
    isq = 1.0 / np.sqrt(lam_k)

    if j_nuis is not None:
        j_mat = np.asarray(j_nuis, dtype=np.float64)
        if j_mat.ndim == 1:
            j_mat = j_mat[:, None]
        if j_mat.ndim != 2 or j_mat.shape[0] != d:
            raise ValueError(f"j_nuis must have shape ({d}, k), got {j_mat.shape}")
        k_dim = int(j_mat.shape[1])
        if k_dim == 0:
            return NuisanceProjectorResult(
                p_prof=np.eye(d, dtype=np.float64),
                k_nu_ref=np.zeros((0, d), dtype=np.float64),
                mode="explicit_j_nuis",
                rank_c_ref=rank_r,
                dim=d,
                n_nuis=0,
                eig_rel_tol=float(eig_rel_tol),
            )
        b_mat = (u_k.T @ j_mat) * isq[:, None]  # (r, k)
        m_mat = np.eye(k_dim, dtype=np.float64) + (b_mat.T @ b_mat)
        m_mat = 0.5 * (m_mat + m_mat.T)
        c_fac = sla.cho_factor(m_mat, lower=True, check_finite=False)
        rhs = (b_mat.T * isq[None, :]) @ u_k.T  # (k, d)
        k_nu = sla.cho_solve(c_fac, rhs, check_finite=False)
        p_prof = np.eye(d, dtype=np.float64) - (j_mat @ k_nu)
        return NuisanceProjectorResult(
            p_prof=p_prof,
            k_nu_ref=k_nu,
            mode="explicit_j_nuis",
            rank_c_ref=rank_r,
            dim=d,
            n_nuis=k_dim,
            eig_rel_tol=float(eig_rel_tol),
        )

    if c_syst is not None:
        cs = np.asarray(c_syst, dtype=np.float64)
        if cs.shape != (d, d):
            raise ValueError(f"c_syst must have shape ({d}, {d}), got {cs.shape}")
        cs = 0.5 * (cs + cs.T)
        s_sub = (u_k.T @ cs @ u_k) * np.outer(isq, isq)
        s_sub = 0.5 * (s_sub + s_sub.T)
        ev_s, u_s = np.linalg.eigh(s_sub)
        if ev_s.size and float(ev_s[0]) < -1e-10 * max(float(ev_s[-1]), 1.0):
            s_sub = (u_s * np.maximum(ev_s, 0.0)[None, :]) @ u_s.T
            s_sub = 0.5 * (s_sub + s_sub.T)
        m_mat = np.eye(rank_r, dtype=np.float64) + s_sub
        m_mat = 0.5 * (m_mat + m_mat.T)
        try:
            c_fac = sla.cho_factor(m_mat, lower=True, check_finite=False)
        except sla.LinAlgError:
            s_sub = (u_s * np.maximum(ev_s, 0.0)[None, :]) @ u_s.T
            s_sub = 0.5 * (s_sub + s_sub.T)
            m_mat = np.eye(rank_r, dtype=np.float64) + s_sub
            m_mat = 0.5 * (m_mat + m_mat.T)
            c_fac = sla.cho_factor(m_mat, lower=True, check_finite=False)
        rhs = isq[:, None] * u_k.T  # (r, d)
        tmp = sla.cho_solve(c_fac, rhs, check_finite=False)
        p_prof = np.eye(d, dtype=np.float64) - ((cs @ u_k) * isq[None, :]) @ tmp
        n_nuis_eff = int(np.sum(ev_s > 1e-12 * max(float(ev_s[-1]), 1e-30))) if ev_s.size else 0
        return NuisanceProjectorResult(
            p_prof=p_prof,
            k_nu_ref=None,
            mode="opaque_c_syst",
            rank_c_ref=rank_r,
            dim=d,
            n_nuis=n_nuis_eff,
            eig_rel_tol=float(eig_rel_tol),
        )

    return NuisanceProjectorResult(
        p_prof=np.eye(d, dtype=np.float64),
        k_nu_ref=None,
        mode="identity",
        rank_c_ref=rank_r,
        dim=d,
        n_nuis=0,
        eig_rel_tol=float(eig_rel_tol),
    )


def run_exposure_invariant_v25_ood_gate(
    r_obs: np.ndarray,
    c_tot: np.ndarray,
    c_ref: np.ndarray,
    block_ops: Sequence[Tuple[Any, np.ndarray, np.ndarray, int]],
    *,
    j_nuis: Optional[np.ndarray] = None,
    c_syst: Optional[np.ndarray] = None,
    j_f: Optional[np.ndarray] = None,
    a_t2: Optional[np.ndarray] = None,
    n_boot: int = 256,
    top_k: int = DEFAULT_T1XT2_V25_TOP_K,
    gate_quantile: float = DEFAULT_T1XT2_V25_GATE_QUANTILE,
    delta0: Optional[float] = None,
    delta0_floor: float = 0.25,
    seed: int = 20261201,
    eig_rel_tol: float = 1e-12,
    return_projector: bool = False,
) -> Dict[str, Any]:
    """Run the V2.5 OOD gate with exposure-invariant frozen-reference nuisance profiling ``P_prof``.

    Parameters
    ----------
    r_obs : (d,) ndarray
        Observed post-fit data residual in target space.
    c_tot : (d, d) ndarray
        Total experimental covariance ``C_stat(exposure) + C_syst`` used ONLY for the statistical
        significance gate (``q_global``, ``q_blocks``) and null-hypothesis bootstrap sampling.
    c_ref : (d, d) ndarray
        Frozen-reference covariance at fixed ``N_ref = 10,000`` (ZERO dependence on ``C_stat``),
        used to construct ``P_prof = I - J_nuis K_{nu,ref}`` (or opaque ``C_ref (C_ref + C_syst)^{-1}``).
    block_ops : sequence of ``(block_label, j_b, w_phys_m, d_m)``
        Per-block linear residual map ``j_b`` ``(m_b, d)``, frozen-reference physical precision
        ``w_phys_m`` ``(m_b, m_b)``, and physical block DoF ``d_m``.
    j_nuis, c_syst : optional ndarrays
        Explicit nuisance Jacobian ``[J_flux, J_det]`` ``(d, k)`` or opaque ``C_syst`` ``(d, d)``.
    j_f, a_t2 : optional ndarrays
        Fitted response operator ``(J_F, A_T2)`` defining residual projection ``P_res = I - J_F A_T2``.
    """
    r_vec = np.asarray(r_obs, dtype=np.float64).reshape(-1)
    ct = 0.5 * (np.asarray(c_tot, dtype=np.float64) + np.asarray(c_tot, dtype=np.float64).T)
    ndof = int(r_vec.size)
    if ct.shape != (ndof, ndof):
        raise ValueError(f"c_tot shape {ct.shape} incompatible with r_obs ({ndof},)")
    if len(block_ops) == 0:
        raise ValueError("block_ops must be non-empty")

    proj = build_exposure_invariant_nuisance_projector(
        c_ref,
        j_nuis=j_nuis,
        c_syst=c_syst,
        eig_rel_tol=eig_rel_tol,
    )
    p_prof = proj.p_prof
    syst_profiled = proj.mode != "identity"

    # Global experimental precision from actual C_tot (for statistical gate)
    ev_ct, vec_ct = np.linalg.eigh(ct)
    keep_ct = ev_ct > (eig_rel_tol * max(float(ev_ct[-1]), 1e-30))
    w_ex = (vec_ct[:, keep_ct] / ev_ct[keep_ct][None, :]) @ vec_ct[:, keep_ct].T
    w_ex = 0.5 * (w_ex + w_ex.T)

    r_prof_obs = p_prof @ r_vec
    resolved_blocks: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    block_details: Dict[str, Any] = {}
    q_blocks_obs: List[float] = []
    e2_blocks_obs: List[float] = []

    for blk_label, j_b_in, w_phys_in, d_m_in in block_ops:
        j_b = np.asarray(j_b_in, dtype=np.float64)
        w_phys_m = np.asarray(w_phys_in, dtype=np.float64)
        c_exp_b = j_b @ ct @ j_b.T
        c_exp_b = 0.5 * (c_exp_b + c_exp_b.T)
        ev_e, u_e = np.linalg.eigh(c_exp_b)
        keep_e = ev_e > 1e-10 * max(float(ev_e[-1]), 1e-30)
        m_exp_m = (u_e[:, keep_e] / ev_e[keep_e][None, :]) @ u_e[:, keep_e].T
        m_exp_m = 0.5 * (m_exp_m + m_exp_m.T)
        d_e = int(np.sum(keep_e))
        d_m = int(d_m_in) if int(d_m_in) > 0 else max(d_e, 1)

        r_m_obs = j_b @ r_vec
        r_m_prof = j_b @ r_prof_obs
        q_m = float(r_m_obs @ (m_exp_m @ r_m_obs)) / float(max(d_e, 1))
        e2_m = float(r_m_prof @ (w_phys_m @ r_m_prof)) / float(max(d_m, 1))
        lbl = str(blk_label)
        q_blocks_obs.append(q_m)
        e2_blocks_obs.append(e2_m)
        resolved_blocks.append((lbl, j_b, m_exp_m, w_phys_m, d_m, d_e))
        block_details[lbl] = {"d_m": d_m, "q_loc_obs": q_m, "e2_phys_obs": e2_m}

    # Exact parametric null-hypothesis residual bootstraps: r_boot = (I - J_F A_T2) eps, eps ~ N(0, C_tot)
    if j_f is not None and a_t2 is not None:
        p_res = np.eye(ndof, dtype=np.float64) - np.asarray(j_f, dtype=np.float64) @ np.asarray(a_t2, dtype=np.float64)
    else:
        p_res = np.eye(ndof, dtype=np.float64)

    ev_c, vec_c = np.linalg.eigh(ct)
    ev_c = np.maximum(ev_c, 0.0)
    chol_c = vec_c * np.sqrt(ev_c)[None, :]
    rng = np.random.default_rng(int(seed))
    eps_b = rng.standard_normal((ndof, int(n_boot)))
    r_boot = p_res @ (chol_c @ eps_b)
    r_boot_prof = p_prof @ r_boot

    q_global_obs = float(r_vec @ (w_ex @ r_vec)) / float(ndof)
    boot_q_global = np.einsum("ib,ij,jb->b", r_boot, w_ex, r_boot) / float(ndof)

    n_blk = len(resolved_blocks)
    boot_q_blocks = np.zeros((int(n_boot), n_blk), dtype=np.float64)
    boot_e2_blocks = np.zeros((int(n_boot), n_blk), dtype=np.float64)
    for bi, (lbl, j_b, m_exp_m, w_phys_m, d_m, d_e) in enumerate(resolved_blocks):
        rm_b = j_b @ r_boot
        rm_bp = j_b @ r_boot_prof
        boot_q_blocks[:, bi] = np.einsum("ib,ij,jb->b", rm_b, m_exp_m, rm_b) / float(max(d_e, 1))
        boot_e2_blocks[:, bi] = np.einsum("ib,ij,jb->b", rm_bp, w_phys_m, rm_bp) / float(max(d_m, 1))
        block_details[lbl]["c_boot_e2"] = float(np.mean(boot_e2_blocks[:, bi]))

    # Null-bootstrap calibration of delta0 (95% null d_phys quantile, floored at delta0_floor)
    c_blk_mean = np.mean(boot_e2_blocks, axis=0, keepdims=True)
    exc_boot = np.maximum(boot_e2_blocks - c_blk_mean, 0.0)
    k_top = min(int(top_k), n_blk)
    s_boot = np.sort(exc_boot, axis=1)[:, ::-1]
    d2_boot = np.maximum(
        float(DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT) * s_boot[:, 0],
        np.mean(s_boot[:, :k_top], axis=1),
    )
    d_boot_q95 = float(np.quantile(np.sqrt(np.maximum(d2_boot, 0.0)), 0.95))
    if delta0 is None:
        delta0_eff = max(d_boot_q95, float(delta0_floor))
        delta0_source = "null_boot_q95"
    else:
        delta0_eff = float(delta0)
        delta0_source = "explicit"

    gate = evaluate_v25_ood_gate(
        q_global_obs,
        np.asarray(q_blocks_obs, dtype=np.float64),
        np.asarray(e2_blocks_obs, dtype=np.float64),
        boot_q_global,
        boot_q_blocks,
        boot_e2_blocks,
        gate_quantile=float(gate_quantile),
        top_k=int(top_k),
        delta0=delta0_eff,
    )
    out: Dict[str, Any] = {
        "gate": gate,
        "syst_profiled": bool(syst_profiled),
        "projector_mode": str(proj.mode),
        "projector_rank_c_ref": int(proj.rank_c_ref),
        "projector_n_nuis": int(proj.n_nuis),
        "delta0_source": delta0_source,
        "d_boot_q95": d_boot_q95,
        "train_chi2_exact": float(q_global_obs * ndof),
        "train_ndof": ndof,
        "q_global": float(gate.q_global),
        "q_global_thresh": float(gate.q_global_thresh),
        "t_loc_obs": float(gate.t_loc_obs),
        "t_loc_thresh": float(gate.t_loc_thresh),
        "gate_global": bool(gate.gate_global),
        "gate_localized": bool(gate.gate_localized),
        "stat_gate_triggered": bool(gate.is_stat_ood),
        "d_phys": float(gate.d_phys_top_k),
        "c_phys_boot_mean": float(gate.c_phys_top_k),
        "delta0": float(gate.delta0),
        "delta_eff": float(gate.delta_eff),
        "blocks": block_details,
    }
    if return_projector:
        out["p_prof"] = p_prof
        out["k_nu_ref"] = proj.k_nu_ref
        out["boot_q_global"] = boot_q_global
        out["boot_q_blocks"] = boot_q_blocks
        out["boot_e2_blocks"] = boot_e2_blocks
    return out



CANONICAL_OOD_BENCHMARKS: Tuple[str, ...] = (
    "g18_10a_hf_qel_ar40",
    "neut_592_minerva_ch",
    "nuwro_25111_minerva_ch",
)

OOD_BENCHMARK_SPECS: Dict[str, Dict[str, Any]] = {
    "g18_10a_hf_qel_ar40": {
        "benchmark_id": "g18_10a_hf_qel_ar40",
        "display_name": "GENIE G18_10a_hf_qel (nu_mu Ar40)",
        "short_name": "G18_10a hf_qel (Ar40)",
        "generator": "GENIE",
        "version": "3.x",
        "tune": "G18_10a_hf_qel",
        "channel": "nu14_Ar40",
        "target": "Ar40",
        "experiment_suite": "microboone_ar40",
        "file_patterns": ("*hf_qel*.h5", "*.h5"),
        "leakage_regexes": (
            r"(?:^|[^a-z0-9])g18_10a_hf_qel(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])hf_qel(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])hfqel(?:$|[^a-z0-9])",
        ),
    },
    "neut_592_minerva_ch": {
        "benchmark_id": "neut_592_minerva_ch",
        "display_name": "NEUT 5.9.2 (MINERvA LE FHC CH)",
        "short_name": "NEUT 5.9.2 (CH)",
        "generator": "NEUT",
        "version": "5.9.2",
        "tune": "default",
        "channel": "nu14_C12",
        "target": "CH",
        "experiment_suite": "minerva_le_ch",
        "file_patterns": (
            "h5v2_neut592/**/*.h5",
            "*NEUT592*.h5",
            "*neut*592*.h5",
            "*NEUT592*NUISFLAT.root",
            "*NEUT592*.root",
            "*neut*592*.root",
            "*neut*5.9.2*.root",
        ),
        "leakage_regexes": (
            r"(?:^|[^a-z0-9])neut[-_ ]?v?5\.?9\.?2(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])5\.9\.2(?:$|[^a-z0-9])",
        ),
    },
    "nuwro_25111_minerva_ch": {
        "benchmark_id": "nuwro_25111_minerva_ch",
        "display_name": "NuWro 25.11.1 (MINERvA LE FHC CH)",
        "short_name": "NuWro 25.11.1 (CH)",
        "generator": "NuWro",
        "version": "25.11.1",
        "tune": "default",
        "channel": "nu14_C12",
        "target": "CH",
        "experiment_suite": "minerva_le_ch",
        "file_patterns": (
            "h5v2_nuwro2511/**/*.h5",
            "h5v2_nuwro25111/**/*.h5",
            "*NUWROv25.11.1*.h5",
            "*nuwro*25*11*1*.h5",
            "*NUWROv25.11.1*NUISFLAT.root",
            "*NUWROv25.11.1*.root",
            "*nuwro*25.11.1*.root",
            "*nuwro*25_11_1*.root",
        ),
        "leakage_regexes": (
            r"(?:^|[^a-z0-9])nuwro[-_ ]?v?25[._]11[._]1(?:$|[^a-z0-9])",
            r"(?:^|[^a-z0-9])25\.11\.1(?:$|[^a-z0-9])",
        ),
    },
}

_COMPILED_OOD_REGEXES: Dict[str, Tuple[re.Pattern[str], ...]] = {
    bid: tuple(re.compile(pat, re.IGNORECASE) for pat in spec["leakage_regexes"])
    for bid, spec in OOD_BENCHMARK_SPECS.items()
}


# ---------------------------------------------------------------------------
# 1. Strict OOD Provenance Leakage Guard (Fail-Loud, Fail-Closed)
# ---------------------------------------------------------------------------
class OODLeakageError(RuntimeError):
    """Raised whenever a strictly held-out OOD generator leaks into training worlds."""


@dataclass(frozen=True)
class OODProvenanceAudit:
    """Machine-readable audit proving none of the OOD generators appeared in training worlds."""

    passed: bool
    ood_benchmarks_checked: Tuple[str, ...]
    sources_checked: Tuple[str, ...]
    n_trained_worlds_checked: int
    trained_world_names: Tuple[str, ...]
    explicitly_held_out_worlds: Tuple[str, ...]
    leaked_matches: Tuple[Dict[str, str], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "ood_benchmarks_checked": list(self.ood_benchmarks_checked),
            "sources_checked": list(self.sources_checked),
            "n_trained_worlds_checked": int(self.n_trained_worlds_checked),
            "trained_world_names": list(self.trained_world_names),
            "explicitly_held_out_worlds": list(self.explicitly_held_out_worlds),
            "leaked_matches": [dict(m) for m in self.leaked_matches],
        }


def match_ood_benchmarks(
    world_label: str,
    ood_benchmarks: Sequence[str] = CANONICAL_OOD_BENCHMARKS,
) -> List[str]:
    """Return every canonical OOD benchmark ID matched by ``world_label``."""
    text = str(world_label or "").strip()
    if not text:
        return []
    hits: List[str] = []
    for bid in ood_benchmarks:
        if bid not in _COMPILED_OOD_REGEXES:
            raise ValueError(f"Unknown OOD benchmark id {bid!r}; expected one of {CANONICAL_OOD_BENCHMARKS}")
        if any(rx.search(text) is not None for rx in _COMPILED_OOD_REGEXES[bid]):
            hits.append(bid)
    return hits


def _extract_worlds_from_registry(
    reg: Mapping[str, Any],
    *,
    source_label: str,
    allow_explicit_held_out: bool,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Return ``(active_pairs[(source, label)], explicitly_held_out_labels)`` from a ``worlds.json`` mapping."""
    active: List[Tuple[str, str]] = []
    held_out_list: List[str] = []

    worlds = reg.get("worlds")
    if isinstance(worlds, Sequence) and not isinstance(worlds, (str, bytes)):
        for idx, w in enumerate(worlds):
            if isinstance(w, Mapping):
                parts = [
                    str(w.get("tag") or "").strip(),
                    f"{w.get('name', '')} / {w.get('release', '')} / {w.get('tune', '')}".strip(" /"),
                    str(w.get("tune") or "").strip(),
                    str(w.get("release") or "").strip(),
                ]
                combined = " | ".join(p for p in parts if p)
                is_held = bool(w.get("held_out", False))
                share_raw = w.get("share", 0.0 if is_held else 1.0)
                share_val = 0.0 if share_raw is None else float(share_raw)
                # Strictly held out ONLY if BOTH held_out=True AND share == 0.0
                if allow_explicit_held_out and is_held and share_val <= 0.0:
                    held_out_list.append(combined or f"world_{idx}")
                else:
                    active.append((f"{source_label}.worlds[{idx}]", combined or f"world_{idx}"))
            elif isinstance(w, str):
                active.append((f"{source_label}.worlds[{idx}]", w))

    channels = reg.get("channels")
    if isinstance(channels, Mapping):
        for ch_name, ch_info in channels.items():
            if not isinstance(ch_info, Mapping):
                continue
            act_w = ch_info.get("active_worlds")
            if isinstance(act_w, Sequence) and not isinstance(act_w, (str, bytes)):
                for tag in act_w:
                    active.append((f"{source_label}.channels.{ch_name}.active_worlds", str(tag)))

    return active, held_out_list


def _extract_worlds_from_ckpt(
    ckpt: Mapping[str, Any],
    *,
    source_label: str,
    allow_explicit_held_out: bool,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Extract all world-name provenance fields from a loaded checkpoint dictionary."""
    active: List[Tuple[str, str]] = []
    held_out: List[str] = []

    def _add_seq(sub_label: str, seq: Any, flags: Any = None) -> None:
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
            return
        flag_list: Optional[List[bool]] = None
        if isinstance(flags, (Sequence, np.ndarray)) and not isinstance(flags, (str, bytes)):
            flag_list = [bool(x) for x in flags]
            if len(flag_list) != len(seq):
                flag_list = None
        for i, item in enumerate(seq):
            lbl = str(item)
            if allow_explicit_held_out and flag_list is not None and flag_list[i]:
                held_out.append(lbl)
            else:
                active.append((f"{sub_label}[{i}]", lbl))

    _add_seq(f"{source_label}.world_names", ckpt.get("world_names"), ckpt.get("held_out_flags"))
    for container_key in ("contract", "meta", "metadata"):
        sub = ckpt.get(container_key)
        if isinstance(sub, Mapping):
            _add_seq(f"{source_label}.{container_key}.world_names", sub.get("world_names"), sub.get("held_out_flags"))
            _add_seq(f"{source_label}.{container_key}.trained_world_names", sub.get("trained_world_names"))
            _add_seq(f"{source_label}.{container_key}.labels", sub.get("labels"), sub.get("held_out"))

    if isinstance(ckpt.get("registry"), Mapping):
        a2, h2 = _extract_worlds_from_registry(
            ckpt["registry"],
            source_label=f"{source_label}.registry",
            allow_explicit_held_out=allow_explicit_held_out,
        )
        active.extend(a2)
        held_out.extend(h2)
    elif isinstance(ckpt.get("worlds"), Sequence) and not isinstance(ckpt.get("worlds"), (str, bytes)):
        a2, h2 = _extract_worlds_from_registry(
            {"worlds": ckpt["worlds"]},
            source_label=source_label,
            allow_explicit_held_out=allow_explicit_held_out,
        )
        active.extend(a2)
        held_out.extend(h2)

    return active, held_out


def assert_ood_generators_strictly_held_out(
    *,
    world_names: Optional[Sequence[str]] = None,
    held_out_flags: Optional[Sequence[bool]] = None,
    registry: Optional[Mapping[str, Any] | str | Path] = None,
    ckpt: Optional[Mapping[str, Any]] = None,
    fisher_npz: Optional[Mapping[str, Any] | str | Path] = None,
    uq_bundle: Optional[Any] = None,
    ood_benchmarks: Sequence[str] = CANONICAL_OOD_BENCHMARKS,
    allow_explicit_held_out_in_registry: bool = True,
) -> OODProvenanceAudit:
    """Strictly verify that NONE of the OOD benchmarks appear in active/trained world names.

    Fail-closed: raises ``ValueError`` if zero world names are available across all inputs.
    Fail-loud: raises ``OODLeakageError`` naming every offending source, world, and benchmark.
    """
    ood_ids = tuple(str(b) for b in ood_benchmarks)
    for bid in ood_ids:
        if bid not in OOD_BENCHMARK_SPECS:
            raise ValueError(f"Unknown OOD benchmark id {bid!r}; expected subset of {CANONICAL_OOD_BENCHMARKS}")

    active_pairs: List[Tuple[str, str]] = []
    held_out_worlds: List[str] = []
    sources: List[str] = []

    if world_names is not None:
        sources.append("world_names")
        wn_list = [str(x) for x in world_names]
        if held_out_flags is not None:
            ho_list = [bool(x) for x in held_out_flags]
            if len(ho_list) != len(wn_list):
                raise ValueError(
                    f"held_out_flags length ({len(ho_list)}) != world_names length ({len(wn_list)})"
                )
            for idx, (lbl, is_ho) in enumerate(zip(wn_list, ho_list)):
                if allow_explicit_held_out_in_registry and is_ho:
                    held_out_worlds.append(lbl)
                else:
                    active_pairs.append((f"world_names[{idx}]", lbl))
        else:
            for idx, lbl in enumerate(wn_list):
                active_pairs.append((f"world_names[{idx}]", lbl))

    if registry is not None:
        if isinstance(registry, (str, Path)):
            reg_path = Path(registry)
            if not reg_path.exists():
                raise FileNotFoundError(f"worlds.json registry not found: {reg_path}")
            reg_obj = json.loads(reg_path.read_text(encoding="utf-8"))
            src_lbl = f"registry({reg_path.name})"
        else:
            reg_obj = registry
            src_lbl = "registry"
        sources.append(src_lbl)
        a_reg, h_reg = _extract_worlds_from_registry(
            reg_obj,
            source_label=src_lbl,
            allow_explicit_held_out=allow_explicit_held_out_in_registry,
        )
        active_pairs.extend(a_reg)
        held_out_worlds.extend(h_reg)

    if ckpt is not None:
        sources.append("ckpt")
        a_ck, h_ck = _extract_worlds_from_ckpt(
            ckpt,
            source_label="ckpt",
            allow_explicit_held_out=allow_explicit_held_out_in_registry,
        )
        active_pairs.extend(a_ck)
        held_out_worlds.extend(h_ck)

    if fisher_npz is not None:
        if isinstance(fisher_npz, (str, Path)):
            fp = Path(fisher_npz)
            if not fp.exists():
                raise FileNotFoundError(f"Fisher NPZ not found: {fp}")
            with np.load(fp, allow_pickle=True) as zf:
                fb_dict: Dict[str, Any] = {k: zf[k] for k in zf.files}
            src_fb = f"fisher_npz({fp.name})"
        else:
            fb_dict = dict(fisher_npz)
            src_fb = "fisher_npz"
        sources.append(src_fb)
        if "labels" in fb_dict:
            labels_fb = [str(x) for x in np.asarray(fb_dict["labels"]).reshape(-1)]
            ho_fb = (
                [bool(x) for x in np.asarray(fb_dict["held_out"]).reshape(-1)]
                if "held_out" in fb_dict
                else [False] * len(labels_fb)
            )
            if len(ho_fb) != len(labels_fb):
                ho_fb = [False] * len(labels_fb)
            for idx, (lbl, is_ho) in enumerate(zip(labels_fb, ho_fb)):
                if allow_explicit_held_out_in_registry and is_ho:
                    held_out_worlds.append(lbl)
                else:
                    active_pairs.append((f"{src_fb}.labels[{idx}]", lbl))

    if uq_bundle is not None:
        sources.append("uq_bundle")
        meta = getattr(uq_bundle, "metadata", None) if not isinstance(uq_bundle, Mapping) else uq_bundle.get("metadata")
        meta = dict(meta or {})
        if isinstance(meta, Mapping):
            for key in ("world_names", "trained_world_names", "labels"):
                seq = meta.get(key)
                if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes)):
                    for idx, lbl in enumerate(seq):
                        active_pairs.append((f"uq_bundle.metadata.{key}[{idx}]", str(lbl)))

    if not active_pairs:
        raise ValueError(
            "OOD provenance guard failed closed: zero active world names found across provided sources "
            f"{sources!r}. Supply non-empty world_names, registry, ckpt, fisher_npz, or uq_bundle metadata."
        )

    leaks: List[Dict[str, str]] = []
    for src, lbl in active_pairs:
        hits = match_ood_benchmarks(lbl, ood_ids)
        for bid in hits:
            leaks.append({"source": src, "world_name": lbl, "matched_benchmark": bid})

    unique_trained = tuple(dict.fromkeys(lbl for _, lbl in active_pairs))
    unique_held = tuple(dict.fromkeys(held_out_worlds))
    audit = OODProvenanceAudit(
        passed=(len(leaks) == 0),
        ood_benchmarks_checked=ood_ids,
        sources_checked=tuple(sources),
        n_trained_worlds_checked=len(unique_trained),
        trained_world_names=unique_trained,
        explicitly_held_out_worlds=unique_held,
        leaked_matches=tuple(leaks),
    )
    if leaks:
        detail = "; ".join(
            f"{m['matched_benchmark']} matched in {m['source']}={m['world_name']!r}" for m in leaks[:8]
        )
        raise OODLeakageError(
            f"STRICT OOD LEAKAGE DETECTED ({len(leaks)} match(es)): {detail}. "
            "Refusing to evaluate leaked generator as true OOD."
        )
    return audit


__all__ = [
    "CANONICAL_OOD_BENCHMARKS",
    "OOD_BENCHMARK_SPECS",
    "OODLeakageError",
    "OODProvenanceAudit",
    "assert_ood_generators_strictly_held_out",
    "match_ood_benchmarks",
    "DEFAULT_C_MASKED_EXCLUDED_WORLDS",
    "DEFAULT_T1XT2_BETA2_EXPLICIT_LR4",
    "DEFAULT_T1XT2_BETA2_OPAQUE_SPLIT",
    "DEFAULT_T1XT2_V25_BETA2_CONF90_EXPLICIT_LR4",
    "DEFAULT_T1XT2_V25_BETA2_CONF90_OPAQUE_SPLIT",
    "DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4",
    "DEFAULT_T1XT2_V25_BETA2_OPAQUE_SPLIT",
    "DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4",
    "DEFAULT_T1XT2_V25_DELTA0_80D_OPAQUE_SPLIT",
    "DEFAULT_T1XT2_V25_GATE_QUANTILE",
    "DEFAULT_T1XT2_V25_MIN_DELTA_CAL",
    "DEFAULT_T1XT2_V25_N_REF",
    "DEFAULT_T1XT2_V25_OOD_CORR_SHRINK",
    "DEFAULT_T1XT2_V25_OPAQUE_STUDENT_DF",
    "DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT",
    "DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT",
    "DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1",
    "DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0",
    "DEFAULT_T1XT2_V25_TOP_K",
    "DEFAULT_T1XT2_V2_BETA2_CONF90_EXPLICIT_LR4",
    "DEFAULT_T1XT2_V2_BETA2_CONF90_OPAQUE_SPLIT",
    "DEFAULT_T1XT2_V2_BETA2_EXPLICIT_LR4",
    "DEFAULT_T1XT2_V2_BETA2_OPAQUE_SPLIT",
    "DEFAULT_T1XT2_V2_DELTA0",
    "DEFAULT_T1XT2_V2_GATE_QUANTILE",
    "DEFAULT_T1XT2_V2_N_REF",
    "DEFAULT_T1XT2_V2_OOD_CORR_SHRINK",
    "DEFAULT_T1XT2_V2_TOP_K",
    "DEFAULT_T1_BETA2_1SIGMA",
    "DEFAULT_T1_D0",
    "DEFAULT_T1_FIXED_ETA1",
    "DEFAULT_T1_FIXED_TAU0",
    "DEFAULT_T1_SHRINKAGE_MODE",
    "SUPPORTED_T1_SHRINKAGE_MODES",
    "LogfoT1Calibration",
    "NuisanceProjectorResult",
    "PhysicalOodGateResult",
    "RankAwareShrinkageResult",
    "T1xT2UnifiedInterval",
    "TwoTermT1Band",
    "build_exposure_invariant_nuisance_projector",
    "build_physical_reference_blocks",
    "calibrate_term2_logfo",
    "compute_exact_term1_cov",
    "compute_excess_ood_stat",
    "compute_invariant_v25_t1_cov",
    "compute_loo_blended_scale",
    "compute_pure_nullspace_term1_sigma",
    "compute_rank_aware_t1_shrinkage",
    "compute_t1xt2_joint_covariance",
    "compute_t1xt2_unified_interval",
    "compute_two_term_t1_band",
    "compute_v25_term1_cov",
    "convolve_signed_boot_with_gaussian",
    "estimate_c_noise_analytic",
    "estimate_c_noise_from_boot",
    "eval_block_ood_stats",
    "evaluate_v25_ood_gate",
    "evaluate_v2_ood_gate",
    "normal_two_sided_z",
    "run_exposure_invariant_v25_ood_gate",
    "verify_gauss_markov_excess_risk",
]
