"""Track 5b-1: Full Cross-Nucleus Joint Adaptation, Dual-Nucleus p0 Audit & Blind Cross-CH UQ.

Composes MicroBooNE ``arXiv:2609.40237`` + ``arXiv:2402.19216`` (``nu14_Ar40``, shared BNB flux
``flux_corr_rho = 1.0``) with independent-beamline hydrocarbon (``CH`` / ``nu14_C12``) experiments
— T2K ND280 STV (``beamline="t2k_nd280_fhc"``) and/or MINERvA LE STV (``beamline="numi_le_fhc"``)
— with exact ``rho = 0.0`` cross-beamline block-diagonality (``< 1e-12``) inside
``MultiExperimentRateShapeTarget``.

Core building blocks:
  1. ``build_cross_nucleus_joint_target`` & ``verify_cross_beamline_block_diagonality``:
     Constructs exact block-diagonal cross-beamline joint covariances supporting
     ``fit_mode in {"mb_plus_t2k", "mb_plus_minerva", "mb_t2k_minerva"}``, dynamic energy support
     ``[e_lo, e_hi)`` (legacy ``0.20`` GeV and Stream A ``0.11`` GeV; strict ``9-10 GeV`` exclusion),
     arbitrary world count ``W`` (``W=11`` and ``W>=16``), and optional Cauchy-Schwarz conservative
     multi-projection scaling (``ch_cov_policy in {"unscaled", "conservative_block"}``).
  2. ``C12LogSplineRateShift`` & ``PerNucleusRateConfig``:
     Orthogonal log-E cubic B-spline rate shift for ``nu14_C12`` with strict per-nucleus parameter
     isolation between ``theta_rate_ar40`` (``Ar40`` ``BLogSplineRateModel``) and ``theta_rate_c12``
     (``C12`` ``RateHeadM2`` + spline residual), alongside ``shared_z_native_c12`` and
     ``carried_ar40_spline`` ablation policies.
  3. Variance-reduced cross-nucleus importance-sampling estimators, exact zero-sum neural backprop
     weights, and equilibrated Woodbury Gauss-Newton solver (``solve_cross_nucleus_xi_gn_step``)
     coupling shared ``z'``, per-nucleus rate shifts, and ``expanded_v2`` LoRA (``SC_LORA_RMS_FIX=1``).
  4. ``DualNucleusDisjointP0AuditBank``:
     Independent strictly disjoint held-out ``p_0`` forward-KL & ESS audit banks on BOTH ``Ar40``
     and ``C12`` to certify zero anchor-bank overfitting across both nuclear targets.
  5. ``compute_cross_nucleus_tension_summary`` & ``evaluate_cross_nucleus_blind_ch_transfer_uq``:
     Wraps ``compute_dataset_tension_diagnostic`` at both all-block and grouped ``Ar40``-vs-``CH``
     granularities, propagates Track 3 ``rank_aware_neff`` ``T1 x T2`` transfer covariance onto the
     blind cross-CH holdout (Fit A: ``MB+T2K -> blind MINERvA``; Fit B: ``MB+MINERvA -> blind T2K``)
     with exact ``rho = 0.0`` cross-beamline invariance, and computes the exact rank-1 coherent
     normalization vs shape-only T1 band decomposition.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla

from nutmeg.uq.external_ch_experiments import (
    MINERVA_STV_HEADLINE_OBSERVABLES,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
    T2K_STV_OBSERVABLES,
    ExternalObservableData,
    MINERvALESTVEvaluator,
    T2KND280STVEvaluator,
    _calibrate_beta2_external,
    compute_shape_subspace_v25_t1_cov,
    interpolate_ar40_spline_delta_to_grid,
    whitened_quad_nll_and_coverage,
)
from nutmeg.uq.joint_rate_shape import (
    DatasetTensionResult,
    ExperimentBlockSpec,
    MultiExperimentRateShapeTarget,
    _equilibrated_solve,
    build_microboone_2609_2402_joint_target,
    compute_dataset_tension_diagnostic,
    evaluate_multi_experiment_bma_and_tension,
    inflate_t1_cov_for_tension,
    replace_target_covariance,
)
from nutmeg.uq.microboone_2402_19216 import (
    NON_REDUNDANT_1D_BLOCKS,
    SIGMA_1E38_TO_1E36,
    MicroBooNE240219216Evaluator,
)
from nutmeg.uq.microboone_2609_40237 import (
    MicroBooNE260940237Operator,
)
from nutmeg.uq.priors import (
    StructuredPriorResult,
    build_structured_prior_cov,
    compute_fisher_geometry_weights,
    whiten_zmap_embeddings_by_fisher,
)
from nutmeg.uq.rate_flux import (
    BLogSplineRateModel,
    _eval_clamped_bspline_basis,
    _second_diff_matrix,
    compute_same_beamline_transfer_cov,
)
from nutmeg.uq.t1_bounds import (
    DEFAULT_T1_SHRINKAGE_MODE,
    compute_invariant_v25_t1_cov,
    evaluate_v25_ood_gate,
    run_exposure_invariant_v25_ood_gate,
)

# ---------------------------------------------------------------------------
# Constants & Policies
# ---------------------------------------------------------------------------
FIT_MODES: Tuple[str, ...] = ("mb_plus_t2k", "mb_plus_minerva", "mb_t2k_minerva")
BLIND_EVAL_TARGETS: Tuple[str, ...] = ("minerva", "t2k", "none")
RATE_SHIFT_MODES: Tuple[str, ...] = ("per_nucleus_spline", "shared_z_native_c12", "carried_ar40_spline")
CH_COV_POLICIES: Tuple[str, ...] = ("unscaled", "conservative_block")

BEAMLINE_BNB: str = "bnb"
BEAMLINE_T2K: str = "t2k_nd280_fhc"
BEAMLINE_MINERVA: str = "numi_le_fhc"

CHANNEL_AR40: str = "nu14_Ar40"
CHANNEL_C12: str = "nu14_C12"

KL_AUDIT_SEED_OFFSET_AR40: int = 777777
KL_AUDIT_SEED_OFFSET_C12: int = 888888


def default_blind_eval_for_fit_mode(fit_mode: str) -> str:
    """Return the canonical strictly blind cross-CH holdout for a given ``fit_mode``."""
    mode = str(fit_mode).strip().lower()
    if mode == "mb_plus_t2k":
        return "minerva"
    if mode == "mb_plus_minerva":
        return "t2k"
    if mode == "mb_t2k_minerva":
        return "none"
    raise ValueError(f"Unsupported fit_mode={fit_mode!r}; expected one of {FIT_MODES}")


def fitted_ch_experiments_for_fit_mode(fit_mode: str) -> Tuple[str, ...]:
    """Return tuple of CH experiment keys included in the training target for ``fit_mode``."""
    mode = str(fit_mode).strip().lower()
    if mode == "mb_plus_t2k":
        return ("t2k",)
    if mode == "mb_plus_minerva":
        return ("minerva",)
    if mode == "mb_t2k_minerva":
        return ("t2k", "minerva")
    raise ValueError(f"Unsupported fit_mode={fit_mode!r}; expected one of {FIT_MODES}")


# ---------------------------------------------------------------------------
# 1. Per-Nucleus Log-E Cubic B-Spline Rate Shift (C12 vs Ar40 Isolation)
# ---------------------------------------------------------------------------
class C12LogSplineRateShift:
    """Orthogonal log-E clamped cubic B-spline rate shift for ``nu14_C12`` on ``[e_lo, e_hi)``.

    Models an additive log cross-section correction on top of ``RateHeadM2``:
        log sigma_tot^{C12}(E; z', theta_C, theta_rate_c12)
            = log sigma_tot,native^{C12}(E; z', theta_C) + B_{C12}(E) @ theta_rate_c12
    where column 0 is constant overall normalization (``1``) and columns ``1..K-1`` are zero-mean
    orthonormal smooth log-E B-spline shape modes ordered from smoothest to wiggliest with discrete
    second-difference roughness prior matching ``BLogSplineRateModel``.
    """

    def __init__(
        self,
        *,
        e_lo_gev: float = MODEL_E_MIN_GEV,
        e_hi_gev: float = MODEL_E_MAX_GEV,
        n_knots: int = 5,
        n_ref_grid: int = 128,
        norm_prior_sd: float = 0.25,
        shape_prior_sd: float = 0.08,
        shape_smooth_weight: float = 4.0,
        lock_norm_offset: bool = False,
        allow_high_e_beyond_9_gev: bool = False,
    ) -> None:
        e_lo = float(e_lo_gev)
        e_hi = float(e_hi_gev)
        if not (math.isfinite(e_lo) and math.isfinite(e_hi)) or e_lo <= 0.0 or e_lo >= e_hi:
            raise ValueError(f"Invalid C12 energy support [{e_lo}, {e_hi})")
        if not allow_high_e_beyond_9_gev and e_hi > MODEL_E_MAX_GEV + 1e-12:
            raise ValueError(
                f"C12 upper energy bound e_hi={e_hi} GeV violates strict 9-10 GeV exclusion (max {MODEL_E_MAX_GEV})"
            )
        k_knots = int(n_knots)
        if k_knots < 0:
            raise ValueError(f"n_knots must be >= 0, got {n_knots!r}")
        if float(norm_prior_sd) <= 0.0 or float(shape_prior_sd) <= 0.0 or float(shape_smooth_weight) < 0.0:
            raise ValueError("Prior standard deviations must be positive and smooth_weight non-negative")

        self.e_lo_gev = e_lo
        self.e_hi_gev = e_hi
        self.log_e_lo = math.log(e_lo)
        self.log_e_hi = math.log(e_hi)
        self.log_e_span = max(self.log_e_hi - self.log_e_lo, 1e-12)
        self.n_knots = k_knots
        self.norm_prior_sd = float(norm_prior_sd)
        self.shape_prior_sd = float(shape_prior_sd)
        self.shape_smooth_weight = float(shape_smooth_weight)
        self.lock_norm_offset = bool(lock_norm_offset)

        n_ref = max(int(n_ref_grid), max(k_knots * 4, 32))
        self.u_ref = np.linspace(0.0, 1.0, n_ref, dtype=np.float64)
        self.e_ref_gev = np.exp(self.log_e_lo + self.u_ref * self.log_e_span)

        if k_knots == 0:
            self._degree = 0
            self._m_perp = np.zeros((0, 0), dtype=np.float64)
            self.roughness_matrix = np.zeros((0, 0), dtype=np.float64)
            self.prior_precision = np.zeros((0, 0), dtype=np.float64)
            self.prior_cov = np.zeros((0, 0), dtype=np.float64)
        elif k_knots == 1:
            self._degree = 0
            self._m_perp = np.zeros((1, 0), dtype=np.float64)
            self.roughness_matrix = np.zeros((0, 0), dtype=np.float64)
            self.prior_precision = np.array([[1.0 / (self.norm_prior_sd ** 2)]], dtype=np.float64)
            self.prior_cov = np.array([[self.norm_prior_sd ** 2]], dtype=np.float64)
        else:
            deg = min(3, k_knots - 1)
            self._degree = int(deg)
            s_raw = _eval_clamped_bspline_basis(self.u_ref, n_basis=k_knots, degree=deg)  # (N_ref, K)
            # Linear transform M_perp mapping raw B-spline evaluations S(u) -> orthonormal zero-mean shape modes!
            s_cent = s_raw - np.mean(s_raw, axis=0, keepdims=True)
            # SVD on s_cent / sqrt(N_ref) -> U @ diag(sv) @ Vt; shape modes = S @ V[:, :K-1] / sv[:K-1]
            _, sv, vt = np.linalg.svd(s_cent / math.sqrt(float(n_ref)), full_matrices=False)
            n_sh = k_knots - 1
            if sv.size < n_sh or sv[n_sh - 1] <= 1e-12 * max(float(sv[0]), 1e-30):
                raise ValueError(f"Degenerate C12 B-spline basis for n_knots={k_knots}")
            # Project each column of Vt[:n_sh]^T so S_raw @ m0 has exact zero mean and unit RMS on u_ref
            m0 = vt[:n_sh, :].T / sv[:n_sh][None, :]
            # Subtract constant component from m0 using partition-of-unity (S_raw @ 1_K == 1_{N_ref}!)
            col_means = np.mean(s_raw @ m0, axis=0)
            m0 = m0 - col_means[None, :]
            b0 = s_raw @ m0
            # Re-orthonormalize via QR on b0 / sqrt(N_ref) to machine precision
            q_orth, r_tri = np.linalg.qr(b0 / math.sqrt(float(n_ref)))
            m_orth = sla.solve_triangular(r_tri, m0.T, lower=False).T
            # Order modes from smoothest to wiggliest via discrete second-difference roughness
            d2 = _second_diff_matrix(n_ref)
            b_orth = s_raw @ m_orth
            r0 = (d2 @ b_orth).T @ (d2 @ b_orth)
            r0 = 0.5 * (r0 + r0.T)
            _, vec_r = np.linalg.eigh(r0)
            m_perp = m_orth @ vec_r
            b_perp = s_raw @ m_perp
            for j in range(n_sh):
                col = b_perp[:, j]
                slope = float(col[-1] - col[0])
                if abs(slope) > 1e-12:
                    if slope < 0.0:
                        m_perp[:, j] = -m_perp[:, j]
                        b_perp[:, j] = -col
                else:
                    idx_m = int(np.argmax(np.abs(col)))
                    if col[idx_m] < 0.0:
                        m_perp[:, j] = -m_perp[:, j]
                        b_perp[:, j] = -col

            r_mat = (d2 @ b_perp).T @ (d2 @ b_perp)
            r_mat = 0.5 * (r_mat + r_mat.T)
            mean_rough = max(float(np.trace(r_mat)) / float(n_sh), 1e-12)
            p_shape = (1.0 / (self.shape_prior_sd ** 2)) * (
                np.eye(n_sh, dtype=np.float64) + self.shape_smooth_weight * (r_mat / mean_rough)
            )
            p_shape = 0.5 * (p_shape + p_shape.T)

            p_rate = np.zeros((k_knots, k_knots), dtype=np.float64)
            p_rate[0, 0] = 1.0 / (self.norm_prior_sd ** 2)
            p_rate[1:, 1:] = p_shape
            c_rate = np.linalg.inv(p_rate)
            c_rate = 0.5 * (c_rate + c_rate.T)

            self._m_perp = m_perp
            self.roughness_matrix = r_mat
            self.prior_precision = p_rate
            self.prior_cov = c_rate

    def coerce_theta(self, theta: Optional[np.ndarray]) -> np.ndarray:
        if theta is None:
            return np.zeros(self.n_knots, dtype=np.float64)
        th = np.asarray(theta, dtype=np.float64).reshape(-1).copy()
        if th.shape != (self.n_knots,):
            raise ValueError(f"theta_rate_c12 must have shape ({self.n_knots},), got {th.shape}")
        if self.lock_norm_offset and self.n_knots >= 1:
            th[0] = 0.0
        return th

    def eval_basis(self, e_gev: np.ndarray) -> np.ndarray:
        """Evaluate ``B_{C12}(E)`` of shape ``(B, K_c12)`` on any positive energy grid."""
        e = np.asarray(e_gev, dtype=np.float64).reshape(-1)
        if e.size == 0 or np.any(e <= 0.0):
            raise ValueError("e_gev must be a non-empty array of positive energies")
        if self.n_knots == 0:
            return np.zeros((e.size, 0), dtype=np.float64)
        if self.n_knots == 1:
            b = np.ones((e.size, 1), dtype=np.float64)
            if self.lock_norm_offset:
                b[:, 0] = 0.0
            return b
        u = np.clip((np.log(e) - self.log_e_lo) / self.log_e_span, 0.0, 1.0)
        s_u = _eval_clamped_bspline_basis(u, n_basis=self.n_knots, degree=self._degree)
        b_perp = s_u @ self._m_perp
        b_full = np.column_stack([np.ones(e.size, dtype=np.float64), b_perp])
        if self.lock_norm_offset:
            b_full[:, 0] = 0.0
        return b_full

    def eval_delta_and_basis(
        self, e_gev: np.ndarray, theta: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(delta_c12 [B], basis_c12 [B, K_c12])`` satisfying ``delta == basis @ theta``."""
        th = self.coerce_theta(theta)
        b_mat = self.eval_basis(e_gev)
        if self.n_knots == 0:
            return np.zeros(b_mat.shape[0], dtype=np.float64), b_mat
        return b_mat @ th, b_mat

    def prior_penalty_and_grad(
        self, theta: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Return ``(0.5 * th^T P th, P @ th, P)`` for Gaussian prior regularization."""
        th = self.coerce_theta(theta)
        if self.n_knots == 0:
            return 0.0, np.zeros(0, dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
        grad = self.prior_precision @ th
        if self.lock_norm_offset and self.n_knots >= 1:
            grad[0] = 0.0
        return 0.5 * float(th @ grad), grad, self.prior_precision.copy()


@dataclass(frozen=True)
class PerNucleusRateConfig:
    """Explicit parameter layout & per-nucleus isolation contract for ``[z', theta_ar40, theta_c12 (, theta_p)]``."""

    z_dim: int
    k_ar40: int
    k_c12: int
    rate_shift_mode: str = "per_nucleus_spline"
    k_p: int = 0

    def __post_init__(self) -> None:
        mode = str(self.rate_shift_mode).strip().lower()
        if mode not in RATE_SHIFT_MODES:
            raise ValueError(f"Unsupported rate_shift_mode={self.rate_shift_mode!r}; expected one of {RATE_SHIFT_MODES}")
        if self.z_dim <= 0 or self.k_ar40 < 0 or self.k_c12 < 0 or self.k_p < 0:
            raise ValueError(
                f"Invalid dimensions: z_dim={self.z_dim}, k_ar40={self.k_ar40}, k_c12={self.k_c12}, k_p={self.k_p}"
            )
        if mode != "per_nucleus_spline" and self.k_c12 != 0:
            raise ValueError(f"k_c12 must be 0 when rate_shift_mode={mode!r}, got {self.k_c12}")

    @property
    def d_xi(self) -> int:
        return int(self.z_dim + self.k_ar40 + self.k_c12 + self.k_p)

    @property
    def slice_z(self) -> slice:
        return slice(0, self.z_dim)

    @property
    def slice_ar40(self) -> slice:
        return slice(self.z_dim, self.z_dim + self.k_ar40)

    @property
    def slice_c12(self) -> slice:
        return slice(self.z_dim + self.k_ar40, self.z_dim + self.k_ar40 + self.k_c12)

    @property
    def slice_p(self) -> slice:
        return slice(self.z_dim + self.k_ar40 + self.k_c12, self.d_xi)

    def pack_xi(
        self,
        z: np.ndarray,
        theta_ar40: Optional[np.ndarray] = None,
        theta_c12: Optional[np.ndarray] = None,
        theta_p: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        zv = np.asarray(z, dtype=np.float64).reshape(self.z_dim)
        ta = (
            np.zeros(self.k_ar40, dtype=np.float64)
            if theta_ar40 is None
            else np.asarray(theta_ar40, dtype=np.float64).reshape(self.k_ar40)
        )
        tc = (
            np.zeros(self.k_c12, dtype=np.float64)
            if theta_c12 is None
            else np.asarray(theta_c12, dtype=np.float64).reshape(self.k_c12)
        )
        tp = (
            np.zeros(self.k_p, dtype=np.float64)
            if theta_p is None
            else np.asarray(theta_p, dtype=np.float64).reshape(self.k_p)
        )
        return np.concatenate([zv, ta, tc, tp], axis=0)

    def unpack_xi(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xv = np.asarray(xi, dtype=np.float64).reshape(self.d_xi)
        return xv[self.slice_z].copy(), xv[self.slice_ar40].copy(), xv[self.slice_c12].copy()

    def unpack_xi_full(self, xi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xv = np.asarray(xi, dtype=np.float64).reshape(self.d_xi)
        return xv[self.slice_z].copy(), xv[self.slice_ar40].copy(), xv[self.slice_c12].copy(), xv[self.slice_p].copy()

    def embed_p_vec(self, v_z: np.ndarray, v_p: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed a ``nu14_p`` vector ``(v_z, v_p)`` into ``R^{d_xi}`` with exact 0 on ``ar40`` and ``c12``."""
        out = np.zeros(self.d_xi, dtype=np.float64)
        out[self.slice_z] = np.asarray(v_z, dtype=np.float64).reshape(self.z_dim)
        if self.k_p > 0 and v_p is not None:
            out[self.slice_p] = np.asarray(v_p, dtype=np.float64).reshape(self.k_p)
        return out

    def embed_p_scores(self, s_z: np.ndarray, s_p: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed per-event ``nu14_p`` scores ``(N, z_dim)`` + ``(N, k_p)`` -> ``(N, d_xi)``."""
        sz = np.asarray(s_z, dtype=np.float64)
        n = int(sz.shape[0])
        out = np.zeros((n, self.d_xi), dtype=np.float64)
        out[:, self.slice_z] = sz
        if self.k_p > 0 and s_p is not None:
            out[:, self.slice_p] = np.asarray(s_p, dtype=np.float64)
        return out

    def embed_ar40_vec(self, v_z: np.ndarray, v_ar40: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed an ``Ar40``-only vector ``(v_z, v_ar40)`` into ``R^{d_xi}`` with exact 0 on ``theta_c12``."""
        out = np.zeros(self.d_xi, dtype=np.float64)
        out[self.slice_z] = np.asarray(v_z, dtype=np.float64).reshape(self.z_dim)
        if self.k_ar40 > 0 and v_ar40 is not None:
            out[self.slice_ar40] = np.asarray(v_ar40, dtype=np.float64).reshape(self.k_ar40)
        return out

    def embed_ar40_scores(self, s_z: np.ndarray, s_ar40: Optional[np.ndarray] = None) -> np.ndarray:
        """Embed per-event ``Ar40`` scores ``(N, z_dim)`` + ``(N, k_ar40)`` -> ``(N, d_xi)`` (exact 0 on ``c12``)."""
        sz = np.asarray(s_z, dtype=np.float64)
        n = int(sz.shape[0])
        out = np.zeros((n, self.d_xi), dtype=np.float64)
        out[:, self.slice_z] = sz
        if self.k_ar40 > 0 and s_ar40 is not None:
            out[:, self.slice_ar40] = np.asarray(s_ar40, dtype=np.float64)
        return out

    def embed_c12_vec(
        self,
        v_z: np.ndarray,
        *,
        v_c12: Optional[np.ndarray] = None,
        v_carried_ar40: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Embed a ``C12`` vector into ``R^{d_xi}`` respecting strict per-nucleus rate isolation."""
        out = np.zeros(self.d_xi, dtype=np.float64)
        out[self.slice_z] = np.asarray(v_z, dtype=np.float64).reshape(self.z_dim)
        if self.rate_shift_mode == "per_nucleus_spline":
            if self.k_c12 > 0 and v_c12 is not None:
                out[self.slice_c12] = np.asarray(v_c12, dtype=np.float64).reshape(self.k_c12)
        elif self.rate_shift_mode == "carried_ar40_spline":
            if self.k_ar40 > 0 and v_carried_ar40 is not None:
                out[self.slice_ar40] = np.asarray(v_carried_ar40, dtype=np.float64).reshape(self.k_ar40)
        # In shared_z_native_c12 mode, both ar40 and c12 rate slices remain exact 0.0!
        return out

    def embed_c12_scores(
        self,
        s_z: np.ndarray,
        *,
        s_c12: Optional[np.ndarray] = None,
        s_carried_ar40: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Embed per-event ``C12`` scores into ``(N, d_xi)`` respecting strict per-nucleus rate isolation."""
        sz = np.asarray(s_z, dtype=np.float64)
        n = int(sz.shape[0])
        out = np.zeros((n, self.d_xi), dtype=np.float64)
        out[:, self.slice_z] = sz
        if self.rate_shift_mode == "per_nucleus_spline":
            if self.k_c12 > 0 and s_c12 is not None:
                out[:, self.slice_c12] = np.asarray(s_c12, dtype=np.float64)
        elif self.rate_shift_mode == "carried_ar40_spline":
            if self.k_ar40 > 0 and s_carried_ar40 is not None:
                out[:, self.slice_ar40] = np.asarray(s_carried_ar40, dtype=np.float64)
        return out


def compute_c12_rate_delta_and_basis(
    e_gev: np.ndarray,
    *,
    rate_shift_mode: str,
    c12_spline: Optional[C12LogSplineRateShift] = None,
    theta_rate_c12: Optional[np.ndarray] = None,
    ar40_rate_model: Optional[BLogSplineRateModel] = None,
    theta_rate_ar40: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate additive ``nu14_C12`` log-rate shift & derivatives under the active ``rate_shift_mode``."""
    e = np.asarray(e_gev, dtype=np.float64).reshape(-1)
    mode = str(rate_shift_mode).strip().lower()
    if mode not in RATE_SHIFT_MODES:
        raise ValueError(f"Unsupported rate_shift_mode={rate_shift_mode!r}")

    k_ar = 0 if ar40_rate_model is None else int(ar40_rate_model.n_knots)
    k_c12 = 0 if c12_spline is None else int(c12_spline.n_knots)

    if mode == "per_nucleus_spline":
        if c12_spline is not None and k_c12 > 0:
            delta_b, b_c12 = c12_spline.eval_delta_and_basis(e, theta_rate_c12)
        else:
            delta_b = np.zeros(e.size, dtype=np.float64)
            b_c12 = np.zeros((e.size, k_c12), dtype=np.float64)
        b_ar40 = np.zeros((e.size, k_ar), dtype=np.float64)
    elif mode == "carried_ar40_spline":
        if ar40_rate_model is None:
            raise ValueError("ar40_rate_model is required for rate_shift_mode='carried_ar40_spline'")
        th_ar = (
            np.zeros(k_ar, dtype=np.float64)
            if theta_rate_ar40 is None
            else np.asarray(theta_rate_ar40, dtype=np.float64).reshape(k_ar)
        )
        delta_b, b_ar40 = interpolate_ar40_spline_delta_to_grid(ar40_rate_model, th_ar, e)
        b_c12 = np.zeros((e.size, 0), dtype=np.float64)
    else:  # shared_z_native_c12
        delta_b = np.zeros(e.size, dtype=np.float64)
        b_ar40 = np.zeros((e.size, k_ar), dtype=np.float64)
        b_c12 = np.zeros((e.size, 0), dtype=np.float64)

    return {
        "delta_c12_b": delta_b,
        "basis_c12": b_c12,
        "basis_carried_ar40": b_ar40,
    }


# ---------------------------------------------------------------------------
# 2. Cross-Nucleus Joint Target Builder & Exact rho = 0 Block-Diagonality Audit
# ---------------------------------------------------------------------------
def build_ch_experiment_block_specs(
    exp_key: str,
    evaluator: T2KND280STVEvaluator | MINERvALESTVEvaluator,
    *,
    observable_names: Optional[Sequence[str]] = None,
    ch_cov_policy: str = "unscaled",
    n_ref_wphys: float = 10000.0,
    objective_mode: str = "additive",
) -> Tuple[List[ExperimentBlockSpec], Dict[str, float]]:
    """Build ``ExperimentBlockSpec`` list for T2K or MINERvA CH observables (``j_flux=None``, ``rho=0``).

    When ``ch_cov_policy == "conservative_block"`` and ``K = len(observable_names) > 1``, scales
    each 1-D projection covariance by ``K`` (exact Cauchy-Schwarz upper bound ``Sigma_true <= K * diag(C_k)``)
    so multiple 1-D projections of the same CH sample without a published inter-observable covariance
    never double/triple/quadruple-count CH normalization or over-shrink ``T2``. When ``K == 1`` or
    ``ch_cov_policy == "unscaled"``, scale is exact ``1.0``.
    """
    ek = str(exp_key).strip().lower()
    if ek == "t2k":
        beamline = BEAMLINE_T2K
        default_obs = T2K_STV_OBSERVABLES
    elif ek == "minerva":
        beamline = BEAMLINE_MINERVA
        default_obs = tuple(k for k in MINERVA_STV_HEADLINE_OBSERVABLES if k in evaluator.observables)
    else:
        raise ValueError(f"Unsupported CH exp_key={exp_key!r}; expected 't2k' or 'minerva'")

    policy = str(ch_cov_policy).strip().lower()
    if policy not in CH_COV_POLICIES:
        raise ValueError(f"Unsupported ch_cov_policy={ch_cov_policy!r}; expected one of {CH_COV_POLICIES}")
    obj_mode = str(objective_mode).strip().lower()
    if obj_mode not in ("additive", "norm_shape_bd"):
        raise ValueError(f"Unsupported objective_mode={objective_mode!r}; expected 'additive' or 'norm_shape_bd'")

    obs_list = tuple(default_obs if observable_names is None else observable_names)
    if not obs_list:
        raise ValueError(f"observable_names for {ek!r} must be non-empty")

    cov_scale = float(len(obs_list)) if (policy == "conservative_block" and len(obs_list) > 1) else 1.0
    specs: List[ExperimentBlockSpec] = []
    scale_by_block: Dict[str, float] = {}
    for on in obs_list:
        obs = evaluator.observable(on)
        bname = f"{ek}_{on}"
        if obj_mode == "norm_shape_bd":
            raw_spec = obs.to_norm_shape_block_spec(
                beamline=beamline,
                channel=CHANNEL_C12,
                n_ref_wphys=n_ref_wphys,
                block_name=bname,
            )
        else:
            raw_spec = obs.to_experiment_block_spec(
                beamline=beamline,
                channel=CHANNEL_C12,
                n_ref_wphys=n_ref_wphys,
                block_name=bname,
            )
        if cov_scale != 1.0:
            meta = dict(raw_spec.metadata)
            meta["ch_cov_policy"] = policy
            meta["ch_cov_scale"] = cov_scale
            meta["ch_exp_key"] = ek
            spec = ExperimentBlockSpec(
                name=raw_spec.name,
                beamline=raw_spec.beamline,
                channel=raw_spec.channel,
                y_data=raw_spec.y_data.copy(),
                c_tot=cov_scale * raw_spec.c_tot,
                j_flux=None,
                w_phys=raw_spec.w_phys.copy() if raw_spec.w_phys is not None else None,
                unit_scale_to_1e38=raw_spec.unit_scale_to_1e38,
                metadata=meta,
            )
        else:
            meta = dict(raw_spec.metadata)
            meta["ch_cov_policy"] = policy
            meta["ch_cov_scale"] = 1.0
            meta["ch_exp_key"] = ek
            spec = ExperimentBlockSpec(
                name=raw_spec.name,
                beamline=raw_spec.beamline,
                channel=raw_spec.channel,
                y_data=raw_spec.y_data.copy(),
                c_tot=raw_spec.c_tot.copy(),
                j_flux=None,
                w_phys=raw_spec.w_phys.copy() if raw_spec.w_phys is not None else None,
                unit_scale_to_1e38=raw_spec.unit_scale_to_1e38,
                metadata=meta,
            )
        specs.append(spec)
        scale_by_block[bname] = cov_scale
    return specs, scale_by_block


def verify_cross_beamline_block_diagonality(
    target: MultiExperimentRateShapeTarget,
    *,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Verify exact ``rho = 0.0`` cross-beamline block-diagonality on BOTH ``c_joint`` and ``w_joint``."""
    exps = target.experiments
    max_cov_abs = 0.0
    max_cov_rel = 0.0
    max_prec_abs = 0.0
    max_prec_rel = 0.0
    pairs_checked: List[Dict[str, Any]] = []

    for i, ei in enumerate(exps):
        sli = target.experiment_slices[ei.name]
        c_ii_norm = max(float(np.linalg.norm(target.c_joint[sli, sli], ord="fro")), 1e-30)
        w_ii_norm = max(float(np.linalg.norm(target.w_joint[sli, sli], ord="fro")), 1e-30)
        for j in range(i + 1, len(exps)):
            ej = exps[j]
            if ei.beamline == ej.beamline:
                continue
            slj = target.experiment_slices[ej.name]
            c_jj_norm = max(float(np.linalg.norm(target.c_joint[slj, slj], ord="fro")), 1e-30)
            w_jj_norm = max(float(np.linalg.norm(target.w_joint[slj, slj], ord="fro")), 1e-30)

            blk_c = target.c_joint[sli, slj]
            blk_w = target.w_joint[sli, slj]
            c_abs = float(np.max(np.abs(blk_c))) if blk_c.size else 0.0
            c_rel = float(np.linalg.norm(blk_c, ord="fro") / math.sqrt(c_ii_norm * c_jj_norm))
            w_abs = float(np.max(np.abs(blk_w))) if blk_w.size else 0.0
            w_rel = float(np.linalg.norm(blk_w, ord="fro") / math.sqrt(w_ii_norm * w_jj_norm))

            max_cov_abs = max(max_cov_abs, c_abs)
            max_cov_rel = max(max_cov_rel, c_rel)
            max_prec_abs = max(max_prec_abs, w_abs)
            max_prec_rel = max(max_prec_rel, w_rel)
            pairs_checked.append(
                {
                    "exp_a": ei.name,
                    "beamline_a": ei.beamline,
                    "exp_b": ej.name,
                    "beamline_b": ej.beamline,
                    "cov_max_abs": c_abs,
                    "cov_rel_fro": c_rel,
                    "prec_max_abs": w_abs,
                    "prec_rel_fro": w_rel,
                }
            )

    passed = bool(max_cov_rel <= float(tol) and max_prec_rel <= float(tol))
    return {
        "passed": passed,
        "tol": float(tol),
        "n_cross_beamline_pairs": len(pairs_checked),
        "max_cov_abs": max_cov_abs,
        "max_cov_rel_fro": max_cov_rel,
        "max_prec_abs": max_prec_abs,
        "max_prec_rel_fro": max_prec_rel,
        "beamline_rho": {k: float(v) for k, v in target.beamline_rho.items()},
        "pairs": pairs_checked,
    }


def build_cross_nucleus_joint_target(
    *,
    fit_mode: str,
    z_2609: Mapping[str, Any],
    ev2402: MicroBooNE240219216Evaluator,
    op_2609: MicroBooNE260940237Operator,
    e_mid_bnb_gev: np.ndarray,
    ev_t2k: Optional[T2KND280STVEvaluator] = None,
    ev_minerva: Optional[MINERvALESTVEvaluator] = None,
    t2k_observables: Optional[Sequence[str]] = None,
    minerva_observables: Optional[Sequence[str]] = None,
    mb_flux_corr_rho: float = 1.0,
    split_name_2609: Optional[str] = None,
    block_names_2402: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    corr_eig_tol_2402: float = 1e-11,
    h_tr_2609: Optional[np.ndarray] = None,
    h_diff_2402: Optional[np.ndarray] = None,
    y_ref_2402: Optional[np.ndarray] = None,
    flux_n_poly: int = 2,
    flux_ridge: float = 5e-2,
    max_flux_eig_frac: float = 0.95,
    opaque_max_flux_eig_frac: float = 0.85,
    det_split_frac: float = 0.80,
    n_ref_wphys: float = 10000.0,
    ch_cov_policy: str = "unscaled",
    objective_mode: str = "additive",
) -> Dict[str, Any]:
    """Build exact cross-nucleus ``MultiExperimentRateShapeTarget`` (BNB ``rho=1``, CH ``rho=0``).

    Guarantees:
      - MicroBooNE ``2609 + 2402`` share ``BNBSharedFluxBasis`` with ``beamline_rho = mb_flux_corr_rho``.
      - T2K (``t2k_nd280_fhc``) and/or MINERvA (``numi_le_fhc``) have ``beamline_rho == 0.0`` and
        EXACT ``0.0`` cross-beamline off-diagonal blocks in both ``c_joint`` and ``w_joint``.
      - Preserves ``< 1e-12`` equilibrated Woodbury dense-solve closure across all scales.
    """
    mode = str(fit_mode).strip().lower()
    if mode not in FIT_MODES:
        raise ValueError(f"Unsupported fit_mode={fit_mode!r}; expected one of {FIT_MODES}")
    obj_mode = str(objective_mode).strip().lower()
    if obj_mode not in ("additive", "norm_shape_bd"):
        raise ValueError(f"Unsupported objective_mode={objective_mode!r}; expected 'additive' or 'norm_shape_bd'")

    mb_target, flux_basis, jop_2402 = build_microboone_2609_2402_joint_target(
        z_2609,
        ev2402,
        op_2609,
        e_mid_bnb_gev,
        flux_corr_rho=float(mb_flux_corr_rho),
        split_name_2609=split_name_2609,
        block_names_2402=block_names_2402,
        corr_eig_tol_2402=corr_eig_tol_2402,
        h_tr_2609=h_tr_2609,
        h_diff_2402=h_diff_2402,
        y_ref_2402=y_ref_2402,
        flux_n_poly=flux_n_poly,
        flux_ridge=flux_ridge,
        max_flux_eig_frac=max_flux_eig_frac,
        opaque_max_flux_eig_frac=opaque_max_flux_eig_frac,
        det_split_frac=det_split_frac,
        n_ref_wphys=n_ref_wphys,
        objective_mode=obj_mode,
    )

    all_specs: List[ExperimentBlockSpec] = list(mb_target.experiments)
    ch_exps = fitted_ch_experiments_for_fit_mode(mode)
    ch_blocks_by_exp: Dict[str, List[str]] = {}
    ch_obs_by_exp: Dict[str, Tuple[str, ...]] = {}
    ch_cov_scale_by_block: Dict[str, float] = {}
    ns_by_ch_block: Dict[str, Any] = {}
    if obj_mode == "norm_shape_bd":
        beamline_rho: Dict[str, float] = {
            "bnb__norm": float(mb_flux_corr_rho),
            "bnb__shape": float(mb_flux_corr_rho),
        }
    else:
        beamline_rho = {BEAMLINE_BNB: float(mb_flux_corr_rho)}

    if "t2k" in ch_exps:
        if ev_t2k is None:
            raise ValueError(f"fit_mode={mode!r} requires ev_t2k (T2KND280STVEvaluator)")
        t2k_specs, t2k_scales = build_ch_experiment_block_specs(
            "t2k",
            ev_t2k,
            observable_names=t2k_observables,
            ch_cov_policy=ch_cov_policy,
            n_ref_wphys=n_ref_wphys,
            objective_mode=obj_mode,
        )
        all_specs.extend(t2k_specs)
        ch_blocks_by_exp["t2k"] = [s.name for s in t2k_specs]
        ch_obs_by_exp["t2k"] = tuple(str(s.metadata["observable"]) for s in t2k_specs)
        ch_cov_scale_by_block.update(t2k_scales)
        if obj_mode == "norm_shape_bd":
            for s in t2k_specs:
                ns_by_ch_block[s.name] = ev_t2k.observable(str(s.metadata["observable"])).norm_shape_transform()
        beamline_rho[BEAMLINE_T2K] = 0.0

    if "minerva" in ch_exps:
        if ev_minerva is None:
            raise ValueError(f"fit_mode={mode!r} requires ev_minerva (MINERvALESTVEvaluator)")
        min_specs, min_scales = build_ch_experiment_block_specs(
            "minerva",
            ev_minerva,
            observable_names=minerva_observables,
            ch_cov_policy=ch_cov_policy,
            n_ref_wphys=n_ref_wphys,
            objective_mode=obj_mode,
        )
        all_specs.extend(min_specs)
        ch_blocks_by_exp["minerva"] = [s.name for s in min_specs]
        ch_obs_by_exp["minerva"] = tuple(str(s.metadata["observable"]) for s in min_specs)
        ch_cov_scale_by_block.update(min_scales)
        if obj_mode == "norm_shape_bd":
            for s in min_specs:
                ns_by_ch_block[s.name] = ev_minerva.observable(str(s.metadata["observable"])).norm_shape_transform()
        beamline_rho[BEAMLINE_MINERVA] = 0.0

    joint_target = MultiExperimentRateShapeTarget.from_experiments(
        all_specs,
        flux_corr_rho=0.0,
        beamline_rho=beamline_rho,
        max_flux_eig_frac=float(max_flux_eig_frac),
        opaque_max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        det_split_frac=float(det_split_frac),
    )
    diag_audit = verify_cross_beamline_block_diagonality(joint_target, tol=1e-12)
    if not diag_audit["passed"]:
        raise RuntimeError(
            f"Cross-beamline block-diagonality audit failed: "
            f"max_cov_rel={diag_audit['max_cov_rel_fro']:.3e}, max_prec_rel={diag_audit['max_prec_rel_fro']:.3e}"
        )

    mb_names = tuple(mb_target.experiment_names)
    ch_names = tuple(n for n in joint_target.experiment_names if n not in mb_names)
    mb_ndof = sum(int(e.ndof) for e in mb_target.experiments)

    # Full sandwich covariance in working joint coordinates (exact c_joint when additive; restores norm-shape
    # off-diagonals c_full_ns while keeping shared BNB norm+shape flux off-diagonals intact for NSbd).
    c_full_joint = joint_target.c_joint.copy()
    if obj_mode == "norm_shape_bd":
        c_mb_full_ns = jop_2402.get("c_mb_full_ns")
        if c_mb_full_ns is None:
            raise RuntimeError("norm_shape_bd requires c_mb_full_ns from build_microboone_2609_2402_joint_target")
        c_full_joint[:mb_ndof, :mb_ndof] = np.asarray(c_mb_full_ns, dtype=np.float64)
        for bn, ns_b in ns_by_ch_block.items():
            sl_b = joint_target.experiment_slices[bn]
            sc_b = float(ch_cov_scale_by_block.get(bn, 1.0))
            c_full_joint[sl_b, sl_b] = sc_b * np.asarray(ns_b.c_full_ns, dtype=np.float64)
        c_full_joint = 0.5 * (c_full_joint + c_full_joint.T)

    return {
        "fit_mode": mode,
        "objective_mode": obj_mode,
        "joint_target": joint_target,
        "mb_target": mb_target,
        "flux_basis": flux_basis,
        "jop_2402": jop_2402,
        "ns_2609": jop_2402.get("ns_2609"),
        "ns_2402": jop_2402.get("ns_2402"),
        "ns_by_ch_block": ns_by_ch_block,
        "c_full_joint": c_full_joint,
        "mb_block_names": mb_names,
        "ch_block_names": ch_names,
        "ch_blocks_by_exp": ch_blocks_by_exp,
        "ch_obs_by_exp": ch_obs_by_exp,
        "ch_cov_policy": str(ch_cov_policy),
        "ch_cov_scale_by_block": ch_cov_scale_by_block,
        "mb_slice": slice(0, mb_ndof),
        "ch_slice": slice(mb_ndof, joint_target.ndof),
        "cross_beamline_audit": diag_audit,
    }


# ---------------------------------------------------------------------------
# 3. Fixed-p0 Discrete Forward KL & Dual-Nucleus DisjointP0AuditBank
# ---------------------------------------------------------------------------
def fixed_base_kl_stats(
    logp: np.ndarray,
    logp0_base: np.ndarray,
    ok: np.ndarray,
) -> Dict[str, Any]:
    """Exact shift-invariant, strictly non-negative forward discrete KL on a fixed ``p_0`` bank.

    Matches ``microboone_2609_40237_m2mc_pipeline._fixed_base_kl_stats`` algebraically:
        u_i = logp[i] - logp0_base[i]
        w_i = softmax_i(u_i)
        kl_base = log(mean_i exp(u_i)) - mean_i(u_i) >= 0
        dkl_dlogp[i] = w_i - 1 / N_0      (exact zero-sum!)
    """
    ok_b = np.asarray(ok, dtype=bool).reshape(-1)
    lp_arr = np.asarray(logp, dtype=np.float64).reshape(-1)
    lp0_arr = np.asarray(logp0_base, dtype=np.float64).reshape(-1)
    if not (lp_arr.size == lp0_arr.size == ok_b.size):
        raise ValueError(f"Mismatched lengths: logp={lp_arr.size}, logp0={lp0_arr.size}, ok={ok_b.size}")
    n_ok = int(np.sum(ok_b))
    if n_ok == 0:
        raise RuntimeError("No valid events in fixed p_0 bank for fixed_base_kl_stats")

    u_ok = lp_arr[ok_b] - lp0_arr[ok_b]
    u_max = float(np.max(u_ok))
    u_min = float(np.min(u_ok))
    w_raw = np.exp(np.clip(u_ok - u_max, -80.0, 0.0))
    w_sum = float(np.sum(w_raw))
    w_ok = w_raw / max(w_sum, 1e-300)

    lse_mean = u_max + float(np.log(max(w_sum / float(n_ok), 1e-300)))
    kl_base = max(float(lse_mean - float(np.mean(u_ok))), 0.0)
    ess_abs = float(1.0 / max(float(np.sum(w_ok * w_ok)), 1e-300))
    ess_base_frac = ess_abs / float(n_ok)

    dkl_dlogp = np.zeros(lp_arr.size, dtype=np.float64)
    dkl_dlogp[ok_b] = w_ok - (1.0 / float(n_ok))
    return {
        "kl_base": kl_base,
        "ess_base_frac": ess_base_frac,
        "ess_abs": ess_abs,
        "dkl_dlogp": dkl_dlogp,
        "max_u": u_max,
        "min_u": u_min,
        "n_ok": n_ok,
    }


def is_step_kl(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    logq: np.ndarray,
    ok: np.ndarray,
) -> float:
    """Importance-sampled trust-region step KL ``D_KL(p_new || p_old)`` on proposal ``q``."""
    ok_b = np.asarray(ok, dtype=bool).reshape(-1)
    if not np.any(ok_b):
        return float("inf")
    a_new = np.asarray(logp_new, dtype=np.float64)[ok_b] - np.asarray(logq, dtype=np.float64)[ok_b]
    a_old = np.asarray(logp_old, dtype=np.float64)[ok_b] - np.asarray(logq, dtype=np.float64)[ok_b]
    m_new = float(np.max(a_new))
    m_old = float(np.max(a_old))
    w_raw = np.exp(np.clip(a_new - m_new, -60.0, 0.0))
    w_sum = float(np.sum(w_raw))
    w = w_raw / max(w_sum, 1e-300)
    lse_new = m_new + float(np.log(max(w_sum, 1e-300)))
    lse_old = m_old + float(np.log(max(float(np.sum(np.exp(np.clip(a_old - m_old, -60.0, 0.0)))), 1e-300)))
    delta = a_new - a_old
    return max(float(np.sum(w * delta) - (lse_new - lse_old)), 0.0)


def compute_nucleus_audit_metrics(
    logp_audit: np.ndarray,
    logp0_audit: np.ndarray,
    ok_audit: np.ndarray,
    *,
    kl_base_anchor: float,
) -> Dict[str, Any]:
    """Compute held-out ``p_0`` audit KL, ESS, and anchor overfit ratio for a single nucleus."""
    st = fixed_base_kl_stats(logp_audit, logp0_audit, ok_audit)
    kl_aud = float(st["kl_base"])
    kl_anc = float(kl_base_anchor)
    return {
        "kl_base_anchor": kl_anc,
        "kl_base_audit": kl_aud,
        "ess_base_audit": float(st["ess_base_frac"]),
        "kl_overfit_ratio": float(kl_aud / max(kl_anc, 1e-8)),
        "n_ok_audit": int(st["n_ok"]),
    }


class DualNucleusDisjointP0AuditBank:
    """Strictly disjoint held-out ``p_0`` audit bank across BOTH ``Ar40`` and ``C12`` pools.

    Certifies zero anchor-bank KL overfitting independently on ``nu14_Ar40`` (MicroBooNE BNB)
    and ``nu14_C12`` (T2K and/or MINERvA CH) without ever entering gradients, Fisher estimation,
    or line-search acceptance.
    """

    def __init__(
        self,
        *,
        ar40_seed: int,
        ar40_logp0: np.ndarray,
        ar40_ok0: np.ndarray,
        c12_banks: Mapping[str, Mapping[str, Any]],
        ar40_geo: Any = None,
        lam_kl_ar40: float = 100.0,
        lam_kl_c12: float = 100.0,
    ) -> None:
        if not c12_banks:
            raise ValueError("DualNucleusDisjointP0AuditBank requires at least one C12 audit bank")
        self.ar40_seed = int(ar40_seed)
        self.ar40_geo = ar40_geo
        self.ar40_logp0 = np.asarray(ar40_logp0, dtype=np.float64).reshape(-1)
        self.ar40_ok0 = np.asarray(ar40_ok0, dtype=bool).reshape(-1)
        self.ar40_n_valid = int(np.sum(self.ar40_ok0))

        self.c12_banks: Dict[str, Dict[str, Any]] = {}
        for key, entry in c12_banks.items():
            lp0 = np.asarray(entry["logp0"], dtype=np.float64).reshape(-1)
            ok0 = np.asarray(entry["ok0"], dtype=bool).reshape(-1)
            self.c12_banks[str(key)] = {
                "seed": int(entry.get("seed", 0)),
                "geo": entry.get("geo"),
                "flux": entry.get("flux"),
                "logp0": lp0,
                "ok0": ok0,
                "n_valid": int(np.sum(ok0)),
            }

        self.lam_kl_ar40 = float(lam_kl_ar40)
        self.lam_kl_c12 = float(lam_kl_c12)
        self.per_round: List[Dict[str, Any]] = []
        self.final_ema: Optional[Dict[str, Any]] = None

    def evaluate_from_logps(
        self,
        *,
        ar40_logp: np.ndarray,
        ar40_ok: np.ndarray,
        ar40_kl_anchor: float,
        c12_logps: Mapping[str, Tuple[np.ndarray, np.ndarray, float]],
        round_idx: Optional[int] = None,
        global_step: Optional[int] = None,
        writer: Any = None,
        is_final: bool = False,
        label: str = "",
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate independent forward KL & ESS on both ``Ar40`` and ``C12`` from scored log-probs."""
        ar_res = compute_nucleus_audit_metrics(
            ar40_logp,
            self.ar40_logp0,
            np.asarray(ar40_ok, dtype=bool) & self.ar40_ok0,
            kl_base_anchor=float(ar40_kl_anchor),
        )

        c12_per_exp: Dict[str, Dict[str, Any]] = {}
        for key, bank in self.c12_banks.items():
            if key not in c12_logps:
                raise KeyError(f"Missing C12 audit log-probs for bank {key!r}")
            lp_c, ok_c, kl_anc_c = c12_logps[key]
            c12_per_exp[key] = compute_nucleus_audit_metrics(
                lp_c,
                bank["logp0"],
                np.asarray(ok_c, dtype=bool) & bank["ok0"],
                kl_base_anchor=float(kl_anc_c),
            )

        c12_kl_aud_mean = float(np.mean([v["kl_base_audit"] for v in c12_per_exp.values()]))
        c12_kl_anc_mean = float(np.mean([v["kl_base_anchor"] for v in c12_per_exp.values()]))
        c12_ess_min = float(min(v["ess_base_audit"] for v in c12_per_exp.values()))
        c12_ess_mean = float(np.mean([v["ess_base_audit"] for v in c12_per_exp.values()]))
        c12_ratio_max = float(max(v["kl_overfit_ratio"] for v in c12_per_exp.values()))
        c12_n_ok_tot = int(sum(v["n_ok_audit"] for v in c12_per_exp.values()))

        c12_summary = {
            "kl_base_anchor": c12_kl_anc_mean,
            "kl_base_audit": c12_kl_aud_mean,
            "ess_base_audit": c12_ess_mean,
            "ess_base_audit_min": c12_ess_min,
            "kl_overfit_ratio": float(c12_kl_aud_mean / max(c12_kl_anc_mean, 1e-8)),
            "kl_overfit_ratio_max": c12_ratio_max,
            "n_ok_audit": c12_n_ok_tot,
            "per_experiment": c12_per_exp,
        }

        lam_tot = max(self.lam_kl_ar40 + self.lam_kl_c12, 1e-12)
        weighted_kl_aud = (self.lam_kl_ar40 * ar_res["kl_base_audit"] + self.lam_kl_c12 * c12_kl_aud_mean) / lam_tot
        weighted_kl_anc = (self.lam_kl_ar40 * ar_res["kl_base_anchor"] + self.lam_kl_c12 * c12_kl_anc_mean) / lam_tot

        rec: Dict[str, Any] = {
            "ar40": ar_res,
            "c12": c12_summary,
            "combined": {
                "weighted_kl_audit": float(weighted_kl_aud),
                "weighted_kl_anchor": float(weighted_kl_anc),
                "weighted_overfit_ratio": float(weighted_kl_aud / max(weighted_kl_anc, 1e-8)),
                "min_ess_audit": float(min(ar_res["ess_base_audit"], c12_ess_min)),
                "max_overfit_ratio": float(max(ar_res["kl_overfit_ratio"], c12_ratio_max)),
            },
        }
        if round_idx is not None:
            rec["round"] = int(round_idx)
        if global_step is not None:
            rec["global_step"] = int(global_step)

        if writer is not None and global_step is not None:
            gs = int(global_step)
            writer.add_scalar("eval_audit/ar40_kl_audit", ar_res["kl_base_audit"], gs)
            writer.add_scalar("eval_audit/ar40_ess_audit", ar_res["ess_base_audit"], gs)
            writer.add_scalar("eval_audit/ar40_overfit_ratio", ar_res["kl_overfit_ratio"], gs)
            writer.add_scalar("eval_audit/c12_kl_audit", c12_summary["kl_base_audit"], gs)
            writer.add_scalar("eval_audit/c12_ess_audit", c12_summary["ess_base_audit"], gs)
            writer.add_scalar("eval_audit/c12_overfit_ratio", c12_summary["kl_overfit_ratio"], gs)
            writer.add_scalar("eval_audit/combined_kl_audit", rec["combined"]["weighted_kl_audit"], gs)
            writer.add_scalar("eval_audit/combined_min_ess", rec["combined"]["min_ess_audit"], gs)

        if is_final:
            self.final_ema = rec
        else:
            self.per_round.append(rec)

        if verbose:
            prefix = f"[{label}] " if label else ""
            stage_tag = "FINAL EMA" if is_final else f"R{round_idx}"
            print(
                f"{prefix}Dual-nucleus p_0 audit ({stage_tag}): "
                f"Ar40 kl={ar_res['kl_base_audit']:.4f} (anc={ar_res['kl_base_anchor']:.4f}, ess={ar_res['ess_base_audit']:.3f}) | "
                f"C12 kl={c12_summary['kl_base_audit']:.4f} (anc={c12_summary['kl_base_anchor']:.4f}, ess={c12_summary['ess_base_audit']:.3f})",
                flush=True,
            )
        return rec

    def to_summary_dict(self) -> Dict[str, Any]:
        fe = self.final_ema if self.final_ema is not None else (self.per_round[-1] if self.per_round else None)
        return {
            "ar40_seed": self.ar40_seed,
            "ar40_n_valid": self.ar40_n_valid,
            "c12_seeds": {k: int(v["seed"]) for k, v in self.c12_banks.items()},
            "c12_n_valid": {k: int(v["n_valid"]) for k, v in self.c12_banks.items()},
            "lam_kl_ar40": self.lam_kl_ar40,
            "lam_kl_c12": self.lam_kl_c12,
            "ar40_final_kl_audit": float(fe["ar40"]["kl_base_audit"]) if fe is not None else None,
            "ar40_final_ess_audit": float(fe["ar40"]["ess_base_audit"]) if fe is not None else None,
            "c12_final_kl_audit_mean": float(fe["c12"]["kl_base_audit"]) if fe is not None else None,
            "c12_final_ess_audit_min": float(fe["c12"]["ess_base_audit_min"]) if fe is not None else None,
            "combined_final_kl_audit": float(fe["combined"]["weighted_kl_audit"]) if fe is not None else None,
            "combined_final_min_ess": float(fe["combined"]["min_ess_audit"]) if fe is not None else None,
            "per_round": list(self.per_round),
            "final_ema": dict(self.final_ema) if self.final_ema is not None else None,
        }


# ---------------------------------------------------------------------------
# 4. Variance-Reduced Cross-Nucleus IS Estimators, Exact Backprop & GN Solver
# ---------------------------------------------------------------------------
def _is_weights_and_scores(
    logp: np.ndarray,
    logq: np.ndarray,
    ok: np.ndarray,
    scores: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Self-normalized importance weights, ESS, round KL, and weighted score statistics."""
    ok_b = np.asarray(ok, dtype=bool).reshape(-1)
    lp = np.asarray(logp, dtype=np.float64).reshape(-1)
    lq = np.asarray(logq, dtype=np.float64).reshape(-1)
    n_tot = int(lp.size)
    n_ok = int(np.sum(ok_b))
    if n_ok == 0:
        raise RuntimeError("No valid rows in IS pool")

    a_ok = lp[ok_b] - lq[ok_b]
    a_max = float(np.max(a_ok))
    w_raw = np.exp(np.clip(a_ok - a_max, -60.0, 0.0))
    w_sum = float(np.sum(w_raw))
    w_ok = w_raw / max(w_sum, 1e-300)

    ess_abs = float(1.0 / max(float(np.sum(w_ok * w_ok)), 1e-300))
    ess_frac = ess_abs / float(n_ok)
    log_z_q = a_max + float(np.log(max(w_sum / float(n_ok), 1e-300)))
    kl_pq = max(float(np.sum(w_ok * (a_ok - log_z_q))), 0.0)

    w_full = np.zeros(n_tot, dtype=np.float64)
    w_full[ok_b] = w_ok

    out: Dict[str, Any] = {
        "w_full": w_full,
        "w_ok": w_ok,
        "ok": ok_b,
        "n_ok": n_ok,
        "ess_abs": ess_abs,
        "ess_frac": ess_frac,
        "kl_pq": kl_pq,
    }
    if scores is not None:
        sc = np.asarray(scores, dtype=np.float64)
        s_mean = w_full @ sc
        sc_cent = sc - s_mean[None, :]
        fisher = (sc_cent.T * w_full[None, :]) @ sc_cent
        fisher = 0.5 * (fisher + fisher.T)
        out["s_mean"] = s_mean
        out["s_cent"] = sc_cent
        out["fisher"] = fisher
    return out


def compute_ar40_joint_is_stats(
    *,
    logp_sig: np.ndarray,
    logq_sig: np.ndarray,
    ok_sig: np.ndarray,
    ind_sig: Any,
    logp_inc: np.ndarray,
    logq_inc: np.ndarray,
    ok_inc: np.ndarray,
    is_sig_inc: np.ndarray,
    ind_2402_inc: np.ndarray,
    f_sig_pool_q: float,
    r_2402_pool_q: np.ndarray,
    sigma_tot_1e38: float,
    j_rs_2609: np.ndarray,
    bin_idx_2609: np.ndarray,
    l_2402_q: np.ndarray,
    d_log_sigma_tot_xi: Optional[np.ndarray] = None,
    scores_sig_xi: Optional[np.ndarray] = None,
    scores_inc_xi: Optional[np.ndarray] = None,
    ok_inc_anchor: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Variance-reduced MicroBooNE ``(2609 + 2402)`` IS estimator & exact Jacobian in ``R^{d_xi}``."""
    st_sig = _is_weights_and_scores(logp_sig, logq_sig, ok_sig, scores=scores_sig_xi)
    st_inc = _is_weights_and_scores(logp_inc, logq_inc, ok_inc, scores=scores_inc_xi)

    w_sig = st_sig["w_full"]
    w_inc = st_inc["w_full"]
    p_cond_183 = np.asarray(ind_sig.T @ w_sig, dtype=np.float64).reshape(-1)

    ok_anc = np.asarray(ok_inc if ok_inc_anchor is None else ok_inc_anchor, dtype=bool)
    is_sig_arr = np.asarray(is_sig_inc, dtype=np.float64).reshape(-1)
    f_sig_0 = float(np.mean(is_sig_arr[ok_anc])) if np.any(ok_anc) else float(f_sig_pool_q)
    f_sig_raw = float(w_inc @ is_sig_arr)
    f_sig_est = max(float(f_sig_pool_q) + (f_sig_raw - f_sig_0), 1e-12)

    sig_38 = float(sigma_tot_1e38)
    sig_36 = SIGMA_1E38_TO_1E36 * sig_38
    sigma_true_183 = (sig_38 * f_sig_est) * p_cond_183
    y_2609 = np.asarray(j_rs_2609, dtype=np.float64) @ sigma_true_183[np.asarray(bin_idx_2609, dtype=np.int64)]

    i2402 = np.asarray(ind_2402_inc, dtype=np.float64)
    r_2402_0 = np.mean(i2402[ok_anc], axis=0) if np.any(ok_anc) else np.asarray(r_2402_pool_q, dtype=np.float64)
    r_2402_raw = w_inc @ i2402
    r_2402 = (np.asarray(r_2402_pool_q, dtype=np.float64) - r_2402_0) + r_2402_raw
    y_2402 = sig_36 * (np.asarray(l_2402_q, dtype=np.float64) @ r_2402)

    out: Dict[str, Any] = {
        "st_sig": st_sig,
        "st_inc": st_inc,
        "p_cond_183": p_cond_183,
        "f_sig_est": f_sig_est,
        "f_sig_raw": f_sig_raw,
        "sigma_true_183": sigma_true_183,
        "r_2402": r_2402,
        "r_2402_raw": r_2402_raw,
        "y_2609": y_2609,
        "y_2402": y_2402,
        "y_mb": np.concatenate([y_2609, y_2402], axis=0),
        "sigma_tot_1e38": sig_38,
        "sigma_tot_1e36": sig_36,
        "ess_sig": float(st_sig["ess_frac"]),
        "ess_inc": float(st_inc["ess_frac"]),
        "kl_pq_inc": float(st_inc["kl_pq"]),
    }

    if scores_sig_xi is not None and scores_inc_xi is not None and d_log_sigma_tot_xi is not None:
        s_sig_c = st_sig["s_cent"]
        s_inc_c = st_inc["s_cent"]
        d_log_sig = np.asarray(d_log_sigma_tot_xi, dtype=np.float64).reshape(-1)

        # dp_cond_183 / dxi = Cov_{w_sig}(I_183, s_sig)
        # Note ind_sig may be scipy.sparse.csr_matrix!
        dp183_dxi = np.asarray(ind_sig.T @ (w_sig[:, None] * s_sig_c), dtype=np.float64)
        dfsig_dxi = ((is_sig_arr - f_sig_raw) * w_inc) @ s_inc_c
        d_log_fsig_dxi = dfsig_dxi / f_sig_est
        dsigma183_dxi = np.outer(sigma_true_183, d_log_sig + d_log_fsig_dxi) + (sig_38 * f_sig_est) * dp183_dxi
        dy2609_dxi = np.asarray(j_rs_2609, dtype=np.float64) @ dsigma183_dxi[np.asarray(bin_idx_2609, dtype=np.int64), :]

        dr2402_dxi = (i2402 - r_2402_raw[None, :]).T @ (w_inc[:, None] * s_inc_c)
        dy2402_dxi = np.outer(y_2402, d_log_sig) + sig_36 * (np.asarray(l_2402_q, dtype=np.float64) @ dr2402_dxi)

        out["dy2609_dxi"] = dy2609_dxi
        out["dy2402_dxi"] = dy2402_dxi
        out["dy_mb_dxi"] = np.vstack([dy2609_dxi, dy2402_dxi])
        out["fisher_inc"] = st_inc["fisher"]

    return out


def compute_ch_experiment_is_stats(
    *,
    logp_inc: np.ndarray,
    logq_inc: np.ndarray,
    ok_inc: np.ndarray,
    obs_specs: Sequence[Tuple[str, ExternalObservableData, np.ndarray, np.ndarray]],
    sigma_tot_c12_1e38: float,
    d_log_sigma_tot_xi: Optional[np.ndarray] = None,
    scores_inc_xi: Optional[np.ndarray] = None,
    ok_inc_anchor: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Variance-reduced IS estimator & exact product-rule Jacobian for one CH experiment's observables.

    Parameters
    ----------
    obs_specs : Sequence of ``(block_name, obs_data, ind_inc [N_inc, M_o], r_pool_q [M_o])``.
    """
    st_inc = _is_weights_and_scores(logp_inc, logq_inc, ok_inc, scores=scores_inc_xi)
    w_inc = st_inc["w_full"]
    ok_anc = np.asarray(ok_inc if ok_inc_anchor is None else ok_inc_anchor, dtype=bool)
    sig_c12 = float(sigma_tot_c12_1e38)

    y_by_block: Dict[str, np.ndarray] = {}
    y_phys_by_block: Dict[str, np.ndarray] = {}
    r_by_block: Dict[str, np.ndarray] = {}
    r_raw_by_block: Dict[str, np.ndarray] = {}
    dy_by_block: Dict[str, np.ndarray] = {}
    dy_phys_by_block: Dict[str, np.ndarray] = {}
    y_parts: List[np.ndarray] = []
    dy_parts: List[np.ndarray] = []

    want_jac = (scores_inc_xi is not None) and (d_log_sigma_tot_xi is not None)
    d_log_sig = None if not want_jac else np.asarray(d_log_sigma_tot_xi, dtype=np.float64).reshape(-1)
    s_inc_c = st_inc["s_cent"] if want_jac else None

    for bname, obs, ind_inc, r_pool_q in obs_specs:
        ind = np.asarray(ind_inc, dtype=np.float64)
        rp = np.asarray(r_pool_q, dtype=np.float64).reshape(obs.n_bins)
        r0 = np.mean(ind[ok_anc], axis=0) if np.any(ok_anc) else rp
        r_raw = w_inc @ ind
        r_est = (rp - r0) + r_raw
        l_map = obs.m_diff_from_inc_prob()  # (n_bins, n_bins)
        l_proj = obs.m_proj_from_inc_prob()  # (ndof, n_bins)
        y_phys = sig_c12 * (l_map @ r_est)
        y_blk = sig_c12 * (l_proj @ r_est)

        y_phys_by_block[bname] = y_phys
        y_by_block[bname] = y_blk
        r_by_block[bname] = r_est
        r_raw_by_block[bname] = r_raw
        y_parts.append(y_blk)

        if want_jac:
            assert s_inc_c is not None and d_log_sig is not None
            dr_dxi = (ind - r_raw[None, :]).T @ (w_inc[:, None] * s_inc_c)
            dy_phys = np.outer(y_phys, d_log_sig) + sig_c12 * (l_map @ dr_dxi)
            dy_blk = np.outer(y_blk, d_log_sig) + sig_c12 * (l_proj @ dr_dxi)
            dy_phys_by_block[bname] = dy_phys
            dy_by_block[bname] = dy_blk
            dy_parts.append(dy_blk)

    out: Dict[str, Any] = {
        "st_inc": st_inc,
        "sigma_tot_c12_1e38": sig_c12,
        "y_by_block": y_by_block,
        "y_phys_by_block": y_phys_by_block,
        "r_by_block": r_by_block,
        "r_raw_by_block": r_raw_by_block,
        "y_stacked": np.concatenate(y_parts, axis=0) if y_parts else np.zeros(0, dtype=np.float64),
        "ess_inc": float(st_inc["ess_frac"]),
        "kl_pq_inc": float(st_inc["kl_pq"]),
    }
    if want_jac:
        out["dy_by_block"] = dy_by_block
        out["dy_phys_by_block"] = dy_phys_by_block
        out["dy_stacked_dxi"] = np.vstack(dy_parts) if dy_parts else np.zeros((0, d_log_sig.size), dtype=np.float64)
        out["fisher_inc"] = st_inc["fisher"]
    return out


def compute_ar40_backprop_weights(
    g_2609: np.ndarray,
    g_2402: np.ndarray,
    ar40_stats: Mapping[str, Any],
    *,
    ind_sig: Any,
    is_sig_inc: np.ndarray,
    ind_2402_inc: np.ndarray,
    j_rs_2609: np.ndarray,
    bin_idx_2609: np.ndarray,
    l_2402_q: np.ndarray,
) -> Dict[str, Any]:
    """Exact zero-sum event weights ``(c_sig, c_inc, c_log_sigma_tot)`` for MicroBooNE ``2609 + 2402``."""
    g26 = np.asarray(g_2609, dtype=np.float64).reshape(-1)
    g24 = np.asarray(g_2402, dtype=np.float64).reshape(-1)

    g_183 = np.zeros(int(ind_sig.shape[1]), dtype=np.float64)
    g_183[np.asarray(bin_idx_2609, dtype=np.int64)] = g26 @ np.asarray(j_rs_2609, dtype=np.float64)

    sig_38 = float(ar40_stats["sigma_tot_1e38"])
    sig_36 = float(ar40_stats["sigma_tot_1e36"])
    f_sig = float(ar40_stats["f_sig_est"])
    f_sig_raw = float(ar40_stats["f_sig_raw"])
    p_cond = np.asarray(ar40_stats["p_cond_183"], dtype=np.float64)
    sigma_183 = np.asarray(ar40_stats["sigma_true_183"], dtype=np.float64)
    w_sig = np.asarray(ar40_stats["st_sig"]["w_full"], dtype=np.float64)
    w_inc = np.asarray(ar40_stats["st_inc"]["w_full"], dtype=np.float64)

    # 2609 signal-pool conditional projection (exact zero sum!)
    ev_proj_sig = np.asarray(ind_sig @ g_183, dtype=np.float64).reshape(-1) - float(p_cond @ g_183)
    c_sig = (sig_38 * f_sig) * (w_sig * ev_proj_sig)

    # 2609 inclusive f_sig projection + scalar log_sigma_tot weight
    s_rate_2609 = float(g_183 @ sigma_183)
    c_inc_2609 = (s_rate_2609 / max(f_sig, 1e-12)) * (w_inc * (np.asarray(is_sig_inc, dtype=np.float64) - f_sig_raw))

    # 2402 inclusive projection + scalar log_sigma_tot weight
    y_2402 = np.asarray(ar40_stats["y_2402"], dtype=np.float64)
    r_2402_raw = np.asarray(ar40_stats["r_2402_raw"], dtype=np.float64)
    i2402 = np.asarray(ind_2402_inc, dtype=np.float64)
    u_2402 = sig_36 * (g24 @ np.asarray(l_2402_q, dtype=np.float64))
    c_inc_2402 = w_inc * ((i2402 @ u_2402) - float(r_2402_raw @ u_2402))

    return {
        "c_sig": c_sig,
        "c_inc": c_inc_2609 + c_inc_2402,
        "c_log_sigma_tot": s_rate_2609 + float(g24 @ y_2402),
    }


def compute_ch_experiment_backprop_weights(
    g_by_block: Mapping[str, np.ndarray],
    ch_stats: Mapping[str, Any],
    obs_specs: Sequence[Tuple[str, ExternalObservableData, np.ndarray, np.ndarray]],
    *,
    jac_u_y_by_block: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Exact zero-sum inclusive event weights ``(c_inc, c_log_sigma_tot)`` for one CH experiment."""
    w_inc = np.asarray(ch_stats["st_inc"]["w_full"], dtype=np.float64)
    sig_c12 = float(ch_stats["sigma_tot_c12_1e38"])
    c_inc = np.zeros(w_inc.size, dtype=np.float64)
    c_log_sig = 0.0

    for bname, obs, ind_inc, _ in obs_specs:
        g_blk = np.asarray(g_by_block[bname], dtype=np.float64).reshape(-1)
        r_raw = np.asarray(ch_stats["r_raw_by_block"][bname], dtype=np.float64)
        ind = np.asarray(ind_inc, dtype=np.float64)
        if jac_u_y_by_block is not None and bname in jac_u_y_by_block:
            j_u = np.asarray(jac_u_y_by_block[bname], dtype=np.float64)
            v_phys = j_u.T @ g_blk
            l_map = obs.m_diff_from_inc_prob()
            y_phys = np.asarray(ch_stats["y_phys_by_block"][bname], dtype=np.float64)
            u_blk = sig_c12 * (v_phys @ l_map)
            c_log_sig += float(np.dot(y_phys, v_phys))
        else:
            y_blk = np.asarray(ch_stats["y_by_block"][bname], dtype=np.float64)
            l_proj = obs.m_proj_from_inc_prob()
            u_blk = sig_c12 * (g_blk @ l_proj)
            c_log_sig += float(g_blk @ y_blk)
        c_inc += w_inc * ((ind @ u_blk) - float(r_raw @ u_blk))

    return {
        "c_inc": c_inc,
        "c_log_sigma_tot": float(c_log_sig),
    }


def solve_cross_nucleus_xi_gn_step(
    *,
    joint_target: MultiExperimentRateShapeTarget,
    resid_joint: np.ndarray,
    j_joint_xi: np.ndarray,
    rate_cfg: PerNucleusRateConfig,
    fisher_ar40_xi: np.ndarray,
    g_kl_ar40_xi: np.ndarray,
    fisher_c12_xi: np.ndarray,
    g_kl_c12_xi: np.ndarray,
    xi_cur: np.ndarray,
    lam_kl_ar40: float = 100.0,
    lam_kl_c12: float = 100.0,
    lam_prior_z: float = 0.0,
    z_mean_prior: Optional[np.ndarray] = None,
    cov_prior_z_inv: Optional[np.ndarray] = None,
    ar40_rate_prior_grad: Optional[np.ndarray] = None,
    ar40_rate_prior_prec: Optional[np.ndarray] = None,
    c12_rate_prior_grad: Optional[np.ndarray] = None,
    c12_rate_prior_prec: Optional[np.ndarray] = None,
    p_rate_prior_grad: Optional[np.ndarray] = None,
    p_rate_prior_prec: Optional[np.ndarray] = None,
    g_th_xi: Optional[np.ndarray] = None,
    h_th_xi: Optional[np.ndarray] = None,
    damping: float = 1e-2,
    max_fisher_step: float = 0.25,
) -> Dict[str, Any]:
    """Equilibrated partitioned-Woodbury Gauss-Newton step for ``xi = [z', theta_ar40, theta_c12 (, theta_p)]``.

    Minimizes the quadratic model of:
        0.5 * ||r - J dxi||_{W_joint}^2
        + lam_kl_ar40 * D_KL^{Ar40} + lam_kl_c12 * D_KL^{C12}
        + prior(z', theta_ar40, theta_c12, theta_p)
    using ``joint_target.woodbury.apply_w_wood`` (never raw un-equilibrated dense inversion).
    """
    d_xi = rate_cfg.d_xi
    r = np.asarray(resid_joint, dtype=np.float64).reshape(joint_target.ndof)
    jj = np.asarray(j_joint_xi, dtype=np.float64)
    if jj.shape != (joint_target.ndof, d_xi):
        raise ValueError(f"j_joint_xi shape {jj.shape} != ({joint_target.ndof}, {d_xi})")

    z_cur, _, _ = rate_cfg.unpack_xi(xi_cur)
    f_ar = 0.5 * (np.asarray(fisher_ar40_xi, dtype=np.float64) + np.asarray(fisher_ar40_xi, dtype=np.float64).T)
    f_c12 = 0.5 * (np.asarray(fisher_c12_xi, dtype=np.float64) + np.asarray(fisher_c12_xi, dtype=np.float64).T)
    g_ar = np.asarray(g_kl_ar40_xi, dtype=np.float64).reshape(d_xi)
    g_c12 = np.asarray(g_kl_c12_xi, dtype=np.float64).reshape(d_xi)

    p_prior = np.zeros((d_xi, d_xi), dtype=np.float64)
    g_prior = np.zeros(d_xi, dtype=np.float64)
    if float(lam_prior_z) > 0.0 and z_mean_prior is not None and cov_prior_z_inv is not None:
        cp_inv = 0.5 * (np.asarray(cov_prior_z_inv, dtype=np.float64) + np.asarray(cov_prior_z_inv, dtype=np.float64).T)
        p_prior[rate_cfg.slice_z, rate_cfg.slice_z] = float(lam_prior_z) * cp_inv
        g_prior[rate_cfg.slice_z] = float(lam_prior_z) * (cp_inv @ (z_cur - np.asarray(z_mean_prior, dtype=np.float64)))
    if rate_cfg.k_ar40 > 0:
        if (ar40_rate_prior_prec is None) != (ar40_rate_prior_grad is None):
            raise ValueError("ar40_rate_prior_grad and ar40_rate_prior_prec must both be provided or both None")
        if ar40_rate_prior_prec is not None:
            p_prior[rate_cfg.slice_ar40, rate_cfg.slice_ar40] = np.asarray(ar40_rate_prior_prec, dtype=np.float64)
            g_prior[rate_cfg.slice_ar40] = np.asarray(ar40_rate_prior_grad, dtype=np.float64)
    if rate_cfg.k_c12 > 0:
        if (c12_rate_prior_prec is None) != (c12_rate_prior_grad is None):
            raise ValueError("c12_rate_prior_grad and c12_rate_prior_prec must both be provided or both None")
        if c12_rate_prior_prec is not None:
            p_prior[rate_cfg.slice_c12, rate_cfg.slice_c12] = np.asarray(c12_rate_prior_prec, dtype=np.float64)
            g_prior[rate_cfg.slice_c12] = np.asarray(c12_rate_prior_grad, dtype=np.float64)
    if rate_cfg.k_p > 0:
        if (p_rate_prior_prec is None) != (p_rate_prior_grad is None):
            raise ValueError("p_rate_prior_grad and p_rate_prior_prec must both be provided or both None")
        if p_rate_prior_prec is not None:
            p_prior[rate_cfg.slice_p, rate_cfg.slice_p] = np.asarray(p_rate_prior_prec, dtype=np.float64)
            g_prior[rate_cfg.slice_p] = np.asarray(p_rate_prior_grad, dtype=np.float64)

    w_j = joint_target.woodbury.apply_w_wood(jj)
    w_r = joint_target.woodbury.apply_w_wood(r)
    f_kl_weighted = float(lam_kl_ar40) * f_ar + float(lam_kl_c12) * f_c12
    h_gn = jj.T @ w_j + f_kl_weighted + p_prior + float(damping) * np.eye(d_xi, dtype=np.float64)
    g_gn = jj.T @ w_r - float(lam_kl_ar40) * g_ar - float(lam_kl_c12) * g_c12 - g_prior
    if h_th_xi is not None:
        h_gn = h_gn + np.asarray(h_th_xi, dtype=np.float64)
    if g_th_xi is not None:
        g_gn = g_gn - np.asarray(g_th_xi, dtype=np.float64).reshape(d_xi)
    h_gn = 0.5 * (h_gn + h_gn.T)

    l_gn = sla.cholesky(h_gn, lower=True, check_finite=False)
    dxi = sla.cho_solve((l_gn, True), g_gn, check_finite=False)

    # Combined dual-nucleus Fisher trust-region metric (normalized by total lam_kl)
    lam_tot = max(float(lam_kl_ar40) + float(lam_kl_c12), 1.0)
    f_tr = (f_kl_weighted + p_prior) / lam_tot
    f_tr = 0.5 * (f_tr + f_tr.T)
    f_zz = f_kl_weighted[rate_cfg.slice_z, rate_cfg.slice_z] / lam_tot

    f_step = float(np.sqrt(max(float(dxi @ (f_tr @ dxi)), 0.0)))
    dz_raw = dxi[rate_cfg.slice_z]
    z_fisher_step = float(np.sqrt(max(float(dz_raw @ (f_zz @ dz_raw)), 0.0)))
    lim = float(max_fisher_step)
    eff_norm = max(f_step, z_fisher_step)
    if lim > 0.0 and eff_norm > lim:
        sc = lim / eff_norm
        dxi = dxi * sc
        f_step *= sc
        z_fisher_step *= sc

    dz, dth_ar40, dth_c12, dth_p = rate_cfg.unpack_xi_full(dxi)
    return {
        "dxi": dxi,
        "dz": dz,
        "dtheta_rate_ar40": dth_ar40,
        "dtheta_rate_c12": dth_c12,
        "dtheta_rate_p": dth_p,
        "dz_l2": float(np.linalg.norm(dz)),
        "z_fisher_step": z_fisher_step,
        "f_step": f_step,
        "h_gn": h_gn,
        "g_gn": g_gn,
    }


# ---------------------------------------------------------------------------
# 5. Stage-1 CH Base-World Loader (W=11 Legacy & W>=16 Stream A Safe)
# ---------------------------------------------------------------------------
def load_stage1_ch_base_worlds(
    stage1_ch_dir: str | Path,
    exp_key: str,
    *,
    expected_labels: Optional[Sequence[str]] = None,
    expected_e_lo: Optional[float] = None,
    expected_e_hi: Optional[float] = None,
) -> Dict[str, Any]:
    """Load frozen Stage-1 CH base-world NPZ/JSON with strict world-label & energy-support validation."""
    ek = str(exp_key).strip().lower()
    base_dir = Path(stage1_ch_dir)
    npz_path = base_dir / f"stage1_{ek}_base_worlds.npz"
    json_path = base_dir / f"stage1_{ek}_base_worlds.json"
    if not npz_path.exists():
        raise FileNotFoundError(f"Stage-1 CH base-worlds NPZ not found: {npz_path}")

    meta: Dict[str, Any] = {}
    if json_path.exists():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        ft = meta.get("flux_truncation", {}) if isinstance(meta.get("flux_truncation"), Mapping) else {}
        s1_e_lo = float(meta.get("e_lo_support", ft.get("e_min_support_GeV", MODEL_E_MIN_GEV)))
        s1_e_hi = float(meta.get("e_hi_support", ft.get("e_max_support_GeV", MODEL_E_MAX_GEV)))
        allow_high_e_s1 = bool(meta.get("allow_high_e_beyond_9_gev", False)) or (
            expected_e_hi is not None and float(expected_e_hi) > MODEL_E_MAX_GEV + 1e-6
        )
        if not allow_high_e_s1 and s1_e_hi > MODEL_E_MAX_GEV + 1e-6:
            raise ValueError(
                f"Stage-1 {ek} e_hi_support={s1_e_hi} GeV violates strict 9-10 GeV exclusion (must be <= {MODEL_E_MAX_GEV})"
            )
        if expected_e_lo is not None and abs(s1_e_lo - float(expected_e_lo)) > 1e-5:
            raise ValueError(
                f"Stage-1 {ek} e_lo_support={s1_e_lo} GeV disagrees with expected e_lo={expected_e_lo} GeV"
            )
        if expected_e_hi is not None and abs(s1_e_hi - float(expected_e_hi)) > 1e-5:
            raise ValueError(
                f"Stage-1 {ek} e_hi_support={s1_e_hi} GeV disagrees with expected e_hi={expected_e_hi} GeV"
            )
    else:
        s1_e_lo = MODEL_E_MIN_GEV if expected_e_lo is None else float(expected_e_lo)
        s1_e_hi = MODEL_E_MAX_GEV if expected_e_hi is None else float(expected_e_hi)

    with np.load(npz_path, allow_pickle=True) as z:
        obs_names = (
            [str(x) for x in z["observable_names"]]
            if "observable_names" in z.files
            else sorted({k.split("__", 1)[0] for k in z.files if k.endswith("__y_worlds")})
        )
        labels = [str(x) for x in z["labels"]] if "labels" in z.files else None
        perm: Optional[np.ndarray] = None
        if expected_labels is not None:
            exp_lbls = [str(x) for x in expected_labels]
            if labels is not None:
                if labels != exp_lbls:
                    if len(labels) == len(exp_lbls) and set(labels) == set(exp_lbls):
                        idx_map = {lbl: idx for idx, lbl in enumerate(labels)}
                        perm = np.array([idx_map[lbl] for lbl in exp_lbls], dtype=np.int64)
                        labels = exp_lbls
                    else:
                        raise ValueError(
                            f"Stage-1 {ek} world labels ({len(labels)}) do not match expected ({len(exp_lbls)})"
                        )
            else:
                # Verify row count matches expected_labels length when labels array wasn't stored
                n_rows = int(z[f"{obs_names[0]}__y_worlds"].shape[0])
                if n_rows != len(exp_lbls):
                    raise ValueError(
                        f"Stage-1 {ek} world count ({n_rows}) != expected ({len(exp_lbls)})"
                    )
                labels = exp_lbls

        y_worlds_by_obs: Dict[str, np.ndarray] = {}
        c_bank_by_obs: Dict[str, np.ndarray] = {}
        for on in obs_names:
            yw = np.asarray(z[f"{on}__y_worlds"], dtype=np.float64)
            if perm is not None:
                yw = yw[perm]
            y_worlds_by_obs[on] = yw
            if f"{on}__c_bank_worlds" in z.files:
                cbw = np.asarray(z[f"{on}__c_bank_worlds"], dtype=np.float64)
                if perm is not None:
                    cbw = cbw[perm]
                c_bank_by_obs[on] = cbw
        mean_sig = (
            np.asarray(z["mean_sigma_tot_c12_1e38"], dtype=np.float64)[perm]
            if ("mean_sigma_tot_c12_1e38" in z.files and perm is not None)
            else (np.asarray(z["mean_sigma_tot_c12_1e38"], dtype=np.float64) if "mean_sigma_tot_c12_1e38" in z.files else None)
        )

    n_worlds = int(next(iter(y_worlds_by_obs.values())).shape[0]) if y_worlds_by_obs else 0
    return {
        "exp_key": ek,
        "npz_path": str(npz_path),
        "json_path": str(json_path) if json_path.exists() else None,
        "n_worlds": n_worlds,
        "labels": labels,
        "e_lo_support": s1_e_lo,
        "e_hi_support": s1_e_hi,
        "observable_names": tuple(obs_names),
        "y_worlds_by_obs": y_worlds_by_obs,
        "c_bank_by_obs": c_bank_by_obs,
        "mean_sigma_tot_c12_1e38": mean_sig,
        "summary_meta": meta,
    }


# ---------------------------------------------------------------------------
# 6. Cross-Nucleus Tension Wrapper (All-Blocks + Grouped Ar40 vs CH)
# ---------------------------------------------------------------------------
def compute_cross_nucleus_tension_summary(
    *,
    joint_target: MultiExperimentRateShapeTarget,
    mb_block_names: Sequence[str],
    ch_block_names: Sequence[str],
    r_joint: np.ndarray,
    j_joint: np.ndarray,
    r_theta: np.ndarray,
    per_exp_bma_weights: Optional[Mapping[str, np.ndarray]] = None,
    joint_bma_weights: Optional[np.ndarray] = None,
    p_threshold: float = 0.01,
    c_true_joint: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact dataset-tension diagnostics at BOTH all-block and grouped ``Ar40 vs CH`` levels."""
    r = np.asarray(r_joint, dtype=np.float64).reshape(joint_target.ndof)
    jj = np.asarray(j_joint, dtype=np.float64)
    rt = 0.5 * (np.asarray(r_theta, dtype=np.float64) + np.asarray(r_theta, dtype=np.float64).T)
    c_base = (
        joint_target.c_joint
        if c_true_joint is None
        else 0.5 * (np.asarray(c_true_joint, dtype=np.float64) + np.asarray(c_true_joint, dtype=np.float64).T)
    )
    if c_base.shape != (joint_target.ndof, joint_target.ndof):
        raise ValueError(f"c_true_joint shape {c_base.shape} != ({joint_target.ndof}, {joint_target.ndof})")

    # 1. All individual blocks inside joint_target
    tension_all = compute_dataset_tension_diagnostic(
        joint_target,
        r,
        jj,
        rt,
        per_exp_bma_weights=per_exp_bma_weights,
        joint_bma_weights=joint_bma_weights,
        p_threshold=float(p_threshold),
        c_true_joint=c_true_joint,
    )

    # 2. Pure two-block Ar40 vs CH cross-nucleus tension (exact rho = 0 between nuclear blocks!)
    mb_idx = np.concatenate(
        [np.arange(joint_target.experiment_slices[n].start, joint_target.experiment_slices[n].stop) for n in mb_block_names]
    )
    ch_idx = np.concatenate(
        [np.arange(joint_target.experiment_slices[n].start, joint_target.experiment_slices[n].stop) for n in ch_block_names]
    )
    if mb_idx.size == 0 or ch_idx.size == 0:
        raise ValueError("Both mb_block_names and ch_block_names must be non-empty for Ar40-vs-CH tension")

    spec_ar40 = ExperimentBlockSpec(
        name="ar40_microboone_bnb",
        beamline=BEAMLINE_BNB,
        channel=CHANNEL_AR40,
        y_data=joint_target.y_data[mb_idx].copy(),
        c_tot=c_base[np.ix_(mb_idx, mb_idx)].copy(),
        j_flux=None,
        w_phys=joint_target.w_phys_joint[np.ix_(mb_idx, mb_idx)].copy(),
    )
    spec_ch = ExperimentBlockSpec(
        name="c12_ch_external",
        beamline="ch_independent",
        channel=CHANNEL_C12,
        y_data=joint_target.y_data[ch_idx].copy(),
        c_tot=c_base[np.ix_(ch_idx, ch_idx)].copy(),
        j_flux=None,
        w_phys=joint_target.w_phys_joint[np.ix_(ch_idx, ch_idx)].copy(),
    )
    grouped_target = MultiExperimentRateShapeTarget.from_experiments([spec_ar40, spec_ch], flux_corr_rho=0.0)
    r_grp = np.concatenate([r[mb_idx], r[ch_idx]], axis=0)
    j_grp = np.vstack([jj[mb_idx, :], jj[ch_idx, :]])
    tension_ar40_vs_ch = compute_dataset_tension_diagnostic(
        grouped_target,
        r_grp,
        j_grp,
        rt,
        p_threshold=float(p_threshold),
    )

    return {
        "all_blocks_result": tension_all,
        "ar40_vs_ch_result": tension_ar40_vs_ch,
        "all_blocks": tension_all.to_dict(),
        "ar40_vs_ch": tension_ar40_vs_ch.to_dict(),
    }


# ---------------------------------------------------------------------------
# 7. Rank-1 T1 Normalization vs Shape Decomposition & Track 3 Blind CH Transfer UQ
# ---------------------------------------------------------------------------
def compute_t1_norm_shape_decomposition(
    cov_t1_phys: np.ndarray,
    y_cent_phys: np.ndarray,
    widths: Optional[np.ndarray] = None,
    *,
    edges: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Decompose physical-bin ``Sigma_T1`` into coherent overall-normalization vs shape-only T1 bands.

    Directly quantifies the ``±45-49%`` rank-1 MINERvA normalization mode vs ``±14-22%`` shape-only
    T1 band identified in the Zero-Retraining Opener.
    """
    sig = 0.5 * (np.asarray(cov_t1_phys, dtype=np.float64) + np.asarray(cov_t1_phys, dtype=np.float64).T)
    y = np.asarray(y_cent_phys, dtype=np.float64).reshape(-1)
    if widths is None:
        if edges is None:
            raise ValueError("Pass either widths or edges to compute_t1_norm_shape_decomposition")
        w = np.diff(np.asarray(edges, dtype=np.float64).reshape(-1))
    else:
        w = np.asarray(widths, dtype=np.float64).reshape(-1)
    m = int(y.size)
    if sig.shape != (m, m) or w.shape != (m,):
        raise ValueError(f"Incompatible shapes: cov={sig.shape}, y={y.shape}, widths={w.shape}")

    int_y = float(np.sum(w * y))
    var_int = max(float(w @ (sig @ w)), 0.0)
    sigma_norm_frac = math.sqrt(var_int) / max(abs(int_y), 1e-30)

    sd_tot = np.sqrt(np.maximum(np.diag(sig), 0.0))
    pos_y = np.abs(y) > 1e-12
    rel_sd_tot = np.where(pos_y, sd_tot / np.maximum(np.abs(y), 1e-30), 0.0)
    med_rel_tot = float(np.median(rel_sd_tot[pos_y])) if np.any(pos_y) else 0.0

    # Project out overall scale ray u = y / ||y||_2
    y_norm = float(np.linalg.norm(y))
    if y_norm > 1e-30:
        u = y / y_norm
        p_perp = np.eye(m, dtype=np.float64) - np.outer(u, u)
        sig_shape = p_perp @ sig @ p_perp
        sig_shape = 0.5 * (sig_shape + sig_shape.T)
    else:
        sig_shape = sig.copy()

    sd_shape = np.sqrt(np.maximum(np.diag(sig_shape), 0.0))
    rel_sd_shape = np.where(pos_y, sd_shape / np.maximum(np.abs(y), 1e-30), 0.0)
    med_rel_shape = float(np.median(rel_sd_shape[pos_y])) if np.any(pos_y) else 0.0

    tr_tot = max(float(np.trace(sig)), 0.0)
    tr_shape = max(float(np.trace(sig_shape)), 0.0)
    norm_var_frac = float(np.clip(1.0 - tr_shape / max(tr_tot, 1e-30), 0.0, 1.0)) if tr_tot > 0.0 else 0.0

    ev = np.maximum(np.linalg.eigvalsh(sig), 0.0)
    ev_sum = float(np.sum(ev))
    ev1_frac = float(ev[-1] / max(ev_sum, 1e-30)) if ev_sum > 0.0 else 0.0

    # Median off-diagonal bin-to-bin correlation
    pos_sd = sd_tot > 1e-18
    if int(np.sum(pos_sd)) >= 2:
        sub_sig = sig[np.ix_(pos_sd, pos_sd)]
        sub_sd = sd_tot[pos_sd]
        corr = sub_sig / np.outer(sub_sd, sub_sd)
        tri = corr[np.triu_indices(corr.shape[0], k=1)]
        med_corr = float(np.median(tri))
    else:
        med_corr = 0.0

    return {
        "sigma_norm_frac": float(sigma_norm_frac),
        "sigma_norm_pct": float(100.0 * sigma_norm_frac),
        "median_rel_sd_tot_frac": float(med_rel_tot),
        "median_rel_sd_tot_pct": float(100.0 * med_rel_tot),
        "median_rel_sd_shape_frac": float(med_rel_shape),
        "median_rel_sd_shape_pct": float(100.0 * med_rel_shape),
        "norm_var_frac": float(norm_var_frac),
        "ev1_frac": float(ev1_frac),
        "median_offdiag_corr": float(med_corr),
        "sd_shape_phys": sd_shape,
    }


def compute_joint_target_v25_ood_and_loo(
    *,
    joint_target: MultiExperimentRateShapeTarget,
    c_true_joint: np.ndarray,
    y_cent_tr: np.ndarray,
    y_w_tr: np.ndarray,
    w_prior: np.ndarray,
    j_tr: np.ndarray,
    a_t2: np.ndarray,
    n_boot: int = 1024,
    n_ref_norm: float = 10000.0,
    seed: int = 20261207,
) -> Dict[str, Any]:
    """Run exposure-invariant ``P_prof`` V2.5 OOD gate & W-world LOO ``d_phys`` on a joint target.

    Builds block-diagonal reference covariance ``c_ref`` from each shape block's ``W_phys^+``
    (plus exact ``1 / n_ref_norm`` on log-norm coordinates so ``c_ref`` is SPD), forms PSD
    ``c_syst = (c_true_joint - c_ref)_+``, routes observed and null-bootstrap residuals through
    ``run_exposure_invariant_v25_ood_gate``, and scores LOO residuals under the exact same ``P_prof``.
    """
    ndof = int(joint_target.ndof)
    c_true = 0.5 * (np.asarray(c_true_joint, dtype=np.float64) + np.asarray(c_true_joint, dtype=np.float64).T)
    p_res = np.eye(ndof, dtype=np.float64) - np.asarray(j_tr, dtype=np.float64) @ np.asarray(a_t2, dtype=np.float64)

    c_ref = np.zeros((ndof, ndof), dtype=np.float64)
    block_ops: List[Tuple[str, np.ndarray, np.ndarray, int]] = []
    block_eval_meta: List[Tuple[str, slice, np.ndarray, int, np.ndarray, int]] = []

    for e in joint_target.experiments:
        sl = joint_target.experiment_slices[e.name]
        c_m = 0.5 * (c_true[sl, sl] + c_true[sl, sl].T)
        nsbd_part = e.metadata.get("nsbd_part")
        is_unsplit_nsbd = nsbd_part is None and e.metadata.get("objective_mode") == "norm_shape_bd"

        if nsbd_part == "norm":
            c_ref[sl, sl] = np.eye(int(e.ndof), dtype=np.float64) / float(max(n_ref_norm, 1.0))
            continue

        ev_m, vec_m = np.linalg.eigh(c_m)
        keep_m = ev_m > 1e-10 * max(float(ev_m[-1]), 1e-30)
        m_exp = (vec_m[:, keep_m] / ev_m[keep_m][None, :]) @ vec_m[:, keep_m].T
        m_exp = 0.5 * (m_exp + m_exp.T)
        d_e = max(int(np.sum(keep_m)), 1)

        if e.w_phys is None:
            w_phys_m = m_exp
            c_ref[sl, sl] = c_m
            d_m = max(int(e.ndof), 1)
        else:
            w_phys_m = 0.5 * (np.asarray(e.w_phys, dtype=np.float64) + np.asarray(e.w_phys, dtype=np.float64).T).copy()
            if is_unsplit_nsbd and w_phys_m.shape[0] > 1:
                w_phys_m[0, :] = 0.0
                w_phys_m[:, 0] = 0.0
            d_m = max(int(e.ndof) - 1, 1) if is_unsplit_nsbd else max(int(e.ndof), 1)

            ev_w, u_w = np.linalg.eigh(w_phys_m)
            max_w = float(ev_w[-1]) if ev_w.size > 0 else 0.0
            keep_w = ev_w > 1e-12 * max(max_w, 1e-30)
            c_ref_blk = (u_w[:, keep_w] / ev_w[keep_w][None, :]) @ u_w[:, keep_w].T if np.any(keep_w) else np.zeros_like(w_phys_m)
            c_ref_blk = 0.5 * (c_ref_blk + c_ref_blk.T)
            if is_unsplit_nsbd and c_ref_blk.shape[0] > 1:
                c_ref_blk[0, :] = 0.0
                c_ref_blk[:, 0] = 0.0
                c_ref_blk[0, 0] = 1.0 / float(max(n_ref_norm, 1.0))
            elif not np.all(keep_w):
                u_null = u_w[:, ~keep_w]
                null_scale = max(float(np.median(np.diag(c_ref_blk)[np.diag(c_ref_blk) > 0.0])) if np.any(np.diag(c_ref_blk) > 0.0) else 1e-4, 1e-4) / float(max(n_ref_norm, 1.0)) * 100.0
                c_ref_blk = 0.5 * ((c_ref_blk + null_scale * (u_null @ u_null.T)) + (c_ref_blk + null_scale * (u_null @ u_null.T)).T)
            c_ref[sl, sl] = c_ref_blk

        j_b = np.zeros((int(e.ndof), ndof), dtype=np.float64)
        j_b[:, sl] = np.eye(int(e.ndof), dtype=np.float64)
        block_ops.append((e.name, j_b, w_phys_m, d_m))
        block_eval_meta.append((e.name, sl, m_exp, d_e, w_phys_m, d_m))

    c_syst = 0.5 * ((c_true - c_ref) + (c_true - c_ref).T)
    ev_cs, u_cs = np.linalg.eigh(c_syst)
    c_syst = (u_cs * np.maximum(ev_cs, 0.0)[None, :]) @ u_cs.T
    c_syst = 0.5 * (c_syst + c_syst.T)

    r_obs = np.asarray(joint_target.y_data, dtype=np.float64) - np.asarray(y_cent_tr, dtype=np.float64)
    gate_out = run_exposure_invariant_v25_ood_gate(
        r_obs,
        c_true,
        c_ref,
        block_ops,
        c_syst=c_syst,
        j_f=np.asarray(j_tr, dtype=np.float64),
        a_t2=np.asarray(a_t2, dtype=np.float64),
        n_boot=int(n_boot),
        delta0_floor=0.0,
        seed=int(seed),
        return_projector=True,
    )
    gate_obs = gate_out["gate"]
    p_prof = gate_out["p_prof"]
    boot_qg = gate_out["boot_q_global"]
    boot_qb = gate_out["boot_q_blocks"]
    boot_e2b = gate_out["boot_e2_blocks"]

    n_w = int(y_w_tr.shape[0])
    w_pr = np.asarray(w_prior, dtype=np.float64).reshape(-1)
    r_loo = np.zeros((ndof, n_w), dtype=np.float64)
    for i in range(n_w):
        others = [j for j in range(n_w) if j != i]
        w_o = w_pr[others]
        w_o = w_o / max(float(np.sum(w_o)), 1e-30)
        r_loo[:, i] = p_res @ (np.asarray(y_w_tr[i], dtype=np.float64) - w_o @ np.asarray(y_w_tr[others], dtype=np.float64))

    r_loo_prof = p_prof @ r_loo
    w_r_loo = _equilibrated_solve(c_true, r_loo)
    loo_qg = np.maximum(np.sum(r_loo * w_r_loo, axis=0) / float(max(ndof, 1)), 0.0)
    n_blk = len(block_eval_meta)
    loo_qb = np.zeros((n_w, n_blk), dtype=np.float64)
    loo_e2b = np.zeros((n_w, n_blk), dtype=np.float64)
    for bi, (_, sl, m_exp, d_e, w_phys_m, d_m) in enumerate(block_eval_meta):
        rm = r_loo[sl, :]
        rm_p = r_loo_prof[sl, :]
        loo_qb[:, bi] = np.maximum(np.einsum("ib,ij,jb->b", rm, m_exp, rm) / float(d_e), 0.0)
        loo_e2b[:, bi] = np.maximum(np.einsum("ib,ij,jb->b", rm_p, w_phys_m, rm_p) / float(d_m), 0.0)

    d_phys_loo = np.zeros(n_w, dtype=np.float64)
    for i in range(n_w):
        gi = evaluate_v25_ood_gate(
            float(loo_qg[i]),
            loo_qb[i],
            loo_e2b[i],
            boot_qg,
            boot_qb,
            boot_e2b,
            delta0=float(gate_obs.delta0),
        )
        d_phys_loo[i] = float(gi.d_phys_top_k)

    return {
        "delta_eff": float(gate_obs.delta_eff),
        "delta0": float(gate_obs.delta0),
        "d_phys_obs": float(gate_obs.d_phys_top_k),
        "is_stat_ood": bool(gate_obs.is_stat_ood),
        "d_boot_q95": float(gate_out["d_boot_q95"]),
        "d_phys_loo": d_phys_loo,
        "per_block_ood": gate_out["blocks"],
        "syst_profiled": bool(gate_out["syst_profiled"]),
        "projector_mode": str(gate_out["projector_mode"]),
    }


def evaluate_cross_nucleus_blind_ch_transfer_uq(
    *,
    obs: ExternalObservableData,
    beamline_blind: str,
    y_cent_blind: np.ndarray,
    y_worlds_blind: np.ndarray,
    j_blind: np.ndarray,
    c_bank_blind: np.ndarray,
    # Cross-nucleus joint training state (MicroBooNE Ar40 + fitted CH)
    joint_target_train: MultiExperimentRateShapeTarget,
    y_cent_train: np.ndarray,
    y_worlds_train: np.ndarray,
    j_train: np.ndarray,
    a_t2_train: np.ndarray,
    cov_alpha_t2_train: np.ndarray,
    r_t2_train: np.ndarray,
    w_local_bma: np.ndarray,
    w_ske_18ch: np.ndarray,
    n_eff_local_bma: Optional[float] = None,
    n_eff_ske_18ch: Optional[float] = None,
    delta_eff_train: float = 0.0,
    delta0_train: float = 0.0,
    d_phys_loo_train: Optional[np.ndarray] = None,
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE,
    fixed_eta1: float = 0.10,
    fixed_tau0: float = 0.10,
    tension_p_threshold: float = 0.01,
    c_train_sandwich: Optional[np.ndarray] = None,
    tension_train: Optional[DatasetTensionResult] = None,
    shape_subspace_t1: bool = True,
) -> Dict[str, Any]:
    """Track 3 ``rank_aware_neff`` Mode A (``rho = 0``) ``T1 x T2`` transfer onto a blind cross-CH holdout.

    Supports both Fit A (``MB + T2K -> blind MINERvA``) and Fit B (``MB + MINERvA -> blind T2K``),
    works seamlessly for arbitrary ``W`` worlds (``W=11`` and ``W>=16``), computes exact ``rho = 0``
    cross-beamline transfer, reports Track 3 ``rank_aware_neff`` alongside legacy ``fixed`` LW and
    ``raw`` baselines, evaluates shift-invariant train-vs-blind tension, and decomposes ``Sigma_T1``
    into coherent normalization vs shape-only bands.
    """
    y_c = np.asarray(y_cent_blind, dtype=np.float64).reshape(obs.n_bins)
    y_w_b = np.asarray(y_worlds_blind, dtype=np.float64)
    if y_w_b.ndim != 2 or y_w_b.shape[1] != obs.n_bins:
        raise ValueError(f"y_worlds_blind shape {y_w_b.shape} incompatible with n_bins={obs.n_bins}")
    n_w = int(y_w_b.shape[0])

    y_w_tr = np.asarray(y_worlds_train, dtype=np.float64)
    if y_w_tr.ndim != 2 or y_w_tr.shape != (n_w, joint_target_train.ndof):
        raise ValueError(
            f"y_worlds_train shape {y_w_tr.shape} incompatible with (n_worlds={n_w}, ndof_train={joint_target_train.ndof})"
        )
    if np.asarray(w_local_bma).reshape(-1).size != n_w or np.asarray(w_ske_18ch).reshape(-1).size != n_w:
        raise ValueError(f"Prior weight vectors must match n_worlds={n_w}")

    j_b_phys = np.asarray(j_blind, dtype=np.float64)
    if j_b_phys.ndim != 2 or j_b_phys.shape[0] != obs.n_bins:
        raise ValueError(f"j_blind shape {j_b_phys.shape} incompatible with n_bins={obs.n_bins}")
    cb_phys = 0.5 * (np.asarray(c_bank_blind, dtype=np.float64) + np.asarray(c_bank_blind, dtype=np.float64).T)

    # Project blind CH quantities into SPD Q_proj space
    q_p = obs.q_proj
    y_c_q = q_p.T @ y_c
    y_w_b_q = (q_p.T @ y_w_b.T).T
    j_b_q = q_p.T @ j_b_phys
    cb_q = 0.5 * ((q_p.T @ cb_phys @ q_p) + (q_p.T @ cb_phys @ q_p).T)
    r_b_phys = obs.y_data_1e38 - y_c
    r_b_q = obs.y_proj - y_c_q

    # Training residuals & linear T2 transfer operator L_T2 = J_blind @ A_T2_train
    y_c_tr = np.asarray(y_cent_train, dtype=np.float64).reshape(joint_target_train.ndof)
    r_tr = joint_target_train.y_data - y_c_tr
    c_tr = (
        joint_target_train.c_joint
        if c_train_sandwich is None
        else 0.5 * (np.asarray(c_train_sandwich, dtype=np.float64) + np.asarray(c_train_sandwich, dtype=np.float64).T)
    )
    j_tr = np.asarray(j_train, dtype=np.float64)
    a_t2 = np.asarray(a_t2_train, dtype=np.float64)
    cov_a = 0.5 * (np.asarray(cov_alpha_t2_train, dtype=np.float64) + np.asarray(cov_alpha_t2_train, dtype=np.float64).T)
    r_t2 = 0.5 * (np.asarray(r_t2_train, dtype=np.float64) + np.asarray(r_t2_train, dtype=np.float64).T)

    l_t2_q = j_b_q @ a_t2
    cov_t2_q = 0.5 * ((j_b_q @ cov_a @ j_b_q.T) + (j_b_q @ cov_a @ j_b_q.T).T)
    cov_t2_phys = 0.5 * ((j_b_phys @ cov_a @ j_b_phys.T) + (j_b_phys @ cov_a @ j_b_phys.T).T)

    # Causal training-only tension (strictly zero blind-label dependence)
    tension_train_use: Optional[DatasetTensionResult] = tension_train
    if tension_train_use is None and joint_target_train.n_experiments >= 2:
        tension_train_use = compute_dataset_tension_diagnostic(
            joint_target_train,
            r_tr,
            j_tr,
            r_t2,
            p_threshold=float(tension_p_threshold),
            c_true_joint=c_tr,
        )

    # Post-hoc shift-invariant tension between joint training set and blind cross-CH holdout at rho = 0
    # (reported solely as a diagnostic; NEVER used to inflate blind T1 predictions).
    spec_tr = ExperimentBlockSpec(
        name="cross_nuc_train_joint",
        beamline="train_joint_group",
        channel="mixed_Ar40_C12",
        y_data=joint_target_train.y_data.copy(),
        c_tot=c_tr.copy(),
        j_flux=None,
        w_phys=joint_target_train.w_phys_joint.copy(),
    )
    spec_bl = obs.to_experiment_block_spec(beamline=beamline_blind, channel=CHANNEL_C12)
    pair_target = MultiExperimentRateShapeTarget.from_experiments([spec_tr, spec_bl], flux_corr_rho=0.0)
    tension_blind = compute_dataset_tension_diagnostic(
        pair_target,
        np.concatenate([r_tr, r_b_q], axis=0),
        np.vstack([j_tr, j_b_q]),
        r_t2,
        p_threshold=float(tension_p_threshold),
    )

    zero_jf_b = np.zeros((obs.ndof, 1), dtype=np.float64)
    zero_jf_tr = np.zeros((joint_target_train.ndof, 1), dtype=np.float64)
    zero_nu_op = np.zeros((1, joint_target_train.ndof), dtype=np.float64)

    m_exp = whitened_quad_nll_and_coverage(
        r_b_q, obs.c_proj, None, residual_phys=r_b_phys, sd_pred_phys=obs.err_tot_1e38
    )
    tr_t2 = compute_same_beamline_transfer_cov(
        r_b_q,
        obs.c_proj,
        zero_jf_b,
        c_tr,
        zero_jf_tr,
        l_t2_q,
        zero_nu_op,
        r_tr,
        np.zeros_like(obs.c_proj),
        c_bank_target=cb_q,
        rho_beam=0.0,
        l_t2_train_self=j_tr @ a_t2,
    )
    sd_t2_pred_phys = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + cb_phys), 1e-30))
    m_t2 = whitened_quad_nll_and_coverage(
        r_b_q, obs.c_proj, cov_t2_q + cb_q, residual_phys=r_b_phys, sd_pred_phys=sd_t2_pred_phys
    )

    # Base-world T1 linear transfer residuals on blind CH holdout
    e_w_q = (y_w_b_q - y_c_q[None, :]) - ((y_w_tr - y_c_tr[None, :]) @ l_t2_q.T)

    def _pack_m(md: Mapping[str, Any]) -> Dict[str, float]:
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

    prior_variants: Dict[str, Any] = {}
    band_arrays: Dict[str, np.ndarray] = {
        "y_data": obs.y_data_1e38.copy(),
        "err_exp": obs.err_tot_1e38.copy(),
        "y_cent": y_c.copy(),
        "y_worlds": y_w_b.copy(),
        "edges": obs.edges.copy(),
        "sd_t2": np.sqrt(np.maximum(np.diag(cov_t2_phys), 0.0)),
        "sd_bank": np.sqrt(np.maximum(np.diag(cb_phys), 0.0)),
        "cov_t2_proj": cov_t2_q.copy(),
        "c_bank_proj": cb_q.copy(),
        "j_blind_phys": j_b_phys.copy(),
    }

    for w_name, w_vec, n_eff_override in (
        ("w_local_bma", w_local_bma, n_eff_local_bma),
        ("w_ske_18ch", w_ske_18ch, n_eff_ske_18ch),
    ):
        wv = np.asarray(w_vec, dtype=np.float64).reshape(-1)
        act = wv > 1e-12
        if not np.any(act):
            raise ValueError(f"Weighting {w_name!r} has no active positive weights")
        w_act = wv[act] / float(np.sum(wv[act]))
        ess_simp = float(1.0 / max(float(np.sum(w_act * w_act)), 1e-30))
        n_eff_use = ess_simp if n_eff_override is None else float(n_eff_override)

        beta2_val, beta2_src = _calibrate_beta2_external(
            d_phys_loo=d_phys_loo_train,
            y_w_mb=y_w_tr,
            y_w_ch=y_w_b_q,
            c_exp_ch=obs.c_proj,
            w_prior=wv,
            a_t2=a_t2,
            j_ch=j_b_q,
            delta0=float(delta0_train),
        )

        # Primary: Track 3 rank_aware_neff (default shrinkage_mode).
        # When shape_subspace_t1=True, decompose Q_proj via the width-orthogonal oblique basis
        # preserving norm-shape cross-covariance and exact raw-limit identity.
        if bool(shape_subspace_t1):
            t1_ra = compute_shape_subspace_v25_t1_cov(
                e_w_q[act],
                y_w_b_q[act],
                y_c_q,
                w_act,
                obs.c_proj,
                np.zeros_like(cb_q),
                obs.widths,
                obs.q_proj,
                delta_eff=float(delta_eff_train),
                beta2=beta2_val,
                eta1=(float(fixed_eta1) if shrinkage_mode == "fixed" else None),
                tau0=(float(fixed_tau0) if shrinkage_mode == "fixed" else None),
                include_bias=True,
                shrinkage_mode=str(shrinkage_mode),
                n_eff=n_eff_use,
            )
            sig_t1_ra_q = 0.5 * ((t1_ra["cov_t1_v25"] + t1_ra["cov_t1_term2"]) + (t1_ra["cov_t1_v25"] + t1_ra["cov_t1_term2"]).T)
            cov_prior_ra_q = t1_ra["cov_prior"]
            t1_ra_chi_bar = float(t1_ra["chi_bar"])
            t1_ra_tr_t1 = float(t1_ra["tr_t1_white"])
            t1_ra_tr_pr = float(t1_ra["tr_pr_white"])
            t1_ra_telemetry = dict(t1_ra["shrinkage_telemetry"])
        else:
            t1_ra = compute_invariant_v25_t1_cov(
                e_w_q[act],
                y_w_b_q[act],
                w_act,
                obs.c_proj,
                np.zeros_like(cb_q),
                delta_eff=float(delta_eff_train),
                beta2=beta2_val,
                eta1=(float(fixed_eta1) if shrinkage_mode == "fixed" else None),
                tau0=(float(fixed_tau0) if shrinkage_mode == "fixed" else None),
                include_bias=True,
                shrinkage_mode=str(shrinkage_mode),
                n_eff=n_eff_use,
            )
            sig_t1_ra_q = 0.5 * ((t1_ra["cov_t1_v25"] + t1_ra["cov_t1_term2"]) + (t1_ra["cov_t1_v25"] + t1_ra["cov_t1_term2"]).T)
            cov_prior_ra_q = t1_ra["cov_prior"]
            t1_ra_chi_bar = float(t1_ra["chi_bar"])
            t1_ra_tr_t1 = float(t1_ra["tr_t1_white"])
            t1_ra_tr_pr = float(t1_ra["tr_pr_white"])
            t1_ra_telemetry = {**t1_ra["shrinkage_telemetry"], "shape_subspace_t1": False}

        # Side-by-side legacy fixed LW(0.10, 0.10) & raw (0, 0) for direct diff vs Zero-Retraining Opener
        t1_fix = compute_invariant_v25_t1_cov(
            e_w_q[act],
            y_w_b_q[act],
            w_act,
            obs.c_proj,
            np.zeros_like(cb_q),
            delta_eff=float(delta_eff_train),
            beta2=beta2_val,
            eta1=float(fixed_eta1),
            tau0=float(fixed_tau0),
            include_bias=True,
            shrinkage_mode="fixed",
            n_eff=n_eff_use,
        )
        sig_t1_fix_q = 0.5 * ((t1_fix["cov_t1_v25"] + t1_fix["cov_t1_term2"]) + (t1_fix["cov_t1_v25"] + t1_fix["cov_t1_term2"]).T)

        t1_raw = compute_invariant_v25_t1_cov(
            e_w_q[act],
            y_w_b_q[act],
            w_act,
            obs.c_proj,
            np.zeros_like(cb_q),
            delta_eff=float(delta_eff_train),
            beta2=beta2_val,
            include_bias=True,
            shrinkage_mode="raw",
            n_eff=n_eff_use,
        )
        sig_t1_raw_q = 0.5 * ((t1_raw["cov_t1_v25"] + t1_raw["cov_t1_term2"]) + (t1_raw["cov_t1_v25"] + t1_raw["cov_t1_term2"]).T)

        # Causal tension-inflated Track 3 T1 (driven ONLY by tension_train_use; EXACT IDENTITY if None or undetected!)
        if tension_train_use is not None:
            infl_ra = inflate_t1_cov_for_tension(
                sig_t1_ra_q,
                tension_train_use,
                j_target=j_b_q,
                cov_prior_target=cov_prior_ra_q,
                c_exp_target=obs.c_proj,
                chi_bar_target=t1_ra_chi_bar,
            )
        else:
            sig_base_sym = 0.5 * (sig_t1_ra_q + sig_t1_ra_q.T)
            infl_ra = {
                "cov_t1_inflated": sig_base_sym.copy(),
                "cov_t1_tension_add": np.zeros_like(sig_base_sym),
                "inflation_active": False,
                "trace_ratio_vs_base": 1.0,
                "whitened_trace_add": 0.0,
            }
        sig_t1_ra_infl_q = infl_ra["cov_t1_inflated"]

        # Exact Mode A (rho = 0) transfer verification via compute_same_beamline_transfer_cov
        tr_ra = compute_same_beamline_transfer_cov(
            r_b_q, obs.c_proj, zero_jf_b, c_tr, zero_jf_tr, l_t2_q, zero_nu_op, r_tr,
            sig_t1_ra_q, c_bank_target=cb_q, rho_beam=0.0, l_t2_train_self=j_tr @ a_t2,
        )
        tr_ra_infl = compute_same_beamline_transfer_cov(
            r_b_q, obs.c_proj, zero_jf_b, c_tr, zero_jf_tr, l_t2_q, zero_nu_op, r_tr,
            sig_t1_ra_infl_q, c_bank_target=cb_q, rho_beam=0.0, l_t2_train_self=j_tr @ a_t2,
        )

        sig_t1_ra_phys = q_p @ sig_t1_ra_q @ q_p.T
        sig_t1_ra_infl_phys = q_p @ sig_t1_ra_infl_q @ q_p.T
        sig_t1_fix_phys = q_p @ sig_t1_fix_q @ q_p.T
        sig_t1_raw_phys = q_p @ sig_t1_raw_q @ q_p.T

        decomp_ra = compute_t1_norm_shape_decomposition(sig_t1_ra_infl_phys, y_c, obs.widths)
        decomp_raw = compute_t1_norm_shape_decomposition(sig_t1_raw_phys, y_c, obs.widths)

        sd_ra_pred = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + sig_t1_ra_phys + cb_phys), 1e-30))
        sd_infl_pred = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + sig_t1_ra_infl_phys + cb_phys), 1e-30))
        sd_fix_pred = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + sig_t1_fix_phys + cb_phys), 1e-30))
        sd_raw_pred = np.sqrt(np.maximum(np.diag(obs.cov_tot_1e38 + cov_t2_phys + sig_t1_raw_phys + cb_phys), 1e-30))

        m_ra = whitened_quad_nll_and_coverage(
            r_b_q, obs.c_proj, cov_t2_q + sig_t1_ra_q + cb_q, residual_phys=r_b_phys, sd_pred_phys=sd_ra_pred
        )
        m_infl = whitened_quad_nll_and_coverage(
            r_b_q, obs.c_proj, cov_t2_q + sig_t1_ra_infl_q + cb_q, residual_phys=r_b_phys, sd_pred_phys=sd_infl_pred
        )
        m_fix = whitened_quad_nll_and_coverage(
            r_b_q, obs.c_proj, cov_t2_q + sig_t1_fix_q + cb_q, residual_phys=r_b_phys, sd_pred_phys=sd_fix_pred
        )
        m_raw = whitened_quad_nll_and_coverage(
            r_b_q, obs.c_proj, cov_t2_q + sig_t1_raw_q + cb_q, residual_phys=r_b_phys, sd_pred_phys=sd_raw_pred
        )

        rho0_mode_a_vs_b_diff = abs(
            float(tr_ra["mode_a_standalone"]["chi2"]) - float(tr_ra["mode_b_beamline_calibrated"]["chi2"])
        )
        rho0_beam_shift_l2 = float(np.linalg.norm(tr_ra["delta_y_beam_mode_b"]))

        prior_variants[w_name] = {
            "weights": wv.tolist(),
            "ess_weights": ess_simp,
            "n_eff_used": n_eff_use,
            "shrinkage_mode": str(shrinkage_mode),
            "shrinkage_telemetry": t1_ra_telemetry,
            "beta2": float(beta2_val),
            "beta2_source": beta2_src,
            "chi_bar": t1_ra_chi_bar,
            "tr_t1_white": t1_ra_tr_t1,
            "tr_pr_white": t1_ra_tr_pr,
            "t1xt2_rank_aware": _pack_m(m_ra),
            "t1xt2_rank_aware_tension_inflated": _pack_m(m_infl),
            "t1xt2_fixed_lw": _pack_m(m_fix),
            "t1xt2_raw": _pack_m(m_raw),
            "t1_norm_shape_decomp": {k: v for k, v in decomp_ra.items() if k != "sd_shape_phys"},
            "t1_raw_norm_shape_decomp": {k: v for k, v in decomp_raw.items() if k != "sd_shape_phys"},
            "tension_inflation_active": bool(infl_ra["inflation_active"]),
            "t1_inflation_trace_ratio": float(infl_ra["trace_ratio_vs_base"]),
            "rho0_mode_a_vs_b_chi2_diff": float(rho0_mode_a_vs_b_diff),
            "rho0_beam_shift_l2": float(rho0_beam_shift_l2),
            "psd_vs_cross_rel_err_rank_aware": float(tr_ra["mode_a_standalone"]["psd_vs_cross_rel_err"]),
            "psd_vs_cross_rel_err_infl": float(tr_ra_infl["mode_a_standalone"]["psd_vs_cross_rel_err"]),
        }

        band_arrays[f"{w_name}__sd_t1_raw"] = np.sqrt(np.maximum(np.diag(sig_t1_raw_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_t1_rank_aware"] = np.sqrt(np.maximum(np.diag(sig_t1_ra_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_t1_infl"] = np.sqrt(np.maximum(np.diag(sig_t1_ra_infl_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_t1_shape"] = decomp_ra["sd_shape_phys"]
        band_arrays[f"{w_name}__sd_tot_rank_aware"] = np.sqrt(np.maximum(np.diag(cov_t2_phys + sig_t1_ra_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_tot_infl"] = np.sqrt(np.maximum(np.diag(cov_t2_phys + sig_t1_ra_infl_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__sd_tot_fixed_lw"] = np.sqrt(np.maximum(np.diag(cov_t2_phys + sig_t1_fix_phys + cb_phys), 0.0))
        band_arrays[f"{w_name}__cov_pred_rank_aware_proj"] = tr_ra["mode_a_standalone"]["cov_pred"]
        band_arrays[f"{w_name}__cov_pred_infl_proj"] = tr_ra_infl["mode_a_standalone"]["cov_pred"]
        band_arrays[f"{w_name}__z_canon_rank_aware"] = m_ra["z_canon"]
        band_arrays[f"{w_name}__z_canon_infl"] = m_infl["z_canon"]

    int_data = float(np.sum(obs.y_data_1e38 * obs.widths))
    int_pred = float(np.sum(y_c * obs.widths))
    y_cent_v = np.asarray(y_c, dtype=np.float64).reshape(-1)
    y_data_raw = np.asarray(obs.y_data_1e38, dtype=np.float64).reshape(-1)
    cov_raw = np.asarray(obs.cov_tot_1e38, dtype=np.float64)
    chi2_diag_raw = float(np.sum(((y_cent_v - y_data_raw) ** 2) / np.maximum(np.diag(cov_raw), 1e-30)))
    chi2_diag_ndof = float(chi2_diag_raw / float(max(int(y_data_raw.size), 1)))
    ns_decomp: Optional[Dict[str, Any]] = None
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

    exp_only_pack = _pack_m(m_exp)
    exp_only_pack["chi2_diag"] = chi2_diag_raw
    exp_only_pack["chi2_diag_per_ndof"] = chi2_diag_ndof
    exp_only_pack["full_to_diag_ratio"] = float(m_exp["chi2"]) / max(chi2_diag_raw, 1e-30)
    exp_only_pack["norm_shape_decomp"] = ns_decomp

    tension_dict = tension_blind.to_dict()
    tension_dict["t1_inflation_trace_ratio_local_bma"] = float(prior_variants["w_local_bma"]["t1_inflation_trace_ratio"])
    tension_dict["t1_inflation_trace_ratio_ske_18ch"] = float(prior_variants["w_ske_18ch"]["t1_inflation_trace_ratio"])

    summary = {
        "experiment": obs.experiment,
        "observable": obs.name,
        "beamline": beamline_blind,
        "rho_beamline": 0.0,
        "n_bins": obs.n_bins,
        "ndof": obs.ndof,
        "n_worlds": n_w,
        "shrinkage_mode": str(shrinkage_mode),
        "integrated_data_1e38": int_data,
        "integrated_pred_1e38": int_pred,
        "rate_ratio": int_pred / max(int_data, 1e-30),
        "exp_only": exp_only_pack,
        "t2_only": {
            **_pack_m(m_t2),
            "rho0_mode_a_vs_b_chi2_diff": abs(
                float(tr_t2["mode_a_standalone"]["chi2"]) - float(tr_t2["mode_b_beamline_calibrated"]["chi2"])
            ),
        },
        "prior_variants": prior_variants,
        "dataset_tension": tension_dict,
        "posthoc_train_vs_blind_tension": dict(tension_dict),
        "tension_train": (tension_train_use.to_dict() if tension_train_use is not None else None),
        "tension_inflation_source": ("tension_train" if tension_train_use is not None else "none"),
    }
    return {"summary": summary, "arrays": band_arrays, "tension_result": tension_blind}


def compute_cross_nucleus_bma_weights(
    *,
    joint_target: MultiExperimentRateShapeTarget,
    z_worlds: np.ndarray,
    z_cent: np.ndarray,
    f_sqrt_z: np.ndarray,
    f_ar40: np.ndarray,
    f_all_dict: Mapping[str, np.ndarray],
    ch_weight_dict: Mapping[str, float],
    r_joint: np.ndarray,
    j_joint: np.ndarray,
    y_worlds_joint: np.ndarray,
    y_cent_joint: np.ndarray,
    r_t2: np.ndarray,
    dial_to_alpha_z: Optional[np.ndarray] = None,
    bma_mode: str = "bma_mog_k200",
    min_ess: float = 3.5,
    veto_delta_q: float = 6.0,
    p_threshold: float = 0.01,
    use_kernel_ess: bool = True,
    c_true_joint: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute joint multi-experiment local BMA weights (``Ar40 + fitted CH``) + SKE 18ch & tension."""
    z_w = np.asarray(z_worlds, dtype=np.float64)
    z_c = np.asarray(z_cent, dtype=np.float64).reshape(-1)
    fs = np.asarray(f_sqrt_z, dtype=np.float64)

    z_wh_ar40, _, _ = whiten_zmap_embeddings_by_fisher(z_w, [np.asarray(f_ar40, dtype=np.float64)], channel_weights=[1.0])
    ch_names_f = list(f_all_dict.keys())
    z_wh_all, _, _ = whiten_zmap_embeddings_by_fisher(
        z_w,
        [np.asarray(f_all_dict[ch], dtype=np.float64) for ch in ch_names_f],
        channel_weights=[float(ch_weight_dict.get(ch, 1.0)) for ch in ch_names_f],
    )
    # Canonical global SKE & structured local BMA prior weights consistently use matern32 kernel.
    ske_ar40 = compute_fisher_geometry_weights(z_wh_ar40, method="simplex_kernel_energy", kernel="matern32")
    ske_all = compute_fisher_geometry_weights(z_wh_all, method="simplex_kernel_energy", kernel="matern32")

    alpha_worlds = (z_w - z_c[None, :]) @ fs.T
    prior_res: StructuredPriorResult = build_structured_prior_cov(
        alpha_worlds,
        n_z=int(alpha_worlds.shape[1]),
        dial_to_alpha_z=dial_to_alpha_z,
        weighting="simplex_kernel_energy",
        kernel="matern32",
        distance_alphas=z_wh_all,
    )
    target_for_bma = (
        replace_target_covariance(joint_target, c_true_joint) if c_true_joint is not None else joint_target
    )
    res = evaluate_multi_experiment_bma_and_tension(
        target_for_bma,
        alpha_worlds,
        prior_res,
        r_joint,
        j_joint,
        np.asarray(y_worlds_joint, dtype=np.float64) - np.asarray(y_cent_joint, dtype=np.float64)[None, :],
        r_t2,
        mode=str(bma_mode),
        min_ess=float(min_ess),
        veto_delta_q=float(veto_delta_q),
        use_kernel_ess=bool(use_kernel_ess),
        p_threshold=float(p_threshold),
    )
    w_ske_18 = np.asarray(ske_all.weights, dtype=np.float64)
    k_ske_18 = np.asarray(ske_all.kernel_matrix, dtype=np.float64)
    n_eff_ske = float(1.0 / max(float(w_ske_18 @ (k_ske_18 @ w_ske_18)), 1e-30))
    return {
        "multi_bma": res["multi_bma"],
        "per_exp_bma": res["per_exp_bma"],
        "tension_all_blocks": res["tension"],
        "w_local_bma": np.asarray(res["multi_bma"].posterior.posterior_weights, dtype=np.float64),
        "n_eff_local_bma": float(res["multi_bma"].posterior.n_eff_post),
        "w_ske_ar40": np.asarray(ske_ar40.weights, dtype=np.float64),
        "w_ske_18ch": w_ske_18,
        "n_eff_ske_18ch": n_eff_ske,
    }


# ---------------------------------------------------------------------------
# 8. Deterministic Synthetic Cross-Nucleus Smoke Fit Engine (CPU-Fast Testing)
# ---------------------------------------------------------------------------
def run_synthetic_cross_nucleus_smoke_fit(
    *,
    fit_mode: str,
    blind_eval: str,
    joint_info: Mapping[str, Any],
    ev_t2k: Optional[T2KND280STVEvaluator],
    ev_minerva: Optional[MINERvALESTVEvaluator],
    rate_shift_mode: str = "per_nucleus_spline",
    n_worlds: int = 11,
    z_dim: int = 16,
    k_ar40: int = 5,
    k_c12: int = 5,
    e_lo_gev: float = MODEL_E_MIN_GEV,
    e_hi_gev: float = MODEL_E_MAX_GEV,
    n_steps: int = 8,
    lam_kl_ar40: float = 100.0,
    lam_kl_c12: float = 100.0,
    seed: int = 20261204,
    writer: Any = None,
) -> Dict[str, Any]:
    """Deterministic pure-NumPy/SciPy end-to-end cross-nucleus smoke fit on real target covariances.

    Exercises the exact ``MultiExperimentRateShapeTarget``, ``PerNucleusRateConfig``,
    ``C12LogSplineRateShift``, ``solve_cross_nucleus_xi_gn_step``, ``DualNucleusDisjointP0AuditBank``,
    ``compute_cross_nucleus_tension_summary``, and ``evaluate_cross_nucleus_blind_ch_transfer_uq``
    (Track 3 ``rank_aware_neff``) in < 2s on CPU for fast unit/CI validation.
    """
    rng = np.random.default_rng(int(seed))
    joint_target: MultiExperimentRateShapeTarget = joint_info["joint_target"]
    mb_blocks: Tuple[str, ...] = tuple(joint_info["mb_block_names"])
    ch_blocks: Tuple[str, ...] = tuple(joint_info["ch_block_names"])
    ndof_tr = joint_target.ndof
    mb_ndof = int(joint_info["mb_slice"].stop)
    ch_ndof = ndof_tr - mb_ndof

    k_c12_eff = int(k_c12) if rate_shift_mode == "per_nucleus_spline" else 0
    rate_cfg = PerNucleusRateConfig(
        z_dim=int(z_dim),
        k_ar40=int(k_ar40),
        k_c12=k_c12_eff,
        rate_shift_mode=rate_shift_mode,
    )
    d_xi = rate_cfg.d_xi
    c12_spline = C12LogSplineRateShift(
        e_lo_gev=e_lo_gev,
        e_hi_gev=e_hi_gev,
        n_knots=k_c12_eff,
        allow_high_e_beyond_9_gev=(float(e_hi_gev) > MODEL_E_MAX_GEV + 1e-12),
    )

    # Synthetic linear forward model respecting strict per-nucleus rate shift isolation!
    sd_tr = np.sqrt(np.maximum(np.diag(joint_target.c_joint), 1e-12))
    j_syn = np.zeros((ndof_tr, d_xi), dtype=np.float64)
    j_syn[:, rate_cfg.slice_z] = sd_tr[:, None] * rng.normal(0.0, 0.35, size=(ndof_tr, z_dim))
    if k_ar40 > 0:
        j_syn[:mb_ndof, rate_cfg.slice_ar40] = sd_tr[:mb_ndof, None] * rng.normal(0.0, 0.45, size=(mb_ndof, k_ar40))
        if rate_shift_mode == "carried_ar40_spline":
            j_syn[mb_ndof:, rate_cfg.slice_ar40] = sd_tr[mb_ndof:, None] * rng.normal(0.0, 0.35, size=(ch_ndof, k_ar40))
    if k_c12_eff > 0:
        j_syn[mb_ndof:, rate_cfg.slice_c12] = sd_tr[mb_ndof:, None] * rng.normal(0.0, 0.50, size=(ch_ndof, k_c12_eff))

    # Add realistic shared-scale mode along y_data for both Ar40 and C12
    j_syn[:mb_ndof, 0] += 0.25 * joint_target.y_data[:mb_ndof]
    j_syn[mb_ndof:, 0] += 0.35 * joint_target.y_data[mb_ndof:]
    if k_c12_eff > 0:
        j_syn[mb_ndof:, rate_cfg.slice_c12.start] += 0.80 * joint_target.y_data[mb_ndof:]

    xi_true = np.zeros(d_xi, dtype=np.float64)
    xi_true[rate_cfg.slice_z] = rng.normal(0.0, 0.35, size=z_dim)
    if k_ar40 > 0:
        xi_true[rate_cfg.slice_ar40] = rng.normal(0.0, 0.08, size=k_ar40)
    if k_c12_eff > 0:
        xi_true[rate_cfg.slice_c12] = rng.normal(0.0, 0.12, size=k_c12_eff)

    y0_tr = joint_target.y_data - j_syn @ xi_true
    xi_cur = np.zeros(d_xi, dtype=np.float64)

    # Synthetic dual-nucleus Fisher & fixed-p0 audit banks
    n_aud = 512
    s_ar_aud = np.zeros((n_aud, d_xi), dtype=np.float64)
    s_ar_aud[:, rate_cfg.slice_z] = rng.normal(0.0, 0.4, size=(n_aud, z_dim))
    if k_ar40 > 0:
        s_ar_aud[:, rate_cfg.slice_ar40] = rng.normal(0.0, 0.4, size=(n_aud, k_ar40))
    s_ar_aud -= np.mean(s_ar_aud, axis=0, keepdims=True)
    f_ar_xi = (s_ar_aud.T @ s_ar_aud) / float(n_aud - 1)
    f_ar_xi = 0.5 * (f_ar_xi + f_ar_xi.T)

    s_c12_aud = np.zeros((n_aud, d_xi), dtype=np.float64)
    s_c12_aud[:, rate_cfg.slice_z] = rng.normal(0.0, 0.4, size=(n_aud, z_dim))
    if k_c12_eff > 0:
        s_c12_aud[:, rate_cfg.slice_c12] = rng.normal(0.0, 0.4, size=(n_aud, k_c12_eff))
    elif rate_shift_mode == "carried_ar40_spline" and k_ar40 > 0:
        s_c12_aud[:, rate_cfg.slice_ar40] = rng.normal(0.0, 0.4, size=(n_aud, k_ar40))
    s_c12_aud -= np.mean(s_c12_aud, axis=0, keepdims=True)
    f_c12_xi = (s_c12_aud.T @ s_c12_aud) / float(n_aud - 1)
    f_c12_xi = 0.5 * (f_c12_xi + f_c12_xi.T)

    # Independent held-out audit banks (disjoint rows from anchor!)
    s_ar_ho = rng.normal(0.0, 0.4, size=(n_aud, d_xi))
    if k_c12_eff > 0:
        s_ar_ho[:, rate_cfg.slice_c12] = 0.0
    s_ar_ho -= np.mean(s_ar_ho, axis=0, keepdims=True)

    s_c12_ho = rng.normal(0.0, 0.4, size=(n_aud, d_xi))
    if rate_shift_mode != "carried_ar40_spline" and k_ar40 > 0:
        s_c12_ho[:, rate_cfg.slice_ar40] = 0.0
    s_c12_ho -= np.mean(s_c12_ho, axis=0, keepdims=True)

    ch_exps = fitted_ch_experiments_for_fit_mode(fit_mode)
    audit_bank = DualNucleusDisjointP0AuditBank(
        ar40_seed=seed + KL_AUDIT_SEED_OFFSET_AR40,
        ar40_logp0=np.zeros(n_aud, dtype=np.float64),
        ar40_ok0=np.ones(n_aud, dtype=bool),
        c12_banks={
            ek: {
                "seed": seed + KL_AUDIT_SEED_OFFSET_C12 + i,
                "logp0": np.zeros(n_aud, dtype=np.float64),
                "ok0": np.ones(n_aud, dtype=bool),
            }
            for i, ek in enumerate(ch_exps)
        },
        lam_kl_ar40=lam_kl_ar40,
        lam_kl_c12=lam_kl_c12,
    )

    p_ar40 = np.diag(np.full(k_ar40, 10.0, dtype=np.float64)) if k_ar40 > 0 else np.zeros((0, 0))
    history: List[Dict[str, Any]] = []
    ema_xi = xi_cur.copy()

    for step in range(1, int(n_steps) + 1):
        y_cur = y0_tr + j_syn @ xi_cur
        resid = joint_target.y_data - y_cur
        sc = joint_target.score_predictions(y_cur)

        lp_ar = s_ar_aud @ xi_cur
        st_ar = fixed_base_kl_stats(lp_ar, np.zeros(n_aud), np.ones(n_aud, dtype=bool))
        g_kl_ar = st_ar["dkl_dlogp"] @ s_ar_aud

        lp_c12 = s_c12_aud @ xi_cur
        st_c12 = fixed_base_kl_stats(lp_c12, np.zeros(n_aud), np.ones(n_aud, dtype=bool))
        g_kl_c12 = st_c12["dkl_dlogp"] @ s_c12_aud

        _, th_ar, th_c12 = rate_cfg.unpack_xi(xi_cur)
        _, g_c12_pr, p_c12_pr = c12_spline.prior_penalty_and_grad(th_c12) if k_c12_eff > 0 else (0.0, None, None)
        g_ar_pr = (p_ar40 @ th_ar) if k_ar40 > 0 else None

        gn = solve_cross_nucleus_xi_gn_step(
            joint_target=joint_target,
            resid_joint=resid,
            j_joint_xi=j_syn,
            rate_cfg=rate_cfg,
            fisher_ar40_xi=f_ar_xi,
            g_kl_ar40_xi=g_kl_ar,
            fisher_c12_xi=f_c12_xi,
            g_kl_c12_xi=g_kl_c12,
            xi_cur=xi_cur,
            lam_kl_ar40=lam_kl_ar40,
            lam_kl_c12=lam_kl_c12,
            ar40_rate_prior_grad=g_ar_pr,
            ar40_rate_prior_prec=(p_ar40 if k_ar40 > 0 else None),
            c12_rate_prior_grad=g_c12_pr,
            c12_rate_prior_prec=p_c12_pr,
            max_fisher_step=0.40,
        )
        xi_cur = xi_cur + gn["dxi"]
        ema_xi = 0.5 * ema_xi + 0.5 * xi_cur if step > 1 else xi_cur.copy()

        rec = {
            "global_step": step,
            "chi2_joint": float(sc["chi2_joint"]),
            "chi2_ar40_sum": float(sum(sc["per_experiment"][b]["chi2_exp"] for b in mb_blocks)),
            "chi2_ch_sum": float(sum(sc["per_experiment"][b]["chi2_exp"] for b in ch_blocks)),
            "kl_ar40": float(st_ar["kl_base"]),
            "kl_c12": float(st_c12["kl_base"]),
            "ess_ar40": float(st_ar["ess_base_frac"]),
            "ess_c12": float(st_c12["ess_base_frac"]),
            "f_step": float(gn["f_step"]),
        }
        history.append(rec)
        if writer is not None:
            writer.add_scalar("train/chi2_joint", rec["chi2_joint"], step)
            writer.add_scalar("train/chi2_ar40", rec["chi2_ar40_sum"], step)
            writer.add_scalar("train/chi2_ch", rec["chi2_ch_sum"], step)
            writer.add_scalar("train/kl_ar40", rec["kl_ar40"], step)
            writer.add_scalar("train/kl_c12", rec["kl_c12"], step)

    # Final EMA audit + UQ
    y_ema = y0_tr + j_syn @ ema_xi
    sc_ema = joint_target.score_predictions(y_ema)
    r_ema = sc_ema["resid_joint"]
    z_ema, th_ar_ema, th_c12_ema = rate_cfg.unpack_xi(ema_xi)

    st_ar_fin = fixed_base_kl_stats(s_ar_aud @ ema_xi, np.zeros(n_aud), np.ones(n_aud, dtype=bool))
    st_c12_fin = fixed_base_kl_stats(s_c12_aud @ ema_xi, np.zeros(n_aud), np.ones(n_aud, dtype=bool))
    audit_bank.evaluate_from_logps(
        ar40_logp=s_ar_ho @ ema_xi,
        ar40_ok=np.ones(n_aud, dtype=bool),
        ar40_kl_anchor=st_ar_fin["kl_base"],
        c12_logps={
            ek: (s_c12_ho @ ema_xi, np.ones(n_aud, dtype=bool), st_c12_fin["kl_base"])
            for ek in ch_exps
        },
        global_step=int(n_steps) + 1,
        writer=writer,
        is_final=True,
        verbose=False,
    )

    # Exact joint T2 sandwich + cross-nucleus tension
    r_t2 = lam_kl_ar40 * f_ar_xi + lam_kl_c12 * f_c12_xi + 1e-2 * np.eye(d_xi)
    if k_ar40 > 0:
        r_t2[rate_cfg.slice_ar40, rate_cfg.slice_ar40] += p_ar40
    if k_c12_eff > 0:
        r_t2[rate_cfg.slice_c12, rate_cfg.slice_c12] += c12_spline.prior_precision
    r_t2 = 0.5 * (r_t2 + r_t2.T)

    w_j = joint_target.woodbury.apply_w_wood(j_syn)
    k_t2 = 0.5 * ((j_syn.T @ w_j + r_t2) + (j_syn.T @ w_j + r_t2).T)
    l_k = sla.cholesky(k_t2, lower=True, check_finite=False)
    a_t2 = sla.cho_solve((l_k, True), w_j.T, check_finite=False)
    cov_alpha_t2 = 0.5 * ((a_t2 @ joint_target.c_joint @ a_t2.T) + (a_t2 @ joint_target.c_joint @ a_t2.T).T)

    tension_res = compute_cross_nucleus_tension_summary(
        joint_target=joint_target,
        mb_block_names=mb_blocks,
        ch_block_names=ch_blocks,
        r_joint=r_ema,
        j_joint=j_syn,
        r_theta=r_t2,
    )

    # Synthetic worlds for W=n_worlds
    z_worlds = rng.normal(0.0, 0.8, size=(int(n_worlds), int(z_dim)))
    xi_worlds = np.zeros((int(n_worlds), d_xi), dtype=np.float64)
    xi_worlds[:, rate_cfg.slice_z] = z_worlds
    if k_ar40 > 0:
        xi_worlds[:, rate_cfg.slice_ar40] = rng.normal(0.0, 0.12, size=(int(n_worlds), k_ar40))
    if k_c12_eff > 0:
        xi_worlds[:, rate_cfg.slice_c12] = rng.normal(0.0, 0.18, size=(int(n_worlds), k_c12_eff))
    y_worlds_tr = y0_tr[None, :] + xi_worlds @ j_syn.T + rng.normal(0.0, 0.02, size=(int(n_worlds), ndof_tr)) * sd_tr[None, :]

    w_local = rng.dirichlet(np.ones(int(n_worlds)) * 2.0)
    w_ske = np.full(int(n_worlds), 1.0 / float(n_worlds), dtype=np.float64)

    blind_report: Optional[Dict[str, Any]] = None
    blind_arrays: Dict[str, np.ndarray] = {}
    if blind_eval in ("t2k", "minerva"):
        ev_bl = ev_t2k if blind_eval == "t2k" else ev_minerva
        assert ev_bl is not None, f"blind_eval={blind_eval!r} requires corresponding evaluator"
        bl_beam = BEAMLINE_T2K if blind_eval == "t2k" else BEAMLINE_MINERVA
        bl_obs_names = (
            T2K_STV_OBSERVABLES
            if blind_eval == "t2k"
            else tuple(k for k in MINERVA_STV_HEADLINE_OBSERVABLES if k in ev_bl.observables)
        )
        obs_rep: Dict[str, Any] = {}
        for on in bl_obs_names:
            obs = ev_bl.observable(on)
            j_bl = np.zeros((obs.n_bins, d_xi), dtype=np.float64)
            j_bl[:, rate_cfg.slice_z] = obs.err_tot_1e38[:, None] * rng.normal(0.0, 0.30, size=(obs.n_bins, z_dim))
            j_bl[:, 0] += 0.35 * obs.y_data_1e38
            if k_c12_eff > 0:
                j_bl[:, rate_cfg.slice_c12.start] += 0.80 * obs.y_data_1e38
                if k_c12_eff > 1:
                    j_bl[:, rate_cfg.slice_c12.start + 1 : rate_cfg.slice_c12.stop] = (
                        obs.err_tot_1e38[:, None] * rng.normal(0.0, 0.25, size=(obs.n_bins, k_c12_eff - 1))
                    )
            elif rate_shift_mode == "carried_ar40_spline" and k_ar40 > 0:
                j_bl[:, rate_cfg.slice_ar40.start] += 0.50 * obs.y_data_1e38
            y0_bl = obs.y_data_1e38 - j_bl @ xi_true
            y_c_bl = y0_bl + j_bl @ ema_xi
            y_w_bl = y0_bl[None, :] + xi_worlds @ j_bl.T + rng.normal(0.0, 0.02, size=(int(n_worlds), obs.n_bins)) * obs.err_tot_1e38[None, :]
            c_bank_bl = np.diag((0.005 * np.maximum(np.abs(y_c_bl), 1e-6)) ** 2)

            uq_bl = evaluate_cross_nucleus_blind_ch_transfer_uq(
                obs=obs,
                beamline_blind=bl_beam,
                y_cent_blind=y_c_bl,
                y_worlds_blind=y_w_bl,
                j_blind=j_bl,
                c_bank_blind=c_bank_bl,
                joint_target_train=joint_target,
                y_cent_train=y_ema,
                y_worlds_train=y_worlds_tr,
                j_train=j_syn,
                a_t2_train=a_t2,
                cov_alpha_t2_train=cov_alpha_t2,
                r_t2_train=r_t2,
                w_local_bma=w_local,
                w_ske_18ch=w_ske,
                delta_eff_train=0.0,
                delta0_train=1.0,
                shrinkage_mode=DEFAULT_T1_SHRINKAGE_MODE,
                tension_train=tension_res["all_blocks_result"],
            )
            obs_rep[on] = uq_bl["summary"]
            for ak, av in uq_bl["arrays"].items():
                blind_arrays[f"blind_{blind_eval}__{on}__{ak}"] = np.asarray(av)

        hl_exp = float(np.mean([obs_rep[on]["exp_only"]["chi2_per_ndof"] for on in bl_obs_names]))
        hl_ra_loc = float(
            np.mean(
                [obs_rep[on]["prior_variants"]["w_local_bma"]["t1xt2_rank_aware_tension_inflated"]["chi2_per_ndof"] for on in bl_obs_names]
            )
        )
        hl_cov68 = float(
            np.mean(
                [obs_rep[on]["prior_variants"]["w_local_bma"]["t1xt2_rank_aware_tension_inflated"]["cov68_canon"] for on in bl_obs_names]
            )
        )
        hl_cov90 = float(
            np.mean(
                [obs_rep[on]["prior_variants"]["w_local_bma"]["t1xt2_rank_aware_tension_inflated"]["cov90_canon"] for on in bl_obs_names]
            )
        )
        hl_norm_pct = float(
            np.mean(
                [obs_rep[on]["prior_variants"]["w_local_bma"]["t1_norm_shape_decomp"]["sigma_norm_pct"] for on in bl_obs_names]
            )
        )
        hl_shape_pct = float(
            np.mean(
                [obs_rep[on]["prior_variants"]["w_local_bma"]["t1_norm_shape_decomp"]["median_rel_sd_shape_pct"] for on in bl_obs_names]
            )
        )
        hl_rate_ratio = float(np.mean([obs_rep[on]["rate_ratio"] for on in bl_obs_names]))
        hl_min_ptens = float(np.min([obs_rep[on]["dataset_tension"]["p_tension"] for on in bl_obs_names]))
        blind_report = {
            "experiment": blind_eval,
            "beamline": bl_beam,
            "rho_beamline": 0.0,
            "n_events": 4096,
            "n_signal": 1024,
            "headline_observables": list(bl_obs_names),
            "headline_summary": {
                "mean_exp_chi2_per_ndof": hl_exp,
                "mean_t1xt2_rank_aware_local_chi2_per_ndof": hl_ra_loc,
                "mean_t1xt2_rank_aware_local_cov68_canon": hl_cov68,
                "mean_t1xt2_rank_aware_local_cov90_canon": hl_cov90,
                "mean_t1_norm_pct": hl_norm_pct,
                "mean_t1_shape_pct": hl_shape_pct,
                "mean_rate_ratio": hl_rate_ratio,
                "min_p_tension": hl_min_ptens,
            },
            "observables": obs_rep,
        }

    return {
        "z_ema": z_ema,
        "theta_rate_ar40_ema": th_ar_ema,
        "theta_rate_c12_ema": th_c12_ema,
        "y_ema_joint": y_ema,
        "score_ema": sc_ema,
        "j_joint": j_syn,
        "a_t2": a_t2,
        "cov_alpha_t2": cov_alpha_t2,
        "r_t2": r_t2,
        "w_local_bma": w_local,
        "w_ske_18ch": w_ske,
        "history": history,
        "audit_bank": audit_bank,
        "tension": tension_res,
        "blind_report": blind_report,
        "blind_arrays": blind_arrays,
    }


__all__ = [
    "BEAMLINE_BNB",
    "BEAMLINE_MINERVA",
    "BEAMLINE_T2K",
    "BLIND_EVAL_TARGETS",
    "C12LogSplineRateShift",
    "CHANNEL_AR40",
    "CHANNEL_C12",
    "CH_COV_POLICIES",
    "DualNucleusDisjointP0AuditBank",
    "FIT_MODES",
    "KL_AUDIT_SEED_OFFSET_AR40",
    "KL_AUDIT_SEED_OFFSET_C12",
    "PerNucleusRateConfig",
    "RATE_SHIFT_MODES",
    "build_ch_experiment_block_specs",
    "build_cross_nucleus_joint_target",
    "compute_ar40_backprop_weights",
    "compute_ar40_joint_is_stats",
    "compute_c12_rate_delta_and_basis",
    "compute_ch_experiment_backprop_weights",
    "compute_ch_experiment_is_stats",
    "compute_cross_nucleus_bma_weights",
    "compute_cross_nucleus_tension_summary",
    "compute_joint_target_v25_ood_and_loo",
    "compute_nucleus_audit_metrics",
    "compute_t1_norm_shape_decomposition",
    "default_blind_eval_for_fit_mode",
    "evaluate_cross_nucleus_blind_ch_transfer_uq",
    "fitted_ch_experiments_for_fit_mode",
    "fixed_base_kl_stats",
    "is_step_kl",
    "load_stage1_ch_base_worlds",
    "run_synthetic_cross_nucleus_smoke_fit",
    "solve_cross_nucleus_xi_gn_step",
    "verify_cross_beamline_block_diagonality",
]
