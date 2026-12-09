"""Multi-Experiment & Multi-Channel Joint Rate+Shape Adaptation, Shared-Flux Woodbury, and Tension-Aware UQ.

Implements Track 2 mathematical primitives for combining complementary neutrino-scattering
datasets (e.g. MicroBooNE ``arXiv:2609.40237`` CC0pi-Np in ``10^{-38} cm^2/Ar`` + MicroBooNE
``arXiv:2402.19216`` CC-inclusive 0p/Np in ``10^{-36} cm^2/Ar [/GeV]``, plus arbitrary
additional independent-beamline channels such as T2K ``C12`` or MINERvA ``C12/Fe56/Pb208``):

  1. **Zero-Double-Counting Multi-Beamline Joint Covariance (``MultiExperimentRateShapeTarget``):**
     Groups experiments by ``beamline`` (shared flux nuisance ``nu_flux^{(b)}`` with correlation
     ``rho_b in [0, 1]`` within a beamline; strictly independent ``rho = 0`` across beamlines).
     Audits the exact generalized eigenvalues of ``(J_{flux,e} J_{flux,e}^T, C_e)`` in equilibrated
     ``C_e^{-1/2}``-whitened space and applies GL(d)-invariant spectral capping strictly below ``1.0``
     only where an opaque covariance (e.g. ``2402`` Wire-Cell) has slightly tighter flux amplitude
     than the reference beamline basis (leaving ``2609``'s explicit ``J_flux`` 100% untouched), so
     BOTH per-experiment non-flux remainders ``C_{rem,e}(rho) = C_e - rho J_{f,e} J_{f,e}^T`` AND
     the full joint covariance ``C_joint(rho)`` are guaranteed strictly SPD with exact diagonal
     preservation (zero flux double-counting).

  2. **Equilibrated Single-Pass Partitioned Woodbury Solver (``EquilibratedPartitionedWoodbury``):**
     Decomposes each ``C_{rem,e}(rho) = C_{base,e} + J_{det,e} J_{det,e}^T`` to machine precision
     (``< 1e-14``, using exact equilibrated spectral splitting for opaque matrices like ``2402`` so
     ``2402``'s ``kappa ~ 3.4e12`` off-diagonal correlations suffer ZERO truncation loss), profiles ONE
     shared ``nu_flux`` per beamline + orthogonal block-diagonal ``(J_{det,1}, ..., J_{det,E})`` using
     per-block equilibrated Cholesky solves (never mixing ``1e-38`` and ``1e-36`` scales in a single
     raw Cholesky), and achieves ``< 1e-12`` dense-solve closure on ``chi2``, ``theta_hat``,
     ``nu_flux_hat``, ``nu_det_hat``, and posterior covariance ``Sigma_theta``.

  3. **Exact Joint Kish MC Covariance (``compute_joint_kish_mc_cov``):**
     Captures exact non-zero cross-experiment MC statistical covariance when multiple experiments
     (e.g. ``2609`` CC0pi-Np and ``2402`` CC-inclusive) are evaluated on the SAME simulated
     unweighted BNB event batch, while setting cross-covariance to exact zero across independent
     simulated batches (e.g. separate ``C12`` channel draws).

  4. **Per-Experiment ``W_phys`` Dataset-Tension Diagnostic & Structural ``T1`` Inflation:**
     Computes the exact shared-flux-aware nested regularized goodness-of-fit tension
     ``Delta chi2_reg >= 0`` (exact Cochran ``chi2`` / Satterthwaite-Welch null p-value, strictly
     immune to disjoint nullspaces and shared BNB flux shifts), per-experiment ``W_phys``
     discrepancies, and multi-experiment BMA local-posterior overlap (Bhattacharyya / JSD / ESS).
     When significant tension triggers (``p_tension < p_threshold``), structurally inflates
     ``Sigma_T1`` along the sensitivity-projected inter-experiment dispersion directions + a
     GL(d)-invariant excess-tension floor, while remaining EXACT IDENTITY (zero inflation) under
     mutually consistent datasets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm as norm_dist

from nutmeg.uq.microboone_2402_19216 import (
    BLOCKS_1D,
    NON_REDUNDANT_1D_BLOCKS,
    SIGMA_1E38_TO_1E36,
    MicroBooNE240219216Evaluator,
)
from nutmeg.uq.microboone_2609_40237 import (
    EventEvaluationResult,
    MicroBooNE260940237Operator,
)
from nutmeg.uq.priors import (
    ExperimentTerm1Spec,
    LocalPriorPosteriorResult,
    MultiExperimentLocalPriorResult,
    StructuredPriorResult,
    compute_local_data_weighted_t1_cov,
    compute_multi_experiment_local_t1_cov,
)
from nutmeg.uq.rate_flux import (
    BNBSharedFluxBasis,
    _build_equilibrated_whitener,
    _cap_flux_jacobian_in_whitened_space,
    compute_same_beamline_transfer_cov,
)
from nutmeg.uq.woodbury import _extract_partition_eigenfactors


# ---------------------------------------------------------------------------
# Equilibrated SPD Linear Algebra Primitives (GL(d)-safe at kappa ~ 1e13)
# ---------------------------------------------------------------------------
def _equilibrated_cholesky_factor(c_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(sd, L_R)`` such that ``C = diag(sd) @ L_R @ L_R^T @ diag(sd)``."""
    c = 0.5 * (np.asarray(c_mat, dtype=np.float64) + np.asarray(c_mat, dtype=np.float64).T)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError(f"Expected square 2-D matrix, got shape {c.shape}")
    diag = np.diag(c)
    if np.any(diag <= 0.0):
        raise ValueError(f"Covariance matrix has non-positive diagonal entries: min={float(np.min(diag)):.3e}")
    sd = np.sqrt(diag)
    r = c / np.outer(sd, sd)
    r = 0.5 * (r + r.T)
    np.fill_diagonal(r, 1.0)
    lr = np.linalg.cholesky(r)
    return sd, lr


def _equilibrated_solve_with_factor(sd: np.ndarray, lr: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``C x = rhs`` using precomputed equilibrated Cholesky factor ``(sd, L_R)``."""
    b = np.asarray(rhs, dtype=np.float64)
    if b.ndim == 1:
        y = sla.solve_triangular(lr, b / sd, lower=True, check_finite=False)
        return sla.solve_triangular(lr, y, lower=True, trans="T", check_finite=False) / sd
    y = sla.solve_triangular(lr, b / sd[:, None], lower=True, check_finite=False)
    return sla.solve_triangular(lr, y, lower=True, trans="T", check_finite=False) / sd[:, None]


def _equilibrated_inv_with_factor(sd: np.ndarray, lr: np.ndarray) -> np.ndarray:
    """Invert ``C`` explicitly via equilibrated Cholesky factor ``(sd, L_R)``."""
    m = int(sd.size)
    lr_inv = sla.solve_triangular(lr, np.eye(m, dtype=np.float64), lower=True, check_finite=False)
    r_inv = lr_inv.T @ lr_inv
    c_inv = r_inv / np.outer(sd, sd)
    return 0.5 * (c_inv + c_inv.T)


def _equilibrated_solve(c_mat: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    sd, lr = _equilibrated_cholesky_factor(c_mat)
    return _equilibrated_solve_with_factor(sd, lr, rhs)


def _equilibrated_inv(c_mat: np.ndarray) -> np.ndarray:
    sd, lr = _equilibrated_cholesky_factor(c_mat)
    return _equilibrated_inv_with_factor(sd, lr)


def _exact_spectral_det_split(
    c_rem: np.ndarray,
    *,
    det_split_frac: float = 0.80,
    kaiser_thresh: float = 1.0,
    max_det_rank: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Exact equilibrated spectral decomposition ``C_rem == C_base + J_det J_det^T`` (< 1e-14).

    Moves fraction ``det_split_frac in (0, 1)`` of the leading correlated systematic modes
    (equilibrated correlation eigenvalues ``> kaiser_thresh``) into orthogonal detector factors
    ``J_det`` while preserving the EXACT matrix remainder in strictly SPD ``C_base``.
    Zero off-diagonal truncation loss even when ``cond(C_rem) ~ 1e12``.
    """
    cr = 0.5 * (np.asarray(c_rem, dtype=np.float64) + np.asarray(c_rem, dtype=np.float64).T)
    m = int(cr.shape[0])
    frac = float(det_split_frac)
    if not (0.0 <= frac < 1.0):
        raise ValueError(f"det_split_frac must lie in [0, 1), got {det_split_frac!r}")
    if frac == 0.0 or (max_det_rank is not None and int(max_det_rank) <= 0):
        return cr.copy(), np.zeros((m, 0), dtype=np.float64), {"method": "none", "n_det": 0, "split_rel_err": 0.0}

    sd = np.sqrt(np.maximum(np.diag(cr), 1e-300))
    r_mat = cr / np.outer(sd, sd)
    r_mat = 0.5 * (r_mat + r_mat.T)
    np.fill_diagonal(r_mat, 1.0)
    ev, vec = np.linalg.eigh(r_mat)
    if float(ev[0]) <= 0.0:
        raise ValueError(f"Non-SPD residual covariance in _exact_spectral_det_split: min corr eig={float(ev[0]):.3e}")

    order = np.argsort(ev)[::-1]
    ev_desc = ev[order]
    vec_desc = vec[:, order]

    k_kaiser = int(np.sum(ev_desc > float(kaiser_thresh)))
    if k_kaiser == 0 and m > 1:
        k_kaiser = 1
    if max_det_rank is not None:
        k_det = min(k_kaiser, int(max_det_rank))
    else:
        k_det = k_kaiser

    if k_det <= 0:
        return cr.copy(), np.zeros((m, 0), dtype=np.float64), {"method": "spectral_exact", "n_det": 0, "split_rel_err": 0.0}

    lam_det = frac * ev_desc[:k_det]
    lam_base = ev_desc.copy()
    lam_base[:k_det] = (1.0 - frac) * ev_desc[:k_det]

    u_det = vec_desc[:, :k_det].copy()
    for col in range(k_det):
        v = u_det[:, col]
        idx_max = int(np.argmax(np.abs(v)))
        if v[idx_max] < 0.0:
            u_det[:, col] = -v

    j_det = (sd[:, None] * u_det) * np.sqrt(lam_det)[None, :]
    c_base = (sd[:, None] * ((vec_desc * lam_base[None, :]) @ vec_desc.T)) * sd[None, :]
    c_base = 0.5 * (c_base + c_base.T)

    recon = c_base + j_det @ j_det.T
    rel_err = float(np.linalg.norm(recon - cr, ord="fro") / max(float(np.linalg.norm(cr, ord="fro")), 1e-30))
    return c_base, j_det, {
        "method": "spectral_exact",
        "n_det": int(k_det),
        "det_split_frac": frac,
        "split_rel_err": rel_err,
        "min_corr_eig_base": float(np.min(lam_base)),
    }


def _extract_explicit_det_split(
    c_rem: np.ndarray,
    *,
    j_det: Optional[np.ndarray] = None,
    c_det_other: Optional[np.ndarray] = None,
    det_var_frac: float = 0.9995,
    max_det_rank: Optional[int] = None,
    max_det_eig_frac: float = 0.985,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Split explicit detector factors ``J_det`` from ``C_rem`` with exact ``C_base + J_det J_det^T == C_rem``."""
    cr = 0.5 * (np.asarray(c_rem, dtype=np.float64) + np.asarray(c_rem, dtype=np.float64).T)
    m = int(cr.shape[0])
    if j_det is not None:
        jd_raw = np.asarray(j_det, dtype=np.float64)
        if jd_raw.ndim == 1:
            jd_raw = jd_raw[:, None]
        if jd_raw.shape[0] != m:
            raise ValueError(f"j_det rows ({jd_raw.shape[0]}) != c_rem dim ({m})")
        if max_det_rank is not None and jd_raw.shape[1] > int(max_det_rank):
            jd_raw = jd_raw[:, : int(max_det_rank)]
    elif c_det_other is not None:
        jd_raw, _ = _extract_partition_eigenfactors(
            c_det_other,
            var_frac=float(det_var_frac),
            max_rank=max_det_rank,
            shape_projector=None,
        )
    else:
        return cr.copy(), np.zeros((m, 0), dtype=np.float64), {"method": "none", "n_det": 0, "split_rel_err": 0.0}

    if jd_raw.shape[1] == 0:
        return cr.copy(), jd_raw, {"method": "explicit_empty", "n_det": 0, "split_rel_err": 0.0}

    wv_rem, _, _, _ = _build_equilibrated_whitener(cr)
    jd_cap, _, raw_max, cap_max = _cap_flux_jacobian_in_whitened_space(
        jd_raw, wv_rem, float(max_det_eig_frac)
    )
    c_base = 0.5 * ((cr - jd_cap @ jd_cap.T) + (cr - jd_cap @ jd_cap.T).T)
    recon = c_base + jd_cap @ jd_cap.T
    rel_err = float(np.linalg.norm(recon - cr, ord="fro") / max(float(np.linalg.norm(cr, ord="fro")), 1e-30))
    return c_base, jd_cap, {
        "method": "explicit_exact",
        "n_det": int(jd_cap.shape[1]),
        "raw_max_det_eig": float(raw_max),
        "cap_max_det_eig": float(cap_max),
        "cap_applied": bool(raw_max > float(max_det_eig_frac)),
        "split_rel_err": rel_err,
    }


# ---------------------------------------------------------------------------
# Dataclasses: Experiment Spec, Audits, Equilibrated Partitioned Woodbury
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentBlockSpec:
    """Specification of a single experiment block inside a multi-experiment joint target."""

    name: str
    beamline: str
    y_data: np.ndarray
    c_tot: np.ndarray
    j_flux: Optional[np.ndarray] = None
    channel: str = "nu14_Ar40"
    c_stat: Optional[np.ndarray] = None
    c_flux_pot: Optional[np.ndarray] = None
    c_det_other: Optional[np.ndarray] = None
    j_det: Optional[np.ndarray] = None
    w_phys: Optional[np.ndarray] = None
    unit_scale_to_1e38: float = 1.0
    max_flux_eig_frac: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def ndof(self) -> int:
        return int(np.asarray(self.y_data).reshape(-1).size)


@dataclass(frozen=True)
class ExperimentFluxAudit:
    """Generalized-eigenvalue and SPD audit for one experiment block."""

    name: str
    beamline: str
    channel: str
    ndof: int
    n_flux: int
    n_det: int
    rho_beamline: float
    raw_gen_eigvals: np.ndarray
    raw_max_gen_eig: float
    capped_gen_eigvals: np.ndarray
    capped_max_gen_eig: float
    cap_threshold: float
    cap_applied: bool
    would_be_spd_uncapped: bool
    min_eig_c_tot: float
    cond_c_tot: float
    min_eig_c_rem: float
    min_eig_c_rem_whitened: float
    min_eig_c_base: float
    cond_c_base: float
    det_split_method: str
    det_split_rel_err: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "beamline": self.beamline,
            "channel": self.channel,
            "ndof": int(self.ndof),
            "n_flux": int(self.n_flux),
            "n_det": int(self.n_det),
            "rho_beamline": float(self.rho_beamline),
            "raw_gen_eigvals": [float(x) for x in self.raw_gen_eigvals],
            "raw_max_gen_eig": float(self.raw_max_gen_eig),
            "capped_gen_eigvals": [float(x) for x in self.capped_gen_eigvals],
            "capped_max_gen_eig": float(self.capped_max_gen_eig),
            "cap_threshold": float(self.cap_threshold),
            "cap_applied": bool(self.cap_applied),
            "would_be_spd_uncapped": bool(self.would_be_spd_uncapped),
            "min_eig_c_tot": float(self.min_eig_c_tot),
            "cond_c_tot": float(self.cond_c_tot),
            "min_eig_c_rem": float(self.min_eig_c_rem),
            "min_eig_c_rem_whitened": float(self.min_eig_c_rem_whitened),
            "min_eig_c_base": float(self.min_eig_c_base),
            "cond_c_base": float(self.cond_c_base),
            "det_split_method": str(self.det_split_method),
            "det_split_rel_err": float(self.det_split_rel_err),
        }


@dataclass(frozen=True)
class EquilibratedPartitionedWoodbury:
    """Block-equilibrated partitioned Woodbury solver for multi-experiment joint covariances.

    Models ``C_joint = blockdiag(C_{base,1}, ..., C_{base,E}) + J_aug @ J_aug^T`` where
    ``J_aug = [J_flux_joint (shared per beamline), blockdiag(J_{det,1}, ..., J_{det,E})]``,
    inverting each ``C_{base,e}`` in its own equilibrated correlation frame so disparate physical
    units (``1e-38`` vs ``1e-36``) and ill-conditioned blocks (``kappa ~ 3.4e12``) preserve
    ``~1e-14`` accuracy against the dense joint ``(theta, nu_flux, nu_det)`` solve.
    """

    exp_names: Tuple[str, ...]
    exp_slices: Dict[str, slice]
    beamlines: Tuple[str, ...]
    flux_slices_by_beamline: Dict[str, slice]
    det_slices_by_exp: Dict[str, slice]
    c_base_blocks: Tuple[np.ndarray, ...]
    base_sd_blocks: Tuple[np.ndarray, ...]
    base_lr_blocks: Tuple[np.ndarray, ...]
    c_base_inv_blocks: Tuple[np.ndarray, ...]
    j_flux_joint: np.ndarray        # (M_tot, P_flux)
    j_det_joint: np.ndarray         # (M_tot, P_det)
    j_aug: np.ndarray               # (M_tot, P_flux + P_det)
    c_inv_j: np.ndarray             # (M_tot, P_tot) = C_base^{-1} @ J_aug
    k_nu: np.ndarray                # (P_tot, P_tot) = I + J_aug^T C_base^{-1} J_aug
    l_nu: np.ndarray                # (P_tot, P_tot) lower Cholesky of k_nu
    k_nu_inv: np.ndarray            # (P_tot, P_tot)
    nu_op: np.ndarray               # (P_tot, M_tot) = K_nu^{-1} J_aug^T C_base^{-1}
    nu_op_flux: np.ndarray          # (P_flux, M_tot)
    nu_op_det: np.ndarray           # (P_det, M_tot)
    w_wood: np.ndarray              # (M_tot, M_tot) exact profiled precision C_joint^{-1}
    c_joint: np.ndarray             # (M_tot, M_tot) exact reconstructed joint covariance
    n_flux: int
    n_det: int
    cond_k_nu: float
    equil_inv_rel_err: float

    @property
    def ndof(self) -> int:
        return int(self.c_joint.shape[0])

    @property
    def n_nuisance(self) -> int:
        return int(self.n_flux + self.n_det)

    def apply_c_base_inv(self, v: np.ndarray) -> np.ndarray:
        """Apply exact block-equilibrated ``C_base^{-1} @ v`` for 1-D ``(M,)`` or 2-D ``(M, K)``."""
        arr = np.asarray(v, dtype=np.float64)
        parts = []
        for name, sd, lr in zip(self.exp_names, self.base_sd_blocks, self.base_lr_blocks):
            sl = self.exp_slices[name]
            parts.append(_equilibrated_solve_with_factor(sd, lr, arr[sl]))
        return np.concatenate(parts, axis=0)

    def apply_w_wood(self, v: np.ndarray) -> np.ndarray:
        """Apply exact partitioned Woodbury precision ``W_wood @ v`` without explicit cancellation loss."""
        arr = np.asarray(v, dtype=np.float64)
        c_inv_v = self.apply_c_base_inv(arr)
        if self.n_nuisance == 0:
            return c_inv_v
        jt_cinv_v = self.j_aug.T @ c_inv_v
        z = sla.cho_solve((self.l_nu, True), jt_cinv_v, check_finite=False)
        return c_inv_v - self.c_inv_j @ z

    def profiled_chi2(self, residual: np.ndarray) -> Any:
        """Compute exact profiled quadratic form ``r^T W_wood r`` for ``(M,)`` or ``(..., M)``."""
        r = np.asarray(residual, dtype=np.float64)
        if r.ndim == 1:
            return float(r @ self.apply_w_wood(r))
        orig_shape = r.shape[:-1]
        r_2d = r.reshape(-1, self.ndof)  # (B, M)
        w_r = self.apply_w_wood(r_2d.T).T  # (B, M)
        return np.einsum("bi,bi->b", r_2d, w_r).reshape(orig_shape)

    def profile_nu(
        self,
        residual: np.ndarray,
        *,
        residual_convention: str = "data_minus_model",
    ) -> np.ndarray:
        """Recover optimal joint nuisance vector ``[nu_flux, nu_det]`` for ``r = Data - Model``."""
        conv = residual_convention.strip().lower()
        if conv not in ("data_minus_model", "model_minus_data"):
            raise ValueError(
                f"Unsupported residual_convention={residual_convention!r}; "
                "expected 'data_minus_model' or 'model_minus_data'"
            )
        r = np.asarray(residual, dtype=np.float64)
        if self.n_nuisance == 0:
            return np.zeros(r.shape[:-1] + (0,), dtype=np.float64)
        if r.ndim == 1:
            c_inv_r = self.apply_c_base_inv(r)
            nu = sla.cho_solve((self.l_nu, True), self.j_aug.T @ c_inv_r, check_finite=False)
        else:
            orig_shape = r.shape[:-1]
            r_2d = r.reshape(-1, self.ndof)
            c_inv_r = self.apply_c_base_inv(r_2d.T)  # (M, B)
            nu = sla.cho_solve((self.l_nu, True), self.j_aug.T @ c_inv_r, check_finite=False).T
            nu = nu.reshape(orig_shape + (self.n_nuisance,))
        return -nu if conv == "model_minus_data" else nu

    def profile_nu_blocks(
        self,
        residual: np.ndarray,
        *,
        residual_convention: str = "data_minus_model",
    ) -> Dict[str, Any]:
        """Recover optimal nuisances split into ``nu_flux``, ``nu_det``, per-beamline, and per-experiment."""
        nu_all = self.profile_nu(residual, residual_convention=residual_convention)
        nu_flux = nu_all[..., : self.n_flux]
        nu_det = nu_all[..., self.n_flux :]
        nu_flux_by_bl = {
            bl: nu_flux[..., sl] for bl, sl in self.flux_slices_by_beamline.items()
        }
        nu_det_by_exp = {
            name: nu_det[..., sl] for name, sl in self.det_slices_by_exp.items()
        }
        return {
            "nu_all": nu_all,
            "nu_flux": nu_flux,
            "nu_det": nu_det,
            "nu_flux_by_beamline": nu_flux_by_bl,
            "nu_det_by_exp": nu_det_by_exp,
        }

    def solve_linear_theta(
        self,
        j_theta: np.ndarray,
        r_0: np.ndarray,
        p_theta: np.ndarray,
        *,
        residual_convention: str = "data_minus_model",
    ) -> Dict[str, Any]:
        """Solve exact joint ``(theta, nu_flux, nu_det)`` linear system in two-step Woodbury form.

        Minimizes:
            0.5 ||r_0 - J_theta theta - J_flux nu_flux - J_det nu_det||_{C_base^{-1}}^2
            + 0.5 theta^T P_theta theta + 0.5 ||nu_flux||^2 + 0.5 ||nu_det||^2
        for ``r_0 = Data - Model(theta_0)`` (when ``residual_convention='data_minus_model'``).
        """
        conv = residual_convention.strip().lower()
        if conv not in ("data_minus_model", "model_minus_data"):
            raise ValueError(f"Unsupported residual_convention={residual_convention!r}")
        r = np.asarray(r_0, dtype=np.float64).reshape(-1)
        if conv == "model_minus_data":
            r = -r
        jt = np.asarray(j_theta, dtype=np.float64)
        pt = 0.5 * (np.asarray(p_theta, dtype=np.float64) + np.asarray(p_theta, dtype=np.float64).T)
        if jt.ndim != 2 or jt.shape[0] != self.ndof:
            raise ValueError(f"j_theta shape {jt.shape} incompatible with ndof={self.ndof}")
        d_th = int(jt.shape[1])
        if pt.shape != (d_th, d_th):
            raise ValueError(f"p_theta shape {pt.shape} incompatible with ({d_th}, {d_th})")

        w_jt = self.apply_w_wood(jt)
        w_r = self.apply_w_wood(r)
        h_th = 0.5 * ((jt.T @ w_jt + pt) + (jt.T @ w_jt + pt).T)
        l_th = sla.cholesky(h_th, lower=True, check_finite=False)
        theta_hat = sla.cho_solve((l_th, True), jt.T @ w_r, check_finite=False)
        cov_theta = sla.cho_solve((l_th, True), np.eye(d_th, dtype=np.float64), check_finite=False)
        cov_theta = 0.5 * (cov_theta + cov_theta.T)

        r_post = r - jt @ theta_hat
        nu_blocks = self.profile_nu_blocks(r_post, residual_convention="data_minus_model")
        chi2_post = float(self.profiled_chi2(r_post))
        obj_post = float(chi2_post + theta_hat @ (pt @ theta_hat))

        if self.n_nuisance > 0:
            b_nu = sla.cho_solve((self.l_nu, True), self.j_aug.T @ self.apply_c_base_inv(jt), check_finite=False)
            cov_nu = self.k_nu_inv + b_nu @ cov_theta @ b_nu.T
            cov_nu = 0.5 * (cov_nu + cov_nu.T)
            cov_theta_nu = -(cov_theta @ b_nu.T)
        else:
            cov_nu = np.zeros((0, 0), dtype=np.float64)
            cov_theta_nu = np.zeros((d_th, 0), dtype=np.float64)

        return {
            "theta_hat": theta_hat,
            "cov_theta": cov_theta,
            "h_theta": h_th,
            "nu_all_hat": nu_blocks["nu_all"],
            "nu_flux_hat": nu_blocks["nu_flux"],
            "nu_det_hat": nu_blocks["nu_det"],
            "nu_flux_by_beamline": nu_blocks["nu_flux_by_beamline"],
            "nu_det_by_exp": nu_blocks["nu_det_by_exp"],
            "cov_nu": cov_nu,
            "cov_theta_nu": cov_theta_nu,
            "r_post": r_post,
            "chi2_post": chi2_post,
            "obj_post": obj_post,
        }

    def verify_dense_closure(
        self,
        *,
        rng_seed: int = 20261203,
        d_theta: int = 8,
    ) -> Dict[str, float]:
        """Self-verify ``< 1e-12`` parity against the dense joint ``(theta, nu_flux, nu_det)`` solve."""
        rng = np.random.default_rng(int(rng_seed))
        sd_diag = np.sqrt(np.maximum(np.diag(self.c_joint), 1e-30))
        r_0 = sd_diag * rng.standard_normal(self.ndof)
        j_theta = sd_diag[:, None] * (0.25 * rng.standard_normal((self.ndof, int(d_theta))))
        a_pr = rng.standard_normal((int(d_theta), int(d_theta))) * 0.5
        p_theta = a_pr @ a_pr.T + 2.0 * np.eye(int(d_theta), dtype=np.float64)

        wb_sol = self.solve_linear_theta(j_theta, r_0, p_theta)

        # Dense joint solve in [theta, nu_flux, nu_det] using the exact same block-equilibrated C_base^{-1}
        j_all = np.hstack([j_theta, self.j_aug]) if self.n_nuisance > 0 else j_theta
        c_inv_j_all = self.apply_c_base_inv(j_all)
        c_inv_r = self.apply_c_base_inv(r_0)
        p_all = np.eye(int(d_theta) + self.n_nuisance, dtype=np.float64)
        p_all[: int(d_theta), : int(d_theta)] = p_theta
        h_dense = 0.5 * ((j_all.T @ c_inv_j_all + p_all) + (j_all.T @ c_inv_j_all + p_all).T)
        l_d = sla.cholesky(h_dense, lower=True, check_finite=False)
        sol_dense = sla.cho_solve((l_d, True), j_all.T @ c_inv_r, check_finite=False)
        cov_dense = sla.cho_solve((l_d, True), np.eye(h_dense.shape[0], dtype=np.float64), check_finite=False)

        th_d = sol_dense[: int(d_theta)]
        nu_f_d = sol_dense[int(d_theta) : int(d_theta) + self.n_flux]
        nu_d_d = sol_dense[int(d_theta) + self.n_flux :]
        res_d = r_0 - j_all @ sol_dense
        chi2_dense = float(res_d @ self.apply_c_base_inv(res_d) + sol_dense[int(d_theta) :] @ sol_dense[int(d_theta) :])
        obj_dense = float(chi2_dense + th_d @ (p_theta @ th_d))

        # Direct equilibrated C_joint^{-1} quadratic form on r_post
        chi2_direct = float(wb_sol["r_post"] @ _equilibrated_solve(self.c_joint, wb_sol["r_post"]))

        def _rel(a: np.ndarray, b: np.ndarray) -> float:
            if a.size == 0:
                return 0.0
            return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))

        return {
            "theta_rel_err": _rel(wb_sol["theta_hat"], th_d),
            "nu_flux_rel_err": _rel(wb_sol["nu_flux_hat"], nu_f_d),
            "nu_det_rel_err": _rel(wb_sol["nu_det_hat"], nu_d_d),
            "cov_theta_rel_err": _rel(wb_sol["cov_theta"], cov_dense[: int(d_theta), : int(d_theta)]),
            "cov_nu_rel_err": _rel(wb_sol["cov_nu"], cov_dense[int(d_theta) :, int(d_theta) :]),
            "chi2_wood_vs_dense_rel_err": abs(wb_sol["chi2_post"] - chi2_dense) / max(abs(chi2_dense), 1e-30),
            "chi2_wood_vs_direct_rel_err": abs(wb_sol["chi2_post"] - chi2_direct) / max(abs(chi2_direct), 1e-30),
            "obj_rel_err": abs(wb_sol["obj_post"] - obj_dense) / max(abs(obj_dense), 1e-30),
        }


# ---------------------------------------------------------------------------
# Multi-Experiment Beamline-Grouped Joint Rate+Shape Target
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MultiExperimentRateShapeTarget:
    """Beamline-grouped multi-experiment rate+shape target with zero-double-counting shared flux."""

    experiments: Tuple[ExperimentBlockSpec, ...]
    experiment_names: Tuple[str, ...]
    experiment_slices: Dict[str, slice]
    beamlines: Tuple[str, ...]
    beamline_experiments: Dict[str, Tuple[str, ...]]
    beamline_rho: Dict[str, float]
    y_data: np.ndarray
    c_joint: np.ndarray
    w_joint: np.ndarray
    c_tot_by_exp: Dict[str, np.ndarray]
    w_exp_by_exp: Dict[str, np.ndarray]
    j_flux_capped_by_exp: Dict[str, np.ndarray]
    c_rem_by_exp: Dict[str, np.ndarray]
    woodbury: EquilibratedPartitionedWoodbury
    per_exp_audits: Dict[str, ExperimentFluxAudit]
    joint_psd_audit: Dict[str, Any]
    w_phys_by_exp: Dict[str, np.ndarray]
    w_phys_joint: np.ndarray

    @property
    def ndof(self) -> int:
        return int(self.y_data.size)

    @property
    def n_experiments(self) -> int:
        return len(self.experiments)

    @classmethod
    def from_experiments(
        cls,
        experiments: Sequence[ExperimentBlockSpec],
        *,
        flux_corr_rho: float = 1.0,
        beamline_rho: Optional[Mapping[str, float]] = None,
        max_flux_eig_frac: float = 0.95,
        opaque_max_flux_eig_frac: float = 0.85,
        det_split_frac: float = 0.80,
        det_var_frac: float = 0.9995,
        max_det_rank: Optional[int] = None,
    ) -> "MultiExperimentRateShapeTarget":
        """Construct a strictly SPD multi-experiment joint target with partitioned Woodbury profile.

        Parameters
        ----------
        experiments              : Sequence of ``ExperimentBlockSpec`` (arbitrary beamlines & channels).
        flux_corr_rho            : Default shared-flux correlation ``rho in [0, 1]`` within each beamline
                                   (``1.0`` = exact shared beamline flux, ``0.0`` = independent stacking).
        beamline_rho             : Optional per-beamline override mapping ``{beamline: rho_b}``.
        max_flux_eig_frac        : Strict whitened generalized-eigenvalue ceiling ``< 1.0`` for experiments
                                   with explicit ``c_flux_pot`` (default ``0.95`` leaves ``2609`` untouched).
        opaque_max_flux_eig_frac : Strict whitened generalized-eigenvalue ceiling ``< 1.0`` for opaque
                                   releases without separate ``c_flux_pot`` (default ``0.85`` for ``2402``).
        det_split_frac           : Fraction of leading correlated non-flux eigenvalues moved into orthogonal
                                   ``J_det`` for opaque releases (exact ``C_base + J_det J_det^T == C_rem``).
        """
        if not experiments:
            raise ValueError("experiments must be non-empty")
        exps = tuple(experiments)
        names = tuple(e.name for e in exps)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate experiment names: {names}")

        rho_default = float(flux_corr_rho)
        if not (0.0 <= rho_default <= 1.0):
            raise ValueError(f"flux_corr_rho must lie in [0, 1], got {flux_corr_rho!r}")
        if not (0.0 < float(max_flux_eig_frac) < 1.0):
            raise ValueError(f"max_flux_eig_frac must lie strictly in (0, 1), got {max_flux_eig_frac!r}")
        if not (0.0 < float(opaque_max_flux_eig_frac) < 1.0):
            raise ValueError(f"opaque_max_flux_eig_frac must lie strictly in (0, 1), got {opaque_max_flux_eig_frac!r}")

        # Group experiments by beamline (preserving first-seen order)
        beamlines_list: List[str] = []
        bl_to_exps: Dict[str, List[ExperimentBlockSpec]] = {}
        for e in exps:
            if e.beamline not in bl_to_exps:
                beamlines_list.append(e.beamline)
                bl_to_exps[e.beamline] = []
            bl_to_exps[e.beamline].append(e)
        beamlines = tuple(beamlines_list)

        resolved_bl_rho: Dict[str, float] = {}
        bl_n_flux: Dict[str, int] = {}
        for bl in beamlines:
            r_val = float(beamline_rho[bl]) if (beamline_rho is not None and bl in beamline_rho) else rho_default
            if not (0.0 <= r_val <= 1.0):
                raise ValueError(f"beamline_rho[{bl!r}] must lie in [0, 1], got {r_val!r}")
            resolved_bl_rho[bl] = r_val
            flux_dims = []
            for e in bl_to_exps[bl]:
                if e.j_flux is not None:
                    jf = np.asarray(e.j_flux, dtype=np.float64)
                    if jf.ndim == 1:
                        jf = jf[:, None]
                    if jf.shape[1] > 0:
                        flux_dims.append(int(jf.shape[1]))
            if flux_dims:
                if len(set(flux_dims)) != 1:
                    raise ValueError(
                        f"Experiments on beamline {bl!r} have mismatched j_flux column counts: {flux_dims}"
                    )
                bl_n_flux[bl] = flux_dims[0]
            else:
                bl_n_flux[bl] = 0

        # Per-experiment validation, generalized-eigenvalue audit, flux capping, and exact detector split
        exp_slices: Dict[str, slice] = {}
        y_parts: List[np.ndarray] = []
        c_tot_by_exp: Dict[str, np.ndarray] = {}
        w_exp_by_exp: Dict[str, np.ndarray] = {}
        j_flux_cap_by_exp: Dict[str, np.ndarray] = {}
        jfw_cap_by_exp: Dict[str, np.ndarray] = {}
        c_rem_by_exp: Dict[str, np.ndarray] = {}
        c_base_blocks: List[np.ndarray] = []
        base_sd_blocks: List[np.ndarray] = []
        base_lr_blocks: List[np.ndarray] = []
        c_base_inv_blocks: List[np.ndarray] = []
        j_det_by_exp: Dict[str, np.ndarray] = {}
        audits: Dict[str, ExperimentFluxAudit] = {}
        w_phys_by_exp: Dict[str, np.ndarray] = {}

        offset = 0
        for e in exps:
            y_e = np.asarray(e.y_data, dtype=np.float64).reshape(-1)
            m_e = int(y_e.size)
            c_e = 0.5 * (np.asarray(e.c_tot, dtype=np.float64) + np.asarray(e.c_tot, dtype=np.float64).T)
            if c_e.shape != (m_e, m_e):
                raise ValueError(f"Experiment {e.name!r}: c_tot shape {c_e.shape} != ({m_e}, {m_e})")
            ev_ctot = np.linalg.eigvalsh(c_e)
            if float(ev_ctot[0]) <= 0.0:
                raise ValueError(
                    f"Experiment {e.name!r}: c_tot is not strictly SPD (min_eig={float(ev_ctot[0]):.3e})"
                )

            exp_slices[e.name] = slice(offset, offset + m_e)
            offset += m_e
            y_parts.append(y_e)
            c_tot_by_exp[e.name] = c_e
            w_exp_by_exp[e.name] = _equilibrated_inv(c_e)

            wv_e, _, _, _ = _build_equilibrated_whitener(c_e)
            r_b = bl_n_flux[e.beamline]
            rho_b = resolved_bl_rho[e.beamline]
            if e.max_flux_eig_frac is not None:
                cap_thr = float(e.max_flux_eig_frac)
            elif e.c_flux_pot is not None:
                cap_thr = float(max_flux_eig_frac)
            else:
                cap_thr = float(opaque_max_flux_eig_frac)
            if not (0.0 < cap_thr < 1.0):
                raise ValueError(f"Experiment {e.name!r}: cap_thr must lie in (0, 1), got {cap_thr!r}")

            if e.j_flux is not None and r_b > 0:
                jf_raw = np.asarray(e.j_flux, dtype=np.float64)
                if jf_raw.ndim == 1:
                    jf_raw = jf_raw[:, None]
                if jf_raw.shape != (m_e, r_b):
                    raise ValueError(
                        f"Experiment {e.name!r}: j_flux shape {jf_raw.shape} != ({m_e}, {r_b})"
                    )
                jfw_raw = wv_e(jf_raw)
                g_raw = 0.5 * (jfw_raw.T @ jfw_raw + (jfw_raw.T @ jfw_raw).T)
                raw_gen_eigs = np.sort(np.maximum(np.linalg.eigvalsh(g_raw), 0.0))[::-1]
                jf_cap, jfw_cap, raw_max, cap_max = _cap_flux_jacobian_in_whitened_space(
                    jf_raw, wv_e, cap_thr
                )
                g_cap = 0.5 * (jfw_cap.T @ jfw_cap + (jfw_cap.T @ jfw_cap).T)
                cap_gen_eigs = np.sort(np.maximum(np.linalg.eigvalsh(g_cap), 0.0))[::-1]
            else:
                jf_cap = np.zeros((m_e, r_b), dtype=np.float64)
                jfw_cap = np.zeros((m_e, r_b), dtype=np.float64)
                raw_gen_eigs = np.zeros(r_b, dtype=np.float64)
                cap_gen_eigs = np.zeros(r_b, dtype=np.float64)
                raw_max = 0.0
                cap_max = 0.0

            j_flux_cap_by_exp[e.name] = jf_cap
            jfw_cap_by_exp[e.name] = jfw_cap

            # Exact residual non-flux covariance C_rem(rho) = C_e - rho_b * J_f_cap J_f_cap^T (strictly SPD!)
            c_rem = 0.5 * (
                (c_e - rho_b * (jf_cap @ jf_cap.T)) + (c_e - rho_b * (jf_cap @ jf_cap.T)).T
            )
            ev_crem = np.linalg.eigvalsh(c_rem)
            min_eig_crem_w = 1.0 - rho_b * float(cap_max)
            if float(ev_crem[0]) <= 0.0 or min_eig_crem_w <= 0.0:
                raise RuntimeError(
                    f"Experiment {e.name!r}: C_rem(rho={rho_b}) lost SPD "
                    f"(min_eig_raw={float(ev_crem[0]):.3e}, min_eig_w={min_eig_crem_w:.6f})"
                )
            c_rem_by_exp[e.name] = c_rem

            # Exact detector nuisance split C_rem == C_base + J_det J_det^T
            if e.j_det is not None or e.c_det_other is not None:
                c_base_e, j_det_e, det_info = _extract_explicit_det_split(
                    c_rem,
                    j_det=e.j_det,
                    c_det_other=e.c_det_other,
                    det_var_frac=det_var_frac,
                    max_det_rank=max_det_rank,
                )
            else:
                c_base_e, j_det_e, det_info = _exact_spectral_det_split(
                    c_rem,
                    det_split_frac=det_split_frac,
                    max_det_rank=max_det_rank,
                )

            ev_cbase = np.linalg.eigvalsh(c_base_e)
            if float(ev_cbase[0]) <= 0.0:
                raise RuntimeError(
                    f"Experiment {e.name!r}: C_base lost SPD (min_eig={float(ev_cbase[0]):.3e})"
                )
            sd_b, lr_b = _equilibrated_cholesky_factor(c_base_e)
            c_base_inv_e = _equilibrated_inv_with_factor(sd_b, lr_b)

            c_base_blocks.append(c_base_e)
            base_sd_blocks.append(sd_b)
            base_lr_blocks.append(lr_b)
            c_base_inv_blocks.append(c_base_inv_e)
            j_det_by_exp[e.name] = j_det_e

            if e.w_phys is not None:
                wp_e = 0.5 * (np.asarray(e.w_phys, dtype=np.float64) + np.asarray(e.w_phys, dtype=np.float64).T)
                if wp_e.shape != (m_e, m_e):
                    raise ValueError(f"Experiment {e.name!r}: w_phys shape {wp_e.shape} != ({m_e}, {m_e})")
            else:
                # Default fallback pure-physics metric scaled to diag(c_e)^{-1} if caller omitted w_phys
                wp_e = np.diag(1.0 / np.maximum(np.diag(c_e), 1e-30))
            w_phys_by_exp[e.name] = wp_e

            audits[e.name] = ExperimentFluxAudit(
                name=e.name,
                beamline=e.beamline,
                channel=e.channel,
                ndof=m_e,
                n_flux=int(r_b),
                n_det=int(j_det_e.shape[1]),
                rho_beamline=float(rho_b),
                raw_gen_eigvals=raw_gen_eigs,
                raw_max_gen_eig=float(raw_max),
                capped_gen_eigvals=cap_gen_eigs,
                capped_max_gen_eig=float(cap_max),
                cap_threshold=float(cap_thr),
                cap_applied=bool(raw_max > cap_thr),
                would_be_spd_uncapped=bool(raw_max < 1.0),
                min_eig_c_tot=float(ev_ctot[0]),
                cond_c_tot=float(ev_ctot[-1] / max(float(ev_ctot[0]), 1e-300)),
                min_eig_c_rem=float(ev_crem[0]),
                min_eig_c_rem_whitened=float(min_eig_crem_w),
                min_eig_c_base=float(ev_cbase[0]),
                cond_c_base=float(ev_cbase[-1] / max(float(ev_cbase[0]), 1e-300)),
                det_split_method=str(det_info["method"]),
                det_split_rel_err=float(det_info["split_rel_err"]),
            )

        m_tot = offset
        y_data_joint = np.concatenate(y_parts, axis=0)

        # Build shared flux Jacobian across beamlines (only beamlines with rho_b > 0 and r_b > 0)
        flux_slices_by_bl: Dict[str, slice] = {}
        j_flux_cols: List[np.ndarray] = []
        f_off = 0
        for bl in beamlines:
            r_b = bl_n_flux[bl]
            rho_b = resolved_bl_rho[bl]
            if r_b <= 0 or rho_b <= 0.0:
                flux_slices_by_bl[bl] = slice(f_off, f_off)
                continue
            col_blk = np.zeros((m_tot, r_b), dtype=np.float64)
            s_rho = math.sqrt(rho_b)
            for e in bl_to_exps[bl]:
                col_blk[exp_slices[e.name], :] = s_rho * j_flux_cap_by_exp[e.name]
            j_flux_cols.append(col_blk)
            flux_slices_by_bl[bl] = slice(f_off, f_off + r_b)
            f_off += r_b
        j_flux_joint = np.hstack(j_flux_cols) if j_flux_cols else np.zeros((m_tot, 0), dtype=np.float64)
        n_flux_tot = int(j_flux_joint.shape[1])

        # Build orthogonal block-diagonal detector Jacobian
        det_slices_by_exp: Dict[str, slice] = {}
        j_det_cols: List[np.ndarray] = []
        d_off = 0
        for e in exps:
            jd_e = j_det_by_exp[e.name]
            p_d = int(jd_e.shape[1])
            det_slices_by_exp[e.name] = slice(d_off, d_off + p_d)
            if p_d > 0:
                col_d = np.zeros((m_tot, p_d), dtype=np.float64)
                col_d[exp_slices[e.name], :] = jd_e
                j_det_cols.append(col_d)
            d_off += p_d
        j_det_joint = np.hstack(j_det_cols) if j_det_cols else np.zeros((m_tot, 0), dtype=np.float64)
        n_det_tot = int(j_det_joint.shape[1])

        j_aug = (
            np.hstack([j_flux_joint, j_det_joint])
            if (n_flux_tot + n_det_tot) > 0
            else np.zeros((m_tot, 0), dtype=np.float64)
        )

        # Assemble exact C_joint = blockdiag(C_base_e) + J_aug @ J_aug^T
        c_base_full = sla.block_diag(*c_base_blocks) if len(c_base_blocks) > 1 else c_base_blocks[0].copy()
        c_joint = c_base_full + (j_aug @ j_aug.T if j_aug.shape[1] > 0 else 0.0)
        c_joint = 0.5 * (c_joint + c_joint.T)

        # Verify exact diagonal preservation (ZERO flux double-counting!) and off-diagonal structure
        diag_max_rel_err = 0.0
        offdiag_max_rel_err = 0.0
        for i, ei in enumerate(exps):
            sli = exp_slices[ei.name]
            err_d = float(
                np.linalg.norm(c_joint[sli, sli] - c_tot_by_exp[ei.name], ord="fro")
                / max(float(np.linalg.norm(c_tot_by_exp[ei.name], ord="fro")), 1e-30)
            )
            diag_max_rel_err = max(diag_max_rel_err, err_d)
            for j in range(i + 1, len(exps)):
                ej = exps[j]
                slj = exp_slices[ej.name]
                if ei.beamline == ej.beamline:
                    expected_ij = resolved_bl_rho[ei.beamline] * (
                        j_flux_cap_by_exp[ei.name] @ j_flux_cap_by_exp[ej.name].T
                    )
                else:
                    expected_ij = np.zeros((ei.ndof, ej.ndof), dtype=np.float64)
                denom_ij = max(
                    float(np.linalg.norm(expected_ij, ord="fro")),
                    math.sqrt(
                        float(np.linalg.norm(c_tot_by_exp[ei.name], ord="fro"))
                        * float(np.linalg.norm(c_tot_by_exp[ej.name], ord="fro"))
                    ),
                    1e-30,
                )
                err_od = float(np.linalg.norm(c_joint[sli, slj] - expected_ij, ord="fro") / denom_ij)
                offdiag_max_rel_err = max(offdiag_max_rel_err, err_od)

        # Build EquilibratedPartitionedWoodbury operators
        c_base_inv_full = (
            sla.block_diag(*c_base_inv_blocks) if len(c_base_inv_blocks) > 1 else c_base_inv_blocks[0].copy()
        )
        p_tot = n_flux_tot + n_det_tot
        if p_tot > 0:
            c_inv_j_parts = []
            for e, sd_b, lr_b in zip(exps, base_sd_blocks, base_lr_blocks):
                c_inv_j_parts.append(_equilibrated_solve_with_factor(sd_b, lr_b, j_aug[exp_slices[e.name], :]))
            c_inv_j = np.vstack(c_inv_j_parts)
            k_nu = np.eye(p_tot, dtype=np.float64) + j_aug.T @ c_inv_j
            k_nu = 0.5 * (k_nu + k_nu.T)
            l_nu = sla.cholesky(k_nu, lower=True, check_finite=False)
            k_nu_inv = sla.cho_solve((l_nu, True), np.eye(p_tot, dtype=np.float64), check_finite=False)
            k_nu_inv = 0.5 * (k_nu_inv + k_nu_inv.T)
            nu_op = sla.cho_solve((l_nu, True), c_inv_j.T, check_finite=False)
            w_wood = c_base_inv_full - c_inv_j @ nu_op
            w_wood = 0.5 * (w_wood + w_wood.T)
            cond_k_nu = float(np.linalg.cond(k_nu))
        else:
            c_inv_j = np.zeros((m_tot, 0), dtype=np.float64)
            k_nu = np.zeros((0, 0), dtype=np.float64)
            l_nu = np.zeros((0, 0), dtype=np.float64)
            k_nu_inv = np.zeros((0, 0), dtype=np.float64)
            nu_op = np.zeros((0, m_tot), dtype=np.float64)
            w_wood = c_base_inv_full.copy()
            cond_k_nu = 1.0

        # Equilibrated inverse identity check: ||(D W_wood D)(D^{-1} C_joint D^{-1}) - I||_F / sqrt(M)
        sd_j = np.sqrt(np.maximum(np.diag(c_joint), 1e-300))
        r_j = c_joint / np.outer(sd_j, sd_j)
        w_eq = (sd_j[:, None] * w_wood) * sd_j[None, :]
        equil_inv_rel_err = float(
            np.linalg.norm(w_eq @ r_j - np.eye(m_tot, dtype=np.float64), ord="fro") / math.sqrt(float(m_tot))
        )

        wb = EquilibratedPartitionedWoodbury(
            exp_names=names,
            exp_slices=exp_slices,
            beamlines=beamlines,
            flux_slices_by_beamline=flux_slices_by_bl,
            det_slices_by_exp=det_slices_by_exp,
            c_base_blocks=tuple(c_base_blocks),
            base_sd_blocks=tuple(base_sd_blocks),
            base_lr_blocks=tuple(base_lr_blocks),
            c_base_inv_blocks=tuple(c_base_inv_blocks),
            j_flux_joint=j_flux_joint,
            j_det_joint=j_det_joint,
            j_aug=j_aug,
            c_inv_j=c_inv_j,
            k_nu=k_nu,
            l_nu=l_nu,
            k_nu_inv=k_nu_inv,
            nu_op=nu_op,
            nu_op_flux=nu_op[:n_flux_tot].copy(),
            nu_op_det=nu_op[n_flux_tot:].copy(),
            w_wood=w_wood,
            c_joint=c_joint,
            n_flux=n_flux_tot,
            n_det=n_det_tot,
            cond_k_nu=cond_k_nu,
            equil_inv_rel_err=equil_inv_rel_err,
        )

        # Whitened joint correlation matrix audit (unit-diagonal per experiment: I on diag, rho Jfw_i Jfw_j^T off-diag)
        c_joint_w = np.eye(m_tot, dtype=np.float64)
        max_cross_sv = 0.0
        for i, ei in enumerate(exps):
            sli = exp_slices[ei.name]
            for j in range(i + 1, len(exps)):
                ej = exps[j]
                if ei.beamline != ej.beamline:
                    continue
                slj = exp_slices[ej.name]
                s_ij = resolved_bl_rho[ei.beamline] * (jfw_cap_by_exp[ei.name] @ jfw_cap_by_exp[ej.name].T)
                c_joint_w[sli, slj] = s_ij
                c_joint_w[slj, sli] = s_ij.T
                if s_ij.size > 0:
                    sv_max = float(np.linalg.svd(s_ij, compute_uv=False)[0])
                    max_cross_sv = max(max_cross_sv, sv_max)
        c_joint_w = 0.5 * (c_joint_w + c_joint_w.T)
        ev_jw = np.linalg.eigvalsh(c_joint_w)
        ev_j_raw = np.linalg.eigvalsh(c_joint)
        if float(ev_jw[0]) <= 0.0 or float(ev_j_raw[0]) <= 0.0:
            raise RuntimeError(
                f"Joint covariance is not strictly SPD: min_eig_w={float(ev_jw[0]):.3e}, min_eig_raw={float(ev_j_raw[0]):.3e}"
            )

        closure_check = wb.verify_dense_closure(rng_seed=20261203, d_theta=min(6, m_tot))
        w_phys_joint = (
            sla.block_diag(*[w_phys_by_exp[n] for n in names]) if len(names) > 1 else w_phys_by_exp[names[0]].copy()
        )
        w_phys_joint = 0.5 * (w_phys_joint + w_phys_joint.T)

        joint_psd_audit = {
            "ndof_joint": int(m_tot),
            "n_experiments": len(exps),
            "n_beamlines": len(beamlines),
            "n_flux_total": int(n_flux_tot),
            "n_det_total": int(n_det_tot),
            "beamline_rho": {k: float(v) for k, v in resolved_bl_rho.items()},
            "min_eig_c_joint_raw": float(ev_j_raw[0]),
            "max_eig_c_joint_raw": float(ev_j_raw[-1]),
            "cond_c_joint_raw": float(ev_j_raw[-1] / max(float(ev_j_raw[0]), 1e-300)),
            "min_eig_c_joint_whitened": float(ev_jw[0]),
            "max_eig_c_joint_whitened": float(ev_jw[-1]),
            "cond_c_joint_whitened": float(ev_jw[-1] / max(float(ev_jw[0]), 1e-300)),
            "max_cross_exp_whitened_sv": float(max_cross_sv),
            "diag_block_max_rel_err": float(diag_max_rel_err),
            "offdiag_block_max_rel_err": float(offdiag_max_rel_err),
            "cond_k_nu": float(cond_k_nu),
            "equil_inv_rel_err": float(equil_inv_rel_err),
            "dense_closure": closure_check,
        }

        return cls(
            experiments=exps,
            experiment_names=names,
            experiment_slices=exp_slices,
            beamlines=beamlines,
            beamline_experiments={bl: tuple(e.name for e in bl_to_exps[bl]) for bl in beamlines},
            beamline_rho=resolved_bl_rho,
            y_data=y_data_joint,
            c_joint=c_joint,
            w_joint=w_wood,
            c_tot_by_exp=c_tot_by_exp,
            w_exp_by_exp=w_exp_by_exp,
            j_flux_capped_by_exp=j_flux_cap_by_exp,
            c_rem_by_exp=c_rem_by_exp,
            woodbury=wb,
            per_exp_audits=audits,
            joint_psd_audit=joint_psd_audit,
            w_phys_by_exp=w_phys_by_exp,
            w_phys_joint=w_phys_joint,
        )

    def stack_predictions(self, pred: np.ndarray | Mapping[str, np.ndarray]) -> np.ndarray:
        """Accept either a stacked ``(ndof,)`` vector or ``{exp_name: y_pred_e}`` dict."""
        if isinstance(pred, Mapping):
            parts = []
            for name in self.experiment_names:
                if name not in pred:
                    raise KeyError(f"Missing prediction for experiment {name!r}")
                v = np.asarray(pred[name], dtype=np.float64).reshape(-1)
                sl = self.experiment_slices[name]
                if v.size != (sl.stop - sl.start):
                    raise ValueError(f"Experiment {name!r}: expected len {sl.stop - sl.start}, got {v.size}")
                parts.append(v)
            return np.concatenate(parts, axis=0)
        v = np.asarray(pred, dtype=np.float64).reshape(-1)
        if v.size != self.ndof:
            raise ValueError(f"Prediction vector length {v.size} != joint ndof {self.ndof}")
        return v

    def score_predictions(self, pred: np.ndarray | Mapping[str, np.ndarray]) -> Dict[str, Any]:
        """Score joint prediction with exact partitioned Woodbury chi2, per-exp chi2, and nu_flux pulls."""
        y_pred = self.stack_predictions(pred)
        resid = self.y_data - y_pred
        chi2_joint = float(self.woodbury.profiled_chi2(resid))
        nu_blocks = self.woodbury.profile_nu_blocks(resid, residual_convention="data_minus_model")

        per_exp: Dict[str, Dict[str, Any]] = {}
        chi2_sum_indep = 0.0
        for e in self.experiments:
            sl = self.experiment_slices[e.name]
            r_e = resid[sl]
            c2_e = float(r_e @ _equilibrated_solve(self.c_tot_by_exp[e.name], r_e))
            chi2_sum_indep += c2_e
            wp_e = float(r_e @ (self.w_phys_by_exp[e.name] @ r_e)) / float(max(e.ndof, 1))
            per_exp[e.name] = {
                "ndof": int(e.ndof),
                "chi2_exp": c2_e,
                "chi2_per_ndof": c2_e / float(max(e.ndof, 1)),
                "wphys_per_dof": wp_e,
                "nu_det_l2": float(np.linalg.norm(nu_blocks["nu_det_by_exp"][e.name])),
            }

        return {
            "ndof": int(self.ndof),
            "chi2_joint": chi2_joint,
            "chi2_per_ndof": chi2_joint / float(max(self.ndof, 1)),
            "chi2_sum_indep": float(chi2_sum_indep),
            "chi2_flux_coupling_delta": float(chi2_joint - chi2_sum_indep),
            "per_experiment": per_exp,
            "nu_flux_hat": nu_blocks["nu_flux"].tolist(),
            "nu_flux_by_beamline": {bl: arr.tolist() for bl, arr in nu_blocks["nu_flux_by_beamline"].items()},
            "nu_flux_l2": float(np.linalg.norm(nu_blocks["nu_flux"])),
            "nu_det_l2": float(np.linalg.norm(nu_blocks["nu_det"])),
            "nu_hat_l2": float(np.linalg.norm(nu_blocks["nu_all"])),
            "resid_joint": resid,
            "y_pred_joint": y_pred,
        }

    def whitened_quad_and_nll(
        self,
        r_joint: np.ndarray,
        c_add: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Exact GL(d)-invariant equilibrated Cholesky whitened chi2, logdet, NLL, and canonical pulls."""
        rv = np.asarray(r_joint, dtype=np.float64).reshape(-1)
        if rv.size != self.ndof:
            raise ValueError(f"r_joint length {rv.size} != ndof {self.ndof}")
        wv, _, wm, logdet_e = _build_equilibrated_whitener(self.c_joint)
        r_w = wv(rv)
        if c_add is None:
            chi2_val = float(np.sum(r_w * r_w))
            logdet_val = logdet_e
            z_canon = np.abs(r_w)
        else:
            ca = 0.5 * (np.asarray(c_add, dtype=np.float64) + np.asarray(c_add, dtype=np.float64).T)
            s_w = np.eye(self.ndof, dtype=np.float64) + wm(ca)
            s_w = 0.5 * (s_w + s_w.T)
            lam, u_w = np.linalg.eigh(s_w)
            lam = np.maximum(lam, 1e-12)
            proj = u_w.T @ r_w
            chi2_val = float(np.sum((proj * proj) / lam))
            logdet_val = logdet_e + float(np.sum(np.log(lam)))
            z_canon = np.abs(proj) / np.sqrt(lam)
        nll = 0.5 * (chi2_val + logdet_val + float(self.ndof) * math.log(2.0 * math.pi))
        return {
            "chi2": chi2_val,
            "logdet": logdet_val,
            "nll": nll,
            "z_canon": z_canon,
            "cov68_canon": float(np.mean(z_canon <= 1.0)),
            "cov90_canon": float(np.mean(z_canon <= 1.64485)),
        }

    def audit_summary(self) -> Dict[str, Any]:
        """Return JSON-serializable PSD, generalized-eigenvalue, and dense-closure audit summary."""
        return {
            "joint_psd_audit": self.joint_psd_audit,
            "per_experiment_audits": {name: aud.to_dict() for name, aud in self.per_exp_audits.items()},
        }


# ---------------------------------------------------------------------------
# Exact Joint Kish MC Covariance (Shared & Independent Simulated Batches)
# ---------------------------------------------------------------------------
def compute_joint_kish_mc_cov(
    event_vectors_by_exp: Mapping[str, np.ndarray],
    *,
    exp_order: Optional[Sequence[str]] = None,
    weights_by_batch: Optional[Mapping[str, np.ndarray]] = None,
    sample_batch_ids: Optional[Mapping[str, str]] = None,
    linear_maps_by_exp: Optional[Mapping[str, np.ndarray]] = None,
    chunk_size: int = 32768,
) -> Dict[str, Any]:
    """Compute exact joint Kish ratio-estimator MC covariance across ``E`` experiments.

    Experiments sharing the same ``sample_batch_id`` (default: all share ``"default"``) were
    evaluated on the SAME simulated event batch and therefore acquire exact non-zero
    cross-experiment MC statistical covariance:
        Cov_Kish(y_hat_a, y_hat_b) = sum_n w_tilde_n^2 (x_{a,n} - y_hat_a)(x_{b,n} - y_hat_b)^T.
    Experiments with different ``sample_batch_id`` values (e.g. separate ``C12`` channel draws)
    have exact zero cross-experiment MC covariance.
    """
    names = tuple(event_vectors_by_exp.keys()) if exp_order is None else tuple(exp_order)
    if not names:
        raise ValueError("event_vectors_by_exp must be non-empty")

    batch_of: Dict[str, str] = {}
    for name in names:
        batch_of[name] = "default" if (sample_batch_ids is None or name not in sample_batch_ids) else str(sample_batch_ids[name])

    # Determine output dimensions and slices
    slices: Dict[str, slice] = {}
    out_dims: Dict[str, int] = {}
    off = 0
    for name in names:
        x_raw = event_vectors_by_exp[name]
        if linear_maps_by_exp is not None and name in linear_maps_by_exp:
            d_out = int(np.asarray(linear_maps_by_exp[name]).shape[0])
        else:
            d_out = int(x_raw.shape[1])
        out_dims[name] = d_out
        slices[name] = slice(off, off + d_out)
        off += d_out
    m_tot = off

    c_mc_joint = np.zeros((m_tot, m_tot), dtype=np.float64)
    mean_by_exp: Dict[str, np.ndarray] = {}
    ess_by_batch: Dict[str, float] = {}

    unique_batches = list(dict.fromkeys(batch_of[n] for n in names))
    for bid in unique_batches:
        b_names = [n for n in names if batch_of[n] == bid]
        n_ev = int(event_vectors_by_exp[b_names[0]].shape[0])
        for n in b_names:
            if int(event_vectors_by_exp[n].shape[0]) != n_ev:
                raise ValueError(
                    f"Experiments in shared batch {bid!r} have mismatched event counts: "
                    f"{b_names[0]}={n_ev}, {n}={event_vectors_by_exp[n].shape[0]}"
                )
        if n_ev == 0:
            ess_by_batch[bid] = 0.0
            for n in b_names:
                mean_by_exp[n] = np.zeros(out_dims[n], dtype=np.float64)
            continue

        if weights_by_batch is not None and bid in weights_by_batch:
            w = np.asarray(weights_by_batch[bid], dtype=np.float64).reshape(-1)
            if w.shape != (n_ev,):
                raise ValueError(f"weights_by_batch[{bid!r}] shape {w.shape} != ({n_ev},)")
            w = np.where(w > 0.0, w, 0.0)
        else:
            w = np.ones(n_ev, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError(f"Batch {bid!r} has non-positive total weight sum")
        w_tilde = w / w_sum
        w2_tilde = w_tilde * w_tilde
        w2_sum = float(np.sum(w2_tilde))
        ess_by_batch[bid] = float(1.0 / max(w2_sum, 1e-300))

        # Compute raw indicator/vector joint Gram & weighted means in memory-safe chunks
        raw_dims = [int(event_vectors_by_exp[n].shape[1]) for n in b_names]
        raw_tot = sum(raw_dims)
        raw_slices: Dict[str, slice] = {}
        r_off = 0
        for n, rd in zip(b_names, raw_dims):
            raw_slices[n] = slice(r_off, r_off + rd)
            r_off += rd

        gram = np.zeros((raw_tot, raw_tot), dtype=np.float64)
        mu_raw = np.zeros(raw_tot, dtype=np.float64)
        w2_mean_raw = np.zeros(raw_tot, dtype=np.float64)

        cs = max(int(chunk_size), 1)
        for lo in range(0, n_ev, cs):
            hi = min(lo + cs, n_ev)
            wt_c = w_tilde[lo:hi]
            w2_c = w2_tilde[lo:hi]
            blocks_c = []
            for n in b_names:
                arr_c = event_vectors_by_exp[n][lo:hi]
                if hasattr(arr_c, "toarray"):
                    arr_c = arr_c.toarray()
                blocks_c.append(np.asarray(arr_c, dtype=np.float64))
            z_c = np.hstack(blocks_c)  # (chunk, raw_tot)
            mu_raw += wt_c @ z_c
            w2_mean_raw += w2_c @ z_c
            gram += (z_c.T * w2_c[None, :]) @ z_c

        cov_raw = gram - np.outer(w2_mean_raw, mu_raw) - np.outer(mu_raw, w2_mean_raw) + w2_sum * np.outer(mu_raw, mu_raw)
        cov_raw = 0.5 * (cov_raw + cov_raw.T)

        # Project raw block covariance through optional per-experiment linear maps
        l_maps = []
        for n in b_names:
            if linear_maps_by_exp is not None and n in linear_maps_by_exp:
                lm = np.asarray(linear_maps_by_exp[n], dtype=np.float64)
                mean_by_exp[n] = lm @ mu_raw[raw_slices[n]]
                l_maps.append(lm)
            else:
                mean_by_exp[n] = mu_raw[raw_slices[n]].copy()
                l_maps.append(np.eye(raw_dims[b_names.index(n)], dtype=np.float64))

        for ia, na in enumerate(b_names):
            sla_out = slices[na]
            sla_raw = raw_slices[na]
            la = l_maps[ia]
            for ib, nb in enumerate(b_names):
                slb_out = slices[nb]
                slb_raw = raw_slices[nb]
                lb = l_maps[ib]
                c_mc_joint[sla_out, slb_out] = la @ cov_raw[sla_raw, slb_raw] @ lb.T

    c_mc_joint = 0.5 * (c_mc_joint + c_mc_joint.T)

    # Cross-experiment correlation diagnostics
    cross_stats: Dict[str, Dict[str, float]] = {}
    sd_all = np.sqrt(np.maximum(np.diag(c_mc_joint), 1e-300))
    for i, na in enumerate(names):
        sla = slices[na]
        for j in range(i + 1, len(names)):
            nb = names[j]
            slb = slices[nb]
            blk = c_mc_joint[sla, slb]
            corr_blk = blk / np.outer(sd_all[sla], sd_all[slb])
            cross_stats[f"{na}__x__{nb}"] = {
                "same_batch": bool(batch_of[na] == batch_of[nb]),
                "fro_norm": float(np.linalg.norm(blk, ord="fro")),
                "max_abs_corr": float(np.max(np.abs(corr_blk))) if corr_blk.size > 0 else 0.0,
            }

    return {
        "c_mc_joint": c_mc_joint,
        "exp_names": names,
        "exp_slices": slices,
        "mean_by_exp": mean_by_exp,
        "ess_by_batch": ess_by_batch,
        "cross_stats": cross_stats,
    }


def compute_microboone_2609_2402_joint_kish_cov(
    ev_2609: EventEvaluationResult,
    ind_inc_2402: Mapping[str, Mapping[str, np.ndarray]],
    z_2609: Mapping[str, Any],
    j_op_2402: Mapping[str, Any],
    mean_sigma_tot_1e38: float,
    *,
    weights: Optional[np.ndarray] = None,
    block_names_2402: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    name_2609: str = "microboone_2609",
    name_2402: str = "microboone_2402_1d",
    chunk_size: int = 32768,
) -> Dict[str, Any]:
    """Exact joint Kish MC covariance across MicroBooNE ``2609`` + ``2402`` evaluated on the SAME BNB batch.

    Uses exact native units: ``mean_sigma_tot_1e38`` (``10^{-38} cm^2/Ar``) for ``2609`` and
    ``SIGMA_1E38_TO_1E36 * mean_sigma_tot_1e38`` (``10^{-36} cm^2/Ar [/GeV]``) for ``2402``.
    """
    import scipy.sparse as sp

    n_inc = int(ev_2609.n_events)
    if n_inc == 0:
        raise ValueError("ev_2609 has zero inclusive events")

    # Build sparse (N_inc, M_sub_2609) inclusive indicator for 2609 (0 on non-signal events!)
    bin_idx_2609 = np.asarray(z_2609["bin_indices"], dtype=np.int64)
    ind_sig = ev_2609.sparse_indicator()  # (N_sig, 183)
    sig_rows = np.flatnonzero(ev_2609.signal_mask)
    if sig_rows.size > 0:
        ind_sig_sub = ind_sig[:, bin_idx_2609].tocoo()
        ind_2609_inc = sp.csr_matrix(
            (ind_sig_sub.data, (sig_rows[ind_sig_sub.row], ind_sig_sub.col)),
            shape=(n_inc, int(bin_idx_2609.size)),
            dtype=np.float64,
        )
    else:
        ind_2609_inc = sp.csr_matrix((n_inc, int(bin_idx_2609.size)), dtype=np.float64)

    # Concatenate 2402 inclusive indicators across block_names_2402 (all N_inc rows!)
    ind_2402_parts = []
    for bname in block_names_2402:
        arr = np.asarray(ind_inc_2402[bname]["indicator"], dtype=np.float64)
        if arr.shape[0] != n_inc:
            raise ValueError(
                f"2402 indicator for {bname!r} has {arr.shape[0]} rows != ev_2609.n_events ({n_inc})"
            )
        ind_2402_parts.append(arr)
    ind_2402_all = np.concatenate(ind_2402_parts, axis=1)  # (N_inc, 95)

    # Exact linear maps from inclusive indicator means to projected rate+shape observables
    sig_38 = float(mean_sigma_tot_1e38)
    sig_36 = SIGMA_1E38_TO_1E36 * sig_38
    l_2609 = sig_38 * (np.asarray(z_2609["t_map"], dtype=np.float64) @ np.asarray(z_2609["ac_sub"], dtype=np.float64))
    q_2402 = np.asarray(j_op_2402["q_joint"], dtype=np.float64)
    m_diff_2402 = np.asarray(j_op_2402["m_diff_from_inc_prob_joint"], dtype=np.float64)
    l_2402 = sig_36 * (q_2402.T @ m_diff_2402)

    w_dict = {"bnb_shared": np.asarray(weights, dtype=np.float64)} if weights is not None else None
    return compute_joint_kish_mc_cov(
        {name_2609: ind_2609_inc, name_2402: ind_2402_all},
        exp_order=(name_2609, name_2402),
        weights_by_batch=w_dict,
        sample_batch_ids={name_2609: "bnb_shared", name_2402: "bnb_shared"},
        linear_maps_by_exp={name_2609: l_2609, name_2402: l_2402},
        chunk_size=chunk_size,
    )


# ---------------------------------------------------------------------------
# MicroBooNE 2609.40237 + 2402.19216 Pure-Physics W_phys & Target Builders
# ---------------------------------------------------------------------------
def build_2609_wphys_matrix(
    z_tr: Mapping[str, Any],
    op: MicroBooNE260940237Operator,
    *,
    n_ref: float = 10000.0,
) -> np.ndarray:
    """Build exact exposure- and C_syst-invariant pure-physics Poisson ``W_phys`` for ``2609`` rate+shape."""
    sub_idx = np.asarray(z_tr["bin_indices"], dtype=np.int64)
    d_sub = np.asarray(z_tr["d_raw"], dtype=np.float64)
    lift_to_fold = np.asarray(z_tr["u_sub"], dtype=np.float64) @ np.asarray(z_tr["vr_sub"], dtype=np.float64)
    ndof_tr = int(lift_to_fold.shape[1])

    g2loc = {int(g): loc for loc, g in enumerate(sub_idx)}
    w_phys = np.zeros((ndof_tr, ndof_tr), dtype=np.float64)
    for b in list(z_tr["blocks"]):
        loc_pos = np.array(
            [g2loc[int(e["global_bin"])] for e in op.bins if int(e["block"]) == int(b) and int(e["global_bin"]) in g2loc],
            dtype=np.int64,
        )
        if loc_pos.size < 2:
            continue
        s_b = d_sub[loc_pos]
        sum_b = float(np.sum(s_b))
        p_b = np.maximum(s_b / max(sum_b, 1e-30), 1e-6)
        p_b = p_b / float(np.sum(p_b))
        j_b = lift_to_fold[loc_pos, :]
        sum_ref = max(sum_b, 1e-6)
        c_ref_diag = np.maximum(p_b, 1e-6) * ((sum_ref * sum_ref) / float(n_ref))
        w_phys_m = np.diag(1.0 / c_ref_diag)
        w_phys += j_b.T @ w_phys_m @ j_b
    return 0.5 * (w_phys + w_phys.T)


def build_2402_wphys_matrix(
    ev2402: MicroBooNE240219216Evaluator,
    *,
    block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    corr_eig_tol: float = 1e-11,
    n_ref: float = 10000.0,
) -> np.ndarray:
    """Build exact exposure- and C_syst-invariant pure-physics Poisson ``W_phys`` for ``2402`` rate+shape.

    Mirrors ``build_2609_wphys_matrix`` at fixed reference signal count ``N_ref = 10,000``:
    for each differential block ``b`` with bin widths ``w_b`` and integrated cross-section bins
    ``s_b = d_b * w_b``, assigns Poisson variance ``Var(s_b,j) = max(p_b,j, 1e-6) * sum_b^2 / N_ref``
    (hence ``Var(d_b,j) = Var(s_b,j) / w_b,j^2``) and lifts into the ``q_joint`` space.
    """
    jop = ev2402.joint_rate_shape_operator(block_names=block_names, corr_eig_tol=corr_eig_tol)
    q_j = np.asarray(jop["q_joint"], dtype=np.float64)  # (N_bins, ndof_j)
    d_j = np.asarray(jop["d_diff_joint"], dtype=np.float64)
    w_j = np.asarray(jop["widths"], dtype=np.float64)
    block_slices: Dict[str, slice] = jop["block_slices"]

    w_phys_raw_diag = np.zeros(int(d_j.size), dtype=np.float64)
    for bname in jop["block_names"]:
        sl = block_slices[bname]
        d_b = np.maximum(d_j[sl], 0.0)
        bw = np.maximum(w_j[sl], 1e-12)
        s_b = d_b * bw
        sum_b = float(np.sum(s_b))
        p_b = np.maximum(s_b / max(sum_b, 1e-30), 1e-6)
        p_b = p_b / float(np.sum(p_b))
        sum_ref = max(sum_b, 1e-12)
        var_s = np.maximum(p_b, 1e-6) * ((sum_ref * sum_ref) / float(n_ref))
        var_d = var_s / (bw * bw)
        w_phys_raw_diag[sl] = 1.0 / np.maximum(var_d, 1e-30)

    w_phys_q = (q_j.T * w_phys_raw_diag[None, :]) @ q_j
    return 0.5 * (w_phys_q + w_phys_q.T)


def calibrate_bnb_shared_flux_for_joint(
    z_2609: Mapping[str, Any],
    ev2402: MicroBooNE240219216Evaluator,
    e_mid_gev: np.ndarray,
    *,
    h_tr_2609: Optional[np.ndarray] = None,
    h_diff_2402: Optional[np.ndarray] = None,
    y_ref_2402: Optional[np.ndarray] = None,
    block_names_2402: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    corr_eig_tol: float = 1e-11,
    n_poly: int = 2,
    ridge: float = 5e-2,
    max_modes: Optional[int] = None,
) -> Tuple[BNBSharedFluxBasis, np.ndarray, np.ndarray]:
    """Calibrate ``BNBSharedFluxBasis`` on ``2609`` and map ``J_flux_2402`` cleanly without Runge blowup.

    Defaults to ``n_poly=2, ridge=5e-2`` (overall normalization + smooth log-E spectral tilt) when
    energy-resolved ``h_tr_2609`` is supplied (preventing unphysical cubic extrapolation at ``E > 2 GeV``
    where ``2609`` CC0pi-Np has vanishing support), and falls back to exact 1-mode smooth ``uB Tune``
    mapping when ``h_tr_2609`` / ``h_diff_2402`` are not supplied (avoiding Peelle's Pertinent Puzzle
    from mapping noisy ``d_2402`` directly).
    """
    j_flux_2609 = np.asarray(z_2609["woodbury_j_flux"], dtype=np.float64)
    c_flux_pot = np.asarray(z_2609["c_flux_pot_rs"], dtype=np.float64)
    n_f = int(j_flux_2609.shape[1]) if max_modes is None else min(int(max_modes), int(j_flux_2609.shape[1]))
    j_flux_2609 = j_flux_2609[:, :n_f]

    if h_tr_2609 is not None:
        basis = BNBSharedFluxBasis.from_2609_cov_flux(
            e_mid_gev,
            c_flux_pot,
            m_energy_to_t_2609=h_tr_2609,
            max_modes=n_f,
            n_poly=int(n_poly),
            j_flux_2609=j_flux_2609,
            ridge=float(ridge),
        )
    else:
        # Smooth MC baseline (Hist_MicroBooNE_Tune if stored, else y_data) avoids data-noise leakage
        y_ref_2609 = np.asarray(z_2609["y_data"], dtype=np.float64)
        if "generator_keys" in z_2609 and "generator_y_rs" in z_2609:
            gkeys = [str(k) for k in z_2609["generator_keys"]]
            if "Hist_MicroBooNE_Tune" in gkeys:
                y_ref_2609 = np.asarray(z_2609["generator_y_rs"][gkeys.index("Hist_MicroBooNE_Tune")], dtype=np.float64)
        basis = BNBSharedFluxBasis.from_2609_cov_flux(
            e_mid_gev,
            c_flux_pot,
            m_energy_to_t_2609=None,
            max_modes=n_f,
            n_poly=1,
            j_flux_2609=j_flux_2609,
            y_ref_2609=y_ref_2609,
            ridge=float(ridge),
        )

    jop = ev2402.joint_rate_shape_operator(block_names=block_names_2402, corr_eig_tol=corr_eig_tol)
    q_2402 = np.asarray(jop["q_joint"], dtype=np.float64)
    if h_diff_2402 is not None:
        j_flux_2402 = basis.build_target_flux_jacobian(h_diff_2402, q_proj=q_2402)
    else:
        if y_ref_2402 is None:
            # Use smooth Ac-folded GENIE uB Tune reference (never noisy d_2402!)
            y_ref_2402 = np.concatenate(
                [
                    ev2402.ac[BLOCKS_1D[b][0] : BLOCKS_1D[b][1], BLOCKS_1D[b][0] : BLOCKS_1D[b][1]]
                    @ ev2402.pred_ub[BLOCKS_1D[b][0] : BLOCKS_1D[b][1]]
                    for b in block_names_2402
                ]
            )
        j_flux_2402 = basis.build_target_flux_jacobian(y_pred_target=y_ref_2402, q_proj=q_2402)
    return basis, j_flux_2609, j_flux_2402


def build_nsbd_split_specs_with_flux(
    *,
    name: str,
    beamline: str,
    channel: str,
    y_data: np.ndarray,
    c_tot: np.ndarray,
    w_norm: np.ndarray,
    w_phys_raw: Optional[np.ndarray] = None,
    j_flux: Optional[np.ndarray] = None,
    c_stat: Optional[np.ndarray] = None,
    c_flux_pot: Optional[np.ndarray] = None,
    c_det_other: Optional[np.ndarray] = None,
    j_det: Optional[np.ndarray] = None,
    unit_scale_to_1e38: float = 1.0,
    max_flux_eig_frac: float = 0.95,
    shape_eig_tol: float = 1e-10,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[ExperimentBlockSpec, ExperimentBlockSpec, Any, np.ndarray]:
    """Split a flux-coupled dataset into ``(__norm, __shape)`` ``ExperimentBlockSpec``s.

    Because norm uses beamline ``f"{beamline}__norm"`` and shape uses ``f"{beamline}__shape"``,
    ``MultiExperimentRateShapeTarget`` preserves exact shared-flux correlation within norm and
    within shape across experiments while keeping norm and shape strictly block-diagonal
    (``0.0`` cross-covariance -> exact PPP immunity ``alpha* == 1``). Also returns ``ns`` and
    full delta-method covariance ``ns.c_full_ns`` for sandwich UQ.
    """
    from nutmeg.uq.external_ch_experiments import build_norm_shape_block_transform

    yd = np.asarray(y_data, dtype=np.float64).reshape(-1)
    ct = 0.5 * (np.asarray(c_tot, dtype=np.float64) + np.asarray(c_tot, dtype=np.float64).T)
    wn = np.asarray(w_norm, dtype=np.float64).reshape(-1)
    ns = build_norm_shape_block_transform(wn, yd, ct, shape_eig_tol=shape_eig_tol, label=name)
    j_d = ns.jacobian(yd)
    j_n = j_d[:1, :]
    j_s = j_d[1:, :]

    if w_phys_raw is not None:
        wp_raw = 0.5 * (np.asarray(w_phys_raw, dtype=np.float64) + np.asarray(w_phys_raw, dtype=np.float64).T)
        try:
            l_wp = sla.cholesky(wp_raw, lower=True, check_finite=False)
            c_phys_raw = sla.cho_solve((l_wp, True), np.eye(yd.size, dtype=np.float64), check_finite=False)
        except sla.LinAlgError:
            c_phys_raw = np.linalg.pinv(wp_raw, rcond=1e-12)
        c_phys_u = 0.5 * ((j_d @ c_phys_raw @ j_d.T) + (j_d @ c_phys_raw @ j_d.T).T)
        try:
            l_cpu = sla.cholesky(c_phys_u, lower=True, check_finite=False)
        except sla.LinAlgError:
            ridge = 1e-12 * max(float(np.max(np.diag(c_phys_u))), 1e-30)
            l_cpu = sla.cholesky(c_phys_u + ridge * np.eye(ns.ndof, dtype=np.float64), lower=True, check_finite=False)
        w_phys_u = sla.cho_solve((l_cpu, True), np.eye(ns.ndof, dtype=np.float64), check_finite=False)
        w_phys_u = 0.5 * (w_phys_u + w_phys_u.T)
        w_phys_n = w_phys_u[:1, :1].copy()
        w_phys_s = 0.5 * (w_phys_u[1:, 1:] + w_phys_u[1:, 1:].T) if ns.ndof_shape > 0 else np.zeros((0, 0), dtype=np.float64)
    else:
        w_phys_n, w_phys_s = None, None

    def _proj_opt_mat(mat: Optional[np.ndarray], j_m: np.ndarray) -> Optional[np.ndarray]:
        if mat is None:
            return None
        m = 0.5 * ((j_m @ np.asarray(mat, dtype=np.float64) @ j_m.T) + (j_m @ np.asarray(mat, dtype=np.float64) @ j_m.T).T)
        return m

    jf_arr = None if j_flux is None else np.asarray(j_flux, dtype=np.float64)
    jd_arr = None if j_det is None else np.asarray(j_det, dtype=np.float64)
    base_meta = dict(metadata or {})
    meta_n = {**base_meta, "objective_mode": "norm_shape_bd", "nsbd_part": "norm", "sigma_log_rate": math.sqrt(max(ns.sigma_log_s2, 0.0))}
    meta_s = {**base_meta, "objective_mode": "norm_shape_bd", "nsbd_part": "shape", "ndof_shape": int(ns.ndof_shape)}

    spec_n = ExperimentBlockSpec(
        name=f"{name}__norm",
        beamline=f"{beamline}__norm",
        channel=str(channel),
        y_data=ns.u_data[:1].copy(),
        c_tot=ns.c_nsbd[:1, :1].copy(),
        j_flux=(j_n @ jf_arr) if jf_arr is not None else None,
        c_stat=_proj_opt_mat(c_stat, j_n),
        c_flux_pot=_proj_opt_mat(c_flux_pot, j_n),
        c_det_other=_proj_opt_mat(c_det_other, j_n),
        j_det=(j_n @ jd_arr) if jd_arr is not None else None,
        w_phys=w_phys_n,
        unit_scale_to_1e38=float(unit_scale_to_1e38),
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata=meta_n,
    )
    spec_s = ExperimentBlockSpec(
        name=f"{name}__shape",
        beamline=f"{beamline}__shape",
        channel=str(channel),
        y_data=ns.u_data[1:].copy(),
        c_tot=ns.c_nsbd[1:, 1:].copy(),
        j_flux=(j_s @ jf_arr) if jf_arr is not None else None,
        c_stat=_proj_opt_mat(c_stat, j_s),
        c_flux_pot=_proj_opt_mat(c_flux_pot, j_s),
        c_det_other=_proj_opt_mat(c_det_other, j_s),
        j_det=(j_s @ jd_arr) if jd_arr is not None else None,
        w_phys=w_phys_s,
        unit_scale_to_1e38=float(unit_scale_to_1e38),
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata=meta_s,
    )
    return spec_n, spec_s, ns, ns.c_full_ns.copy()


def build_microboone_2609_2402_joint_target(
    z_2609: Mapping[str, Any],
    ev2402: MicroBooNE240219216Evaluator,
    op_2609: MicroBooNE260940237Operator,
    e_mid_gev: np.ndarray,
    *,
    flux_corr_rho: float = 1.0,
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
    extra_experiments: Optional[Sequence[ExperimentBlockSpec]] = None,
    objective_mode: str = "additive",
) -> Tuple[MultiExperimentRateShapeTarget, BNBSharedFluxBasis, Dict[str, Any]]:
    """Build the canonical MicroBooNE ``2609.40237 + 2402.19216`` joint rate+shape target.

    Supports BOTH:
      - ``split_a_train`` (94 DoF) + ``2402 1D`` (93 DoF) = **187 DoF** (holding out ``2609 Split A Holdout`` 55 DoF)
      - ``full`` (145 DoF) + ``2402 1D`` (93 DoF) = **238 DoF** (ready for blind transfer onto Track 5a ``2402`` multi-diff)
    plus arbitrary optional ``extra_experiments`` (e.g. independent-beamline T2K / MINERvA ``C12`` channels).
    """
    sname = (
        str(split_name_2609)
        if split_name_2609 is not None
        else (str(np.asarray(z_2609["split_name"]).item()) if "split_name" in z_2609 else "split")
    )
    name_2609 = f"microboone_2609_{sname}"
    name_2402 = "microboone_2402_1d"

    flux_basis, j_flux_2609, j_flux_2402 = calibrate_bnb_shared_flux_for_joint(
        z_2609,
        ev2402,
        e_mid_gev,
        h_tr_2609=h_tr_2609,
        h_diff_2402=h_diff_2402,
        y_ref_2402=y_ref_2402,
        block_names_2402=block_names_2402,
        corr_eig_tol=corr_eig_tol_2402,
        n_poly=flux_n_poly,
        ridge=flux_ridge,
    )

    jop = ev2402.joint_rate_shape_operator(block_names=block_names_2402, corr_eig_tol=corr_eig_tol_2402)
    q_2402 = np.asarray(jop["q_joint"], dtype=np.float64)
    y_data_2402 = q_2402.T @ np.asarray(jop["d_diff_joint"], dtype=np.float64)
    c_tot_2402 = np.asarray(jop["c_q_joint"], dtype=np.float64)

    w_phys_2609 = build_2609_wphys_matrix(z_2609, op_2609, n_ref=n_ref_wphys)
    w_phys_2402 = build_2402_wphys_matrix(
        ev2402, block_names=block_names_2402, corr_eig_tol=corr_eig_tol_2402, n_ref=n_ref_wphys
    )

    obj_mode = str(objective_mode).strip().lower()
    if obj_mode not in ("additive", "norm_shape_bd"):
        raise ValueError(f"Unsupported objective_mode={objective_mode!r}; expected 'additive' or 'norm_shape_bd'")

    spec_2609 = ExperimentBlockSpec(
        name=name_2609,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=np.asarray(z_2609["y_data"], dtype=np.float64),
        c_tot=np.asarray(z_2609["c_tot_rs"], dtype=np.float64),
        j_flux=j_flux_2609,
        c_stat=np.asarray(z_2609["c_stat_rs"], dtype=np.float64),
        c_flux_pot=np.asarray(z_2609["c_flux_pot_rs"], dtype=np.float64),
        c_det_other=np.asarray(z_2609["c_det_other_rs"], dtype=np.float64),
        j_det=np.asarray(z_2609["woodbury_j_det_only"], dtype=np.float64) if "woodbury_j_det_only" in z_2609 else None,
        w_phys=w_phys_2609,
        unit_scale_to_1e38=1.0,
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata={"split_name": sname, "units": "1e-38_cm2_per_Ar"},
    )
    spec_2402 = ExperimentBlockSpec(
        name=name_2402,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=y_data_2402,
        c_tot=c_tot_2402,
        j_flux=j_flux_2402,
        c_stat=None,
        c_flux_pot=None,
        c_det_other=None,
        j_det=None,
        w_phys=w_phys_2402,
        unit_scale_to_1e38=1.0 / SIGMA_1E38_TO_1E36,  # 1e-36 = 100 * 1e-38
        max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        metadata={"block_names": list(block_names_2402), "units": "1e-36_cm2_per_Ar_per_GeV"},
    )

    if obj_mode == "additive":
        all_specs: List[ExperimentBlockSpec] = [spec_2609, spec_2402]
        if extra_experiments:
            all_specs.extend(extra_experiments)

        target = MultiExperimentRateShapeTarget.from_experiments(
            all_specs,
            flux_corr_rho=float(flux_corr_rho),
            max_flux_eig_frac=float(max_flux_eig_frac),
            opaque_max_flux_eig_frac=float(opaque_max_flux_eig_frac),
            det_split_frac=float(det_split_frac),
        )
        jop["objective_mode"] = "additive"
        return target, flux_basis, jop

    mb_add = MultiExperimentRateShapeTarget.from_experiments(
        [spec_2609, spec_2402],
        flux_corr_rho=float(flux_corr_rho),
        max_flux_eig_frac=float(max_flux_eig_frac),
        opaque_max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        det_split_frac=float(det_split_frac),
    )

    # Block-diagonal Norm-Shape (NSbd) with shared BNB norm-flux and shape-flux coupling
    if "c_norm" in z_2609:
        w_2609 = np.asarray(z_2609["c_norm"], dtype=np.float64)
    else:
        e_all_26 = np.ones(len(z_2609["bin_indices"]), dtype=np.float64) / float(max(len(z_2609["blocks"]), 1))
        w_2609 = np.asarray(z_2609["vr_sub"], dtype=np.float64).T @ e_all_26
    s26_n, s26_s, ns_2609, _ = build_nsbd_split_specs_with_flux(
        name=name_2609,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=np.asarray(z_2609["y_data"], dtype=np.float64),
        c_tot=np.asarray(z_2609["c_tot_rs"], dtype=np.float64),
        w_norm=w_2609,
        w_phys_raw=w_phys_2609,
        j_flux=j_flux_2609,
        c_stat=np.asarray(z_2609["c_stat_rs"], dtype=np.float64),
        c_flux_pot=np.asarray(z_2609["c_flux_pot_rs"], dtype=np.float64),
        c_det_other=np.asarray(z_2609["c_det_other_rs"], dtype=np.float64),
        j_det=np.asarray(z_2609["woodbury_j_det_only"], dtype=np.float64) if "woodbury_j_det_only" in z_2609 else None,
        unit_scale_to_1e38=1.0,
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata={"split_name": sname, "units": "1e-38_cm2_per_Ar"},
    )

    inc_2402_blocks = ("0pNp_Emuon", "0pNp_CosThetaMu", "Kp", "Pmult")
    present_inc = [b for b in inc_2402_blocks if b in jop["block_slices"]]
    w_raw_2402 = np.zeros_like(np.asarray(jop["widths"], dtype=np.float64))
    if present_inc:
        for bn in present_inc:
            sl_b = jop["block_slices"][bn]
            w_raw_2402[sl_b] = np.asarray(jop["widths"], dtype=np.float64)[sl_b] / float(len(present_inc))
    else:
        w_raw_2402 = np.asarray(jop["widths"], dtype=np.float64) / float(max(len(jop["block_names"]), 1))
    w_2402_q = q_2402.T @ w_raw_2402
    s24_n, s24_s, ns_2402, _ = build_nsbd_split_specs_with_flux(
        name=name_2402,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=y_data_2402,
        c_tot=c_tot_2402,
        w_norm=w_2402_q,
        w_phys_raw=w_phys_2402,
        j_flux=j_flux_2402,
        c_stat=None,
        c_flux_pot=None,
        c_det_other=None,
        j_det=None,
        unit_scale_to_1e38=1.0 / SIGMA_1E38_TO_1E36,
        max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        metadata={"block_names": list(block_names_2402), "units": "1e-36_cm2_per_Ar_per_GeV"},
    )

    all_specs = [s26_n, s26_s, s24_n, s24_s]
    bl_rho: Dict[str, float] = {
        "bnb__norm": float(flux_corr_rho),
        "bnb__shape": float(flux_corr_rho),
    }
    if extra_experiments:
        all_specs.extend(extra_experiments)
        for ex in extra_experiments:
            if ex.beamline not in bl_rho:
                bl_rho[ex.beamline] = 0.0

    target = MultiExperimentRateShapeTarget.from_experiments(
        all_specs,
        flux_corr_rho=0.0,
        beamline_rho=bl_rho,
        max_flux_eig_frac=float(max_flux_eig_frac),
        opaque_max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        det_split_frac=float(det_split_frac),
    )
    j_mb_ns = sla.block_diag(
        ns_2609.jacobian(np.asarray(z_2609["y_data"], dtype=np.float64)),
        ns_2402.jacobian(y_data_2402),
    )
    c_mb_full_ns = 0.5 * ((j_mb_ns @ mb_add.c_joint @ j_mb_ns.T) + (j_mb_ns @ mb_add.c_joint @ j_mb_ns.T).T)
    jop["objective_mode"] = "norm_shape_bd"
    jop["ns_2609"] = ns_2609
    jop["ns_2402"] = ns_2402
    jop["c_mb_full_ns"] = c_mb_full_ns
    return target, flux_basis, jop


# ---------------------------------------------------------------------------
# Per-Experiment W_phys Dataset-Tension Diagnostic & Structural T1 Inflation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetTensionResult:
    """Comprehensive inter-experiment dataset-tension diagnostic & structural T1 dispersion."""

    experiment_names: Tuple[str, ...]
    delta_chi2_reg: float
    delta_chi2_standalone: float
    chi2_joint_fit: float
    chi2_sep_joint_metric: float
    per_exp_chi2_at_joint: Dict[str, float]
    per_exp_chi2_at_self: Dict[str, float]
    dof_eff_tension: float
    satterthwaite_scale: float
    satterthwaite_df: float
    p_tension: float
    z_tension_equiv: float
    q_tension_red: float
    q_excess: float
    p_threshold: float
    tension_detected: bool
    tension_amplitude: float
    theta_joint: np.ndarray
    theta_sep_by_exp: Dict[str, np.ndarray]
    delta_theta_active_by_exp: Dict[str, np.ndarray]
    sigma_theta_tension_disp: np.ndarray
    per_exp_wphys_at_joint: Dict[str, float]
    per_exp_wphys_at_self: Dict[str, float]
    per_exp_wphys_excess: Dict[str, float]
    wphys_contrast_ratio: float
    bma_overlap_min: Optional[float] = None
    bma_overlap_matrix: Optional[np.ndarray] = None
    bma_jsd: Optional[float] = None
    bma_ess_joint: Optional[float] = None
    bma_ess_per_exp: Optional[Dict[str, float]] = None
    bma_ess_ratio: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_names": list(self.experiment_names),
            "delta_chi2_reg": float(self.delta_chi2_reg),
            "delta_chi2_standalone": float(self.delta_chi2_standalone),
            "chi2_joint_fit": float(self.chi2_joint_fit),
            "chi2_sep_joint_metric": float(self.chi2_sep_joint_metric),
            "per_exp_chi2_at_joint": {k: float(v) for k, v in self.per_exp_chi2_at_joint.items()},
            "per_exp_chi2_at_self": {k: float(v) for k, v in self.per_exp_chi2_at_self.items()},
            "dof_eff_tension": float(self.dof_eff_tension),
            "satterthwaite_scale": float(self.satterthwaite_scale),
            "satterthwaite_df": float(self.satterthwaite_df),
            "p_tension": float(self.p_tension),
            "z_tension_equiv": float(self.z_tension_equiv),
            "q_tension_red": float(self.q_tension_red),
            "q_excess": float(self.q_excess),
            "p_threshold": float(self.p_threshold),
            "tension_detected": bool(self.tension_detected),
            "tension_amplitude": float(self.tension_amplitude),
            "per_exp_wphys_at_joint": {k: float(v) for k, v in self.per_exp_wphys_at_joint.items()},
            "per_exp_wphys_at_self": {k: float(v) for k, v in self.per_exp_wphys_at_self.items()},
            "per_exp_wphys_excess": {k: float(v) for k, v in self.per_exp_wphys_excess.items()},
            "wphys_contrast_ratio": float(self.wphys_contrast_ratio),
            "bma_overlap_min": None if self.bma_overlap_min is None else float(self.bma_overlap_min),
            "bma_jsd": None if self.bma_jsd is None else float(self.bma_jsd),
            "bma_ess_joint": None if self.bma_ess_joint is None else float(self.bma_ess_joint),
            "bma_ess_per_exp": (
                None if self.bma_ess_per_exp is None else {k: float(v) for k, v in self.bma_ess_per_exp.items()}
            ),
            "bma_ess_ratio": None if self.bma_ess_ratio is None else float(self.bma_ess_ratio),
        }


def _shannon_entropy(p: np.ndarray) -> float:
    w = np.asarray(p, dtype=np.float64).ravel()
    w = np.maximum(w, 0.0)
    s = float(np.sum(w))
    if s <= 0.0:
        return 0.0
    w = w / s
    pos = w > 1e-300
    return float(-np.sum(w[pos] * np.log(w[pos])))


class _DenseEquilibratedWoodbury:
    """Lightweight equilibrated dense-covariance adapter matching ``EquilibratedPartitionedWoodbury``."""

    def __init__(self, c_joint: np.ndarray) -> None:
        self.c_joint = 0.5 * (np.asarray(c_joint, dtype=np.float64) + np.asarray(c_joint, dtype=np.float64).T)
        self._sd, self._lr = _equilibrated_cholesky_factor(self.c_joint)
        self.w_wood = _equilibrated_inv_with_factor(self._sd, self._lr)
        self.n_flux = 0
        self.n_det = 0

    @property
    def ndof(self) -> int:
        return int(self.c_joint.shape[0])

    @property
    def n_nuisance(self) -> int:
        return 0

    def apply_w_wood(self, v: np.ndarray) -> np.ndarray:
        return _equilibrated_solve_with_factor(self._sd, self._lr, np.asarray(v, dtype=np.float64))

    def profiled_chi2(self, residual: np.ndarray) -> Any:
        r = np.asarray(residual, dtype=np.float64)
        if r.ndim == 1:
            return float(r @ self.apply_w_wood(r))
        orig_shape = r.shape[:-1]
        r_2d = r.reshape(-1, self.ndof)
        w_r = self.apply_w_wood(r_2d.T).T
        return np.einsum("bi,bi->b", r_2d, w_r).reshape(orig_shape)


def replace_target_covariance(
    joint_target: MultiExperimentRateShapeTarget,
    c_true_joint: np.ndarray,
) -> MultiExperimentRateShapeTarget:
    """Return a copy of ``joint_target`` scored under physical covariance ``c_true_joint``."""
    c_tr = 0.5 * (np.asarray(c_true_joint, dtype=np.float64) + np.asarray(c_true_joint, dtype=np.float64).T)
    if c_tr.shape != (joint_target.ndof, joint_target.ndof):
        raise ValueError(
            f"c_true_joint shape {c_tr.shape} != expected ({joint_target.ndof}, {joint_target.ndof})"
        )
    wb_proxy = _DenseEquilibratedWoodbury(c_tr)
    c_tot_by_exp: Dict[str, np.ndarray] = {}
    w_exp_by_exp: Dict[str, np.ndarray] = {}
    for e in joint_target.experiments:
        sl = joint_target.experiment_slices[e.name]
        c_e = 0.5 * (c_tr[sl, sl] + c_tr[sl, sl].T)
        c_tot_by_exp[e.name] = c_e
        w_exp_by_exp[e.name] = _equilibrated_inv(c_e)
    return replace(
        joint_target,
        c_joint=c_tr,
        w_joint=wb_proxy.w_wood,
        c_tot_by_exp=c_tot_by_exp,
        w_exp_by_exp=w_exp_by_exp,
        woodbury=wb_proxy,  # type: ignore[arg-type]
    )


def compute_dataset_tension_diagnostic(
    joint_target: MultiExperimentRateShapeTarget,
    r_joint: np.ndarray,
    j_joint: np.ndarray,
    r_theta: np.ndarray,
    *,
    per_exp_bma_weights: Optional[Mapping[str, np.ndarray]] = None,
    joint_bma_weights: Optional[np.ndarray] = None,
    p_threshold: float = 0.01,
    c_true_joint: Optional[np.ndarray] = None,
) -> DatasetTensionResult:
    """Compute exact shared-flux-aware dataset-tension diagnostic across experiments ``1..E``.

    Compares the nested models under the exact joint metric ``W_joint = C_joint^{-1}`` after
    projecting out the shared-parameter column space ``col(W^{1/2} J_joint)``:
      - Let ``r_w = W^{1/2} r``, ``J_{0,w} = W^{1/2} J_joint``, ``J_{1,w} = W^{1/2} J_block``,
        and let ``P_0^perp = I - U_0 U_0^T`` be the orthogonal projector onto ``col(J_{0,w})^perp``.
      - Projected residual ``r_perp = P_0^perp r_w`` and tension Jacobian ``B_perp = P_0^perp J_{1,w}``.
      - Regularized cross-experiment contrast:
            ``Delta_hat = argmin_Delta (||r_perp - B_perp Delta||_2^2 + sum_e delta_e^T R_theta delta_e)``
            ``Delta chi2_reg = r_perp^T B_perp (B_perp^T B_perp + R_diff)^{-1} B_perp^T r_perp >= 0``.

    Mathematical guarantees:
      1. **Exact invariance to ANY shared physics shift ``r -> r + J_joint theta_true``:**
         Because ``P_0^perp J_{0,w} = 0``, ``Delta chi2_reg`` and ``Delta_hat`` depend ONLY on
         stochastic noise and genuine cross-experiment discrepancies, never on ``theta_true``.
      2. **Exact zero on disjoint parameter subspaces:** If experiments observe non-overlapping
         subspaces, ``col(J_{1,w}) == col(J_{0,w})`` so ``B_perp == 0`` identically (zero false tension).
      3. **Exact null distribution under shared BNB flux ``C_joint``:** Under ``H_0`` (consistent
         physics with ``r - J_joint theta_true ~ N(0, C_joint)``), ``Delta chi2_reg = eps_w^T Q_tens eps_w``
         with ``0 <= Q_tens <= I`` gives exact Satterthwaite-Welch null p-values (exact Cochran ``chi2``
         as ``R_theta -> 0``) and is immune to MC-noise Jacobian directions.
      4. **Exact zero-sum contrast & GL(d)-invariance:** ``sum_e delta_hat_e = 0`` identically,
         and ``(1 / (E - 1)) * (q_excess / q_red) * sum_e outer(delta_hat_e, delta_hat_e)`` is
         the unbiased multivariate Paule-Mandel / random-effects cross-experiment variance estimator.
    """
    target_use = replace_target_covariance(joint_target, c_true_joint) if c_true_joint is not None else joint_target
    exps = target_use.experiments
    names = target_use.experiment_names
    n_exp = len(exps)
    if n_exp < 2:
        raise ValueError(f"Dataset tension requires at least 2 experiments, got {n_exp}")

    r = np.asarray(r_joint, dtype=np.float64).reshape(-1)
    jj = np.asarray(j_joint, dtype=np.float64)
    rt = 0.5 * (np.asarray(r_theta, dtype=np.float64) + np.asarray(r_theta, dtype=np.float64).T)
    m_tot = target_use.ndof
    if r.size != m_tot or jj.ndim != 2 or jj.shape[0] != m_tot:
        raise ValueError(f"Incompatible shapes: r={r.shape}, j_joint={jj.shape}, ndof={m_tot}")
    d_th = int(jj.shape[1])
    if rt.shape != (d_th, d_th):
        raise ValueError(f"r_theta shape {rt.shape} != ({d_th}, {d_th})")

    # 1. Exact joint regularized fit H_0
    wb = target_use.woodbury
    w_r = wb.apply_w_wood(r)
    w_j0 = wb.apply_w_wood(jj)
    h0 = 0.5 * ((jj.T @ w_j0 + rt) + (jj.T @ w_j0 + rt).T)
    l0 = sla.cholesky(h0, lower=True, check_finite=False)
    theta_joint = sla.cho_solve((l0, True), jj.T @ w_r, check_finite=False)
    r_post_joint = r - jj @ theta_joint
    chi2_joint_fit = float(wb.profiled_chi2(r_post_joint))

    # 2. Exact shift-invariant & disjoint-nullspace-safe tension contrast in C_joint^{-1/2}-whitened space
    j_block = np.zeros((m_tot, n_exp * d_th), dtype=np.float64)
    for idx_e, e in enumerate(exps):
        sl = target_use.experiment_slices[e.name]
        j_block[sl, idx_e * d_th : (idx_e + 1) * d_th] = jj[sl, :]

    wv_j, _, _, _ = _build_equilibrated_whitener(target_use.c_joint)
    r_w = wv_j(r)
    j0_w = wv_j(jj)
    j1_w = wv_j(j_block)

    # Orthogonal basis U_0 for col(J_{0,w}) (rank-safe SVD)
    u0_full, s0, _ = np.linalg.svd(j0_w, full_matrices=False)
    if s0.size > 0 and float(s0[0]) > 0.0:
        keep0 = s0 > (1e-10 * float(s0[0]))
        u0 = u0_full[:, keep0]
    else:
        u0 = np.zeros((m_tot, 0), dtype=np.float64)

    # Project r_w and J_{1,w} onto col(J_{0,w})^perp -> strictly invariant to r -> r + J_0 theta_true!
    if u0.shape[1] > 0:
        r_perp = r_w - u0 @ (u0.T @ r_w)
        b_perp = j1_w - u0 @ (u0.T @ j1_w)
    else:
        r_perp = r_w.copy()
        b_perp = j1_w.copy()

    r_diff = sla.block_diag(*([rt] * n_exp))
    btb = 0.5 * ((b_perp.T @ b_perp) + (b_perp.T @ b_perp).T)
    h_diff = 0.5 * ((btb + r_diff) + (btb + r_diff).T)
    l_diff = sla.cholesky(h_diff, lower=True, check_finite=False)
    btr = b_perp.T @ r_perp
    delta_vec = sla.cho_solve((l_diff, True), btr, check_finite=False)

    # Exact regularized tension statistic Delta chi2_reg = btr^T H_diff^{-1} btr >= 0
    delta_chi2_reg = max(float(btr @ delta_vec), 0.0)
    r_post_sep = r_post_joint - j_block @ delta_vec
    chi2_sep_joint_metric = float(wb.profiled_chi2(r_post_sep))

    # 3. Exact null quadratic-form moments of Q_tens = B_perp H_diff^{-1} B_perp^T
    # Non-zero eigenvalues of Q_tens equal those of G = L_diff^{-1} (B_perp^T B_perp) L_diff^{-T} (in (0, 1])!
    a_diff = sla.solve_triangular(l_diff, b_perp.T, lower=True, check_finite=False)  # (E*d, M)
    g_mat = a_diff @ a_diff.T  # (E*d, E*d), PSD with eigenvalues in [0, 1]
    tr_q1 = max(float(np.trace(g_mat)), 0.0)
    tr_q2 = max(float(np.sum(g_mat * g_mat)), 0.0)

    # Smooth Wiener un-shrinking of ridge attenuation Gamma = (B_perp^T B_perp + R_diff)^{-1} (B_perp^T B_perp)
    # with gamma0 = 0.05 (continuous across singular values), paired with exact propagated null noise
    # subtraction so variance recovery has no threshold jumps and no noise-driven over-inflation.
    u_g, s_g, vt_g = np.linalg.svd(a_diff, full_matrices=False)
    gamma0 = 0.05
    w_k = s_g / (s_g * s_g + gamma0)
    lt_unshrunk = u_g @ ((vt_g @ r_perp) * w_k)
    delta_unshrunk = sla.solve_triangular(l_diff, lt_unshrunk, lower=True, trans="T", check_finite=False)
    m_half = sla.solve_triangular(l_diff, u_g * w_k[None, :], lower=True, trans="T", check_finite=False)

    if tr_q1 > 1e-12 and tr_q2 > 1e-24:
        c_sw = tr_q2 / tr_q1
        nu_sw = (tr_q1 * tr_q1) / tr_q2
        p_tension = float(chi2_dist.sf(delta_chi2_reg / c_sw, df=nu_sw))
        p_tension = float(np.clip(p_tension, 0.0, 1.0))
        q_tension_red = float(delta_chi2_reg / tr_q1)
    else:
        c_sw = 1.0
        nu_sw = 0.0
        p_tension = 1.0
        q_tension_red = 0.0

    z_equiv = float(norm_dist.isf(max(p_tension, 1e-300))) if p_tension < 0.5 else 0.0
    q_excess = max(q_tension_red - 1.0, 0.0)
    tension_detected = bool((p_tension < float(p_threshold)) and (q_excess > 0.0) and (tr_q1 > 1e-12))
    tension_amplitude = math.sqrt(q_excess) if tension_detected else 0.0

    # 4. Per-experiment standalone fits, W_phys discrepancies, and random-effects parameter dispersion
    theta_sep_by_exp: Dict[str, np.ndarray] = {}
    delta_theta_active_by_exp: Dict[str, np.ndarray] = {}
    per_exp_chi2_joint: Dict[str, float] = {}
    per_exp_chi2_self: Dict[str, float] = {}
    per_exp_wphys_joint: Dict[str, float] = {}
    per_exp_wphys_self: Dict[str, float] = {}
    per_exp_wphys_excess: Dict[str, float] = {}

    chi2_sum_self = 0.0
    disp_acc = np.zeros((d_th, d_th), dtype=np.float64)
    noise_acc = np.zeros((d_th, d_th), dtype=np.float64)
    for idx_e, e in enumerate(exps):
        sl = target_use.experiment_slices[e.name]
        r_e = r[sl]
        j_e = jj[sl, :]
        c_e = target_use.c_tot_by_exp[e.name]
        wp_e = target_use.w_phys_by_exp[e.name]
        dof_e = float(max(e.ndof, 1))

        # Standalone per-experiment fit using experiment's own covariance C_e
        w_e_j = _equilibrated_solve(c_e, j_e)
        w_e_r = _equilibrated_solve(c_e, r_e)
        h_e = 0.5 * (j_e.T @ w_e_j + (j_e.T @ w_e_j).T)
        h_e_reg = 0.5 * ((h_e + rt) + (h_e + rt).T)
        l_e = sla.cholesky(h_e_reg, lower=True, check_finite=False)
        theta_self_e = sla.cho_solve((l_e, True), j_e.T @ w_e_r, check_finite=False)

        r_e_at_joint = r_post_joint[sl]
        r_e_at_self = r_e - j_e @ theta_self_e

        c2_e_joint = float(r_e_at_joint @ _equilibrated_solve(c_e, r_e_at_joint))
        c2_e_self = float(r_e_at_self @ _equilibrated_solve(c_e, r_e_at_self))
        chi2_sum_self += c2_e_self
        per_exp_chi2_joint[e.name] = c2_e_joint
        per_exp_chi2_self[e.name] = c2_e_self

        wp_j = float(r_e_at_joint @ (wp_e @ r_e_at_joint)) / dof_e
        wp_s = float(r_e_at_self @ (wp_e @ r_e_at_self)) / dof_e
        per_exp_wphys_joint[e.name] = wp_j
        per_exp_wphys_self[e.name] = wp_s
        per_exp_wphys_excess[e.name] = max(wp_j - wp_s, 0.0)

        # Exact zero-sum tension contrast delta_e (strictly zero on disjoint subspaces & invariant to theta_true!)
        sl_e = slice(idx_e * d_th, (idx_e + 1) * d_th)
        d_th_act = delta_vec[sl_e].copy()
        delta_theta_active_by_exp[e.name] = d_th_act
        theta_sep_by_exp[e.name] = theta_joint + d_th_act
        d_th_unshrunk = delta_unshrunk[sl_e]
        disp_acc += np.outer(d_th_unshrunk, d_th_unshrunk)
        m_e = m_half[sl_e, :]
        noise_acc += m_e @ m_e.T

    delta_chi2_standalone = float(chi2_joint_fit - chi2_sum_self)

    # Structural parameter-dispersion covariance (noise-subtracted oracle estimator projected onto PSD cone;
    # EXACT ZERO when tension_detected is False!)
    if tension_detected:
        s_diff = (disp_acc - noise_acc) / float(max(n_exp - 1, 1))
        s_diff = 0.5 * (s_diff + s_diff.T)
        ev_s, vec_s = np.linalg.eigh(s_diff)
        sigma_theta_disp = (vec_s * np.maximum(ev_s, 0.0)[None, :]) @ vec_s.T
        sigma_theta_disp = 0.5 * (sigma_theta_disp + sigma_theta_disp.T)
    else:
        sigma_theta_disp = np.zeros((d_th, d_th), dtype=np.float64)

    wp_vals = list(per_exp_wphys_joint.values())
    wphys_contrast = float(max(wp_vals) / max(min(wp_vals), 1e-12)) if wp_vals else 1.0

    # 5. Optional BMA local-posterior overlap / JSD / ESS divergence across experiments
    bma_overlap_min: Optional[float] = None
    bma_overlap_mat: Optional[np.ndarray] = None
    bma_jsd: Optional[float] = None
    bma_ess_joint: Optional[float] = None
    bma_ess_per_exp: Optional[Dict[str, float]] = None
    bma_ess_ratio: Optional[float] = None

    if per_exp_bma_weights is not None and all(n in per_exp_bma_weights for n in names):
        w_list = []
        bma_ess_per_exp = {}
        for n in names:
            wn = np.maximum(np.asarray(per_exp_bma_weights[n], dtype=np.float64).ravel(), 0.0)
            wn = wn / max(float(np.sum(wn)), 1e-30)
            w_list.append(wn)
            bma_ess_per_exp[n] = float(1.0 / max(float(np.sum(wn * wn)), 1e-30))
        bma_overlap_mat = np.eye(n_exp, dtype=np.float64)
        min_ov = 1.0
        for i in range(n_exp):
            for j in range(i + 1, n_exp):
                bc = float(np.sum(np.sqrt(w_list[i] * w_list[j])))
                bma_overlap_mat[i, j] = bc
                bma_overlap_mat[j, i] = bc
                min_ov = min(min_ov, bc)
        bma_overlap_min = min_ov
        w_bar = np.mean(np.stack(w_list, axis=0), axis=0)
        bma_jsd = max(_shannon_entropy(w_bar) - float(np.mean([_shannon_entropy(w) for w in w_list])), 0.0)
        if joint_bma_weights is not None:
            wj = np.maximum(np.asarray(joint_bma_weights, dtype=np.float64).ravel(), 0.0)
            wj = wj / max(float(np.sum(wj)), 1e-30)
            bma_ess_joint = float(1.0 / max(float(np.sum(wj * wj)), 1e-30))
            bma_ess_ratio = float(bma_ess_joint / max(min(bma_ess_per_exp.values()), 1e-12))

    return DatasetTensionResult(
        experiment_names=names,
        delta_chi2_reg=delta_chi2_reg,
        delta_chi2_standalone=delta_chi2_standalone,
        chi2_joint_fit=chi2_joint_fit,
        chi2_sep_joint_metric=chi2_sep_joint_metric,
        per_exp_chi2_at_joint=per_exp_chi2_joint,
        per_exp_chi2_at_self=per_exp_chi2_self,
        dof_eff_tension=tr_q1,
        satterthwaite_scale=float(c_sw),
        satterthwaite_df=float(nu_sw),
        p_tension=p_tension,
        z_tension_equiv=z_equiv,
        q_tension_red=q_tension_red,
        q_excess=q_excess,
        p_threshold=float(p_threshold),
        tension_detected=tension_detected,
        tension_amplitude=tension_amplitude,
        theta_joint=theta_joint,
        theta_sep_by_exp=theta_sep_by_exp,
        delta_theta_active_by_exp=delta_theta_active_by_exp,
        sigma_theta_tension_disp=sigma_theta_disp,
        per_exp_wphys_at_joint=per_exp_wphys_joint,
        per_exp_wphys_at_self=per_exp_wphys_self,
        per_exp_wphys_excess=per_exp_wphys_excess,
        wphys_contrast_ratio=wphys_contrast,
        bma_overlap_min=bma_overlap_min,
        bma_overlap_matrix=bma_overlap_mat,
        bma_jsd=bma_jsd,
        bma_ess_joint=bma_ess_joint,
        bma_ess_per_exp=bma_ess_per_exp,
        bma_ess_ratio=bma_ess_ratio,
    )


def inflate_t1_cov_for_tension(
    cov_t1_base: np.ndarray,
    tension: DatasetTensionResult,
    *,
    j_target: Optional[np.ndarray] = None,
    cov_prior_target: Optional[np.ndarray] = None,
    c_exp_target: Optional[np.ndarray] = None,
    chi_bar_target: float = 1.0,
    gamma_disp: float = 1.0,
    gamma_floor: float = 0.25,
) -> Dict[str, Any]:
    """Structurally inflate ``Sigma_T1`` when significant inter-experiment tension is detected.

    Guarantees:
      - **EXACT ZERO INFLATION** (``cov_t1_inflated == cov_t1_base`` bit-for-bit,
        ``cov_t1_tension_add == 0``) whenever ``not tension.tension_detected``.
      - **GL(d)-invariant strictly PSD inflation** when ``tension.tension_detected``:
            ``Sigma_add = gamma_disp * (J_target @ Sigma_theta_disp @ J_target^T)
                        + gamma_floor * q_excess * chi_bar * (0.65 * Sigma_prior + 0.35 * tr_w(Sigma_prior) * C_exp)``
    """
    base = 0.5 * (np.asarray(cov_t1_base, dtype=np.float64) + np.asarray(cov_t1_base, dtype=np.float64).T)
    m_tgt = int(base.shape[0])
    if base.shape != (m_tgt, m_tgt):
        raise ValueError(f"cov_t1_base must be square 2-D, got {base.shape}")

    if not tension.tension_detected:
        return {
            "cov_t1_inflated": base.copy(),
            "cov_t1_tension_add": np.zeros_like(base),
            "inflation_active": False,
            "trace_ratio_vs_base": 1.0,
            "whitened_trace_add": 0.0,
        }

    add = np.zeros_like(base)
    if j_target is not None and float(gamma_disp) > 0.0:
        jt = np.asarray(j_target, dtype=np.float64)
        if jt.shape[0] != m_tgt or jt.shape[1] != tension.sigma_theta_tension_disp.shape[0]:
            raise ValueError(
                f"j_target shape {jt.shape} incompatible with m_tgt={m_tgt}, "
                f"d_theta={tension.sigma_theta_tension_disp.shape[0]}"
            )
        disp_tgt = jt @ tension.sigma_theta_tension_disp @ jt.T
        add += float(gamma_disp) * 0.5 * (disp_tgt + disp_tgt.T)

    if float(gamma_floor) > 0.0 and tension.q_excess > 0.0:
        scale_src = base if cov_prior_target is None else 0.5 * (
            np.asarray(cov_prior_target, dtype=np.float64) + np.asarray(cov_prior_target, dtype=np.float64).T
        )
        if c_exp_target is not None:
            ce = 0.5 * (np.asarray(c_exp_target, dtype=np.float64) + np.asarray(c_exp_target, dtype=np.float64).T)
            _, _, wm, _ = _build_equilibrated_whitener(ce)
            tr_w = max(float(np.trace(wm(scale_src))) / float(max(m_tgt, 1)), 0.0)
            floor_mat = 0.65 * scale_src + 0.35 * tr_w * ce
        else:
            tr_iso = max(float(np.trace(scale_src)) / float(max(m_tgt, 1)), 0.0)
            floor_mat = 0.65 * scale_src + 0.35 * tr_iso * np.eye(m_tgt, dtype=np.float64)
        add += float(gamma_floor) * float(tension.q_excess) * float(np.clip(chi_bar_target, 0.0, 1.0)) * floor_mat

    add = 0.5 * (add + add.T)
    inflated = 0.5 * ((base + add) + (base + add).T)

    tr_base = max(float(np.trace(base)), 1e-30)
    tr_ratio = float(np.trace(inflated) / tr_base)
    if c_exp_target is not None:
        _, _, wm, _ = _build_equilibrated_whitener(c_exp_target)
        w_tr_add = float(np.trace(wm(add)) / float(max(m_tgt, 1)))
    else:
        w_tr_add = float(np.trace(add) / float(max(m_tgt, 1)))

    return {
        "cov_t1_inflated": inflated,
        "cov_t1_tension_add": add,
        "inflation_active": True,
        "trace_ratio_vs_base": tr_ratio,
        "whitened_trace_add": w_tr_add,
    }


def evaluate_multi_experiment_bma_and_tension(
    joint_target: MultiExperimentRateShapeTarget,
    alphas_heldin: np.ndarray,
    prior_res: StructuredPriorResult,
    r_joint: np.ndarray,
    j_joint: np.ndarray,
    f_heldin_delta_joint: np.ndarray,
    r_theta: np.ndarray,
    *,
    j_joint_z: Optional[np.ndarray] = None,
    r_theta_z: Optional[np.ndarray] = None,
    mode: str = "exact_chi2_k200",
    min_ess: float = 2.0,
    veto_delta_q: Optional[float] = 6.0,
    use_kernel_ess: bool = True,
    p_threshold: float = 0.01,
) -> Dict[str, Any]:
    """Wire ``compute_multi_experiment_local_t1_cov`` + standalone per-exp BMA + dataset-tension diagnostic.

    Parameters
    ----------
    j_joint       : ``(M_tot, d_tot)`` full tangent-basis Jacobian (e.g. ``16 z' + K rate + n_extra``)
                    used for exact dataset-tension diagnostic ``Delta chi2_reg``.
    j_joint_z     : Optional ``(M_tot, n_z)`` ``z'``-subspace Jacobian matching ``alphas_heldin``
                    (defaults to ``j_joint[:, :n_z]``).
    r_theta       : ``(d_tot, d_tot)`` full tangent-basis regularization precision.
    r_theta_z     : Optional ``(n_z, n_z)`` ``z'``-subspace regularization precision (defaults to ``r_theta[:n_z, :n_z]``).
    """
    a = np.asarray(alphas_heldin, dtype=np.float64)
    n_worlds, n_z = a.shape
    r = np.asarray(r_joint, dtype=np.float64).reshape(-1)
    jj = np.asarray(j_joint, dtype=np.float64)
    jz = jj[:, :n_z] if j_joint_z is None else np.asarray(j_joint_z, dtype=np.float64)
    rt = 0.5 * (np.asarray(r_theta, dtype=np.float64) + np.asarray(r_theta, dtype=np.float64).T)
    rt_z = rt[:n_z, :n_z] if r_theta_z is None else 0.5 * (
        np.asarray(r_theta_z, dtype=np.float64) + np.asarray(r_theta_z, dtype=np.float64).T
    )
    fh = np.asarray(f_heldin_delta_joint, dtype=np.float64)
    if fh.shape != (n_worlds, joint_target.ndof):
        raise ValueError(f"f_heldin_delta_joint shape {fh.shape} != ({n_worlds}, {joint_target.ndof})")

    # Build ExperimentTerm1Spec per experiment
    exp_specs: List[ExperimentTerm1Spec] = []
    per_exp_bma: Dict[str, LocalPriorPosteriorResult] = {}
    per_exp_bma_weights: Dict[str, np.ndarray] = {}

    for e in joint_target.experiments:
        sl = joint_target.experiment_slices[e.name]
        jv_e = jz[sl, :]
        df_e = r[sl]
        fh_e = fh[:, sl]
        m_e = joint_target.w_exp_by_exp[e.name]
        wp_e = joint_target.w_phys_by_exp[e.name]
        exp_specs.append(
            ExperimentTerm1Spec(
                name=e.name,
                j_vis=jv_e,
                delta_f_obs=df_e,
                m_wood=m_e,
                w_phys=wp_e,
                f_heldin_delta=fh_e,
                weight=1.0,
                dof=float(e.ndof),
            )
        )
        # Standalone per-experiment local BMA posterior (profiled wrt nuisance columns if d_tot > n_z)
        if jj.shape[1] > n_z and j_joint_z is None:
            jj_e = jj[sl, :]
            h_ef = 0.5 * ((jj_e.T @ (m_e @ jj_e) + rt) + (jj_e.T @ (m_e @ jj_e) + rt).T)
            try:
                k_est_e = sla.solve(h_ef, jj_e.T @ m_e, assume_a="pos")[:n_z, :]
            except sla.LinAlgError:
                h_ef = h_ef + 1e-12 * np.eye(h_ef.shape[0], dtype=np.float64)
                k_est_e = np.linalg.solve(h_ef, jj_e.T @ m_e)[:n_z, :]
        else:
            h_ez = 0.5 * ((jv_e.T @ (m_e @ jv_e) + rt_z) + (jv_e.T @ (m_e @ jv_e) + rt_z).T)
            k_est_e = sla.solve(h_ez, jv_e.T @ m_e, assume_a="pos")
        loc_e = compute_local_data_weighted_t1_cov(
            a,
            prior_res,
            k_est_e,
            jv_e,
            delta_f_obs=df_e,
            m_wood=m_e,
            w_phys=wp_e,
            f_heldin_delta=fh_e,
            mode=mode,
            min_ess=min_ess,
            veto_delta_q=veto_delta_q,
            use_kernel_ess=use_kernel_ess,
        )
        per_exp_bma[e.name] = loc_e
        per_exp_bma_weights[e.name] = loc_e.posterior_weights.copy()

    # Exact flux-coupled AND nuisance-profiled joint (I - K_joint J_z): [H_full^{-1} R_theta]_{zz}
    if jj.shape[1] > n_z and j_joint_z is None:
        w_jj = joint_target.woodbury.apply_w_wood(jj)
        h_full = 0.5 * ((jj.T @ w_jj + rt) + (jj.T @ w_jj + rt).T)
        try:
            i_minus_kj_z = sla.solve(h_full, rt, assume_a="pos")[:n_z, :n_z]
        except sla.LinAlgError:
            h_full = h_full + 1e-12 * np.eye(h_full.shape[0], dtype=np.float64)
            i_minus_kj_z = np.linalg.solve(h_full, rt)[:n_z, :n_z]
    else:
        w_jz = joint_target.woodbury.apply_w_wood(jz)
        h_joint_z = 0.5 * ((jz.T @ w_jz + rt_z) + (jz.T @ w_jz + rt_z).T)
        i_minus_kj_z = sla.solve(h_joint_z, rt_z, assume_a="pos")

    multi_bma: MultiExperimentLocalPriorResult = compute_multi_experiment_local_t1_cov(
        a,
        prior_res,
        exp_specs,
        mode=mode,
        i_minus_kj=i_minus_kj_z,
        joint_m_wood=joint_target.w_joint,
        min_ess=min_ess,
        veto_delta_q=veto_delta_q,
        use_kernel_ess=use_kernel_ess,
    )

    tension = compute_dataset_tension_diagnostic(
        joint_target,
        r,
        jj,
        rt,
        per_exp_bma_weights=per_exp_bma_weights,
        joint_bma_weights=multi_bma.posterior.posterior_weights,
        p_threshold=p_threshold,
    )

    return {
        "multi_bma": multi_bma,
        "per_exp_bma": per_exp_bma,
        "tension": tension,
    }


def compute_joint_same_beamline_transfer_cov(
    joint_target: MultiExperimentRateShapeTarget,
    target_beamline: str,
    r_target_standalone: np.ndarray,
    c_exp_target: np.ndarray,
    j_flux_target: np.ndarray,
    l_t2_response: np.ndarray,
    r_train_obs: np.ndarray,
    sigma_t1_target: np.ndarray,
    c_bank_target: Optional[np.ndarray] = None,
    *,
    l_t2_train_self: Optional[np.ndarray] = None,
    max_flux_eig_frac: float = 0.98,
    rho_beamline_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact same-beamline transfer from a ``MultiExperimentRateShapeTarget`` onto a held-out target.

    Correctly accounts for the shared-factor normalization inside ``joint_target.woodbury``:
    because ``j_flux_joint[:, fl_sl] = sqrt(rho_bl) * J_{flux,unscaled}^{(bl)}`` and
    ``nu_op_flux[fl_sl, :]`` profiles ``nu_shared^{(bl)}``, under the shared-factor model
    ``nu_ho = sqrt(rho_bl) * nu_shared + sqrt(1 - rho_bl) * nu_{ho,priv}`` we have
    ``Cov(nu_ho, nu_shared) = sqrt(rho_bl) * I``. Passing ``rho_transfer = sqrt(rho_bl)`` into
    ``compute_same_beamline_transfer_cov`` guarantees:
      - Exact cross-covariance: ``sqrt(rho_bl) * J_ho (sqrt(rho_bl) J_unscaled)^T = rho_bl * J_ho J_unscaled^T``
      - Exact private holdout flux variance: ``(1 - (sqrt(rho_bl))^2) J_ho J_ho^T = (1 - rho_bl) J_ho J_ho^T``
      - Exact Mode B calibration shift: ``+sqrt(rho_bl) * J_ho @ nu_hat_shared``
    with ZERO ``rho^(3/2)`` double-scaling for any ``rho_bl in [0, 1]``!
    """
    rho_bl = (
        float(joint_target.beamline_rho.get(target_beamline, 0.0))
        if rho_beamline_override is None
        else float(rho_beamline_override)
    )
    if not (0.0 <= rho_bl <= 1.0 + 1e-12):
        raise ValueError(f"rho_bl must lie in [0, 1], got {rho_bl!r}")
    rho_bl = float(np.clip(rho_bl, 0.0, 1.0))

    jf_ho = np.asarray(j_flux_target, dtype=np.float64)
    if jf_ho.ndim == 1:
        jf_ho = jf_ho[:, None]
    r_f_ho = int(jf_ho.shape[1])

    fl_sl = joint_target.woodbury.flux_slices_by_beamline.get(target_beamline, slice(0, 0))
    jf_tr_bl = joint_target.woodbury.j_flux_joint[:, fl_sl]
    nu_op_bl = joint_target.woodbury.nu_op_flux[fl_sl, :]

    if rho_bl <= 0.0 or jf_tr_bl.shape[1] == 0:
        # Independent beamline / rho=0 ablation: exact zero cross-covariance & full private flux variance
        jf_tr_use = np.zeros((joint_target.ndof, r_f_ho), dtype=np.float64)
        nu_op_use = np.zeros((r_f_ho, joint_target.ndof), dtype=np.float64)
        rho_transfer = 0.0
    else:
        if jf_tr_bl.shape[1] != r_f_ho:
            raise ValueError(
                f"Target flux basis rank {r_f_ho} != beamline {target_beamline!r} joint rank {jf_tr_bl.shape[1]}"
            )
        jf_tr_use = jf_tr_bl
        nu_op_use = nu_op_bl
        rho_transfer = math.sqrt(rho_bl)

    res = compute_same_beamline_transfer_cov(
        r_target_standalone,
        c_exp_target,
        jf_ho,
        joint_target.c_joint,
        jf_tr_use,
        l_t2_response,
        nu_op_use,
        r_train_obs,
        sigma_t1_target,
        c_bank_target=c_bank_target,
        rho_beam=rho_transfer,
        max_flux_eig_frac=max_flux_eig_frac,
        l_t2_train_self=l_t2_train_self,
    )
    res["rho_beamline_input"] = rho_bl
    res["rho_beam_transfer_arg"] = rho_transfer
    res["target_beamline"] = str(target_beamline)
    return res


__all__ = [
    "DatasetTensionResult",
    "EquilibratedPartitionedWoodbury",
    "ExperimentBlockSpec",
    "ExperimentFluxAudit",
    "MultiExperimentRateShapeTarget",
    "build_2402_wphys_matrix",
    "build_2609_wphys_matrix",
    "build_microboone_2609_2402_joint_target",
    "build_nsbd_split_specs_with_flux",
    "calibrate_bnb_shared_flux_for_joint",
    "compute_dataset_tension_diagnostic",
    "compute_joint_kish_mc_cov",
    "compute_joint_same_beamline_transfer_cov",
    "compute_microboone_2609_2402_joint_kish_cov",
    "evaluate_multi_experiment_bma_and_tension",
    "inflate_t1_cov_for_tension",
    "replace_target_covariance",
]
