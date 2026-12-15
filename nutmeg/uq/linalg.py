"""Unified dense linear algebra for NUTMEG UQ: chi-square, equilibrated whitening, Woodbury profiling.

Single conventions used across ``nutmeg.uq``:

* Residuals are always ``r = Data - Model``.  Woodbury nuisance recovery returns
  ``nu_hat(r) = K_nu^{-1} J^T C_base^{-1} r`` (``K_nu = P_nu + J^T C_base^{-1} J``).
  The legacy ``residual_convention='model_minus_data'`` keyword is accepted for
  backward compatibility only and simply negates the input.
* SPD solves use Cholesky factorizations (``scipy.linalg.cho_factor`` /
  ``cho_solve``) in the equilibrated correlation frame ``D^{-1/2} C D^{-1/2}``
  so blocks with disparate physical units (``1e-38`` vs ``1e-36``) and
  ``kappa ~ 1e12`` remain accurate.  No explicit ``inv`` is formed.

Sections
--------
1. Histogram chi-square conventions (``uq_chi2_v1``; formerly ``nutmeg.uq.chi2``).
2. Equilibrated Cholesky primitives and whitening.
3. Woodbury nuisance profiling (formerly ``nutmeg.uq.woodbury``) and the
   block-equilibrated partitioned multi-experiment solver.
4. Correlation SPD projection, unfolding floors, whitened NLL/coverage and
   shared-event Kish Monte-Carlo covariances.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import scipy.linalg as sla
from scipy.linalg import LinAlgError, cho_factor, cho_solve

# ---------------------------------------------------------------------------
# 1. Histogram chi-square conventions (uq_chi2_v1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Chi2Result:
    chi2: float
    ndof: int
    rank: int
    n_bins: int
    method: str  # "cholesky" | "pseudoinverse"
    treatment: str  # "full" | "shape_projected"
    dropped_modes: int
    null_residual_fraction: float
    eigen_rtol: float

    @property
    def chi2_per_ndof(self) -> float:
        return float(self.chi2 / self.ndof) if self.ndof > 0 else float("nan")

    def to_dict(self) -> dict[str, float | int | str]:
        out = asdict(self)
        out["chi2_per_ndof"] = self.chi2_per_ndof
        return out


def _symmetrize(covariance: np.ndarray) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=np.float64)
    return 0.5 * (covariance + covariance.T)


def _validated(residual: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    residual = np.asarray(residual, dtype=np.float64).reshape(-1)
    covariance = _symmetrize(covariance)
    n = residual.size
    if covariance.shape != (n, n):
        raise ValueError(f"covariance shape {covariance.shape} does not match residual size {n}")
    if not np.isfinite(residual).all():
        raise ValueError("residual contains non-finite entries")
    if not np.isfinite(covariance).all():
        raise ValueError("covariance contains non-finite entries")
    return residual, covariance


def full_covariance_chi2(
    residual: np.ndarray,
    covariance: np.ndarray,
    *,
    eigen_rtol: float = 1e-10,
    force_pseudoinverse: bool = False,
    treatment: str = "full",
) -> Chi2Result:
    """Generalized chi2 ``r^T C^+ r`` with explicit rank/ndof accounting.

    ``null_residual_fraction`` is the fraction of the residual norm living in
    discarded (near-null) covariance modes; it is reported, never added to chi2.
    """
    residual, covariance = _validated(residual, covariance)
    n = residual.size
    if not force_pseudoinverse:
        try:
            factor = cho_factor(covariance, lower=True)
            chi2 = float(residual @ cho_solve(factor, residual))
            return Chi2Result(
                chi2=chi2,
                ndof=n,
                rank=n,
                n_bins=n,
                method="cholesky",
                treatment=treatment,
                dropped_modes=0,
                null_residual_fraction=0.0,
                eigen_rtol=float(eigen_rtol),
            )
        except LinAlgError:
            pass
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    max_eigenvalue = float(np.max(eigenvalues, initial=0.0))
    threshold = float(eigen_rtol) * max(max_eigenvalue, 0.0)
    kept = eigenvalues > threshold
    rank = int(kept.sum())
    projected = eigenvectors[:, kept].T @ residual
    chi2 = float(np.sum(np.square(projected) / eigenvalues[kept])) if rank else 0.0
    residual_norm = float(np.linalg.norm(residual))
    null_component = residual - eigenvectors[:, kept] @ projected
    null_fraction = float(np.linalg.norm(null_component)) / residual_norm if residual_norm > 0.0 else 0.0
    return Chi2Result(
        chi2=chi2,
        ndof=rank,
        rank=rank,
        n_bins=n,
        method="pseudoinverse",
        treatment=treatment,
        dropped_modes=n - rank,
        null_residual_fraction=null_fraction,
        eigen_rtol=float(eigen_rtol),
    )


def shape_constrained_covariance(covariance: np.ndarray, central_values: np.ndarray) -> np.ndarray:
    """Map an unconstrained covariance through the linearized renormalization.

    ``A = I - v 1^T`` with ``v`` the unit-sum central values; ``A C A^T`` is the
    covariance of renormalized fluctuations and is exactly singular along the
    ones direction (``1^T A = 0``).
    """
    covariance = _symmetrize(covariance)
    v = np.asarray(central_values, dtype=np.float64).reshape(-1)
    n = v.size
    if covariance.shape != (n, n):
        raise ValueError(f"covariance shape {covariance.shape} does not match central values size {n}")
    total = float(v.sum())
    if total > 0.0 and not np.isclose(total, 1.0):
        v = v / total
    projector = np.eye(n) - np.outer(v, np.ones(n))
    return _symmetrize(projector @ covariance @ projector.T)


def shape_chi2(
    residual: np.ndarray,
    covariance: np.ndarray,
    central_values: np.ndarray,
    *,
    eigen_rtol: float = 1e-10,
) -> Chi2Result:
    """Chi2 for unit-sum (shape) histograms with the null mode projected out."""
    constrained = shape_constrained_covariance(covariance, central_values)
    return full_covariance_chi2(
        residual,
        constrained,
        eigen_rtol=eigen_rtol,
        force_pseudoinverse=True,
        treatment="shape_projected",
    )


def psd_factor(covariance: np.ndarray, *, eigen_rtol: float = 1e-10) -> np.ndarray:
    """Factor ``L`` with ``L L^T ~= C`` for Gaussian sampling.

    Cholesky when positive definite; otherwise an eigendecomposition factor
    with eigenvalues below ``eigen_rtol * max(eig)`` clipped to zero (the
    nearest-PSD draw for indefinite numerical noise).
    """
    covariance = _symmetrize(covariance)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError(f"covariance must be square, got shape {covariance.shape}")
    if not np.isfinite(covariance).all():
        raise ValueError("covariance contains non-finite entries")
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        pass
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    max_eigenvalue = float(np.max(eigenvalues, initial=0.0))
    threshold = float(eigen_rtol) * max(max_eigenvalue, 0.0)
    clipped = np.where(eigenvalues > threshold, eigenvalues, 0.0)
    return eigenvectors * np.sqrt(clipped)[None, :]


# ---------------------------------------------------------------------------
# 2. Equilibrated SPD linear algebra (GL(d)-safe at kappa ~ 1e13)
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


def spd_inverse(c_mat: np.ndarray) -> np.ndarray:
    """Symmetric inverse of an SPD matrix via equilibrated Cholesky (never ``np.linalg.inv``)."""
    c = np.asarray(c_mat, dtype=np.float64)
    if c.size == 0:
        return np.zeros_like(c)
    return _equilibrated_inv(c)


def spd_solve_and_logdet(c_mat: np.ndarray, rhs: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return ``(C^{-1} rhs, log det C)`` from one equilibrated Cholesky factorization."""
    sd, lr = _equilibrated_cholesky_factor(c_mat)
    logdet = float(2.0 * np.sum(np.log(np.diag(lr))) + 2.0 * np.sum(np.log(sd)))
    return _equilibrated_solve_with_factor(sd, lr, rhs), logdet


def _build_equilibrated_whitener(
    c_exp: np.ndarray,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], float]:
    """Build equilibrated Cholesky whitener ``W`` satisfying ``W C_exp W^T = I`` and ``W^{-1} = L_C``.

    Pre-scales by ``D = diag(sqrt(diag(C_exp)))`` before Cholesky factorization of the unit-diagonal
    correlation matrix ``R_C = D^{-1} C_exp D^{-1}``, preserving ``GL(d)`` and ``O(d)`` invariance
    to ``~1e-4`` even at ``kappa(C_exp) ~ 10^{12} - 10^{14}`` (where un-equilibrated ``eigh`` loses
    all precision on small eigenvalues).
    """
    ce = 0.5 * (np.asarray(c_exp, dtype=np.float64) + np.asarray(c_exp, dtype=np.float64).T)
    if ce.ndim != 2 or ce.shape[0] != ce.shape[1]:
        raise ValueError(f"c_exp must be square 2-D, got shape {ce.shape}")
    sd = np.sqrt(np.maximum(np.diag(ce), 1e-300))
    rc = ce / np.outer(sd, sd)
    rc = 0.5 * (rc + rc.T)
    np.fill_diagonal(rc, 1.0)

    try:
        lr = np.linalg.cholesky(rc)
        logdet_e = 2.0 * float(np.sum(np.log(sd)) + np.sum(np.log(np.diag(lr))))

        def whiten_vec(v: np.ndarray) -> np.ndarray:
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 1:
                return np.linalg.solve(lr, arr / sd)
            return np.linalg.solve(lr, arr / sd[:, None])

        def unwhiten_vec(vw: np.ndarray) -> np.ndarray:
            arr = np.asarray(vw, dtype=np.float64)
            if arr.ndim == 1:
                return sd * (lr @ arr)
            return sd[:, None] * (lr @ arr)

        def whiten_mat(m: np.ndarray) -> np.ndarray:
            ms = 0.5 * (np.asarray(m, dtype=np.float64) + np.asarray(m, dtype=np.float64).T)
            tmp = np.linalg.solve(lr, ms / sd[:, None])
            out = np.linalg.solve(lr, (tmp / sd[None, :]).T).T
            return 0.5 * (out + out.T)

        return whiten_vec, unwhiten_vec, whiten_mat, logdet_e
    except np.linalg.LinAlgError:
        ev, vec = np.linalg.eigh(rc)
        ev = np.maximum(ev, 1e-15 * max(float(ev[-1]), 1e-300))
        isq = 1.0 / np.sqrt(ev)
        sq = np.sqrt(ev)
        logdet_e = 2.0 * float(np.sum(np.log(sd))) + float(np.sum(np.log(ev)))

        def whiten_vec(v: np.ndarray) -> np.ndarray:
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 1:
                return (vec.T @ (arr / sd)) * isq
            return (vec.T @ (arr / sd[:, None])) * isq[:, None]

        def unwhiten_vec(vw: np.ndarray) -> np.ndarray:
            arr = np.asarray(vw, dtype=np.float64)
            if arr.ndim == 1:
                return sd * (vec @ (sq * arr))
            return sd[:, None] * (vec @ (sq[:, None] * arr))

        def whiten_mat(m: np.ndarray) -> np.ndarray:
            ms = 0.5 * (np.asarray(m, dtype=np.float64) + np.asarray(m, dtype=np.float64).T)
            scaled = ms / np.outer(sd, sd)
            out = (vec.T @ scaled @ vec) * np.outer(isq, isq)
            return 0.5 * (out + out.T)

        return whiten_vec, unwhiten_vec, whiten_mat, logdet_e


def _cap_flux_jacobian_in_whitened_space(
    j_flux: np.ndarray,
    whiten_vec: Callable[[np.ndarray], np.ndarray],
    max_flux_eig_frac: float,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Cap ``J_flux`` on the right so ``lambda_max(W J_f J_f^T W^T) <= max_flux_eig_frac < 1``."""
    jf = np.asarray(j_flux, dtype=np.float64)
    if jf.ndim == 1:
        jf = jf[:, None]
    if jf.shape[1] == 0:
        return jf.copy(), np.zeros((jf.shape[0], 0), dtype=np.float64), 0.0, 0.0
    jfw = whiten_vec(jf)  # (M, r_f)
    gf = 0.5 * ((jfw.T @ jfw) + (jfw.T @ jfw).T)  # exact GL(d)-invariant Gram J_f^T C_exp^{-1} J_f
    ev_g, vec_g = np.linalg.eigh(gf)
    ev_g = np.maximum(ev_g, 0.0)
    raw_max = float(ev_g[-1]) if ev_g.size > 0 else 0.0
    scales = np.where(ev_g > max_flux_eig_frac, np.sqrt(max_flux_eig_frac / np.maximum(ev_g, 1e-30)), 1.0)
    s_right = vec_g @ np.diag(scales) @ vec_g.T
    s_right = 0.5 * (s_right + s_right.T)
    jf_cap = jf @ s_right
    jfw_cap = jfw @ s_right
    cap_max = min(raw_max, float(max_flux_eig_frac))
    return jf_cap, jfw_cap, raw_max, cap_max


# ---------------------------------------------------------------------------
# 3. Woodbury nuisance profiling
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WoodburyProfile:
    """Precomputed exact Woodbury profiled metric & closed-form nuisance recovery operator."""

    c_base: np.ndarray          # (M, M) regularized base covariance (C_stat_reg [+ C_nonlin])
    c_wood: np.ndarray          # (M, M) effective profiled covariance C_base + J @ P_nu^{-1} @ J.T
    w_wood: np.ndarray          # (M, M) exact profiled precision (P C_wood P)^+ (P=I if unprojected)
    nu_op: np.ndarray           # (P, M) closed-form nuisance operator for r = Data - Model
    k_nu: np.ndarray            # (P, P) P_nu + J^T W_base J
    j_det: np.ndarray           # (M, P) detector nuisance Jacobian
    cond_c_base: float          # cond(P C_base P) on active subspace
    cond_c_wood: float          # cond(P C_wood P) on active subspace
    cond_k_nu: float
    woodbury_rel_err: float     # ||W_wood @ (P C_wood P) - P||_F / ||P||_F
    shape_projector: Optional[np.ndarray] = None

    def profile_nu(
        self,
        residual: np.ndarray,
        *,
        residual_convention: str = "data_minus_model",
    ) -> np.ndarray:
        """Compute exact optimal detector nuisance vector ``nu_hat(r)`` in microseconds.

        Parameters
        ----------
        residual            : 1-D ``(M,)`` or batched ``(..., M)`` residual vector.
        residual_convention : ``'data_minus_model'`` (default, ``r = T - H``, matching
                              ``woodbury_gn93.py``) or ``'model_minus_data'`` (``r = H - T``,
                              matching ``two_tier_t2.py``; negates sign internally so both
                              conventions recover the identical physical shift ``+nu_true``).
        """
        conv = residual_convention.strip().lower()
        if conv not in ("data_minus_model", "model_minus_data"):
            raise ValueError(
                f"Unsupported residual_convention {residual_convention!r}; "
                "expected 'data_minus_model' or 'model_minus_data'"
            )
        r = np.asarray(residual, dtype=np.float64)
        nu = r @ self.nu_op.T
        return -nu if conv == "model_minus_data" else nu

    def profile_nu_blocks(
        self,
        residual: np.ndarray,
        n_flux: int,
        *,
        residual_convention: str = "data_minus_model",
    ) -> Dict[str, np.ndarray]:
        """Compute exact optimal nuisance vector and split into ``(nu_flux, nu_det, nu_all)``."""
        nf = int(n_flux)
        p_tot = int(self.nu_op.shape[0])
        if nf < 0 or nf > p_tot:
            raise ValueError(f"n_flux={nf} out of bounds for total nuisance rank {p_tot}")
        nu_all = self.profile_nu(residual, residual_convention=residual_convention)
        return {
            "nu_flux": nu_all[..., :nf],
            "nu_det": nu_all[..., nf:],
            "nu_all": nu_all,
        }

    def profiled_chi2(self, residual: np.ndarray) -> np.ndarray:
        """Compute exact profiled quadratic form r^T W_wood r for (M,) or (..., M)."""
        r = np.asarray(residual, dtype=np.float64)
        if r.ndim == 1:
            return float(r @ (self.w_wood @ r))
        return np.einsum("...i,ij,...j->...", r, self.w_wood, r)


def regularize_stat_cov(
    c_stat: np.ndarray,
    mc_var_scale: float = 0.5,
    diag_floor: float = 1e-8,
) -> np.ndarray:
    """Add physical model-bank MC readout variance to C_stat to restore full rank."""
    c = np.asarray(c_stat, dtype=np.float64)
    c = 0.5 * (c + c.T)
    diag_add = mc_var_scale * np.maximum(np.diag(c), float(diag_floor))
    return c + np.diag(diag_add)


def mc_var_scale_from_bank(
    c_bank: np.ndarray,
    c_stat: np.ndarray,
    *,
    shape_projector: Optional[np.ndarray] = None,
    eps: float = 1e-30,
) -> float:
    """Derive exact ESS-based ``mc_var_scale = tr(P C_bank P) / tr(P C_stat P)`` dynamically.

    Replaces ad-hoc ``mc_var_scale = 0.5`` with the true ratio between finite-MC-bank readout
    variance ``C_bank`` (e.g. Kish event-level weighted covariance) and experimental statistical
    covariance ``C_stat`` on the active shape subspace ``P`` (if supplied).
    """
    cb = 0.5 * (np.asarray(c_bank, dtype=np.float64) + np.asarray(c_bank, dtype=np.float64).T)
    cs = 0.5 * (np.asarray(c_stat, dtype=np.float64) + np.asarray(c_stat, dtype=np.float64).T)
    if shape_projector is not None:
        p = np.asarray(shape_projector, dtype=np.float64)
        num = float(np.trace(p @ cb @ p))
        den = float(np.trace(p @ cs @ p))
    else:
        num = float(np.trace(cb))
        den = float(np.trace(cs))
    if den <= float(eps):
        raise ValueError(f"c_stat trace must be positive, got {den!r}")
    return float(max(num, 0.0) / den)


def estimate_nonlinear_det_cov(
    det_residuals: np.ndarray,
    j_det: np.ndarray,
    nu_draws: np.ndarray,
    mode: str = "diag",
    shrinkage: float = 1.0,
    rank: int = 4,
) -> np.ndarray:
    """Estimate residual detector nonlinearity covariance from Var(R_det(nu) - J_det @ nu).

    Parameters
    ----------
    det_residuals : (N, M) array of pure-detector shifts h(nu_i) - h(0)
    j_det         : (M, P) linear detector Jacobian
    nu_draws      : (N, P) nuisance draws corresponding to det_residuals
    mode          : 'diag' (zero cross-bin lever arms), 'lowrank_diag' (top-k correlated
                    nonlinear modes + non-negative diagonal remainder), or 'full'
    shrinkage     : multiplicative factor (default 1.0)
    rank          : number of leading correlated nonlinear modes for mode='lowrank_diag'
    """
    r = np.asarray(det_residuals, dtype=np.float64)
    j = np.asarray(j_det, dtype=np.float64)
    nu = np.asarray(nu_draws, dtype=np.float64)
    nl = r - nu @ j.T
    if mode == "diag":
        var = np.var(nl, axis=0, ddof=1)
        return np.diag(np.maximum(var * float(shrinkage), 0.0))
    if mode == "lowrank_diag":
        cov = np.cov(nl, rowvar=False, ddof=1)
        cov = 0.5 * (cov + cov.T) * float(shrinkage)
        ev, vec = np.linalg.eigh(cov)
        order = np.argsort(ev)[::-1]
        k = min(int(rank), int(np.sum(ev > 0.0)))
        if k <= 0:
            return np.diag(np.maximum(np.diag(cov), 0.0))
        top_ev = ev[order[:k]]
        top_u = vec[:, order[:k]]
        lr = (top_u * top_ev[None, :]) @ top_u.T
        rem_diag = np.maximum(np.diag(cov - lr), 0.0)
        out = lr + np.diag(rem_diag)
        return 0.5 * (out + out.T)
    if mode == "full":
        cov = np.cov(nl, rowvar=False, ddof=1)
        return 0.5 * (cov + cov.T) * float(shrinkage)
    raise ValueError(f"Unsupported C_nonlin mode: {mode!r} (expected 'diag', 'lowrank_diag', or 'full')")


def extract_lowrank_nonlin_factors(
    det_residuals: np.ndarray,
    j_det: np.ndarray,
    nu_draws: np.ndarray,
    *,
    rank: int = 4,
    shrinkage: float = 1.0,
    shape_projector: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Decompose nonlinear detector residual covariance into top-k factors + diagonal remainder.

    Computes ``Cov(R_det(nu) - J_det @ nu)`` (projected by ``shape_projector`` if supplied) and
    splits it into ``j_nl`` ``(M, k)``, non-negative diagonal remainder ``rem_diag`` ``(M,)``,
    and ``var_captured``.
    """
    r = np.asarray(det_residuals, dtype=np.float64)
    j = np.asarray(j_det, dtype=np.float64)
    nu = np.asarray(nu_draws, dtype=np.float64)
    nl = r - nu @ j.T
    cov = np.cov(nl, rowvar=False, ddof=1)
    cov = 0.5 * (cov + cov.T) * float(shrinkage)
    if shape_projector is not None:
        p = np.asarray(shape_projector, dtype=np.float64)
        cov = p @ cov @ p
        cov = 0.5 * (cov + cov.T)
    ev, vec = np.linalg.eigh(cov)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    vec = vec[:, order]
    pos = ev > 0.0
    pos_trace = float(np.sum(ev[pos])) if np.any(pos) else 0.0
    k = min(max(int(rank), 0), int(np.sum(pos)))
    if k <= 0 or pos_trace <= 0.0:
        j_nl = np.zeros((j.shape[0], 0), dtype=np.float64)
        rem_diag = np.maximum(np.diag(cov), 0.0)
        return j_nl, rem_diag, 0.0
    top_ev = ev[:k]
    top_u = vec[:, :k]
    j_nl = top_u * np.sqrt(top_ev)[None, :]
    lr = j_nl @ j_nl.T
    rem_diag = np.maximum(np.diag(cov - lr), 0.0)
    var_captured = float(np.sum(top_ev) / pos_trace)
    return j_nl, rem_diag, var_captured


def build_woodbury_nonlin_lowrank_profile(
    c_stat: np.ndarray,
    j_det: np.ndarray,
    det_residuals: np.ndarray,
    nu_draws: np.ndarray,
    *,
    nl_rank: int = 4,
    mc_var_scale: float = 0.5,
    diag_floor: float = 1e-8,
    shrinkage: float = 1.0,
    shape_projector: Optional[np.ndarray] = None,
) -> WoodburyProfile:
    """Build the recommended explicit-release ``woodbury_nonlin_lowrank4`` profile."""
    j = np.asarray(j_det, dtype=np.float64)
    j_nl, rem_diag, _ = extract_lowrank_nonlin_factors(
        det_residuals,
        j,
        nu_draws,
        rank=nl_rank,
        shrinkage=shrinkage,
        shape_projector=shape_projector,
    )
    j_aug = np.hstack([j, j_nl]) if j_nl.shape[1] > 0 else j
    return build_woodbury_profile(
        c_stat,
        j_aug,
        mc_var_scale=mc_var_scale,
        diag_floor=diag_floor,
        c_nonlin=rem_diag,
        shape_projector=shape_projector,
    )


def build_opaque_woodbury_from_split(
    c_stat: np.ndarray,
    c_syst: np.ndarray,
    *,
    var_frac: float = 0.99,
    max_rank: Optional[int] = None,
    mc_var_scale: float = 0.5,
    diag_floor: float = 1e-8,
    shape_projector: Optional[np.ndarray] = None,
) -> WoodburyProfile:
    """Build an opaque-release Woodbury profile from separated (C_stat, C_syst) with ZERO J_det.

    When ``shape_projector`` (``P``) is provided, projects ``Ps = P @ C_syst @ P`` BEFORE
    eigendecomposition so leading ``var_frac`` factors are never wasted on absolute
    normalization modes killed by ``P`` inside ``woodbury_gn93.py``.
    """
    cs = 0.5 * (np.asarray(c_syst, dtype=np.float64) + np.asarray(c_syst, dtype=np.float64).T)
    if shape_projector is not None:
        p = np.asarray(shape_projector, dtype=np.float64)
        cs = p @ cs @ p
        cs = 0.5 * (cs + cs.T)
    ev, vec = np.linalg.eigh(cs)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    vec = vec[:, order]
    pos = ev > 1e-12 * max(float(ev.max()), 1e-30)
    ev_pos = ev[pos]
    vec_pos = vec[:, pos]
    if ev_pos.size == 0:
        raise ValueError("c_syst has no positive eigenvalues on the active subspace")
    cum = np.cumsum(ev_pos) / float(np.sum(ev_pos))
    k = int(np.searchsorted(cum, float(var_frac)) + 1)
    k = min(k, int(ev_pos.size))
    if max_rank is not None:
        k = min(k, int(max_rank))
    j_opaque = vec_pos[:, :k] * np.sqrt(ev_pos[:k])[None, :]
    c_rem_diag = np.maximum(np.diag(cs - j_opaque @ j_opaque.T), 0.0)
    return build_woodbury_profile(
        c_stat,
        j_opaque,
        mc_var_scale=mc_var_scale,
        diag_floor=diag_floor,
        c_nonlin=c_rem_diag,
        shape_projector=shape_projector,
    )


def _extract_partition_eigenfactors(
    c_cov: np.ndarray,
    *,
    var_frac: float,
    max_rank: Optional[int],
    shape_projector: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract leading positive eigenfactors ``j_fac`` and diagonal remainder ``rem_diag``."""
    cs = 0.5 * (np.asarray(c_cov, dtype=np.float64) + np.asarray(c_cov, dtype=np.float64).T)
    if shape_projector is not None:
        p = np.asarray(shape_projector, dtype=np.float64)
        cs = p @ cs @ p
        cs = 0.5 * (cs + cs.T)
    m = int(cs.shape[0])
    if max_rank is not None and int(max_rank) <= 0:
        return np.zeros((m, 0), dtype=np.float64), np.maximum(np.diag(cs), 0.0)
    ev, vec = np.linalg.eigh(cs)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    vec = vec[:, order]
    pos = ev > 1e-12 * max(float(ev.max()), 1e-30)
    ev_pos = ev[pos]
    vec_pos = vec[:, pos]
    if ev_pos.size == 0:
        return np.zeros((m, 0), dtype=np.float64), np.maximum(np.diag(cs), 0.0)
    cum = np.cumsum(ev_pos) / float(np.sum(ev_pos))
    k = int(np.searchsorted(cum, float(var_frac)) + 1)
    k = min(k, int(ev_pos.size))
    if max_rank is not None:
        k = min(k, int(max_rank))
    u_top = vec_pos[:, :k].copy()
    for col in range(k):
        v = u_top[:, col]
        s_val = float(np.sum(v))
        nrm = float(np.linalg.norm(v))
        if abs(s_val) > 1e-12 * max(nrm, 1e-30):
            if s_val < 0.0:
                u_top[:, col] = -v
        else:
            idx_max = int(np.argmax(np.abs(v)))
            if v[idx_max] < 0.0:
                u_top[:, col] = -v
    j_fac = u_top * np.sqrt(ev_pos[:k])[None, :]
    rem_diag = np.maximum(np.diag(cs - j_fac @ j_fac.T), 0.0)
    return j_fac, rem_diag


def build_partitioned_woodbury_from_split(
    c_stat: np.ndarray,
    c_flux: np.ndarray,
    c_det_other: np.ndarray,
    *,
    flux_var_frac: float = 0.9999,
    det_var_frac: float = 0.9995,
    max_flux_rank: Optional[int] = 8,
    max_det_rank: Optional[int] = None,
    mc_var_scale: float = 0.5,
    diag_floor: float = 1e-8,
    shape_projector: Optional[np.ndarray] = None,
) -> Tuple[WoodburyProfile, Dict[str, Any]]:
    """Build a partitioned ``(J_flux, J_det)`` Woodbury profile from ``(C_stat, C_flux, C_det_other)``.

    Separately extracts leading positive eigenfactors of ``C_flux`` (capturing ``flux_var_frac``,
    capped at ``max_flux_rank``) and ``C_det_other`` (capturing ``det_var_frac``, capped at
    ``max_det_rank``), stacks ``J_aug = [J_flux, J_det]``, and places ``rem_flux_diag + rem_det_diag``
    into ``c_nonlin`` so both shared-beamline flux nuisances ``nu_flux`` and detector nuisances
    ``nu_det`` are profiled jointly in closed form while remaining cleanly addressable by block.
    """
    cs_arr = np.asarray(c_stat, dtype=np.float64)
    cf_arr = np.asarray(c_flux, dtype=np.float64)
    cd_arr = np.asarray(c_det_other, dtype=np.float64)
    if cs_arr.ndim != 2 or cs_arr.shape[0] != cs_arr.shape[1]:
        raise ValueError(f"c_stat must be square 2-D (M, M), got shape {cs_arr.shape}")
    if cf_arr.shape != cs_arr.shape or cd_arr.shape != cs_arr.shape:
        raise ValueError(
            f"Incompatible shapes: c_stat={cs_arr.shape}, c_flux={cf_arr.shape}, c_det_other={cd_arr.shape}"
        )

    j_flux, rem_flux_diag = _extract_partition_eigenfactors(
        cf_arr,
        var_frac=flux_var_frac,
        max_rank=max_flux_rank,
        shape_projector=shape_projector,
    )
    j_det, rem_det_diag = _extract_partition_eigenfactors(
        cd_arr,
        var_frac=det_var_frac,
        max_rank=max_det_rank,
        shape_projector=shape_projector,
    )
    p_f = int(j_flux.shape[1])
    p_d = int(j_det.shape[1])
    if p_f + p_d == 0:
        raise ValueError("c_flux and c_det_other have no positive eigenvalues on the active subspace")

    j_aug = np.hstack([j_flux, j_det])
    profile = build_woodbury_profile(
        cs_arr,
        j_aug,
        mc_var_scale=mc_var_scale,
        diag_floor=diag_floor,
        c_nonlin=rem_flux_diag + rem_det_diag,
        shape_projector=shape_projector,
    )
    k_nu_inv = spd_inverse(profile.k_nu)
    info: Dict[str, Any] = {
        "n_flux": int(p_f),
        "n_det": int(p_d),
        "j_flux": j_flux,
        "j_det": j_det,
        "rem_flux_diag": rem_flux_diag,
        "rem_det_diag": rem_det_diag,
        "nu_op_flux": profile.nu_op[:p_f],
        "nu_op_det": profile.nu_op[p_f:],
        "k_nu_inv": k_nu_inv,
    }
    return profile, info


def build_opaque_woodbury_from_total(
    c_tot: np.ndarray,
    *,
    k_factors: Optional[int] = None,
    n_iter: int = 12,
    min_uniqueness_frac: float = 0.05,
    mc_var_scale: float = 0.0,
    diag_floor: float = 1e-8,
    shape_projector: Optional[np.ndarray] = None,
) -> WoodburyProfile:
    """Build an opaque-release Woodbury profile from a SINGLE total covariance C_tot (zero C_stat, zero J_det).

    Note: Across 164 outers, single-matrix ``opaque_total_fa`` degrades on non-sibling targets
    (``NUWRO25h`` truth cov ``8.6%``). Always prefer separated ``(C_stat, C_syst)`` via
    ``build_opaque_woodbury_from_split`` whenever available.
    """
    ct = 0.5 * (np.asarray(c_tot, dtype=np.float64) + np.asarray(c_tot, dtype=np.float64).T)
    if shape_projector is not None:
        p_mat = 0.5 * (np.asarray(shape_projector, dtype=np.float64) + np.asarray(shape_projector, dtype=np.float64).T)
        ev_p, u_p = np.linalg.eigh(p_mat)
        u_act = u_p[:, ev_p > 0.5]
        ct_act = 0.5 * (u_act.T @ ct @ u_act + (u_act.T @ ct @ u_act).T)
        diag_act = np.maximum(np.diag(ct_act), float(diag_floor))
        std_act = np.sqrt(diag_act)
        r_mat = ct_act / np.outer(std_act, std_act)
        r_mat = 0.5 * (r_mat + r_mat.T)
        np.fill_diagonal(r_mat, 1.0)
        n_dim = ct_act.shape[0]
        ev_r, _ = np.linalg.eigh(r_mat)
        k = (
            max(1, min(int(np.sum(ev_r > 1.0)), n_dim - 1))
            if k_factors is None
            else max(1, min(int(k_factors), n_dim - 1))
        )
        comm = np.full(n_dim, 1.0 - float(min_uniqueness_frac), dtype=np.float64)
        loadings = np.zeros((n_dim, k), dtype=np.float64)
        for _ in range(int(n_iter)):
            r_red = r_mat.copy()
            np.fill_diagonal(r_red, comm)
            ev, vec = np.linalg.eigh(r_red)
            order = np.argsort(ev)[::-1][:k]
            ev_k = np.maximum(ev[order], 0.0)
            loadings = vec[:, order] * np.sqrt(ev_k)[None, :]
            comm = np.clip(np.sum(loadings ** 2, axis=1), 0.0, 1.0 - float(min_uniqueness_frac))
        psi = np.clip(1.0 - np.sum(loadings ** 2, axis=1), float(min_uniqueness_frac), 1.0)
        j_opaque = u_act @ (std_act[:, None] * loadings)
        c_base_proj = u_act @ np.diag(np.maximum(diag_act * psi, float(diag_floor))) @ u_act.T
        c_base_proj = 0.5 * (c_base_proj + c_base_proj.T)
        return build_woodbury_profile(
            c_base_proj,
            j_opaque,
            mc_var_scale=mc_var_scale,
            diag_floor=diag_floor,
            shape_projector=p_mat,
        )

    diag_ct = np.maximum(np.diag(ct), float(diag_floor))
    std = np.sqrt(diag_ct)
    r_mat = ct / np.outer(std, std)
    r_mat = 0.5 * (r_mat + r_mat.T)
    np.fill_diagonal(r_mat, 1.0)

    ev_r, _ = np.linalg.eigh(r_mat)
    if k_factors is None:
        k = int(np.sum(ev_r > 1.0))
        k = max(1, min(k, ct.shape[0] - 1))
    else:
        k = max(1, min(int(k_factors), ct.shape[0] - 1))

    comm = np.full(ct.shape[0], 1.0 - float(min_uniqueness_frac), dtype=np.float64)
    loadings = np.zeros((ct.shape[0], k), dtype=np.float64)
    for _ in range(int(n_iter)):
        r_red = r_mat.copy()
        np.fill_diagonal(r_red, comm)
        ev, vec = np.linalg.eigh(r_red)
        order = np.argsort(ev)[::-1][:k]
        ev_k = np.maximum(ev[order], 0.0)
        loadings = vec[:, order] * np.sqrt(ev_k)[None, :]
        comm = np.clip(np.sum(loadings ** 2, axis=1), 0.0, 1.0 - float(min_uniqueness_frac))

    psi = np.clip(1.0 - np.sum(loadings ** 2, axis=1), float(min_uniqueness_frac), 1.0)
    j_opaque = std[:, None] * loadings
    c_base_diag = np.diag(np.maximum(diag_ct * psi, float(diag_floor)))
    return build_woodbury_profile(
        c_base_diag,
        j_opaque,
        mc_var_scale=mc_var_scale,
        diag_floor=diag_floor,
        shape_projector=shape_projector,
    )


def build_woodbury_profile(
    c_stat: np.ndarray,
    j_det: np.ndarray,
    *,
    mc_var_scale: float = 0.5,
    diag_floor: float = 1e-8,
    c_nonlin: Optional[np.ndarray] = None,
    nu_prior_precision: Optional[np.ndarray] = None,
    shape_projector: Optional[np.ndarray] = None,
) -> WoodburyProfile:
    """Construct an exact Woodbury profiled precision matrix and nuisance operator.

    When ``shape_projector`` (``P``, symmetric idempotent projector of shape ``(M, M)``) is
    provided, builds the exact projected Woodbury pseudoinverse ``(P (C_base + J P_nu^{-1} J^T) P)^+``
    on the active subspace of ``P``, matching ``woodbury_gn93.py`` and ``two_tier_t2.py`` to
    machine precision and reporting active-subspace ``cond(P C_base P)`` and ``cond(P C_wood P)``.
    """
    j = np.asarray(j_det, dtype=np.float64)
    if j.ndim != 2:
        raise ValueError(f"j_det must be 2-D (M, P), got shape {j.shape}")
    m, p = j.shape

    c_base = regularize_stat_cov(c_stat, mc_var_scale=mc_var_scale, diag_floor=diag_floor)
    if c_base.shape != (m, m):
        raise ValueError(f"c_stat shape {c_base.shape} incompatible with j_det {j.shape}")
    if c_nonlin is not None:
        cnl = np.asarray(c_nonlin, dtype=np.float64)
        if cnl.ndim == 1:
            cnl = np.diag(cnl)
        c_base = c_base + 0.5 * (cnl + cnl.T)

    p_nu = (
        np.eye(p, dtype=np.float64)
        if nu_prior_precision is None
        else np.asarray(nu_prior_precision, dtype=np.float64)
    )
    p_nu = 0.5 * (p_nu + p_nu.T)
    p_nu_inv = spd_inverse(p_nu)

    c_wood = c_base + j @ p_nu_inv @ j.T
    c_wood = 0.5 * (c_wood + c_wood.T)

    if shape_projector is None:
        l_base = np.linalg.cholesky(c_base)
        l_inv = np.linalg.solve(l_base, np.eye(m, dtype=np.float64))
        c_base_inv = l_inv.T @ l_inv
        c_base_inv = 0.5 * (c_base_inv + c_base_inv.T)

        c_inv_j = c_base_inv @ j
        k_nu = p_nu + j.T @ c_inv_j
        k_nu = 0.5 * (k_nu + k_nu.T)
        l_nu = np.linalg.cholesky(k_nu)
        k_nu_inv = np.linalg.solve(l_nu.T, np.linalg.solve(l_nu, np.eye(p, dtype=np.float64)))
        k_nu_inv = 0.5 * (k_nu_inv + k_nu_inv.T)

        nu_op = k_nu_inv @ c_inv_j.T
        w_wood = c_base_inv - c_inv_j @ nu_op
        w_wood = 0.5 * (w_wood + w_wood.T)

        ident = np.eye(m, dtype=np.float64)
        rel_err = float(np.linalg.norm(w_wood @ c_wood - ident, ord="fro") / np.linalg.norm(ident, ord="fro"))
        cond_base = float(np.linalg.cond(c_base))
        cond_wood = float(np.linalg.cond(c_wood))
        p_store = None
    else:
        p_mat = np.asarray(shape_projector, dtype=np.float64)
        if p_mat.shape != (m, m):
            raise ValueError(f"shape_projector shape {p_mat.shape} incompatible with ({m}, {m})")
        p_mat = 0.5 * (p_mat + p_mat.T)
        cb_p = p_mat @ c_base @ p_mat
        cb_p = 0.5 * (cb_p + cb_p.T)
        ev_b, u_b = np.linalg.eigh(cb_p)
        keep_b = ev_b > 1e-12 * max(float(ev_b.max()), 1e-30)
        ev_pos = ev_b[keep_b]
        u_pos = u_b[:, keep_b]
        c_base_pinv = (u_pos / ev_pos[None, :]) @ u_pos.T
        c_base_pinv = 0.5 * (c_base_pinv + c_base_pinv.T)

        j_p = p_mat @ j
        c_inv_j = c_base_pinv @ j_p
        k_nu = p_nu + j_p.T @ c_inv_j
        k_nu = 0.5 * (k_nu + k_nu.T)
        l_nu = np.linalg.cholesky(k_nu)
        k_nu_inv = np.linalg.solve(l_nu.T, np.linalg.solve(l_nu, np.eye(p, dtype=np.float64)))
        k_nu_inv = 0.5 * (k_nu_inv + k_nu_inv.T)

        nu_op = k_nu_inv @ c_inv_j.T
        w_wood = c_base_pinv - c_inv_j @ nu_op
        w_wood = 0.5 * (w_wood + w_wood.T)

        cw_p = p_mat @ c_wood @ p_mat
        cw_p = 0.5 * (cw_p + cw_p.T)
        ev_w = np.linalg.eigvalsh(cw_p)
        ev_w_pos = ev_w[ev_w > 1e-12 * max(float(ev_w.max()), 1e-30)]
        cond_base = float(ev_pos.max() / ev_pos.min())
        cond_wood = float(ev_w_pos.max() / ev_w_pos.min())
        rel_err = float(np.linalg.norm(w_wood @ cw_p - p_mat, ord="fro") / max(np.linalg.norm(p_mat, ord="fro"), 1e-30))
        p_store = p_mat

    return WoodburyProfile(
        c_base=c_base,
        c_wood=c_wood,
        w_wood=w_wood,
        nu_op=nu_op,
        k_nu=k_nu,
        j_det=j,
        cond_c_base=cond_base,
        cond_c_wood=cond_wood,
        cond_k_nu=float(np.linalg.cond(k_nu)),
        woodbury_rel_err=rel_err,
        shape_projector=p_store,
    )


def unclipped_signed_percentile_interval(
    boot_values: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[float, float]:
    """Compute unclipped signed-percentile interval [q_{alpha/2}, q_{1-alpha/2}]."""
    vals = np.asarray(boot_values, dtype=np.float64)
    lo = float(np.quantile(vals, 0.5 * alpha))
    hi = float(np.quantile(vals, 1.0 - 0.5 * alpha))
    return lo, hi


def classify_susceptibility(
    chi_ratio: float,
    prior_threshold: float = 0.50,
    data_threshold: float = 0.43,
) -> str:
    """Tag an observable by its fixed-constraint susceptibility chi_{G|F} / Var(G)."""
    if chi_ratio > prior_threshold:
        return "prior-dominated"
    if chi_ratio <= data_threshold:
        return "data-constrained"
    return "partially-constrained"


def profile_summary(profile: WoodburyProfile) -> Dict[str, float]:
    """Return compact JSON-serializable diagnostics for run receipts."""
    return {
        "n_bins": int(profile.c_base.shape[0]),
        "n_nuisance": int(profile.j_det.shape[1]),
        "shape_projected": bool(profile.shape_projector is not None),
        "cond_c_base": profile.cond_c_base,
        "cond_c_wood": profile.cond_c_wood,
        "cond_k_nu": profile.cond_k_nu,
        "woodbury_rel_err": profile.woodbury_rel_err,
    }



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
# 4. Correlation projection, unfolding floors, whitened NLL and Kish MC covariance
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


# Public names for the equilibrated primitives (private spellings kept for internal callers).
equilibrated_cholesky_factor = _equilibrated_cholesky_factor
equilibrated_solve_with_factor = _equilibrated_solve_with_factor
equilibrated_solve = _equilibrated_solve
equilibrated_inv = _equilibrated_inv
build_equilibrated_whitener = _build_equilibrated_whitener
cap_flux_jacobian_in_whitened_space = _cap_flux_jacobian_in_whitened_space
extract_partition_eigenfactors = _extract_partition_eigenfactors
