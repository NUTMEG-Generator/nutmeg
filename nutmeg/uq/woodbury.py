"""Explicit (theta, nu) Woodbury nuisance profiling, C_nonlin regularization, and T2 helpers.

Implements the promoted mathematical primitives for T2 UQ:
  1. Regularized statistical covariance:
       C_stat_reg = C_stat + mc_var_scale * diag(max(diag(C_stat), diag_floor))
     Restores exact full rank on overlapping histogram banks (e.g., 390 -> 421 on mx1), cutting
     base conditioning to ``cond(P C_stat_reg P) = 4.15e3`` and profiled conditioning to
     ``cond(P C_wood P) = 6.1-8.2e6`` (~500-660x vs empirical black-box c8k's ``4.06e9``).
     Use ``mc_var_scale_from_bank(c_bank, c_stat, shape_projector=P)`` to derive the exact
     finite-MC-bank ESS scale dynamically (e.g. ``3.07`` on 49k 80-D proxy, ``0.42-0.46`` on
     Real-M2 968k stratified pool) rather than relying blindly on heuristic ``0.5``.
  2. Optional diagonal or rank-k + diagonal nonlinear detector residual variance:
       C_nonlin = Cov(R_det(nu) - J_det @ nu)
     Captures finite-amplitude detector threshold-migration nonlinearity without inheriting
     black-box c8k's ill-conditioned cross-bin lever arms.
  3. Exact Woodbury profiled precision & closed-form nuisance recovery (with optional shape
     projector ``P`` for exact parity with ``woodbury_gn93.py`` and ``two_tier_t2.py``):
       min_nu [ 0.5 (r - J nu)^T C_base^{-1} (r - J nu) + 0.5 ||nu||^2 ]
     => nu_hat(r) = (I + J^T C_base^{-1} J)^{-1} J^T C_base^{-1} r   (r = Data - Model)
     => W_wood    = (P (C_base + J J^T) P)^+                          (P = I when unprojected)
  4. Explicit residual sign convention support in ``profile_nu`` (``'data_minus_model'`` default
     matching ``woodbury_gn93.py`` vs ``'model_minus_data'`` matching ``two_tier_t2.py``).
  5. Unclipped signed-percentile T2 intervals and automatic stat-mech susceptibility tagging.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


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
    k_inv_raw = np.linalg.inv(profile.k_nu)
    k_nu_inv = 0.5 * (k_inv_raw + k_inv_raw.T)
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
    p_nu_inv = np.linalg.inv(p_nu)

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
