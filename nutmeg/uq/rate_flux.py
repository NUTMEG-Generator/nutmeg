"""Rate + shape cross-section spline model, shared BNB flux basis, and same-beamline UQ transfer.

Implements the Track-1 mathematical primitives coupling ``m2_multichan`` event-shape generation
to physical absolute cross sections (``10^{-38} cm^2 / Ar``), explicit flux nuisance profiling,
and shared-beamline cross-covariance propagation (e.g. MicroBooNE ``2609.40237 -> 2402.19216``):

  1. ``BLogSplineRateModel``:
     Models total inclusive cross section on an incoming energy grid ``E_b in [0.2, 9.0) GeV``:
       log sigma_tot(E_b; z', theta_C, theta_rate)
         = log(2 M_T p_C(s(E_b) | z', theta_C)) + ell_{sigma,0}(E_b; z'_white) + delta_rate(E_b; theta_rate)
     with smooth C^infty RKHS kernel interpolation across base-world residual curves in
     Fisher-whitened ``z'`` space, smooth sub-0.2 GeV BNB tail fraction interpolation, and
     Unified Option-2 orthogonal log-E cubic B-spline modes (generalizing Option 1 ``K=1`` and
     strict ``z'``-manifold ``K=0``).

  2. ``BNBSharedFluxBasis``:
     Low-rank fractional BNB energy-flux basis ``Psi_BNB(E_b)`` (constant + shifted Legendre
     polynomials in ``log E_b``) calibrated from ``2609.40237`` ``Cov_Flux + Cov_POT`` so any
     same-beamline target experiment with bin-by-energy density ``H_target`` (or 1-mode scale
     fallback ``sigma_rel_flux * y_target``) inherits aligned ``J_flux_target`` columns.

  3. ``compute_same_beamline_transfer_cov``:
     Manifestly positive-definite 4-term cross-covariance propagation for both Mode A
     (standalone generator ``nu_flux = 0``) and Mode B (beamline-calibrated shift
     ``+rho_beam * J_{f,tgt} * nu_hat_{flux,tr}``), plus ``rho_beam = 0`` naive ablation,
     scored via equilibrated Cholesky ``C_exp^{-1/2}`` whitening for exact ``GL(d)`` invariance
     even at ``kappa(C_exp) ~ 10^{14}``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import numpy as np

from nutmeg.uq.woodbury import _extract_partition_eigenfactors

AR40_MASS_GEV_DEFAULT: float = 37.21552658081055


def _eval_clamped_bspline_basis(u: np.ndarray, n_basis: int, degree: int) -> np.ndarray:
    """Evaluate ``n_basis`` clamped B-spline basis functions of ``degree`` on ``u in [0, 1]``.

    Uses exact Cox-de Boor recursion with clamped boundary knots ``[0]*(p+1) + interior + [1]*(p+1)``
    and exact right-endpoint closure at ``u == 1.0`` so ``sum_k B_{b,k} == 1`` to machine precision.
    """
    x = np.clip(np.asarray(u, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n_pts = int(x.size)
    k_tot = int(n_basis)
    p = int(degree)
    if k_tot < p + 1:
        raise ValueError(f"n_basis={k_tot} must be >= degree + 1 = {p + 1}")
    n_int = k_tot - p - 1
    if n_int > 0:
        interior = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)[1:-1]
    else:
        interior = np.empty(0, dtype=np.float64)
    knots = np.concatenate(
        [np.zeros(p + 1, dtype=np.float64), interior, np.ones(p + 1, dtype=np.float64)]
    )

    # Degree-0 piecewise indicators on [knots[i], knots[i+1]), including right endpoint u == 1
    b_mat = np.zeros((n_pts, k_tot + p), dtype=np.float64)
    for i in range(k_tot + p):
        lo, hi = knots[i], knots[i + 1]
        if hi > lo:
            in_span = (x >= lo) & (x < hi)
            b_mat[:, i] = np.where(in_span, 1.0, 0.0)
    # Right-endpoint closure: last non-zero knot span gets u == 1.0
    right_mask = x >= 1.0 - 1e-15
    if np.any(right_mask):
        last_valid = int(np.max(np.flatnonzero(knots[1:] > knots[:-1])))
        b_mat[right_mask, :] = 0.0
        b_mat[right_mask, last_valid] = 1.0

    for d in range(1, p + 1):
        n_cur = k_tot + p - d
        b_next = np.zeros((n_pts, n_cur), dtype=np.float64)
        for i in range(n_cur):
            d1 = knots[i + d] - knots[i]
            d2 = knots[i + d + 1] - knots[i + 1]
            t1 = ((x - knots[i]) / d1) * b_mat[:, i] if d1 > 0.0 else 0.0
            t2 = ((knots[i + d + 1] - x) / d2) * b_mat[:, i + 1] if d2 > 0.0 else 0.0
            b_next[:, i] = t1 + t2
        b_mat = b_next
    return b_mat


def _second_diff_matrix(n: int) -> np.ndarray:
    """Build discrete second-difference operator ``D_2`` of shape ``(max(n-2, 1), n)``."""
    if n >= 3:
        d2 = np.zeros((n - 2, n), dtype=np.float64)
        idx = np.arange(n - 2)
        d2[idx, idx] = 1.0
        d2[idx, idx + 1] = -2.0
        d2[idx, idx + 2] = 1.0
        return d2
    if n == 2:
        return np.array([[-1.0, 1.0]], dtype=np.float64)
    return np.zeros((1, max(n, 1)), dtype=np.float64)


class BLogSplineRateModel:
    """Smooth world-anchored cross-section model + orthogonal log-E B-spline rate/shape basis.

    Models ``log sigma_tot(E_b)`` in units of ``10^{-38} cm^2 / Ar`` as:
        log sigma_tot(E_b; z', theta_C, theta_rate)
            = log(2 M_T p_C(s(E_b) | z', theta_C))
              + ell_{sigma,0}(E_b; z'_white)
              + delta_rate(E_b; theta_rate)

    Defaults to dipole-free ``C^1`` Matern-3/2 world interpolation (``kernel_kind='matern32'``,
    ``ell = 0.35 * median_dist``, ``kernel_ridge = 1e-3``) and supports ``lock_norm_offset=True``
    to gauge-lock ``theta_rate[0] == 0.0`` when training or adapting on normalized shape-only data.
    """

    def __init__(
        self,
        e_grid_gev: np.ndarray,
        z_worlds_white: np.ndarray,
        log_sigma_worlds_1e38: np.ndarray,
        log_2mt_ps_worlds: np.ndarray,
        *,
        n_knots: int = 5,
        norm_prior_sd: Optional[float] = None,
        shape_prior_sd: float = 0.08,
        shape_smooth_weight: float = 4.0,
        kernel_kind: str = "matern32",
        kernel_ell: Optional[float] = None,
        kernel_ridge: Optional[float] = None,
        sub02_tail_frac_worlds: Optional[np.ndarray] = None,
        include_sub02_tail: bool = True,
        lock_norm_offset: bool = False,
        e_lo_gev: Optional[float] = None,
    ) -> None:
        e_grid = np.asarray(e_grid_gev, dtype=np.float64).reshape(-1)
        if e_grid.size == 0 or np.any(e_grid <= 0.0):
            raise ValueError("e_grid_gev must be a non-empty 1-D array of positive energies in GeV")
        zw = np.asarray(z_worlds_white, dtype=np.float64)
        if zw.ndim != 2 or zw.shape[0] < 1 or zw.shape[1] < 1:
            raise ValueError(f"z_worlds_white must have shape (W, D_z), got {zw.shape}")
        lsig = np.asarray(log_sigma_worlds_1e38, dtype=np.float64)
        lps = np.asarray(log_2mt_ps_worlds, dtype=np.float64)
        n_w, d_z = int(zw.shape[0]), int(zw.shape[1])
        b_len = int(e_grid.size)
        if lsig.shape != (n_w, b_len) or lps.shape != (n_w, b_len):
            raise ValueError(
                f"Expected log_sigma_worlds_1e38 and log_2mt_ps_worlds of shape {(n_w, b_len)}, "
                f"got {lsig.shape} and {lps.shape}"
            )
        k_knots = int(n_knots)
        if k_knots < 0:
            raise ValueError(f"n_knots must be >= 0, got {n_knots!r}")
        if k_knots >= 2 and b_len < k_knots:
            raise ValueError(f"e_grid_gev length B={b_len} must be >= n_knots={k_knots}")

        kind = str(kernel_kind).strip().lower()
        if kind not in ("matern32", "gaussian"):
            raise ValueError(f"Unsupported kernel_kind={kernel_kind!r}; expected 'matern32' or 'gaussian'")
        ridge_val = (1e-3 if kind == "matern32" else 1e-4) if kernel_ridge is None else float(kernel_ridge)
        if ridge_val < 0.0:
            raise ValueError(f"kernel_ridge must be >= 0, got {kernel_ridge!r}")

        self.e_grid_gev = e_grid.copy()
        self.e_lo_gev: Optional[float] = float(e_lo_gev) if e_lo_gev is not None else None
        self.z_worlds_white = zw.copy()
        self.log_sigma_worlds_1e38 = lsig.copy()
        self.log_2mt_ps_worlds = lps.copy()
        self.delta_worlds = lsig - lps  # (W, B)
        self.n_worlds = n_w
        self.z_dim = d_z
        self.n_bins = b_len
        self.n_knots = k_knots
        self.kernel_kind = kind
        # When model energy support reaches down to muon production threshold (e_lo <= 0.11 GeV),
        # there is no missing sub-support BNB tail and sub02_tail_frac is identically 0.0.
        covers_muon_threshold = (
            (self.e_lo_gev is not None and self.e_lo_gev <= 0.11 + 1e-6)
            or (self.e_lo_gev is None and float(np.min(e_grid)) <= 0.135)
        )
        self.include_sub02_tail = bool(include_sub02_tail) and (not covers_muon_threshold)
        self.lock_norm_offset = bool(lock_norm_offset)

        # Pairwise Euclidean distances in z_worlds_white for default kernel_ell
        diff_ww = zw[:, None, :] - zw[None, :, :]
        sq_ww = np.sum(diff_ww * diff_ww, axis=-1)
        dists_ww = np.sqrt(np.maximum(sq_ww, 0.0))
        if kernel_ell is None:
            tri_i, tri_j = np.triu_indices(n_w, k=1)
            dists = dists_ww[tri_i, tri_j]
            pos_dists = dists[dists > 1e-12]
            med_dist = float(np.median(pos_dists)) if pos_dists.size > 0 else 1.0
            ell_val = (0.35 * med_dist) if kind == "matern32" else med_dist
        else:
            ell_val = float(kernel_ell)
        if ell_val <= 0.0:
            raise ValueError(f"kernel_ell must be strictly positive, got {ell_val!r}")
        self.kernel_ell = ell_val
        self.kernel_ridge = ridge_val

        # Centered RKHS interpolant: ell0(z) = delta_mean + k(z)^T C_coef
        if kind == "matern32":
            s_ww = math.sqrt(3.0) * dists_ww / ell_val
            k_ww = (1.0 + s_ww) * np.exp(-s_ww)
        else:
            k_ww = np.exp(-0.5 * sq_ww / (ell_val * ell_val))
        k_reg = k_ww + self.kernel_ridge * np.eye(n_w, dtype=np.float64)
        self._delta_mean = np.mean(self.delta_worlds, axis=0)  # (B,)
        self._c_coef = np.linalg.solve(k_reg, self.delta_worlds - self._delta_mean[None, :])  # (W, B)

        # Smooth RKHS interpolant for sub-0.2 GeV tail fraction
        if sub02_tail_frac_worlds is not None:
            tw = np.asarray(sub02_tail_frac_worlds, dtype=np.float64).reshape(-1)
            if tw.shape != (n_w,):
                raise ValueError(f"sub02_tail_frac_worlds must have shape ({n_w},), got {tw.shape}")
            tw_clamped = np.maximum(tw, 0.0)
            self.sub02_tail_frac_worlds: Optional[np.ndarray] = tw_clamped
            self._tail_mean = float(np.mean(tw_clamped))
            self._tail_coef: Optional[np.ndarray] = np.linalg.solve(k_reg, tw_clamped - self._tail_mean)
        else:
            self.sub02_tail_frac_worlds = None
            self._tail_mean = 0.0
            self._tail_coef = None

        # Prior scales & basis construction for K = 0, 1, >=2
        world_norm_sd = float(np.std(np.mean(self.delta_worlds, axis=1)))
        sig_norm = max(world_norm_sd, 0.15) if norm_prior_sd is None else float(norm_prior_sd)
        if sig_norm <= 0.0:
            raise ValueError(f"norm_prior_sd must be positive, got {sig_norm!r}")
        sig_shape = float(shape_prior_sd)
        if sig_shape <= 0.0:
            raise ValueError(f"shape_prior_sd must be positive, got {sig_shape!r}")
        smooth_w = float(shape_smooth_weight)
        if smooth_w < 0.0:
            raise ValueError(f"shape_smooth_weight must be >= 0, got {smooth_w!r}")

        self.norm_prior_sd = sig_norm
        self.shape_prior_sd = sig_shape
        self.shape_smooth_weight = smooth_w

        if k_knots == 0:
            self.basis_matrix = np.zeros((b_len, 0), dtype=np.float64)
            self.shape_basis = np.zeros((b_len, 0), dtype=np.float64)
            self.roughness_matrix = np.zeros((0, 0), dtype=np.float64)
            self.prior_precision = np.zeros((0, 0), dtype=np.float64)
            self.prior_cov = np.zeros((0, 0), dtype=np.float64)
        elif k_knots == 1:
            self.basis_matrix = np.ones((b_len, 1), dtype=np.float64)
            self.shape_basis = np.zeros((b_len, 0), dtype=np.float64)
            self.roughness_matrix = np.zeros((0, 0), dtype=np.float64)
            self.prior_precision = np.array([[1.0 / (sig_norm * sig_norm)]], dtype=np.float64)
            self.prior_cov = np.array([[sig_norm * sig_norm]], dtype=np.float64)
        else:
            log_e = np.log(self.e_grid_gev)
            lo_le = float(np.min(log_e))
            hi_le = float(np.max(log_e))
            u_grid = (log_e - lo_le) / max(hi_le - lo_le, 1e-12)
            deg = min(3, k_knots - 1)
            s_raw = _eval_clamped_bspline_basis(u_grid, n_basis=k_knots, degree=deg)  # (B, K)

            # Project out 1_B and orthonormalize so (1/B) B_perp^T B_perp == I_{K-1} and 1_B^T B_perp == 0
            s_perp = s_raw - np.mean(s_raw, axis=0, keepdims=True)
            u_svd, sv, _ = np.linalg.svd(s_perp / math.sqrt(float(b_len)), full_matrices=False)
            n_sh = k_knots - 1
            if sv.size < n_sh or sv[n_sh - 1] <= 1e-12 * max(float(sv[0]), 1e-30):
                raise ValueError(
                    f"Degenerate log-E B-spline shape basis on e_grid_gev (singular values={sv[:n_sh]})"
                )
            q0 = u_svd[:, :n_sh]
            q0 = q0 - np.mean(q0, axis=0, keepdims=True)
            q0, _ = np.linalg.qr(q0)
            q0 = q0 - np.mean(q0, axis=0, keepdims=True)
            q0, _ = np.linalg.qr(q0)
            q0 = q0 * math.sqrt(float(b_len))  # (1/B) q0^T q0 == I_{K-1}

            # Order shape modes from smoothest to wiggliest via discrete roughness R = (D_2 B_perp)^T (D_2 B_perp)
            d2 = _second_diff_matrix(b_len)
            r0 = (d2 @ q0).T @ (d2 @ q0)
            r0 = 0.5 * (r0 + r0.T)
            _, vec_r = np.linalg.eigh(r0)
            b_perp = q0 @ vec_r  # (B, K-1)
            for j in range(n_sh):
                col = b_perp[:, j]
                slope = float(col[-1] - col[0])
                if abs(slope) > 1e-12:
                    if slope < 0.0:
                        b_perp[:, j] = -col
                else:
                    idx_m = int(np.argmax(np.abs(col)))
                    if col[idx_m] < 0.0:
                        b_perp[:, j] = -col

            r_mat = (d2 @ b_perp).T @ (d2 @ b_perp)
            r_mat = 0.5 * (r_mat + r_mat.T)
            mean_rough = max(float(np.trace(r_mat)) / float(n_sh), 1e-12)
            p_shape = (1.0 / (sig_shape * sig_shape)) * (
                np.eye(n_sh, dtype=np.float64) + smooth_w * (r_mat / mean_rough)
            )
            p_shape = 0.5 * (p_shape + p_shape.T)

            p_rate = np.zeros((k_knots, k_knots), dtype=np.float64)
            p_rate[0, 0] = 1.0 / (sig_norm * sig_norm)
            p_rate[1:, 1:] = p_shape
            c_rate = np.linalg.inv(p_rate)
            c_rate = 0.5 * (c_rate + c_rate.T)

            self.shape_basis = b_perp
            self.roughness_matrix = r_mat
            self.basis_matrix = np.column_stack([np.ones(b_len, dtype=np.float64), b_perp])
            self.prior_precision = p_rate
            self.prior_cov = c_rate

    @property
    def c_coef(self) -> np.ndarray:
        """Return copy of RKHS world interpolation coefficients ``(W, B)``."""
        return self._c_coef.copy()

    @property
    def active_theta_mask(self) -> np.ndarray:
        """Boolean mask ``(K,)`` of free ``theta_rate`` coordinates (locks index 0 when ``lock_norm_offset``)."""
        mask = np.ones(self.n_knots, dtype=bool)
        if self.lock_norm_offset and self.n_knots >= 1:
            mask[0] = False
        return mask

    def project_theta_rate(self, theta_rate: Optional[np.ndarray] = None) -> np.ndarray:
        """Return ``theta_rate`` with ``theta_rate[0] = 0.0`` enforced when ``lock_norm_offset=True``."""
        return self._coerce_theta_rate(theta_rate)

    @classmethod
    def from_world_rates_npz(
        cls,
        world_rates_source: str | Path | Mapping[str, Any],
        z_worlds_white: np.ndarray,
        *,
        n_knots: int = 5,
        norm_prior_sd: Optional[float] = None,
        shape_prior_sd: float = 0.08,
        shape_smooth_weight: float = 4.0,
        kernel_kind: str = "matern32",
        kernel_ell: Optional[float] = None,
        kernel_ridge: Optional[float] = None,
        include_sub02_tail: bool = True,
        lock_norm_offset: bool = False,
        positive_flux_only: bool = False,
        e_lo_gev: Optional[float] = None,
    ) -> "BLogSplineRateModel":
        """Construct ``BLogSplineRateModel`` directly from ``m2_159M_step100k_world_rates.npz``."""
        if isinstance(world_rates_source, (str, Path)):
            with np.load(world_rates_source, allow_pickle=True) as npz:
                data = {k: npz[k] for k in npz.files}
        else:
            data = dict(world_rates_source)

        e_key = next(
            (k for k in ("e_bnb_mid_gev", "e_grid_gev", "bnb_e_mid") if k in data),
            None,
        )
        if e_key is None:
            raise KeyError(f"Could not find energy grid key in world_rates_source keys={sorted(data)}")
        e_grid = np.asarray(data[e_key], dtype=np.float64)

        if "log_sigma_worlds_1e38" in data:
            lsig = np.asarray(data["log_sigma_worlds_1e38"], dtype=np.float64)
        elif "sigma_tot_worlds_bnb_grid_1e38" in data:
            lsig = np.log(np.maximum(np.asarray(data["sigma_tot_worlds_bnb_grid_1e38"], dtype=np.float64), 1e-30))
        elif "sigma_worlds_1e38" in data:
            lsig = np.log(np.maximum(np.asarray(data["sigma_worlds_1e38"], dtype=np.float64), 1e-30))
        else:
            raise KeyError(f"Could not find world cross-section curve key in {sorted(data)}")

        lps_key = next(
            (k for k in ("log_2mt_ps_ema_bnb_grid", "log_2mt_ps_worlds") if k in data),
            None,
        )
        if lps_key is None:
            raise KeyError(f"Could not find log_2mt_ps key in {sorted(data)}")
        lps = np.asarray(data[lps_key], dtype=np.float64)

        if positive_flux_only and "positive_flux_mask_02_90" in data:
            pos_mask = np.asarray(data["positive_flux_mask_02_90"], dtype=bool).reshape(-1)
            e_grid = e_grid[pos_mask]
            lsig = lsig[:, pos_mask]
            lps = lps[:, pos_mask]

        tail = (
            np.asarray(data["sub02_tail_frac_worlds"], dtype=np.float64)
            if "sub02_tail_frac_worlds" in data
            else None
        )
        e_lo_resolved = (
            float(e_lo_gev)
            if e_lo_gev is not None
            else (float(np.asarray(data["e_lo_gev"]).reshape(-1)[0]) if "e_lo_gev" in data else None)
        )
        return cls(
            e_grid_gev=e_grid,
            z_worlds_white=z_worlds_white,
            log_sigma_worlds_1e38=lsig,
            log_2mt_ps_worlds=lps,
            n_knots=n_knots,
            norm_prior_sd=norm_prior_sd,
            shape_prior_sd=shape_prior_sd,
            shape_smooth_weight=shape_smooth_weight,
            kernel_kind=kernel_kind,
            kernel_ell=kernel_ell,
            kernel_ridge=kernel_ridge,
            sub02_tail_frac_worlds=tail,
            include_sub02_tail=include_sub02_tail,
            lock_norm_offset=lock_norm_offset,
            e_lo_gev=e_lo_resolved,
        )

    def _kernel_vec_and_grad(self, z_white: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        z = np.asarray(z_white, dtype=np.float64).reshape(-1)
        if z.shape != (self.z_dim,):
            raise ValueError(f"z_white must have shape ({self.z_dim},), got {z.shape}")
        diff = self.z_worlds_white - z[None, :]  # (W, D_z)
        inv_ell2 = 1.0 / (self.kernel_ell * self.kernel_ell)
        sq = np.sum(diff * diff, axis=1)
        if self.kernel_kind == "matern32":
            d = np.sqrt(np.maximum(sq, 0.0))
            s = math.sqrt(3.0) * d / self.kernel_ell
            exp_ms = np.exp(-s)
            k_vec = (1.0 + s) * exp_ms  # (W,)
            # Exact analytic dk/dz = -(3 / ell^2) * exp(-sqrt(3)*d/ell) * (z - z_w) (smooth & finite at d=0!)
            dk_dz = (3.0 * inv_ell2) * exp_ms[:, None] * diff  # (W, D_z)
        else:
            k_vec = np.exp(-0.5 * sq * inv_ell2)  # (W,)
            dk_dz = k_vec[:, None] * (diff * inv_ell2)  # (W, D_z)
        return k_vec, dk_dz

    def ell0_and_grad(self, z_white: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate world-interpolated baseline ``ell_{sigma,0}(E_b; z_white)`` and ``d_ell0_dz_white``."""
        k_vec, dk_dz = self._kernel_vec_and_grad(z_white)
        ell0_b = self._delta_mean + k_vec @ self._c_coef  # (B,)
        d_ell0_dz = self._c_coef.T @ dk_dz  # (B, D_z)
        return ell0_b, d_ell0_dz

    def d_ell0_dz_white(self, z_white: np.ndarray) -> np.ndarray:
        """Return exact analytic Jacobian ``d ell_{sigma,0}(E_b; z_white) / d z_white`` of shape ``(B, D_z)``."""
        _, d_ell0_dz = self.ell0_and_grad(z_white)
        return d_ell0_dz

    def sub02_tail_frac(self, z_white: np.ndarray) -> Tuple[float, np.ndarray]:
        """Return smooth sub-0.2 GeV tail fraction ``(tail_frac >= 0, d_tail_dz_white)``."""
        z = np.asarray(z_white, dtype=np.float64).reshape(-1)
        if z.shape != (self.z_dim,):
            raise ValueError(f"z_white must have shape ({self.z_dim},), got {z.shape}")
        if (not self.include_sub02_tail) or (self._tail_coef is None):
            return 0.0, np.zeros(self.z_dim, dtype=np.float64)
        k_vec, dk_dz = self._kernel_vec_and_grad(z)
        raw = float(self._tail_mean + k_vec @ self._tail_coef)
        if raw <= 0.0:
            return 0.0, np.zeros(self.z_dim, dtype=np.float64)
        grad = self._tail_coef @ dk_dz  # (D_z,)
        return raw, grad

    def _coerce_theta_rate(self, theta_rate: Optional[np.ndarray]) -> np.ndarray:
        if theta_rate is None:
            return np.zeros(self.n_knots, dtype=np.float64)
        th = np.asarray(theta_rate, dtype=np.float64).reshape(-1).copy()
        if th.shape != (self.n_knots,):
            raise ValueError(f"theta_rate must have shape ({self.n_knots},), got {th.shape}")
        if self.lock_norm_offset and self.n_knots >= 1:
            th[0] = 0.0
        return th

    def eval_rate_delta(self, theta_rate: Optional[np.ndarray] = None) -> np.ndarray:
        """Evaluate spline rate+shape offset ``delta_rate(E_b; theta_rate) = B @ theta_rate`` ``(B,)``."""
        th = self._coerce_theta_rate(theta_rate)
        if self.n_knots == 0:
            return np.zeros(self.n_bins, dtype=np.float64)
        return self.basis_matrix @ th

    def eval_offset_and_grads(
        self,
        z_white: np.ndarray,
        theta_rate: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Evaluate ``delta_log_sigma_b = ell_{sigma,0}(z_white) + B @ theta_rate`` and exact derivatives."""
        th = self._coerce_theta_rate(theta_rate)
        ell0_b, d_ell0_dz = self.ell0_and_grad(z_white)
        delta_rate_b = self.basis_matrix @ th if self.n_knots > 0 else np.zeros(self.n_bins, dtype=np.float64)
        tail_f, d_tail_dz = self.sub02_tail_frac(z_white)
        d_delta_dth = self.basis_matrix.copy()
        if self.lock_norm_offset and self.n_knots >= 1:
            d_delta_dth[:, 0] = 0.0
        return {
            "delta_log_sigma_b": ell0_b + delta_rate_b,
            "ell0_b": ell0_b,
            "delta_rate_b": delta_rate_b,
            "d_delta_dz_white": d_ell0_dz,
            "d_delta_dtheta_rate": d_delta_dth,
            "sub02_tail_frac": float(tail_f),
            "d_tail_dz_white": d_tail_dz,
        }

    def prior_penalty_and_grad(
        self,
        theta_rate: Optional[np.ndarray] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Return ``(0.5 * theta^T P_rate theta, P_rate @ theta, P_rate)`` for Gaussian prior regularization."""
        th = self._coerce_theta_rate(theta_rate)
        if self.n_knots == 0:
            return (
                0.0,
                np.zeros(0, dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
            )
        grad = self.prior_precision @ th
        if self.lock_norm_offset and self.n_knots >= 1:
            grad[0] = 0.0
        penalty = 0.5 * float(th @ grad)
        return penalty, grad, self.prior_precision.copy()

    def eval_offset_torch(
        self,
        z_white: "Any",
        theta_rate: Optional["Any"] = None,
    ) -> Dict[str, "Any"]:
        """Differentiable PyTorch evaluation of ``delta_log_sigma_b`` and ``sub02_tail_frac`` in float64."""
        import torch

        zw_t = z_white.double().reshape(self.z_dim) if torch.is_tensor(z_white) else torch.as_tensor(
            z_white, dtype=torch.float64
        ).reshape(self.z_dim)
        dev = zw_t.device
        z_worlds_t = torch.as_tensor(self.z_worlds_white, dtype=torch.float64, device=dev)
        delta_mean_t = torch.as_tensor(self._delta_mean, dtype=torch.float64, device=dev)
        c_coef_t = torch.as_tensor(self._c_coef, dtype=torch.float64, device=dev)

        diff = z_worlds_t - zw_t.unsqueeze(0)  # (W, D_z)
        inv_ell2 = 1.0 / (self.kernel_ell * self.kernel_ell)
        sq = torch.sum(diff * diff, dim=-1)
        if self.kernel_kind == "matern32":
            # Double-where idiom: NaN-free 1st AND 2nd derivatives (create_graph=True) even at z == z_w (sq == 0)!
            sq_pos = sq > 1e-24
            d_safe = torch.sqrt(torch.where(sq_pos, sq, torch.ones_like(sq)))
            s_safe = math.sqrt(3.0) * d_safe / self.kernel_ell
            k_vec = torch.where(sq_pos, (1.0 + s_safe) * torch.exp(-s_safe), 1.0 - 1.5 * inv_ell2 * sq)
        else:
            k_vec = torch.exp(-0.5 * sq * inv_ell2)  # (W,)
        ell0_b = delta_mean_t + k_vec @ c_coef_t  # (B,)

        if self.n_knots > 0 and theta_rate is not None:
            th_t = (
                theta_rate.double().reshape(self.n_knots)
                if torch.is_tensor(theta_rate)
                else torch.as_tensor(theta_rate, dtype=torch.float64, device=dev).reshape(self.n_knots)
            )
            if self.lock_norm_offset and self.n_knots >= 1:
                mask_t = torch.ones(self.n_knots, dtype=torch.float64, device=dev)
                mask_t[0] = 0.0
                th_t = th_t * mask_t
            b_mat_t = torch.as_tensor(self.basis_matrix, dtype=torch.float64, device=dev)
            delta_rate_b = b_mat_t @ th_t
        else:
            delta_rate_b = torch.zeros(self.n_bins, dtype=torch.float64, device=dev)

        if self.include_sub02_tail and self._tail_coef is not None:
            tail_coef_t = torch.as_tensor(self._tail_coef, dtype=torch.float64, device=dev)
            raw_tail = float(self._tail_mean) + torch.sum(k_vec * tail_coef_t)
            tail_f = torch.clamp(raw_tail, min=0.0)
        else:
            tail_f = torch.zeros((), dtype=torch.float64, device=dev)

        return {
            "delta_log_sigma_b": ell0_b + delta_rate_b,
            "ell0_b": ell0_b,
            "delta_rate_b": delta_rate_b,
            "sub02_tail_frac": tail_f,
        }


def eval_bnb_rate_and_probs_torch(
    lp_s: "Any",
    log_phi_de: "Any",
    rate_model: Optional[BLogSplineRateModel] = None,
    z_white: Optional["Any"] = None,
    theta_rate: Optional["Any"] = None,
    *,
    target_mass_gev: float = AR40_MASS_GEV_DEFAULT,
) -> Dict[str, "Any"]:
    """Differentiable PyTorch helper combining ``C.s_head`` ``lp_s`` with ``BLogSplineRateModel``.

    Parameters
    ----------
    lp_s             : ``(B,)`` tensor of ``log p_C(s(E_b) | z', theta_C)`` on the BNB energy grid.
    log_phi_de       : ``(B,)`` tensor of ``log(phi_hat_BNB(E_b) * dE_b)`` (normalized over full BNB flux).
    rate_model       : optional ``BLogSplineRateModel``; when ``None``, falls back to pure ``s_head`` probs.
    z_white          : ``(D_z,)`` Fisher-whitened ``z'`` tensor (required when ``rate_model`` is supplied).
    theta_rate       : optional ``(K,)`` rate/spline parameter tensor.
    target_mass_gev  : target nucleus mass in GeV (default ``40Ar = 37.21552658 GeV``).
    """
    import torch

    lp_s_d = lp_s.double().reshape(-1)
    lphi_de_d = (
        log_phi_de.double().reshape(-1)
        if torch.is_tensor(log_phi_de)
        else torch.as_tensor(log_phi_de, dtype=torch.float64, device=lp_s_d.device).reshape(-1)
    )
    log_2mt = math.log(2.0 * float(target_mass_gev))

    if rate_model is None:
        log_unnorm = lp_s_d + log_2mt + lphi_de_d
        log_z = torch.logsumexp(log_unnorm, dim=0)
        zero_t = torch.zeros((), dtype=torch.float64, device=lp_s_d.device)
        return {
            "log_p_bins": log_unnorm - log_z,
            "log_z_bnb": log_z,
            "log_sigma_bnb_02_90": log_z,
            "log_mean_sigma_tot_1e38": log_z,
            "mean_sigma_tot_1e38": torch.exp(log_z),
            "log_sigma_tot_b_1e38": lp_s_d + log_2mt,
            "delta_log_sigma_b": torch.zeros_like(lp_s_d),
            "sub02_tail_frac": zero_t,
        }

    if z_white is None:
        raise ValueError("z_white must be provided when rate_model is not None")
    off = rate_model.eval_offset_torch(z_white, theta_rate)
    delta_b = off["delta_log_sigma_b"]
    tail_f = off["sub02_tail_frac"]

    log_sigma_b = lp_s_d + log_2mt + delta_b
    log_unnorm = log_sigma_b + lphi_de_d
    log_sigma_02_90 = torch.logsumexp(log_unnorm, dim=0)
    log_p_bins = log_unnorm - log_sigma_02_90
    log_mean_sigma_tot = log_sigma_02_90 + torch.log1p(tail_f)
    mean_sigma_tot = torch.exp(log_mean_sigma_tot)

    return {
        "log_p_bins": log_p_bins,
        "log_z_bnb": log_sigma_02_90,
        "log_sigma_bnb_02_90": log_sigma_02_90,
        "log_mean_sigma_tot_1e38": log_mean_sigma_tot,
        "mean_sigma_tot_1e38": mean_sigma_tot,
        "log_sigma_tot_b_1e38": log_sigma_b,
        "delta_log_sigma_b": delta_b,
        "sub02_tail_frac": tail_f,
    }


def _shifted_legendre_log_energy_basis(e_grid_gev: np.ndarray, n_poly: int = 4) -> np.ndarray:
    """Build shifted Legendre polynomial basis ``[1, P_1(x), ..., P_{p_f-1}(x)]`` in ``log E_b``."""
    e = np.asarray(e_grid_gev, dtype=np.float64).reshape(-1)
    if e.size == 0 or np.any(e <= 0.0):
        raise ValueError("e_grid_gev must be a non-empty 1-D array of positive energies")
    pf = int(n_poly)
    if pf < 1:
        raise ValueError(f"n_poly must be >= 1, got {n_poly!r}")
    le = np.log(e)
    lo, hi = float(np.min(le)), float(np.max(le))
    span = hi - lo
    x = np.zeros_like(le) if span <= 1e-12 else (2.0 * (le - lo) / span - 1.0)

    psi = np.empty((e.size, pf), dtype=np.float64)
    psi[:, 0] = 1.0
    if pf >= 2:
        psi[:, 1] = x
    for deg in range(1, pf - 1):
        psi[:, deg + 1] = ((2 * deg + 1) * x * psi[:, deg] - deg * psi[:, deg - 1]) / float(deg + 1)
    return psi


class BNBSharedFluxBasis:
    """Low-rank fractional BNB energy-flux basis ``Psi_BNB(E_b)`` & cross-experiment Jacobian mapper.

    Represents fractional beamline flux + POT shifts across incoming energy bins ``E_b`` as
    ``delta_Phi(E_b) / Phi(E_b) = (Psi_BNB @ G @ nu_flux)_b`` for ``nu_flux ~ N(0, I_{r_f})``,
    so any experiment on the same BNB beamline with bin-by-energy cross-section density matrix
    ``H_target`` (``sum_b H_{m,b} == y_pred_m``) has aligned flux Jacobian:
        J_{flux,target} = H_target @ (Psi_BNB @ G)   in R^{M_tgt x r_f},
    with exact 1-mode / energy-unresolved fallback ``J_{flux,m} = y_m * G[0, :]``
    (``sigma_{rel,flux} * y_m`` for ``r_f = 1``, matching ``2609.40237``'s ``99.64%`` rank-1 dominance).
    """

    def __init__(
        self,
        e_grid_gev: np.ndarray,
        *,
        n_poly: int = 4,
        loading_g: Optional[np.ndarray] = None,
        sigma_rel_flux: float = 0.07833,
    ) -> None:
        self.e_grid_gev = np.asarray(e_grid_gev, dtype=np.float64).reshape(-1).copy()
        self.psi_bnb = _shifted_legendre_log_energy_basis(self.e_grid_gev, n_poly=n_poly)
        self.n_bins = int(self.e_grid_gev.size)
        self.n_poly = int(self.psi_bnb.shape[1])
        self.sigma_rel_flux = float(sigma_rel_flux)
        if loading_g is None:
            g0 = np.zeros((self.n_poly, 1), dtype=np.float64)
            g0[0, 0] = self.sigma_rel_flux
            self.loading_g = g0
        else:
            g_arr = np.asarray(loading_g, dtype=np.float64)
            if g_arr.ndim == 1:
                g_arr = g_arr[:, None]
            if g_arr.shape[0] != self.n_poly:
                raise ValueError(
                    f"loading_g must have {self.n_poly} rows matching n_poly, got {g_arr.shape}"
                )
            self.loading_g = g_arr.copy()
            if float(np.linalg.norm(self.loading_g[0, :])) > 0.0:
                self.sigma_rel_flux = float(np.linalg.norm(self.loading_g[0, :]))

    @property
    def n_modes(self) -> int:
        return int(self.loading_g.shape[1])

    def energy_flux_factors(self) -> np.ndarray:
        """Return fractional energy-bin flux response ``Psi_BNB @ G`` of shape ``(B, r_f)``."""
        return self.psi_bnb @ self.loading_g

    def fit_from_2609_cov_flux(
        self,
        c_flux_t_2609: np.ndarray,
        m_energy_to_t_2609: Optional[np.ndarray] = None,
        max_modes: int = 4,
        *,
        var_frac: float = 0.9999,
        j_flux_2609: Optional[np.ndarray] = None,
        y_ref_2609: Optional[np.ndarray] = None,
        ridge: float = 1e-4,
    ) -> "BNBSharedFluxBasis":
        """Calibrate loading matrix ``G`` ``(p_f, r_f)`` from ``2609.40237`` flux covariance or Jacobian.

        Parameters
        ----------
        c_flux_t_2609      : ``(M_2609, M_2609)`` flux(+POT) covariance in ``2609`` observable space
                             (or ``(M_2609, r_f)`` flux Jacobian if rectangular).
        m_energy_to_t_2609 : ``(M_2609, B)`` bin-by-energy predicted cross-section matrix satisfying
                             ``sum_b m_energy_to_t_2609[m, b] == y_2609[m]``, OR 1-D ``(M_2609,)``
                             total prediction ``y_2609`` for pure scale calibration.
        max_modes          : maximum number of shared flux modes ``r_f`` to retain (default 4).
        j_flux_2609        : optional explicit ``(M_2609, r_f)`` Jacobian from ``z_tr['woodbury_j_flux']``
                             to guarantee exact column-by-column sign alignment with ``nu_op_flux_train``.
        """
        if j_flux_2609 is not None:
            jf = np.asarray(j_flux_2609, dtype=np.float64)
            if jf.ndim == 1:
                jf = jf[:, None]
            if max_modes is not None and jf.shape[1] > int(max_modes):
                jf = jf[:, : int(max_modes)]
        else:
            cf_in = np.asarray(c_flux_t_2609, dtype=np.float64)
            if cf_in.ndim == 2 and cf_in.shape[0] != cf_in.shape[1]:
                jf = cf_in[:, : int(max_modes)] if max_modes is not None else cf_in.copy()
            else:
                jf, _ = _extract_partition_eigenfactors(
                    cf_in,
                    var_frac=var_frac,
                    max_rank=max_modes,
                    shape_projector=None,
                )

        m_obs, r_f = int(jf.shape[0]), int(jf.shape[1])
        if r_f == 0:
            raise ValueError("No positive flux modes found in c_flux_t_2609")

        if m_energy_to_t_2609 is not None:
            h_mat = np.asarray(m_energy_to_t_2609, dtype=np.float64)
            if h_mat.ndim == 2:
                if h_mat.shape != (m_obs, self.n_bins):
                    raise ValueError(
                        f"m_energy_to_t_2609 shape {h_mat.shape} incompatible with ({m_obs}, {self.n_bins})"
                    )
                a_mat = h_mat @ self.psi_bnb  # (M_2609, p_f)
                ata = a_mat.T @ a_mat
                scale0 = max(float(ata[0, 0]), float(np.trace(ata)) / float(self.n_poly), 1e-30)
                pen_diag = np.full(self.n_poly, float(ridge) * scale0, dtype=np.float64)
                pen_diag[0] = 1e-12 * scale0
                g_fit = np.linalg.solve(ata + np.diag(pen_diag), a_mat.T @ jf)  # (p_f, r_f)
                self.loading_g = g_fit
                y_sum = np.sum(h_mat, axis=1)
                denom = float(np.linalg.norm(y_sum))
                self.sigma_rel_flux = (
                    float(np.linalg.norm(jf[:, 0]) / denom)
                    if denom > 1e-30
                    else float(np.linalg.norm(g_fit[0, :]))
                )
                return self
            if h_mat.ndim == 1:
                y_ref_2609 = h_mat

        if y_ref_2609 is None:
            raise ValueError(
                "Either 2-D m_energy_to_t_2609 (M, B) or 1-D y_ref_2609 (M,) is required to calibrate G"
            )
        y_vec = np.asarray(y_ref_2609, dtype=np.float64).reshape(-1)
        if y_vec.shape != (m_obs,):
            raise ValueError(f"y_ref_2609 shape {y_vec.shape} incompatible with ({m_obs},)")
        y_norm2 = max(float(y_vec @ y_vec), 1e-30)
        g_scale = np.zeros((self.n_poly, r_f), dtype=np.float64)
        g_scale[0, :] = (y_vec @ jf) / y_norm2
        self.loading_g = g_scale
        self.sigma_rel_flux = float(np.linalg.norm(g_scale[0, :]))
        return self

    @classmethod
    def from_2609_cov_flux(
        cls,
        e_grid_gev: np.ndarray,
        c_flux_t_2609: np.ndarray,
        m_energy_to_t_2609: Optional[np.ndarray] = None,
        max_modes: int = 4,
        *,
        n_poly: int = 4,
        var_frac: float = 0.9999,
        j_flux_2609: Optional[np.ndarray] = None,
        y_ref_2609: Optional[np.ndarray] = None,
        ridge: float = 1e-4,
    ) -> "BNBSharedFluxBasis":
        """Convenience constructor calling ``fit_from_2609_cov_flux``."""
        inst = cls(e_grid_gev, n_poly=n_poly)
        return inst.fit_from_2609_cov_flux(
            c_flux_t_2609,
            m_energy_to_t_2609,
            max_modes=max_modes,
            var_frac=var_frac,
            j_flux_2609=j_flux_2609,
            y_ref_2609=y_ref_2609,
            ridge=ridge,
        )

    def build_target_flux_jacobian(
        self,
        h_target: Optional[np.ndarray] = None,
        *,
        y_pred_target: Optional[np.ndarray] = None,
        q_proj: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute induced target flux Jacobian ``J_{flux,target}`` of shape ``(M_tgt, r_f)``.

        When ``h_target`` ``(M_raw, B)`` is supplied (with ``sum_b H_{m,b} = y_pred_m``), returns
        ``H_target @ (Psi_BNB @ G)``; when omitted (or 1-D ``y_pred_target`` is passed), uses the
        exact constant-scale fallback ``y_m * G[0, :]`` (which equals ``sigma_{rel,flux} * y_m`` for
        1-mode calibration). Optional ``q_proj`` ``(M_raw, M_tgt)`` projects ``q_proj.T @ J_raw``.
        """
        if h_target is not None:
            h_arr = np.asarray(h_target, dtype=np.float64)
            if h_arr.ndim == 2:
                if h_arr.shape[1] != self.n_bins:
                    raise ValueError(
                        f"h_target has {h_arr.shape[1]} energy bins, expected {self.n_bins}"
                    )
                j_raw = h_arr @ (self.psi_bnb @ self.loading_g)
            elif h_arr.ndim == 1:
                j_raw = np.outer(h_arr, self.loading_g[0, :])
            else:
                raise ValueError(f"h_target must be 1-D or 2-D, got shape {h_arr.shape}")
        elif y_pred_target is not None:
            y_arr = np.asarray(y_pred_target, dtype=np.float64).reshape(-1)
            j_raw = np.outer(y_arr, self.loading_g[0, :])
        else:
            raise ValueError("Either h_target or y_pred_target must be provided")

        if q_proj is not None:
            qp = np.asarray(q_proj, dtype=np.float64)
            j_raw = qp.T @ j_raw
        return j_raw

    target_flux_jacobian = build_target_flux_jacobian
    __call__ = build_target_flux_jacobian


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


def compute_same_beamline_transfer_cov(
    r_target_standalone: np.ndarray,
    c_exp_target: np.ndarray,
    j_flux_target: np.ndarray,
    c_exp_train: np.ndarray,
    j_flux_train: np.ndarray,
    l_t2_response: np.ndarray,
    nu_op_flux_train: np.ndarray,
    r_train_obs: np.ndarray,
    sigma_t1_target: np.ndarray,
    c_bank_target: Optional[np.ndarray] = None,
    *,
    rho_beam: float = 1.0,
    max_flux_eig_frac: float = 0.98,
    l_t2_train_self: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute manifest-PSD shared-beamline predictive covariance & whitened metrics on external target.

    Evaluates three transfer modes side-by-side:
      - ``naive_uncorrelated``       : ``rho = 0`` (ignores shared BNB beamline -> over-inflates variance)
      - ``mode_a_standalone``        : standalone generator (``nu_flux = 0``) with shared ``rho_beam``
                                       cross-covariance ``-rho_beam (J_{f,tgt} J_{f,tr}^T L^T + L J_{f,tr} J_{f,tgt}^T)``
      - ``mode_b_beamline_calibrated``: shifts central target prediction by ``+rho_beam J_{f,tgt} nu_hat_{flux,tr}``
                                       (``nu_hat_{flux,tr} = nu_op_flux_train @ r_train_obs``) with total
                                       linear response ``L_B = L_{T_2} + rho_beam J_{f,tgt} nu_op_flux_train``.
    """
    rho = float(rho_beam)
    if abs(rho) > 1.0 + 1e-12:
        raise ValueError(f"rho_beam must lie in [-1, 1], got {rho_beam!r}")
    rho = float(np.clip(rho, -1.0, 1.0))

    max_frac = float(max_flux_eig_frac)
    if not (0.0 < max_frac < 1.0):
        raise ValueError(f"max_flux_eig_frac must lie strictly in (0, 1), got {max_flux_eig_frac!r}")

    r_tgt = np.asarray(r_target_standalone, dtype=np.float64).reshape(-1)
    r_tr = np.asarray(r_train_obs, dtype=np.float64).reshape(-1)
    ce_tgt = 0.5 * (np.asarray(c_exp_target, dtype=np.float64) + np.asarray(c_exp_target, dtype=np.float64).T)
    ce_tr = 0.5 * (np.asarray(c_exp_train, dtype=np.float64) + np.asarray(c_exp_train, dtype=np.float64).T)
    m_tgt = int(r_tgt.size)
    m_tr = int(r_tr.size)
    if ce_tgt.shape != (m_tgt, m_tgt):
        raise ValueError(f"c_exp_target shape {ce_tgt.shape} incompatible with r_target_standalone ({m_tgt},)")
    if ce_tr.shape != (m_tr, m_tr):
        raise ValueError(f"c_exp_train shape {ce_tr.shape} incompatible with r_train_obs ({m_tr},)")

    l_t2 = np.asarray(l_t2_response, dtype=np.float64)
    if l_t2.shape != (m_tgt, m_tr):
        raise ValueError(f"l_t2_response shape {l_t2.shape} incompatible with ({m_tgt}, {m_tr})")

    jf_tgt_in = np.asarray(j_flux_target, dtype=np.float64)
    if jf_tgt_in.ndim == 1:
        jf_tgt_in = jf_tgt_in[:, None]
    jf_tr_in = np.asarray(j_flux_train, dtype=np.float64)
    if jf_tr_in.ndim == 1:
        jf_tr_in = jf_tr_in[:, None]
    r_f = int(jf_tgt_in.shape[1])
    if jf_tgt_in.shape != (m_tgt, r_f) or jf_tr_in.shape != (m_tr, r_f):
        raise ValueError(
            f"Incompatible flux Jacobian shapes: j_flux_target={jf_tgt_in.shape}, j_flux_train={jf_tr_in.shape}"
        )

    nu_op_f = np.asarray(nu_op_flux_train, dtype=np.float64)
    if nu_op_f.ndim == 1:
        nu_op_f = nu_op_f[None, :]
    if nu_op_f.shape != (r_f, m_tr):
        raise ValueError(f"nu_op_flux_train shape {nu_op_f.shape} incompatible with ({r_f}, {m_tr})")

    sig_t1 = 0.5 * (np.asarray(sigma_t1_target, dtype=np.float64) + np.asarray(sigma_t1_target, dtype=np.float64).T)
    if sig_t1.shape != (m_tgt, m_tgt):
        raise ValueError(f"sigma_t1_target shape {sig_t1.shape} incompatible with ({m_tgt}, {m_tgt})")
    if c_bank_target is None:
        c_bank = np.zeros((m_tgt, m_tgt), dtype=np.float64)
    else:
        c_bank = 0.5 * (np.asarray(c_bank_target, dtype=np.float64) + np.asarray(c_bank_target, dtype=np.float64).T)
        if c_bank.shape != (m_tgt, m_tgt):
            raise ValueError(f"c_bank_target shape {c_bank.shape} incompatible with ({m_tgt}, {m_tgt})")

    # Build GL(d)-safe equilibrated whiteners for target and train experimental covariances
    wv_tgt, _, wm_tgt, logdet_exp_tgt = _build_equilibrated_whitener(ce_tgt)
    wv_tr, unwhiten_tr, _, _ = _build_equilibrated_whitener(ce_tr)

    jf_tgt, jfw_tgt, max_eig_tgt_raw, max_eig_tgt_cap = _cap_flux_jacobian_in_whitened_space(
        jf_tgt_in, wv_tgt, max_frac
    )
    jf_tr, jfw_tr, max_eig_tr_raw, max_eig_tr_cap = _cap_flux_jacobian_in_whitened_space(
        jf_tr_in, wv_tr, max_frac
    )

    c_indep_tgt = 0.5 * ((ce_tgt - jf_tgt @ jf_tgt.T) + (ce_tgt - jf_tgt @ jf_tgt.T).T)
    c_indep_tr = 0.5 * ((ce_tr - jf_tr @ jf_tr.T) + (ce_tr - jf_tr @ jf_tr.T).T)

    # Whitened square-root factor of C_indep_train: C_indep_tr = L_tr (I - jfw_tr jfw_tr^T) L_tr^T
    s_indep_tr_w = np.eye(m_tr, dtype=np.float64) - jfw_tr @ jfw_tr.T
    s_indep_tr_w = 0.5 * (s_indep_tr_w + s_indep_tr_w.T)
    ev_itr, vec_itr = np.linalg.eigh(s_indep_tr_w)
    ev_itr = np.maximum(ev_itr, 1.0 - max_frac)
    sqrt_indep_tr = unwhiten_tr(vec_itr * np.sqrt(ev_itr)[None, :])  # (M_tr, M_tr), exact C_indep_tr^{1/2}

    c_extra = 0.5 * ((sig_t1 + c_bank) + (sig_t1 + c_bank).T)
    c_extra_w = wm_tgt(c_extra)

    def _eval_mode(r_vec: np.ndarray, l_op: np.ndarray, rho_eff: float) -> Dict[str, Any]:
        # 1. Exact manifest-PSD 4-term (+ Sigma_T1 + C_bank) covariance in raw target coordinates
        diff_f = rho_eff * jf_tgt - l_op @ jf_tr
        t1_psd = c_indep_tgt
        t2_psd = l_op @ c_indep_tr @ l_op.T
        t3_psd = max(1.0 - rho_eff * rho_eff, 0.0) * (jf_tgt @ jf_tgt.T)
        t4_psd = diff_f @ diff_f.T
        c_pred_psd = t1_psd + t2_psd + t3_psd + t4_psd + c_extra
        c_pred_psd = 0.5 * (c_pred_psd + c_pred_psd.T)

        # 2. Algebraic identity verification against C_exp_tgt + L C_exp_tr L^T - rho(C_cross + C_cross^T) + ...
        c_cross = jf_tgt @ (jf_tr.T @ l_op.T)
        c_pred_cross = ce_tgt + l_op @ ce_tr @ l_op.T - rho_eff * (c_cross + c_cross.T) + c_extra
        c_pred_cross = 0.5 * (c_pred_cross + c_pred_cross.T)
        denom_f = max(float(np.linalg.norm(c_pred_psd, ord="fro")), 1e-30)
        rel_err = float(np.linalg.norm(c_pred_psd - c_pred_cross, ord="fro") / denom_f)
        if rel_err >= 1e-11:
            raise AssertionError(
                f"Manifest-PSD vs cross-covariance algebraic identity violated: rel_err={rel_err:.3e}"
            )

        # 3. Exact C_exp_target^{-1/2}-whitened PSD sum (avoids unwhitened subtraction loss at kappa ~ 1e14!)
        lw = wv_tgt(l_op)  # (M_tgt, M_tr)
        l_indep_w = lw @ sqrt_indep_tr  # (M_tgt, M_tr)
        diff_fw = rho_eff * jfw_tgt - lw @ jf_tr  # (M_tgt, r_f)
        s_w = (
            (np.eye(m_tgt, dtype=np.float64) - jfw_tgt @ jfw_tgt.T)
            + (l_indep_w @ l_indep_w.T)
            + max(1.0 - rho_eff * rho_eff, 0.0) * (jfw_tgt @ jfw_tgt.T)
            + (diff_fw @ diff_fw.T)
            + c_extra_w
        )
        s_w = 0.5 * (s_w + s_w.T)
        lam, u_w = np.linalg.eigh(s_w)
        min_eig_w = float(lam[0])
        lam_safe = np.maximum(lam, 1e-15)

        r_w = wv_tgt(r_vec)
        proj = u_w.T @ r_w
        chi2 = float(np.sum((proj * proj) / lam_safe))
        logdet = logdet_exp_tgt + float(np.sum(np.log(lam_safe)))
        nll = 0.5 * (chi2 + logdet + float(m_tgt) * math.log(2.0 * math.pi))
        z_canon = np.abs(proj) / np.sqrt(lam_safe)

        return {
            "residual": r_vec.copy(),
            "cov_pred": c_pred_psd,
            "cov_pred_cross_form": c_pred_cross,
            "psd_vs_cross_rel_err": rel_err,
            "chi2": chi2,
            "logdet": logdet,
            "nll": nll,
            "z_canon": z_canon,
            "cov68_canon": float(np.mean(z_canon <= 1.0)),
            "cov90_canon": float(np.mean(z_canon <= 1.64485)),
            "min_eig_whitened": min_eig_w,
            "min_eig_raw": float(np.linalg.eigvalsh(c_pred_psd)[0]),
        }

    nu_hat_flux_tr = nu_op_f @ r_tr
    delta_y_beam = rho * (jf_tgt @ nu_hat_flux_tr)
    r_mode_b = r_tgt - delta_y_beam
    if l_t2_train_self is not None:
        l_tr_self = np.asarray(l_t2_train_self, dtype=np.float64)
        if l_tr_self.shape != (m_tr, m_tr):
            raise ValueError(f"l_t2_train_self shape {l_tr_self.shape} incompatible with ({m_tr}, {m_tr})")
        nu_op_for_lb = nu_op_f @ (np.eye(m_tr, dtype=np.float64) - l_tr_self)
    else:
        nu_op_for_lb = nu_op_f
    l_mode_b = l_t2 + rho * (jf_tgt @ nu_op_for_lb)

    naive_res = _eval_mode(r_tgt, l_t2, 0.0)
    naive_mode_b_res = _eval_mode(r_mode_b, l_mode_b, 0.0)
    mode_a_res = _eval_mode(r_tgt, l_t2, rho)
    mode_b_res = _eval_mode(r_mode_b, l_mode_b, rho)

    return {
        "rho_beam": rho,
        "max_flux_eig_frac": max_frac,
        "nu_hat_flux_train": nu_hat_flux_tr,
        "delta_y_beam_mode_b": delta_y_beam,
        "j_flux_target_capped": jf_tgt,
        "j_flux_train_capped": jf_tr,
        "max_whitened_flux_eig_target_raw": max_eig_tgt_raw,
        "max_whitened_flux_eig_target_capped": max_eig_tgt_cap,
        "max_whitened_flux_eig_train_raw": max_eig_tr_raw,
        "max_whitened_flux_eig_train_capped": max_eig_tr_cap,
        "c_indep_target": c_indep_tgt,
        "c_indep_train": c_indep_tr,
        "naive_uncorrelated": naive_res,
        "naive_mode_b_uncorrelated": naive_mode_b_res,
        "mode_a_standalone": mode_a_res,
        "mode_b_beamline_calibrated": mode_b_res,
    }
