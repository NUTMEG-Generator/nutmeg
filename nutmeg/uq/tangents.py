"""Central-Fit + Exact JVP Tangent-Basis + Extreme-Universe Verification UQ Release Engine.

Implements the production release architecture for tuned NUTMEG / NUTMEG models:
  1. Exact parameter-space tangent basis V_112 = [16 z' | 32 C | 64 K] (promoted
     formula-free ``univ_exp_enu_rff`` default; backward-compatible with legacy
     V_80 = [16 z' | 32 C | 32 K] releases) discovered directly around an adapted
     central checkpoint (zero surrogate MLP, zero extrapolation hallucination).
  2. Exact on-the-fly JVP / calibrated directional-derivative evaluator mapping ANY
     freshly generated event batch (same flux or brand-new shifted flux) to
     orthonormal scores psi(x_i) in R^K (K = 112 default, or K = 80 legacy).
  3. Exact inverse mapping Delta_alpha -> Delta_theta(Delta_alpha) turning any tangent
     universe vector into physical neural network weight shifts for extreme-universe
     direct-generation trust verification (zero reweighting assumptions).
  4. Pure-CPU, zero-PyTorch downstream user API (`UQReleaseBundle`) evaluating
     Central + T2 + T1 Term 1 + T1 Term 2 + strictly PSD joint covariance + ESS
     diagnostics on arbitrary new observables, finer binnings, or overlapping fluxes
     in < 0.2 s on CPU.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.optimize import minimize

try:
    from priors import _kernel_diversity_ess, compute_fisher_geometry_weights
    from t1_bounds import (
        DEFAULT_T1_SHRINKAGE_MODE,
        DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
        DEFAULT_T1XT2_V25_OOD_CORR_SHRINK,
        DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT,
        DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
        DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
        compute_loo_blended_scale,
        compute_rank_aware_t1_shrinkage,
        compute_t1xt2_joint_covariance,
        compute_v25_term1_cov,
        convolve_signed_boot_with_gaussian,
    )
except ImportError:
    from nutmeg.uq.bounds import (
        DEFAULT_T1_SHRINKAGE_MODE,
        DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
        DEFAULT_T1XT2_V25_OOD_CORR_SHRINK,
        DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT,
        DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
        DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
        compute_loo_blended_scale,
        compute_rank_aware_t1_shrinkage,
        compute_t1xt2_joint_covariance,
        compute_v25_term1_cov,
        convolve_signed_boot_with_gaussian,
    )
    from nutmeg.uq.priors import _kernel_diversity_ess, compute_fisher_geometry_weights

JVP_RELEASE_SCHEMA_VERSION: str = "uq-jvp-release-v1"


# =============================================================================
# 1. Exact Block-Orthogonal Fisher Whitening & Parameter-Shift Algebra (Pure NumPy)
# =============================================================================
def build_block_orthogonal_whitener(
    psi_raw: np.ndarray,
    w_fit: np.ndarray,
    n_z: int,
    *,
    clip_sigma: float = 20.0,
    rcond: float = 1e-8,
) -> Dict[str, Any]:
    """Fit exact block-orthogonal [z' | CK_perp] Fisher whitening strictly on fit weights.

    Given raw directional derivatives psi_raw [N, M] with first n_z columns corresponding
    to z' and remaining M - n_z columns to C + K parameter directions:
      1. Standardize each raw column on w_fit: z = (psi_raw - mu_raw) / sd_raw.
      2. Clip extreme single-event numerical spikes at +/- clip_sigma and re-center by mu_post.
      3. Fisher-whiten block 1 (z') to exact orthonormality: E_w[psi_z psi_z^T] = I_{n_z}.
      4. Project block 2 (CK) strictly orthogonal to psi_z via weighted Gram-Schmidt,
         then Fisher-whiten the complement to I_{k_ck}.

    Returns a dictionary containing the affine transform parameters (mu_raw, sd_raw,
    clip_sigma, mu_post, W_ortho [M, K]) and exact whitened scores psi_ortho [N, K].
    """
    raw = np.asarray(psi_raw, dtype=np.float64)
    w = np.asarray(w_fit, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError(f"psi_raw must be 2-D, got shape {raw.shape}")
    N, M = raw.shape
    if w.shape != (N,):
        raise ValueError(f"w_fit shape {w.shape} != ({N},)")
    w_sum = float(np.sum(np.maximum(w, 0.0)))
    if w_sum <= 0.0:
        raise ValueError("w_fit must have positive total weight")
    wn = np.maximum(w, 0.0) / w_sum

    mu_raw = np.sum(wn[:, None] * raw, axis=0)
    xc = raw - mu_raw[None, :]
    sd_raw = np.sqrt(np.maximum(np.sum(wn[:, None] * (xc ** 2), axis=0), 1e-24))
    z = xc / sd_raw[None, :]
    if clip_sigma > 0.0:
        z = np.clip(z, -float(clip_sigma), float(clip_sigma))
    mu_post = np.sum(wn[:, None] * z, axis=0)
    zc = z - mu_post[None, :]

    # Block 1: exact z' Fisher whitening
    n_z = int(n_z)
    if not (0 <= n_z <= M):
        raise ValueError(f"n_z={n_z} out of range [0, {M}]")

    W_blocks = []
    # Build W_z in full M-space: [M, k_z]
    if n_z > 0:
        Zz = zc[:, :n_z]
        Gz = (Zz * wn[:, None]).T @ Zz
        Gz = 0.5 * (Gz + Gz.T)
        ev_z, U_z = np.linalg.eigh(Gz)
        ord_z = np.argsort(ev_z)[::-1]
        ev_z, U_z = ev_z[ord_z], U_z[:, ord_z]
        keep_z = ev_z > rcond * max(float(ev_z[0]), 1e-30)
        Wz_sub = U_z[:, keep_z] / np.sqrt(ev_z[keep_z])[None, :]  # [n_z, k_z]
        psi_z = Zz @ Wz_sub  # [N, k_z], E[psi_z^T psi_z] = I
        Wz_full = np.zeros((M, Wz_sub.shape[1]), dtype=np.float64)
        Wz_full[:n_z, :] = Wz_sub
        W_blocks.append(Wz_full)
        k_z = int(Wz_sub.shape[1])
    else:
        psi_z = np.zeros((N, 0), dtype=np.float64)
        Wz_full = np.zeros((M, 0), dtype=np.float64)
        k_z = 0

    # Block 2: CK orthogonalized against psi_z, then Fisher-whitened
    n_ck = M - n_z
    if n_ck > 0:
        Zck = zc[:, n_z:]
        # Weighted projection onto psi_z: B = E_w[psi_z^T Zck] = [k_z, n_ck]
        if k_z > 0:
            B = (psi_z * wn[:, None]).T @ Zck  # [k_z, n_ck]
            Zck_perp = Zck - psi_z @ B
        else:
            B = np.zeros((0, n_ck), dtype=np.float64)
            Zck_perp = Zck
        Gck = (Zck_perp * wn[:, None]).T @ Zck_perp
        Gck = 0.5 * (Gck + Gck.T)
        ev_ck, U_ck = np.linalg.eigh(Gck)
        ord_ck = np.argsort(ev_ck)[::-1]
        ev_ck, U_ck = ev_ck[ord_ck], U_ck[:, ord_ck]
        keep_ck = ev_ck > rcond * max(float(ev_ck[0]), 1e-30)
        Wck_sub = U_ck[:, keep_ck] / np.sqrt(ev_ck[keep_ck])[None, :]  # [n_ck, k_ck]
        # Express Zck_perp @ Wck_sub directly in full M-space:
        # Zck_perp = Zck - (Zz @ Wz_sub) @ B  ==>  col_z = -Wz_sub @ B @ Wck_sub, col_ck = Wck_sub
        Wck_full = np.zeros((M, Wck_sub.shape[1]), dtype=np.float64)
        if k_z > 0:
            Wck_full[:n_z, :] = -(Wz_full[:n_z, :] @ B) @ Wck_sub
        Wck_full[n_z:, :] = Wck_sub
        W_blocks.append(Wck_full)
        k_ck = int(Wck_sub.shape[1])
    else:
        k_ck = 0

    W_ortho = np.hstack(W_blocks) if W_blocks else np.zeros((M, 0), dtype=np.float64)
    psi_ortho = zc @ W_ortho
    G_chk = (psi_ortho * wn[:, None]).T @ psi_ortho
    ortho_err = float(np.linalg.norm(G_chk - np.eye(W_ortho.shape[1]), ord="fro"))

    return dict(
        mu_raw=mu_raw,
        sd_raw=sd_raw,
        clip_sigma=float(clip_sigma),
        mu_post=mu_post,
        W_ortho=W_ortho,
        psi_ortho=psi_ortho,
        n_z=k_z,
        n_ck=k_ck,
        ortho_err=ortho_err,
    )


def apply_whitener(
    psi_raw: np.ndarray,
    mu_raw: np.ndarray,
    sd_raw: np.ndarray,
    mu_post: np.ndarray,
    W_ortho: np.ndarray,
    *,
    clip_sigma: float = 20.0,
    clip_post_sigma: float = 15.0,
) -> np.ndarray:
    """Apply saved standardization + block-orthogonal Fisher whitener to new JVP scores."""
    raw = np.asarray(psi_raw, dtype=np.float64)
    z = (raw - np.asarray(mu_raw, dtype=np.float64)[None, :]) / np.asarray(sd_raw, dtype=np.float64)[None, :]
    if clip_sigma > 0.0:
        z = np.clip(z, -float(clip_sigma), float(clip_sigma))
    zc = z - np.asarray(mu_post, dtype=np.float64)[None, :]
    out = zc @ np.asarray(W_ortho, dtype=np.float64)
    if clip_post_sigma > 0.0 and clip_sigma > 0.0:
        out = np.clip(out, -float(clip_post_sigma), float(clip_post_sigma))
    return out


def map_alpha_to_raw_direction_coeffs(
    delta_alpha: np.ndarray,
    sd_raw: np.ndarray,
    W_ortho: np.ndarray,
) -> np.ndarray:
    """Exact linear map Delta_alpha [K] -> raw parameter-direction coefficients c [M].

    Satisfies:
      psi_ortho(x)^T Delta_alpha = const + sum_{j=1}^M c_j * (grad_theta log p(x) . v_j)
    for all unclipped events x, where c = (W_ortho @ Delta_alpha) / sd_raw.
    """
    da = np.asarray(delta_alpha, dtype=np.float64).reshape(-1)
    W = np.asarray(W_ortho, dtype=np.float64)
    sd = np.asarray(sd_raw, dtype=np.float64).reshape(-1)
    if W.shape[1] != da.size:
        raise ValueError(f"W_ortho has K={W.shape[1]}, got delta_alpha len={da.size}")
    if W.shape[0] != sd.size:
        raise ValueError(f"W_ortho has M={W.shape[0]}, got sd_raw len={sd.size}")
    return (W @ da) / sd


def compute_kish_ess(w: np.ndarray) -> Tuple[float, float]:
    """Return (ess_count, ess_fraction) for non-negative event weights w."""
    ww = np.asarray(w, dtype=np.float64)
    ww = ww[ww > 0.0]
    if ww.size == 0:
        return 0.0, 0.0
    s1 = float(np.sum(ww))
    s2 = float(np.sum(ww ** 2))
    ess = (s1 * s1) / max(s2, 1e-300)
    return ess, ess / float(ww.size)


def reweight_events_exp_tilt(
    psi: np.ndarray,
    w0: np.ndarray,
    delta_alpha: np.ndarray,
    *,
    eb: Optional[np.ndarray] = None,
    eb_valid: Optional[np.ndarray] = None,
    q_target: Optional[np.ndarray] = None,
    clip_logw: float = 5.0,
) -> Tuple[np.ndarray, float, float, float]:
    """Compute normalized reweighted event weights w(alpha) propto w0 * exp(psi @ alpha).

    Returns (w_norm, kl_nats, ess_count, ess_fraction).
    """
    P = np.asarray(psi, dtype=np.float64)
    w_base = np.asarray(w0, dtype=np.float64)
    da = np.asarray(delta_alpha, dtype=np.float64).reshape(-1)
    eta = np.clip(P @ da, -float(clip_logw), float(clip_logw))
    eta_s = eta - float(np.max(eta))
    w_raw = np.maximum(w_base, 0.0) * np.exp(eta_s)
    Z_raw = float(np.sum(w_raw))
    w0_sum = max(float(np.sum(np.maximum(w_base, 0.0))), 1e-300)
    p_raw = w_raw / max(Z_raw, 1e-300)
    log_norm = np.log(max(Z_raw / w0_sum, 1e-300))
    kl = float(np.sum(p_raw * (eta_s - log_norm)))

    if eb is not None and eb_valid is not None and q_target is not None:
        n_eb = len(q_target)
        valid_idx = np.flatnonzero(eb_valid)
        eb_v = eb[valid_idx]
        mass = np.bincount(eb_v, weights=p_raw[valid_idx], minlength=n_eb)
        scale = np.divide(q_target, mass, out=np.zeros_like(mass), where=mass > 0)
        w = p_raw * scale[eb]
        w[w_base <= 0.0] = 0.0
        w /= max(float(np.sum(w)), 1e-300)
    else:
        w = p_raw

    ess_n, ess_f = compute_kish_ess(w)
    return w, kl, ess_n, ess_f




def reweight_events_exp_tilt_batch(
    psi: np.ndarray,
    w0: np.ndarray,
    alphas: np.ndarray,
    *,
    eb: Optional[np.ndarray] = None,
    eb_valid: Optional[np.ndarray] = None,
    q_target: Optional[np.ndarray] = None,
    clip_logw: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized BLAS3 exponential-tilt event reweighting across ``B`` universe vectors ``[B, K]``.

    Evaluates ``eta = clip(psi @ alphas.T, -clip_logw, +clip_logw)`` in a single GEMM and
    applies optional 50-MeV energy-spectrum pinning simultaneously across all ``B`` columns.

    Returns ``(W [N, B], ess_fracs [B])``.
    """
    P = np.asarray(psi, dtype=np.float64)
    w_base = np.asarray(w0, dtype=np.float64).reshape(-1)
    A = np.asarray(alphas, dtype=np.float64)
    if A.ndim == 1:
        A = A[None, :]
    n_ev = int(P.shape[0])
    n_b = int(A.shape[0])
    if n_b == 0:
        return np.zeros((n_ev, 0), dtype=np.float64), np.zeros(0, dtype=np.float64)

    eta = np.clip(P @ A.T, -float(clip_logw), float(clip_logw))  # [N, B] single BLAS3 GEMM
    eta_s = eta - np.max(eta, axis=0, keepdims=True)
    w_pos = np.maximum(w_base, 0.0)
    w_raw = w_pos[:, None] * np.exp(eta_s)
    z_raw = np.maximum(np.sum(w_raw, axis=0, keepdims=True), 1e-300)
    p_raw = w_raw / z_raw  # [N, B]

    if eb is not None and eb_valid is not None and q_target is not None:
        n_eb = int(len(q_target))
        valid_idx = np.flatnonzero(eb_valid)
        eb_v = eb[valid_idx]
        mass = np.zeros((n_eb, n_b), dtype=np.float64)
        np.add.at(mass, eb_v, p_raw[valid_idx])
        q_col = np.asarray(q_target, dtype=np.float64).reshape(n_eb, 1)
        scale = np.divide(q_col, mass, out=np.zeros_like(mass), where=mass > 0.0)
        W = p_raw * scale[eb]
        W[w_base <= 0.0, :] = 0.0
        W /= np.maximum(np.sum(W, axis=0, keepdims=True), 1e-300)
    else:
        W = p_raw

    pos_count = int(np.sum(w_base > 0.0))
    if pos_count == 0:
        return W, np.zeros(n_b, dtype=np.float64)
    s1 = np.sum(W, axis=0)
    s2 = np.maximum(np.sum(W * W, axis=0), 1e-300)
    ess_n = np.where(s1 > 0.0, (s1 * s1) / s2, 0.0)
    ess_fracs = ess_n / float(max(pos_count, 1))
    return W, ess_fracs


def select_extreme_universes(
    t2_boot_alphas: np.ndarray,
    sigma_alpha_t1: np.ndarray,
    G_jac: np.ndarray,
    *,
    obs_idx: int = 0,
    z_sigma_t1: float = 2.0,
    max_norm_t1: Optional[float] = 0.70,
) -> Dict[str, Any]:
    """Select extreme T2 bootstrap draws and extreme +/-z_sigma T1 null-space universes.

    Returns indices/vectors for community verification:
      - t2_hi_idx / t2_lo_idx: upper/lower extreme T2 bootstrap fits along target observable obs_idx
      - t1_null_hi / t1_null_lo: +/- z_sigma T1 Term-1 null-space shifts maximally moving obs_idx
        while staying strictly inside the conditional null space Sigma_{alpha,T1}.
    """
    A_boot = np.asarray(t2_boot_alphas, dtype=np.float64)
    Sig_t1 = np.asarray(sigma_alpha_t1, dtype=np.float64)
    G = np.asarray(G_jac, dtype=np.float64)
    g_vec = G[int(obs_idx)]  # [K]

    # T2 bootstrap extremes along g_vec
    boot_proj = A_boot @ g_vec
    order = np.argsort(boot_proj)
    # Pick ~5th and ~95th percentile (exact 90% boundary draws, avoiding single numerical outlier)
    B = len(order)
    idx_lo = int(order[max(0, int(round(0.05 * (B - 1))))])
    idx_hi = int(order[min(B - 1, int(round(0.95 * (B - 1))))])

    # T1 Term-1 conditional null-space extreme direction maximizing g^T delta_alpha subject to
    # delta_alpha^T Sigma_{alpha,T1}^{-1} delta_alpha = z_sigma^2:
    # Optimal direction is d = Sigma_t1 @ g / sqrt(g^T Sigma_t1 g)!
    Sg = Sig_t1 @ g_vec
    var_g = float(g_vec @ Sg)
    if var_g > 1e-30:
        d_unit = Sg / np.sqrt(var_g)
        da_t1 = float(z_sigma_t1) * d_unit
        if max_norm_t1 is not None and np.linalg.norm(da_t1) > float(max_norm_t1):
            da_t1 = da_t1 * (float(max_norm_t1) / float(np.linalg.norm(da_t1)))
    else:
        da_t1 = np.zeros_like(g_vec)

    return dict(
        obs_idx=int(obs_idx),
        t2_lo_idx=idx_lo,
        t2_hi_idx=idx_hi,
        t2_lo_alpha=A_boot[idx_lo].copy(),
        t2_hi_alpha=A_boot[idx_hi].copy(),
        t1_null_hi_alpha=da_t1.copy(),
        t1_null_lo_alpha=(-da_t1).copy(),
        t1_expected_shift=float(g_vec @ da_t1),
        t1_expected_kl=0.5 * float(da_t1 @ da_t1),
    )


# =============================================================================
# 2. Pure-CPU Zero-PyTorch Downstream Release Evaluator
# =============================================================================
@dataclass
class CustomObservableUQResult:
    """Complete Central + T2 + T1 Term 1 + T1 Term 2 + PSD Joint Covariance + ESS result."""

    central: np.ndarray
    t2_lo: np.ndarray
    t2_hi: np.ndarray
    t1_in_lo: np.ndarray
    t1_in_hi: np.ndarray
    tot_lo: np.ndarray
    tot_hi: np.ndarray
    sd_t2: np.ndarray
    sd_t1_pure: np.ndarray
    sd_bank: np.ndarray
    sd_t1_tot: np.ndarray
    sd_ood: np.ndarray
    chi: np.ndarray
    s_blend: np.ndarray
    cov_t2: np.ndarray
    cov_t1_pure: np.ndarray
    cov_bank: np.ndarray
    cov_t1: np.ndarray
    cov_tot: np.ndarray
    t2_boot_draws: np.ndarray
    ess_min: float
    ess_p05: float
    ess_median: float
    low_ess_warning: bool
    level: float
    delta_eff: float
    beta2: float
    eta1_eff: float = 0.0
    tau0_eff: float = 0.0
    r_eff: float = 1.0
    n_eff_k: float = 1.0
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE


@dataclass
class UQReleaseBundle:
    """Self-contained pure-CPU downstream UQ release bundle (ZERO PyTorch required!).

    Evaluates Central + T2 + T1 Term 1 + T1 Term 2 + strictly PSD joint covariance +
    Kish ESS diagnostics on ANY new observable, finer binning, or overlapping flux.
    """

    psi_80: np.ndarray                 # [N_ev, K] exact 80-D JVP scores at adapted central model
    w0: np.ndarray                     # [N_ev] central reference event weights
    t2_boot_alphas: np.ndarray         # [B, K] T2 bootstrap shift vectors relative to central
    sigma_alpha_t1: np.ndarray         # [K, K] conditional Term-1 in-prior parameter covariance
    sigma_alpha_bank: np.ndarray       # [K, K] finite-MC-bank parameter covariance K C_bank K^T
    sigma_alpha_prior: np.ndarray      # [K, K] unconstrained 80-D prior covariance Sigma_80
    heldin_family_alphas: np.ndarray   # [N_fam, K] held-in generator family shift vectors
    delta_eff: float                   # Fixed OOD physical discrepancy amplitude from fit
    beta2: float = DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4
    eta1: Optional[float] = None
    tau0: Optional[float] = None
    shrinkage_mode: str = DEFAULT_T1_SHRINKAGE_MODE
    ood_corr_shrink: float = DEFAULT_T1XT2_V25_OOD_CORR_SHRINK
    scale_prior_weight: float = DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT
    heldin_family_weights: Optional[np.ndarray] = None  # [N_fam] SKE or BMA weights (None -> uniform)
    energy_GeV: Optional[np.ndarray] = None
    cc_mask: Optional[np.ndarray] = None
    energy_edges: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def psi(self) -> np.ndarray:
        """Dimension-agnostic alias for ``self.psi_80`` (shape ``[N_ev, K]``)."""
        return self.psi_80

    @property
    def tangent_dim(self) -> int:
        """Return tangent basis dimensionality K (e.g. 112 for V_112 or 80 for legacy V_80)."""
        return int(self.psi_80.shape[1])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = dict(
            schema_version=np.asarray(JVP_RELEASE_SCHEMA_VERSION),
            psi_80=np.asarray(self.psi_80, dtype=np.float32),
            w0=np.asarray(self.w0, dtype=np.float64),
            t2_boot_alphas=np.asarray(self.t2_boot_alphas, dtype=np.float64),
            sigma_alpha_t1=np.asarray(self.sigma_alpha_t1, dtype=np.float64),
            sigma_alpha_bank=np.asarray(self.sigma_alpha_bank, dtype=np.float64),
            sigma_alpha_prior=np.asarray(self.sigma_alpha_prior, dtype=np.float64),
            heldin_family_alphas=np.asarray(self.heldin_family_alphas, dtype=np.float64),
            delta_eff=np.float64(self.delta_eff),
            beta2=np.float64(self.beta2),
            eta1=np.float64(np.nan if self.eta1 is None else float(self.eta1)),
            tau0=np.float64(np.nan if self.tau0 is None else float(self.tau0)),
            shrinkage_mode=np.asarray(str(self.shrinkage_mode)),
            ood_corr_shrink=np.float64(self.ood_corr_shrink),
            scale_prior_weight=np.float64(self.scale_prior_weight),
            metadata_json=np.asarray(json.dumps(self.metadata, sort_keys=True)),
        )
        if self.heldin_family_weights is not None:
            payload["heldin_family_weights"] = np.asarray(self.heldin_family_weights, dtype=np.float64)
        if self.energy_GeV is not None:
            payload["energy_GeV"] = np.asarray(self.energy_GeV, dtype=np.float32)
        if self.cc_mask is not None:
            payload["cc_mask"] = np.asarray(self.cc_mask, dtype=np.bool_)
        if self.energy_edges is not None:
            payload["energy_edges"] = np.asarray(self.energy_edges, dtype=np.float64)
        np.savez_compressed(out, **payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "UQReleaseBundle":
        d = np.load(path, allow_pickle=True)
        meta = json.loads(str(d["metadata_json"])) if "metadata_json" in d else {}
        has_mode = "shrinkage_mode" in d
        smode = str(d["shrinkage_mode"]) if has_mode else DEFAULT_T1_SHRINKAGE_MODE
        eta1_raw = float(d["eta1"]) if "eta1" in d else float("nan")
        tau0_raw = float(d["tau0"]) if "tau0" in d else float("nan")
        if not has_mode and (
            math.isfinite(eta1_raw)
            and math.isfinite(tau0_raw)
            and abs(eta1_raw - float(DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1)) < 1e-12
            and abs(tau0_raw - float(DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0)) < 1e-12
        ):
            eta1_val: Optional[float] = None
            tau0_val: Optional[float] = None
        else:
            eta1_val = float(eta1_raw) if math.isfinite(eta1_raw) else None
            tau0_val = float(tau0_raw) if math.isfinite(tau0_raw) else None
        return cls(
            psi_80=(d["psi_80"] if "psi_80" in d else d["psi"]).astype(np.float64),
            w0=d["w0"].astype(np.float64),
            t2_boot_alphas=d["t2_boot_alphas"].astype(np.float64),
            sigma_alpha_t1=d["sigma_alpha_t1"].astype(np.float64),
            sigma_alpha_bank=d["sigma_alpha_bank"].astype(np.float64),
            sigma_alpha_prior=d["sigma_alpha_prior"].astype(np.float64),
            heldin_family_alphas=d["heldin_family_alphas"].astype(np.float64),
            delta_eff=float(d["delta_eff"]),
            beta2=float(d["beta2"]),
            eta1=eta1_val,
            tau0=tau0_val,
            shrinkage_mode=smode,
            ood_corr_shrink=float(d["ood_corr_shrink"]),
            scale_prior_weight=float(d["scale_prior_weight"]),
            heldin_family_weights=d["heldin_family_weights"].astype(np.float64) if "heldin_family_weights" in d else None,
            energy_GeV=d["energy_GeV"].astype(np.float64) if "energy_GeV" in d else None,
            cc_mask=d["cc_mask"].astype(bool) if "cc_mask" in d else None,
            energy_edges=d["energy_edges"].astype(np.float64) if "energy_edges" in d else None,
            metadata=meta,
        )

    def _resolve_n_eff_k(self) -> float:
        """Resolve clone-invariant kernel-diversity ``N_eff,K`` from metadata or held-in family bank."""
        for key in ("n_eff_k", "bma_n_eff_post", "n_eff_post", "n_eff", "n_eff_kish"):
            val = self.metadata.get(key)
            if val is not None:
                try:
                    fval = float(val)
                    if math.isfinite(fval) and fval > 0.0:
                        return fval
                except (TypeError, ValueError):
                    pass

        alphas = np.asarray(self.heldin_family_alphas, dtype=np.float64)
        n_fam = int(alphas.shape[0]) if alphas.ndim == 2 else 0
        if n_fam > 0:
            if self.heldin_family_weights is not None:
                w_fam = np.asarray(self.heldin_family_weights, dtype=np.float64).ravel()
                if w_fam.size == n_fam:
                    w_fam = np.where(np.isfinite(w_fam) & (w_fam > 0.0), w_fam, 0.0)
                    act_f = np.flatnonzero(w_fam > 1e-12)
                    if act_f.size == 1:
                        return 1.0
                    if act_f.size >= 2:
                        w_act = w_fam[act_f] / float(np.sum(w_fam[act_f]))
                        if alphas.shape[1] > 0:
                            gw = compute_fisher_geometry_weights(
                                alphas[act_f],
                                method="simplex_kernel_energy",
                                length_scale="auto",
                            )
                            return float(_kernel_diversity_ess(w_act, k_mat=gw.kernel_matrix))
                        return float(1.0 / max(float(np.sum(w_act * w_act)), 1e-30))
            else:
                if n_fam == 1:
                    return 1.0
                if alphas.shape[1] > 0:
                    w_unif = np.full(n_fam, 1.0 / float(n_fam), dtype=np.float64)
                    gw = compute_fisher_geometry_weights(
                        alphas,
                        method="simplex_kernel_energy",
                        length_scale="auto",
                    )
                    return float(_kernel_diversity_ess(w_unif, k_mat=gw.kernel_matrix))
                return float(n_fam)

        sp = np.asarray(self.sigma_alpha_prior, dtype=np.float64)
        if sp.ndim == 2 and sp.shape[0] == sp.shape[1] and sp.shape[0] > 0:
            sp_s = 0.5 * (sp + sp.T)
            tr_p = max(float(np.trace(sp_s)), 0.0)
            tr_p2 = max(float(np.sum(sp_s * sp_s)), 0.0)
            if tr_p > 0.0 and tr_p2 > 0.0:
                return float(max((tr_p * tr_p) / tr_p2, 2.0))
        return float(max(self.tangent_dim, 2))

    def _energy_pin_state(
        self,
        w_eff: np.ndarray,
        pin_energy: bool,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        if not pin_energy or self.energy_GeV is None or self.energy_edges is None:
            return None, None, None
        nb = len(self.energy_edges) - 1
        eb = np.clip(np.searchsorted(self.energy_edges, self.energy_GeV, side="right") - 1, 0, nb - 1)
        valid = w_eff > 0.0
        if self.cc_mask is not None:
            valid = valid & self.cc_mask
        if not np.any(valid):
            return None, None, None
        q_target = np.bincount(eb[valid], weights=w_eff[valid], minlength=nb).astype(np.float64)
        q_target /= max(float(np.sum(q_target)), 1e-300)
        return eb, valid, q_target

    @staticmethod
    def _eval_ratio_observable(
        w: np.ndarray,
        num_mat: np.ndarray,
        den_mat: np.ndarray,
    ) -> np.ndarray:
        """Compute g_d = sum_i w_i num[i, d] / sum_i w_i den[i, d]."""
        num = w @ num_mat
        den = w @ den_mat
        return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den > 0.0)

    def _observable_jacobian(
        self,
        w_base: np.ndarray,
        num_mat: np.ndarray,
        den_mat: np.ndarray,
        *,
        eb: Optional[np.ndarray],
        eb_valid: Optional[np.ndarray],
        q_target: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact local Jacobian G_jac = d g / d alpha at alpha=0 (including optional E_nu pinning)."""
        wn = np.maximum(w_base, 0.0)
        wn = wn / max(float(np.sum(wn)), 1e-300)
        num = wn @ num_mat  # [D]
        den = wn @ den_mat  # [D]
        g0 = np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den > 0.0)

        # Influence vector gamma[i, d] = w_i * (num[i, d] - g0[d] * den[i, d]) / den[d]
        inv_den = np.divide(1.0, den, out=np.zeros_like(den), where=den > 0.0)
        gamma = (wn[:, None] * (num_mat - den_mat * g0[None, :])) * inv_den[None, :]  # [N, D]

        # Exact energy-pinning projection: subtract per-energy-bin mean influence
        if eb is not None and eb_valid is not None and q_target is not None:
            n_eb = len(q_target)
            vidx = np.flatnonzero(eb_valid)
            eb_v = eb[vidx]
            mass = np.bincount(eb_v, weights=wn[vidx], minlength=n_eb)
            for d_i in range(gamma.shape[1]):
                c_e = np.bincount(eb_v, weights=gamma[vidx, d_i], minlength=n_eb)
                corr = np.divide(c_e, mass, out=np.zeros_like(mass), where=mass > 0.0)
                gamma[vidx, d_i] -= wn[vidx] * corr[eb_v]

        # G_jac [D, K] = gamma^T @ psi_80
        G_jac = gamma.T @ self.psi_80
        return g0, G_jac

    def evaluate_custom_observable(
        self,
        num_values: np.ndarray,
        den_mask: Optional[np.ndarray] = None,
        *,
        flux_ratio: Optional[np.ndarray] = None,
        pin_energy: bool = True,
        level: float = 0.90,
        ess_warn_threshold: float = 0.30,
        scale_factor: float = 1.0,
        eta1: Optional[float] = None,
        tau0: Optional[float] = None,
        shrinkage_mode: Optional[str] = None,
    ) -> CustomObservableUQResult:
        """Evaluate Central + full T1 x T2 intervals & PSD joint covariance for ANY custom observable.

        Args:
            num_values: Per-event numerator array [N_ev] or [N_ev, D_obs] (e.g. one-hot bin
                indicators for any new histogram or finer binning, or kinematic values).
            den_mask: Optional per-event denominator indicator [N_ev] or [N_ev, D_obs] (defaults
                to all-ones of matching shape, i.e., normalized fraction over the whole sample).
            flux_ratio: Optional [N_ev] ratio Phi_new(E_nu) / Phi_ref(E_nu) to evaluate the
                tuned model + UQ under a different overlapping neutrino flux!
            pin_energy: Keep 50-MeV neutrino energy spectrum pinned under alpha tilts (default True).
            level: Confidence level (0.90 or 0.68).
            ess_warn_threshold: Flag `low_ess_warning=True` if 5th-percentile ESS fraction falls below this.
            scale_factor: Multiplicative unit conversion (e.g. 100.0 for percentage points [pp]).
        """
        num_mat = np.asarray(num_values, dtype=np.float64)
        if num_mat.ndim == 1:
            num_mat = num_mat[:, None]
        N, D = num_mat.shape
        if N != self.psi_80.shape[0]:
            raise ValueError(f"num_values has N={N} rows, bundle expects N={self.psi_80.shape[0]}")

        if den_mask is None:
            den_mat = np.ones((N, D), dtype=np.float64)
        else:
            den_mat = np.asarray(den_mask, dtype=np.float64)
            if den_mat.ndim == 1:
                den_mat = np.repeat(den_mat[:, None], D, axis=1)
            if den_mat.shape != (N, D):
                raise ValueError(f"den_mask shape {den_mat.shape} != ({N}, {D})")

        w_eff = self.w0.copy()
        if flux_ratio is not None:
            fr = np.asarray(flux_ratio, dtype=np.float64).reshape(-1)
            if fr.shape != (N,):
                raise ValueError(f"flux_ratio shape {fr.shape} != ({N},)")
            w_eff = w_eff * np.maximum(fr, 0.0)
        w_eff = np.maximum(w_eff, 0.0)
        w_eff /= max(float(np.sum(w_eff)), 1e-300)

        eb, eb_valid, q_target = self._energy_pin_state(w_eff, pin_energy=pin_energy)
        g0, G_jac = self._observable_jacobian(
            w_eff, num_mat, den_mat, eb=eb, eb_valid=eb_valid, q_target=q_target
        )
        sf = float(scale_factor)
        central = sf * g0
        G_s = sf * G_jac

        # 1. Exact T2 bootstrap draws via vectorized BLAS3 GEMM exponential tilt
        B = len(self.t2_boot_alphas)
        if B > 0:
            W_boot, ess_fracs = reweight_events_exp_tilt_batch(
                self.psi_80,
                w_eff,
                self.t2_boot_alphas,
                eb=eb,
                eb_valid=eb_valid,
                q_target=q_target,
            )
            num_b = W_boot.T @ num_mat  # [B, D]
            den_b = W_boot.T @ den_mat  # [B, D]
            boot_draws = sf * np.divide(num_b, den_b, out=np.zeros_like(num_b, dtype=np.float64), where=den_b > 0.0)
        else:
            boot_draws = np.empty((0, D), dtype=np.float64)
            ess_fracs = np.empty(0, dtype=np.float64)

        cov_t2 = np.cov(boot_draws, rowvar=False, ddof=1) if B > 1 else np.zeros((D, D), dtype=np.float64)
        cov_t2 = np.atleast_2d(0.5 * (cov_t2 + cov_t2.T))
        sd_t2 = np.sqrt(np.maximum(np.diag(cov_t2), 0.0))

        # 2. Exact T1 Term 1 (null-space + Kish C_bank + small-N_fam LW eta1 & floor tau0)
        cov_prior = G_s @ self.sigma_alpha_prior @ G_s.T
        cov_prior = 0.5 * (cov_prior + cov_prior.T)
        cov_t1_pure = G_s @ self.sigma_alpha_t1 @ G_s.T
        cov_t1_pure = 0.5 * (cov_t1_pure + cov_t1_pure.T)
        cov_bank = G_s @ self.sigma_alpha_bank @ G_s.T
        cov_bank = 0.5 * (cov_bank + cov_bank.T)

        var_prior = np.maximum(np.diag(cov_prior), 0.0)
        var_cond = np.maximum(np.diag(cov_t1_pure), 0.0)
        chi = np.where(var_prior > 1e-24, np.clip(var_cond / np.maximum(var_prior, 1e-24), 0.0, 1.0), 0.0)

        # Held-in generator spread for LOO blended structural scale s_blend
        # Uses exact SKE / BMA prior weights when provided so 200-tune clouds remain
        # clone-invariant and vetoed terrible outliers (w_i == 0) never leak into s_blend!
        sd_prior = np.sqrt(var_prior)
        n_fam = len(self.heldin_family_alphas)
        if n_fam > 0:
            if self.heldin_family_weights is not None:
                w_fam = np.asarray(self.heldin_family_weights, dtype=np.float64).ravel()
                if w_fam.size != n_fam:
                    raise ValueError(
                        f"heldin_family_weights length ({w_fam.size}) must match heldin_family_alphas ({n_fam})"
                    )
                w_fam = np.where(np.isfinite(w_fam) & (w_fam > 0.0), w_fam, 0.0)
            else:
                w_fam = np.full(n_fam, 1.0 / float(n_fam), dtype=np.float64)
            act_f = np.flatnonzero(w_fam > 1e-12)
            if act_f.size > 0:
                w_act = w_fam[act_f]
                w_act = w_act / float(np.sum(w_act))
                W_fam, _ = reweight_events_exp_tilt_batch(
                    self.psi_80,
                    w_eff,
                    self.heldin_family_alphas[act_f],
                    eb=eb,
                    eb_valid=eb_valid,
                    q_target=q_target,
                )
                num_f = W_fam.T @ num_mat
                den_f = W_fam.T @ den_mat
                fam_vals = sf * np.divide(num_f, den_f, out=np.zeros_like(num_f, dtype=np.float64), where=den_f > 0.0)
                fam_mean = np.sum(w_act[:, None] * fam_vals, axis=0, keepdims=True)
                fam_rms = np.sqrt(
                    np.maximum(np.sum(w_act[:, None] * (fam_vals - fam_mean) ** 2, axis=0), 0.0)
                )
            else:
                fam_rms = sd_prior.copy()
        else:
            fam_rms = sd_prior.copy()

        # Correlation matrix S = Corr(cov_t1_pure) (safe unit diagonal, scale-invariant)
        sd_t1_pure = np.sqrt(var_cond)
        inv_sd = np.where(sd_t1_pure > 1e-18, 1.0 / np.maximum(sd_t1_pure, 1e-18), 0.0)
        R_cond = cov_t1_pure * np.outer(inv_sd, inv_sd)
        np.fill_diagonal(R_cond, 1.0)
        R_cond = np.clip(0.5 * (R_cond + R_cond.T), -1.0, 1.0)

        mode_use = (self.shrinkage_mode if shrinkage_mode is None else str(shrinkage_mode)).strip().lower()
        eta1_override = self.eta1 if eta1 is None else float(eta1)
        tau0_override = self.tau0 if tau0 is None else float(tau0)
        n_eff_k = self._resolve_n_eff_k()
        tr_s = float(np.trace(R_cond))
        tr_s2 = float(np.sum(R_cond * R_cond))
        sh = compute_rank_aware_t1_shrinkage(
            dim=D,
            tr_s_white=tr_s,
            tr_s2_white=tr_s2,
            n_eff=n_eff_k,
            shrinkage_mode=mode_use,
            fixed_eta1=(
                DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1
                if eta1_override is None
                else float(eta1_override)
            ),
            fixed_tau0=(
                DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0
                if tau0_override is None
                else float(tau0_override)
            ),
        )
        eta1_use = float(sh.eta1_eff) if (mode_use == "fixed" or eta1_override is None) else float(eta1_override)
        tau0_use = float(sh.tau0_eff) if (mode_use == "fixed" or tau0_override is None) else float(tau0_override)

        s_blend = compute_loo_blended_scale(sd_prior, fam_rms, prior_weight=self.scale_prior_weight)
        cov_t1 = compute_v25_term1_cov(
            cov_t1_pure,
            cov_bank,
            chi,
            s_blend,
            eta1=eta1_use,
            tau0=tau0_use,
        )
        sd_bank = np.sqrt(np.maximum(np.diag(cov_bank), 0.0))
        sd_t1_tot = np.sqrt(np.maximum(np.diag(cov_t1), 0.0))

        # 3. Exact T1 Term 2 (OOD surprise using fixed release delta_eff, beta2)
        sd_ood = float(self.beta2) * float(self.delta_eff) * np.sqrt(chi) * s_blend

        cov_tot = compute_t1xt2_joint_covariance(
            cov_t2,
            cov_t1,
            sd_ood,
            R_cond,
            ood_corr_shrink=self.ood_corr_shrink,
        )

        # 4. Centered signed-bootstrap marginal intervals (T2, +T1 Term 1, +T1 Term 2)
        t2_lo = np.empty(D, dtype=np.float64)
        t2_hi = np.empty(D, dtype=np.float64)
        t1_in_lo = np.empty(D, dtype=np.float64)
        t1_in_hi = np.empty(D, dtype=np.float64)
        tot_lo = np.empty(D, dtype=np.float64)
        tot_hi = np.empty(D, dtype=np.float64)
        sd_t1_full = np.sqrt(sd_t1_tot ** 2 + sd_ood ** 2)
        for d_i in range(D):
            t2_lo[d_i], t2_hi[d_i] = convolve_signed_boot_with_gaussian(
                boot_draws[:, d_i], 0.0, level=level, center=float(central[d_i])
            )
            t1_in_lo[d_i], t1_in_hi[d_i] = convolve_signed_boot_with_gaussian(
                boot_draws[:, d_i], float(sd_t1_tot[d_i]), level=level, center=float(central[d_i])
            )
            tot_lo[d_i], tot_hi[d_i] = convolve_signed_boot_with_gaussian(
                boot_draws[:, d_i], float(sd_t1_full[d_i]), level=level, center=float(central[d_i])
            )

        ess_min = float(np.min(ess_fracs)) if B else 1.0
        ess_p05 = float(np.quantile(ess_fracs, 0.05)) if B else 1.0
        ess_med = float(np.median(ess_fracs)) if B else 1.0

        return CustomObservableUQResult(
            central=central,
            t2_lo=t2_lo,
            t2_hi=t2_hi,
            t1_in_lo=t1_in_lo,
            t1_in_hi=t1_in_hi,
            tot_lo=tot_lo,
            tot_hi=tot_hi,
            sd_t2=sd_t2,
            sd_t1_pure=sd_t1_pure,
            sd_bank=sd_bank,
            sd_t1_tot=sd_t1_tot,
            sd_ood=sd_ood,
            chi=chi,
            s_blend=s_blend,
            cov_t2=cov_t2,
            cov_t1_pure=cov_t1_pure,
            cov_bank=cov_bank,
            cov_t1=cov_t1,
            cov_tot=cov_tot,
            t2_boot_draws=boot_draws,
            ess_min=ess_min,
            ess_p05=ess_p05,
            ess_median=ess_med,
            low_ess_warning=bool(ess_p05 < float(ess_warn_threshold)),
            level=float(level),
            delta_eff=float(self.delta_eff),
            beta2=float(self.beta2),
            eta1_eff=float(eta1_use),
            tau0_eff=float(tau0_use),
            r_eff=float(sh.r_eff),
            n_eff_k=float(n_eff_k),
            shrinkage_mode=mode_use,
        )


# =============================================================================
# 3. GPU / PyTorch Exact Parameter-Space Tangent Basis & On-the-Fly JVP Evaluator
# =============================================================================
@dataclass
class TangentBasisV80:
    """Saved parameter-space tangent basis V = [n_z z' | n_c C | n_k K] + whitening.

    Supports both the promoted 112-D formula-free universal basis (``16 z' + 32 C + 64 K``,
    ``univ_exp_enu_rff``, ~2.1 GB FP16) and legacy 80-D releases (``16 z' + 32 C + 32 K``,
    ~1.29 GB FP16; 0 bytes for ``z'``). Also exported under aliases ``TangentBasisV112``
    and ``TangentBasis``.

    Enables both:
      - Exact on-the-fly JVP scoring on ANY new event batch / brand-new flux, and
      - Exact weight shifting Delta_alpha -> Delta_theta(Delta_alpha) for direct neural
        extreme-universe verification without reweighting.
    """

    c_param_names: list[str]
    k_param_names: list[str]
    dirs_c: Any                         # torch.Tensor [n_c, D_c] (FP16 on disk)
    dirs_k: Any                         # torch.Tensor [n_k, D_k] (FP16 on disk)
    eps_z: float
    eps_c: np.ndarray                   # [n_c]
    eps_k: np.ndarray                   # [n_k]
    z0_vec: np.ndarray                  # [n_z]
    mu_raw: np.ndarray                  # [M]
    sd_raw: np.ndarray                  # [M]
    clip_sigma: float
    mu_post: np.ndarray                 # [M]
    W_ortho: np.ndarray                 # [M, K]
    n_z: int
    n_c: int
    n_k: int
    dial_jac: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_dim(self) -> int:
        return int(self.n_z) + int(self.n_c) + int(self.n_k)

    @property
    def basis_recipe(self) -> str:
        return str(self.metadata.get("basis_recipe", "legacy_release_cov"))

    def save(self, path: str | Path) -> Path:
        import torch

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            schema_version=JVP_RELEASE_SCHEMA_VERSION,
            c_param_names=list(self.c_param_names),
            k_param_names=list(self.k_param_names),
            dirs_c=torch.as_tensor(self.dirs_c, dtype=torch.float16).cpu(),
            dirs_k=torch.as_tensor(self.dirs_k, dtype=torch.float16).cpu(),
            eps_z=float(self.eps_z),
            eps_c=np.asarray(self.eps_c, dtype=np.float64),
            eps_k=np.asarray(self.eps_k, dtype=np.float64),
            z0_vec=np.asarray(self.z0_vec, dtype=np.float64),
            mu_raw=np.asarray(self.mu_raw, dtype=np.float64),
            sd_raw=np.asarray(self.sd_raw, dtype=np.float64),
            clip_sigma=float(self.clip_sigma),
            mu_post=np.asarray(self.mu_post, dtype=np.float64),
            W_ortho=np.asarray(self.W_ortho, dtype=np.float64),
            n_z=int(self.n_z),
            n_c=int(self.n_c),
            n_k=int(self.n_k),
            dial_jac=None if self.dial_jac is None else np.asarray(self.dial_jac, dtype=np.float64),
            metadata=dict(self.metadata),
        )
        torch.save(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "TangentBasisV80":
        import torch

        try:
            d = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            d = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            c_param_names=list(d["c_param_names"]),
            k_param_names=list(d["k_param_names"]),
            dirs_c=d["dirs_c"],
            dirs_k=d["dirs_k"],
            eps_z=float(d["eps_z"]),
            eps_c=np.asarray(d["eps_c"], dtype=np.float64),
            eps_k=np.asarray(d["eps_k"], dtype=np.float64),
            z0_vec=np.asarray(d["z0_vec"], dtype=np.float64),
            mu_raw=np.asarray(d["mu_raw"], dtype=np.float64),
            sd_raw=np.asarray(d["sd_raw"], dtype=np.float64),
            clip_sigma=float(d["clip_sigma"]),
            mu_post=np.asarray(d["mu_post"], dtype=np.float64),
            W_ortho=np.asarray(d["W_ortho"], dtype=np.float64),
            n_z=int(d["n_z"]),
            n_c=int(d["n_c"]),
            n_k=int(d["n_k"]),
            dial_jac=None if d.get("dial_jac") is None else np.asarray(d["dial_jac"], dtype=np.float64),
            metadata=dict(d.get("metadata", {})),
        )


STRIPPED_V01_PARAM_PREFIXES: Tuple[str, ...] = (
    "pair_in_cl.",
    "pair_in_tr.",
    "ptr_tr.",
    "tr_e.",
    "tr_o.",
    "tr_bit.",
    "zp_map.",
    "label_map.",
    "dial.0.",
)


def is_stripped_v01_param_name(name: str) -> bool:
    """Return True if ``name`` is a dead ``O65B`` or triplicated ``ZMap`` parameter stripped in v0.1."""
    s = str(name)
    return s.startswith(STRIPPED_V01_PARAM_PREFIXES) or ".zp_map." in s or ".label_map." in s


def infer_stripped_v01_param_numel(mod: Any, name: str) -> Optional[int]:
    """Infer exact legacy v0.0 ``numel()`` for a stripped ``O65B`` parameter on ``KinematicsGeneratorK91``."""
    s = str(name)
    if s == "dial.0.weight":
        return 0
    pair_in = getattr(mod, "pair_in", None)
    w = getattr(pair_in, "weight", None)
    if w is None or getattr(w, "ndim", 0) != 2:
        return None
    h_dim, in_pair = int(w.shape[0]), int(w.shape[1])
    exact_table = {
        "pair_in_cl.weight": h_dim * (in_pair + 3),
        "pair_in_cl.bias": h_dim,
        "pair_in_tr.weight": h_dim * (in_pair - 26),
        "pair_in_tr.bias": h_dim,
        "ptr_tr.weight": h_dim,
        "ptr_tr.bias": 1,
        "tr_e.weight": 4 * h_dim,
        "tr_e.bias": h_dim,
        "tr_o.weight": 25 * h_dim,
        "tr_o.bias": h_dim,
        "tr_bit.weight": h_dim,
        "tr_bit.bias": 1,
    }
    return exact_table.get(s)


def align_tangent_params_and_dirs(
    mod: Any,
    allowed_names: Sequence[str],
    dirs: Any = None,
    *,
    saved_numels: Optional[Sequence[int]] = None,
) -> Tuple[list[str], list[Any], Any]:
    """Resolve ``(live_names, live_params, aligned_dirs)`` against ``mod``, slicing out stripped v0.1 keys."""
    import torch

    by_name = dict(mod.named_parameters())
    missing = [n for n in allowed_names if n not in by_name]
    if not missing:
        return list(allowed_names), [by_name[n] for n in allowed_names], dirs

    unexpected = [n for n in missing if not is_stripped_v01_param_name(n)]
    if unexpected:
        raise KeyError(f"Missing expected tangent-basis parameters: {unexpected[:5]}")

    live_names = [n for n in allowed_names if n in by_name]
    live_params = [by_name[n] for n in live_names]
    if dirs is None:
        return live_names, live_params, None

    dirs_t = torch.as_tensor(dirs)
    total_cols = int(dirs_t.shape[1]) if dirs_t.ndim == 2 else 0
    live_total = sum(int(p.numel()) for p in live_params)
    if total_cols == live_total:
        return live_names, live_params, dirs_t

    numels: list[Optional[int]] = []
    for idx, n in enumerate(allowed_names):
        if n in by_name:
            numels.append(int(by_name[n].numel()))
        elif saved_numels is not None and idx < len(saved_numels):
            numels.append(int(saved_numels[idx]))
        else:
            numels.append(infer_stripped_v01_param_numel(mod, n))

    unknown_idx = [i for i, v in enumerate(numels) if v is None]
    if len(unknown_idx) == 1:
        known_sum = sum(int(v) for v in numels if v is not None)
        rem = total_cols - known_sum
        if rem >= 0:
            numels[unknown_idx[0]] = rem
            unknown_idx = []

    if unknown_idx or sum(int(v or 0) for v in numels) != total_cols:
        bad_names = [allowed_names[i] for i in unknown_idx] or missing
        raise RuntimeError(
            f"Cannot align legacy TangentBasis dirs (cols={total_cols}, live={live_total}) for stripped keys {bad_names}"
        )

    keep_slices: list[slice] = []
    off = 0
    for n, sz_opt in zip(allowed_names, numels):
        sz = int(sz_opt or 0)
        if n in by_name and sz > 0:
            keep_slices.append(slice(off, off + sz))
        off += sz

    if not keep_slices:
        aligned = dirs_t[:, :0]
    else:
        aligned = torch.cat([dirs_t[:, sl] for sl in keep_slices], dim=1)
    return live_names, live_params, aligned


def filter_trainable_params(
    mod: Any,
    allowed_names: Optional[Sequence[str]] = None,
    *,
    allow_stripped_v01: bool = True,
) -> Tuple[list[str], list[Any]]:
    """Select trainable parameters in canonical order (gracefully skipping stripped v0.1 ``O65B`` keys)."""
    if allowed_names is not None:
        if allow_stripped_v01:
            names, params, _ = align_tangent_params_and_dirs(mod, allowed_names, None)
            return names, params
        by_name = dict(mod.named_parameters())
        missing = [n for n in allowed_names if n not in by_name]
        if missing:
            raise KeyError(f"Missing expected tangent-basis parameters: {missing[:5]}")
        return list(allowed_names), [by_name[n] for n in allowed_names]
    names, params = [], []
    for n, p in mod.named_parameters():
        if n.startswith("zp_") or ".zp_" in n or is_stripped_v01_param_name(n):
            continue
        if not p.requires_grad:
            continue
        names.append(n)
        params.append(p)
    return names, params


def _flatten_params(params: Sequence[Any]):
    import torch

    if not params:
        return torch.zeros(0, dtype=torch.float32)
    return torch.cat([p.detach().reshape(-1).float() for p in params])


def _add_flat_inplace(params: Sequence[Any], vec: Any, scale: float) -> None:
    import torch

    off = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.add_(vec[off : off + n].reshape(p.shape).to(device=p.device, dtype=p.dtype), alpha=scale)
            off += n


def _copy_flat_inplace(params: Sequence[Any], vec: Any) -> None:
    import torch

    off = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(vec[off : off + n].reshape(p.shape).to(device=p.device, dtype=p.dtype))
            off += n


def compute_exact_param_deltas(
    basis: TangentBasisV80,
    delta_alpha: np.ndarray,
    *,
    dirs_c_override: Any = None,
    dirs_k_override: Any = None,
) -> Dict[str, Any]:
    """Map a whitened universe shift ``delta_alpha`` -> exact ``(delta_z, delta_c_flat, delta_k_flat)``."""
    import torch

    coeffs = map_alpha_to_raw_direction_coeffs(delta_alpha, basis.sd_raw, basis.W_ortho)
    nz, nc, nk = basis.n_z, basis.n_c, basis.n_k
    dz = coeffs[:nz].copy()
    cc = torch.as_tensor(coeffs[nz : nz + nc], dtype=torch.float32)
    ck = torch.as_tensor(coeffs[nz + nc : nz + nc + nk], dtype=torch.float32)
    dc_mat = basis.dirs_c if dirs_c_override is None else dirs_c_override
    dk_mat = basis.dirs_k if dirs_k_override is None else dirs_k_override
    dc_flat = (cc @ torch.as_tensor(dc_mat).float()) if nc > 0 else torch.zeros(0, dtype=torch.float32)
    dk_flat = (ck @ torch.as_tensor(dk_mat).float()) if nk > 0 else torch.zeros(0, dtype=torch.float32)
    return dict(
        coeffs=coeffs,
        delta_z=dz,
        delta_c_flat=dc_flat,
        delta_k_flat=dk_flat,
    )


def apply_alpha_shift_to_model(
    ctx: Any,
    basis: TangentBasisV80,
    delta_alpha: np.ndarray,
    *,
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Apply a universe shift ``delta_alpha`` directly to ``(z', C, K)`` weights in-place (stripped-key safe)."""
    import torch

    c_names, c_params, dirs_c_al = align_tangent_params_and_dirs(
        ctx.c,
        basis.c_param_names,
        basis.dirs_c,
        saved_numels=basis.metadata.get("c_param_numels"),
    )
    k_names, k_params, dirs_k_al = align_tangent_params_and_dirs(
        ctx.k,
        basis.k_param_names,
        basis.dirs_k,
        saved_numels=basis.metadata.get("k_param_numels"),
    )
    zmap = ctx.zp_context.zmap if hasattr(ctx, "zp_context") else ctx.zmap
    dev = c_params[0].device if c_params else (k_params[0].device if k_params else zmap.free_u.device)

    snap = dict(
        c_names=c_names,
        k_names=k_names,
        c0_flat=_flatten_params(c_params).cpu(),
        k0_flat=_flatten_params(k_params).cpu(),
        z0=zmap.free_u.detach().cpu().clone(),
    )

    deltas = compute_exact_param_deltas(
        basis,
        delta_alpha,
        dirs_c_override=dirs_c_al,
        dirs_k_override=dirs_k_al,
    )
    with torch.no_grad():
        if basis.n_z > 0:
            dz_t = torch.as_tensor(deltas["delta_z"], device=zmap.free_u.device, dtype=zmap.free_u.dtype)
            zmap.free_u.add_(dz_t, alpha=float(scale))
        if basis.n_c > 0 and c_params:
            _add_flat_inplace(c_params, deltas["delta_c_flat"].to(dev), float(scale))
        if basis.n_k > 0 and k_params:
            _add_flat_inplace(k_params, deltas["delta_k_flat"].to(dev), float(scale))
    return snap


def restore_model_snapshot(ctx: Any, snapshot: Mapping[str, Any]) -> None:
    """Restore ``(z', C, K)`` weights saved by ``apply_alpha_shift_to_model``."""
    import torch

    _, c_params = filter_trainable_params(ctx.c, snapshot["c_names"])
    _, k_params = filter_trainable_params(ctx.k, snapshot["k_names"])
    zmap = ctx.zp_context.zmap if hasattr(ctx, "zp_context") else ctx.zmap
    with torch.no_grad():
        zmap.free_u.copy_(snapshot["z0"].to(device=zmap.free_u.device, dtype=zmap.free_u.dtype))
        if c_params:
            _copy_flat_inplace(c_params, snapshot["c0_flat"].to(c_params[0].device))
        if k_params:
            _copy_flat_inplace(k_params, snapshot["k0_flat"].to(k_params[0].device))


def evaluate_raw_scores_jvp(
    eval_c_fn,
    eval_k_fn,
    z_vec_tensor: Any,
    c_params: Sequence[Any],
    k_params: Sequence[Any],
    dirs_c: Any,
    dirs_k: Any,
    eps_z: float,
    eps_c: Sequence[float],
    eps_k: Sequence[float],
    *,
    central_z: bool = True,
    central_c: bool = True,
    central_k: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact per-event directional derivatives ``s_k(x_i) = grad_theta log p(x_i) . v_k``.

    Exception-safe (guaranteed ``try...finally`` weight restoration on ``z'``, ``C``, and ``K``)
    and accumulates all tangent columns into a single preallocated device ``float32`` buffer,
    performing **one** host transfer at exit instead of ``112+`` synchronous per-direction stalls.
    """
    import torch

    with torch.no_grad():
        lc0 = eval_c_fn().double()
        lk0 = eval_k_fn().double()
        dev = lc0.device
        l0 = lc0 + lk0
        ok_gpu = torch.isfinite(lc0) & torch.isfinite(lk0)
        N = int(ok_gpu.numel())

        nz = int(z_vec_tensor.numel()) if z_vec_tensor is not None else 0
        nc = int(len(dirs_c))
        nk = int(len(dirs_k))
        psi_gpu = torch.zeros((N, nz + nc + nk), dtype=torch.float32, device=dev)
        zero_f32 = torch.zeros(N, dtype=torch.float32, device=dev)

        if nz > 0:
            z0 = z_vec_tensor.detach().clone()
            ez = float(eps_z)
            try:
                for a in range(nz):
                    z_vec_tensor.copy_(z0)
                    z_vec_tensor.view(-1)[a] += ez
                    lp_p = eval_c_fn().double() + eval_k_fn().double()
                    if central_z:
                        z_vec_tensor.copy_(z0)
                        z_vec_tensor.view(-1)[a] -= ez
                        lp_m = eval_c_fn().double() + eval_k_fn().double()
                        sa = (lp_p - lp_m) / (2.0 * ez)
                    else:
                        sa = (lp_p - l0) / ez
                    psi_gpu[:, a] = torch.where(ok_gpu & torch.isfinite(sa), sa.float(), zero_f32)
            finally:
                z_vec_tensor.copy_(z0)

        if nc > 0 and c_params:
            c0_flat = _flatten_params(c_params).to(dev)
            dirs_c_t = torch.as_tensor(dirs_c, device=dev, dtype=torch.float32)
            try:
                for j in range(nc):
                    ej = float(eps_c[j])
                    dj = dirs_c_t[j]
                    _add_flat_inplace(c_params, dj, +ej)
                    lp_p = eval_c_fn().double()
                    _copy_flat_inplace(c_params, c0_flat)
                    if central_c:
                        _add_flat_inplace(c_params, dj, -ej)
                        lp_m = eval_c_fn().double()
                        _copy_flat_inplace(c_params, c0_flat)
                        sj = (lp_p - lp_m) / (2.0 * ej)
                    else:
                        sj = (lp_p - lc0) / ej
                    psi_gpu[:, nz + j] = torch.where(ok_gpu & torch.isfinite(sj), sj.float(), zero_f32)
            finally:
                _copy_flat_inplace(c_params, c0_flat)

        if nk > 0 and k_params:
            k0_flat = _flatten_params(k_params).to(dev)
            dirs_k_t = torch.as_tensor(dirs_k, device=dev, dtype=torch.float32)
            try:
                for j in range(nk):
                    ej = float(eps_k[j])
                    dj = dirs_k_t[j]
                    _add_flat_inplace(k_params, dj, +ej)
                    lp_p = eval_k_fn().double()
                    _copy_flat_inplace(k_params, k0_flat)
                    if central_k:
                        _add_flat_inplace(k_params, dj, -ej)
                        lp_m = eval_k_fn().double()
                        _copy_flat_inplace(k_params, k0_flat)
                        sj = (lp_p - lp_m) / (2.0 * ej)
                    else:
                        sj = (lp_p - lk0) / ej
                    psi_gpu[:, nz + nc + j] = torch.where(ok_gpu & torch.isfinite(sj), sj.float(), zero_f32)
            finally:
                _copy_flat_inplace(k_params, k0_flat)

    return psi_gpu.cpu().numpy(), ok_gpu.cpu().numpy()


def evaluate_scores_jvp_on_ctx(
    ctx: Any,
    chunks: Sequence[Tuple[Any, Any, Dict[str, Any]]],
    basis: TangentBasisV80,
    *,
    central_z: bool = True,
    central_c: bool = True,
    central_k: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact whitened JVP scores ``psi(x_i)`` on prepared GPU chunks (stripped-key safe)."""
    import torch

    _, c_params, dirs_c_al = align_tangent_params_and_dirs(
        ctx.c,
        basis.c_param_names,
        basis.dirs_c,
        saved_numels=basis.metadata.get("c_param_numels"),
    )
    _, k_params, dirs_k_al = align_tangent_params_and_dirs(
        ctx.k,
        basis.k_param_names,
        basis.dirs_k,
        saved_numels=basis.metadata.get("k_param_numels"),
    )
    zmap = ctx.zp_context.zmap if hasattr(ctx, "zp_context") else ctx.zmap

    def eval_c():
        out = []
        with torch.no_grad():
            for _enc, _geo, crow in chunks:
                cc, _ = ctx.c.nll_rows(crow["src"])
                cc = torch.where(crow["ledger_ok"], cc, torch.full_like(cc, float("inf")))
                out.append(-cc.double())
        return torch.cat(out)

    def eval_k():
        out = []
        with torch.no_grad():
            for enc, geo, _crow in chunks:
                kk = ctx.k.nll(enc, geo)[0]
                kk = torch.where(geo["row_ok"], kk, torch.full_like(kk, float("inf")))
                out.append(-kk.double())
        return torch.cat(out)

    psi_raw, ok = evaluate_raw_scores_jvp(
        eval_c,
        eval_k,
        zmap.free_u if basis.n_z > 0 else None,
        c_params,
        k_params,
        dirs_c_al,
        dirs_k_al,
        basis.eps_z,
        basis.eps_c,
        basis.eps_k,
        central_z=central_z,
        central_c=central_c,
        central_k=central_k,
    )
    psi_ortho = apply_whitener(
        psi_raw,
        basis.mu_raw,
        basis.sd_raw,
        basis.mu_post,
        basis.W_ortho,
        clip_sigma=basis.clip_sigma,
    )
    psi_ortho[~ok] = 0.0
    return psi_ortho.astype(np.float32), psi_raw, ok


TangentBasisV112 = TangentBasisV80
TangentBasis = TangentBasisV80


# =============================================================================
# 4. Formula-Free Universal Tangent Probes
# =============================================================================
M_PROTON: float = 0.93827208816
M_NEUTRON: float = 0.93956542052
M_PION_CH: float = 0.13957039
M_PION_0: float = 0.1349768

DEFAULT_TANGENT_BASIS_RECIPE: str = "univ_exp_enu_rff"
DEFAULT_TANGENT_N_Z: int = 16
DEFAULT_TANGENT_N_C: int = 32
DEFAULT_TANGENT_N_K: int = 64
DEFAULT_TANGENT_DIM: int = DEFAULT_TANGENT_N_Z + DEFAULT_TANGENT_N_C + DEFAULT_TANGENT_N_K

SUPPORTED_TANGENT_BASIS_RECIPES: Tuple[str, ...] = (
    "univ_exp_enu_rff",
    "univ_enu_cells",
    "exp120",
    "rff_anova",
    "rff_raw",
)

# Standard Stream-A energy bands [0.10, 9.0) GeV; automatically extended when e_nu > 9.5 GeV.
DEFAULT_ENU_BANDS_9GEV: Tuple[Tuple[float, float], ...] = (
    (0.10, 0.80),
    (0.80, 1.40),
    (1.40, 2.40),
    (2.40, 9.00),
)
DEFAULT_ENU_BANDS_50GEV: Tuple[Tuple[float, float], ...] = (
    (0.10, 0.80),
    (0.80, 1.40),
    (1.40, 2.40),
    (2.40, 9.00),
    (9.00, 20.00),
    (20.00, 50.50),
)

RAW_KINEMATICS_KEYS: Tuple[str, ...] = (
    "e_nu",
    "has_cc",
    "e_lep",
    "p_lep",
    "cos_lep",
    "p_p1",
    "cos_p1",
    "t_p1",
    "dpt",
    "dalpha_t",
    "dphi_t",
    "t_pi1",
    "cos_pi1",
    "n_p",
    "n_n",
    "n_pip",
    "n_pim",
    "n_pi0",
    "n_pi",
    "n_gam",
    "rem_exc",
    "e_avail",
)


def _infer_cc_lepton_pdg(initial_pdg: Optional[np.ndarray], cc_pdg: Optional[int] = None) -> int:
    if cc_pdg is not None:
        return int(cc_pdg)
    if initial_pdg is None or np.asarray(initial_pdg).size == 0:
        return 13
    nu_pdg = int(np.asarray(initial_pdg).reshape(-1, np.asarray(initial_pdg).shape[-1])[0, 0])
    mapping = {14: 13, -14: -13, 12: 11, -12: -11, 16: 15, -16: -15}
    return mapping.get(nu_pdg, 13)


def extract_kinematics_from_lab_arrays(
    final_p4: np.ndarray,
    final_pdg: np.ndarray,
    final_mask: np.ndarray,
    initial_p4: np.ndarray,
    *,
    initial_pdg: Optional[np.ndarray] = None,
    remnant_fields: Optional[Mapping[str, np.ndarray]] = None,
    cc_pdg: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Extract raw per-event lab kinematics needed for universal tangent-basis probes.

    Matches the exact unit and sign conventions of ``explore_zprime_physics_step2.extract_event_kinematics``
    (GeV for energies/momenta, degrees for ``dalpha_t``/``dphi_t``) using only raw lab 4-momenta,
    PDG codes, multiplicities, and remnant excitation (zero QE/resonance formulas).
    """
    p4_lab = np.asarray(final_p4, dtype=np.float64)
    pdg = np.asarray(final_pdg, dtype=np.int64)
    valid = np.asarray(final_mask, dtype=bool)
    ip4 = np.asarray(initial_p4, dtype=np.float64)
    if p4_lab.ndim != 3 or p4_lab.shape[2] != 4:
        raise ValueError(f"final_p4 must have shape [N, M, 4], got {p4_lab.shape}")

    n_ev = int(p4_lab.shape[0])
    ar = np.arange(n_ev)
    p_nu = ip4[:, 0, :] if ip4.ndim == 3 else ip4
    e_nu = p_nu[:, 0].astype(np.float64)
    p_nu_vec = p_nu[:, 1:4].astype(np.float64)
    p_nu_norm = np.maximum(np.linalg.norm(p_nu_vec, axis=-1), 1e-12)
    p_nu_hat = p_nu_vec / p_nu_norm[:, None]

    lep_pdg = _infer_cc_lepton_pdg(initial_pdg, cc_pdg)
    non_rem = valid & (np.abs(pdg) < 1_000_000_000)

    is_cc_slot = non_rem & (pdg == lep_pdg)
    has_cc = is_cc_slot.any(axis=1)
    e_slot = p4_lab[..., 0]
    idx_cc = np.argmax(np.where(is_cc_slot, e_slot, -1.0), axis=1)
    lep_p4 = np.where(has_cc[:, None], p4_lab[ar, idx_cc], 0.0)
    e_lep = lep_p4[:, 0]
    p_lep_vec = lep_p4[:, 1:4]
    p_lep = np.linalg.norm(p_lep_vec, axis=-1)
    cos_lep = np.where(has_cc & (p_lep > 1e-9), (p_lep_vec * p_nu_hat).sum(-1) / np.maximum(p_lep, 1e-9), np.nan)

    is_p = non_rem & (pdg == 2212)
    is_n = non_rem & (pdg == 2112)
    is_pip = non_rem & (pdg == 211)
    is_pim = non_rem & (pdg == -211)
    is_pi0 = non_rem & (pdg == 111)
    is_gam = non_rem & (pdg == 22)
    is_pi = is_pip | is_pim | is_pi0

    n_p = is_p.sum(axis=1).astype(np.float64)
    n_n = is_n.sum(axis=1).astype(np.float64)
    n_pip = is_pip.sum(axis=1).astype(np.float64)
    n_pim = is_pim.sum(axis=1).astype(np.float64)
    n_pi0 = is_pi0.sum(axis=1).astype(np.float64)
    n_pi = is_pi.sum(axis=1).astype(np.float64)
    n_gam = is_gam.sum(axis=1).astype(np.float64)

    p_mag = np.linalg.norm(p4_lab[..., 1:4], axis=-1)
    has_p = n_p >= 1.0
    idx_p = np.argmax(np.where(is_p, p_mag, -1.0), axis=1)
    p4_p1 = np.where(has_p[:, None], p4_lab[ar, idx_p], 0.0)
    p_p1_vec = p4_p1[:, 1:4]
    p_p1 = np.where(has_p, np.linalg.norm(p_p1_vec, axis=-1), np.nan)
    t_p1 = np.where(has_p, np.maximum(p4_p1[:, 0] - M_PROTON, 0.0), np.nan)
    cos_p1 = np.where(has_p & (p_p1 > 1e-9), (p_p1_vec * p_nu_hat).sum(-1) / np.maximum(p_p1, 1e-9), np.nan)

    pt_l = p_lep_vec - ((p_lep_vec * p_nu_hat).sum(-1, keepdims=True)) * p_nu_hat
    pt_p = p_p1_vec - ((p_p1_vec * p_nu_hat).sum(-1, keepdims=True)) * p_nu_hat
    dpt_vec = pt_l + pt_p
    dpt = np.where(has_cc & has_p, np.linalg.norm(dpt_vec, axis=-1), np.nan)
    pt_l_n = np.linalg.norm(pt_l, axis=-1)
    pt_p_n = np.linalg.norm(pt_p, axis=-1)
    cos_at = np.clip(((-pt_l * dpt_vec).sum(-1)) / np.maximum(pt_l_n * np.maximum(dpt, 1e-9), 1e-9), -1.0, 1.0)
    dalpha_t = np.where(has_cc & has_p & (pt_l_n > 1e-6) & (dpt > 1e-6), np.degrees(np.arccos(cos_at)), np.nan)
    cos_ph = np.clip(((-pt_l * pt_p).sum(-1)) / np.maximum(pt_l_n * pt_p_n, 1e-9), -1.0, 1.0)
    dphi_t = np.where(has_cc & has_p & (pt_l_n > 1e-6) & (pt_p_n > 1e-6), np.degrees(np.arccos(cos_ph)), np.nan)

    has_pi = n_pi >= 1.0
    idx_pi = np.argmax(np.where(is_pi, p_mag, -1.0), axis=1)
    p4_pi1 = np.where(has_pi[:, None], p4_lab[ar, idx_pi], 0.0)
    pdg_pi1 = np.where(has_pi, pdg[ar, idx_pi], 0)
    m_pi1 = np.where(pdg_pi1 == 111, M_PION_0, M_PION_CH)
    t_pi1 = np.where(has_pi, np.maximum(p4_pi1[:, 0] - m_pi1, 0.0), np.nan)
    p_pi1 = np.linalg.norm(p4_pi1[:, 1:4], axis=-1)
    cos_pi1 = np.where(has_pi & (p_pi1 > 1e-9), (p4_pi1[:, 1:4] * p_nu_hat).sum(-1) / np.maximum(p_pi1, 1e-9), np.nan)

    rem_exc = np.zeros(n_ev, dtype=np.float64)
    if remnant_fields is not None:
        if "rem_exc" in remnant_fields:
            rem_exc = np.maximum(np.asarray(remnant_fields["rem_exc"], dtype=np.float64), 0.0)
        elif "remnant_mass" in remnant_fields and "remnant_floor" in remnant_fields:
            rm = np.asarray(remnant_fields["remnant_mass"], dtype=np.float64)
            rf = np.asarray(remnant_fields["remnant_floor"], dtype=np.float64)
            rv = np.asarray(remnant_fields.get("remnant_variable", np.ones(n_ev, dtype=bool)), dtype=bool)
            rem_exc = np.where(rv, np.maximum(rm - rf, 0.0), 0.0)

    t_all_p = np.where(is_p, np.maximum(e_slot - M_PROTON, 0.0), 0.0).sum(axis=1)
    t_all_pic = np.where(is_pip | is_pim, np.maximum(e_slot - M_PION_CH, 0.0), 0.0).sum(axis=1)
    e_all_em = np.where(is_pi0 | is_gam, np.maximum(e_slot, 0.0), 0.0).sum(axis=1)
    e_avail = t_all_p + t_all_pic + e_all_em

    return dict(
        e_nu=e_nu,
        has_cc=has_cc,
        e_lep=e_lep,
        p_lep=p_lep,
        cos_lep=cos_lep,
        p_p1=p_p1,
        cos_p1=cos_p1,
        t_p1=t_p1,
        dpt=dpt,
        dalpha_t=dalpha_t,
        dphi_t=dphi_t,
        t_pi1=t_pi1,
        cos_pi1=cos_pi1,
        n_p=n_p,
        n_n=n_n,
        n_pip=n_pip,
        n_pim=n_pim,
        n_pi0=n_pi0,
        n_pi=n_pi,
        n_gam=n_gam,
        rem_exc=rem_exc,
        e_avail=e_avail,
    )


def _pca_compress_block(H: np.ndarray, n_fit: int, n_keep: int) -> np.ndarray:
    """Fit-half-only PCA compression of a probe block to unit-variance orthogonal columns."""
    if H.ndim != 2 or H.shape[1] == 0:
        return np.zeros((H.shape[0], 0), dtype=np.float64)
    nf = int(n_fit)
    Hc = H - H[:nf].mean(axis=0, keepdims=True)
    sd = np.std(Hc[:nf], axis=0, keepdims=True)
    keep_c = sd[0] > 1e-8
    if not np.any(keep_c):
        return np.zeros((H.shape[0], 0), dtype=np.float64)
    Hc = Hc[:, keep_c] / sd[:, keep_c]
    _, sv, Vt = np.linalg.svd(Hc[:nf], full_matrices=False)
    k = min(int(n_keep), int(np.sum(sv > 1e-6 * max(float(sv[0]), 1e-30))))
    if k <= 0:
        return np.zeros((H.shape[0], 0), dtype=np.float64)
    P = Hc @ Vt[:k].T
    P = P - P[:nf].mean(axis=0, keepdims=True)
    P = P / np.maximum(P[:nf].std(axis=0, keepdims=True), 1e-8)
    return P.astype(np.float64)


def build_exp120_probes(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: Optional[int] = None,
    seed: int = 20261204,
) -> np.ndarray:
    """High-rank strictly flux-blind (E_nu-blind) 1D+2D experimental lab histograms (up to 96 PCA probes)."""
    _ = seed
    n_ev = int(len(kin["e_nu"]))
    nf = (n_ev // 2) if n_fit is None else int(n_fit)
    if not (1 <= nf <= n_ev):
        raise ValueError(f"n_fit={nf} out of bounds for N={n_ev}")

    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    n_pi = np.asarray(kin["n_pi"], dtype=np.float64)
    n_p = np.asarray(kin["n_p"], dtype=np.float64)
    cc0pi = has_cc & (n_pi == 0)
    cc0pi_p = cc0pi & (n_p >= 1)
    cc1pi = has_cc & (n_pi == 1)

    cols: List[np.ndarray] = []

    def add_1d(mask: np.ndarray, x: np.ndarray, edges: Sequence[float]) -> None:
        xv = np.asarray(x, dtype=np.float64)
        m = mask & np.isfinite(xv)
        for lo, hi in zip(edges[:-1], edges[1:]):
            ind = (m & (xv >= lo) & (xv < hi)).astype(np.float64)
            if ind[:nf].mean() > 5e-4:
                cols.append(ind - ind[:nf].mean())

    def add_2d(mask: np.ndarray, x: np.ndarray, ex: Sequence[float], y: np.ndarray, ey: Sequence[float]) -> None:
        xv = np.asarray(x, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        m = mask & np.isfinite(xv) & np.isfinite(yv)
        for x0, x1 in zip(ex[:-1], ex[1:]):
            mx = m & (xv >= x0) & (xv < x1)
            for y0, y1 in zip(ey[:-1], ey[1:]):
                ind = (mx & (yv >= y0) & (yv < y1)).astype(np.float64)
                if ind[:nf].mean() > 8e-4:
                    cols.append(ind - ind[:nf].mean())

    add_1d(cc0pi, kin["p_lep"], [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.05, 1.3, 1.65, 2.1, 2.8, 4.0, 10.0, 50.0])
    add_1d(cc0pi, kin["cos_lep"], [-1.0, -0.4, 0.0, 0.3, 0.55, 0.72, 0.84, 0.91, 0.96, 1.01])
    add_1d(cc0pi_p, kin["p_p1"], [0.2, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.6, 2.2, 5.0])
    add_1d(cc0pi_p, kin["cos_p1"], [-1.0, -0.2, 0.2, 0.5, 0.72, 0.86, 0.94, 1.01])
    add_1d(cc0pi_p, kin["dpt"], [0.0, 0.08, 0.16, 0.24, 0.34, 0.48, 0.68, 1.0, 2.0])
    add_1d(cc0pi_p, kin["dalpha_t"], [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.1])
    add_1d(has_cc, kin["e_avail"], [0.0, 0.1, 0.22, 0.38, 0.6, 0.9, 1.35, 2.0, 3.2, 8.0, 50.0])
    add_1d(cc1pi, kin["t_pi1"], [0.0, 0.08, 0.16, 0.26, 0.42, 0.7, 1.2, 2.5, 10.0])

    add_2d(cc0pi, kin["p_lep"], [0.15, 0.5, 0.85, 1.35, 2.8, 50.0], kin["cos_lep"], [-1.0, 0.35, 0.72, 0.9, 1.01])
    add_2d(cc0pi_p, kin["p_p1"], [0.25, 0.55, 0.85, 1.6, 5.0], kin["cos_p1"], [-1.0, 0.35, 0.75, 1.01])
    add_2d(cc0pi_p, kin["dpt"], [0.0, 0.18, 0.35, 0.7, 2.0], kin["dalpha_t"], [0.0, 60.0, 120.0, 180.1])

    for cond in [
        has_cc,
        cc0pi,
        cc0pi & (n_p == 0),
        cc0pi & (n_p == 1),
        cc0pi & (n_p >= 2),
        cc1pi & (np.asarray(kin["n_pip"]) == 1),
        cc1pi & (np.asarray(kin["n_pi0"]) == 1),
        has_cc & (n_pi >= 2),
        cc0pi & (np.asarray(kin["n_n"]) >= 1),
        cc0pi & (np.asarray(kin["n_gam"]) >= 1),
    ]:
        ind = np.asarray(cond, dtype=np.float64)
        if ind[:nf].std() > 1e-8:
            cols.append(ind - ind[:nf].mean())

    if not cols:
        raise ValueError("build_exp120_probes found zero populated histogram columns on fit-half")

    H = np.stack(cols, axis=1)
    P = _pca_compress_block(H, nf, 96)
    return P.astype(np.float32)


def build_raw_enu_cells(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: int,
    e_bands: Optional[Sequence[Tuple[float, float]]] = None,
) -> np.ndarray:
    """Generic formula-free topology-stratified 2D/3D cells of raw (E_nu, p_lep, cos_lep) & (E_nu, E_avail).

    Uses ZERO derived physics variables (no omega, q3, domega, Q^2, W, or STVs).
    Automatically extends energy bands above 9 GeV when high-energy (up to 50 GeV) rows exist.
    """
    e_nu = np.asarray(kin["e_nu"], dtype=np.float64)
    p_lep = np.asarray(kin["p_lep"], dtype=np.float64)
    cos_l = np.asarray(kin["cos_lep"], dtype=np.float64)
    e_av = np.asarray(kin["e_avail"], dtype=np.float64)
    p_p1 = np.asarray(kin["p_p1"], dtype=np.float64)
    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    n_pi = np.asarray(kin["n_pi"], dtype=np.float64)
    n_p = np.asarray(kin["n_p"], dtype=np.float64)
    cc0pi = has_cc & (n_pi == 0)
    cc1pi = has_cc & (n_pi == 1)

    nf = int(n_fit)
    if e_bands is None:
        max_e_fit = float(np.nanmax(e_nu[:nf])) if nf > 0 else 0.0
        bands = DEFAULT_ENU_BANDS_50GEV if max_e_fit > 9.5 else DEFAULT_ENU_BANDS_9GEV
    else:
        bands = tuple((float(lo), float(hi)) for lo, hi in e_bands)

    cols: List[np.ndarray] = []

    def add_2d_quantile_grid(mask: np.ndarray, x: np.ndarray, nx: int, y: np.ndarray, ny: int) -> None:
        m_fit = mask[:nf] & np.isfinite(x[:nf]) & np.isfinite(y[:nf])
        if int(m_fit.sum()) < 40:
            return
        ex = np.quantile(x[:nf][m_fit], np.linspace(0.0, 1.0, nx + 1))
        ey = np.quantile(y[:nf][m_fit], np.linspace(0.0, 1.0, ny + 1))
        ex[0] -= 1e-6
        ex[-1] += 1e-6
        ey[0] -= 1e-6
        ey[-1] += 1e-6
        m_all = mask & np.isfinite(x) & np.isfinite(y)
        for ix in range(nx):
            mx = m_all & (x >= ex[ix]) & (x < ex[ix + 1])
            for iy in range(ny):
                ind = (mx & (y >= ey[iy]) & (y < ey[iy + 1])).astype(np.float64)
                if ind[:nf].mean() > 3e-4:
                    cols.append(ind - ind[:nf].mean())

    def add_1d_quantile_grid(mask: np.ndarray, x: np.ndarray, nx: int) -> None:
        m_fit = mask[:nf] & np.isfinite(x[:nf])
        if int(m_fit.sum()) < 30:
            return
        ex = np.quantile(x[:nf][m_fit], np.linspace(0.0, 1.0, nx + 1))
        ex[0] -= 1e-6
        ex[-1] += 1e-6
        m_all = mask & np.isfinite(x)
        for ix in range(nx):
            ind = (m_all & (x >= ex[ix]) & (x < ex[ix + 1])).astype(np.float64)
            if ind[:nf].mean() > 3e-4:
                cols.append(ind - ind[:nf].mean())

    for elo, ehi in bands:
        em = (e_nu >= elo) & (e_nu < ehi)
        add_2d_quantile_grid(cc0pi & em, p_lep, 6, cos_l, 4)
        add_1d_quantile_grid(cc0pi & em, e_av, 5)
        add_1d_quantile_grid(cc0pi & (n_p >= 1) & em, p_p1, 4)
        add_2d_quantile_grid(cc1pi & em, p_lep, 4, cos_l, 3)
        add_1d_quantile_grid(cc1pi & em, e_av, 4)

    if not cols:
        raise ValueError("build_raw_enu_cells produced zero populated cells on fit-half")
    return np.stack(cols, axis=1)


def build_topo_stratified_rff(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: int,
    seed: int = 20261225,
) -> np.ndarray:
    """Topology-stratified Block-ANOVA RFFs on raw N-body particle kinematics (ZERO domain formulas)."""
    nf = int(n_fit)
    has_cc = np.asarray(kin["has_cc"], dtype=bool)
    n_pi = np.asarray(kin["n_pi"], dtype=np.float64)
    n_p = np.asarray(kin["n_p"], dtype=np.float64)
    cc0pi = has_cc & (n_pi == 0)
    cc0pi_p = cc0pi & (n_p >= 1)
    cc1pi = has_cc & (n_pi == 1)

    e_nu = np.asarray(kin["e_nu"], dtype=np.float64)
    e_hi_clip = 55.0 if (nf > 0 and float(np.nanmax(e_nu[:nf])) > 9.5) else 10.0

    p_lep = np.nan_to_num(np.asarray(kin["p_lep"], dtype=np.float64), nan=0.0)
    cos_l = np.nan_to_num(np.asarray(kin["cos_lep"], dtype=np.float64), nan=0.0)
    sin_l = np.sqrt(np.clip(1.0 - cos_l * cos_l, 0.0, 1.0))
    pz_l, pt_l = p_lep * cos_l, p_lep * sin_l
    e_l = np.nan_to_num(np.asarray(kin["e_lep"], dtype=np.float64), nan=0.0)

    p_p = np.nan_to_num(np.asarray(kin["p_p1"], dtype=np.float64), nan=0.0)
    cos_p = np.nan_to_num(np.asarray(kin["cos_p1"], dtype=np.float64), nan=0.0)
    sin_p = np.sqrt(np.clip(1.0 - cos_p * cos_p, 0.0, 1.0))
    pz_p, pt_p = p_p * cos_p, p_p * sin_p
    t_p = np.nan_to_num(np.asarray(kin["t_p1"], dtype=np.float64), nan=0.0)
    dphi_rad = np.radians(np.nan_to_num(np.asarray(kin["dphi_t"], dtype=np.float64), nan=90.0))
    cos_dphi = np.where(cc0pi_p, np.cos(dphi_rad), 0.0)

    t_pi = np.nan_to_num(np.asarray(kin["t_pi1"], dtype=np.float64), nan=0.0)
    cos_pi = np.nan_to_num(np.asarray(kin["cos_pi1"], dtype=np.float64), nan=0.0)
    p_pi = np.sqrt(np.maximum(t_pi * (t_pi + 2.0 * M_PION_CH), 0.0))
    pz_pi = p_pi * cos_pi
    pt_pi = p_pi * np.sqrt(np.clip(1.0 - cos_pi * cos_pi, 0.0, 1.0))

    raw_feats = np.stack(
        [
            np.log(np.clip(e_nu, 0.1, e_hi_clip)),
            e_l,
            pt_l,
            pz_l,
            t_p,
            pt_p,
            pz_p,
            cos_dphi,
            t_pi,
            pt_pi,
            pz_pi,
            np.log1p(np.maximum(np.asarray(kin["rem_exc"], dtype=np.float64), 0.0)),
            n_p,
            np.asarray(kin["n_n"], dtype=np.float64),
            np.log1p(np.maximum(np.asarray(kin["e_avail"], dtype=np.float64), 0.0)),
        ],
        axis=1,
    ).astype(np.float64)

    rng = np.random.default_rng(seed)
    block_specs = [
        (cc0pi, [0, 1, 2, 3], 24),
        (cc0pi_p, [0, 2, 3, 4, 5, 6, 7], 24),
        (cc1pi, [0, 1, 3, 8, 9, 10], 16),
        (cc0pi, [0, 11, 12, 13, 14], 12),
    ]
    blocks: List[np.ndarray] = []
    for mask, cols, m_tot in block_specs:
        m_fit = mask[:nf]
        if int(m_fit.sum()) < 20:
            continue
        Xb_raw = raw_feats[:, cols]
        med = np.median(Xb_raw[:nf][m_fit], axis=0, keepdims=True)
        iqr = np.quantile(Xb_raw[:nf][m_fit], 0.75, axis=0, keepdims=True) - np.quantile(
            Xb_raw[:nf][m_fit], 0.25, axis=0, keepdims=True
        )
        sd = np.std(Xb_raw[:nf][m_fit], axis=0, keepdims=True)
        sc = np.where(iqr > 1e-4, iqr / 1.349, np.maximum(sd, 1e-4))
        Xb = 3.5 * np.tanh((Xb_raw - med) / (3.5 * sc))
        Db = len(cols)
        m1 = m_tot // 3
        m2 = m_tot // 3
        m3 = m_tot - m1 - m2
        for inv_len, mc in [(0.40, m1), (1.00, m2), (2.20, m3)]:
            W = rng.standard_normal((Db, mc)) * (inv_len / math.sqrt(Db)) * math.sqrt(2.5)
            b = rng.uniform(0.0, 2.0 * math.pi, size=(1, mc))
            F = np.cos(Xb @ W + b)
            F_mean = F[:nf][m_fit].mean(axis=0, keepdims=True)
            Fm = np.where(mask[:, None], F - F_mean, 0.0)
            blocks.append(Fm)
    if not blocks:
        raise ValueError("build_topo_stratified_rff found zero populated topology masks on fit-half")
    return np.hstack(blocks)


def build_universal_enu_probes(
    kin: Mapping[str, np.ndarray],
    *,
    n_fit: Optional[int] = None,
    recipe: str = DEFAULT_TANGENT_BASIS_RECIPE,
    seed_exp: int = 20261204,
    seed_rff: int = 20261225,
    e_bands: Optional[Sequence[Tuple[float, float]]] = None,
) -> np.ndarray:
    """Assemble equalized formula-free universal probe matrix (strictly fit-half calibrated).

    Supported recipes:
      - ``univ_exp_enu_rff`` (promoted 112D default): 48 ``exp120`` PCA + 56 raw ``E_nu``-cell PCA
        + 24 topology-stratified Block-ANOVA RFF PCA = 128 equalized probes (zero domain formulas).
      - ``univ_enu_cells``: 64 ``exp120`` PCA + 64 raw ``E_nu``-cell PCA = 128 probes.
      - ``exp120``: up to 96 flux-blind lab-histogram PCA probes.
      - ``rff_anova``: up to 76 topology-stratified Block-ANOVA RFF probes.
    """
    n_ev = int(len(kin["e_nu"]))
    nf = n_ev if n_fit is None else int(n_fit)
    if not (1 <= nf <= n_ev):
        raise ValueError(f"n_fit={nf} out of bounds for N={n_ev}")

    rec = str(recipe).strip().lower()
    if rec == "univ_exp_enu_rff":
        P_exp = build_exp120_probes(kin, n_fit=nf, seed=seed_exp).astype(np.float64)
        H_enu = build_raw_enu_cells(kin, n_fit=nf, e_bands=e_bands)
        H_rff = build_topo_stratified_rff(kin, n_fit=nf, seed=seed_rff)
        B1 = _pca_compress_block(P_exp, nf, 48)
        B2 = _pca_compress_block(H_enu, nf, 56)
        B3 = _pca_compress_block(H_rff, nf, 24)
        P = np.hstack([B1, B2, B3])
    elif rec == "univ_enu_cells":
        P_exp = build_exp120_probes(kin, n_fit=nf, seed=seed_exp).astype(np.float64)
        H_enu = build_raw_enu_cells(kin, n_fit=nf, e_bands=e_bands)
        B1 = _pca_compress_block(P_exp, nf, 64)
        B2 = _pca_compress_block(H_enu, nf, 64)
        P = np.hstack([B1, B2])
    elif rec == "exp120":
        P = build_exp120_probes(kin, n_fit=nf, seed=seed_exp).astype(np.float64)
    elif rec == "rff_anova":
        H_rff = build_topo_stratified_rff(kin, n_fit=nf, seed=seed_rff)
        P = _pca_compress_block(H_rff, nf, 76)
    elif rec == "rff_raw":
        P = build_topo_stratified_rff(kin, n_fit=nf, seed=seed_rff)
    else:
        raise ValueError(
            f"Unsupported universal probe recipe={recipe!r}; expected one of "
            f"SUPPORTED_TANGENT_BASIS_RECIPES"
        )

    P = P - P[:nf].mean(axis=0, keepdims=True)
    P = P / np.maximum(P[:nf].std(axis=0, keepdims=True), 1e-8)
    return P.astype(np.float32)




# =============================================================================
# 5. Score-Basis Exponential-Tilt Solver & Suite Operators
# =============================================================================
NAMED_SCALARS = [
    ("cc_ge1_pi0", "x3", "cc pi0 count", lambda n: np.arange(n) >= 1),
    ("1p0pi_ge1_n", "cmp", "mockexpcompact_score_focus_onep0pi_nucleon_counts", lambda n: (np.arange(n) % 5) >= 1),
    ("cc0pi_ge1_n", "x3", "cc0pi neutron count", lambda n: np.arange(n) >= 1),
    ("cc0pi_0p", "j95", "cc0pi Np x omega", lambda n: (np.arange(n) // 7) == 0),
    ("cc0pi_1p", "j95", "cc0pi Np x omega", lambda n: (np.arange(n) // 7) == 1),
    ("1p0pi_photon", "cmp", "mockexpcompact_score_focus_onep0pi_photon_count", lambda n: np.arange(n) >= 1),
    ("cc_0_pic", "x3", "cc charged-pion count", lambda n: np.arange(n) == 0),
    ("cc1pi_ge2_p", "x3", "cc1pi proton count", lambda n: np.arange(n) >= 2),
]


SCALAR_NAMES = [x[0] for x in NAMED_SCALARS]


def extract_named_scalars_from_shares(suite_shares: Dict[str, np.ndarray], suite_meta: Dict[str, Any]) -> Dict[str, float]:
    """Extract the 8 named scalar fractions (in [0, 1]) from a dict of suite share vectors."""
    out: Dict[str, float] = {}
    for name, su, rid, sel_fn in NAMED_SCALARS:
        ids = list(suite_meta[su]["ids"])
        nb = suite_meta[su]["n_bins"]
        off = suite_meta[su]["offsets"]
        k = ids.index(rid)
        a, b = int(off[k]), int(off[k] + nb[k])
        v = np.asarray(suite_shares[su][a:b], dtype=np.float64)
        s = float(v.sum())
        if s > 0:
            v = v / s
        out[name] = float(v[sel_fn(len(v))].sum())
    return out


def build_suite_operator(h_mat: np.ndarray, offsets: np.ndarray, n_bins: np.ndarray):
    """Build sparse incidence matrices B_bin [F, N], B_row [R, N], and bin_to_row [F]."""
    N, R = h_mat.shape
    F = int(np.sum(n_bins))
    rows_b, cols_b, rows_r, cols_r = [], [], [], []
    bin_to_row = np.empty(F, dtype=np.int32)
    for r in range(R):
        a, nb = int(offsets[r]), int(n_bins[r])
        bin_to_row[a : a + nb] = r
        ok = np.flatnonzero(h_mat[:, r] >= 0)
        if len(ok):
            rows_b.append(h_mat[ok, r])
            cols_b.append(ok)
            rows_r.append(np.full(len(ok), r, dtype=np.int32))
            cols_r.append(ok)
    B_bin = sp.csr_matrix(
        (np.ones(sum(len(x) for x in rows_b), dtype=np.float64), (np.concatenate(rows_b), np.concatenate(cols_b))),
        shape=(F, N),
    )
    B_row = sp.csr_matrix(
        (np.ones(sum(len(x) for x in rows_r), dtype=np.float64), (np.concatenate(rows_r), np.concatenate(cols_r))),
        shape=(R, N),
    )
    return B_bin, B_row, bin_to_row


def build_energy_bin_matrix(E: np.ndarray, cc: np.ndarray, w_base: np.ndarray, edges: np.ndarray):
    """Precompute 50-MeV CC energy bin membership for exact energy-spectrum preservation."""
    nb = len(edges) - 1
    eb = np.clip(np.searchsorted(edges, E, side="right") - 1, 0, nb - 1)
    valid = (w_base > 0) & cc
    q_target = np.bincount(eb[valid], weights=w_base[valid], minlength=nb)
    q_target = q_target / np.maximum(q_target.sum(), 1e-300)
    return eb, valid, q_target


def build_shape_projector(cov_655: np.ndarray, published: np.ndarray, meas_655: np.ndarray, rcond: float = 1e-10) -> Dict[str, Any]:
    """Build exact active-bin shape projector P, whitener W, pseudoinverse C_pinv, and sqrt factor L_C."""
    active = np.asarray(published, dtype=bool) & (np.diag(cov_655) > 0)
    idx_act = np.flatnonzero(active)
    m_act = np.asarray(meas_655)[idx_act]
    n_act = len(idx_act)
    P = np.eye(n_act, dtype=np.float64)
    uniq_rows = np.unique(m_act)
    for r in uniq_rows:
        b = m_act == r
        P[np.ix_(b, b)] -= 1.0 / float(b.sum())
    dof = n_act - len(uniq_rows)
    C_act = np.asarray(cov_655, dtype=np.float64)[np.ix_(idx_act, idx_act)]
    C_act = 0.5 * (C_act + C_act.T)
    PCP = P @ C_act @ P
    PCP = 0.5 * (PCP + PCP.T)
    evals, evecs = np.linalg.eigh(PCP)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    pos = evals > rcond * evals[0]
    ev_pos = evals[pos]
    U_pos = evecs[:, pos]
    W = (U_pos / np.sqrt(ev_pos)[None, :]).T @ P
    C_pinv = (U_pos / ev_pos[None, :]) @ U_pos.T
    C_pinv = 0.5 * (C_pinv + C_pinv.T)
    L_C = U_pos * np.sqrt(ev_pos)[None, :]
    return dict(
        active=active,
        idx_act=idx_act,
        meas_act=m_act,
        n_act=n_act,
        dof=dof,
        P=P,
        C_act=C_act,
        PCP=PCP,
        evals_all=evals,
        evals=ev_pos,
        U_pos=U_pos,
        W=W,
        C_pinv=C_pinv,
        L_C=L_C,
        rank=int(pos.sum()),
        cond=float(ev_pos[0] / ev_pos[-1]),
    )


class ScoreBasisTiltModel:
    """Exact event-level exponential tilt model p_alpha(x) propto w_0(x) exp(clip(alpha^T psi(x))).

    Uses outlier-safe clip_logw=5.0 (default) with exact chain-rule masking so gradients
    match finite differences to < 1e-13 even if extreme ||psi|| outlier events hit the cap.
    """

    def __init__(
        self,
        psi: np.ndarray,
        w0: np.ndarray,
        B_mx1_bin: sp.csr_matrix,
        B_mx1_row: sp.csr_matrix,
        mx1_b2r: np.ndarray,
        idx_act: np.ndarray,
        *,
        E: Optional[np.ndarray] = None,
        cc: Optional[np.ndarray] = None,
        E_edges: Optional[np.ndarray] = None,
        pin_energy: bool = True,
        clip_logw: float = 5.0,
    ):
        self.psi = np.ascontiguousarray(psi, dtype=np.float64)
        self.N, self.K = self.psi.shape
        self.w0 = np.asarray(w0, dtype=np.float64)
        self.w0_sum = max(float(self.w0.sum()), 1e-300)
        self.w0_norm = self.w0 / self.w0_sum
        self.ess0 = float((self.w0_sum ** 2) / max(float((self.w0 ** 2).sum()), 1e-300))
        self.B_bin = B_mx1_bin
        self.B_row = B_mx1_row
        self.b2r = mx1_b2r
        self.idx_act = np.asarray(idx_act, dtype=np.int32)
        self.psi_f32 = np.ascontiguousarray(psi, dtype=np.float32)
        self.nz_w0 = self.w0 > 0
        self.B_bin_act = B_mx1_bin[self.idx_act].tocsr()
        self.B_bin_act_T = self.B_bin_act.T.tocsr()
        self.B_row_T = self.B_row.T.tocsr()
        self.b2r_act = mx1_b2r[self.idx_act]
        self.pin_energy = bool(pin_energy and (E is not None))
        self.clip_logw = float(clip_logw)

        if self.pin_energy:
            self.eb, self.eb_valid, self.q_target = build_energy_bin_matrix(E, cc, self.w0, E_edges)
            self.n_eb = len(self.q_target)
            ok_e = np.flatnonzero(self.eb_valid)
            self.eb_valid_idx = ok_e
            self.eb_on_valid = self.eb[ok_e]
            self.E_mat = sp.csr_matrix(
                (np.ones(len(ok_e), dtype=np.float64), (self.eb[ok_e], ok_e)),
                shape=(self.n_eb, self.N),
            )
        else:
            self.eb = None
            self.eb_valid_idx = None
            self.eb_on_valid = None

        self.h0_all, self.w_eff0 = self.eval_mx1(np.zeros(self.K))
        self.h0_act = self.h0_all[self.idx_act]
        _, self.J0_act, _, _, self.F0_kl, _ = self.eval_mx1_act_and_jac(np.zeros(self.K))

    def weights(self, alpha: np.ndarray) -> Tuple[np.ndarray, float, float]:
        eta_raw = self.psi @ alpha
        eta = np.clip(eta_raw, -self.clip_logw, self.clip_logw)
        eta_s = eta - eta.max()
        w_raw = self.w0 * np.exp(eta_s)
        Z_raw = float(w_raw.sum())
        p_raw = w_raw / Z_raw
        nz = self.w0_norm > 0
        kl = float(np.sum(p_raw[nz] * (eta_s[nz] - np.log(Z_raw / self.w0_sum))))
        if self.pin_energy:
            mass = np.bincount(self.eb[self.eb_valid], weights=p_raw[self.eb_valid], minlength=self.n_eb)
            scale = np.divide(self.q_target, mass, out=np.zeros_like(mass), where=mass > 0)
            w = np.where(self.w0 > 0, p_raw * scale[self.eb], 0.0)
            w = w / max(float(w.sum()), 1e-300)
        else:
            w = p_raw
        ess = float((w.sum() ** 2) / max(float((w ** 2).sum()), 1e-300))
        return w, kl, float(ess / self.ess0)

    def eval_mx1(self, alpha: np.ndarray):
        w, _, _ = self.weights(alpha)
        num = np.asarray(self.B_bin @ w, dtype=np.float64)
        den = np.asarray(self.B_row @ w, dtype=np.float64)
        h = np.divide(num, den[self.b2r], out=np.zeros_like(num), where=den[self.b2r] > 0)
        return h, w

    def eval_mx1_act_and_jac(self, alpha: np.ndarray):
        eta_raw = self.psi @ alpha
        active = (eta_raw > -self.clip_logw) & (eta_raw < self.clip_logw)
        eta = np.clip(eta_raw, -self.clip_logw, self.clip_logw)
        eta_s = eta - eta.max()
        w_raw = self.w0 * np.exp(eta_s)
        Z_raw = float(w_raw.sum())
        p_raw = w_raw / Z_raw
        nz = self.w0_norm > 0
        kl = float(np.sum(p_raw[nz] * (eta_s[nz] - np.log(Z_raw / self.w0_sum))))

        psi_g = self.psi * active[:, None]
        eta_bar = float(np.sum(p_raw * eta_s))
        g_kl = psi_g.T @ (p_raw * (eta_s - eta_bar))
        mu_psi = p_raw @ psi_g
        psi_c = psi_g - mu_psi[None, :]
        F_kl = (psi_c * p_raw[:, None]).T @ psi_c

        if self.pin_energy:
            mass = np.bincount(self.eb[self.eb_valid], weights=p_raw[self.eb_valid], minlength=self.n_eb)
            scale = np.divide(self.q_target, mass, out=np.zeros_like(mass), where=mass > 0)
            w = np.where(self.w0 > 0, p_raw * scale[self.eb], 0.0)
            w = w / max(float(w.sum()), 1e-300)
            e_sum = self.E_mat @ (psi_g * p_raw[:, None])
            e_mean = np.divide(e_sum, mass[:, None], out=np.zeros_like(e_sum), where=mass[:, None] > 0)
            psi_eff = psi_g - e_mean[self.eb]
        else:
            w = p_raw
            psi_eff = psi_g

        num = np.asarray(self.B_bin_act @ w, dtype=np.float64)
        den = np.asarray(self.B_row @ w, dtype=np.float64)
        den_b = den[self.b2r_act]
        h = np.divide(num, den_b, out=np.zeros_like(num), where=den_b > 0)
        w_psi = psi_eff * w[:, None]
        J_bin = self.B_bin_act @ w_psi
        J_row = self.B_row @ w_psi
        J = np.divide(J_bin - h[:, None] * J_row[self.b2r_act], den_b[:, None], out=np.zeros_like(J_bin), where=den_b[:, None] > 0)
        return h, J, kl, g_kl, F_kl, w

    def fast_loss_and_grad(self, alpha: np.ndarray, D_act: np.ndarray, M_metric: np.ndarray, lam_kl: float):
        """Fast cache-friendly O(N*K) nonlinear objective & gradient via precomputed CSR transposes + f32 psi."""
        eta_raw = (self.psi_f32 @ alpha.astype(np.float32)).astype(np.float64)
        active = (eta_raw > -self.clip_logw) & (eta_raw < self.clip_logw)
        eta = np.clip(eta_raw, -self.clip_logw, self.clip_logw)
        eta_s = eta - eta.max()
        w_raw = self.w0 * np.exp(eta_s)
        Z_raw = float(w_raw.sum())
        p_raw = w_raw / Z_raw
        log_norm = np.log(Z_raw / self.w0_sum)
        kl = float(np.sum(p_raw * (eta_s - log_norm)))

        if self.pin_energy:
            mass = np.bincount(self.eb_on_valid, weights=p_raw[self.eb_valid_idx], minlength=self.n_eb)
            scale = np.divide(self.q_target, mass, out=np.zeros_like(mass), where=mass > 0)
            w = p_raw * scale[self.eb]
            w[~self.nz_w0] = 0.0
            w /= max(float(w.sum()), 1e-300)
        else:
            w = p_raw

        num = self.B_bin_act @ w
        den = self.B_row @ w
        den_b = den[self.b2r_act]
        h = np.divide(num, den_b, out=np.zeros_like(num), where=den_b > 0)
        res = h - D_act
        q = M_metric @ res
        loss = 0.5 * float(res @ q) + lam_kl * kl

        q_over_den = np.divide(q, den_b, out=np.zeros_like(q), where=den_b > 0)
        term1 = self.B_bin_act_T @ q_over_den
        q_bar = np.bincount(self.b2r_act, weights=h * q, minlength=len(den))
        term2 = self.B_row_T @ np.divide(q_bar, den, out=np.zeros_like(q_bar), where=den > 0)
        gamma = w * (term1 - term2)

        if self.pin_energy:
            c_e = np.bincount(self.eb, weights=gamma, minlength=self.n_eb)
            corr_scale = np.divide(c_e, mass, out=np.zeros_like(c_e), where=mass > 0)
            gamma[self.eb_valid_idx] -= p_raw[self.eb_valid_idx] * corr_scale[self.eb_on_valid]

        eta_bar = float(np.sum(p_raw * eta_s))
        g_eff = (gamma + lam_kl * (p_raw * (eta_s - eta_bar))) * active
        grad = (self.psi_f32.T @ g_eff.astype(np.float32)).astype(np.float64)
        return loss, grad, h, kl

    def solve(
        self,
        D_act: np.ndarray,
        M_metric: np.ndarray,
        lam_kl: float = 200.0,
        *,
        alpha_init: Optional[np.ndarray] = None,
        L_H_precond: Optional[np.ndarray] = None,
        max_iter: int = 30,
        tol: float = 1e-6,
        ridge: float = 1e-8,
        need_hessian: bool = True,
    ) -> Dict[str, Any]:
        """Cholesky-preconditioned L-BFGS-B nonlinear solver."""
        a0 = np.zeros(self.K, dtype=np.float64) if alpha_init is None else np.array(alpha_init, dtype=np.float64)
        if L_H_precond is None:
            H0 = self.J0_act.T @ (M_metric @ self.J0_act) + lam_kl * self.F0_kl + ridge * np.eye(self.K)
            H0 = 0.5 * (H0 + H0.T)
            L_H = sla.cholesky(H0 + 1e-9 * np.eye(self.K), lower=True)
        else:
            L_H = L_H_precond

        last: Dict[str, Any] = {}

        def fg(beta):
            a = a0 + sla.solve_triangular(L_H, beta, lower=True, trans="T")
            loss, ga, h, kl = self.fast_loss_and_grad(a, D_act, M_metric, lam_kl)
            gb = sla.solve_triangular(L_H, ga, lower=True, trans="N")
            last["a"] = a
            last["h"] = h
            last["kl"] = kl
            last["loss"] = loss
            return loss, gb

        res_opt = minimize(
            fg,
            np.zeros(self.K, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"gtol": tol, "ftol": 1e-11, "maxiter": max_iter, "maxcor": 10},
        )
        alpha = a0 + sla.solve_triangular(L_H, res_opt.x, lower=True, trans="T")
        if need_hessian:
            h, J, kl, _, F_kl, w = self.eval_mx1_act_and_jac(alpha)
            res = h - D_act
            loss = 0.5 * float(res @ (M_metric @ res)) + lam_kl * kl
            H = J.T @ (M_metric @ J) + lam_kl * F_kl + ridge * np.eye(self.K)
            H = 0.5 * (H + H.T)
            return dict(
                alpha=alpha, h_act=h, J_act=J, H=H, kl=kl, loss=loss,
                n_iter=int(res_opt.nit), converged=bool(res_opt.success), w=w,
            )
        if "a" in last and np.allclose(alpha, last["a"]):
            h, kl, loss = last["h"], last["kl"], last["loss"]
        else:
            loss, _, h, kl = self.fast_loss_and_grad(alpha, D_act, M_metric, lam_kl)
        return dict(
            alpha=alpha, h_act=h, J_act=None, H=None, kl=kl, loss=loss,
            n_iter=int(res_opt.nit), converged=bool(res_opt.success), w=None,
        )

    def eval_suite(self, w: np.ndarray, B_bin: sp.csr_matrix, B_row: sp.csr_matrix, b2r: np.ndarray) -> np.ndarray:
        num = np.asarray(B_bin @ w, dtype=np.float64)
        den = np.asarray(B_row @ w, dtype=np.float64)
        return np.divide(num, den[b2r], out=np.zeros_like(num), where=den[b2r] > 0)

    def eval_observable_grad(self, w: np.ndarray, B_bin: sp.csr_matrix, B_row: sp.csr_matrix, b2r: np.ndarray, alpha: np.ndarray):
        eta_raw = self.psi @ alpha
        active = (eta_raw > -self.clip_logw) & (eta_raw < self.clip_logw)
        eta = np.clip(eta_raw, -self.clip_logw, self.clip_logw)
        p_raw = self.w0 * np.exp(eta - eta.max())
        p_raw = p_raw / p_raw.sum()
        psi_g = self.psi * active[:, None]
        if self.pin_energy:
            mass = np.bincount(self.eb[self.eb_valid], weights=p_raw[self.eb_valid], minlength=self.n_eb)
            e_sum = self.E_mat @ (psi_g * p_raw[:, None])
            e_mean = np.divide(e_sum, mass[:, None], out=np.zeros_like(e_sum), where=mass[:, None] > 0)
            psi_eff = psi_g - e_mean[self.eb]
        else:
            psi_eff = psi_g
        num = np.asarray(B_bin @ w, dtype=np.float64)
        den = np.asarray(B_row @ w, dtype=np.float64)
        h = np.divide(num, den[b2r], out=np.zeros_like(num), where=den[b2r] > 0)
        w_psi = psi_eff * w[:, None]
        J_bin = B_bin @ w_psi
        J_row = B_row @ w_psi
        J = np.divide(J_bin - h[:, None] * J_row[b2r], den[b2r, None], out=np.zeros_like(J_bin), where=den[b2r, None] > 0)
        return h, J


def batch_eval_observables(
    me: ScoreBasisTiltModel,
    ev_half: Dict[str, Any],
    alphas: np.ndarray,
    suite_meta: Dict[str, Any],
    cmp_U_pcs: Optional[np.ndarray] = None,
    cmp_mean_ref: Optional[np.ndarray] = None,
):
    """Vectorized evaluation of B alpha vectors [B, K] on disjoint eval-half -> scalars [B, 8] (pp), cmp, PCs, ESS."""
    B = len(alphas)
    etas = np.clip(me.psi @ alphas.T, -me.clip_logw, me.clip_logw)
    etas -= etas.max(axis=0, keepdims=True)
    W_raw = me.w0[:, None] * np.exp(etas)
    W_raw /= np.maximum(W_raw.sum(axis=0, keepdims=True), 1e-300)
    if me.pin_energy:
        mass = me.E_mat @ W_raw
        scale = np.divide(me.q_target[:, None], mass, out=np.zeros_like(mass), where=mass > 0)
        W = W_raw * scale[me.eb]
        W[me.w0 <= 0, :] = 0.0
        W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-300)
    else:
        W = W_raw
    ess_rel = (1.0 / np.maximum((W ** 2).sum(axis=0), 1e-300)) / me.ess0

    def shares_batch(B_tup):
        num = B_tup[0] @ W
        den = B_tup[1] @ W
        den_b = den[B_tup[2]]
        return np.divide(num, den_b, out=np.zeros_like(num), where=den_b > 0).T

    sh_cmp = shares_batch(ev_half["B_cmp"])
    sh_x3 = shares_batch(ev_half["B_x3"])
    sh_j95 = shares_batch(ev_half["B_j95"])
    sh_all = {"cmp": sh_cmp, "x3": sh_x3, "j95": sh_j95}

    sc_mat = np.zeros((B, len(NAMED_SCALARS)), dtype=np.float64)
    for si, (_, su, rid, sel_fn) in enumerate(NAMED_SCALARS):
        ids = list(suite_meta[su]["ids"])
        nb = suite_meta[su]["n_bins"]
        off = suite_meta[su]["offsets"]
        k = ids.index(rid)
        a, b = int(off[k]), int(off[k] + nb[k])
        v = sh_all[su][:, a:b]
        s = v.sum(axis=1, keepdims=True)
        v = np.divide(v, s, out=np.zeros_like(v), where=s > 0)
        sc_mat[:, si] = v[:, sel_fn(b - a)].sum(axis=1) * 100.0

    cmp_pcs = None
    if cmp_U_pcs is not None and cmp_mean_ref is not None:
        cmp_pcs = (sh_cmp - cmp_mean_ref[None, :]) @ cmp_U_pcs
    return sc_mat, sh_cmp, cmp_pcs, ess_rel


def winkler_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha_level: float) -> np.ndarray:
    """Strictly proper Winkler interval score (lower is better)."""
    return (hi - lo) + (2.0 / alpha_level) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))


def sandwich_covariance(H: np.ndarray, J_act: np.ndarray, M_metric: np.ndarray, C_data_act: np.ndarray) -> np.ndarray:
    """Exact analytic sandwich covariance ``Sigma_alpha = H^{-1} (J^T M C_data M J) H^{-1}`` via Cholesky."""
    h_sym = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
    c_fac = sla.cho_factor(h_sym, lower=True, check_finite=False)
    b_mat = np.asarray(J_act, dtype=np.float64).T @ np.asarray(M_metric, dtype=np.float64)
    meat = b_mat @ np.asarray(C_data_act, dtype=np.float64) @ b_mat.T
    x_mat = sla.cho_solve(c_fac, meat, check_finite=False)
    sigma = sla.cho_solve(c_fac, x_mat.T, check_finite=False)
    return 0.5 * (sigma + sigma.T)
