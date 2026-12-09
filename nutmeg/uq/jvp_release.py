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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from t1_bounds import (
        DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
        DEFAULT_T1XT2_V25_OOD_CORR_SHRINK,
        DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT,
        DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
        DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
        compute_loo_blended_scale,
        compute_t1xt2_joint_covariance,
        compute_v25_term1_cov,
        convolve_signed_boot_with_gaussian,
    )
except ImportError:
    from nutmeg.uq.t1_bounds import (
        DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
        DEFAULT_T1XT2_V25_OOD_CORR_SHRINK,
        DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT,
        DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1,
        DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0,
        compute_loo_blended_scale,
        compute_t1xt2_joint_covariance,
        compute_v25_term1_cov,
        convolve_signed_boot_with_gaussian,
    )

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
    eta1: float = DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1
    tau0: float = DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0
    ood_corr_shrink: float = DEFAULT_T1XT2_V25_OOD_CORR_SHRINK
    scale_prior_weight: float = DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT
    heldin_family_weights: Optional[np.ndarray] = None  # [N_fam] SKE or BMA weights (None -> uniform)
    energy_GeV: Optional[np.ndarray] = None
    cc_mask: Optional[np.ndarray] = None
    energy_edges: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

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
            eta1=np.float64(self.eta1),
            tau0=np.float64(self.tau0),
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
        np.savez(out, **payload)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "UQReleaseBundle":
        d = np.load(path, allow_pickle=True)
        meta = json.loads(str(d["metadata_json"])) if "metadata_json" in d else {}
        return cls(
            psi_80=d["psi_80"].astype(np.float64),
            w0=d["w0"].astype(np.float64),
            t2_boot_alphas=d["t2_boot_alphas"].astype(np.float64),
            sigma_alpha_t1=d["sigma_alpha_t1"].astype(np.float64),
            sigma_alpha_bank=d["sigma_alpha_bank"].astype(np.float64),
            sigma_alpha_prior=d["sigma_alpha_prior"].astype(np.float64),
            heldin_family_alphas=d["heldin_family_alphas"].astype(np.float64),
            delta_eff=float(d["delta_eff"]),
            beta2=float(d["beta2"]),
            eta1=float(d["eta1"]),
            tau0=float(d["tau0"]),
            ood_corr_shrink=float(d["ood_corr_shrink"]),
            scale_prior_weight=float(d["scale_prior_weight"]),
            heldin_family_weights=d["heldin_family_weights"].astype(np.float64) if "heldin_family_weights" in d else None,
            energy_GeV=d["energy_GeV"].astype(np.float64) if "energy_GeV" in d else None,
            cc_mask=d["cc_mask"].astype(bool) if "cc_mask" in d else None,
            energy_edges=d["energy_edges"].astype(np.float64) if "energy_edges" in d else None,
            metadata=meta,
        )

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

        # 1. Exact T2 bootstrap draws via nonlinear exponential tilt on the custom observable
        B = len(self.t2_boot_alphas)
        boot_draws = np.empty((B, D), dtype=np.float64)
        ess_fracs = np.empty(B, dtype=np.float64)
        for b in range(B):
            wb, _, _, ef = reweight_events_exp_tilt(
                self.psi_80,
                w_eff,
                self.t2_boot_alphas[b],
                eb=eb,
                eb_valid=eb_valid,
                q_target=q_target,
            )
            boot_draws[b] = sf * self._eval_ratio_observable(wb, num_mat, den_mat)
            ess_fracs[b] = ef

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
                fam_vals = np.empty((act_f.size, D), dtype=np.float64)
                for idx_pos, fi in enumerate(act_f):
                    wf, _, _, _ = reweight_events_exp_tilt(
                        self.psi_80,
                        w_eff,
                        self.heldin_family_alphas[int(fi)],
                        eb=eb,
                        eb_valid=eb_valid,
                        q_target=q_target,
                    )
                    fam_vals[idx_pos] = sf * self._eval_ratio_observable(wf, num_mat, den_mat)
                fam_mean = np.sum(w_act[:, None] * fam_vals, axis=0, keepdims=True)
                fam_rms = np.sqrt(
                    np.maximum(np.sum(w_act[:, None] * (fam_vals - fam_mean) ** 2, axis=0), 0.0)
                )
            else:
                fam_rms = sd_prior.copy()
        else:
            fam_rms = sd_prior.copy()

        s_blend = compute_loo_blended_scale(sd_prior, fam_rms, prior_weight=self.scale_prior_weight)
        cov_t1 = compute_v25_term1_cov(
            cov_t1_pure,
            cov_bank,
            chi,
            s_blend,
            eta1=self.eta1,
            tau0=self.tau0,
        )
        sd_t1_pure = np.sqrt(var_cond)
        sd_bank = np.sqrt(np.maximum(np.diag(cov_bank), 0.0))
        sd_t1_tot = np.sqrt(np.maximum(np.diag(cov_t1), 0.0))

        # 3. Exact T1 Term 2 (OOD surprise using fixed release delta_eff, beta2)
        sd_ood = float(self.beta2) * float(self.delta_eff) * np.sqrt(chi) * s_blend

        # Correlation matrix R_{G|F} from cov_t1_pure (safe unit diagonal)
        inv_sd = np.where(sd_t1_pure > 1e-18, 1.0 / np.maximum(sd_t1_pure, 1e-18), 0.0)
        R_cond = cov_t1_pure * np.outer(inv_sd, inv_sd)
        np.fill_diagonal(R_cond, 1.0)
        R_cond = np.clip(0.5 * (R_cond + R_cond.T), -1.0, 1.0)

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


def filter_trainable_params(mod: Any, allowed_names: Optional[Sequence[str]] = None) -> Tuple[list[str], list[Any]]:
    """Select trainable parameters in canonical order (matching extract_score_basis.py)."""
    if allowed_names is not None:
        by_name = dict(mod.named_parameters())
        missing = [n for n in allowed_names if n not in by_name]
        if missing:
            raise KeyError(f"Missing expected tangent-basis parameters: {missing[:5]}")
        return list(allowed_names), [by_name[n] for n in allowed_names]
    names, params = [], []
    for n, p in mod.named_parameters():
        if n.startswith("zp_") or ".zp_" in n:
            continue
        if not p.requires_grad:
            continue
        names.append(n)
        params.append(p)
    return names, params


def _flatten_params(params: Sequence[Any]):
    import torch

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
) -> Dict[str, Any]:
    """Map an 80-D universe shift Delta_alpha -> exact (delta_z, delta_c_flat, delta_k_flat)."""
    import torch

    coeffs = map_alpha_to_raw_direction_coeffs(delta_alpha, basis.sd_raw, basis.W_ortho)
    nz, nc, nk = basis.n_z, basis.n_c, basis.n_k
    dz = coeffs[:nz].copy()
    cc = torch.as_tensor(coeffs[nz : nz + nc], dtype=torch.float32)
    ck = torch.as_tensor(coeffs[nz + nc : nz + nc + nk], dtype=torch.float32)
    dc_flat = (cc @ basis.dirs_c.float()) if nc > 0 else torch.zeros(0, dtype=torch.float32)
    dk_flat = (ck @ basis.dirs_k.float()) if nk > 0 else torch.zeros(0, dtype=torch.float32)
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
    """Apply an exact 80-D universe shift Delta_alpha directly to m2_nsm (z', C, K) weights in-place.

    Returns a snapshot of the original base state so the caller can restore cleanly via
    `restore_model_snapshot(ctx, snapshot)`.
    """
    import torch

    _, c_params = filter_trainable_params(ctx.c, basis.c_param_names)
    _, k_params = filter_trainable_params(ctx.k, basis.k_param_names)
    zmap = ctx.zp_context.zmap
    dev = c_params[0].device if c_params else zmap.free_u.device

    snap = dict(
        c_names=list(basis.c_param_names),
        k_names=list(basis.k_param_names),
        c0_flat=_flatten_params(c_params).cpu(),
        k0_flat=_flatten_params(k_params).cpu(),
        z0=zmap.free_u.detach().cpu().clone(),
    )

    deltas = compute_exact_param_deltas(basis, delta_alpha)
    with torch.no_grad():
        if basis.n_z > 0:
            dz_t = torch.as_tensor(deltas["delta_z"], device=zmap.free_u.device, dtype=zmap.free_u.dtype)
            zmap.free_u.add_(dz_t, alpha=float(scale))
        if basis.n_c > 0:
            _add_flat_inplace(c_params, deltas["delta_c_flat"].to(dev), float(scale))
        if basis.n_k > 0:
            _add_flat_inplace(k_params, deltas["delta_k_flat"].to(dev), float(scale))
    return snap


def restore_model_snapshot(ctx: Any, snapshot: Mapping[str, Any]) -> None:
    """Restore m2_nsm (z', C, K) weights saved by `apply_alpha_shift_to_model`."""
    import torch

    _, c_params = filter_trainable_params(ctx.c, snapshot["c_names"])
    _, k_params = filter_trainable_params(ctx.k, snapshot["k_names"])
    zmap = ctx.zp_context.zmap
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
    """Evaluate exact per-event directional derivatives s_k(x_i) = grad_theta log p(x_i) . v_k.

    Uses calibrated finite-difference JVPs under torch.no_grad() (zero autograd graph,
    immune to custom op JVP gaps, verified O(eps^2) exact against central diff).
    Returns (psi_raw [N, n_z + n_c + n_k] float32, ok_mask [N] bool).
    """
    import torch

    dev = z_vec_tensor.device if z_vec_tensor is not None else c_params[0].device
    with torch.no_grad():
        lc0 = eval_c_fn().double()
        lk0 = eval_k_fn().double()
        l0 = lc0 + lk0
        ok = (torch.isfinite(lc0) & torch.isfinite(lk0)).cpu().numpy()
        N = int(len(ok))

        nz = int(z_vec_tensor.numel()) if z_vec_tensor is not None else 0
        nc = int(len(dirs_c))
        nk = int(len(dirs_k))
        psi_raw = np.zeros((N, nz + nc + nk), dtype=np.float32)

        # 1. z' directions (exact directional derivative on C + K)
        if nz > 0:
            z0 = z_vec_tensor.detach().clone()
            ez = float(eps_z)
            for a in range(nz):
                z_vec_tensor.copy_(z0)
                z_vec_tensor[a] += ez
                lp_p = eval_c_fn().double() + eval_k_fn().double()
                if central_z:
                    z_vec_tensor.copy_(z0)
                    z_vec_tensor[a] -= ez
                    lp_m = eval_c_fn().double() + eval_k_fn().double()
                    sa = ((lp_p - lp_m) / (2.0 * ez)).cpu().numpy()
                else:
                    sa = ((lp_p - l0) / ez).cpu().numpy()
                psi_raw[:, a] = np.where(ok & np.isfinite(sa), sa, 0.0).astype(np.float32)
            z_vec_tensor.copy_(z0)

        # 2. C parameter directions (C head ONLY — very fast!)
        if nc > 0:
            c0_flat = _flatten_params(c_params).to(dev)
            for j in range(nc):
                ej = float(eps_c[j])
                dj = dirs_c[j].to(device=dev, dtype=torch.float32)
                _add_flat_inplace(c_params, dj, +ej)
                lp_p = eval_c_fn().double()
                _copy_flat_inplace(c_params, c0_flat)
                if central_c:
                    _add_flat_inplace(c_params, dj, -ej)
                    lp_m = eval_c_fn().double()
                    _copy_flat_inplace(c_params, c0_flat)
                    sj = ((lp_p - lp_m) / (2.0 * ej)).cpu().numpy()
                else:
                    sj = ((lp_p - lc0) / ej).cpu().numpy()
                psi_raw[:, nz + j] = np.where(ok & np.isfinite(sj), sj, 0.0).astype(np.float32)

        # 3. K parameter directions (K head ONLY)
        if nk > 0:
            k0_flat = _flatten_params(k_params).to(dev)
            for j in range(nk):
                ej = float(eps_k[j])
                dj = dirs_k[j].to(device=dev, dtype=torch.float32)
                _add_flat_inplace(k_params, dj, +ej)
                lp_p = eval_k_fn().double()
                _copy_flat_inplace(k_params, k0_flat)
                if central_k:
                    _add_flat_inplace(k_params, dj, -ej)
                    lp_m = eval_k_fn().double()
                    _copy_flat_inplace(k_params, k0_flat)
                    sj = ((lp_p - lp_m) / (2.0 * ej)).cpu().numpy()
                else:
                    sj = ((lp_p - lk0) / ej).cpu().numpy()
                psi_raw[:, nz + nc + j] = np.where(ok & np.isfinite(sj), sj, 0.0).astype(np.float32)

    return psi_raw, ok


def evaluate_scores_jvp_on_ctx(
    ctx: Any,
    chunks: Sequence[Tuple[Any, Any, Dict[str, Any]]],
    basis: TangentBasisV80,
    *,
    central_z: bool = True,
    central_c: bool = True,
    central_k: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact whitened 80-D JVP scores psi(x_i) on prepared m2_nsm GPU chunks.

    Returns (psi_ortho [N, K] float32, psi_raw [N, M] float32, ok_mask [N] bool).
    """
    import torch

    _, c_params = filter_trainable_params(ctx.c, basis.c_param_names)
    _, k_params = filter_trainable_params(ctx.k, basis.k_param_names)
    zmap = ctx.zp_context.zmap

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
        basis.dirs_c,
        basis.dirs_k,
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


# Forward-looking aliases for promoted 112-D (16 z' + 32 C + 64 K) & general tangent bases
TangentBasisV112 = TangentBasisV80
TangentBasis = TangentBasisV80
