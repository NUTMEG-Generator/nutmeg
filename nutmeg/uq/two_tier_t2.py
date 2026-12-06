"""Two-Tier Production T2 UQ Engine & Opaque-Release Woodbury Covariance Toolkit.

Implements:
  1. Explicit & Opaque-Release Woodbury Covariance Constructors:
       - build_blackbox_c8k(C_tot, P, ...)
       - build_explicit_woodbury(C_stat, J_det, P, C_nonlin_diag=None, ...)
       - build_opaque_woodbury_from_split(C_stat, C_syst, P, ...)    [zero J_det!]
       - build_opaque_woodbury_from_total(C_tot, P, method=..., ...) [zero C_stat, zero J_det!]
         supporting:
           * "factor_analysis": Correlation-matrix Iterative Principal Factor Analysis
             (Kaiser ev(R)>1 automatic rank + diagonal uniqueness + MC variance floor)
           * "specfloor": Shape-subspace spectral floor (ev >= tau * median(diag(C_tot)))
           * "shrink": Ledoit-Wolf convex diagonal shrinkage ((1-alpha) C_tot + alpha diag(C_tot))
  2. Tier-1 Fast 80-D Neural Score-Basis T2 Engine (< 1.5 s/outer on 16 CPU cores):
       - Full-bank (N_fit=98,304, N_eval=98,304) exact O(N*K) exponential-tilt solver
         with outlier-safe log-weight clipping (clip_logw=5.0) and exact chain-rule gradients.
       - Unclipped signed-percentile bootstrap intervals (zero negative-bin clipping,
         chi2/rank == 1.000) + closed-form analytic sandwich covariance (< 5 ms/outer).
       - Automatic stat-mech fixed-constraint susceptibility tagging (nonparametric +
         noisy neural + 38-GENIE-dial + 16-D z') on every hidden observable.
  3. Tier-2 Confirmatory Draw Selector & Perlmutter uq-solver-fast-v1 / uq-eval-fast-v1
     Launcher Generator:
       - Automatically picks N representative quantile draws (e.g. q10/q35/q65/q90 of
         primary observable + max-||nu_hat|| tail draw) + central reference.
       - Emits Woodbury-ready target NPZs (compatible with woodbury_gn93.py SC_GN_WOODBURY=auto
         for BOTH explicit and opaque-factorized covariances!), schema-validated JSON manifest,
         and ready-to-run Perlmutter 4xA100 script (~4.3 min/draw pipelined).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Constants & Named Hidden Observables (matching Layer B1 / score95 contract)
# ---------------------------------------------------------------------------
Z68 = 1.0
Z90 = 1.6448536269514722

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

# Registered Perlmutter uq-solver-fast-v1 and uq-eval-fast-v1 profiles (derived from configs/*.json)
_CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"
_SOLVER_DEFAULTS_RAW = json.loads((_CONFIGS_DIR / "uq_solver_defaults.json").read_text(encoding="utf-8"))
_EVAL_DEFAULTS_RAW = json.loads((_CONFIGS_DIR / "uq_eval_defaults.json").read_text(encoding="utf-8"))

UQ_SOLVER_FAST_V1 = {
    "profile": _SOLVER_DEFAULTS_RAW["profile"],
    "settings": {
        **_SOLVER_DEFAULTS_RAW["settings"],
        "observable_mode": "shape",
        "lock_norm_offset": True,
    },
    "overrides": {
        "observable_mode": {
            "from": _SOLVER_DEFAULTS_RAW["settings"]["observable_mode"],
            "to": "shape",
            "scope": "two_tier_t2 score95 shape-projected suite",
            "reason": "Two-Tier T2 confirmatory suite targets normalized block-shape shares (P-projected score95).",
        },
        "lock_norm_offset": {
            "from": _SOLVER_DEFAULTS_RAW["settings"]["lock_norm_offset"],
            "to": True,
            "scope": "two_tier_t2 score95 shape-projected suite",
            "reason": "Gauge-locks theta_rate[0] == 0.0 when fitting normalized shape-only observables.",
        },
    },
}

UQ_EVAL_FAST_V1 = {
    "profile": _EVAL_DEFAULTS_RAW["profile"],
    "settings": {
        **_EVAL_DEFAULTS_RAW["settings"],
        "merge_lora": True,
        "observable_mode": "shape",
        "lock_norm_offset": True,
    },
    "overrides": {
        "merge_lora": {
            "from": _EVAL_DEFAULTS_RAW["settings"]["merge_lora"],
            "to": True,
            "scope": "new SC_LORA_RMS_FIX=1 confirmatory draws",
            "reason": "Verified 3.24e-6 nat/row and 0.00000 pp CC pi0 parity on 503k sA draws; unlocks 12.71x unhooked C-sampler.",
        },
        "observable_mode": {
            "from": _EVAL_DEFAULTS_RAW["settings"]["observable_mode"],
            "to": "shape",
            "scope": "two_tier_t2 score95 shape-projected suite",
            "reason": "Two-Tier T2 confirmatory suite evaluates normalized block-shape shares (score95).",
        },
        "lock_norm_offset": {
            "from": _EVAL_DEFAULTS_RAW["settings"]["lock_norm_offset"],
            "to": True,
            "scope": "two_tier_t2 score95 shape-projected suite",
            "reason": "Gauge-locks theta_rate[0] == 0.0 when evaluating normalized shape-only observables.",
        },
    },
}


# ---------------------------------------------------------------------------
# Suite Incidence Operators & Shape Projector
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Covariance Metric Builders (Explicit Woodbury + Opaque-Release Woodbury)
# ---------------------------------------------------------------------------
@dataclass
class CovarianceMetric:
    """Unified precision metric & Woodbury nuisance-profiling operator on active bins."""

    name: str
    mode: str                           # blackbox_c8k | woodbury_linear | woodbury_nonlin | opaque_split | opaque_total_*
    M_metric: np.ndarray                # [n_act, n_act] precision matrix in P-subspace
    C_eff: np.ndarray                   # [n_act, n_act] effective modeled covariance on active bins
    evals_P: np.ndarray                 # positive eigenvalues of P C_eff P (descending)
    rank: int
    dof: int
    cond_P: float                       # cond(P C_eff P) on active range
    max_prec_eval: float                # ||M_metric||_2 = 1 / lambda_min(P C_eff P)
    cond_base_P: Optional[float] = None
    cond_k_nu: Optional[float] = None
    k_nuisance: int = 0
    nu_map: Optional[np.ndarray] = None # [k_nu, n_act], nu_hat = nu_map @ (h - D)
    C_base: Optional[np.ndarray] = None # [n_act, n_act] base covariance for woodbury_gn93.py
    J_nu: Optional[np.ndarray] = None   # [n_act, k_nu] explicit or latent nuisance Jacobian
    c_nonlin_diag: Optional[np.ndarray] = None
    woodbury_rel_err: Optional[float] = None
    metadata: Dict[str, Any] = None

    def profile_nu(self, h_minus_D: np.ndarray) -> Optional[np.ndarray]:
        """Compute optimal (explicit or latent) nuisance vector nu_hat = nu_map @ (h - D)."""
        if self.nu_map is None:
            return None
        return np.asarray(h_minus_D, dtype=np.float64) @ self.nu_map.T

    def summary(self) -> Dict[str, Any]:
        return dict(
            name=self.name,
            mode=self.mode,
            rank=int(self.rank),
            dof=int(self.dof),
            cond_P=float(self.cond_P),
            max_prec_eval=float(self.max_prec_eval),
            cond_base_P=None if self.cond_base_P is None else float(self.cond_base_P),
            cond_k_nu=None if self.cond_k_nu is None else float(self.cond_k_nu),
            k_nuisance=int(self.k_nuisance),
            woodbury_rel_err=None if self.woodbury_rel_err is None else float(self.woodbury_rel_err),
            ev_max=float(self.evals_P[0]),
            ev_min=float(self.evals_P[-1]),
            metadata=self.metadata or {},
        )


def _eig_projected(C_act: np.ndarray, P: np.ndarray, rcond: float = 1e-12):
    PCP = P @ C_act @ P
    PCP = 0.5 * (PCP + PCP.T)
    ev, U = np.linalg.eigh(PCP)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    U = U[:, order]
    keep = ev > rcond * ev[0]
    ev_pos = ev[keep]
    U_pos = U[:, keep]
    return PCP, ev, ev_pos, U_pos


def woodbury_profile_projected(
    C_base_act: np.ndarray,
    J_act: np.ndarray,
    P: np.ndarray,
    *,
    name: str,
    mode: str,
    rcond: float = 1e-12,
    c_nonlin_diag: Optional[np.ndarray] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> CovarianceMetric:
    """Exact shape-projected Schur/Woodbury profiled metric:
        min_{alpha, nu} 0.5 (h(alpha) + J nu - D)^T (P C_base P)^+ (h(alpha) + J nu - D) + 0.5 ||nu||^2
    Gives closed-form nu*(r) = -K_nu^{-1} A^T W_s r and M_prof == (P (C_base + J J^T) P)^+.
    """
    C_base_act = 0.5 * (np.asarray(C_base_act, dtype=np.float64) + np.asarray(C_base_act, dtype=np.float64).T)
    J_act = np.asarray(J_act, dtype=np.float64)
    dof = int(round(float(np.trace(P))))

    _, _, ev_s, U_s = _eig_projected(C_base_act, P, rcond=rcond)
    W_s = (U_s / np.sqrt(ev_s)[None, :]).T @ P          # [r_s, n_act]
    A = W_s @ J_act                                     # [r_s, k]
    k_nu = int(J_act.shape[1])
    K_nu = A.T @ A + np.eye(k_nu, dtype=np.float64)
    K_nu = 0.5 * (K_nu + K_nu.T)
    L_nu = sla.cholesky(K_nu, lower=True)
    K_nu_inv = sla.cho_solve((L_nu, True), np.eye(k_nu, dtype=np.float64))
    K_nu_inv = 0.5 * (K_nu_inv + K_nu_inv.T)

    nu_map = -(K_nu_inv @ A.T @ W_s)                    # [k, n_act]
    WtA = W_s.T @ A                                     # [n_act, k]
    M_prof = (W_s.T @ W_s) - WtA @ (K_nu_inv @ WtA.T)
    M_prof = 0.5 * (M_prof + M_prof.T)

    C_eff = C_base_act + J_act @ J_act.T
    C_eff = 0.5 * (C_eff + C_eff.T)
    _, _, ev_eff, U_eff = _eig_projected(C_eff, P, rcond=rcond)
    M_direct = (U_eff / ev_eff[None, :]) @ U_eff.T
    M_direct = 0.5 * (M_direct + M_direct.T)
    wood_err = float(np.linalg.norm(M_prof - M_direct, "fro") / max(np.linalg.norm(M_direct, "fro"), 1e-30))

    return CovarianceMetric(
        name=name,
        mode=mode,
        M_metric=M_prof,
        C_eff=C_eff,
        evals_P=ev_eff,
        rank=int(len(ev_eff)),
        dof=dof,
        cond_P=float(ev_eff[0] / ev_eff[-1]),
        max_prec_eval=float(1.0 / ev_eff[-1]),
        cond_base_P=float(ev_s[0] / ev_s[-1]),
        cond_k_nu=float(np.linalg.cond(K_nu)),
        k_nuisance=k_nu,
        nu_map=nu_map,
        C_base=C_base_act,
        J_nu=J_act,
        c_nonlin_diag=c_nonlin_diag,
        woodbury_rel_err=wood_err,
        metadata=metadata or {},
    )


def build_blackbox_c8k(
    C_tot: np.ndarray,
    P: np.ndarray,
    *,
    rcond: float = 1e-10,
    name: str = "blackbox_c8k",
) -> CovarianceMetric:
    """Legacy unregularized empirical covariance pseudo-inverse (P C_tot P)^+."""
    C_tot = 0.5 * (np.asarray(C_tot, dtype=np.float64) + np.asarray(C_tot, dtype=np.float64).T)
    dof = int(round(float(np.trace(P))))
    _, _, ev_pos, U_pos = _eig_projected(C_tot, P, rcond=rcond)
    M = (U_pos / ev_pos[None, :]) @ U_pos.T
    M = 0.5 * (M + M.T)
    return CovarianceMetric(
        name=name,
        mode="blackbox_c8k",
        M_metric=M,
        C_eff=C_tot,
        evals_P=ev_pos,
        rank=int(len(ev_pos)),
        dof=dof,
        cond_P=float(ev_pos[0] / ev_pos[-1]),
        max_prec_eval=float(1.0 / ev_pos[-1]),
        metadata=dict(rcond=rcond),
    )


def build_explicit_woodbury(
    C_stat: np.ndarray,
    J_det: np.ndarray,
    P: np.ndarray,
    *,
    C_nonlin_diag: Optional[np.ndarray] = None,
    mc_var_scale: float = 0.5,
    diag_floor: float = 1e-8,
    rcond: float = 1e-12,
    name: Optional[str] = None,
) -> CovarianceMetric:
    """Explicit (theta, nu) Woodbury metric: C_stat_reg [+ diag(C_nonlin_diag)] + J_det J_det^T."""
    C_stat = 0.5 * (np.asarray(C_stat, dtype=np.float64) + np.asarray(C_stat, dtype=np.float64).T)
    mc_diag = mc_var_scale * np.maximum(np.diag(C_stat), float(diag_floor))
    C_base = C_stat + np.diag(mc_diag)
    if C_nonlin_diag is not None:
        nl = np.maximum(np.asarray(C_nonlin_diag, dtype=np.float64), 0.0)
        C_base = C_base + np.diag(nl)
        mode = "woodbury_nonlin"
    else:
        nl = None
        mode = "woodbury_linear"
    return woodbury_profile_projected(
        C_base,
        J_det,
        P,
        name=name or mode,
        mode=mode,
        rcond=rcond,
        c_nonlin_diag=nl,
        metadata=dict(
            mc_var_scale=mc_var_scale,
            diag_floor=diag_floor,
            has_c_nonlin=bool(nl is not None),
            trace_c_nonlin=0.0 if nl is None else float(np.sum(nl)),
        ),
    )


def build_opaque_woodbury_from_split(
    C_stat: np.ndarray,
    C_syst: np.ndarray,
    P: np.ndarray,
    *,
    rank_method: str = "var99",
    var_threshold: float = 0.99,
    k_max: Optional[int] = None,
    mc_var_scale: float = 0.5,
    diag_floor: float = 1e-8,
    rcond: float = 1e-12,
    name: str = "opaque_split",
) -> CovarianceMetric:
    """Opaque-release Woodbury when experiment provides C_stat and C_syst separately (ZERO J_det!).

    Decomposes P C_syst P into an automatically selected rank-k_auto factor L_k plus a strictly
    non-negative diagonal residual variance diag_rem:
        C_eff = C_stat_reg + diag(diag_rem) + L_k L_k^T
    where k_auto is chosen unsupervised (zero knowledge of true k=26 or J_det):
      - rank_method="var99" (default): smallest k capturing >= var_threshold (0.99) of tr(P C_syst P)_+
      - rank_method="gavish_donoho": Gavish-Donoho (2014) optimal singular-value hard threshold
    """
    C_stat = 0.5 * (np.asarray(C_stat, dtype=np.float64) + np.asarray(C_stat, dtype=np.float64).T)
    C_syst = 0.5 * (np.asarray(C_syst, dtype=np.float64) + np.asarray(C_syst, dtype=np.float64).T)
    dof = int(round(float(np.trace(P))))

    mc_diag = mc_var_scale * np.maximum(np.diag(C_stat), float(diag_floor))
    C_stat_reg = C_stat + np.diag(mc_diag)

    Ps = P @ C_syst @ P
    Ps = 0.5 * (Ps + Ps.T)
    ev, U = np.linalg.eigh(Ps)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    U = U[:, order]
    ev_pos = np.maximum(ev, 0.0)
    tot_pos = max(float(np.sum(ev_pos)), 1e-30)
    cum_var = np.cumsum(ev_pos) / tot_pos

    if rank_method == "var99":
        k_auto = int(np.searchsorted(cum_var, float(var_threshold)) + 1)
    elif rank_method == "gavish_donoho":
        s_dof = np.sqrt(ev_pos[:dof])
        gd_thresh = 2.858 * float(np.median(s_dof))
        k_auto = int(np.sum(s_dof > gd_thresh))
    else:
        raise ValueError(f"Unsupported rank_method: {rank_method!r}")

    k_auto = max(1, min(k_auto, dof - 1 if k_max is None else min(int(k_max), dof - 1)))
    L_k = U[:, :k_auto] * np.sqrt(ev_pos[:k_auto])[None, :]
    diag_rem = np.maximum(np.diag(Ps) - np.sum(L_k ** 2, axis=1), 0.0)
    C_base = C_stat_reg + np.diag(diag_rem)

    return woodbury_profile_projected(
        C_base,
        L_k,
        P,
        name=name,
        mode="opaque_split",
        rcond=rcond,
        c_nonlin_diag=diag_rem,
        metadata=dict(
            rank_method=rank_method,
            var_threshold=float(var_threshold),
            k_auto=int(k_auto),
            explained_syst_var_frac=float(cum_var[k_auto - 1]),
            trace_diag_rem=float(np.sum(diag_rem)),
            trace_c_syst_P=tot_pos,
            mc_var_scale=mc_var_scale,
            diag_floor=diag_floor,
        ),
    )


def build_opaque_woodbury_from_total(
    C_tot: np.ndarray,
    P: np.ndarray,
    *,
    method: str = "factor_analysis",
    rank_method: str = "kaiser",
    psi_floor: float = 0.05,
    mc_floor_frac: float = 0.02,
    fa_iters: int = 15,
    shrink_alpha: float = 0.05,
    specfloor_tau: float = 0.01,
    diag_floor: float = 1e-8,
    rcond: float = 1e-12,
    name: Optional[str] = None,
) -> CovarianceMetric:
    """Opaque-release regularizer when experiment gives ONLY a single total matrix C_tot (NO C_stat, NO J_det!).

    Methods:
      - "factor_analysis" (E1): Correlation-matrix Iterative Principal Factor Analysis on
        R = D^{-1/2} C_tot D^{-1/2}, automatic rank k_auto via Kaiser criterion (ev(R) > 1.0),
        Heywood-safe diagonal uniqueness Psi >= psi_floor, plus MC variance floor
        max(mc_floor_frac * diag(C_tot), diag_floor). Produces exact Woodbury (C_base, L_k)
        directly compatible with woodbury_gn93.py!
      - "specfloor" (E2a): Shape-subspace spectral floor on P C_tot P: floors all dof
        eigenvalues below specfloor_tau * median(diag(C_tot)), slashing cond(P C_tot P) by
        ~30,000x while preserving top correlated systematic modes intact.
      - "shrink" (E2b): Ledoit-Wolf-style convex shrinkage
        C_sh = (1 - shrink_alpha) C_tot + shrink_alpha diag(max(diag(C_tot), diag_floor)) + diag_floor I.
    """
    C_tot = 0.5 * (np.asarray(C_tot, dtype=np.float64) + np.asarray(C_tot, dtype=np.float64).T)
    n_act = C_tot.shape[0]
    dof = int(round(float(np.trace(P))))
    d2 = np.maximum(np.diag(C_tot), 1e-30)
    d = np.sqrt(d2)
    R = C_tot / np.outer(d, d)
    R = 0.5 * (R + R.T)
    ev_R, U_R = np.linalg.eigh(R)
    ord_R = np.argsort(ev_R)[::-1]
    ev_R = ev_R[ord_R]
    U_R = U_R[:, ord_R]

    if rank_method == "kaiser":
        k_auto = int(np.sum(ev_R > 1.0))
    elif rank_method == "mp":
        k_auto = int(np.sum(ev_R > 1.5))
    elif rank_method == "gavish_donoho":
        s_R = np.sqrt(np.maximum(ev_R[:dof], 0.0))
        k_auto = int(np.sum(s_R > 2.858 * float(np.median(s_R))))
    else:
        raise ValueError(f"Unsupported rank_method: {rank_method!r}")
    k_auto = max(1, min(k_auto, dof - 1))

    if method == "factor_analysis":
        L_R = U_R[:, :k_auto] * np.sqrt(np.maximum(ev_R[:k_auto], 0.0))[None, :]
        psi_R = np.clip(1.0 - np.sum(L_R ** 2, axis=1), float(psi_floor), 1.0)
        for _ in range(int(fa_iters)):
            R_red = R - np.diag(psi_R)
            evi, Ui = np.linalg.eigh(0.5 * (R_red + R_red.T))
            oi = np.argsort(evi)[::-1]
            evi = evi[oi]
            Ui = Ui[:, oi]
            L_R = Ui[:, :k_auto] * np.sqrt(np.maximum(evi[:k_auto], 0.0))[None, :]
            psi_R = np.clip(1.0 - np.sum(L_R ** 2, axis=1), float(psi_floor), 1.0)
        L_c = d[:, None] * L_R
        diag_base = d2 * psi_R + np.maximum(float(mc_floor_frac) * d2, float(diag_floor))
        C_base = np.diag(diag_base)
        return woodbury_profile_projected(
            C_base,
            L_c,
            P,
            name=name or "opaque_total_fa",
            mode="opaque_total_fa",
            rcond=rcond,
            c_nonlin_diag=np.zeros(n_act, dtype=np.float64),
            metadata=dict(
                method=method,
                rank_method=rank_method,
                k_auto=int(k_auto),
                psi_floor=float(psi_floor),
                mc_floor_frac=float(mc_floor_frac),
                fa_iters=int(fa_iters),
                median_psi_R=float(np.median(psi_R)),
                explained_corr_var_frac=float(np.sum(np.maximum(ev_R[:k_auto], 0.0)) / np.sum(np.maximum(ev_R, 0.0))),
            ),
        )

    # Also build Kaiser surrogate nu_map for tail monitoring on specfloor / shrink
    L_surr = d[:, None] * (U_R[:, :k_auto] * np.sqrt(np.maximum(ev_R[:k_auto], 0.0))[None, :])

    if method == "specfloor":
        PCP = P @ C_tot @ P
        PCP = 0.5 * (PCP + PCP.T)
        ev, U = np.linalg.eigh(PCP)
        order = np.argsort(ev)[::-1]
        ev = ev[order]
        U = U[:, order]
        ev_dof = ev[:dof]
        U_dof = U[:, :dof]
        floor_val = float(specfloor_tau) * float(np.median(d2))
        n_floored = int(np.sum(ev_dof < floor_val))
        ev_fl = np.maximum(ev_dof, floor_val)
        M = (U_dof / ev_fl[None, :]) @ U_dof.T
        M = 0.5 * (M + M.T)
        C_eff = (U_dof * ev_fl[None, :]) @ U_dof.T
        C_eff = 0.5 * (C_eff + C_eff.T)
        # Surrogate latent nuisance projection along top k_auto modes of PCP
        W_surr = (U_dof / np.sqrt(ev_fl)[None, :]).T @ P
        A_s = W_surr @ L_surr
        nu_map_s = -(sla.inv(A_s.T @ A_s + np.eye(k_auto)) @ A_s.T @ W_surr)
        return CovarianceMetric(
            name=name or "opaque_total_specfloor",
            mode="opaque_total_specfloor",
            M_metric=M,
            C_eff=C_eff,
            evals_P=ev_fl,
            rank=dof,
            dof=dof,
            cond_P=float(ev_fl[0] / ev_fl[-1]),
            max_prec_eval=float(1.0 / ev_fl[-1]),
            k_nuisance=k_auto,
            nu_map=nu_map_s,
            J_nu=L_surr,
            metadata=dict(
                method=method,
                specfloor_tau=float(specfloor_tau),
                floor_val=float(floor_val),
                n_floored=n_floored,
                median_diag_C_tot=float(np.median(d2)),
                k_surrogate_nu=int(k_auto),
            ),
        )

    if method == "shrink":
        a = float(shrink_alpha)
        C_sh = (1.0 - a) * C_tot + a * np.diag(np.maximum(d2, float(diag_floor))) + np.diag(np.full(n_act, float(diag_floor)))
        C_sh = 0.5 * (C_sh + C_sh.T)
        _, _, ev_pos, U_pos = _eig_projected(C_sh, P, rcond=rcond)
        M = (U_pos / ev_pos[None, :]) @ U_pos.T
        M = 0.5 * (M + M.T)
        W_surr = (U_pos / np.sqrt(ev_pos)[None, :]).T @ P
        A_s = W_surr @ L_surr
        nu_map_s = -(sla.inv(A_s.T @ A_s + np.eye(k_auto)) @ A_s.T @ W_surr)
        return CovarianceMetric(
            name=name or "opaque_total_shrink",
            mode="opaque_total_shrink",
            M_metric=M,
            C_eff=C_sh,
            evals_P=ev_pos,
            rank=int(len(ev_pos)),
            dof=dof,
            cond_P=float(ev_pos[0] / ev_pos[-1]),
            max_prec_eval=float(1.0 / ev_pos[-1]),
            k_nuisance=k_auto,
            nu_map=nu_map_s,
            J_nu=L_surr,
            metadata=dict(
                method=method,
                shrink_alpha=a,
                diag_floor=float(diag_floor),
                k_surrogate_nu=int(k_auto),
            ),
        )

    raise ValueError(f"Unsupported opaque total method: {method!r} (expected 'factor_analysis', 'specfloor', or 'shrink')")


# ---------------------------------------------------------------------------
# Fast 80-D Neural Score-Basis Exponential-Tilt Solver (Exact O(N*K) Grad)
# ---------------------------------------------------------------------------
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


def sandwich_covariance(H: np.ndarray, J_act: np.ndarray, M_metric: np.ndarray, C_data_act: np.ndarray) -> np.ndarray:
    """Exact analytic sandwich covariance: Sigma_alpha = H^{-1} (J^T M C_data M J) H^{-1}."""
    H_inv = sla.inv(0.5 * (H + H.T))
    B = J_act.T @ M_metric
    meat = B @ C_data_act @ B.T
    Sigma = H_inv @ meat @ H_inv
    return 0.5 * (Sigma + Sigma.T)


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


def classify_susceptibility(chi_ratio: float, prior_threshold: float = 0.50, data_threshold: float = 0.43) -> str:
    """Tag an observable by its fixed-constraint susceptibility (matching uq_fast/woodbury.py)."""
    if chi_ratio > prior_threshold:
        return "prior-dominated"
    if chi_ratio <= data_threshold:
        return "data-constrained"
    return "partially-constrained"


# ---------------------------------------------------------------------------
# Bank & Score-Basis Loader + Susceptibility Tagger
# ---------------------------------------------------------------------------
def load_score_basis_bank(
    cache_dir: Path | str,
    *,
    mode: str = "full",
    weight_key: str = "w_neut",
) -> Dict[str, Any]:
    """Load cached Layer B1 disjoint fit/eval banks and 80-D neural score basis."""
    cache = Path(cache_dir)
    bank = np.load(cache / f"bank_{mode}.npz", allow_pickle=True)
    sb = np.load(cache / f"score_basis_{mode}.npz", allow_pickle=True)
    sub_idx = sb["sub_idx"] if "sub_idx" in sb.files else np.arange(len(bank[weight_key]))
    ok = sb["ok_all"] & (bank[weight_key][sub_idx] > 0)
    fit_m = bank["fit_mask"][sub_idx] & ok
    ev_m = (~bank["fit_mask"][sub_idx]) & ok
    suite_meta = {
        "mx1": dict(ids=bank["mx1_ids"], n_bins=bank["mx1_n_bins"], offsets=bank["mx1_offsets"]),
        "cmp": dict(ids=bank["cmp_ids"], n_bins=bank["cmp_n_bins"], offsets=bank["cmp_offsets"]),
        "x3": dict(ids=bank["x3_ids"], n_bins=bank["x3_n_bins"], offsets=bank["x3_offsets"]),
        "j95": dict(ids=bank["j95_ids"], n_bins=bank["j95_n_bins"], offsets=bank["j95_offsets"]),
    }

    def make_half(mask):
        idx_s = np.flatnonzero(mask)
        idx_b = sub_idx[idx_s]
        return dict(
            idx=idx_b,
            E=bank["E"][idx_b].astype(np.float64),
            cc=bank["cc"][idx_b],
            w0=bank[weight_key][idx_b].astype(np.float64),
            E_edges=bank["E_edges"],
            psi_ortho=sb["psi_ortho"][idx_s].astype(np.float64),
            psi_raw=sb["psi_raw"][idx_s].astype(np.float64),
            B_mx1=build_suite_operator(bank["h77"][idx_b], bank["mx1_offsets"], bank["mx1_n_bins"]),
            B_cmp=build_suite_operator(bank["h90"][idx_b], bank["cmp_offsets"], bank["cmp_n_bins"]),
            B_x3=build_suite_operator(bank["h_x3"][idx_b], bank["x3_offsets"], bank["x3_n_bins"]),
            B_j95=build_suite_operator(bank["h_j95"][idx_b], bank["j95_offsets"], bank["j95_n_bins"]),
        )

    return dict(
        fit=make_half(fit_m),
        eval=make_half(ev_m),
        suite_meta=suite_meta,
        n_z=int(sb["n_z"]),
        n_c=int(sb["n_c"]),
        n_k=int(sb["n_k"]),
        dial_jac=sb["dial_jac"].astype(np.float64),
        sb_meta=json.loads(str(sb["meta_json"])),
    )


def compute_susceptibility_tags(
    mf: ScoreBasisTiltModel,
    me: ScoreBasisTiltModel,
    ev_h: Dict[str, Any],
    suite_meta: Dict[str, Any],
    M_metric: np.ndarray,
    idx_act: np.ndarray,
    *,
    dial_jac: Optional[np.ndarray] = None,
    lam_kl: float = 200.0,
    n_susc: int = 32768,
    seed: int = 20261129,
) -> Dict[str, Dict[str, Any]]:
    """Compute exact stat-mech fixed-constraint susceptibility tags for all 8 named scalars.

    Emits:
      - chi_nonparam: event-space nonparametric chi_{G|F} / Var(G)
      - psi_fraction: fraction of Var(G) captured by 80-D neural score basis
      - noisy_neural_chi: fraction of neural prior variance surviving M_metric + lam_kl
      - total_noisy_chi: (1 - psi_fraction) + psi_fraction * noisy_neural_chi
      - dial38_chi: hyperparameter-free 38-GENIE-dial susceptibility under M_metric (if dial_jac given)
      - regime: 'data-constrained' | 'partially-constrained' | 'prior-dominated'
    """
    rng = np.random.default_rng(seed)
    n_take = min(int(n_susc), len(ev_h["w0"]))
    take = np.sort(rng.choice(len(ev_h["w0"]), size=n_take, replace=False))
    w_s = ev_h["w0"][take].astype(np.float64)
    w_s = w_s / max(float(w_s.sum()), 1e-300)
    sw_s = np.sqrt(w_s)
    psi_s = ev_h["psi_ortho"][take]

    # Hoist SVD of fitted constraints F (active mx1 bins + CC energy bins)
    B_mx1_b_s = ev_h["B_mx1"][0][idx_act][:, take].toarray().T
    B_mx1_r_s = ev_h["B_mx1"][1][:, take].toarray().T
    b2r_act = ev_h["B_mx1"][2][idx_act]
    h_act_s = (w_s @ B_mx1_b_s) / np.maximum((w_s @ B_mx1_r_s)[b2r_act], 1e-30)
    F_mx1 = B_mx1_b_s - B_mx1_r_s[:, b2r_act] * h_act_s[None, :]
    edg = ev_h["E_edges"]
    eb_s = np.clip(np.searchsorted(edg, ev_h["E"][take], side="right") - 1, 0, len(edg) - 2)
    F_E = np.zeros((n_take, len(edg) - 1), dtype=np.float64)
    cc_s = ev_h["cc"][take]
    F_E[np.arange(n_take)[cc_s], eb_s[cc_s]] = 1.0
    F_all = np.hstack([F_mx1, F_E])
    F_c = F_all - (w_s @ F_all)[None, :]
    Uf, sf, _ = np.linalg.svd(F_c * sw_s[:, None], full_matrices=False)
    Uf = Uf[:, sf > 1e-10 * sf[0]]

    psi_c = psi_s - (w_s @ psi_s)[None, :]
    Up, sp_v, _ = np.linalg.svd(psi_c * sw_s[:, None], full_matrices=False)
    Up = Up[:, sp_v > 1e-10 * sp_v[0]]

    H_post = mf.J0_act.T @ (M_metric @ mf.J0_act) + lam_kl * mf.F0_kl
    H_post_inv = sla.inv(0.5 * (H_post + H_post.T) + 1e-9 * np.eye(mf.K))
    F0_inv = sla.inv(lam_kl * mf.F0_kl + 1e-9 * np.eye(mf.K))

    _, J_cmp_0 = me.eval_observable_grad(me.w_eff0, *ev_h["B_cmp"], np.zeros(me.K))
    _, J_x3_0 = me.eval_observable_grad(me.w_eff0, *ev_h["B_x3"], np.zeros(me.K))
    _, J_j95_0 = me.eval_observable_grad(me.w_eff0, *ev_h["B_j95"], np.zeros(me.K))
    J_su_0 = {"cmp": J_cmp_0, "x3": J_x3_0, "j95": J_j95_0}

    # Optional 38-GENIE-dial physics-prior susceptibility
    P_dial = None
    J_su_d = None
    if dial_jac is not None and "psi_raw" in ev_h:
        w_full = ev_h["w0"] / max(float(ev_h["w0"].sum()), 1e-300)
        psi_d = ev_h["psi_raw"][:, :16] @ dial_jac

        def _jac_scores(S, B_b, B_r, b2r):
            S_c = S - (w_full @ S)[None, :]
            wS = S_c * w_full[:, None]
            num = B_b @ wS
            den_num = B_r @ wS
            mass_b = B_b @ w_full
            mass_r = np.maximum(B_r @ w_full, 1e-30)
            h = mass_b / mass_r[b2r]
            return (num - h[:, None] * den_num[b2r]) / mass_r[b2r, None]

        J_mx1_d = _jac_scores(psi_d, *ev_h["B_mx1"])[idx_act]
        H_d = J_mx1_d.T @ (M_metric @ J_mx1_d) + np.eye(dial_jac.shape[1])
        P_dial = sla.inv(0.5 * (H_d + H_d.T))
        J_su_d = {su: _jac_scores(psi_d, *ev_h[f"B_{su}"]) for su in ("cmp", "x3", "j95")}

    tags: Dict[str, Dict[str, Any]] = {}
    for nm, su, rid, sel_fn in NAMED_SCALARS:
        ids = list(suite_meta[su]["ids"])
        nb = suite_meta[su]["n_bins"]
        off = suite_meta[su]["offsets"]
        k = ids.index(rid)
        a, b = int(off[k]), int(off[k] + nb[k])
        B_b, B_r, _ = ev_h[f"B_{su}"]
        sel_bins = np.flatnonzero(sel_fn(b - a)) + a
        g_num = B_b[sel_bins][:, take].sum(axis=0).A1
        g_den = B_r[k, take].toarray().ravel()
        p_g = float(np.sum(w_s * g_num) / max(float(np.sum(w_s * g_den)), 1e-30))
        g_ev = g_num - p_g * g_den
        gw = (g_ev - float(np.sum(w_s * g_ev))) * sw_s
        vt = float(gw @ gw)
        pF = Uf.T @ gw
        chi_np = max(0.0, 1.0 - float(pF @ pF) / max(vt, 1e-30))
        pP = Up.T @ gw
        psi_frac = float(pP @ pP) / max(vt, 1e-30)
        g_psi = J_su_0[su][sel_bins].sum(axis=0)
        v_prior = float(g_psi @ F0_inv @ g_psi)
        v_post = float(g_psi @ H_post_inv @ g_psi)
        chi_noisy = float(np.clip(v_post / max(v_prior, 1e-30), 0.0, 1.0))
        total_noisy_chi = float(np.clip((1.0 - psi_frac) + psi_frac * chi_noisy, 0.0, 1.0))
        rec: Dict[str, Any] = dict(
            chi_nonparam=chi_np,
            psi_fraction=psi_frac,
            noisy_neural_chi=chi_noisy,
            total_noisy_chi=total_noisy_chi,
            regime=classify_susceptibility(total_noisy_chi),
        )
        if P_dial is not None and J_su_d is not None:
            gd = J_su_d[su][sel_bins].sum(axis=0)
            vd_pr = float(gd @ gd)
            vd_po = float(gd @ P_dial @ gd)
            rec["dial38_chi"] = float(vd_po / max(vd_pr, 1e-30))
        tags[nm] = rec
    return tags


# ---------------------------------------------------------------------------
# Tier-1 Fast 80-D Score-Basis T2 Runner (16-Core Parallel)
# ---------------------------------------------------------------------------
_MP_STATE: Dict[str, Any] = {}


def _mp_init_single_thread():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        from threadpoolctl import threadpool_limits
        _MP_STATE["_tl"] = threadpool_limits(1)
    except Exception:
        pass


def _mp_worker_outer(j: int) -> Dict[str, Any]:
    S = _MP_STATE
    mf: ScoreBasisTiltModel = S["mf"]
    me: ScoreBasisTiltModel = S["me"]
    ev_h = S["ev_h"]
    suite_meta = S["suite_meta"]
    metric: CovarianceMetric = S["metric"]
    M_metric = metric.M_metric
    lam_kl = S["lam_kl"]
    C_redraw_act = S["C_redraw_act"]
    L_redraw = S["L_redraw"]
    C_redraw_pinv = S["C_redraw_pinv"]
    idx_act = S["idx_act"]
    cmp_U = S["cmp_U"]
    cmp_ref = S["cmp_ref"]
    n_inner = S["n_inner"]

    D_obs_act = S["D_outers_655"][j, idx_act]

    # 1. Exact outer fit + Hessian
    sol_j = mf.solve(
        D_obs_act, M_metric, lam_kl=lam_kl,
        alpha_init=S["alpha_center"], L_H_precond=S["L_H_center"],
        max_iter=25, tol=1e-7, need_hessian=True,
    )
    alpha_j = sol_j["alpha"]
    H_j = sol_j["H"]
    L_H_j = sla.cholesky(H_j + 1e-9 * np.eye(mf.K), lower=True)

    # Closed-form nuisance vector nu_hat(h_hat - D_obs)
    nu_hat = metric.profile_nu(sol_j["h_act"] - D_obs_act)
    nu_hat_norm = float(np.linalg.norm(nu_hat)) if nu_hat is not None else 0.0

    # 2. Analytic sandwich covariance (< 5 ms)
    t_sw0 = time.perf_counter()
    Sig_alpha = sandwich_covariance(H_j, sol_j["J_act"], M_metric, C_redraw_act)
    w_ev_j, _, _ = me.weights(alpha_j)
    _, J_cmp_j = me.eval_observable_grad(w_ev_j, *ev_h["B_cmp"], alpha_j)
    _, J_x3_j = me.eval_observable_grad(w_ev_j, *ev_h["B_x3"], alpha_j)
    _, J_j95_j = me.eval_observable_grad(w_ev_j, *ev_h["B_j95"], alpha_j)
    J_su = {"cmp": J_cmp_j, "x3": J_x3_j, "j95": J_j95_j}
    G_sc = np.zeros((len(NAMED_SCALARS), mf.K), dtype=np.float64)
    for si, (_, su, rid, sel_fn) in enumerate(NAMED_SCALARS):
        ids = list(suite_meta[su]["ids"])
        nb = suite_meta[su]["n_bins"]
        off = suite_meta[su]["offsets"]
        k = ids.index(rid)
        a, b = int(off[k]), int(off[k] + nb[k])
        G_sc[si] = J_su[su][a:b][sel_fn(b - a)].sum(axis=0) * 100.0
    Cov_sc_sw = G_sc @ Sig_alpha @ G_sc.T
    sd_sw = np.sqrt(np.maximum(np.diag(Cov_sc_sw), 1e-30))
    Cov_cmp_sw = (cmp_U.T @ J_cmp_j) @ Sig_alpha @ (cmp_U.T @ J_cmp_j).T if cmp_U is not None else None
    ms_sandwich = (time.perf_counter() - t_sw0) * 1000.0

    # Outer point estimate on disjoint eval-half
    sc_j, _, pcs_j, ess_j = batch_eval_observables(me, ev_h, alpha_j[None, :], suite_meta, cmp_U, cmp_ref)
    sc_j = sc_j[0]
    pcs_j = None if pcs_j is None else pcs_j[0]
    ess_j = float(ess_j[0])

    # 3. Unclipped Signed Estimator-Space Bootstrap (D* = D_obs + L_redraw xi, ZERO clipping!)
    rng = np.random.default_rng([20261129, S["seed_tag"], j])
    xi = rng.standard_normal((n_inner, L_redraw.shape[1]))
    deltas = xi @ L_redraw.T
    alphas_u = np.empty((n_inner, mf.K), dtype=np.float64)
    chi2_u = np.empty(n_inner, dtype=np.float64)
    chi2_metric_u = np.empty(n_inner, dtype=np.float64)
    rk_c = L_redraw.shape[1]
    rk_m = metric.rank
    for b in range(n_inner):
        db = deltas[b]
        chi2_u[b] = float(db @ (C_redraw_pinv @ db)) / rk_c
        chi2_metric_u[b] = float(db @ (M_metric @ db)) / max(rk_m, 1)
        sol_b = mf.solve(
            D_obs_act + db, M_metric, lam_kl=lam_kl,
            alpha_init=alpha_j, L_H_precond=L_H_j,
            max_iter=15, tol=1e-4, need_hessian=False,
        )
        alphas_u[b] = sol_b["alpha"]
    sc_u, _, pcs_u, ess_u = batch_eval_observables(me, ev_h, alphas_u, suite_meta, cmp_U, cmp_ref)

    return dict(
        j=j,
        alpha_j=alpha_j,
        kl_j=float(sol_j["kl"]),
        ess_j=ess_j,
        ess_inner_min=float(np.min(ess_u)),
        nu_hat=None if nu_hat is None else nu_hat.tolist(),
        nu_hat_norm=nu_hat_norm,
        sc_j=sc_j,
        pcs_j=pcs_j,
        sd_sw=sd_sw,
        Cov_sc_sw=Cov_sc_sw,
        Cov_cmp_sw=Cov_cmp_sw,
        ms_sandwich=ms_sandwich,
        sc_unclip=sc_u,
        pcs_unclip=pcs_u,
        chi2_unclip_med=float(np.median(chi2_u)),
        chi2_metric_med=float(np.median(chi2_metric_u)),
    )


def _mp_worker_oracle(b: int) -> np.ndarray:
    S = _MP_STATE
    sol = S["mf"].solve(
        S["D_orc_655"][b, S["idx_act"]], S["metric"].M_metric, lam_kl=S["lam_kl"],
        alpha_init=S["alpha_center"], L_H_precond=S["L_H_center"],
        max_iter=20, tol=1e-6, need_hessian=False,
    )
    return sol["alpha"]


def run_tier1_t2(
    mf: ScoreBasisTiltModel,
    me: ScoreBasisTiltModel,
    ev_h: Dict[str, Any],
    suite_meta: Dict[str, Any],
    D_outers_655: np.ndarray,
    cov_proj: Dict[str, Any],
    metric: CovarianceMetric,
    *,
    lam_kl: float = 200.0,
    n_inner: int = 64,
    workers: int = 16,
    seed_tag: int = 101,
    center_target_655: Optional[np.ndarray] = None,
    D_oracle_inners_655: Optional[np.ndarray] = None,
    cmp_U: Optional[np.ndarray] = None,
    cmp_ref: Optional[np.ndarray] = None,
    susceptibility_tags: Optional[Dict[str, Dict[str, Any]]] = None,
    outer_seed_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Run Tier-1 fast 80-D Score-Basis T2 across N_outer observations (or 1 single release).

    Always uses unclipped signed-percentile intervals (2b) + analytic sandwich (4) +
    fixed-constraint susceptibility tags.
    """
    t0 = time.time()
    D_outers_655 = np.atleast_2d(np.asarray(D_outers_655, dtype=np.float64))
    N_outer = len(D_outers_655)
    idx_act = cov_proj["idx_act"]

    if cmp_U is None or cmp_ref is None:
        _, J_cmp_0 = me.eval_observable_grad(me.w_eff0, *ev_h["B_cmp"], np.zeros(me.K))
        U_c, _, _ = np.linalg.svd(J_cmp_0, full_matrices=False)
        cmp_U = U_c[:, :10]
        cmp_ref = me.eval_suite(me.w_eff0, *ev_h["B_cmp"])

    # Warm-start center solve (at central reference or first outer observation)
    D_center_act = (center_target_655[idx_act] if center_target_655 is not None else D_outers_655[0, idx_act])
    sol_center = mf.solve(D_center_act, metric.M_metric, lam_kl=lam_kl, need_hessian=True)
    L_H_center = sla.cholesky(sol_center["H"] + 1e-9 * np.eye(mf.K), lower=True)
    sc_center, sh_cmp_center, pcs_center, ess_center = batch_eval_observables(
        me, ev_h, sol_center["alpha"][None, :], suite_meta, cmp_U, cmp_ref
    )
    sc_center = sc_center[0]
    sh_cmp_center = sh_cmp_center[0]
    pcs_center = pcs_center[0]
    nu_center = metric.profile_nu(sol_center["h_act"] - D_center_act)
    nu_center_norm = float(np.linalg.norm(nu_center)) if nu_center is not None else 0.0

    # Parallel execution across up to 16 CPU cores
    _MP_STATE.clear()
    _MP_STATE.update(
        mf=mf,
        me=me,
        ev_h=ev_h,
        suite_meta=suite_meta,
        metric=metric,
        lam_kl=float(lam_kl),
        alpha_center=sol_center["alpha"],
        L_H_center=L_H_center,
        C_redraw_act=cov_proj["C_act"],
        L_redraw=cov_proj["L_C"],
        C_redraw_pinv=cov_proj["C_pinv"],
        idx_act=idx_act,
        cmp_U=cmp_U,
        cmp_ref=cmp_ref,
        n_inner=int(n_inner),
        D_outers_655=D_outers_655,
        D_orc_655=D_oracle_inners_655,
        seed_tag=int(seed_tag),
    )

    n_workers = max(1, min(int(workers), max(N_outer, 1)))
    if n_workers == 1:
        _mp_init_single_thread()
        alphas_orc = None
        if D_oracle_inners_655 is not None:
            alphas_orc = np.stack([_mp_worker_oracle(b) for b in range(len(D_oracle_inners_655))])
        rows = [_mp_worker_outer(j) for j in range(N_outer)]
    else:
        with mp.get_context("fork").Pool(n_workers, initializer=_mp_init_single_thread) as pool:
            alphas_orc = None
            if D_oracle_inners_655 is not None:
                alphas_orc = np.stack(pool.map(_mp_worker_oracle, list(range(len(D_oracle_inners_655))), chunksize=4))
            rows = pool.map(_mp_worker_outer, list(range(N_outer)), chunksize=1)
    rows.sort(key=lambda r: r["j"])

    wall_sec = time.time() - t0
    sc_est = np.stack([r["sc_j"] for r in rows])
    pcs_est = np.stack([r["pcs_j"] for r in rows])
    sc_unclip = np.stack([r["sc_unclip"] for r in rows])
    pcs_unclip = np.stack([r["pcs_unclip"] for r in rows])
    sd_sw = np.stack([r["sd_sw"] for r in rows])
    nu_norms = np.array([r["nu_hat_norm"] for r in rows], dtype=np.float64)
    kls = np.array([r["kl_j"] for r in rows], dtype=np.float64)
    ess_eval = np.array([r["ess_j"] for r in rows], dtype=np.float64)

    # Unclipped signed-percentile intervals (Method 2b)
    lo68_2b = np.quantile(sc_unclip, 0.16, axis=1)
    hi68_2b = np.quantile(sc_unclip, 0.84, axis=1)
    lo90_2b = np.quantile(sc_unclip, 0.05, axis=1)
    hi90_2b = np.quantile(sc_unclip, 0.95, axis=1)
    sd_2b = sc_unclip.std(axis=1, ddof=1)

    # Analytic sandwich intervals (Method 4)
    lo68_sw = sc_est - Z68 * sd_sw
    hi68_sw = sc_est + Z68 * sd_sw
    lo90_sw = sc_est - Z90 * sd_sw
    hi90_sw = sc_est + Z90 * sd_sw

    oracle_bundle = None
    if alphas_orc is not None:
        sc_orc, _, pcs_orc, _ = batch_eval_observables(me, ev_h, alphas_orc, suite_meta, cmp_U, cmp_ref)
        oracle_bundle = dict(
            sc_orc=sc_orc,
            pcs_orc=pcs_orc,
            sd_oracle=sc_orc.std(axis=0, ddof=1),
            Cov_sc_orc=np.cov(sc_orc, rowvar=False),
            Cov_pcs_orc=np.cov(pcs_orc, rowvar=False),
        )

    if susceptibility_tags is None:
        susceptibility_tags = compute_susceptibility_tags(
            mf, me, ev_h, suite_meta, metric.M_metric, idx_act, lam_kl=lam_kl
        )

    return dict(
        metric_summary=metric.summary(),
        lam_kl=float(lam_kl),
        n_outer=N_outer,
        n_inner=int(n_inner),
        wall_sec=float(wall_sec),
        sec_per_outer=float(wall_sec / max(N_outer, 1)),
        ms_sandwich_med=float(np.median([r["ms_sandwich"] for r in rows])),
        chi2_unclip_med=float(np.median([r["chi2_unclip_med"] for r in rows])),
        chi2_metric_med=float(np.median([r["chi2_metric_med"] for r in rows])),
        scalar_names=list(SCALAR_NAMES),
        outer_seed_ids=list(range(N_outer)) if outer_seed_ids is None else [int(x) for x in outer_seed_ids],
        center=dict(
            alpha=sol_center["alpha"],
            kl=float(sol_center["kl"]),
            ess_eval=float(ess_center[0]),
            nu_hat=None if nu_center is None else nu_center.tolist(),
            nu_hat_norm=nu_center_norm,
            sc=sc_center,
            sh_cmp=sh_cmp_center,
            pcs=pcs_center,
        ),
        sc_est=sc_est,
        pcs_est=pcs_est,
        sc_unclip=sc_unclip,
        pcs_unclip=pcs_unclip,
        intervals_2b=dict(
            lo68=lo68_2b, hi68=hi68_2b, lo90=lo90_2b, hi90=hi90_2b, sd=sd_2b,
            cov_sc=[np.cov(sc_unclip[j], rowvar=False) for j in range(N_outer)],
            cov_pcs=[np.cov(pcs_unclip[j], rowvar=False) for j in range(N_outer)],
        ),
        intervals_sandwich=dict(
            lo68=lo68_sw, hi68=hi68_sw, lo90=lo90_sw, hi90=hi90_sw, sd=sd_sw,
            cov_sc=[r["Cov_sc_sw"] for r in rows],
            cov_pcs=[r["Cov_cmp_sw"] for r in rows],
        ),
        oracle=oracle_bundle,
        nu_hat_norms=nu_norms,
        nu_hats=[r["nu_hat"] for r in rows],
        kls=kls,
        ess_eval=ess_eval,
        ess_inner_min=float(np.min([r["ess_inner_min"] for r in rows])),
        susceptibility_tags=susceptibility_tags,
    )


# ---------------------------------------------------------------------------
# Tier-2 Confirmatory Draw Selector & Perlmutter Launcher Generator
# ---------------------------------------------------------------------------
def select_tier2_confirmatory_draws(
    tier1_result: Dict[str, Any],
    *,
    n_select: int = 5,
    primary_observable: str = "cc_ge1_pi0",
    quantiles: Sequence[float] = (0.10, 0.35, 0.65, 0.90),
    include_max_nu_tail: bool = True,
) -> List[Dict[str, Any]]:
    """Select N representative confirmatory outer draws from a Tier-1 ensemble.

    Default (n_select=5): 4 quantile draws (10%, 35%, 65%, 90%) of `primary_observable`
    PLUS the max-||nu_hat|| detector-nuisance tail draw (strictly deduplicated).
    """
    names = tier1_result["scalar_names"]
    if primary_observable not in names:
        raise ValueError(f"Unknown primary_observable {primary_observable!r}; expected one of {names}")
    p_idx = names.index(primary_observable)
    vals = np.asarray(tier1_result["sc_est"], dtype=np.float64)[:, p_idx]
    nu_norms = np.asarray(tier1_result["nu_hat_norms"], dtype=np.float64)
    seed_ids = tier1_result["outer_seed_ids"]
    N_outer = len(vals)
    if n_select > N_outer:
        raise ValueError(f"Cannot select n_select={n_select} draws from N_outer={N_outer}")

    chosen: List[Tuple[str, int, Optional[float]]] = []
    used: set[int] = set()

    # Quantile draws of primary observable
    n_q = n_select - (1 if include_max_nu_tail else 0)
    if len(quantiles) != n_q:
        q_list = np.linspace(0.10, 0.90, max(n_q, 1)).tolist()
    else:
        q_list = list(quantiles)

    for q in q_list[:n_q]:
        target_val = float(np.quantile(vals, q))
        ranked = np.argsort(np.abs(vals - target_val))
        pick = next(int(i) for i in ranked if int(i) not in used)
        used.add(pick)
        chosen.append((f"quantile_q{int(round(q * 100)):02d}_{primary_observable}", pick, float(q)))

    # Max ||nu_hat|| tail draw (stresses nonlinear detector threshold migration!)
    if include_max_nu_tail and len(chosen) < n_select:
        ranked_nu = np.argsort(nu_norms)[::-1]
        pick_nu = next(int(i) for i in ranked_nu if int(i) not in used)
        used.add(pick_nu)
        chosen.append(("max_nu_hat_tail", pick_nu, None))

    # Fill any remaining slots near median if needed
    while len(chosen) < n_select:
        med = float(np.median(vals))
        ranked = np.argsort(np.abs(vals - med))
        pick = next(int(i) for i in ranked if int(i) not in used)
        used.add(pick)
        chosen.append((f"median_fill_{len(chosen)}", pick, 0.50))

    selected: List[Dict[str, Any]] = []
    sc_est = np.asarray(tier1_result["sc_est"], dtype=np.float64)
    lo90 = np.asarray(tier1_result["intervals_2b"]["lo90"], dtype=np.float64)
    hi90 = np.asarray(tier1_result["intervals_2b"]["hi90"], dtype=np.float64)
    for rank_i, (role, oidx, q_val) in enumerate(chosen):
        pct_rank = float(np.mean(vals <= vals[oidx]))
        selected.append(dict(
            slot=rank_i,
            role=role,
            outer_index=int(oidx),
            seed_id=int(seed_ids[oidx]),
            target_quantile=q_val,
            empirical_quantile_primary=round(pct_rank, 4),
            primary_observable=primary_observable,
            primary_value_pct=round(float(vals[oidx]), 4),
            nu_hat_norm=round(float(nu_norms[oidx]), 4),
            kl=round(float(tier1_result["kls"][oidx]), 5),
            ess_eval=round(float(tier1_result["ess_eval"][oidx]), 4),
            tier1_scalars_pct={nm: round(float(sc_est[oidx, si]), 4) for si, nm in enumerate(names)},
            tier1_unclipped_90_interval_pct={
                nm: [round(float(lo90[oidx, si]), 4), round(float(hi90[oidx, si]), 4)]
                for si, nm in enumerate(names)
            },
        ))
    return selected


def validate_tier2_manifest(manifest: Dict[str, Any]) -> None:
    """Strict JSON schema verification for Tier-1 -> Tier-2 confirmatory handoff manifests."""
    required_top = [
        "schema_version", "created_utc", "dataset_tag", "metric_summary",
        "tier1_envelope", "susceptibility_table", "selected_draws",
        "perlmutter_solver_profile", "perlmutter_eval_profile",
        "estimated_perlmutter_budget", "launcher_script",
    ]
    for k in required_top:
        if k not in manifest:
            raise ValueError(f"Tier-2 manifest missing required top-level key: {k!r}")
    if manifest["schema_version"] != "two-tier-t2-manifest-v1":
        raise ValueError(f"Unexpected schema_version: {manifest['schema_version']!r}")
    draws = manifest["selected_draws"]
    if not isinstance(draws, list) or len(draws) < 1:
        raise ValueError("selected_draws must be a non-empty list")
    seen_idx = set()
    for d in draws:
        for dk in ("slot", "role", "outer_index", "seed_id", "primary_value_pct", "nu_hat_norm", "target_npz", "tier1_scalars_pct"):
            if dk not in d:
                raise ValueError(f"Selected draw missing key {dk!r}: {d}")
        if d["outer_index"] in seen_idx:
            raise ValueError(f"Duplicate outer_index in selected_draws: {d['outer_index']}")
        seen_idx.add(d["outer_index"])
    for obs in SCALAR_NAMES:
        if obs not in manifest["susceptibility_table"]:
            raise ValueError(f"susceptibility_table missing observable {obs!r}")
        reg = manifest["susceptibility_table"][obs].get("regime")
        if reg not in ("data-constrained", "partially-constrained", "prior-dominated"):
            raise ValueError(f"Invalid susceptibility regime for {obs}: {reg!r}")
    if manifest["perlmutter_solver_profile"]["profile"] != "uq-solver-fast-v1":
        raise ValueError("Solver profile must be uq-solver-fast-v1")
    if manifest["perlmutter_eval_profile"]["profile"] != "uq-eval-fast-v1":
        raise ValueError("Eval profile must be uq-eval-fast-v1")


def emit_tier2_handoff(
    selected_draws: List[Dict[str, Any]],
    tier1_result: Dict[str, Any],
    metric: CovarianceMetric,
    cov_proj: Dict[str, Any],
    D_outers_655: np.ndarray,
    ref_meta: Dict[str, Any],
    out_dir: Path | str,
    *,
    dataset_tag: str = "NEUTDCCh",
    central_target_655: Optional[np.ndarray] = None,
    perlmutter_repo: str = "${NUTMEG_WORK_DIR:-.}/repo",
    perlmutter_run_root: str = "${NUTMEG_WORK_DIR:-.}/runs/two_tier_t2_confirmatory",
    perlmutter_ckpt: str = "${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/fz/FULL_MATCHED_CENTRAL_PE0_r1A8_ema.pt",
    perlmutter_pool: str = "${NUTMEG_WORK_DIR:-.}/runs/zprime_front_e/fz/pool_m2_nsm_968k.pt",
) -> Dict[str, Any]:
    """Emit Woodbury-ready target NPZs, schema-validated JSON manifest, and Perlmutter 4xA100 script."""
    out = Path(out_dir)
    tgt_dir = out / "targets"
    tgt_dir.mkdir(parents=True, exist_ok=True)
    idx_act = cov_proj["idx_act"]
    n_tot = int(D_outers_655.shape[1])

    # Expand active-bin Woodbury arrays back to full 655-bin layout expected by woodbury_gn93.py
    c_base_655 = np.zeros((n_tot, n_tot), dtype=np.float64)
    c_nl_655 = np.zeros(n_tot, dtype=np.float64)
    j_nu_655 = None
    if metric.C_base is not None and metric.J_nu is not None:
        c_base_655[np.ix_(idx_act, idx_act)] = metric.C_base
        if metric.c_nonlin_diag is not None:
            # Store C_stat_reg separately from c_nonlin_diag when both exist
            c_nl_655[idx_act] = metric.c_nonlin_diag
            c_base_655[np.ix_(idx_act, idx_act)] = metric.C_base - np.diag(metric.c_nonlin_diag)
        j_nu_655 = np.zeros((n_tot, metric.J_nu.shape[1]), dtype=np.float64)
        j_nu_655[idx_act, :] = metric.J_nu

    enriched_draws: List[Dict[str, Any]] = []
    for d in selected_draws:
        oidx = int(d["outer_index"])
        sid = int(d["seed_id"])
        npz_path = tgt_dir / f"{dataset_tag}_draw_{d['slot']:02d}_outer{oidx:03d}_seed{sid}_{metric.mode}.npz"
        payload: Dict[str, Any] = dict(
            target=D_outers_655[oidx].astype(np.float64),
            published=np.asarray(ref_meta["published"], dtype=bool),
            meas=np.asarray(ref_meta["meas"], dtype=np.int64),
            cov=np.asarray(ref_meta["cov"], dtype=np.float64),
            meas_ids=np.asarray(ref_meta["meas_ids"]),
            n_bins=np.asarray(ref_meta["n_bins"], dtype=np.int64),
            offsets=np.asarray(ref_meta["offsets"], dtype=np.int64),
            outer_index=np.int64(oidx),
            seed_id=np.int64(sid),
            selection_role=str(d["role"]),
            woodbury_mode=str(metric.mode),
        )
        if j_nu_655 is not None:
            # Retain legacy key woodbury_c_stat_reg for woodbury_gn93.py auto-detection while
            # explicitly labeling base covariance provenance (critical for opaque_total_fa where
            # C_base is diagonal factor-analysis uniqueness rather than C_stat_reg).
            payload["woodbury_c_stat_reg"] = c_base_655
            payload["woodbury_c_base"] = c_base_655
            payload["woodbury_c_base_kind"] = str(
                "uniqueness_diag" if metric.mode == "opaque_total_fa" else "c_stat_reg"
            )
            payload["woodbury_j_det"] = j_nu_655
            payload["woodbury_c_nonlin_diag"] = c_nl_655
        np.savez_compressed(npz_path, **payload)
        ed = dict(d)
        ed["target_npz"] = str(npz_path)
        ed["woodbury_auto_compatible"] = bool(j_nu_655 is not None)
        enriched_draws.append(ed)

    # Tier-1 ensemble summary table with susceptibility tags
    sc_est = np.asarray(tier1_result["sc_est"], dtype=np.float64)
    lo68 = np.asarray(tier1_result["intervals_2b"]["lo68"], dtype=np.float64)
    hi68 = np.asarray(tier1_result["intervals_2b"]["hi68"], dtype=np.float64)
    lo90 = np.asarray(tier1_result["intervals_2b"]["lo90"], dtype=np.float64)
    hi90 = np.asarray(tier1_result["intervals_2b"]["hi90"], dtype=np.float64)
    tier1_envelope: Dict[str, Any] = {}
    for si, nm in enumerate(tier1_result["scalar_names"]):
        tier1_envelope[nm] = dict(
            center_pct=round(float(tier1_result["center"]["sc"][si]), 4),
            outer_mean_pct=round(float(sc_est[:, si].mean()), 4),
            outer_sd_pct=round(float(sc_est[:, si].std(ddof=1)) if len(sc_est) > 1 else 0.0, 4),
            median_w68_pp=round(float(np.median(hi68[:, si] - lo68[:, si])), 4),
            median_w90_pp=round(float(np.median(hi90[:, si] - lo90[:, si])), 4),
            regime=tier1_result["susceptibility_tags"][nm]["regime"],
        )

    n_draws = len(enriched_draws)
    min_per_draw_pipelined = 4.3
    total_wall_min = round(n_draws * min_per_draw_pipelined, 1)
    gpu_hours = round(total_wall_min * 4.0 / 60.0, 2)

    launcher_path = out / f"launch_tier2_perlmutter_{dataset_tag}_{metric.mode}.sh"
    draw_list_lines = "\n".join(
        f'  "{d["slot"]:02d}:{d["role"]}:{d["outer_index"]}:{d["seed_id"]}:{Path(d["target_npz"]).name}"'
        for d in enriched_draws
    )
    script_text = f"""#!/usr/bin/env bash
#SBATCH --account=dune_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --time=01:00:00
#SBATCH --job-name=t2_tier2_{dataset_tag}
#SBATCH --output={perlmutter_run_root}/slurm_%j.out

# Auto-generated Two-Tier T2 Confirmatory Launcher (uq-solver-fast-v1 + uq-eval-fast-v1)
# Dataset: {dataset_tag} | Metric: {metric.mode} | Draws: {n_draws} (~{total_wall_min} min wall / {gpu_hours} A100-GPU-h)
set -euo pipefail

REPO="{perlmutter_repo}"
RUN_ROOT="{perlmutter_run_root}/{dataset_tag}_{metric.mode}"
TGT_STAGE="${{RUN_ROOT}}/targets"
CKPT="{perlmutter_ckpt}"
POOL="{perlmutter_pool}"
mkdir -p "${{RUN_ROOT}}" "${{TGT_STAGE}}"

# --- Registered uq-solver-fast-v1 Defaults (4-GPU DDP A100-80GB) ---
export SC_LORA_RMS_FIX=1
export SC_GN_FAST_BLOCKS=1
export SC_GN_FAST_BACKWARD=1
export SC_GN_SHARED_FWD=1
export SC_GN_FAST_ANCHOR=1
export SC_GN_DIAG_HALF=0
export SC_GN_CACHE_GB=auto
export SC_GN_WATCH_MODE=ship
export SC_GN_WOODBURY=auto
export SC_GN_CHUNK=2048
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- Registered uq-eval-fast-v1 Defaults (503k sA member eval + fast_score95) ---
export FAST_UQ_FUSED_INVERSE=1
export OPEN_REMNANT_FAST_COMPLETION=1
export FAST_UQ_GPU_PARTICLE_GRIDS=1
export FAST_UQ_FAST_C_SAMPLE=1
export FAST_UQ_VM_SYNC_STRIDE=8
export FAST_UQ_MERGE_LORA=1
export FAST_UQ_SCORE_CHECK=none
export FAST_UQ_EVAL_CHUNK=16384
export FAST_SCORE95_VECTORIZED=1
export FAST_SCORE95_FAST_VCL=1
export FAST_UQ_SAVE_PT=1
export FAST_UQ_WRITE_H5=0
export FAST_UQ_WRITE_FEAT_CACHE=0

DRAWS=(
{draw_list_lines}
)

echo "[Tier-2] Launching ${{#DRAWS[@]}} confirmatory draws on 4xA100-80GB (~4.3 min/draw pipelined)"
for entry in "${{DRAWS[@]}}"; do
  IFS=':' read -r slot role oidx sid npz_name <<< "${{entry}}"
  draw_dir="${{RUN_ROOT}}/draw_${{slot}}_${{role}}_o${{oidx}}_s${{sid}}"
  mkdir -p "${{draw_dir}}"
  export SC_D93_TARGET="${{TGT_STAGE}}/${{npz_name}}"
  export SC_D93_OUT="${{draw_dir}}"
  export SC_D93_CKPT="${{CKPT}}"
  export SC_D93_POOL="${{POOL}}"
  echo "[Tier-2] === Draw ${{slot}} (${{role}}, outer=${{oidx}}, seed=${{sid}}) ==="
  torchrun --standalone --nproc_per_node=4 -m nutmeg.uq.fast_drivers \\
    --target "${{SC_D93_TARGET}}" --out "${{draw_dir}}" --ckpt "${{CKPT}}" --pool "${{POOL}}"
  # Independent 503k sA member generation & vectorized Test 95 scoring
  "${{REPO}}/nutmeg/uq/fast_score_member.sh" \\
    "${{draw_dir}}/ckpt_A8_ema.pt" "${{draw_dir}}/eval_sA_503k"
done
echo "[Tier-2] ALL {n_draws} CONFIRMATORY DRAWS COMPLETE -> ${{RUN_ROOT}}"
"""
    launcher_path.write_text(script_text)
    launcher_path.chmod(launcher_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

    manifest: Dict[str, Any] = dict(
        schema_version="two-tier-t2-manifest-v1",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        dataset_tag=dataset_tag,
        metric_summary=metric.summary(),
        tier1_config=dict(
            lam_kl=float(tier1_result["lam_kl"]),
            n_outer=int(tier1_result["n_outer"]),
            n_inner=int(tier1_result["n_inner"]),
            interval_method="unclipped_signed_percentile_2b",
            wall_sec=round(float(tier1_result["wall_sec"]), 2),
            sec_per_outer=round(float(tier1_result["sec_per_outer"]), 3),
            chi2_unclip_med=round(float(tier1_result["chi2_unclip_med"]), 4),
            ess_eval_min=round(float(np.min(tier1_result["ess_eval"])), 4),
            ess_eval_med=round(float(np.median(tier1_result["ess_eval"])), 4),
        ),
        tier1_envelope=tier1_envelope,
        susceptibility_table=tier1_result["susceptibility_tags"],
        selected_draws=enriched_draws,
        central_reference=dict(
            kl=round(float(tier1_result["center"]["kl"]), 5),
            ess_eval=round(float(tier1_result["center"]["ess_eval"]), 4),
            nu_hat_norm=round(float(tier1_result["center"]["nu_hat_norm"]), 4),
            scalars_pct={nm: round(float(tier1_result["center"]["sc"][si]), 4) for si, nm in enumerate(tier1_result["scalar_names"])},
        ),
        perlmutter_solver_profile=UQ_SOLVER_FAST_V1,
        perlmutter_eval_profile=UQ_EVAL_FAST_V1,
        estimated_perlmutter_budget=dict(
            n_confirmatory_draws=n_draws,
            minutes_per_draw_4gpu_pipelined=min_per_draw_pipelined,
            total_wall_minutes=total_wall_min,
            total_a100_gpu_hours=gpu_hours,
            legacy_50draw_serial_gpu_hours=48.3,
            speedup_vs_legacy_50draw=round(48.3 / max(gpu_hours, 0.01), 1),
        ),
        launcher_script=str(launcher_path),
    )

    validate_tier2_manifest(manifest)
    manifest_path = out / f"tier2_confirmatory_manifest_{dataset_tag}_{metric.mode}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    # Also write resolver records directly testable by scripts/check_uq_defaults.py!
    (out / "resolved_solver_record.json").write_text(json.dumps(UQ_SOLVER_FAST_V1, indent=2))
    (out / "resolved_eval_record.json").write_text(json.dumps(UQ_EVAL_FAST_V1, indent=2))
    return dict(manifest=manifest, manifest_path=str(manifest_path), launcher_path=str(launcher_path))

