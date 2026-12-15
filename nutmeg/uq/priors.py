"""Fisher-geometry inverse-density and local data-weighted T1 prior builders.

Replaces ad-hoc string-label family weighting (``1 / n_family``) with intrinsic
parameterization-invariant geometry in Fisher-whitened ``z'`` / ``alpha`` space
(where Euclidean distance approximates ``sqrt(2 * KL(p_i || p_j))``), plus
optional outlier-resistant Huber weighting and local/data-weighted priors
(Mixture-of-Gaussians BMA and exposure-invariant ``W_phys`` local weighting).

Key invariants:
  1. **Exact duplication / clone invariance (``simplex_kernel_energy``):**
     Minimizing pairwise kernel similarity energy ``min_{w in Delta} w^T K w``
     with self-consistent weighted-median Fisher length scale ensures that
     adding 200 duplicate or tightly clustered GENIE tunes leaves the induced
     prior measure and covariance invariant, while two physically distinct
     tunes in the same codebase automatically receive independent weight.
  2. **Multi-channel shared-ZMap ready:**
     Accepts either single-channel ``[N, K]`` coordinates or multi-channel
     ``(projectile, target)`` stacks/dicts ``{channel: [N, K_c]}`` with
     channel-balanced Fisher distances and arbitrary ``(n_z, n_ck)`` splits
     (including ``z'``-only ``n_ck = 0``).
  3. **Outlier & terrible-generator protection:**
     Supports optional radial Huber damping (bounding adversarial outlier
     influence linearly instead of quadratically), external ``eA``/``hA``
     benchmark pre-screening (``external_chi2``), and local data-weighted
     priors (Woodbury marginal-likelihood BMA or ``W_phys``-tempered local
     compatibility) with an automatic Kish ESS floor to prevent collapse at
     high exposure (DUNE ND).
  4. **Zero PyTorch dependency:** Pure NumPy/SciPy for CPU and release bundles.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize

# Default hyperparameters (Fisher-geometry prior)
DEFAULT_PRIOR_WEIGHTING: str = "simplex_kernel_energy"
DEFAULT_PRIOR_SCALE_FACTOR: float = 0.45
DEFAULT_PRIOR_KERNEL: str = "matern32"
DEFAULT_PRIOR_W_EMP: float = 0.55
DEFAULT_PRIOR_W_DIAL: float = 0.25
DEFAULT_PRIOR_W_ISO: float = 0.20
DEFAULT_PRIOR_JITTER: float = 1e-6
DEFAULT_PRIOR_HUBER_C: Optional[float] = None
DEFAULT_LOCAL_MIN_ESS: float = 3.0
DEFAULT_LOCAL_VETO_DELTA_Q: float = 6.0


@dataclass(frozen=True)
class FisherGeometryWeights:
    """Geometry-based independence weights for ``N`` held-in generator models."""

    weights: np.ndarray                 # [N] final normalized weights (sum == 1)
    raw_geom_weights: np.ndarray        # [N] pure geometry weights before Huber/external
    huber_factors: np.ndarray           # [N] radial outlier factors in (0, 1]
    external_factors: np.ndarray        # [N] external benchmark factors in (0, 1]
    method: str
    length_scale: float
    n_eff_kish: float
    pairwise_dist: np.ndarray           # [N, N] Fisher Euclidean distance matrix
    kernel_matrix: np.ndarray           # [N, N] kernel matrix K_ij
    n_unique_clusters: int
    channel_weights: Optional[np.ndarray] = None


@dataclass(frozen=True)
class StructuredPriorResult:
    """Structured full-rank prior ``(mu, Sigma_prior)`` in ``(n_z, n_ck)`` space."""

    mu: np.ndarray                      # [K] geometry-weighted mean
    sigma_prior: np.ndarray             # [K, K] strictly SPD prior covariance
    c_emp: np.ndarray                   # [K, K] weighted empirical cross-generator cov
    c_dial_blk: np.ndarray              # [K, K] block-trace-matched dial cov
    d_iso: np.ndarray                   # [K, K] block-trace-matched isotropic floor
    geom_weights: FisherGeometryWeights
    v_z: float
    v_ck: float
    n_z: int
    n_ck: int
    w_emp: float
    w_dial: float
    w_iso: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LocalPriorPosteriorResult:
    """Data-weighted / local T1 prior conditional covariance around ``F_obs``."""

    mode: str                           # "bma_mog_k200" | "wphys_local_k200" | "global"
    prior_weights: np.ndarray           # [N] geometry weights before data conditioning
    posterior_weights: np.ndarray       # [N] data-updated weights pi_i
    n_eff_prior: float
    n_eff_post: float
    temperature: float                  # effective tempering >= 1.0
    sigma_alpha_t1: np.ndarray          # [K, K] conditional Term-1 covariance in alpha-space
    sigma_prior_eff: np.ndarray         # [K, K] effective prior covariance for susceptibility
    mu_alpha_post: np.ndarray           # [K] data-weighted mean in alpha-space
    component_misfit: np.ndarray        # [N] per-generator misfit Q_i (or e_phys^2)
    within_trace_share: float
    between_trace_share: float
    vetoed_mask: Optional[np.ndarray] = None  # [N] True for models excluded by gross-outlier veto


@dataclass(frozen=True)
class ExperimentTerm1Spec:
    """Single experiment / channel contribution to a joint multi-experiment T1 prior fit."""

    name: str
    j_vis: np.ndarray                               # [M_e, K] visible Jacobian in shared K-D space
    delta_f_obs: np.ndarray                         # [M_e] observed residual (f_obs - f_0)
    m_wood: Optional[np.ndarray] = None             # [M_e, M_e] nuisance-profiled Woodbury metric
    w_phys: Optional[np.ndarray] = None             # [M_e, M_e] pure-shape W_phys metric
    f_heldin_delta: Optional[np.ndarray] = None     # Optional exact [N, M_e] nonlinear shifts
    weight: float = 1.0                             # Optional positive experiment balance weight
    dof: Optional[float] = None                     # Optional active degrees of freedom


@dataclass(frozen=True)
class MultiExperimentLocalPriorResult:
    """Joint multi-experiment local/data-weighted T1 prior with per-experiment misfit attribution."""

    posterior: LocalPriorPosteriorResult
    experiment_names: Tuple[str, ...]
    joint_fisher: np.ndarray                        # [K, K] sum_e w_e J_e^T M_e J_e
    joint_i_minus_kj: np.ndarray                    # [K, K] I - K_joint J_tot
    per_experiment_misfit: Dict[str, np.ndarray]    # name -> [N] standalone misfit Q_{i,e}
    total_dof: float


def _weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, q: float = 0.5) -> float:
    """Compute exact weighted quantile of 1-D values with nonnegative weights."""
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if v.size == 0:
        return 0.0
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(mask):
        return float(np.median(v[np.isfinite(v)])) if np.any(np.isfinite(v)) else 0.0
    v = v[mask]
    w = w[mask]
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s)
    total = float(cdf[-1])
    if total <= 0.0:
        return float(np.median(v_s))
    cdf = (cdf - 0.5 * w_s) / total
    return float(np.interp(float(np.clip(q, 0.0, 1.0)), cdf, v_s))


def compute_multichannel_fisher_distances(
    alphas: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]],
    *,
    channel_weights: Optional[Sequence[float]] = None,
    block_weights: Optional[Tuple[float, float]] = None,
    n_z: Optional[int] = None,
    channel_masks: Optional[Mapping[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute pairwise Fisher Euclidean distances for single- or multi-channel models.

    Supports:
      - Single array ``[N, K]`` in Fisher-whitened coordinates.
      - Multi-channel list/dict of ``[N, K_c]`` arrays (e.g., shared cross-channel
        ``ZMap`` embeddings evaluated across ``(projectile, target)`` channels such
        as ``numu_Ar40``, ``numu_C12``, ``antinumu_Ar40``, ``e_Ar40``).
      - Optional ``block_weights=(w_z, w_ck)`` when weighting the ``z'`` and ``CK_perp``
        blocks differently inside a single channel.
      - Optional ``channel_masks={name: bool[N]}`` when a subset of worlds is absent
        or masked in a particular channel (e.g. ``GiBUU`` C-masked channels).

    Returns ``(D_mat [N, N], resolved_channel_weights_or_None)``.
    """
    if isinstance(alphas, Mapping):
        names = list(alphas.keys())
        if not names:
            raise ValueError("alphas mapping must be non-empty")
        mats = [np.asarray(alphas[k], dtype=np.float64) for k in names]
        masks = (
            [np.asarray(channel_masks[k], dtype=bool).ravel() if (channel_masks and k in channel_masks) else None for k in names]
        )
    elif isinstance(alphas, (list, tuple)):
        if not alphas:
            raise ValueError("alphas sequence must be non-empty")
        # Distinguish list of [N, K_c] 2-D channel matrices from a single 2-D list-of-lists
        first = np.asarray(alphas[0], dtype=np.float64)
        if first.ndim == 2:
            mats = [np.asarray(a, dtype=np.float64) for a in alphas]
            masks = [None] * len(mats)
        else:
            mats = [np.asarray(alphas, dtype=np.float64)]
            masks = [None]
    else:
        arr = np.asarray(alphas, dtype=np.float64)
        if arr.ndim == 3:
            mats = [arr[c] for c in range(arr.shape[0])]
            masks = [None] * len(mats)
        elif arr.ndim == 2:
            mats = [arr]
            masks = [None]
        else:
            raise ValueError(f"Expected 2-D [N, K] or 3-D [C, N, K] array, got shape {arr.shape}")

    n_worlds = mats[0].shape[0]
    for m in mats:
        if m.ndim != 2 or m.shape[0] != n_worlds:
            raise ValueError(f"All channel matrices must have shape ({n_worlds}, K_c), got {m.shape}")

    n_ch = len(mats)
    if channel_weights is None:
        cw = np.full(n_ch, 1.0 / n_ch, dtype=np.float64)
    else:
        cw = np.asarray(channel_weights, dtype=np.float64).ravel()
        if cw.size != n_ch or np.any(cw < 0.0) or float(np.sum(cw)) <= 0.0:
            raise ValueError(f"channel_weights must be nonnegative of length {n_ch} with positive sum")
        cw = cw / float(np.sum(cw))

    d2_acc = np.zeros((n_worlds, n_worlds), dtype=np.float64)
    w_acc = np.zeros((n_worlds, n_worlds), dtype=np.float64)

    for c_idx, mat in enumerate(mats):
        k_c = mat.shape[1]
        if block_weights is not None and n_z is not None and 0 < int(n_z) < k_c:
            wz, wck = float(block_weights[0]), float(block_weights[1])
            scale_vec = np.concatenate([
                np.full(int(n_z), math.sqrt(max(wz, 0.0)), dtype=np.float64),
                np.full(k_c - int(n_z), math.sqrt(max(wck, 0.0)), dtype=np.float64),
            ])
            mc = mat * scale_vec[None, :]
        else:
            mc = mat

        # Exact squared Euclidean distance matrix (numerically non-negative)
        diff = mc[:, None, :] - mc[None, :, :]
        d2_c = np.einsum("ijk,ijk->ij", diff, diff)
        d2_c = np.maximum(0.5 * (d2_c + d2_c.T), 0.0)
        np.fill_diagonal(d2_c, 0.0)

        if masks[c_idx] is not None:
            valid = masks[c_idx]
            if valid.size != n_worlds:
                raise ValueError(f"channel mask length {valid.size} != {n_worlds}")
            pair_ok = np.outer(valid, valid).astype(np.float64)
            d2_acc += cw[c_idx] * d2_c * pair_ok
            w_acc += cw[c_idx] * pair_ok
        else:
            d2_acc += cw[c_idx] * d2_c
            w_acc += cw[c_idx]

    d2_norm = np.where(w_acc > 0.0, d2_acc / np.where(w_acc > 0.0, w_acc, 1.0), 0.0)
    d2_norm = np.maximum(0.5 * (d2_norm + d2_norm.T), 0.0)
    np.fill_diagonal(d2_norm, 0.0)
    return np.sqrt(d2_norm), (cw if n_ch > 1 else None)


def _deduplicate_by_distance(d_mat: np.ndarray, tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """Group bitwise/near-exact duplicates (``D_ij <= tol``) into unique representatives.

    Returns ``(rep_indices [U], group_id_of_world [N])`` where each unique group ``u``
    is represented by ``rep_indices[u]``. Splitting optimal cluster weight equally
    across exact duplicates guarantees exact symmetry and O(U^2) speed even if one
    world is duplicated 10,000 times.
    """
    n = d_mat.shape[0]
    group_of = np.full(n, -1, dtype=np.int64)
    reps: list[int] = []
    for i in range(n):
        if group_of[i] >= 0:
            continue
        gid = len(reps)
        reps.append(i)
        same = np.where((group_of < 0) & (d_mat[i] <= tol))[0]
        group_of[same] = gid
    return np.asarray(reps, dtype=np.int64), group_of


def _project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto the unit probability simplex (Duchi et al. 2008)."""
    v = np.asarray(v, dtype=np.float64).ravel()
    n = v.size
    if n == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.where(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    w = np.maximum(v - theta, 0.0)
    s = float(np.sum(w))
    return w / s if s > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)


def solve_simplex_kernel_energy_weights(
    k_mat: np.ndarray,
    *,
    entropy_reg: float = 0.0,
    dup_tol: float = 1e-10,
    max_iter: int = 800,
    tol: float = 1e-12,
) -> Tuple[np.ndarray, int]:
    """Solve ``min_{w in Delta^{N-1}} 0.5 * w^T K w + entropy_reg * sum_i w_i log w_i``.

    This is the exact RKHS / minimum-energy independence measure on the simplex:
      - **Strictly clone-invariant:** Duplicating any generator ``M`` times leaves the
        induced probability measure ``sum_i w_i delta_{alpha_i}`` invariant to machine
        precision (at ``entropy_reg = 0``), and unlike raw Sanderson-Knutti it NEVER
        crushes a distinct nearby neighbor of a heavily cloned cluster.
      - **Guaranteed globally optimal:** Since ``K`` is positive-semidefinite (Gaussian
        or Matern kernel), the objective is convex over the simplex.

    Returns ``(weights [N], n_unique_groups)``.
    """
    km = np.asarray(k_mat, dtype=np.float64)
    if km.ndim != 2 or km.shape[0] != km.shape[1]:
        raise ValueError(f"Expected square kernel matrix, got {km.shape}")
    n = km.shape[0]
    if n == 0:
        raise ValueError("Kernel matrix must be non-empty")
    if n == 1:
        return np.ones(1, dtype=np.float64), 1

    km = 0.5 * (km + km.T)
    # Identify exact duplicates via kernel distance sqrt(max(K_ii + K_jj - 2 K_ij, 0))
    diag = np.diag(km)
    k_dist = np.sqrt(np.maximum(diag[:, None] + diag[None, :] - 2.0 * km, 0.0))
    reps, group_of = _deduplicate_by_distance(k_dist, tol=dup_tol)
    u = reps.size
    if u == 1:
        return np.full(n, 1.0 / n, dtype=np.float64), 1

    ku = km[np.ix_(reps, reps)]
    # Add tiny diagonal stabilization for exact positive-definiteness
    ku_reg = ku + 1e-12 * np.eye(u, dtype=np.float64)
    lam_max = float(np.linalg.eigvalsh(ku_reg)[-1])
    step = 1.0 / max(lam_max, 1e-12)

    if float(entropy_reg) <= 0.0:
        # Fast accelerated projected gradient (FISTA with adaptive restart) on the simplex
        w = np.full(u, 1.0 / u, dtype=np.float64)
        y = w.copy()
        t_k = 1.0
        for _ in range(int(max_iter)):
            grad = ku_reg @ y
            w_next = _project_onto_simplex(y - step * grad)
            diff = w_next - w
            # Adaptive restart (O'Donoghue & Candes 2015) whenever momentum opposes gradient
            if float(np.dot(y - w_next, w_next - w)) > 0.0:
                t_k = 1.0
                y = w_next.copy()
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
                y = w_next + ((t_k - 1.0) / t_next) * diff
                t_k = t_next
            w = w_next
            # KKT duality gap on simplex: w^T K w - min_i (K w)_i
            kw = ku_reg @ w
            gap = float(np.dot(w, kw) - np.min(kw))
            if gap <= float(tol):
                break
        # Polish via SLSQP only on modest U when FISTA gap is still > 1e-7
        kw = ku_reg @ w
        if float(np.dot(w, kw) - np.min(kw)) > 1e-7 and u <= 64:
            res = minimize(
                lambda x: 0.5 * float(x @ (ku_reg @ x)),
                w,
                jac=lambda x: ku_reg @ x,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * u,
                constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones(u)},
                options={"ftol": 1e-14, "maxiter": 400},
            )
            if res.success and np.all(np.isfinite(res.x)):
                w_cand = np.maximum(res.x, 0.0)
                if float(np.sum(w_cand)) > 0.0:
                    w = w_cand / float(np.sum(w_cand))
    else:
        # Mirror descent (exponentiated gradient) for entropy-regularized kernel energy
        gamma = float(entropy_reg)
        w = np.full(u, 1.0 / u, dtype=np.float64)
        eta = 0.5 / max(lam_max + gamma, 1e-12)
        for _ in range(int(max_iter)):
            log_w = np.log(np.maximum(w, 1e-300))
            grad = ku_reg @ w + gamma * (log_w + 1.0)
            z = log_w - eta * grad
            z -= float(np.max(z))
            w_next = np.exp(z)
            w_next /= float(np.sum(w_next))
            if float(np.linalg.norm(w_next - w, ord=1)) < float(tol):
                w = w_next
                break
            w = w_next

    # Split each unique group's mass evenly across its exact duplicate members
    counts = np.bincount(group_of, minlength=u).astype(np.float64)
    w_full = w[group_of] / np.maximum(counts[group_of], 1.0)
    w_full = np.maximum(w_full, 0.0)
    w_full /= float(np.sum(w_full))
    return w_full, int(u)


def _compute_fps_skeleton_median_dist(d_mat: np.ndarray, max_points: int = 12) -> float:
    """Clone-invariant initial length-scale guess via greedy Farthest-Point Sampling."""
    n = d_mat.shape[0]
    if n <= 1:
        return 1.0
    d_max = float(np.max(d_mat))
    if d_max <= 1e-12:
        return 1.0

    # Start from the point with smallest median distance (spatial medoid, immune to 1 outlier)
    meds = np.median(d_mat, axis=1)
    chosen = [int(np.argmin(meds))]
    min_d = d_mat[chosen[0]].copy()
    k_cap = min(int(max_points), n)
    for _ in range(1, k_cap):
        nxt = int(np.argmax(min_d))
        if float(min_d[nxt]) <= 1e-4 * d_max:
            break
        chosen.append(nxt)
        min_d = np.minimum(min_d, d_mat[nxt])

    if len(chosen) <= 1:
        return d_max
    sub = d_mat[np.ix_(chosen, chosen)]
    iu = np.triu_indices(len(chosen), 1)
    vals = sub[iu]
    vals = vals[vals > 1e-12]
    return float(np.median(vals)) if vals.size > 0 else d_max


def _eval_kernel(d_mat: np.ndarray, length_scale: float, kernel: str = "gaussian") -> np.ndarray:
    """Evaluate SPD radial kernel on pairwise Fisher distance matrix."""
    ell = max(float(length_scale), 1e-12)
    r = d_mat / ell
    k = kernel.strip().lower()
    if k == "gaussian":
        km = np.exp(-0.5 * (r ** 2))
    elif k == "laplace":
        km = np.exp(-r)
    elif k == "matern32":
        s3 = math.sqrt(3.0) * r
        km = (1.0 + s3) * np.exp(-s3)
    elif k == "matern52":
        s5 = math.sqrt(5.0) * r
        km = (1.0 + s5 + (5.0 / 3.0) * (r ** 2)) * np.exp(-s5)
    else:
        raise ValueError(f"Unknown kernel {kernel!r}; expected gaussian|laplace|matern32|matern52")
    km = 0.5 * (km + km.T)
    np.fill_diagonal(km, 1.0)
    return km


def _compute_nested_median_scale(d_uniq: np.ndarray, w_uniq: np.ndarray) -> Tuple[np.ndarray, float]:
    """50%-breakdown spatial scale via nested weighted medians of Fisher distances.

    For each unique representative ``i``, computes its weighted median distance to
    all *other* representatives ``m_i = wmedian_{j != i}(D_ij; w_j)``, then takes
    the weighted median ``d_typ = wmedian_i(m_i; w_i)``.
    Immune to BOTH 200x cloning (evaluated on deduplicated representatives) AND
    wild 10x outliers (cannot suffer the pairwise-median runaway feedback loop!).
    """
    u = d_uniq.shape[0]
    if u <= 1:
        return np.zeros(u, dtype=np.float64), 1.0
    m_vec = np.zeros(u, dtype=np.float64)
    for i in range(u):
        mask = np.ones(u, dtype=bool)
        mask[i] = False
        m_vec[i] = _weighted_quantile_1d(d_uniq[i, mask], w_uniq[mask], 0.5)
    d_typ = _weighted_quantile_1d(m_vec, w_uniq, 0.5)
    if d_typ <= 1e-12:
        pos = d_uniq[d_uniq > 1e-12]
        d_typ = float(np.median(pos)) if pos.size > 0 else 1.0
    return m_vec, float(d_typ)


def _compute_radial_huber_factors_uniq(
    d_uniq: np.ndarray,
    w_uniq: np.ndarray,
    huber_c: float,
) -> np.ndarray:
    """50%-breakdown clone-invariant radial outlier damping on unique representatives.

    Uses each representative's weighted median distance to other representatives
    ``m_i = wmedian_{j != i}(D_ij; w_j)`` normalized by ``m_med = wmedian_i(m_i; w_i)``.
    Normal models (``m_i <= huber_c * m_med``) keep exact factor ``1.0``; wild outliers
    are smoothly damped as ``(thresh / m_i)^3`` so they neither pull the weighted mean
    nor quadratically blow up empirical covariance!
    """
    m_vec, m_med = _compute_nested_median_scale(d_uniq, w_uniq)
    if m_med <= 1e-12:
        return np.ones_like(w_uniq)
    thresh = float(huber_c) * m_med
    rho = np.where(m_vec > thresh, (thresh / np.maximum(m_vec, 1e-12)) ** 3, 1.0)
    return np.clip(rho, 1e-6, 1.0)


def compute_fisher_geometry_weights(
    alphas: Optional[Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]]] = None,
    *,
    method: str = DEFAULT_PRIOR_WEIGHTING,
    length_scale: Union[str, float] = "auto",
    scale_factor: float = DEFAULT_PRIOR_SCALE_FACTOR,
    kernel: str = DEFAULT_PRIOR_KERNEL,
    families: Optional[Sequence[str]] = None,
    channel_weights: Optional[Sequence[float]] = None,
    block_weights: Optional[Tuple[float, float]] = None,
    n_z: Optional[int] = None,
    channel_masks: Optional[Mapping[str, np.ndarray]] = None,
    entropy_reg: float = 0.0,
    huber_c: Optional[float] = None,
    external_chi2: Optional[Sequence[float]] = None,
    external_temp: float = 1.0,
    auto_scale_iters: int = 8,
    pairwise_dist: Optional[np.ndarray] = None,
) -> FisherGeometryWeights:
    """Compute Fisher-geometry independence weights (plus optional Huber / external screening).

    Parameters
    ----------
    alphas:
        ``[N, K]`` Fisher-whitened generator coordinates, or multi-channel stack/mapping
        ``{channel_name: [N, K_c]}`` for shared cross-channel ``ZMap`` models. May be
        omitted when ``pairwise_dist`` is supplied directly.
    method:
        - ``"simplex_kernel_energy"`` (default): exact duplication-invariant RKHS
          minimum-energy measure ``min_{w in Delta} w^T K w``.
        - ``"sanderson_knutti"``: classical inverse local density ``w_i ~ 1 / sum_j K_ij``.
        - ``"family_balanced"``: string-label equal weight per unique family (requires ``families``).
        - ``"uniform"``: equal ``1 / N`` weight per world (legacy baseline).
    length_scale:
        Either ``"auto"`` (self-consistent 50%-breakdown nested weighted median Fisher
        distance times ``scale_factor``) or a positive float in Fisher units.
    huber_c:
        Optional high-breakdown radial outlier cutoff in units of the nested median
        distance (e.g. ``2.0``). Bounds any single wild outlier's covariance contribution.
    external_chi2:
        Optional external benchmark misfit vector ``[N]`` (e.g. from ``eA`` / ``hA``
        validation) applied as ``exp(-0.5 * (chi2 - min(chi2)) / external_temp)``.
    pairwise_dist:
        Optional precomputed ``[N, N]`` symmetric non-negative pairwise distance matrix
        in the desired Fisher metric (e.g. sliced from a custom ``distance_alphas``
        prior). When supplied, bypasses ``compute_multichannel_fisher_distances(alphas)``
        so subset re-solves remain strictly metric-consistent.
    """
    if pairwise_dist is not None:
        d_in = np.asarray(pairwise_dist, dtype=np.float64)
        if d_in.ndim != 2 or d_in.shape[0] != d_in.shape[1]:
            raise ValueError(f"Expected square [N, N] pairwise_dist, got shape {d_in.shape}")
        if d_in.shape[0] == 0:
            raise ValueError("pairwise_dist must contain at least one generator")
        if not np.all(np.isfinite(d_in)):
            raise ValueError("pairwise_dist must contain only finite values")
        if float(np.min(d_in)) < -1e-12:
            raise ValueError(f"pairwise_dist must be non-negative, got min={float(np.min(d_in)):.3e}")
        if alphas is not None and isinstance(alphas, np.ndarray) and alphas.ndim == 2 and alphas.shape[0] != d_in.shape[0]:
            raise ValueError(
                f"alphas rows ({alphas.shape[0]}) must match pairwise_dist size ({d_in.shape[0]})"
            )
        d_mat = np.maximum(0.5 * (d_in + d_in.T), 0.0)
        np.fill_diagonal(d_mat, 0.0)
        resolved_cw = None
    else:
        if alphas is None:
            raise ValueError("Either alphas or pairwise_dist must be provided")
        d_mat, resolved_cw = compute_multichannel_fisher_distances(
            alphas,
            channel_weights=channel_weights,
            block_weights=block_weights,
            n_z=n_z,
            channel_masks=channel_masks,
        )
    n = d_mat.shape[0]
    m = method.strip().lower()
    if n == 0:
        raise ValueError("alphas must contain at least one generator")

    reps, group_of = _deduplicate_by_distance(d_mat, tol=1e-10)
    u = int(reps.size)
    counts = np.bincount(group_of, minlength=u).astype(np.float64)
    d_uniq = d_mat[np.ix_(reps, reps)]

    if n == 1 or u == 1:
        w_unif = np.full(n, 1.0 / n, dtype=np.float64)
        ones = np.ones(n, dtype=np.float64)
        return FisherGeometryWeights(
            weights=w_unif,
            raw_geom_weights=w_unif,
            huber_factors=ones,
            external_factors=ones,
            method=m,
            length_scale=1.0,
            n_eff_kish=1.0,
            pairwise_dist=d_mat,
            kernel_matrix=np.ones((n, n), dtype=np.float64),
            n_unique_clusters=1,
            channel_weights=resolved_cw,
        )

    def _resolve_weights_for_ell(ell_val: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        km_full = _eval_kernel(d_mat, ell_val, kernel=kernel)
        if m == "simplex_kernel_energy":
            km_u = _eval_kernel(d_uniq, ell_val, kernel=kernel)
            w_u, _ = solve_simplex_kernel_energy_weights(km_u, entropy_reg=entropy_reg, dup_tol=0.0)
            w_full = w_u[group_of] / np.maximum(counts[group_of], 1.0)
            w_full /= float(np.sum(w_full))
            return w_full, w_u, km_full
        if m == "sanderson_knutti":
            density = np.sum(km_full, axis=1)
            inv_d = 1.0 / np.maximum(density, 1e-12)
            w_full = inv_d / float(np.sum(inv_d))
            w_u = np.bincount(group_of, weights=w_full, minlength=u)
            return w_full, w_u, km_full
        if m == "family_balanced":
            if families is None or len(families) != n:
                raise ValueError("families of length N is required when method='family_balanced'")
            fams_str = [str(f) for f in families]
            uniq_f = sorted(set(fams_str))
            cnts_f = {f: sum(1 for x in fams_str if x == f) for f in uniq_f}
            w_full = np.array([1.0 / (len(uniq_f) * cnts_f[f]) for f in fams_str], dtype=np.float64)
            w_full /= float(np.sum(w_full))
            w_u = np.bincount(group_of, weights=w_full, minlength=u)
            return w_full, w_u, km_full
        if m == "uniform":
            w_full = np.full(n, 1.0 / n, dtype=np.float64)
            w_u = np.bincount(group_of, weights=w_full, minlength=u)
            return w_full, w_u, km_full
        raise ValueError(
            f"Unknown weighting method {method!r}; expected "
            "simplex_kernel_energy|sanderson_knutti|family_balanced|uniform"
        )

    if isinstance(length_scale, str):
        if length_scale.strip().lower() != "auto":
            raise ValueError(f"Unsupported length_scale {length_scale!r}; use 'auto' or positive float")
        sf = float(scale_factor)
        if sf <= 0.0:
            raise ValueError(f"scale_factor must be positive, got {scale_factor!r}")
        # Strictly clone-invariant & 50%-breakdown initialization on deduplicated representatives
        _, d_typ_init = _compute_nested_median_scale(d_uniq, np.full(u, 1.0 / u, dtype=np.float64))
        ell = max(sf * d_typ_init, 1e-6)
        w_geom, w_u, k_mat = _resolve_weights_for_ell(ell)
        if m in ("simplex_kernel_energy", "sanderson_knutti"):
            for _ in range(int(auto_scale_iters)):
                _, d_typ = _compute_nested_median_scale(d_uniq, w_u)
                ell_new = max(sf * d_typ, 1e-6)
                rel = abs(ell_new - ell) / max(ell, 1e-12)
                ell = ell_new
                w_geom, w_u, k_mat = _resolve_weights_for_ell(ell)
                if rel < 1e-10:
                    break
    else:
        ell = float(length_scale)
        if ell <= 0.0 or not math.isfinite(ell):
            raise ValueError(f"length_scale must be positive finite, got {length_scale!r}")
        w_geom, w_u, k_mat = _resolve_weights_for_ell(ell)

    # Optional 50%-breakdown radial outlier damping (computed on deduplicated representatives!)
    if huber_c is not None and float(huber_c) > 0.0 and u >= 3:
        huber_u = _compute_radial_huber_factors_uniq(d_uniq, w_u, float(huber_c))
        huber_fac = huber_u[group_of]
    else:
        huber_fac = np.ones(n, dtype=np.float64)

    # Optional external benchmark pre-screening (e.g., eA / hA validation chi2)
    if external_chi2 is not None:
        chi2_ext = np.asarray(external_chi2, dtype=np.float64).ravel()
        if chi2_ext.size != n:
            raise ValueError(f"external_chi2 length {chi2_ext.size} != {n}")
        t_ext = max(float(external_temp), 1e-6)
        delta_c2 = np.maximum(chi2_ext - float(np.min(chi2_ext)), 0.0)
        ext_fac = np.exp(-0.5 * delta_c2 / t_ext)
        ext_fac = np.clip(ext_fac, 1e-12, 1.0)
    else:
        ext_fac = np.ones(n, dtype=np.float64)

    w_final = w_geom * huber_fac * ext_fac
    s_final = float(np.sum(w_final))
    if s_final <= 0.0:
        w_final = w_geom.copy()
    else:
        w_final = w_final / s_final
    # Clone-invariant cluster Kish ESS (exact duplicate splits do not artificially inflate ESS!)
    w_final_u = np.bincount(group_of, weights=w_final, minlength=u)
    n_eff = float(1.0 / max(float(np.sum(w_final_u ** 2)), 1e-30))

    return FisherGeometryWeights(
        weights=w_final,
        raw_geom_weights=w_geom,
        huber_factors=huber_fac,
        external_factors=ext_fac,
        method=m,
        length_scale=float(ell),
        n_eff_kish=n_eff,
        pairwise_dist=d_mat,
        kernel_matrix=k_mat,
        n_unique_clusters=u,
        channel_weights=resolved_cw,
    )


def weighted_mean_and_cov(
    alphas: np.ndarray,
    weights: np.ndarray,
    *,
    reliability_debias: bool = True,
    group_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact weighted mean and unbiased reliability-weighted covariance.

    Uses the Kish reliability denominator ``1 - sum_u W_u^2`` over deduplicated
    groups (when ``group_ids`` is given, else over raw weights) so that:
      - Under equal weights ``w_i = 1/N`` on distinct points, it matches ``np.cov(..., ddof=1)``.
      - Under cloned ensembles, the Bessel denominator is strictly clone-invariant!
    """
    a = np.asarray(alphas, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if a.ndim != 2 or a.shape[0] != w.size:
        raise ValueError(f"Expected alphas [N, K] and weights [N], got {a.shape} and {w.shape}")
    s = float(np.sum(w))
    if s <= 0.0:
        raise ValueError("weights must have positive sum")
    w = w / s
    mu = w @ a
    xc = a - mu[None, :]
    if group_ids is not None:
        g = np.asarray(group_ids, dtype=np.int64).ravel()
        w_grp = np.bincount(g, weights=w, minlength=int(g.max()) + 1)
        sum_w2 = float(np.sum(w_grp ** 2))
        n_eff_cnt = int(w_grp.size)
    else:
        sum_w2 = float(np.sum(w ** 2))
        n_eff_cnt = a.shape[0]
    denom = max(1.0 - sum_w2, 1e-6) if (reliability_debias and n_eff_cnt > 1 and sum_w2 < 0.999) else 1.0
    cov = (xc.T * w[None, :]) @ xc / denom
    return mu, 0.5 * (cov + cov.T)


def build_structured_prior_cov(
    alphas: np.ndarray,
    *,
    n_z: Optional[int] = 16,
    dial_to_alpha_z: Optional[np.ndarray] = None,
    w_emp: float = DEFAULT_PRIOR_W_EMP,
    w_dial: float = DEFAULT_PRIOR_W_DIAL,
    w_iso: float = DEFAULT_PRIOR_W_ISO,
    weighting: str = DEFAULT_PRIOR_WEIGHTING,
    length_scale: Union[str, float] = "auto",
    scale_factor: float = DEFAULT_PRIOR_SCALE_FACTOR,
    kernel: str = DEFAULT_PRIOR_KERNEL,
    families: Optional[Sequence[str]] = None,
    distance_alphas: Optional[Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]]] = None,
    channel_weights: Optional[Sequence[float]] = None,
    channel_masks: Optional[Mapping[str, np.ndarray]] = None,
    entropy_reg: float = 0.0,
    huber_c: Optional[float] = None,
    external_chi2: Optional[Sequence[float]] = None,
    external_temp: float = 1.0,
    jitter: float = DEFAULT_PRIOR_JITTER,
) -> StructuredPriorResult:
    """Build full-rank ``Sigma_z`` or ``Sigma_80`` (arbitrary ``n_z, n_ck``) using Fisher geometry.

    Works seamlessly for:
      - Pure ``z'`` subspace priors (``n_z = K`` or ``n_z = None`` -> ``n_ck = 0``),
      - Standard 80-D ``(16 z' + 64 CK_perp)`` priors, and
      - Multi-target / multi-projectile shared-``ZMap`` models of any ``(n_z, n_ck)`` by
        passing multi-channel ``distance_alphas={channel: [N, K_c]}`` to compute channel-
        balanced Fisher geometry weights!
    """
    a = np.asarray(alphas, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1:
        raise ValueError(f"Expected 2-D [N, K] alphas, got {a.shape}")
    _, k_dim = a.shape
    nz = k_dim if (n_z is None or int(n_z) >= k_dim) else int(n_z)
    if nz <= 0:
        raise ValueError(f"n_z must be positive, got {n_z!r}")
    nck = k_dim - nz

    gw = compute_fisher_geometry_weights(
        a if distance_alphas is None else distance_alphas,
        method=weighting,
        length_scale=length_scale,
        scale_factor=scale_factor,
        kernel=kernel,
        families=families,
        channel_weights=channel_weights,
        n_z=nz,
        channel_masks=channel_masks,
        entropy_reg=entropy_reg,
        huber_c=huber_c,
        external_chi2=external_chi2,
        external_temp=external_temp,
    )

    _, group_of = _deduplicate_by_distance(gw.pairwise_dist, tol=1e-10)
    mu, c_emp = weighted_mean_and_cov(a, gw.weights, reliability_debias=True, group_ids=group_of)
    tr_z = float(np.trace(c_emp[:nz, :nz]))
    v_z = max(tr_z / float(nz), 1e-12)
    if nck > 0:
        tr_ck = float(np.trace(c_emp[nz:, nz:]))
        v_ck = max(tr_ck / float(nck), 1e-12)
        iso_diag = np.concatenate([np.full(nz, v_z), np.full(nck, v_ck)])
    else:
        v_ck = 0.0
        iso_diag = np.full(nz, v_z)
    d_iso = np.diag(iso_diag)

    # Dial block (trace-matched inside z' block; falls back gracefully to isotropic if absent)
    we, wd, wi = float(w_emp), float(w_dial), float(w_iso)
    c_dial_blk = np.zeros((k_dim, k_dim), dtype=np.float64)
    if dial_to_alpha_z is not None and wd > 0.0:
        dm = np.asarray(dial_to_alpha_z, dtype=np.float64)
        if dm.ndim != 2 or dm.shape[0] != nz:
            raise ValueError(f"dial_to_alpha_z must have shape ({nz}, n_dials), got {dm.shape}")
        cov_d = dm @ dm.T
        tr_d = float(np.trace(cov_d))
        if tr_d > 1e-15:
            cov_d = cov_d * (max(tr_z, nz * 1e-12) / tr_d)
        else:
            cov_d = v_z * np.eye(nz, dtype=np.float64)
        c_dial_blk[:nz, :nz] = 0.5 * (cov_d + cov_d.T)
        if nck > 0:
            c_dial_blk[nz:, nz:] = v_ck * np.eye(nck, dtype=np.float64)
    else:
        # No dial Jacobian supplied (e.g. non-GENIE or multi-target model): merge w_dial into w_iso
        c_dial_blk = d_iso.copy()
        wi = wi + wd
        wd = 0.0

    w_sum = we + wd + wi
    if w_sum <= 0.0:
        raise ValueError("Mixture weights (w_emp, w_dial, w_iso) must have positive sum")
    we, wd, wi = we / w_sum, wd / w_sum, wi / w_sum

    sigma = we * c_emp + wd * c_dial_blk + wi * d_iso + float(jitter) * np.eye(k_dim, dtype=np.float64)
    sigma = 0.5 * (sigma + sigma.T)

    return StructuredPriorResult(
        mu=mu,
        sigma_prior=sigma,
        c_emp=c_emp,
        c_dial_blk=c_dial_blk,
        d_iso=d_iso,
        geom_weights=gw,
        v_z=float(v_z),
        v_ck=float(v_ck),
        n_z=nz,
        n_ck=nck,
        w_emp=we,
        w_dial=wd,
        w_iso=wi,
        metadata={
            "weighting": gw.method,
            "length_scale": gw.length_scale,
            "n_eff_kish": gw.n_eff_kish,
            "huber_c": huber_c,
            "kernel": str(kernel),
            "scale_factor": float(scale_factor),
            "entropy_reg": float(entropy_reg),
        },
    )


def _kernel_diversity_ess(w_vec: np.ndarray, k_mat: Optional[np.ndarray] = None, group_ids: Optional[np.ndarray] = None) -> float:
    """Compute similarity-sensitive effective number of distinct models ``1 / (w^T K w)``.

    Reduces to classical Kish ESS ``1 / sum w_i^2`` when ``K = I``, is strictly exact-clone
    invariant, AND treats a dense noisy cloud of 200 near-duplicate tunes as ~1 effective
    cluster rather than 200 independent models (Leinster-Cobbold order-2 diversity).
    """
    w = np.asarray(w_vec, dtype=np.float64).ravel()
    s = float(np.sum(w))
    if s <= 0.0:
        return 1.0
    w = w / s
    if k_mat is not None:
        quad = float(w @ (k_mat @ w))
        return float(1.0 / max(quad, 1e-30))
    if group_ids is not None:
        g = np.asarray(group_ids, dtype=np.int64).ravel()
        wg = np.bincount(g, weights=w, minlength=int(g.max()) + 1)
        return float(1.0 / max(float(np.sum(wg ** 2)), 1e-30))
    return float(1.0 / max(float(np.sum(w ** 2)), 1e-30))


def _solve_tempering_for_min_ess(
    prior_w: np.ndarray,
    misfit: np.ndarray,
    *,
    min_ess: float,
    min_temp: float = 1.0,
    group_ids: Optional[np.ndarray] = None,
    k_mat: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Find smallest temperature ``tau >= min_temp`` so diversity ``ESS(pi(tau)) >= min_ess_eff``.

    When ``k_mat`` (the Fisher kernel matrix ``K``) is supplied, uses similarity-sensitive
    kernel diversity ``N_eff_K(pi) = 1 / (pi^T K pi)`` so a dense 200-tune noisy cloud cannot
    satisfy ``min_ess`` by itself without recruiting genuinely distinct physical models!
    """
    pw = np.asarray(prior_w, dtype=np.float64).ravel()
    pw = np.maximum(pw, 0.0)
    pw /= max(float(np.sum(pw)), 1e-30)
    q = np.asarray(misfit, dtype=np.float64).ravel()
    dq = np.maximum(q - float(np.min(q)), 0.0)

    def _ess(w_vec: np.ndarray) -> float:
        return _kernel_diversity_ess(w_vec, k_mat=k_mat, group_ids=group_ids)

    ess_prior = _ess(pw)
    target_ess = min(float(min_ess), 0.995 * ess_prior)

    def _post(tau: float) -> Tuple[np.ndarray, float]:
        log_w = np.log(np.maximum(pw, 1e-300)) - 0.5 * dq / max(float(tau), 1e-12)
        log_w -= float(np.max(log_w))
        pi = np.exp(log_w)
        s = float(np.sum(pi))
        pi = pi / s if s > 0.0 else pw.copy()
        return pi, _ess(pi)

    t0 = max(float(min_temp), 1e-6)
    pi0, ess0 = _post(t0)
    if target_ess <= 1.0 or ess0 >= target_ess:
        return pi0, t0

    # Bracket and bisect in log-temperature (monotone increasing toward SKE maximum N_eff_K(pw))
    lo = t0
    hi = t0
    for _ in range(48):
        hi *= 2.0
        _, ess_hi = _post(hi)
        if ess_hi >= target_ess:
            break
    for _ in range(48):
        mid = math.sqrt(lo * hi)
        _, ess_mid = _post(mid)
        if ess_mid < target_ess:
            lo = mid
        else:
            hi = mid
    pi_hi, _ = _post(hi)
    return pi_hi, float(hi)


def _group_weighted_alpha_scale(a_sub: np.ndarray, d_sub: np.ndarray, w_sub: np.ndarray) -> float:
    """50%-breakdown nested weighted median distance in ``a``-space using ``d_sub`` groups/weights.

    Keeps the robust local-covariance trace cap dimensionally consistent with
    ``sigma_local_unit`` (which lives in ``a``-space) even when the Fisher geometry
    metric ``d_sub`` comes from a rescaled, anisotropically transformed, or
    lower-dimensional ``distance_alphas`` embedding, while staying strictly
    clone-invariant and identical to ``d_typ`` when ``distance_alphas is None``.
    """
    reps_s, grp_s = _deduplicate_by_distance(d_sub, tol=1e-10)
    u_s = int(reps_s.size)
    if u_s <= 1:
        return 1.0
    w_pos = np.maximum(np.asarray(w_sub, dtype=np.float64).ravel(), 0.0)
    w_u = np.bincount(grp_s, weights=w_pos, minlength=u_s)
    sw_u = float(np.sum(w_u))
    if sw_u <= 0.0:
        w_u = np.full(u_s, 1.0 / u_s, dtype=np.float64)
    else:
        w_u = w_u / sw_u
    a_u = np.zeros((u_s, a_sub.shape[1]), dtype=np.float64)
    for g in range(u_s):
        mask_g = grp_s == g
        wg = w_pos[mask_g]
        swg = float(np.sum(wg))
        if swg > 0.0:
            a_u[g] = (wg @ a_sub[mask_g]) / swg
        else:
            a_u[g] = np.mean(a_sub[mask_g], axis=0)
    d_a_u, _ = compute_multichannel_fisher_distances(a_u)
    _, d_typ_a = _compute_nested_median_scale(d_a_u, w_u)
    return float(d_typ_a)


def _solve_local_prior_from_sufficient_stats(
    a: np.ndarray,
    prior: StructuredPriorResult,
    i_minus: np.ndarray,
    *,
    dof: float,
    mode: str,
    h_fisher: Optional[np.ndarray] = None,
    u_mat: Optional[np.ndarray] = None,
    q_raw: Optional[np.ndarray] = None,
    q_wphys_raw: Optional[np.ndarray] = None,
    local_cov_scale: float = 1.0,
    min_ess: float = DEFAULT_LOCAL_MIN_ESS,
    min_temp: float = 1.0,
    auto_ood_temper: bool = True,
    robust_local_cap: bool = True,
    veto_delta_q: Optional[float] = DEFAULT_LOCAL_VETO_DELTA_Q,
    use_kernel_ess: bool = True,
) -> Tuple[LocalPriorPosteriorResult, np.ndarray]:
    """Shared O(K^3) core for single- and multi-experiment local/data-weighted T1 priors."""
    n, k_dim = a.shape
    pw = prior.geom_weights.weights.copy()
    k_mat_full = prior.geom_weights.kernel_matrix
    d_mat_full = np.asarray(prior.geom_weights.pairwise_dist, dtype=np.float64)
    if d_mat_full.shape != (n, n):
        raise ValueError(f"prior.geom_weights.pairwise_dist shape {d_mat_full.shape} != ({n}, {n})")
    prior_kernel = str(prior.metadata.get("kernel", DEFAULT_PRIOR_KERNEL))
    prior_scale_factor = float(prior.metadata.get("scale_factor", DEFAULT_PRIOR_SCALE_FACTOR))
    prior_entropy_reg = float(prior.metadata.get("entropy_reg", 0.0))
    subset_method = (
        prior.geom_weights.method
        if prior.geom_weights.method != "family_balanced"
        else DEFAULT_PRIOR_WEIGHTING
    )
    reps_u, group_of = _deduplicate_by_distance(d_mat_full, tol=1e-10)
    ess_prior = _kernel_diversity_ess(pw, k_mat=k_mat_full if use_kernel_ess else None, group_ids=group_of)

    w_loc_sum = max(prior.w_dial + prior.w_iso, 1e-12)
    sigma_local_unit = (prior.w_dial * prior.c_dial_blk + prior.w_iso * prior.d_iso) / w_loc_sum
    dof_eff = max(float(dof), 1.0)
    md = mode.strip().lower()

    if md == "global":
        sigma_t1 = i_minus @ prior.sigma_prior @ i_minus.T
        sigma_t1 = 0.5 * (sigma_t1 + sigma_t1.T)
        return (
            LocalPriorPosteriorResult(
                mode="global",
                prior_weights=pw,
                posterior_weights=pw,
                n_eff_prior=ess_prior,
                n_eff_post=ess_prior,
                temperature=math.inf,
                sigma_alpha_t1=sigma_t1,
                sigma_prior_eff=prior.sigma_prior.copy(),
                mu_alpha_post=prior.mu.copy(),
                component_misfit=np.zeros(n, dtype=np.float64),
                within_trace_share=float(w_loc_sum),
                between_trace_share=float(prior.w_emp),
                vetoed_mask=np.zeros(n, dtype=bool),
            ),
            sigma_local_unit,
        )

    def _eval_bma_misfit(sig_loc_u: np.ndarray, h_f: np.ndarray, u_m: np.ndarray, q_r: np.ndarray) -> np.ndarray:
        sig_loc = float(local_cov_scale) * sig_loc_u + 1e-6 * np.eye(k_dim, dtype=np.float64)
        sig_loc = 0.5 * (sig_loc + sig_loc.T)
        l_sig = np.linalg.cholesky(sig_loc)
        m_inner = np.eye(k_dim, dtype=np.float64) + l_sig.T @ h_f @ l_sig
        m_inner = 0.5 * (m_inner + m_inner.T)
        c_fac = sla.cho_factor(m_inner, lower=True, check_finite=False)
        w_mat = u_m @ l_sig
        z_mat = sla.cho_solve(c_fac, w_mat.T, check_finite=False).T
        q_corr = np.einsum("ij,ij->i", w_mat, z_mat)
        return np.maximum(q_r - q_corr, 0.0)

    def _find_q_ref_by_diversity(q_vals: np.ndarray) -> float:
        """Misfit of the best-fitting prefix spanning target diversity."""
        grp_q_vals = np.array([float(np.min(q_vals[group_of == g])) for g in range(reps_u.size)])
        order_g = np.argsort(grp_q_vals)
        target_div = min(float(min_ess), 0.90 * ess_prior) if use_kernel_ess else min(float(reps_u.size), max(2.0, float(min_ess)))
        sel_mask = np.zeros(n, dtype=bool)
        q_ref_val = float(np.min(q_vals))
        n_g = int(order_g.size)
        for pos, g in enumerate(order_g):
            sel_mask |= (group_of == int(g))
            q_ref_val = float(np.max(q_vals[sel_mask]))
            idx_s = np.where(sel_mask)[0]
            if not use_kernel_ess:
                div_s = float(np.unique(group_of[idx_s]).size)
            else:
                ws = pw[idx_s]
                if float(np.sum(ws)) <= 1e-15:
                    ws = np.ones(idx_s.size, dtype=np.float64)
                div_s = _kernel_diversity_ess(ws, k_mat=k_mat_full[np.ix_(idx_s, idx_s)])
                next_q = float(grp_q_vals[order_g[pos + 1]]) if (pos + 1 < n_g) else q_ref_val
                if (
                    div_s < target_div
                    and (pos + 1 < n_g)
                    and next_q > 2.0 * max(q_ref_val, 1e-6)
                    and int(np.unique(group_of[idx_s]).size) >= 3
                ):
                    d_sub = d_mat_full[np.ix_(idx_s, idx_s)]
                    d_diam = float(np.max(d_sub))
                    d_rest = float(prior.geom_weights.length_scale) / max(prior_scale_factor, 1e-6)
                    if d_diam >= 0.25 * max(d_rest, 1e-12):
                        gw_s = compute_fisher_geometry_weights(
                            pairwise_dist=d_sub,
                            method=DEFAULT_PRIOR_WEIGHTING,
                            length_scale="auto",
                            scale_factor=prior_scale_factor,
                            kernel=prior_kernel,
                            entropy_reg=prior_entropy_reg,
                            huber_c=None,
                        )
                        div_clean = _kernel_diversity_ess(gw_s.weights, k_mat=gw_s.kernel_matrix)
                        div_s = max(div_s, div_clean)
            if div_s >= target_div:
                break
        return q_ref_val

    if md == "bma_mog_k200":
        if h_fisher is None or u_mat is None or q_raw is None:
            raise ValueError("h_fisher, u_mat, and q_raw are required for mode='bma_mog_k200'")
        # Pass-0 pre-cap using the 50%-breakdown nested median d_typ so a single massive 1-D
        # outlier cannot self-inflate sigma_local_unit and hide itself in Pass 0!
        # (Clean banks have tr(sigma_local_unit) ~ 0.50 * d_typ^2 < 0.75 * d_typ^2 -> untouched.)
        if robust_local_cap and reps_u.size >= 3 and prior.metadata.get("huber_c") is None:
            d_typ_full = _group_weighted_alpha_scale(a, d_mat_full, pw)
            tr_pre_cap = max(0.75 * (d_typ_full ** 2), 1e-8)
            tr_loc0 = float(np.trace(sigma_local_unit))
            if tr_loc0 > tr_pre_cap:
                sigma_local_unit = sigma_local_unit * (tr_pre_cap / tr_loc0)
        misfit = _eval_bma_misfit(sigma_local_unit, h_fisher, u_mat, q_raw)
        if robust_local_cap and reps_u.size >= 3 and prior.metadata.get("huber_c") is None:
            q_ref0 = _find_q_ref_by_diversity(misfit)
            keep0 = misfit <= max(5.0 * max(q_ref0, 1e-6), float(np.min(misfit)) + 1e-6)
            if not np.all(keep0) and int(np.unique(group_of[keep0]).size) >= 2:
                idx_k0 = np.where(keep0)[0]
                d_k0 = d_mat_full[np.ix_(idx_k0, idx_k0)]
                gw_k0 = compute_fisher_geometry_weights(
                    pairwise_dist=d_k0,
                    method=DEFAULT_PRIOR_WEIGHTING,
                    length_scale="auto",
                    scale_factor=prior_scale_factor,
                    kernel=prior_kernel,
                    entropy_reg=prior_entropy_reg,
                    huber_c=None,
                )
                d_typ_k0 = _group_weighted_alpha_scale(a[idx_k0], d_k0, gw_k0.weights)
                tr_rob_cap = max(0.75 * (d_typ_k0 ** 2), 1e-8)
                tr_loc = float(np.trace(sigma_local_unit))
                if tr_loc > tr_rob_cap:
                    sigma_local_unit = sigma_local_unit * (tr_rob_cap / tr_loc)
                    misfit = _eval_bma_misfit(sigma_local_unit, h_fisher, u_mat, q_raw)
        q_red = misfit / dof_eff
        q_veto_stat = q_red
        q_veto_scale = max(1.0, float(np.min(q_veto_stat)))
    elif md == "exact_chi2_k200":
        if q_raw is None:
            raise ValueError("q_raw exact experimental chi2 is required for mode='exact_chi2_k200'")
        misfit = np.maximum(np.asarray(q_raw, dtype=np.float64), 0.0)
        q_red = misfit / dof_eff
        q_veto_stat = q_red
        q_veto_scale = max(1.0, float(np.min(q_veto_stat)))
    elif md == "wphys_local_k200":
        if q_wphys_raw is None:
            raise ValueError("w_phys pure-shape metric is required for mode='wphys_local_k200'")
        misfit = np.maximum(np.asarray(q_wphys_raw, dtype=np.float64) / dof_eff, 0.0)
        q_red = misfit
        q_veto_stat = misfit
        q_veto_scale = max(1.0, float(np.min(q_veto_stat)))
    else:
        raise ValueError(f"Unknown local prior mode {mode!r}; expected bma_mog_k200|exact_chi2_k200|wphys_local_k200|global")

    # Pre-tempering gross-outlier veto + clean geometry re-solve on admissible models
    adm_mask = np.ones(n, dtype=bool)
    if veto_delta_q is not None and float(veto_delta_q) > 0.0 and reps_u.size >= 3:
        qv_min = float(np.min(q_veto_stat))
        delta_q = (q_veto_stat - qv_min) / q_veto_scale
        q_ref_v = _find_q_ref_by_diversity(q_veto_stat)
        cand_mask = (delta_q <= float(veto_delta_q)) & (
            q_veto_stat <= max(6.0 * max(q_ref_v, 1e-6), qv_min + float(veto_delta_q) * q_veto_scale)
        )

        def _clean_subset_div(mask_b: np.ndarray) -> float:
            idx_b = np.where(mask_b)[0]
            if idx_b.size <= 1:
                return float(idx_b.size)
            d_sub = d_mat_full[np.ix_(idx_b, idx_b)]
            reps_s, _ = _deduplicate_by_distance(d_sub, tol=1e-10)
            if reps_s.size <= 1:
                return 1.0
            if not use_kernel_ess:
                return float(reps_s.size)
            gw_s = compute_fisher_geometry_weights(
                pairwise_dist=d_sub,
                method=subset_method,
                length_scale="auto",
                scale_factor=prior_scale_factor,
                kernel=prior_kernel,
                entropy_reg=prior_entropy_reg,
                huber_c=None,
            )
            ell_ref = float(gw_s.length_scale)
            if float(np.max(d_sub)) < 0.5 * float(prior.geom_weights.length_scale) and float(np.median(d_mat_full)) > 2.0 * float(np.max(d_sub)):
                ell_ref = float(prior.geom_weights.length_scale)
            k_ref = _eval_kernel(d_sub, ell_ref, kernel=prior_kernel)
            return _kernel_diversity_ess(gw_s.weights, k_mat=k_ref)

        adm_mask = cand_mask.copy()
        min_adm_div = min(2.0, float(min_ess), 0.90 * ess_prior)
        if _clean_subset_div(adm_mask) < min_adm_div:
            grp_q = np.array([float(np.min(q_red[group_of == g])) for g in range(reps_u.size)])
            for g in np.argsort(grp_q):
                if _clean_subset_div(adm_mask) >= min_adm_div:
                    break
                adm_mask |= (group_of == int(g))

    if np.all(adm_mask):
        pw_adm = pw
        k_adm = k_mat_full
        grp_adm = group_of
        q_adm = misfit
        q_red_adm = q_red
        adm_idx = np.arange(n)
    else:
        adm_idx = np.where(adm_mask)[0]
        d_adm = d_mat_full[np.ix_(adm_idx, adm_idx)]
        gw_adm = compute_fisher_geometry_weights(
            pairwise_dist=d_adm,
            method=subset_method,
            length_scale="auto",
            scale_factor=prior_scale_factor,
            kernel=prior_kernel,
            entropy_reg=prior_entropy_reg,
            huber_c=None,
        )
        pw_adm = gw_adm.weights
        k_adm = gw_adm.kernel_matrix
        _, grp_adm = _deduplicate_by_distance(gw_adm.pairwise_dist, tol=1e-10)
        q_adm = misfit[adm_idx]
        q_red_adm = q_red[adm_idx]

    t_floor = float(min_temp)
    if auto_ood_temper:
        t_floor = max(t_floor, float(np.min(q_red_adm)))

    pi_adm, tau = _solve_tempering_for_min_ess(
        pw_adm,
        q_adm,
        min_ess=min_ess,
        min_temp=t_floor,
        group_ids=grp_adm,
        k_mat=k_adm if use_kernel_ess else None,
    )
    pi = np.zeros(n, dtype=np.float64)
    pi[adm_idx] = pi_adm
    ess_post = _kernel_diversity_ess(pi_adm, k_mat=k_adm if use_kernel_ess else None, group_ids=grp_adm)

    mu_post, c_emp_post = weighted_mean_and_cov(a, pi, reliability_debias=True, group_ids=group_of)
    nz = prior.n_z
    nck = prior.n_ck
    tr_z_p = float(np.trace(c_emp_post[:nz, :nz]))
    v_z_p = max(tr_z_p / float(nz), 1e-12)
    if nck > 0:
        tr_ck_p = float(np.trace(c_emp_post[nz:, nz:]))
        v_ck_p = max(tr_ck_p / float(nck), 1e-12)
        d_iso_p = np.diag(np.concatenate([np.full(nz, v_z_p), np.full(nck, v_ck_p)]))
    else:
        v_ck_p = 0.0
        d_iso_p = np.diag(np.full(nz, v_z_p))

    c_dial_p = prior.c_dial_blk.copy()
    tr_dz0 = float(np.trace(c_dial_p[:nz, :nz]))
    if tr_dz0 > 1e-15:
        c_dial_p[:nz, :nz] *= max(tr_z_p, nz * 1e-12) / tr_dz0
    if nck > 0:
        c_dial_p[nz:, nz:] = v_ck_p * np.eye(nck, dtype=np.float64)

    sigma_within = prior.w_dial * c_dial_p + prior.w_iso * d_iso_p
    sigma_between = prior.w_emp * c_emp_post
    sigma_prior_eff = sigma_between + sigma_within + 1e-6 * np.eye(k_dim, dtype=np.float64)
    sigma_prior_eff = 0.5 * (sigma_prior_eff + sigma_prior_eff.T)

    sigma_t1 = i_minus @ sigma_prior_eff @ i_minus.T
    sigma_t1 = 0.5 * (sigma_t1 + sigma_t1.T)
    tr_tot = max(float(np.trace(sigma_prior_eff)), 1e-30)

    res_obj = LocalPriorPosteriorResult(
        mode=md,
        prior_weights=pw,
        posterior_weights=pi,
        n_eff_prior=ess_prior,
        n_eff_post=ess_post,
        temperature=float(tau),
        sigma_alpha_t1=sigma_t1,
        sigma_prior_eff=sigma_prior_eff,
        mu_alpha_post=mu_post,
        component_misfit=misfit,
        within_trace_share=float(np.trace(sigma_within) / tr_tot),
        between_trace_share=float(np.trace(sigma_between) / tr_tot),
        vetoed_mask=(~adm_mask),
    )
    return res_obj, sigma_local_unit


def compute_local_data_weighted_t1_cov(
    alphas_heldin: np.ndarray,
    prior: StructuredPriorResult,
    k_est: np.ndarray,
    j_vis: np.ndarray,
    *,
    delta_f_obs: np.ndarray,
    m_wood: Optional[np.ndarray] = None,
    w_phys: Optional[np.ndarray] = None,
    f_heldin_delta: Optional[np.ndarray] = None,
    mode: str = "bma_mog_k200",
    local_cov_scale: float = 1.0,
    min_ess: float = DEFAULT_LOCAL_MIN_ESS,
    min_temp: float = 1.0,
    auto_ood_temper: bool = True,
    n_obs_dof: Optional[float] = None,
    robust_local_cap: bool = True,
    veto_delta_q: Optional[float] = DEFAULT_LOCAL_VETO_DELTA_Q,
    use_kernel_ess: bool = True,
) -> LocalPriorPosteriorResult:
    """Compute local / data-weighted conditional Term-1 covariance around ``F_obs``.

    Two clean, non-collapsing modes compatible with our exact Gauss-Markov orthogonal
    estimator ``K_est`` (zero double-counting of ``C_wood``!):

      1. ``mode="bma_mog_k200"`` (**Exact Woodbury Marginal-Likelihood BMA**):
         Models the prior as a Fisher-geometry mixture of local Gaussians
         ``sum_i w_i^geom N(alpha_i, Sigma_local)`` and evaluates each component's
         exact marginal-likelihood misfit ``Q_i = r_i^T (J Sigma_local J^T + C_wood)^{-1} r_i``
         in ``O(K^3)`` via Woodbury.
      2. ``mode="wphys_local_k200"`` (**Exposure- & ``C_syst``-Invariant Physical Local Weighting**):
         Scores each generator on the frozen ``N_ref = 10,000`` pure-shape metric ``W_phys``.

    Hardening upgrades (2026-11-30):
      - **Pre-tempering gross-outlier veto (``veto_delta_q``):** Generators with excess
        active-dof misfit exceeding ``veto_delta_q`` (default ``6.0``) are vetoed BEFORE
        solving the ``min_ess`` tempering bisection, and Fisher-geometry weights/kernel
        are re-solved cleanly on the admissible subset. Prevents even multiple
        simultaneous 5x terrible generators (27% bank contamination!) from hijacking
        ``ell`` or being resurrected by ``min_ess``.
      - **Similarity-sensitive kernel diversity ESS (``use_kernel_ess=True``):** Measures
        ``N_eff_K(pi) = 1 / (pi^T K pi)`` so a dense 200-tune noisy cloud cannot satisfy
        ``min_ess`` by itself without recruiting genuinely distinct physical families!
    """
    a = np.asarray(alphas_heldin, dtype=np.float64)
    n, k_dim = a.shape
    jv = np.asarray(j_vis, dtype=np.float64)
    ke = np.asarray(k_est, dtype=np.float64)
    df = np.asarray(delta_f_obs, dtype=np.float64).ravel()
    m_dim = df.size
    if jv.shape != (m_dim, k_dim) or ke.shape != (k_dim, m_dim):
        raise ValueError(f"Shape mismatch: j_vis={jv.shape}, k_est={ke.shape}, delta_f={df.shape}, K={k_dim}")

    i_minus = np.eye(k_dim, dtype=np.float64) - ke @ jv
    f_pred = (a @ jv.T) if f_heldin_delta is None else np.asarray(f_heldin_delta, dtype=np.float64)
    if f_pred.shape != (n, m_dim):
        raise ValueError(f"f_heldin_delta must have shape ({n}, {m_dim}), got {f_pred.shape}")
    res = df[None, :] - f_pred  # [N, M]
    dof = float(n_obs_dof) if (n_obs_dof is not None and float(n_obs_dof) > 0.0) else float(m_dim)
    md = mode.strip().lower()

    h_fisher = u_mat = q_raw = q_wphys_raw = None
    if md in ("bma_mog_k200", "exact_chi2_k200"):
        if m_wood is None:
            raise ValueError(f"m_wood precision matrix is required for mode={md!r}")
        mw = np.asarray(m_wood, dtype=np.float64)
        mr = res @ mw
        q_raw = np.einsum("ij,ij->i", res, mr)
        if md == "bma_mog_k200":
            mj = mw @ jv
            h_fisher = 0.5 * (jv.T @ mj + (jv.T @ mj).T)
            u_mat = res @ mj
    elif md == "wphys_local_k200":
        if w_phys is None:
            raise ValueError("w_phys pure-shape metric is required for mode='wphys_local_k200'")
        wp = np.asarray(w_phys, dtype=np.float64)
        q_wphys_raw = np.einsum("ij,jk,ik->i", res, wp, res)

    res_obj, _ = _solve_local_prior_from_sufficient_stats(
        a,
        prior,
        i_minus,
        dof=dof,
        mode=md,
        h_fisher=h_fisher,
        u_mat=u_mat,
        q_raw=q_raw,
        q_wphys_raw=q_wphys_raw,
        local_cov_scale=local_cov_scale,
        min_ess=min_ess,
        min_temp=min_temp,
        auto_ood_temper=auto_ood_temper,
        robust_local_cap=robust_local_cap,
        veto_delta_q=veto_delta_q,
        use_kernel_ess=use_kernel_ess,
    )
    return res_obj


def compute_multi_experiment_local_t1_cov(
    alphas_heldin: np.ndarray,
    prior: StructuredPriorResult,
    experiments: Sequence[ExperimentTerm1Spec],
    *,
    mode: str = "bma_mog_k200",
    kl_lambda: float = 200.0,
    i_minus_kj: Optional[np.ndarray] = None,
    joint_m_wood: Optional[np.ndarray] = None,
    local_cov_scale: float = 1.0,
    min_ess: float = DEFAULT_LOCAL_MIN_ESS,
    min_temp: float = 1.0,
    auto_ood_temper: bool = True,
    robust_local_cap: bool = True,
    veto_delta_q: Optional[float] = DEFAULT_LOCAL_VETO_DELTA_Q,
    use_kernel_ess: bool = True,
) -> MultiExperimentLocalPriorResult:
    """Exact multi-experiment / multi-channel local T1 prior in shared K-D physics space.

    Combines ``E >= 1`` experiments either independently (``joint_m_wood=None``, WITHOUT
    forming any dense ``(sum M_e) x (sum M_e)`` block matrix) OR with exact cross-experiment
    shared-flux coupling (when ``joint_m_wood`` of shape ``(sum M_e, sum M_e)`` is supplied):

      - Joint nuisance-profiled Fisher: ``H_tot = sum_e w_e J_e^T M_e J_e`` (or ``J_all^T M_joint J_all``).
      - Joint score & raw misfit: ``U_tot = sum_e w_e r_e M_e J_e``, ``q_raw = sum_e w_e r_e^T M_e r_e``
        (or exact coupled quadratic forms under ``joint_m_wood``).
      - Exact joint Woodbury marginal likelihood evaluates in ``O(K^3)`` identically to
        concatenating all experiments into one giant system!
      - Joint null-space projector: ``I - K_joint J_tot = kl_lambda * (H_tot + kl_lambda I)^{-1}``
        (or caller-supplied ``i_minus_kj``).
      - Also returns ``per_experiment_misfit[name]`` so analysts can inspect which
        experiment (e.g. eA/hA, MicroBooNE 2609/2402, T2K, MINERvA) disqualified which models.
    """
    if not experiments:
        raise ValueError("experiments must be a non-empty sequence of ExperimentTerm1Spec")
    a = np.asarray(alphas_heldin, dtype=np.float64)
    n, k_dim = a.shape
    md = mode.strip().lower()

    h_tot = np.zeros((k_dim, k_dim), dtype=np.float64)
    u_tot = np.zeros((n, k_dim), dtype=np.float64)
    q_raw_tot = np.zeros(n, dtype=np.float64)
    q_wphys_tot = np.zeros(n, dtype=np.float64)
    total_dof = 0.0
    exp_names: List[str] = []
    per_exp_cache: List[Tuple[str, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float]] = []
    j_parts: List[np.ndarray] = []
    res_parts: List[np.ndarray] = []
    w_sqrt_parts: List[np.ndarray] = []

    for exp in experiments:
        w_e = float(exp.weight)
        if w_e <= 0.0 or not math.isfinite(w_e):
            raise ValueError(f"Experiment {exp.name!r} weight must be finite and positive, got {exp.weight}")
        jv_e = np.asarray(exp.j_vis, dtype=np.float64)
        df_e = np.asarray(exp.delta_f_obs, dtype=np.float64).ravel()
        m_e = df_e.size
        if jv_e.shape != (m_e, k_dim):
            raise ValueError(f"Experiment {exp.name!r}: j_vis shape {jv_e.shape} != ({m_e}, {k_dim})")
        f_pred_e = (a @ jv_e.T) if exp.f_heldin_delta is None else np.asarray(exp.f_heldin_delta, dtype=np.float64)
        if f_pred_e.shape != (n, m_e):
            raise ValueError(f"Experiment {exp.name!r}: f_heldin_delta shape {f_pred_e.shape} != ({n}, {m_e})")
        res_e = df_e[None, :] - f_pred_e
        dof_e = float(exp.dof) if (exp.dof is not None and float(exp.dof) > 0.0) else float(m_e)
        total_dof += dof_e
        exp_names.append(str(exp.name))
        if joint_m_wood is not None:
            j_parts.append(jv_e)
            res_parts.append(res_e)
            w_sqrt_parts.append(np.full(m_e, math.sqrt(w_e), dtype=np.float64))

        h_e = u_e = qr_e = qw_e = None
        if exp.m_wood is not None:
            mw_e = w_e * np.asarray(exp.m_wood, dtype=np.float64)
            mj_e = mw_e @ jv_e
            h_e = 0.5 * (jv_e.T @ mj_e + (jv_e.T @ mj_e).T)
            if joint_m_wood is None:
                h_tot += h_e
            if md in ("bma_mog_k200", "exact_chi2_k200"):
                mr_e = res_e @ mw_e
                qr_e = np.einsum("ij,ij->i", res_e, mr_e)
                if joint_m_wood is None:
                    q_raw_tot += qr_e
                if md == "bma_mog_k200":
                    u_e = res_e @ mj_e
                    if joint_m_wood is None:
                        u_tot += u_e
        elif joint_m_wood is None and md in ("bma_mog_k200", "exact_chi2_k200"):
            raise ValueError(f"Experiment {exp.name!r} requires m_wood for mode={md!r}")

        if md == "wphys_local_k200":
            if exp.w_phys is None:
                raise ValueError(f"Experiment {exp.name!r} requires w_phys for mode='wphys_local_k200'")
            wp_e = w_e * np.asarray(exp.w_phys, dtype=np.float64)
            qw_e = np.maximum(np.einsum("ij,jk,ik->i", res_e, wp_e, res_e), 0.0)
            q_wphys_tot += qw_e
            if exp.m_wood is None and joint_m_wood is None:
                h_e_fb = 0.5 * (jv_e.T @ (wp_e @ jv_e) + (jv_e.T @ (wp_e @ jv_e)).T)
                h_tot += h_e_fb

        per_exp_cache.append((str(exp.name), h_e, u_e, qr_e, qw_e, dof_e))

    if joint_m_wood is not None:
        j_all = np.vstack(j_parts)
        res_all = np.hstack(res_parts)
        m_tot_all = int(j_all.shape[0])
        jm_arr = np.asarray(joint_m_wood, dtype=np.float64)
        if jm_arr.shape != (m_tot_all, m_tot_all):
            raise ValueError(
                f"joint_m_wood shape {jm_arr.shape} != expected ({m_tot_all}, {m_tot_all})"
            )
        jm_arr = 0.5 * (jm_arr + jm_arr.T)
        ws = np.concatenate(w_sqrt_parts)
        if not np.allclose(ws, 1.0):
            jm_eff = (ws[:, None] * jm_arr) * ws[None, :]
        else:
            jm_eff = jm_arr
        mj_all = jm_eff @ j_all
        h_tot = 0.5 * (j_all.T @ mj_all + (j_all.T @ mj_all).T)
        if md in ("bma_mog_k200", "exact_chi2_k200"):
            mr_all = res_all @ jm_eff
            q_raw_tot = np.maximum(np.einsum("ij,ij->i", res_all, mr_all), 0.0)
            if md == "bma_mog_k200":
                u_tot = res_all @ mj_all
        # Fill per-experiment standalone cache from diagonal sub-blocks of jm_eff if any exp lacked m_wood
        off_c = 0
        for idx_c, (ename, h_e, u_e, qr_e, qw_e, dof_e) in enumerate(per_exp_cache):
            m_e = int(j_parts[idx_c].shape[0])
            if h_e is None or (md in ("bma_mog_k200", "exact_chi2_k200") and qr_e is None):
                jm_sub = jm_eff[off_c : off_c + m_e, off_c : off_c + m_e]
                jv_e = j_parts[idx_c]
                res_e = res_parts[idx_c]
                mj_e = jm_sub @ jv_e
                h_e = 0.5 * (jv_e.T @ mj_e + (jv_e.T @ mj_e).T)
                qr_e = np.maximum(np.einsum("ij,ij->i", res_e, res_e @ jm_sub), 0.0)
                u_e = (res_e @ mj_e) if md == "bma_mog_k200" else u_e
                per_exp_cache[idx_c] = (ename, h_e, u_e, qr_e, qw_e, dof_e)
            off_c += m_e

    h_tot = 0.5 * (h_tot + h_tot.T)
    if i_minus_kj is not None:
        i_minus = np.asarray(i_minus_kj, dtype=np.float64)
        if i_minus.shape != (k_dim, k_dim):
            raise ValueError(f"i_minus_kj must have shape ({k_dim}, {k_dim}), got {i_minus.shape}")
    else:
        lam = float(kl_lambda)
        if lam <= 0.0:
            raise ValueError(f"kl_lambda must be positive, got {kl_lambda}")
        i_minus = sla.solve(h_tot + lam * np.eye(k_dim, dtype=np.float64), lam * np.eye(k_dim, dtype=np.float64), assume_a="pos")

    post, sig_loc_u_final = _solve_local_prior_from_sufficient_stats(
        a,
        prior,
        i_minus,
        dof=total_dof,
        mode=md,
        h_fisher=h_tot if md == "bma_mog_k200" else None,
        u_mat=u_tot if md == "bma_mog_k200" else None,
        q_raw=q_raw_tot if md in ("bma_mog_k200", "exact_chi2_k200") else None,
        q_wphys_raw=q_wphys_tot if md == "wphys_local_k200" else None,
        local_cov_scale=local_cov_scale,
        min_ess=min_ess,
        min_temp=min_temp,
        auto_ood_temper=auto_ood_temper,
        robust_local_cap=robust_local_cap,
        veto_delta_q=veto_delta_q,
        use_kernel_ess=use_kernel_ess,
    )

    # Per-experiment standalone misfit attribution at the final capped local covariance
    per_exp_misfit: Dict[str, np.ndarray] = {}
    if md == "bma_mog_k200":
        sig_loc = float(local_cov_scale) * sig_loc_u_final + 1e-6 * np.eye(k_dim, dtype=np.float64)
        sig_loc = 0.5 * (sig_loc + sig_loc.T)
        l_sig = np.linalg.cholesky(sig_loc)
        eye_k = np.eye(k_dim, dtype=np.float64)
        for ename, h_e, u_e, qr_e, _, _ in per_exp_cache:
            assert h_e is not None and u_e is not None and qr_e is not None
            m_in_e = eye_k + l_sig.T @ h_e @ l_sig
            m_in_e = 0.5 * (m_in_e + m_in_e.T)
            c_e = sla.cho_factor(m_in_e, lower=True, check_finite=False)
            w_e = u_e @ l_sig
            z_e = sla.cho_solve(c_e, w_e.T, check_finite=False).T
            per_exp_misfit[ename] = np.maximum(qr_e - np.einsum("ij,ij->i", w_e, z_e), 0.0)
    elif md == "exact_chi2_k200":
        for ename, _, _, qr_e, _, _ in per_exp_cache:
            assert qr_e is not None
            per_exp_misfit[ename] = np.maximum(qr_e, 0.0)
    elif md == "wphys_local_k200":
        for ename, _, _, _, qw_e, dof_e in per_exp_cache:
            assert qw_e is not None
            per_exp_misfit[ename] = np.maximum(qw_e / max(dof_e, 1.0), 0.0)
    else:
        for ename, *_ in per_exp_cache:
            per_exp_misfit[ename] = np.zeros(n, dtype=np.float64)

    return MultiExperimentLocalPriorResult(
        posterior=post,
        experiment_names=tuple(exp_names),
        joint_fisher=h_tot,
        joint_i_minus_kj=i_minus,
        per_experiment_misfit=per_exp_misfit,
        total_dof=float(total_dof),
    )


def whiten_zmap_embeddings_by_fisher(
    z_raw: np.ndarray,
    fisher_mats: Union[np.ndarray, Sequence[np.ndarray], Mapping[str, np.ndarray]],
    *,
    channel_weights: Optional[Sequence[float]] = None,
    normalize_channel_traces: bool = True,
    cond_floor_rel: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map shared cross-channel ``ZMap`` embeddings into channel-balanced Fisher space.

    Given raw shared ``ZMap`` world embeddings ``z_raw [N, d_z]`` and per-channel Fisher
    information matrices ``F_c = Cov_x(grad_z log p_c(x | z))`` (shape ``[d_z, d_z]``)
    across ``(projectile, target)`` channels (e.g. ``nu14_Ar40``, ``nu-14_Ar40``,
    ``nu14_C12``, ``nu12_Ar40``), forms the balanced shared Fisher metric:
        F_bar = sum_c pi_c * F_c_norm,
    and returns ``(z_fisher, F_bar_sqrt, F_bar)`` where ``z_fisher = z_raw @ F_bar_sqrt.T``
    satisfies the exact multi-channel Fisher distance identity:
        ||z_fisher[i] - z_fisher[j]||_2^2 == sum_c pi_c (z_i - z_j)^T F_c_norm (z_i - z_j).

    Setting ``normalize_channel_traces=True`` normalizes each channel's Fisher matrix to
    unit average eigenvalue ``tr(F_c)/d_z == 1`` before averaging so high-energy or
    high-multiplicity channels do not drown out lower-energy channels.
    """
    z = np.asarray(z_raw, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"Expected 2-D [N, d_z] z_raw, got {z.shape}")
    _, d_z = z.shape

    if isinstance(fisher_mats, Mapping):
        if not fisher_mats:
            raise ValueError("fisher_mats mapping must be non-empty")
        f_list = [np.asarray(fisher_mats[k], dtype=np.float64) for k in fisher_mats.keys()]
    elif isinstance(fisher_mats, (list, tuple)):
        first = np.asarray(fisher_mats[0], dtype=np.float64)
        if first.ndim == 2:
            f_list = [np.asarray(f, dtype=np.float64) for f in fisher_mats]
        else:
            f_list = [np.asarray(fisher_mats, dtype=np.float64)]
    else:
        arr = np.asarray(fisher_mats, dtype=np.float64)
        if arr.ndim == 3:
            f_list = [arr[c] for c in range(arr.shape[0])]
        elif arr.ndim == 2:
            f_list = [arr]
        else:
            raise ValueError(f"Expected [d_z, d_z] or [C, d_z, d_z] fisher_mats, got {arr.shape}")

    n_ch = len(f_list)
    if channel_weights is None:
        cw = np.full(n_ch, 1.0 / n_ch, dtype=np.float64)
    else:
        cw = np.asarray(channel_weights, dtype=np.float64).ravel()
        if cw.size != n_ch or np.any(cw < 0.0) or float(np.sum(cw)) <= 0.0:
            raise ValueError(f"channel_weights must be nonnegative of length {n_ch}")
        cw = cw / float(np.sum(cw))

    f_bar = np.zeros((d_z, d_z), dtype=np.float64)
    for c_idx, fc in enumerate(f_list):
        if fc.shape != (d_z, d_z):
            raise ValueError(f"Channel Fisher matrix shape {fc.shape} != ({d_z}, {d_z})")
        fc_sym = 0.5 * (fc + fc.T)
        eig_c, vec_c = np.linalg.eigh(fc_sym)
        eig_c = np.maximum(eig_c, 0.0)
        fc_psd = (vec_c * eig_c[None, :]) @ vec_c.T
        if normalize_channel_traces:
            mean_eig = float(np.mean(eig_c))
            if mean_eig > 1e-15:
                fc_psd = fc_psd / mean_eig
        f_bar += cw[c_idx] * fc_psd

    f_bar = 0.5 * (f_bar + f_bar.T)
    eig, vec = np.linalg.eigh(f_bar)
    lam_max = float(np.max(eig)) if eig.size > 0 else 1.0
    floor = max(float(cond_floor_rel) * max(lam_max, 1e-12), 1e-12)
    eig_clamped = np.maximum(eig, floor)
    f_bar_reg = (vec * eig_clamped[None, :]) @ vec.T
    f_bar_sqrt = (vec * np.sqrt(eig_clamped)[None, :]) @ vec.T
    z_fisher = z @ f_bar_sqrt.T
    return z_fisher, 0.5 * (f_bar_sqrt + f_bar_sqrt.T), 0.5 * (f_bar_reg + f_bar_reg.T)


def load_m2_multichan_zmap_snapshot(
    json_path: Union[str, Path],
    *,
    step: Optional[int] = None,
) -> Dict[str, Any]:
    """Load shared cross-channel ``ZMap`` embeddings from a ``zprime_nersc_v2.json`` snapshot.

    Compatible with ``m2_multichan`` runs (both ``allgen`` and ``nogibuu`` holdout runs).
    Returns a dictionary containing ``step``, ``labels``, ``short_names``, ``families``,
    ``Z [N, d_z]``, ``Z_raw [N, d_z]``, ``mds_E [N, N]``, and ``site``.
    """
    p = Path(json_path)
    data = json.loads(p.read_text())
    snaps = data.get("snaps", {})
    if not snaps:
        raise ValueError(f"No snapshots found in {p}")
    avail_steps = sorted((int(k) for k in snaps.keys()))
    chosen_step = avail_steps[-1] if step is None else int(step)
    key = str(chosen_step)
    if key not in snaps:
        raise KeyError(f"Step {chosen_step} not found in {p}; available: {avail_steps}")
    snap = snaps[key]
    labels = [str(x) for x in data["mds_labels"]]
    short_names = [lbl.split(" / ")[-1].strip() for lbl in labels]
    families = [lbl.split(" / ")[0].strip() for lbl in labels]
    return {
        "site": str(data.get("site", "")),
        "step": chosen_step,
        "labels": labels,
        "short_names": short_names,
        "families": families,
        "Z": np.asarray(snap["Z"], dtype=np.float64),
        "Z_raw": np.asarray(snap.get("Z_raw", snap["Z"]), dtype=np.float64),
        "mds_E": np.asarray(snap["mds_E"], dtype=np.float64),
        "mds_seen": np.asarray(snap.get("mds_seen", []), dtype=np.float64),
        "mds_version": snap.get("mds_version"),
        "rep_worlds": list(data.get("rep_worlds", [])),
    }


def select_heldout_split(
    world_names: Sequence[str],
    *,
    holdout_worlds: Optional[Iterable[str]] = None,
    holdout_families: Optional[Iterable[str]] = None,
    families: Optional[Sequence[str]] = None,
    exclude_worlds: Optional[Iterable[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build zero-leakage ``(heldin_mask, holdout_mask)`` boolean masks.

    Designed for both classic Leave-One-Family-Out (LOGFO) validation and the
    new multi-target / multi-projectile held-out-GiBUU or random-tune splits.
    """
    names = [str(w) for w in world_names]
    n = len(names)
    ho_w = set(str(x) for x in (holdout_worlds or ()))
    ho_f = set(str(x) for x in (holdout_families or ()))
    ex_w = set(str(x) for x in (exclude_worlds or ()))

    if ho_f and (families is None or len(families) != n):
        raise ValueError("families of length N is required when holdout_families is specified")

    holdout = np.zeros(n, dtype=bool)
    excluded = np.zeros(n, dtype=bool)
    for i, wn in enumerate(names):
        if wn in ex_w:
            excluded[i] = True
        if wn in ho_w:
            holdout[i] = True
        elif ho_f and families is not None and str(families[i]) in ho_f:
            holdout[i] = True

    heldin = (~holdout) & (~excluded)
    return heldin, holdout


__all__ = [
    "DEFAULT_PRIOR_WEIGHTING",
    "DEFAULT_PRIOR_SCALE_FACTOR",
    "DEFAULT_PRIOR_KERNEL",
    "DEFAULT_PRIOR_W_EMP",
    "DEFAULT_PRIOR_W_DIAL",
    "DEFAULT_PRIOR_W_ISO",
    "DEFAULT_PRIOR_JITTER",
    "DEFAULT_PRIOR_HUBER_C",
    "DEFAULT_LOCAL_MIN_ESS",
    "DEFAULT_LOCAL_VETO_DELTA_Q",
    "FisherGeometryWeights",
    "StructuredPriorResult",
    "LocalPriorPosteriorResult",
    "ExperimentTerm1Spec",
    "MultiExperimentLocalPriorResult",
    "compute_multichannel_fisher_distances",
    "solve_simplex_kernel_energy_weights",
    "compute_fisher_geometry_weights",
    "weighted_mean_and_cov",
    "build_structured_prior_cov",
    "compute_local_data_weighted_t1_cov",
    "compute_multi_experiment_local_t1_cov",
    "whiten_zmap_embeddings_by_fisher",
    "load_m2_multichan_zmap_snapshot",
    "select_heldout_split",
]
