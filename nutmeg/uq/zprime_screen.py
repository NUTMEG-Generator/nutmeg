"""Reusable helpers for single-z' multi-family Stage-2 screening (Proposal 1)
and spherical ``w_local_bma`` barycenter initialization ``z'_BMA`` (Proposal 2).

Pure NumPy/SciPy (zero PyTorch dependency) so both GPU pipeline scripts and CPU
analysis/UQ/test harnesses can import it directly. Works dynamically for arbitrary
base-world counts ``W`` (both current ``W=11`` ``step_0100000_rate.pt`` and Stream A
``W>=16`` ``step_0100000.pt`` with dynamic ``e_lo=0.11`` GeV).

Core components:
  1. ``infer_world_family`` & ``select_distinct_family_starts``:
     Select top-k blind Stage-1 candidates spanning distinct generator families and
     minimum Fisher separation, skipping near-duplicate siblings (e.g. ``W00``/``W01``/``W02``
     GENIE G18_10a variants, ``W06``/``W07`` NEUT variants, ``W08``/``W09`` NuWro variants).
  2. ``compute_stage2_penalized_objective`` & ``rank_stage2_screen_candidates``:
     Strictly blind Stage-2 ranking via
         ``J_2(z'_*) = 0.5 * chi2_train(z'_*) + lam_kl * D_KL(p_0(z_init) || p_{z'_*})``
     emitting the exact single winner and Stage-3 ``expanded_v2`` LoRA launch spec.
  3. ``compute_stage1_local_bma_weights`` & ``compute_spherical_bma_barycenter``:
     Blind Stage-1 ``w_local_bma`` weights (exact parity with ``priors.py`` ``exact_chi2_k200``)
     and shell-radius-preserving spherical barycenter:
         ``z_bma = r_bma * (sum_w w_w z_w) / ||sum_w w_w z_w||_2``,
         ``r_bma = sum_w w_w ||z_w||_2``.
  4. ``verify_t1_discrete_world_invariance``:
     Explicit audit guaranteeing Stage-4 ``T1`` structural UQ averages strictly over all
     ``W`` discrete base worlds independently of ``z_init`` (discrete start vs ``z'_BMA``).
  5. ``decompose_rank1_norm_vs_shape_t1``:
     Diagnostic decomposition of a ``T1`` covariance matrix into coherent overall-normalization
     uncertainty along ``u = y_cent / ||y_cent||_2`` vs shape-only residual uncertainty.
"""
from __future__ import annotations

import math
import shlex
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from nutmeg.uq.priors import (
    DEFAULT_LOCAL_VETO_DELTA_Q,
    build_structured_prior_cov,
    compute_fisher_geometry_weights,
    compute_local_data_weighted_t1_cov,
    compute_multichannel_fisher_distances,
)


# ---------------------------------------------------------------------------
# 1. Family Inference & Distinct-Family Top-k Blind Start Selection (Proposal 1)
# ---------------------------------------------------------------------------
def infer_world_family(label: str, explicit_family: Optional[str] = None) -> str:
    """Resolve canonical generator family key for a base world.

    Uses ``explicit_family`` (from ``fisher_npz["families"]``) when non-empty,
    and otherwise parses the leading generator token before ``"/"`` (e.g.
    ``"GENIE / 3.2.0 / G18_10a_NUISANCE"`` -> ``"GENIE"``).
    """
    if explicit_family is not None:
        fam = str(explicit_family).strip()
        if fam and fam.lower() not in ("none", "unknown", "nan"):
            return fam
    s = str(label).strip()
    if "/" in s:
        head = s.split("/", 1)[0].strip()
        if head:
            return head
    low = s.lower()
    for key, canonical in (
        ("genie", "GENIE"),
        ("g18_", "GENIE"),
        ("ar23", "GENIE"),
        ("g21_", "GENIE"),
        ("crpa", "GENIE"),
        ("susa", "GENIE"),
        ("gibuu", "GiBUU"),
        ("nuwro", "NuWro"),
        ("neut", "NEUT"),
        ("achilles", "ACHILLES"),
    ):
        if key in low:
            return canonical
    return s.split()[0] if s else "UNKNOWN"


@dataclass(frozen=True)
class DistinctFamilySelectionResult:
    """Result of blind distinct-family top-k selection from Stage-1 training scores."""

    selected_world_indices: Tuple[int, ...]
    selected_labels: Tuple[str, ...]
    selected_families: Tuple[str, ...]
    selected_scores: Tuple[float, ...]
    top_k_requested: int
    dedup_mode: str
    min_fisher_dist_used: float
    ske_length_scale: Optional[float]
    n_worlds_total: int
    ranked_decisions: Tuple[Dict[str, Any], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_world_indices": list(self.selected_world_indices),
            "selected_labels": list(self.selected_labels),
            "selected_families": list(self.selected_families),
            "selected_scores": [float(x) for x in self.selected_scores],
            "top_k_requested": int(self.top_k_requested),
            "dedup_mode": str(self.dedup_mode),
            "min_fisher_dist_used": float(self.min_fisher_dist_used),
            "ske_length_scale": (None if self.ske_length_scale is None else float(self.ske_length_scale)),
            "n_worlds_total": int(self.n_worlds_total),
            "ranked_decisions": [dict(r) for r in self.ranked_decisions],
        }


def select_distinct_family_starts(
    stage1_scores: Sequence[float] | np.ndarray,
    labels: Sequence[str],
    *,
    top_k: int = 3,
    families: Optional[Sequence[str]] = None,
    z_worlds_white: Optional[np.ndarray] = None,
    pairwise_dist: Optional[np.ndarray] = None,
    min_fisher_dist: float | str = "auto",
    fisher_ell_scale: float = 0.90,
    dedup_mode: str = "family_and_fisher",
    allow_fisher_fallback: bool = True,
) -> DistinctFamilySelectionResult:
    """Select the top-k blind Stage-1 starting worlds across distinct generator families.

    Walks all ``W`` base worlds in strictly ascending blind training score (``chi2_train``):
      - Always selects the Stage-1 #1 world.
      - In ``dedup_mode="family_and_fisher"`` (default), skips any subsequent world that
        shares a generator family with an already-selected world OR lies within Fisher
        distance ``< min_fisher_dist`` of an already-selected world (catching near-duplicate
        siblings such as ``W00``/``W01``/``W02`` GENIE G18_10a, ``W06``/``W07`` NEUT, or
        ``W08``/``W09`` NuWro even if family strings are missing or renamed).
      - In ``dedup_mode="fisher_only"``, deduplicates purely by Fisher geometry distance
        (zero string labels needed).
      - In ``dedup_mode="family_only"``, deduplicates purely by generator family.
      - When ``allow_fisher_fallback=True`` and Pass 1 exhausts all coarse families before
        reaching ``top_k``, Pass 2 fills remaining slots with the lowest-score unselected
        worlds separated by at least ``min_fisher_dist`` in Fisher space (e.g., distinct
        intra-GENIE physics tunes like ``G18_10b`` or ``SuSAv2`` when ``top_k > n_families``).
    """
    scores = np.asarray(stage1_scores, dtype=np.float64).reshape(-1)
    n_w = int(scores.size)
    if n_w == 0:
        raise ValueError("stage1_scores must be non-empty")
    if len(labels) != n_w:
        raise ValueError(f"labels length ({len(labels)}) != stage1_scores length ({n_w})")
    if families is not None and len(families) != n_w:
        raise ValueError(f"families length ({len(families)}) != stage1_scores length ({n_w})")
    k_req = max(int(top_k), 1)
    mode = str(dedup_mode).strip().lower()
    if mode not in ("family_and_fisher", "fisher_only", "family_only"):
        raise ValueError(f"Unknown dedup_mode={dedup_mode!r}; expected family_and_fisher|fisher_only|family_only")

    fam_list = [
        infer_world_family(labels[i], families[i] if families is not None else None)
        for i in range(n_w)
    ]

    d_mat: Optional[np.ndarray] = None
    ske_ell: Optional[float] = None
    if pairwise_dist is not None:
        d_mat = np.asarray(pairwise_dist, dtype=np.float64)
        if d_mat.shape != (n_w, n_w):
            raise ValueError(f"pairwise_dist shape {d_mat.shape} != ({n_w}, {n_w})")
        d_mat = np.maximum(0.5 * (d_mat + d_mat.T), 0.0)
        np.fill_diagonal(d_mat, 0.0)
        if n_w >= 2:
            ske_ell = float(compute_fisher_geometry_weights(pairwise_dist=d_mat, method="simplex_kernel_energy").length_scale)
    elif z_worlds_white is not None:
        z_wh = np.asarray(z_worlds_white, dtype=np.float64)
        if z_wh.ndim != 2 or z_wh.shape[0] != n_w:
            raise ValueError(f"z_worlds_white shape {z_wh.shape} incompatible with W={n_w}")
        d_mat, _ = compute_multichannel_fisher_distances(z_wh)
        if n_w >= 2:
            ske_ell = float(compute_fisher_geometry_weights(z_wh, method="simplex_kernel_energy").length_scale)

    if isinstance(min_fisher_dist, str):
        if min_fisher_dist.strip().lower() != "auto":
            raise ValueError(f"min_fisher_dist must be a float or 'auto', got {min_fisher_dist!r}")
        if d_mat is None:
            d_thresh = 0.0
        elif ske_ell is not None and math.isfinite(ske_ell) and ske_ell > 0.0:
            d_thresh = float(fisher_ell_scale) * ske_ell
        else:
            d_thresh = 1.0
    else:
        d_thresh = max(float(min_fisher_dist), 0.0)

    # Sort strictly by ascending finite blind Stage-1 score (deterministic tie-break on world_idx)
    order = sorted(
        range(n_w),
        key=lambda i: (0 if math.isfinite(float(scores[i])) else 1, float(scores[i]) if math.isfinite(float(scores[i])) else math.inf, i),
    )

    selected: List[int] = []
    selected_fams: Dict[str, int] = {}
    decision_by_idx: Dict[int, Dict[str, Any]] = {}

    use_family = mode in ("family_and_fisher", "family_only")
    use_fisher = (mode in ("family_and_fisher", "fisher_only")) and (d_mat is not None) and (d_thresh > 0.0)

    # Pass 1: primary distinct-family + Fisher-separation walk
    for rank_pos, wi in enumerate(order, start=1):
        sc_i = float(scores[wi])
        fam_i = fam_list[wi]
        min_d_sel = (
            min(float(d_mat[wi, sj]) for sj in selected)
            if (d_mat is not None and selected)
            else math.inf
        )
        nearest_sel = (
            min(selected, key=lambda sj: float(d_mat[wi, sj]))
            if (d_mat is not None and selected)
            else None
        )
        if not math.isfinite(sc_i):
            decision_by_idx[wi] = {
                "stage1_rank": rank_pos,
                "world_idx": int(wi),
                "label": str(labels[wi]),
                "family": fam_i,
                "stage1_score": sc_i,
                "selected": False,
                "selection_pass": None,
                "min_fisher_dist_to_selected": (None if not math.isfinite(min_d_sel) else min_d_sel),
                "skip_reason": "non_finite_score",
            }
            continue

        if len(selected) >= k_req:
            decision_by_idx[wi] = {
                "stage1_rank": rank_pos,
                "world_idx": int(wi),
                "label": str(labels[wi]),
                "family": fam_i,
                "stage1_score": sc_i,
                "selected": False,
                "selection_pass": None,
                "min_fisher_dist_to_selected": (None if not math.isfinite(min_d_sel) else min_d_sel),
                "skip_reason": "rank_after_top_k",
            }
            continue

        skip_reason: Optional[str] = None
        if use_family and fam_i in selected_fams:
            prev_w = selected_fams[fam_i]
            d_note = (
                f",d_F={float(d_mat[wi, prev_w]):.2f}"
                if d_mat is not None
                else ""
            )
            skip_reason = f"same_family_as:W{prev_w:02d}({fam_i}{d_note})"
        elif use_fisher and selected and min_d_sel < d_thresh:
            skip_reason = f"near_fisher_sibling:W{int(nearest_sel):02d}(d_F={min_d_sel:.2f}<{d_thresh:.2f})"

        if skip_reason is None:
            selected.append(wi)
            selected_fams.setdefault(fam_i, wi)
            decision_by_idx[wi] = {
                "stage1_rank": rank_pos,
                "world_idx": int(wi),
                "label": str(labels[wi]),
                "family": fam_i,
                "stage1_score": sc_i,
                "selected": True,
                "selection_pass": 1,
                "min_fisher_dist_to_selected": (None if not math.isfinite(min_d_sel) else min_d_sel),
                "skip_reason": None,
            }
        else:
            decision_by_idx[wi] = {
                "stage1_rank": rank_pos,
                "world_idx": int(wi),
                "label": str(labels[wi]),
                "family": fam_i,
                "stage1_score": sc_i,
                "selected": False,
                "selection_pass": None,
                "min_fisher_dist_to_selected": (None if not math.isfinite(min_d_sel) else min_d_sel),
                "skip_reason": skip_reason,
            }

    # Pass 2 (optional): if fewer than top_k distinct coarse families exist, allow Fisher-distant intra-family worlds
    if allow_fisher_fallback and len(selected) < min(k_req, n_w) and d_mat is not None and d_thresh > 0.0:
        for wi in order:
            if len(selected) >= k_req:
                break
            if wi in selected or not math.isfinite(float(scores[wi])):
                continue
            min_d_sel = min(float(d_mat[wi, sj]) for sj in selected) if selected else math.inf
            if min_d_sel >= d_thresh:
                selected.append(wi)
                decision_by_idx[wi]["selected"] = True
                decision_by_idx[wi]["selection_pass"] = 2
                decision_by_idx[wi]["min_fisher_dist_to_selected"] = (
                    None if not math.isfinite(min_d_sel) else min_d_sel
                )
                decision_by_idx[wi]["skip_reason"] = None

    ranked_decisions = tuple(decision_by_idx[wi] for wi in order)
    return DistinctFamilySelectionResult(
        selected_world_indices=tuple(int(i) for i in selected),
        selected_labels=tuple(str(labels[i]) for i in selected),
        selected_families=tuple(fam_list[i] for i in selected),
        selected_scores=tuple(float(scores[i]) for i in selected),
        top_k_requested=k_req,
        dedup_mode=mode,
        min_fisher_dist_used=float(d_thresh),
        ske_length_scale=ske_ell,
        n_worlds_total=n_w,
        ranked_decisions=ranked_decisions,
    )


# ---------------------------------------------------------------------------
# 2. Blind Stage-2 Penalized Objective J_2 & Winner Selection (Proposal 1)
# ---------------------------------------------------------------------------
def compute_stage2_penalized_objective(
    chi2_train: float,
    kl_p0_to_p: float,
    lam_kl: float,
) -> float:
    """Compute strictly blind Stage-2 penalized objective:

        ``J_2(z'_*) = 0.5 * chi2_train(z'_*) + lam_kl * D_KL(p_0(z_init) || p_{z'_*})``

    Returns ``math.inf`` if any input is non-finite or ``kl_p0_to_p < -1e-6``.
    """
    c2 = float(chi2_train)
    kl = float(kl_p0_to_p)
    lk = float(lam_kl)
    if not (math.isfinite(c2) and math.isfinite(kl) and math.isfinite(lk)):
        return math.inf
    if c2 < 0.0 or lk < 0.0 or kl < -1e-6:
        return math.inf
    return 0.5 * c2 + lk * max(kl, 0.0)


@dataclass(frozen=True)
class Stage2ScreenCandidate:
    """Strictly blind summary of a single Stage-2 screen candidate."""

    candidate_id: str
    tag: str
    init_mode: str                      # "discrete" | "spherical_bma"
    world_idx: int                      # >=0 for discrete world, -1 for spherical_bma
    label: str
    family: str
    chi2_train: float                   # Training-split ONLY chi2 (never holdout or external!)
    kl_global: float                    # D_KL(p_0(z_init) || p_{z'_*}) on fixed p_0 anchor bank
    lam_kl: float
    j2: float
    zp_result_npz: str
    zp_summary_json: str
    stage1_score: Optional[float] = None
    kl_audit: Optional[float] = None
    j2_audit: Optional[float] = None
    z_init_norm: Optional[float] = None
    z_star_norm: Optional[float] = None
    ess_base: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "tag": self.tag,
            "init_mode": self.init_mode,
            "world_idx": int(self.world_idx),
            "label": self.label,
            "family": self.family,
            "stage1_score": self.stage1_score,
            "chi2_train": float(self.chi2_train),
            "kl_global": float(self.kl_global),
            "kl_audit": self.kl_audit,
            "lam_kl": float(self.lam_kl),
            "j2": float(self.j2),
            "j2_audit": self.j2_audit,
            "z_init_norm": self.z_init_norm,
            "z_star_norm": self.z_star_norm,
            "ess_base": self.ess_base,
            "zp_result_npz": self.zp_result_npz,
            "zp_summary_json": self.zp_summary_json,
            "metadata": dict(self.metadata),
        }


def rank_stage2_screen_candidates(
    candidates: Sequence[Stage2ScreenCandidate | Mapping[str, Any]],
    *,
    kl_source: str = "anchor",
) -> Dict[str, Any]:
    """Rank Stage-2 screen candidates strictly blindly by ``J_2`` and pick the single winner.

    Only uses ``chi2_train``, ``lam_kl``, and ``kl_global`` (or ``kl_audit`` when
    ``kl_source="audit"`` and available). Holdout or external metrics are strictly ignored.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    kl_src = str(kl_source).strip().lower()
    if kl_src not in ("anchor", "audit"):
        raise ValueError(f"Unknown kl_source={kl_source!r}; expected 'anchor' or 'audit'")

    normalized: List[Stage2ScreenCandidate] = []
    for idx, c in enumerate(candidates):
        if isinstance(c, Stage2ScreenCandidate):
            kl_eval = (
                c.kl_audit
                if (kl_src == "audit" and c.kl_audit is not None and math.isfinite(float(c.kl_audit)))
                else c.kl_global
            )
            j2_val = compute_stage2_penalized_objective(c.chi2_train, kl_eval, c.lam_kl)
            j2_aud = (
                compute_stage2_penalized_objective(c.chi2_train, float(c.kl_audit), c.lam_kl)
                if (c.kl_audit is not None and math.isfinite(float(c.kl_audit)))
                else None
            )
            normalized.append(
                Stage2ScreenCandidate(
                    candidate_id=c.candidate_id,
                    tag=c.tag,
                    init_mode=c.init_mode,
                    world_idx=int(c.world_idx),
                    label=c.label,
                    family=c.family,
                    chi2_train=float(c.chi2_train),
                    kl_global=float(c.kl_global),
                    lam_kl=float(c.lam_kl),
                    j2=float(j2_val),
                    zp_result_npz=str(c.zp_result_npz),
                    zp_summary_json=str(c.zp_summary_json),
                    stage1_score=c.stage1_score,
                    kl_audit=c.kl_audit,
                    j2_audit=j2_aud,
                    z_init_norm=c.z_init_norm,
                    z_star_norm=c.z_star_norm,
                    ess_base=c.ess_base,
                    metadata=dict(c.metadata),
                )
            )
        else:
            c2 = float(c["chi2_train"])
            kl_g = float(c["kl_global"])
            lk = float(c["lam_kl"])
            kl_a = c.get("kl_audit")
            kl_a_f = (None if kl_a is None else float(kl_a))
            kl_eval = kl_a_f if (kl_src == "audit" and kl_a_f is not None and math.isfinite(kl_a_f)) else kl_g
            j2_val = compute_stage2_penalized_objective(c2, kl_eval, lk)
            j2_aud = (
                compute_stage2_penalized_objective(c2, kl_a_f, lk)
                if (kl_a_f is not None and math.isfinite(kl_a_f))
                else None
            )
            normalized.append(
                Stage2ScreenCandidate(
                    candidate_id=str(c.get("candidate_id", f"cand_{idx}")),
                    tag=str(c["tag"]),
                    init_mode=str(c.get("init_mode", "discrete")),
                    world_idx=int(c.get("world_idx", -1)),
                    label=str(c.get("label", "")),
                    family=str(c.get("family", infer_world_family(str(c.get("label", ""))))),
                    chi2_train=c2,
                    kl_global=kl_g,
                    lam_kl=lk,
                    j2=float(j2_val),
                    zp_result_npz=str(c.get("zp_result_npz", "")),
                    zp_summary_json=str(c.get("zp_summary_json", "")),
                    stage1_score=(None if c.get("stage1_score") is None else float(c["stage1_score"])),
                    kl_audit=kl_a_f,
                    j2_audit=j2_aud,
                    z_init_norm=(None if c.get("z_init_norm") is None else float(c["z_init_norm"])),
                    z_star_norm=(None if c.get("z_star_norm") is None else float(c["z_star_norm"])),
                    ess_base=(None if c.get("ess_base") is None else float(c["ess_base"])),
                    metadata=dict(c.get("metadata") or {}),
                )
            )

    ranked = sorted(
        normalized,
        key=lambda x: (
            0 if math.isfinite(x.j2) else 1,
            x.j2 if math.isfinite(x.j2) else math.inf,
            x.chi2_train if math.isfinite(x.chi2_train) else math.inf,
            x.tag,
        ),
    )
    winner = ranked[0]
    if not math.isfinite(winner.j2):
        raise ValueError("All Stage-2 screen candidates have non-finite J_2; cannot select a blind winner")
    runner_up = ranked[1] if len(ranked) > 1 and math.isfinite(ranked[1].j2) else None
    margin_j2 = (float(runner_up.j2 - winner.j2) if runner_up is not None else None)
    return {
        "kl_source": kl_src,
        "n_candidates": len(ranked),
        "n_finite": int(sum(1 for c in ranked if math.isfinite(c.j2))),
        "winner": winner.to_dict(),
        "runner_up": (None if runner_up is None else runner_up.to_dict()),
        "winner_margin_j2": margin_j2,
        "ranked_candidates": [c.to_dict() for c in ranked],
    }


def build_stage3_lora_launch_spec(
    *,
    script_path: str,
    winner: Mapping[str, Any],
    base_args: Sequence[str],
    lora_tag: str,
    lora_profile: str = "expanded_v2",
    lora_rank: int = 8,
    lora_alpha: float = 8.0,
    extra_args: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Build exact, reproducible CLI launch spec for ONE Stage-3 ``expanded_v2`` LoRA fit."""
    argv: List[str] = [
        "uv",
        "run",
        "python",
        str(script_path),
        "stage3-lora",
        *[str(a) for a in base_args],
        "--tag",
        str(lora_tag),
        "--zp-result-npz",
        str(winner["zp_result_npz"]),
        "--lora-profile",
        str(lora_profile),
        "--lora-rank",
        str(int(lora_rank)),
        "--lora-alpha",
        str(float(lora_alpha)),
    ]
    if extra_args:
        argv.extend(str(a) for a in extra_args)
    return {
        "stage": "stage3-lora",
        "lora_profile": str(lora_profile),
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_tag": str(lora_tag),
        "winner_candidate_id": str(winner.get("candidate_id", "")),
        "winner_tag": str(winner["tag"]),
        "winner_init_mode": str(winner.get("init_mode", "discrete")),
        "winner_world_idx": int(winner.get("world_idx", -1)),
        "winner_label": str(winner.get("label", "")),
        "winner_family": str(winner.get("family", "")),
        "winner_j2": float(winner["j2"]),
        "winner_zp_result_npz": str(winner["zp_result_npz"]),
        "argv": argv,
        "command": " ".join(shlex.quote(tok) for tok in argv),
    }


# ---------------------------------------------------------------------------
# 3. Blind Stage-1 w_local_bma Weights & Spherical BMA Barycenter (Proposal 2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SphericalBMABarycenterResult:
    """Spherical ``w_local_bma`` barycenter ``z'_BMA`` preserving mean shell radius."""

    z_bma: np.ndarray                   # [d_z] shell-rescaled barycenter
    z_euclid: np.ndarray                # [d_z] raw Euclidean convex combination
    r_bma: float                        # sum_w w_w ||z_w||_2
    euclid_norm: float                  # ||sum_w w_w z_w||_2
    z_bma_norm: float                   # ||z_bma||_2 (exact match to r_bma)
    radial_rescaling_factor: float      # r_bma / euclid_norm >= 1.0
    weights: np.ndarray                 # [W] normalized weights summing to 1.0
    world_radii: np.ndarray             # [W] ||z_w||_2 per discrete world
    n_worlds: int
    n_eff_kish: float
    nearest_world_idx: int
    nearest_world_l2_dist: float
    world_l2_dists: np.ndarray          # [W] ||z_bma - z_w||_2
    labels: Optional[Tuple[str, ...]] = None
    bma_mode: Optional[str] = None
    bma_temperature: Optional[float] = None
    bma_n_eff_prior: Optional[float] = None
    bma_n_eff_post: Optional[float] = None
    vetoed_mask: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, Any]:
        top_idx = np.argsort(self.weights)[::-1]
        top_contribs = [
            {
                "world_idx": int(i),
                "label": (str(self.labels[i]) if self.labels is not None else f"W{int(i):02d}"),
                "weight": float(self.weights[i]),
                "radius": float(self.world_radii[i]),
                "l2_dist_to_bma": float(self.world_l2_dists[i]),
                "vetoed": (bool(self.vetoed_mask[i]) if self.vetoed_mask is not None else False),
            }
            for i in top_idx
        ]
        return {
            "init_mode": "spherical_bma",
            "n_worlds": int(self.n_worlds),
            "z_bma": self.z_bma.tolist(),
            "z_euclid": self.z_euclid.tolist(),
            "r_bma": float(self.r_bma),
            "euclid_norm": float(self.euclid_norm),
            "z_bma_norm": float(self.z_bma_norm),
            "shell_radius_abs_err": float(abs(self.z_bma_norm - self.r_bma)),
            "radial_rescaling_factor": float(self.radial_rescaling_factor),
            "weights": self.weights.tolist(),
            "world_radii": self.world_radii.tolist(),
            "n_eff_kish": float(self.n_eff_kish),
            "nearest_world_idx": int(self.nearest_world_idx),
            "nearest_world_label": (
                str(self.labels[self.nearest_world_idx])
                if self.labels is not None
                else f"W{self.nearest_world_idx:02d}"
            ),
            "nearest_world_l2_dist": float(self.nearest_world_l2_dist),
            "bma_mode": self.bma_mode,
            "bma_temperature": self.bma_temperature,
            "bma_n_eff_prior": self.bma_n_eff_prior,
            "bma_n_eff_post": self.bma_n_eff_post,
            "vetoed_mask": ([bool(x) for x in self.vetoed_mask] if self.vetoed_mask is not None else None),
            "contributors": top_contribs,
        }


def compute_stage1_local_bma_weights(
    z_worlds_white: np.ndarray,
    *,
    chi2_worlds: Optional[Sequence[float] | np.ndarray] = None,
    ndof: Optional[float] = None,
    y_data: Optional[np.ndarray] = None,
    y_worlds: Optional[np.ndarray] = None,
    m_wood: Optional[np.ndarray] = None,
    w_phys: Optional[np.ndarray] = None,
    dial_to_alpha_z: Optional[np.ndarray] = None,
    mode: str = "exact_chi2_k200",
    min_ess: float = 2.0,
    veto_delta_q: Optional[float] = DEFAULT_LOCAL_VETO_DELTA_Q,
    use_kernel_ess: bool = True,
) -> Dict[str, Any]:
    """Compute strictly blind Stage-1 ``w_local_bma`` weights across all ``W`` discrete worlds.

    Delegates directly to ``priors.compute_local_data_weighted_t1_cov`` so the resulting
    weights are bit-for-bit consistent with Stage-4 ``exact_chi2_k200`` (or ``wphys_local_k200``)
    BMA weights while requiring ZERO Stage-2/3/4 outputs (strictly blind to holdout/external data).

    Supports either:
      - Direct ``(y_data, y_worlds, m_wood/w_phys)`` matrix evaluation, OR
      - Precomputed ``(chi2_worlds, ndof)`` evaluation for ``mode="exact_chi2_k200"``.
    """
    z_wh = np.asarray(z_worlds_white, dtype=np.float64)
    if z_wh.ndim != 2 or z_wh.shape[0] < 1:
        raise ValueError(f"z_worlds_white must have shape (W, d_z) with W >= 1, got {z_wh.shape}")
    n_w, d_z = z_wh.shape
    md = str(mode).strip().lower()
    if md not in ("exact_chi2_k200", "wphys_local_k200", "global"):
        raise ValueError(
            f"Stage-1 local BMA supports mode in ('exact_chi2_k200', 'wphys_local_k200', 'global'), got {mode!r}"
        )

    prior_res = build_structured_prior_cov(
        z_wh,
        n_z=d_z,
        dial_to_alpha_z=dial_to_alpha_z,
        weighting="simplex_kernel_energy",
        distance_alphas=z_wh,
    )

    if y_data is not None and y_worlds is not None:
        yd = np.asarray(y_data, dtype=np.float64).reshape(-1)
        yw = np.asarray(y_worlds, dtype=np.float64)
        if yw.shape != (n_w, yd.size):
            raise ValueError(f"y_worlds shape {yw.shape} != ({n_w}, {yd.size})")
        m_dim = int(yd.size)
        j_zero = np.zeros((m_dim, d_z), dtype=np.float64)
        k_zero = np.zeros((d_z, m_dim), dtype=np.float64)
        post = compute_local_data_weighted_t1_cov(
            z_wh,
            prior_res,
            k_zero,
            j_zero,
            delta_f_obs=yd,
            m_wood=m_wood,
            w_phys=w_phys,
            f_heldin_delta=yw,
            mode=md,
            min_ess=float(min_ess),
            n_obs_dof=(float(ndof) if ndof is not None else float(m_dim)),
            veto_delta_q=veto_delta_q,
            use_kernel_ess=bool(use_kernel_ess),
        )
    elif chi2_worlds is not None:
        if md == "wphys_local_k200":
            raise ValueError("mode='wphys_local_k200' requires y_data, y_worlds, and w_phys")
        c2 = np.asarray(chi2_worlds, dtype=np.float64).reshape(-1)
        if c2.shape != (n_w,):
            raise ValueError(f"chi2_worlds shape {c2.shape} != ({n_w},)")
        if not np.all(np.isfinite(c2)):
            raise ValueError("chi2_worlds must be finite")
        dof_eff = float(ndof) if (ndof is not None and float(ndof) > 0.0) else 1.0
        # Exact 1-D sufficient statistic mapping: (0 - sqrt(c2_w))^2 * 1 == c2_w
        j_zero = np.zeros((1, d_z), dtype=np.float64)
        k_zero = np.zeros((d_z, 1), dtype=np.float64)
        post = compute_local_data_weighted_t1_cov(
            z_wh,
            prior_res,
            k_zero,
            j_zero,
            delta_f_obs=np.zeros(1, dtype=np.float64),
            m_wood=np.ones((1, 1), dtype=np.float64),
            f_heldin_delta=np.sqrt(np.maximum(c2, 0.0))[:, None],
            mode=md,
            min_ess=float(min_ess),
            n_obs_dof=dof_eff,
            veto_delta_q=veto_delta_q,
            use_kernel_ess=bool(use_kernel_ess),
        )
    else:
        raise ValueError("Supply either (y_data, y_worlds, m_wood/w_phys) or chi2_worlds")

    w_post = np.asarray(post.posterior_weights, dtype=np.float64)
    w_post = np.maximum(w_post, 0.0)
    w_post /= max(float(np.sum(w_post)), 1e-30)
    return {
        "weights": w_post,
        "prior_weights": np.asarray(post.prior_weights, dtype=np.float64),
        "vetoed_mask": (
            np.asarray(post.vetoed_mask, dtype=bool)
            if post.vetoed_mask is not None
            else np.zeros(n_w, dtype=bool)
        ),
        "component_misfit": np.asarray(post.component_misfit, dtype=np.float64),
        "n_eff_prior": float(post.n_eff_prior),
        "n_eff_post": float(post.n_eff_post),
        "temperature": float(post.temperature),
        "mode": str(post.mode),
        "posterior": post,
    }


def compute_spherical_bma_barycenter(
    z_worlds: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    labels: Optional[Sequence[str]] = None,
    bma_meta: Optional[Mapping[str, Any]] = None,
    min_euclid_norm: float = 1e-12,
) -> SphericalBMABarycenterResult:
    """Compute the shell-radius-preserving spherical ``w_local_bma`` barycenter:

        ``z_bma = r_bma * (sum_w w_w z_w) / ||sum_w w_w z_w||_2``,
        ``r_bma = sum_w w_w ||z_w||_2``.

    Rescaling the weighted barycenter back onto the weighted mean shell radius ``r_bma``
    keeps ``z_init`` strictly on the 10%-``mix_frac`` training manifold instead of pulling
    radially inward toward the origin.
    """
    z = np.asarray(z_worlds, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 1:
        raise ValueError(f"z_worlds must have shape (W, d_z) with W >= 1, got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("z_worlds contains non-finite values")
    n_w = int(z.shape[0])

    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.shape != (n_w,):
        raise ValueError(f"weights shape {w.shape} != ({n_w},)")
    if not np.all(np.isfinite(w)) or np.any(w < -1e-15):
        raise ValueError("weights must be finite and non-negative")
    w = np.maximum(w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError("weights must have strictly positive sum")
    w = w / w_sum

    if labels is not None and len(labels) != n_w:
        raise ValueError(f"labels length ({len(labels)}) != W ({n_w})")

    radii = np.linalg.norm(z, axis=1)
    r_bma = float(np.dot(w, radii))
    z_euclid = w @ z
    euclid_norm = float(np.linalg.norm(z_euclid))
    if euclid_norm <= float(min_euclid_norm):
        raise ValueError(
            f"Weighted Euclidean barycenter norm ({euclid_norm:.3e}) <= {min_euclid_norm:.3e}; "
            "cannot project antipodal/degenerate barycenter onto the spherical shell."
        )

    scale = r_bma / euclid_norm
    z_bma = scale * z_euclid
    z_bma_norm = float(np.linalg.norm(z_bma))
    dists = np.linalg.norm(z - z_bma[None, :], axis=1)
    nearest_i = int(np.argmin(dists))
    n_eff_kish = float(1.0 / max(float(np.sum(w * w)), 1e-30))

    meta = bma_meta or {}
    return SphericalBMABarycenterResult(
        z_bma=z_bma,
        z_euclid=z_euclid,
        r_bma=r_bma,
        euclid_norm=euclid_norm,
        z_bma_norm=z_bma_norm,
        radial_rescaling_factor=float(scale),
        weights=w,
        world_radii=radii,
        n_worlds=n_w,
        n_eff_kish=n_eff_kish,
        nearest_world_idx=nearest_i,
        nearest_world_l2_dist=float(dists[nearest_i]),
        world_l2_dists=dists,
        labels=(tuple(str(x) for x in labels) if labels is not None else None),
        bma_mode=(None if meta.get("mode") is None else str(meta["mode"])),
        bma_temperature=(None if meta.get("temperature") is None else float(meta["temperature"])),
        bma_n_eff_prior=(None if meta.get("n_eff_prior") is None else float(meta["n_eff_prior"])),
        bma_n_eff_post=(None if meta.get("n_eff_post") is None else float(meta["n_eff_post"])),
        vetoed_mask=(
            np.asarray(meta["vetoed_mask"], dtype=bool)
            if meta.get("vetoed_mask") is not None
            else None
        ),
    )


# ---------------------------------------------------------------------------
# 4. T1 Discrete-World Invariance Audit (Independent of z_init)
# ---------------------------------------------------------------------------
def verify_t1_discrete_world_invariance(
    *,
    z_worlds_discrete: np.ndarray,
    discrete_labels: Sequence[str],
    w_t1_weights: np.ndarray,
    y_worlds_t1: np.ndarray,
    z_init: Optional[np.ndarray] = None,
    init_mode: str = "discrete",
    reference_w_t1_weights: Optional[np.ndarray] = None,
    reference_cov_t1: Optional[np.ndarray] = None,
    cov_t1: Optional[np.ndarray] = None,
    tol: float = 1e-12,
    raise_on_failure: bool = False,
) -> Dict[str, Any]:
    """Audit that ``T1`` structural UQ averages strictly over all ``W`` discrete base worlds,
    independently of ``z_init`` (discrete world vs ``spherical_bma``).

    Checks:
      1. ``y_worlds_t1`` and ``w_t1_weights`` have exact length ``W == len(discrete_labels) == Z_worlds.shape[0]``.
      2. ``w_t1_weights`` is non-negative, finite, and sums to ``1.0`` within ``tol``.
      3. When ``init_mode == "spherical_bma"`` and ``z_init`` is supplied, confirms ``z_init``
         was NOT injected/appended into ``z_worlds_discrete`` or ``discrete_labels``.
      4. When ``reference_w_t1_weights`` and/or ``reference_cov_t1`` (from a different ``z_init``
         holding the central evaluation fixed) are provided, confirms exact parity ``<= tol``.
    """
    z_w = np.asarray(z_worlds_discrete, dtype=np.float64)
    w_t1 = np.asarray(w_t1_weights, dtype=np.float64).reshape(-1)
    y_w = np.asarray(y_worlds_t1, dtype=np.float64)
    n_w = int(z_w.shape[0])

    errors: List[str] = []
    if len(discrete_labels) != n_w:
        errors.append(f"discrete_labels length ({len(discrete_labels)}) != W ({n_w})")
    if w_t1.shape != (n_w,):
        errors.append(f"w_t1_weights shape {w_t1.shape} != ({n_w},)")
    if y_w.ndim < 1 or int(y_w.shape[0]) != n_w:
        errors.append(f"y_worlds_t1 row count ({y_w.shape[0] if y_w.ndim >= 1 else -1}) != W ({n_w})")
    if not np.all(np.isfinite(w_t1)) or np.any(w_t1 < -tol):
        errors.append("w_t1_weights contains negative or non-finite values")
    w_sum = float(np.sum(w_t1)) if w_t1.size > 0 else 0.0
    if abs(w_sum - 1.0) > max(tol, 1e-9):
        errors.append(f"w_t1_weights sum {w_sum:.12f} != 1.0")

    bma_label_present = any("spherical_bma" in str(lbl).lower() or "z_bma" in str(lbl).lower() for lbl in discrete_labels)
    if bma_label_present:
        errors.append("synthetic spherical_bma label leaked into T1 discrete base-world roster")

    z_init_min_dist_to_discrete: Optional[float] = None
    z_init_excluded_ok = True
    if z_init is not None:
        zi = np.asarray(z_init, dtype=np.float64).reshape(-1)
        if zi.shape != (z_w.shape[1],):
            errors.append(f"z_init shape {zi.shape} != ({z_w.shape[1]},)")
        else:
            dists = np.linalg.norm(z_w - zi[None, :], axis=1)
            z_init_min_dist_to_discrete = float(np.min(dists))
            if str(init_mode) == "spherical_bma" and int(np.sum(w_t1 > 1e-12)) > 1 and z_init_min_dist_to_discrete < 1e-12:
                # Non-degenerate BMA of >=2 distinct worlds cannot coincide with a discrete world unless z_bma replaced one!
                if float(np.max(np.linalg.norm(z_w - z_w[0:1], axis=1))) > 1e-8:
                    z_init_excluded_ok = False
                    errors.append("z_bma coincides with a row of z_worlds_discrete (possible discrete world overwrite)")

    w_diff_max: Optional[float] = None
    if reference_w_t1_weights is not None:
        w_ref = np.asarray(reference_w_t1_weights, dtype=np.float64).reshape(-1)
        if w_ref.shape != w_t1.shape:
            errors.append(f"reference_w_t1_weights shape {w_ref.shape} != {w_t1.shape}")
        else:
            w_diff_max = float(np.max(np.abs(w_t1 - w_ref)))
            if w_diff_max > tol:
                errors.append(f"w_t1_weights max abs diff vs reference ({w_diff_max:.3e}) > tol ({tol:.3e})")

    cov_rel_diff: Optional[float] = None
    if cov_t1 is not None and reference_cov_t1 is not None:
        c1 = np.asarray(cov_t1, dtype=np.float64)
        c0 = np.asarray(reference_cov_t1, dtype=np.float64)
        if c1.shape != c0.shape:
            errors.append(f"cov_t1 shape {c1.shape} != reference {c0.shape}")
        else:
            denom = max(float(np.linalg.norm(c0, ord="fro")), 1e-30)
            cov_rel_diff = float(np.linalg.norm(c1 - c0, ord="fro") / denom)
            if cov_rel_diff > tol:
                errors.append(f"cov_t1 rel Frobenius diff vs reference ({cov_rel_diff:.3e}) > tol ({tol:.3e})")

    passed = len(errors) == 0
    report = {
        "passed": passed,
        "init_mode": str(init_mode),
        "n_discrete_worlds": n_w,
        "n_active_t1_worlds": int(np.sum(w_t1 > 1e-12)),
        "w_t1_sum": w_sum,
        "z_init_excluded_from_t1_worlds": bool(z_init_excluded_ok and not bma_label_present),
        "z_init_min_l2_dist_to_discrete": z_init_min_dist_to_discrete,
        "w_t1_max_abs_diff_vs_ref": w_diff_max,
        "cov_t1_rel_diff_vs_ref": cov_rel_diff,
        "errors": errors,
    }
    if raise_on_failure and not passed:
        raise AssertionError("T1 discrete-world invariance check failed: " + "; ".join(errors))
    return report


# ---------------------------------------------------------------------------
# 5. Coherent Rank-1 Normalization vs Shape-Only T1 Band Decomposition
# ---------------------------------------------------------------------------
def decompose_rank1_norm_vs_shape_t1(
    cov_t1: np.ndarray,
    y_cent: np.ndarray,
) -> Dict[str, float]:
    """Decompose a ``T1`` covariance matrix into coherent overall-normalization vs shape-only residual.

    Projects along the overall-scale unit direction ``u = y_cent / ||y_cent||_2``:
      - ``norm_rel_sd`` = ``sqrt(u^T Sigma_T1 u) / ||y_cent||_2`` (exact fractional coherent
        normalization uncertainty, e.g., MINERvA's ``±45–49%`` mode).
      - ``P_perp = I - u u^T`` removes overall scale so ``Sigma_shape = P_perp Sigma_T1 P_perp``
        isolates pure shape-only ``T1`` uncertainty.
      - Also reports ``ev1_var_frac`` (top eigenvalue share of ``tr(Sigma_T1)``),
        ``norm_trace_frac`` (``(u^T Sigma_T1 u) / tr(Sigma_T1)``), median bin-wise total
        fractional ``T1`` band, median bin-wise shape-only fractional ``T1`` band, and
        median off-diagonal bin-to-bin ``T1`` correlation ``median_offdiag_corr``.
    """
    c = np.asarray(cov_t1, dtype=np.float64)
    y = np.asarray(y_cent, dtype=np.float64).reshape(-1)
    m = int(y.size)
    if c.shape != (m, m) or m == 0:
        raise ValueError(f"Expected cov_t1 shape ({m}, {m}), got {c.shape}")
    c = 0.5 * (c + c.T)
    y_norm = float(np.linalg.norm(y))
    if y_norm <= 1e-30:
        return {
            "norm_rel_sd": float("nan"),
            "total_median_rel_sd": float("nan"),
            "shape_median_rel_sd": float("nan"),
            "norm_trace_frac": float("nan"),
            "ev1_var_frac": float("nan"),
            "median_offdiag_corr": float("nan"),
        }

    u = y / y_norm
    var_norm = max(float(u @ (c @ u)), 0.0)
    norm_rel_sd = math.sqrt(var_norm) / y_norm

    p_perp = np.eye(m, dtype=np.float64) - np.outer(u, u)
    c_shape = p_perp @ c @ p_perp
    c_shape = 0.5 * (c_shape + c_shape.T)

    sd_tot = np.sqrt(np.maximum(np.diag(c), 0.0))
    sd_shape = np.sqrt(np.maximum(np.diag(c_shape), 0.0))
    valid = np.abs(y) > 1e-12 * y_norm
    tot_med_rel = float(np.median(sd_tot[valid] / np.abs(y[valid]))) if np.any(valid) else float("nan")
    shp_med_rel = float(np.median(sd_shape[valid] / np.abs(y[valid]))) if np.any(valid) else float("nan")

    ev = np.maximum(np.linalg.eigvalsh(c), 0.0)
    tr = float(np.sum(ev))
    ev1_frac = float(ev[-1] / tr) if tr > 1e-30 else 0.0
    norm_tr_frac = float(var_norm / tr) if tr > 1e-30 else 0.0

    if m >= 2:
        denom_sd = np.outer(sd_tot, sd_tot)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(denom_sd > 1e-30, c / denom_sd, np.nan)
        iu = np.triu_indices(m, 1)
        off = corr[iu]
        off = off[np.isfinite(off)]
        med_corr = float(np.median(off)) if off.size > 0 else float("nan")
    else:
        med_corr = float("nan")

    return {
        "norm_rel_sd": float(norm_rel_sd),
        "total_median_rel_sd": float(tot_med_rel),
        "shape_median_rel_sd": float(shp_med_rel),
        "norm_trace_frac": float(norm_tr_frac),
        "ev1_var_frac": float(ev1_frac),
        "median_offdiag_corr": float(med_corr),
    }
