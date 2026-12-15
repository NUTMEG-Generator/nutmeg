"""Public pipeline for adapting pretrained multi-channel NUTMEG generators to experimental data releases.

Supports all 8 built-in published measurements (MicroBooNE, T2K ND280, MINERvA LE via
:mod:`nutmeg.experiments`), user-provided datasets (:class:`CustomExperimentalRelease`),
Stage-1 ``z'`` screening / spherical BMA (:mod:`nutmeg.adapt.screening`), Stage-2/3
Woodbury Gauss-Newton + LoRA / full-weight neural adaptation (:mod:`nutmeg.adapt.solver`),
and broadband soft-theory guardrails (:mod:`nutmeg.adapt.theory`).
"""
from __future__ import annotations

import importlib
from typing import Any

from nutmeg.adapt.config import AdaptationConfig, AdaptationResult
from nutmeg.adapt.pipeline import (
    adapt_to_experimental_release,
    evaluate_events_on_release,
    run_offline_adaptation_demo,
)
from nutmeg.adapt.releases import (
    BUILTIN_RELEASES,
    CustomExperimentalRelease,
    ExperimentalReleaseInfo,
    LoadedExperimentalRelease,
    describe_release,
    list_builtin_releases,
    load_experimental_release,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # screening
    "DistinctFamilySelectionResult": ("nutmeg.adapt.screening", "DistinctFamilySelectionResult"),
    "SphericalBMABarycenterResult": ("nutmeg.adapt.screening", "SphericalBMABarycenterResult"),
    "Stage2ScreenCandidate": ("nutmeg.adapt.screening", "Stage2ScreenCandidate"),
    "compute_spherical_bma_barycenter": ("nutmeg.adapt.screening", "compute_spherical_bma_barycenter"),
    "compute_stage1_local_bma_weights": ("nutmeg.adapt.screening", "compute_stage1_local_bma_weights"),
    "compute_stage2_penalized_objective": ("nutmeg.adapt.screening", "compute_stage2_penalized_objective"),
    "decompose_rank1_norm_vs_shape_t1": ("nutmeg.adapt.screening", "decompose_rank1_norm_vs_shape_t1"),
    "infer_world_family": ("nutmeg.adapt.screening", "infer_world_family"),
    "rank_stage2_screen_candidates": ("nutmeg.adapt.screening", "rank_stage2_screen_candidates"),
    "select_distinct_family_starts": ("nutmeg.adapt.screening", "select_distinct_family_starts"),
    "verify_t1_discrete_world_invariance": ("nutmeg.adapt.screening", "verify_t1_discrete_world_invariance"),
    # solver
    "DisjointP0AuditBank": ("nutmeg.adapt.solver", "DisjointP0AuditBank"),
    "DualNucleusDisjointP0AuditBank": ("nutmeg.adapt.solver", "DualNucleusDisjointP0AuditBank"),
    "NeuralEventShiftScorer": ("nutmeg.adapt.solver", "NeuralEventShiftScorer"),
    "PerNucleusRateConfig": ("nutmeg.adapt.solver", "PerNucleusRateConfig"),
    "RATE_SHIFT_MODES": ("nutmeg.adapt.solver", "RATE_SHIFT_MODES"),
    "fixed_base_kl_stats": ("nutmeg.adapt.solver", "fixed_base_kl_stats"),
    "is_step_kl": ("nutmeg.adapt.solver", "is_step_kl"),
    "solve_cross_nucleus_xi_gn_step": ("nutmeg.adapt.solver", "solve_cross_nucleus_xi_gn_step"),
    "solve_regularized_woodbury_gn_step": ("nutmeg.adapt.solver", "solve_regularized_woodbury_gn_step"),
    # theory
    "Stage23RuntimeTheoryHook": ("nutmeg.adapt.theory", "Stage23RuntimeTheoryHook"),
    "Stage23TheoryAdapter": ("nutmeg.adapt.theory", "Stage23TheoryAdapter"),
    "TheoryConstrained112DSolver": ("nutmeg.adapt.theory", "TheoryConstrained112DSolver"),
    "TheoryRecipeSpec": ("nutmeg.adapt.theory", "TheoryRecipeSpec"),
    "add_theory_adaptation_cli_args": ("nutmeg.adapt.theory", "add_theory_adaptation_cli_args"),
    "build_3block_orthogonal_whitener": ("nutmeg.adapt.theory", "build_3block_orthogonal_whitener"),
    "build_default_stage23_theory_adapter": ("nutmeg.adapt.theory", "build_default_stage23_theory_adapter"),
    "get_recipe": ("nutmeg.adapt.theory", "get_recipe"),
    "list_recipes": ("nutmeg.adapt.theory", "list_recipes"),
    "resolve_adaptation_theory_recipe": ("nutmeg.adapt.theory", "resolve_adaptation_theory_recipe"),
}

__all__ = sorted(
    [
        "AdaptationConfig",
        "AdaptationResult",
        "BUILTIN_RELEASES",
        "CustomExperimentalRelease",
        "ExperimentalReleaseInfo",
        "LoadedExperimentalRelease",
        "adapt_to_experimental_release",
        "describe_release",
        "evaluate_events_on_release",
        "list_builtin_releases",
        "load_experimental_release",
        "run_offline_adaptation_demo",
    ]
    + list(_LAZY_EXPORTS.keys())
)


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(spec[0])
    val = getattr(mod, spec[1])
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
