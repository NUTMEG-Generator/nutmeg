"""Public pipeline for adapting pretrained NUTMEG generators to experimental cross-section releases.

Supports both built-in published measurements (MicroBooNE, T2K ND280, MINERvA LE)
and arbitrary user-provided experimental datasets via :class:`CustomExperimentalRelease`.
"""
from __future__ import annotations

from nutmeg.adapt.pipeline import (
    AdaptationConfig,
    AdaptationResult,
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

__all__ = [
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
