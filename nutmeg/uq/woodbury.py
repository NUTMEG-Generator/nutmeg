"""Backward-compatible re-export of Woodbury profiling primitives from ``nutmeg.uq.linalg``."""
from __future__ import annotations

from nutmeg.uq.linalg import (
    EquilibratedPartitionedWoodbury,
    WoodburyProfile,
    _extract_partition_eigenfactors,
    build_opaque_woodbury_from_split,
    build_opaque_woodbury_from_total,
    build_partitioned_woodbury_from_split,
    build_woodbury_nonlin_lowrank_profile,
    build_woodbury_profile,
    classify_susceptibility,
    estimate_nonlinear_det_cov,
    extract_lowrank_nonlin_factors,
    extract_partition_eigenfactors,
    mc_var_scale_from_bank,
    profile_summary,
    regularize_stat_cov,
    unclipped_signed_percentile_interval,
)

__all__ = [
    "EquilibratedPartitionedWoodbury",
    "WoodburyProfile",
    "_extract_partition_eigenfactors",
    "build_opaque_woodbury_from_split",
    "build_opaque_woodbury_from_total",
    "build_partitioned_woodbury_from_split",
    "build_woodbury_nonlin_lowrank_profile",
    "build_woodbury_profile",
    "classify_susceptibility",
    "estimate_nonlinear_det_cov",
    "extract_lowrank_nonlin_factors",
    "extract_partition_eigenfactors",
    "mc_var_scale_from_bank",
    "profile_summary",
    "regularize_stat_cov",
    "unclipped_signed_percentile_interval",
]
