"""Unified vectorized neutrino-nucleus observables, selections, and fine-structure diagnostics."""
from __future__ import annotations

import importlib
from typing import Any

from .extract import (
    compute_event_observable,
    initial_lepton_p4,
    observables_from_arrays,
    projectile_energy_from_initial_arrays,
)
from .registry import (
    DEFAULT_PHYSICS_CONVENTION,
    OBSERVABLE_REGISTRY,
    OBSERVABLE_REGISTRY_FORMAT,
    ObservableDefinition,
    PhysicsConvention,
    canonical_observable_name,
    get_observable_definition,
    observable_registry_payload,
    observable_unit,
)
from .selections import (
    CutSpec,
    EventSummary,
    SelectionSpec,
    Thresholds,
    apply_cut,
    build_selection_mask,
    compute_event_summary,
    compute_event_summary_vectorized,
    filter_sample_projectile_target_flux,
    signal_mask,
)

_SUBMODULES = frozenset({"registry", "selections", "extract", "fine_structure"})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"nutmeg.observables.{name}")
    raise AttributeError(f"module 'nutmeg.observables' has no attribute {name!r}")


__all__ = [
    "CutSpec",
    "DEFAULT_PHYSICS_CONVENTION",
    "EventSummary",
    "OBSERVABLE_REGISTRY",
    "OBSERVABLE_REGISTRY_FORMAT",
    "ObservableDefinition",
    "PhysicsConvention",
    "SelectionSpec",
    "Thresholds",
    "apply_cut",
    "build_selection_mask",
    "canonical_observable_name",
    "compute_event_observable",
    "compute_event_summary",
    "compute_event_summary_vectorized",
    "filter_sample_projectile_target_flux",
    "fine_structure",
    "get_observable_definition",
    "initial_lepton_p4",
    "observable_registry_payload",
    "observable_unit",
    "observables_from_arrays",
    "projectile_energy_from_initial_arrays",
    "signal_mask",
]
