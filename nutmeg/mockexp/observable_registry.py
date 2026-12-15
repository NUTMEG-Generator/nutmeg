"""Compatibility re-export of observable registry from :mod:`nutmeg.observables.registry`."""
from __future__ import annotations

from nutmeg.observables.registry import (
    OBSERVABLE_REGISTRY,
    OBSERVABLE_REGISTRY_FORMAT,
    ObservableDefinition,
    canonical_observable_name,
    get_observable_definition,
    observable_registry_payload,
)

__all__ = [
    "OBSERVABLE_REGISTRY",
    "OBSERVABLE_REGISTRY_FORMAT",
    "ObservableDefinition",
    "canonical_observable_name",
    "get_observable_definition",
    "observable_registry_payload",
]
