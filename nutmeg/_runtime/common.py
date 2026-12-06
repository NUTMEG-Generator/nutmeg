"""Minimal runtime helper shim replacing legacy test21c/common.py."""
from __future__ import annotations

from nutmeg._runtime import t21c  # noqa: F401
from nutmeg._runtime._brc.full_event_cm_angular_chart import (
    direction_from_mercator,
    mercator_from_direction,
)
from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context

__all__ = ["t21c", "scalar_context", "mercator_from_direction", "direction_from_mercator"]
