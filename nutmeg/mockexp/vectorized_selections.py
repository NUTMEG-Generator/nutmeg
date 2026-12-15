"""Vectorized event-summary engine delegated to :mod:`nutmeg.observables.selections`."""
from __future__ import annotations

from nutmeg.observables.selections import EventSummary, compute_event_summary_vectorized

__all__ = [
    "EventSummary",
    "compute_event_summary_vectorized",
]
