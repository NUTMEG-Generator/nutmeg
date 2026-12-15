"""Mock-experiment observable evaluation delegated to :mod:`nutmeg.observables`."""
from __future__ import annotations

import numpy as np

from nutmeg.observables.extract import compute_event_observable, initial_lepton_p4
from nutmeg.observables.registry import observable_unit
from nutmeg.observables.selections import EventSummary

from .event_table import EventData


def compute_observable(data: EventData, summary: EventSummary, name: str) -> np.ndarray:
    return compute_event_observable(data, summary, name)


__all__ = [
    "compute_observable",
    "initial_lepton_p4",
    "observable_unit",
]
