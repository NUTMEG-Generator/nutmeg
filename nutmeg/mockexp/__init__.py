"""Model-agnostic mock experimental histogram dataset generation."""
from __future__ import annotations

from .electron_data import import_electron_scattering_table
from .electron_scattering import (
    generate_electron_scattering_bank,
    load_electron_scattering_bank,
)
from .generator import generate_mock_dataset
from .schema import GeneratorConfig, InputSampleSpec, MeasurementSpec

__all__ = [
    "GeneratorConfig",
    "InputSampleSpec",
    "MeasurementSpec",
    "generate_electron_scattering_bank",
    "generate_mock_dataset",
    "import_electron_scattering_table",
    "load_electron_scattering_bank",
]
