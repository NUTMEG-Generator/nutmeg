"""Model-agnostic mock experimental histogram dataset generation."""

import os
from pathlib import Path

_accepted_repo = os.environ.get("NUTMEG_ACCEPTED_REPO")
if _accepted_repo:
    _accepted_package = (
        Path(_accepted_repo).resolve() / "nutmeg/mockexp"
    )
    if not _accepted_package.is_dir():
        raise RuntimeError(
            "NUTMEG_ACCEPTED_REPO does not contain "
            f"nutmeg/mockexp: {_accepted_package}"
        )
    _accepted_package_text = str(_accepted_package)
    if _accepted_package_text not in __path__:
        __path__.append(_accepted_package_text)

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
