"""Lightweight lepton-continuation and process-metadata constants (zero torch dependency)."""
from __future__ import annotations

from nutmeg.physics.constants import (
    CURRENT_METADATA_KEYS,
    METADATA_TENSOR_KEYS,
    PROCESS_METADATA_KEYS,
)
from nutmeg.physics.pdg import (
    CHARGED_LEPTON_BY_NEUTRINO,
    CHARGED_LEPTON_PDGS,
    DEFAULT_EXPECTED_PDG_BY_PROJECTILE,
    LEPTON_PDGS,
    NEUTRINO_PDGS,
    continuation_pdgs_for_beam,
)

__all__ = [
    "CHARGED_LEPTON_BY_NEUTRINO",
    "CHARGED_LEPTON_PDGS",
    "CURRENT_METADATA_KEYS",
    "DEFAULT_EXPECTED_PDG_BY_PROJECTILE",
    "LEPTON_PDGS",
    "METADATA_TENSOR_KEYS",
    "NEUTRINO_PDGS",
    "PROCESS_METADATA_KEYS",
    "continuation_pdgs_for_beam",
]
