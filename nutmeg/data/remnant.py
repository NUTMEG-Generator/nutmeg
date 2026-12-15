"""Nuclear mass and remnant ground-state lookups delegated to :mod:`nutmeg.physics.nuclear`."""
from __future__ import annotations

from pathlib import Path

from nutmeg.physics.nuclear import (
    DEFAULT_NUCLEAR_MASSES,
    FALLBACK_NUCLEAR_MASSES,
    RemnantMassLookup,
    default_nuclear_masses,
    ground_state_nuclear_mass,
    ion_pdg_code_to_AZ,
    load_ame2020_extrapolated_az,
    load_ame2020_nuclear_masses,
    lookup_remnant_ground_mass,
    nuclear_mass_key,
    nuclear_masses_to_json,
    parse_nuclear_mass_key,
)

from .vocab import SpeciesProperties, make_dynamic_nucleus_properties

AME2020_NUCLEAR_MASS_PATH = (
    Path(__file__).resolve().parent / "reference" / "ame2020" / "nuclear_masses_ame2020.json"
)


def dynamic_nucleus_properties(A: int, Z: int, mass_GeV: float) -> SpeciesProperties:
    return make_dynamic_nucleus_properties(A, Z, mass_GeV)


__all__ = [
    "AME2020_NUCLEAR_MASS_PATH",
    "DEFAULT_NUCLEAR_MASSES",
    "FALLBACK_NUCLEAR_MASSES",
    "RemnantMassLookup",
    "default_nuclear_masses",
    "dynamic_nucleus_properties",
    "ground_state_nuclear_mass",
    "ion_pdg_code_to_AZ",
    "load_ame2020_extrapolated_az",
    "load_ame2020_nuclear_masses",
    "lookup_remnant_ground_mass",
    "nuclear_mass_key",
    "nuclear_masses_to_json",
    "parse_nuclear_mass_key",
]
