"""Fundamental physical constants, CODATA/PDG/AME2020 masses, and unit conversions."""
from __future__ import annotations

# Lepton masses [GeV] (PDG / CODATA)
ELECTRON_MASS_GEV: float = 0.00051099895
MUON_MASS_GEV: float = 0.1056583755
TAU_MASS_GEV: float = 1.77686

# Light meson masses [GeV] (PDG)
PI0_MASS_GEV: float = 0.1349768
PION_CHARGED_MASS_GEV: float = 0.13957039
KAON_CHARGED_MASS_GEV: float = 0.493677
KAON_NEUTRAL_MASS_GEV: float = 0.497611
ETA_MASS_GEV: float = 0.547862
OMEGA_MASS_GEV: float = 0.78266
ETAP_MASS_GEV: float = 0.95778

# Nucleon and nuclear masses [GeV] (AME2020 exact ground-state nuclear table)
PROTON_MASS_GEV: float = 0.9382720745342353
NEUTRON_MASS_GEV: float = 0.9395654204788153
ISOSCALAR_NUCLEON_MASS_GEV: float = 0.5 * (PROTON_MASS_GEV + NEUTRON_MASS_GEV)
DEFAULT_NUCLEON_MASS_GEV: float = ISOSCALAR_NUCLEON_MASS_GEV
ATOMIC_MASS_UNIT_GEV: float = 0.93149410242
APPROX_NUCLEON_MASS_GEV: float = 0.9315

# Natural-unit cross-section conversions: (hbar * c)^2
HBAR_C_GEV_FM: float = 0.1973269804
CM2_PER_GEV_MINUS2: float = 0.3893793721e-27
GEV_MINUS2_TO_1E38_CM2: float = CM2_PER_GEV_MINUS2 / 1.0e-38

# Process metadata flag keys shared across HDF5 schemas and evaluation
PROCESS_METADATA_KEYS: tuple[str, ...] = ("em", "cc", "nc", "qel", "mec", "res", "dis", "coh")
CURRENT_METADATA_KEYS: tuple[str, ...] = ("em", "cc", "nc")
METADATA_TENSOR_KEYS: tuple[str, ...] = tuple(f"metadata_{key}" for key in PROCESS_METADATA_KEYS)

# Conservation & closure tolerances [GeV]
REMNANT_ATOM_GROUND_TOLERANCE_GEV: float = 2.0e-4
CLOSURE_Q99_TOLERANCE_GEV: float = 1.0e-4

__all__ = [
    "APPROX_NUCLEON_MASS_GEV",
    "ATOMIC_MASS_UNIT_GEV",
    "CLOSURE_Q99_TOLERANCE_GEV",
    "CM2_PER_GEV_MINUS2",
    "CURRENT_METADATA_KEYS",
    "DEFAULT_NUCLEON_MASS_GEV",
    "ELECTRON_MASS_GEV",
    "ETAP_MASS_GEV",
    "ETA_MASS_GEV",
    "GEV_MINUS2_TO_1E38_CM2",
    "HBAR_C_GEV_FM",
    "ISOSCALAR_NUCLEON_MASS_GEV",
    "KAON_CHARGED_MASS_GEV",
    "KAON_NEUTRAL_MASS_GEV",
    "METADATA_TENSOR_KEYS",
    "MUON_MASS_GEV",
    "NEUTRON_MASS_GEV",
    "OMEGA_MASS_GEV",
    "PI0_MASS_GEV",
    "PION_CHARGED_MASS_GEV",
    "PROCESS_METADATA_KEYS",
    "PROTON_MASS_GEV",
    "REMNANT_ATOM_GROUND_TOLERANCE_GEV",
    "TAU_MASS_GEV",
]
