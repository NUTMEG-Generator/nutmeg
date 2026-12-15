"""Foundational physical constants, signed PDG predicates, nuclear tables, and Lorentz kinematics."""
from __future__ import annotations

import importlib
from typing import Any

from .constants import (
    APPROX_NUCLEON_MASS_GEV,
    ATOMIC_MASS_UNIT_GEV,
    CLOSURE_Q99_TOLERANCE_GEV,
    CM2_PER_GEV_MINUS2,
    CURRENT_METADATA_KEYS,
    DEFAULT_NUCLEON_MASS_GEV,
    ELECTRON_MASS_GEV,
    ETA_MASS_GEV,
    ETAP_MASS_GEV,
    GEV_MINUS2_TO_1E38_CM2,
    HBAR_C_GEV_FM,
    ISOSCALAR_NUCLEON_MASS_GEV,
    KAON_CHARGED_MASS_GEV,
    KAON_NEUTRAL_MASS_GEV,
    METADATA_TENSOR_KEYS,
    MUON_MASS_GEV,
    NEUTRON_MASS_GEV,
    OMEGA_MASS_GEV,
    PI0_MASS_GEV,
    PION_CHARGED_MASS_GEV,
    PROCESS_METADATA_KEYS,
    PROTON_MASS_GEV,
    REMNANT_ATOM_GROUND_TOLERANCE_GEV,
    TAU_MASS_GEV,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # pdg
    "CHARGED_LEPTON_BY_NEUTRINO": ("nutmeg.physics.pdg", "CHARGED_LEPTON_BY_NEUTRINO"),
    "CHARGED_LEPTON_PDGS": ("nutmeg.physics.pdg", "CHARGED_LEPTON_PDGS"),
    "DEFAULT_EXPECTED_PDG_BY_PROJECTILE": ("nutmeg.physics.pdg", "DEFAULT_EXPECTED_PDG_BY_PROJECTILE"),
    "KAON_PDGS": ("nutmeg.physics.pdg", "KAON_PDGS"),
    "LEPTON_PDGS": ("nutmeg.physics.pdg", "LEPTON_PDGS"),
    "NEUTRINO_PDGS": ("nutmeg.physics.pdg", "NEUTRINO_PDGS"),
    "PION_PDGS": ("nutmeg.physics.pdg", "PION_PDGS"),
    "charged_lepton_for_projectile": ("nutmeg.physics.pdg", "charged_lepton_for_projectile"),
    "is_charged_lepton": ("nutmeg.physics.pdg", "is_charged_lepton"),
    "is_charged_pion": ("nutmeg.physics.pdg", "is_charged_pion"),
    "is_kaon": ("nutmeg.physics.pdg", "is_kaon"),
    "is_lepton": ("nutmeg.physics.pdg", "is_lepton"),
    "is_neutrino": ("nutmeg.physics.pdg", "is_neutrino"),
    "is_neutron": ("nutmeg.physics.pdg", "is_neutron"),
    "is_photon": ("nutmeg.physics.pdg", "is_photon"),
    "is_pi0": ("nutmeg.physics.pdg", "is_pi0"),
    "is_pion": ("nutmeg.physics.pdg", "is_pion"),
    "is_proton": ("nutmeg.physics.pdg", "is_proton"),
    "particle_charge": ("nutmeg.physics.pdg", "particle_charge"),
    "particle_mass_gev": ("nutmeg.physics.pdg", "particle_mass_gev"),
    # nuclear
    "ELEMENT_SYMBOLS": ("nutmeg.physics.nuclear", "ELEMENT_SYMBOLS"),
    "ELEMENT_Z_BY_SYMBOL": ("nutmeg.physics.nuclear", "ELEMENT_Z_BY_SYMBOL"),
    "RemnantMassLookup": ("nutmeg.physics.nuclear", "RemnantMassLookup"),
    "default_nuclear_masses": ("nutmeg.physics.nuclear", "default_nuclear_masses"),
    "ground_state_nuclear_mass": ("nutmeg.physics.nuclear", "ground_state_nuclear_mass"),
    "ion_pdg_array_from_AZ": ("nutmeg.physics.nuclear", "ion_pdg_array_from_AZ"),
    "ion_pdg_array_to_AZ": ("nutmeg.physics.nuclear", "ion_pdg_array_to_AZ"),
    "ion_pdg_code_from_AZ": ("nutmeg.physics.nuclear", "ion_pdg_code_from_AZ"),
    "ion_pdg_code_to_AZ": ("nutmeg.physics.nuclear", "ion_pdg_code_to_AZ"),
    "ion_pdg_tensor_from_AZ": ("nutmeg.physics.nuclear", "ion_pdg_tensor_from_AZ"),
    "ion_pdg_tensor_to_AZ": ("nutmeg.physics.nuclear", "ion_pdg_tensor_to_AZ"),
    "load_ame2020_extrapolated_az": ("nutmeg.physics.nuclear", "load_ame2020_extrapolated_az"),
    "load_ame2020_nuclear_masses": ("nutmeg.physics.nuclear", "load_ame2020_nuclear_masses"),
    "lookup_remnant_ground_mass": ("nutmeg.physics.nuclear", "lookup_remnant_ground_mass"),
    "target_AZ_from_pdg": ("nutmeg.physics.nuclear", "target_AZ_from_pdg"),
    "target_label_from_AZ": ("nutmeg.physics.nuclear", "target_label_from_AZ"),
    "target_label_from_pdg": ("nutmeg.physics.nuclear", "target_label_from_pdg"),
    "target_pdg_from_label": ("nutmeg.physics.nuclear", "target_pdg_from_label"),
    # registry
    "ParticleRegistry": ("nutmeg.physics.registry", "ParticleRegistry"),
    "ParticleRegistryRecord": ("nutmeg.physics.registry", "ParticleRegistryRecord"),
    "ParticleSignature": ("nutmeg.physics.registry", "ParticleSignature"),
    "ParticleSignatureTable": ("nutmeg.physics.registry", "ParticleSignatureTable"),
    "build_particle_signature_table": ("nutmeg.physics.registry", "build_particle_signature_table"),
    "default_particle_registry_v2": ("nutmeg.physics.registry", "default_particle_registry_v2"),
    "masses_for_pdgs_numpy": ("nutmeg.physics.registry", "masses_for_pdgs_numpy"),
    "p4_from_pdg_p3_numpy": ("nutmeg.physics.registry", "p4_from_pdg_p3_numpy"),
    "quantum_ledger_for_pdgs_numpy": ("nutmeg.physics.registry", "quantum_ledger_for_pdgs_numpy"),
    # lorentz
    "EnergyScaleSolution": ("nutmeg.physics.lorentz", "EnergyScaleSolution"),
    "LorentzBoostResult": ("nutmeg.physics.lorentz", "LorentzBoostResult"),
    "LorentzBoostResultNumpy": ("nutmeg.physics.lorentz", "LorentzBoostResultNumpy"),
    "boost_from_rest_frame": ("nutmeg.physics.lorentz", "boost_from_rest_frame"),
    "boost_from_rest_frame_numpy": ("nutmeg.physics.lorentz", "boost_from_rest_frame_numpy"),
    "boost_to_rest_frame": ("nutmeg.physics.lorentz", "boost_to_rest_frame"),
    "boost_to_rest_frame_numpy": ("nutmeg.physics.lorentz", "boost_to_rest_frame_numpy"),
    "rotationless_lorentz_boost": ("nutmeg.physics.lorentz", "rotationless_lorentz_boost"),
    "rotationless_lorentz_boost_numpy": ("nutmeg.physics.lorentz", "rotationless_lorentz_boost_numpy"),
    "solve_common_energy_scale": ("nutmeg.physics.lorentz", "solve_common_energy_scale"),
    # kinematics
    "compute_tki": ("nutmeg.physics.kinematics", "compute_tki"),
    "cos_theta": ("nutmeg.physics.kinematics", "cos_theta"),
    "delta_alpha_t": ("nutmeg.physics.kinematics", "delta_alpha_t"),
    "delta_phi_t": ("nutmeg.physics.kinematics", "delta_phi_t"),
    "delta_pt": ("nutmeg.physics.kinematics", "delta_pt"),
    "inelasticity_y": ("nutmeg.physics.kinematics", "inelasticity_y"),
    "invariant_mass": ("nutmeg.physics.kinematics", "invariant_mass"),
    "kinetic_energy": ("nutmeg.physics.kinematics", "kinetic_energy"),
    "omega": ("nutmeg.physics.kinematics", "omega"),
    "p_mag": ("nutmeg.physics.kinematics", "p_mag"),
    "pt": ("nutmeg.physics.kinematics", "pt"),
    "q2_leptonic": ("nutmeg.physics.kinematics", "q2_leptonic"),
    "q3": ("nutmeg.physics.kinematics", "q3"),
    "q_vector": ("nutmeg.physics.kinematics", "q_vector"),
    "theta": ("nutmeg.physics.kinematics", "theta"),
    "w_leptonic": ("nutmeg.physics.kinematics", "w_leptonic"),
    "x_bjorken": ("nutmeg.physics.kinematics", "x_bjorken"),
}

_SUBMODULES = frozenset({"constants", "pdg", "nuclear", "registry", "lorentz", "kinematics"})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"nutmeg.physics.{name}")
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module 'nutmeg.physics' has no attribute {name!r}")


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
    *sorted(_LAZY_EXPORTS),
]
