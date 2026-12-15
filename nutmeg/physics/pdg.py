"""Signed PDG particle codes, predicates, and projectile-to-lepton continuation maps."""
from __future__ import annotations

import numpy as np

from .constants import (
    ELECTRON_MASS_GEV,
    KAON_CHARGED_MASS_GEV,
    KAON_NEUTRAL_MASS_GEV,
    MUON_MASS_GEV,
    NEUTRON_MASS_GEV,
    PI0_MASS_GEV,
    PION_CHARGED_MASS_GEV,
    PROTON_MASS_GEV,
    TAU_MASS_GEV,
)

PROTON_PDG: int = 2212
ANTIPROTON_PDG: int = -2212
NEUTRON_PDG: int = 2112
ANTINEUTRON_PDG: int = -2112
PHOTON_PDG: int = 22
PI_PLUS_PDG: int = 211
PI_MINUS_PDG: int = -211
PI0_PDG: int = 111
OTHER_PDG: int = 999999999

NEUTRINO_PDGS: frozenset[int] = frozenset({12, -12, 14, -14, 16, -16})
CHARGED_LEPTON_PDGS: frozenset[int] = frozenset({11, -11, 13, -13, 15, -15})
LEPTON_PDGS: frozenset[int] = NEUTRINO_PDGS | CHARGED_LEPTON_PDGS
BEAM_LEPTON_ABS_PDGS: frozenset[int] = frozenset({11, 12, 13, 14, 15, 16})

PION_PDGS: frozenset[int] = frozenset({211, -211, 111})
KAON_PDGS: frozenset[int] = frozenset({321, -321, 311, -311, 130, 310})

CHARGED_LEPTON_BY_NEUTRINO: dict[int, int] = {
    12: 11,
    -12: -11,
    14: 13,
    -14: -13,
    16: 15,
    -16: -15,
}

DEFAULT_EXPECTED_PDG_BY_PROJECTILE: dict[int, int] = {
    11: 11,
    -11: -11,
    13: 13,
    -13: -13,
    15: 15,
    -15: -15,
    **CHARGED_LEPTON_BY_NEUTRINO,
}

# Fast fallback mass dictionary for common species; full 545-species + AME2020
# resolution goes through particle_mass_gev().
PDG_MASS_GEV: dict[int, float] = {
    11: ELECTRON_MASS_GEV,
    12: 0.0,
    13: MUON_MASS_GEV,
    14: 0.0,
    15: TAU_MASS_GEV,
    16: 0.0,
    22: 0.0,
    111: PI0_MASS_GEV,
    211: PION_CHARGED_MASS_GEV,
    130: KAON_NEUTRAL_MASS_GEV,
    310: KAON_NEUTRAL_MASS_GEV,
    311: KAON_NEUTRAL_MASS_GEV,
    321: KAON_CHARGED_MASS_GEV,
    2112: NEUTRON_MASS_GEV,
    2212: PROTON_MASS_GEV,
}


def abs_pdg(pdg: int) -> int:
    return abs(int(pdg))


def is_neutrino(pdg: int) -> bool:
    return int(pdg) in NEUTRINO_PDGS


def is_charged_lepton(pdg: int) -> bool:
    return int(pdg) in CHARGED_LEPTON_PDGS


def is_lepton(pdg: int) -> bool:
    return int(pdg) in LEPTON_PDGS


def is_electron_or_positron(pdg: int) -> bool:
    return abs_pdg(pdg) == 11


def is_muon_or_antimuon(pdg: int) -> bool:
    return abs_pdg(pdg) == 13


def is_tau_or_antitau(pdg: int) -> bool:
    return abs_pdg(pdg) == 15


def is_proton(pdg: int | np.ndarray) -> bool | np.ndarray:
    """Strictly signed proton predicate (rejects antiproton -2212)."""
    if isinstance(pdg, np.ndarray):
        return pdg == PROTON_PDG
    return int(pdg) == PROTON_PDG


def is_antiproton(pdg: int | np.ndarray) -> bool | np.ndarray:
    if isinstance(pdg, np.ndarray):
        return pdg == ANTIPROTON_PDG
    return int(pdg) == ANTIPROTON_PDG


def is_neutron(pdg: int | np.ndarray) -> bool | np.ndarray:
    """Strictly signed neutron predicate (rejects antineutron -2112)."""
    if isinstance(pdg, np.ndarray):
        return pdg == NEUTRON_PDG
    return int(pdg) == NEUTRON_PDG


def is_antineutron(pdg: int | np.ndarray) -> bool | np.ndarray:
    if isinstance(pdg, np.ndarray):
        return pdg == ANTINEUTRON_PDG
    return int(pdg) == ANTINEUTRON_PDG


def is_nucleon(pdg: int) -> bool:
    return int(pdg) in {PROTON_PDG, NEUTRON_PDG}


def is_antinucleon(pdg: int) -> bool:
    return int(pdg) in {ANTIPROTON_PDG, ANTINEUTRON_PDG}


def is_charged_pion(pdg: int) -> bool:
    return int(pdg) in {PI_PLUS_PDG, PI_MINUS_PDG}


def is_pi0(pdg: int) -> bool:
    return int(pdg) == PI0_PDG


def is_pion(pdg: int) -> bool:
    return int(pdg) in PION_PDGS


def is_photon(pdg: int) -> bool:
    return int(pdg) == PHOTON_PDG


def is_kaon(pdg: int) -> bool:
    return int(pdg) in KAON_PDGS


def charged_lepton_for_projectile(projectile_pdg: int) -> int | None:
    """Return the primary outgoing charged-lepton PDG for a lepton/neutrino projectile.

    Covers all three neutrino flavors (including nu_tau / anti_nu_tau -> +-15)
    and all three charged-lepton projectiles (e+-, mu+-, tau+- -> self).
    Returns ``None`` for non-leptonic projectiles.
    """
    return DEFAULT_EXPECTED_PDG_BY_PROJECTILE.get(int(projectile_pdg))


def continuation_pdgs_for_beam(beam_pdg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(charged_continuation_pdg, neutral_continuation_pdg)`` arrays for beam PDGs."""
    beam = np.asarray(beam_pdg, dtype=np.int64)
    charged = np.zeros(beam.shape, dtype=np.int64)
    neutral = np.zeros(beam.shape, dtype=np.int64)
    for pdg in np.unique(beam):
        value = int(pdg)
        mask = beam == value
        if value in NEUTRINO_PDGS:
            charged[mask] = int(CHARGED_LEPTON_BY_NEUTRINO[value])
            neutral[mask] = value
        elif value in CHARGED_LEPTON_PDGS:
            charged[mask] = value
    return charged, neutral


def particle_mass_gev(pdg: int) -> float:
    """Resolve signed PDG mass [GeV] from ParticleRegistry v2 or AME2020 nuclear masses."""
    code = int(pdg)
    if code == 0:
        return 0.0
    from .nuclear import ground_state_nuclear_mass, ion_pdg_code_to_AZ
    from .registry import default_particle_registry_v2

    record = default_particle_registry_v2().record_for_pdg(code)
    if record is not None:
        return float(record.nominal_mass_GeV)
    az = ion_pdg_code_to_AZ(code)
    if az is not None:
        return float(ground_state_nuclear_mass(az[0], az[1], allow_approximation=True))
    return float(PDG_MASS_GEV.get(abs(code), 0.0))


def particle_charge(pdg: int) -> int | float:
    """Resolve signed electric charge (in units of e) from ParticleRegistry v2 or ion Z."""
    code = int(pdg)
    if code == 0:
        return 0
    from .nuclear import ion_pdg_code_to_AZ
    from .registry import default_particle_registry_v2

    record = default_particle_registry_v2().record_for_pdg(code)
    if record is not None:
        if record.charge_3 % 3 == 0:
            return int(record.charge_3 // 3)
        return float(record.charge_e)
    az = ion_pdg_code_to_AZ(code)
    if az is not None:
        sign = -1 if code < 0 else 1
        return int(sign * az[1])
    return 0


__all__ = [
    "ANTINEUTRON_PDG",
    "ANTIPROTON_PDG",
    "BEAM_LEPTON_ABS_PDGS",
    "CHARGED_LEPTON_BY_NEUTRINO",
    "CHARGED_LEPTON_PDGS",
    "DEFAULT_EXPECTED_PDG_BY_PROJECTILE",
    "KAON_PDGS",
    "LEPTON_PDGS",
    "NEUTRINO_PDGS",
    "NEUTRON_PDG",
    "OTHER_PDG",
    "PDG_MASS_GEV",
    "PHOTON_PDG",
    "PI0_PDG",
    "PION_PDGS",
    "PI_MINUS_PDG",
    "PI_PLUS_PDG",
    "PROTON_PDG",
    "abs_pdg",
    "charged_lepton_for_projectile",
    "continuation_pdgs_for_beam",
    "is_antineutron",
    "is_antinucleon",
    "is_antiproton",
    "is_charged_lepton",
    "is_charged_pion",
    "is_electron_or_positron",
    "is_kaon",
    "is_lepton",
    "is_muon_or_antimuon",
    "is_neutrino",
    "is_neutron",
    "is_nucleon",
    "is_photon",
    "is_pi0",
    "is_pion",
    "is_proton",
    "is_tau_or_antitau",
    "particle_charge",
    "particle_mass_gev",
]
