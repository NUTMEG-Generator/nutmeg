"""Evaluation observable extraction backed by 545-species :mod:`nutmeg.physics` and :mod:`nutmeg.observables`."""
from __future__ import annotations

from nutmeg.data.vocab import particle_registry_v2_species_table
from nutmeg.observables.extract import (
    MOCKEXP_NOMINAL_THRESHOLDS,
    observables_from_arrays,
    projectile_energy_from_initial_arrays,
)
from nutmeg.observables.extract import (
    projectile_energy_from_initial_arrays as _projectile_energy_from_initial_arrays,
)
from nutmeg.physics.constants import (
    CLOSURE_Q99_TOLERANCE_GEV,
    GEV_MINUS2_TO_1E38_CM2,
    PROCESS_METADATA_KEYS,
    REMNANT_ATOM_GROUND_TOLERANCE_GEV,
)
from nutmeg.physics.constants import (
    PROTON_MASS_GEV as NUCLEON_MASS_GEV,
)
from nutmeg.physics.nuclear import (
    ELEMENT_SYMBOLS,
    ELEMENT_Z_BY_SYMBOL,
    target_AZ_from_pdg,
    target_label_from_pdg,
    target_pdg_from_label,
)
from nutmeg.physics.pdg import (
    BEAM_LEPTON_ABS_PDGS,
    CHARGED_LEPTON_BY_NEUTRINO,
    CHARGED_LEPTON_PDGS,
    LEPTON_PDGS,
    NEUTRINO_PDGS,
)
from nutmeg.physics.pdg import (
    KAON_PDGS as KAONS,
)
from nutmeg.physics.pdg import (
    NEUTRON_PDG as NEUTRON,
)
from nutmeg.physics.pdg import (
    OTHER_PDG as OTHER,
)
from nutmeg.physics.pdg import (
    PHOTON_PDG as GAMMA,
)
from nutmeg.physics.pdg import (
    PION_PDGS as PIONS,
)
from nutmeg.physics.pdg import (
    PROTON_PDG as PROTON,
)
from nutmeg.physics.registry import (
    masses_for_pdgs_numpy as _mass_for_pdgs,
)
from nutmeg.physics.registry import (
    p4_from_pdg_p3_numpy,
    quantum_ledger_for_pdgs_numpy,
)


def _properties_by_pdg() -> dict[int, dict[str, float]]:
    """Return 545-species ParticleRegistry v2 property dictionaries indexed by signed PDG."""
    table = particle_registry_v2_species_table()
    props: dict[int, dict[str, float]] = {}
    for record in table.records:
        if record.name == "DYNAMIC_NUCLEUS":
            continue
        props[int(record.pdg)] = record.properties.to_dict()
    return props


PDG_PROPERTIES = _properties_by_pdg()


def _quantum_for_pdgs(pdgs):
    charge, baryon, lep_e, lep_mu, lep_tau, _known = quantum_ledger_for_pdgs_numpy(pdgs)
    return charge, baryon, lep_e, lep_mu, lep_tau


def _known_charge_baryon_mask(pdgs):
    return quantum_ledger_for_pdgs_numpy(pdgs)[5]


__all__ = [
    "BEAM_LEPTON_ABS_PDGS",
    "CHARGED_LEPTON_BY_NEUTRINO",
    "CHARGED_LEPTON_PDGS",
    "CLOSURE_Q99_TOLERANCE_GEV",
    "ELEMENT_SYMBOLS",
    "ELEMENT_Z_BY_SYMBOL",
    "GAMMA",
    "GEV_MINUS2_TO_1E38_CM2",
    "KAONS",
    "LEPTON_PDGS",
    "MOCKEXP_NOMINAL_THRESHOLDS",
    "NEUTRINO_PDGS",
    "NEUTRON",
    "NUCLEON_MASS_GEV",
    "OTHER",
    "PDG_PROPERTIES",
    "PIONS",
    "PROCESS_METADATA_KEYS",
    "PROTON",
    "REMNANT_ATOM_GROUND_TOLERANCE_GEV",
    "_known_charge_baryon_mask",
    "_mass_for_pdgs",
    "_projectile_energy_from_initial_arrays",
    "_properties_by_pdg",
    "_quantum_for_pdgs",
    "observables_from_arrays",
    "p4_from_pdg_p3_numpy",
    "projectile_energy_from_initial_arrays",
    "target_AZ_from_pdg",
    "target_label_from_pdg",
    "target_pdg_from_label",
]
