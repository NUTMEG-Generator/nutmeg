from __future__ import annotations

import numpy as np

from .nuclear_pdg import ion_pdg_code_to_AZ
from .remnant import ground_state_nuclear_mass
from .vocab import DYNAMIC_NUCLEUS, SpeciesTable, make_dynamic_nucleus_properties


def map_pdg_to_species_id(values: np.ndarray, species: SpeciesTable) -> np.ndarray:
    pdgs = np.asarray(values, dtype=np.int64)
    out = np.empty(pdgs.shape, dtype=np.int64)
    for pdg in np.unique(pdgs):
        out[pdgs == int(pdg)] = int(species.encode_pdg(int(pdg)))
    return out


def encoded_properties_for_pdgs(
    values: np.ndarray,
    species: SpeciesTable,
    species_ids: np.ndarray | None = None,
) -> np.ndarray:
    pdgs = np.asarray(values, dtype=np.int64)
    ids = map_pdg_to_species_id(pdgs, species) if species_ids is None else np.asarray(species_ids, dtype=np.int64)
    base = species.encoded_property_tensor().numpy().astype(np.float32)
    out = base[ids].copy()
    dynamic_id = int(species.encode_name(DYNAMIC_NUCLEUS))
    dynamic_pdgs = np.unique(pdgs[ids == dynamic_id])
    for pdg in dynamic_pdgs:
        az = ion_pdg_code_to_AZ(int(pdg))
        if az is None:
            continue
        A, Z = az
        try:
            mass = ground_state_nuclear_mass(A, Z)
        except KeyError:
            mass = ground_state_nuclear_mass(A, Z, allow_approximation=True)
        encoded = np.asarray(
            make_dynamic_nucleus_properties(A, Z, mass).encoded(
                schema_version=species.property_schema_version
            ),
            dtype=np.float32,
        )
        out[pdgs == int(pdg)] = encoded
    return out
