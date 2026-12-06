from __future__ import annotations

from .vocab import (
    DEFAULT_PROPERTIES_BY_NAME,
    default_allowed_final_species,
    default_species_table,
)

DEFAULT_PROPERTIES = DEFAULT_PROPERTIES_BY_NAME


def default_particle_properties() -> dict[str, dict[str, float]]:
    table = default_species_table()
    return {record.name: record.properties.to_dict() for record in table.records}


def default_allowed_particle_properties() -> dict[str, dict[str, float]]:
    table = default_species_table()
    allowed = default_allowed_final_species(table)
    return {
        table.decode_id(species_id): table.properties_for_id(species_id).to_dict()
        for species_id in allowed.species_ids
    }
