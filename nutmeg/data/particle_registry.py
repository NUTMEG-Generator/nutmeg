"""Compatibility re-export of ParticleRegistry v2 from :mod:`nutmeg.physics.registry`."""
from __future__ import annotations

from pathlib import Path

from nutmeg.physics.registry import (
    FLAG_FIELDS,
    PARTICLE_PROPERTY_SCHEMA_V2,
    PARTICLE_PROPERTY_SCHEMA_V2_VERSION,
    PARTICLE_REGISTRY_V2_SCHEMA,
    PARTICLE_REGISTRY_V2_VERSION,
    PARTICLE_SIGNATURE_DATASETS,
    VALIDITY_FIELDS,
    ParticleRegistry,
    ParticleRegistryRecord,
    ParticleSignature,
    ParticleSignatureTable,
    build_particle_signature_table,
    canonical_hash,
    canonical_json,
    default_particle_registry_v2,
    dynamic_nucleus_signature,
    masses_for_pdgs_numpy,
    p4_from_pdg_p3_numpy,
    pack_bool_fields,
    particle_property_schema_v2,
    quantum_ledger_for_pdgs_numpy,
    signature_from_registry_record,
    unpack_bool_fields,
)

PARTICLE_REGISTRY_V2_PATH = Path(__file__).resolve().parent / "reference" / "particle_registry_v2.json"

__all__ = [
    "FLAG_FIELDS",
    "PARTICLE_PROPERTY_SCHEMA_V2",
    "PARTICLE_PROPERTY_SCHEMA_V2_VERSION",
    "PARTICLE_REGISTRY_V2_PATH",
    "PARTICLE_REGISTRY_V2_SCHEMA",
    "PARTICLE_REGISTRY_V2_VERSION",
    "PARTICLE_SIGNATURE_DATASETS",
    "VALIDITY_FIELDS",
    "ParticleRegistry",
    "ParticleRegistryRecord",
    "ParticleSignature",
    "ParticleSignatureTable",
    "build_particle_signature_table",
    "canonical_hash",
    "canonical_json",
    "default_particle_registry_v2",
    "dynamic_nucleus_signature",
    "masses_for_pdgs_numpy",
    "p4_from_pdg_p3_numpy",
    "pack_bool_fields",
    "particle_property_schema_v2",
    "quantum_ledger_for_pdgs_numpy",
    "signature_from_registry_record",
    "unpack_bool_fields",
]
