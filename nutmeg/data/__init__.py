"""Data contracts, nuclear tables, and generator-to-HDF5 converters for NUTMEG."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ConversionOptions": ("nutmeg.data.gst", "ConversionOptions"),
    "GstPreprocessConfig": ("nutmeg.data.gst", "GstPreprocessConfig"),
    "gst_files": ("nutmeg.data.gst", "gst_files"),
    "write_gst_hdf5_splits": ("nutmeg.data.gst", "write_gst_hdf5_splits"),
    "audit_h5_tree": ("nutmeg.data.h5_contract", "audit_h5_tree"),
    "read_h5_contract": ("nutmeg.data.h5_contract", "read_h5_contract"),
    "stamp_h5_contract": ("nutmeg.data.h5_contract", "stamp_h5_contract"),
    "validate_h5_contract": ("nutmeg.data.h5_contract", "validate_h5_contract"),
    "tensor_table_to_h5_arrays": ("nutmeg.data.h5_writer", "tensor_table_to_h5_arrays"),
    "write_generated_h5_shard": ("nutmeg.data.h5_writer", "write_generated_h5_shard"),
    "NuisflatOptions": ("nutmeg.data.nuisflat", "NuisflatOptions"),
    "nuisflat_files": ("nutmeg.data.nuisflat", "nuisflat_files"),
    "read_nuisflat_file": ("nutmeg.data.nuisflat", "read_nuisflat_file"),
    "SpeciesTable": ("nutmeg.data.vocab", "SpeciesTable"),
    "default_species_table": ("nutmeg.data.vocab", "default_species_table"),
    "particle_registry_v2_species_table": ("nutmeg.data.vocab", "particle_registry_v2_species_table"),
    "ion_pdg_code_from_AZ": ("nutmeg.physics.nuclear", "ion_pdg_code_from_AZ"),
    "ion_pdg_code_to_AZ": ("nutmeg.physics.nuclear", "ion_pdg_code_to_AZ"),
    "ParticleRegistry": ("nutmeg.physics.registry", "ParticleRegistry"),
    "default_particle_registry_v2": ("nutmeg.physics.registry", "default_particle_registry_v2"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    return getattr(mod, attr_name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
