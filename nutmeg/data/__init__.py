"""Data contracts, nuclear tables, and generator-to-HDF5 converters for NUTMEG."""
from __future__ import annotations

from nutmeg.data.gst import ConversionOptions, GstPreprocessConfig, gst_files, write_gst_hdf5_splits
from nutmeg.data.h5_contract import read_h5_contract, stamp_h5_contract, validate_h5_contract
from nutmeg.data.nuclear_pdg import ion_pdg_code_from_AZ, ion_pdg_code_to_AZ
from nutmeg.data.nuisflat import NuisflatOptions, nuisflat_files, read_nuisflat_file
from nutmeg.data.particle_registry import ParticleRegistry, default_particle_registry_v2
from nutmeg.data.vocab import (
    SpeciesTable,
    default_species_table,
    particle_registry_v2_species_table,
)

__all__ = [
    "ConversionOptions",
    "GstPreprocessConfig",
    "NuisflatOptions",
    "ParticleRegistry",
    "SpeciesTable",
    "default_particle_registry_v2",
    "default_species_table",
    "gst_files",
    "ion_pdg_code_from_AZ",
    "ion_pdg_code_to_AZ",
    "nuisflat_files",
    "particle_registry_v2_species_table",
    "read_h5_contract",
    "read_nuisflat_file",
    "stamp_h5_contract",
    "validate_h5_contract",
    "write_gst_hdf5_splits",
]
