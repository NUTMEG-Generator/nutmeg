from __future__ import annotations

import awkward as ak
import pytest
import torch

from nutmeg.data.ordered_cm_phase_space import construct_ordered_cm_phase_space
from nutmeg.data.particle_registry import default_particle_registry_v2
from nutmeg.data.vocab import (
    particle_registry_v2_species_table,
)


def tiny_gst_arrays():
    return ak.Array(
        {
            "neu": [11, 11],
            "fspl": [11, 11],
            "tgt": [1000180400, 1000180400],
            "Z": [18, 18],
            "A": [40, 40],
            "Ev": [4.029, 4.029],
            "pxv": [0.0, 0.0],
            "pyv": [0.0, 0.0],
            "pzv": [4.029, 4.029],
            "El": [3.0, 2.5],
            "pxl": [0.1, -0.2],
            "pyl": [0.0, 0.1],
            "pzl": [2.9, 2.4],
            "pdgf": [[2212, 3122], [2112, 211, 22, 22]],
            "Ef": [[1.0, 1.2], [1.1, 0.2, 0.05, 0.04]],
            "pxf": [[0.1, -0.1], [0.2, 0.0, 0.01, -0.01]],
            "pyf": [[0.0, 0.0], [0.0, 0.1, 0.0, 0.0]],
            "pzf": [[0.3, 0.4], [0.4, 0.2, 0.03, 0.02]],
            "wght": [0.25, 1.0],
            "XSec": [2.0e-38, 3.0e-38],
        }
    )


def _explicit_other_override() -> dict[str, object]:
    return {
        "mass_GeV": 1.25,
        "width_GeV": 0.0,
        "spin": 0.5,
        "charge_3": -3,
        "baryon_3": 3,
        "lepton_e": 0,
        "lepton_mu": 0,
        "lepton_tau": 0,
        "strangeness": -1,
        "charm": 0,
        "bottomness": 0,
        "topness": 0,
        "A": 1,
        "Z": -1,
        "N": 2,
        "flags": {"is_baryon": True},
        "validity": {
            "mass": True,
            "charge": True,
            "baryon": True,
            "lepton": True,
            "flavor": True,
            "nuclear": True,
            "spin": True,
        },
    }


def test_v2_registry_is_complete_stable_and_includes_flavor_quantum_numbers() -> None:
    registry = default_particle_registry_v2()
    table = particle_registry_v2_species_table()

    assert registry.version == "2.0.0"
    assert len(registry.records) == 545
    assert len(registry.hash) == 64
    lambda0 = registry.require_record(3122)
    assert lambda0.strangeness == -1
    assert lambda0.baryon_3 == 3
    assert table.property_schema_version == "2.0.0"
    assert table.property_dim == 32
    assert table.registry_version == "2.0.0"








def test_closure_mass_atom_and_continuum_share_representation_but_not_measure() -> None:
    dtype = torch.float64
    common = {
        "radial_ratio_logits": torch.empty(2, 0, dtype=dtype),
        "directions": torch.tensor(
            [[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]], dtype=dtype
        ),
        "visible_masses_GeV": torch.full((2, 1), 0.5, dtype=dtype),
        "visible_mask": torch.ones(2, 1, dtype=torch.bool),
        "M_X_GeV": torch.full((2,), 3.0, dtype=dtype),
        "remnant_ground_mass_GeV": torch.full((2,), 1.0, dtype=dtype),
        "remnant_excitation_coordinate": torch.zeros(2, dtype=dtype),
        "remnant_excitation_mode": "closure_mass_fraction",
        "remnant_atom_mask": torch.tensor([True, False]),
    }
    result = construct_ordered_cm_phase_space(**common)

    assert result.remnant_atom_mask.tolist() == [True, False]
    assert result.remnant_mass_GeV[0].item() == pytest.approx(1.0, abs=1.0e-12)
    assert result.remnant_mass_GeV[1].item() == pytest.approx(1.25, abs=1.0e-12)
    assert result.diagnostics.exact_closure.tolist() == [True, True]




