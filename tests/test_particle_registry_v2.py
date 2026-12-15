from __future__ import annotations

import h5py
import numpy as np
import pytest

from nutmeg.data.h5_contract import validate_h5_contract
from nutmeg.data.h5_writer import write_generated_h5_shard
from nutmeg.data.particle_registry import default_particle_registry_v2
from nutmeg.data.vocab import (
    particle_registry_v2_species_table,
)
from nutmeg.physics.registry import p4_from_pdg_p3_numpy, quantum_ledger_for_pdgs_numpy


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


def test_p4_and_quantum_ledger_for_exotic_and_nuclear_pdgs() -> None:
    pdgs = np.asarray([[13, 2212, 3122, -2212, 1000180400, 0]], dtype=np.int64)
    p3 = np.zeros((1, 6, 3), dtype=np.float64)
    p3[0, 0, 2] = 1.0
    p4 = p4_from_pdg_p3_numpy(pdgs, p3)
    assert p4[0, 0, 0] == pytest.approx(np.sqrt(1.0 + 0.1056583755**2), rel=1e-6)
    assert p4[0, 2, 0] == pytest.approx(1.115683, rel=1e-5)
    assert p4[0, 5, 0] == 0.0

    q, b, le, lmu, ltau, known = quantum_ledger_for_pdgs_numpy(pdgs)
    assert q.tolist() == [[-1.0, 1.0, 0.0, -1.0, 18.0, 0.0]]
    assert b.tolist() == [[0.0, 1.0, 1.0, -1.0, 40.0, 0.0]]
    assert le.tolist() == [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    assert lmu.tolist() == [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    assert ltau.tolist() == [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    assert known.tolist() == [[True, True, True, True, True, True]]


def test_write_generated_h5_shard_stamps_v2_and_writes_signatures(tmp_path) -> None:
    out_path = tmp_path / "gen_v2.h5"
    write_generated_h5_shard(
        out_path,
        {
            "initial_pdg": np.asarray([[14, 1000180400]], dtype=np.int64),
            "initial_p4": np.asarray([[[2.5, 0.0, 0.0, 2.5], [37.2155, 0.0, 0.0, 0.0]]], dtype=np.float32),
            "initial_mask": np.ones((1, 2), dtype=np.bool_),
            "final_pdg": np.asarray([[13, 3122, 321]], dtype=np.int64),
            "final_p3": np.asarray([[[0.1, 0.0, 1.4], [-0.1, 0.1, 0.6], [0.0, -0.1, 0.5]]], dtype=np.float32),
            "final_mask": np.ones((1, 3), dtype=np.bool_),
        },
        split="generated",
    )
    info = validate_h5_contract(out_path, expected_version="2.0.0", require_known=True)
    assert info.version == "2.0.0"
    with h5py.File(out_path, "r") as handle:
        assert "particle_signatures" in handle
        sig_pdgs = handle["particle_signatures/raw_pdg"][:]
        grp = handle["generated"]
        assert "final_property_signature_id" in grp
        np.testing.assert_array_equal(sig_pdgs[grp["final_property_signature_id"][0] - 1], [13, 3122, 321])




