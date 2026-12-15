from __future__ import annotations

import inspect

import h5py
import numpy as np

import nutmeg.evaluation.h5_physics_explorer as explorer_mod
from nutmeg.data.h5_writer import write_generated_h5_shard
from nutmeg.evaluation.h5_physics_explorer import (
    build_observable_cache,
    describe_h5,
    expand_h5_paths,
    load_observable_cache,
    plan_event_indices,
)
from nutmeg.physics.nuclear import ground_state_nuclear_mass
from nutmeg.physics.registry import p4_from_pdg_p3_numpy


def _write_tiny_h5(path, *, split="val", n=8):
    with h5py.File(path, "w") as handle:
        group = handle.create_group(split)
        initial_pdg = np.tile(np.asarray([[11, 1000180400]], dtype=np.int64), (n, 1))
        initial_p4 = np.zeros((n, 2, 4), dtype=np.float32)
        initial_p4[:, 0, 0] = np.linspace(1.0, 8.0, n, dtype=np.float32)
        initial_p4[:, 0, 3] = initial_p4[:, 0, 0]
        initial_p4[:, 1, 0] = 37.26
        initial_mask = np.ones((n, 2), dtype=np.bool_)
        final_pdg = np.zeros((n, 3), dtype=np.int64)
        final_pdg[:, 0] = 11
        final_pdg[::2, 1] = 2212
        final_pdg[1::2, 1] = 2112
        final_p3 = np.zeros((n, 3, 3), dtype=np.float32)
        final_p3[:, 0, 2] = np.maximum(initial_p4[:, 0, 0] - 0.25, 0.1)
        final_p3[:, 1, 0] = 0.1
        final_p3[:, 1, 2] = 0.35
        final_p4 = p4_from_pdg_p3_numpy(final_pdg, final_p3).astype(np.float32)
        final_p4[:, 0, 0] = np.maximum(initial_p4[:, 0, 0] - 0.25, 0.1)
        final_mask = final_pdg != 0
        group.create_dataset("initial_pdg", data=initial_pdg)
        group.create_dataset("initial_p4", data=initial_p4)
        group.create_dataset("initial_mask", data=initial_mask)
        group.create_dataset("final_pdg", data=final_pdg)
        group.create_dataset("final_p3", data=final_p3)
        group.create_dataset("final_p4", data=final_p4)
        group.create_dataset("final_mask", data=final_mask)
        group.create_dataset("remnant_present", data=np.ones(n, dtype=np.bool_))
        group.create_dataset("remnant_A", data=np.full(n, 39, dtype=np.int64))
        group.create_dataset("remnant_Z", data=np.full(n, 17, dtype=np.int64))
        group.create_dataset("remnant_N", data=np.full(n, 22, dtype=np.int64))
        group.create_dataset("remnant_ground_mass", data=np.full(n, 36.0, dtype=np.float32))
        group.create_dataset("remnant_p3", data=np.zeros((n, 3), dtype=np.float32))
        group.create_dataset("remnant_excitation", data=np.linspace(0.0, 0.2, n, dtype=np.float32))
        group.create_dataset("remnant_valid_AZ", data=np.ones(n, dtype=np.bool_))
        group.create_dataset("remnant_valid_closure", data=np.ones(n, dtype=np.bool_))
        metadata = group.create_group("metadata")
        metadata.create_dataset("Q2", data=np.linspace(0.1, 0.8, n, dtype=np.float32))
        metadata.create_dataset("W", data=np.linspace(0.95, 1.2, n, dtype=np.float32))
        metadata.create_dataset("x", data=np.linspace(0.2, 0.5, n, dtype=np.float32))
        metadata.create_dataset("y", data=np.linspace(0.1, 0.4, n, dtype=np.float32))
        metadata.create_dataset("qel", data=np.arange(n) % 2 == 0)
        metadata.create_dataset("mec", data=np.zeros(n, dtype=np.bool_))
        metadata.create_dataset("res", data=np.zeros(n, dtype=np.bool_))
        metadata.create_dataset("dis", data=np.zeros(n, dtype=np.bool_))
        metadata.create_dataset("coh", data=np.zeros(n, dtype=np.bool_))


def test_describe_h5_uses_first_split_and_reports_metadata(tmp_path):
    path = tmp_path / "events.h5"
    _write_tiny_h5(path, split="val", n=5)

    description = describe_h5(path)

    assert description["n_events"] == 5
    assert description["files"][0]["split"] == "val"
    assert description["files"][0]["datasets"]["final_p4"]["shape"] == (5, 3, 4)
    assert "Q2" in description["files"][0]["metadata_keys"]


def test_random_sampling_is_deterministic(tmp_path):
    path = tmp_path / "events.h5"
    _write_tiny_h5(path, n=12)

    first = plan_event_indices(path, "val", max_events=4, sample_mode="random", seed=7)
    second = plan_event_indices(path, "val", max_events=4, sample_mode="random", seed=7)
    third = plan_event_indices(path, "val", max_events=4, sample_mode="random", seed=9)

    assert np.array_equal(first[path], second[path])
    assert not np.array_equal(first[path], third[path])


def test_glob_file_limits_are_applied_before_reading(tmp_path):
    first = tmp_path / "events_0000.h5"
    second = tmp_path / "events_0001.h5"
    _write_tiny_h5(first, n=4)
    _write_tiny_h5(second, n=6)

    selected = expand_h5_paths(str(tmp_path / "events_*.h5"), max_files=1)
    description = describe_h5(str(tmp_path / "events_*.h5"), max_files=1)

    assert selected == [first]
    assert description["n_files"] == 1
    assert description["n_events"] == 4


def test_glob_expansion_ignores_directories_that_look_like_h5_files(tmp_path):
    (tmp_path / "bad_*.h5").mkdir()
    good = tmp_path / "good_001.h5"
    _write_tiny_h5(good, n=4)

    selected = expand_h5_paths(str(tmp_path / "*.h5"))
    description = describe_h5(str(tmp_path / "*.h5"))

    assert selected == [good]
    assert description["n_files"] == 1
    assert description["n_events"] == 4


def test_size_limit_stops_before_next_file(tmp_path):
    first = tmp_path / "events_0000.h5"
    second = tmp_path / "events_0001.h5"
    _write_tiny_h5(first, n=4)
    _write_tiny_h5(second, n=4)
    first_size = first.stat().st_size

    selected = expand_h5_paths(str(tmp_path / "events_*.h5"), max_total_size_bytes=first_size + 1)

    assert selected == [first]


def test_size_limit_rejects_single_oversized_file(tmp_path):
    path = tmp_path / "events.h5"
    _write_tiny_h5(path, n=4)

    try:
        expand_h5_paths(path, max_total_size_bytes=1)
    except ValueError as exc:
        assert "exceeding max_total_size_bytes" in str(exc)
    else:
        raise AssertionError("expected size limit to reject the file")


def test_cache_round_trip_and_beam_energy_filter(tmp_path):
    path = tmp_path / "events.h5"
    output = tmp_path / "observables.npz"
    _write_tiny_h5(path, n=8)

    result = build_observable_cache(
        path,
        split="val",
        output=output,
        max_events=8,
        energy_min_GeV=3.0,
        energy_max_GeV=5.0,
        chunk_size=3,
    )
    arrays, metadata = load_observable_cache(output)

    assert result.output_path == output
    assert metadata["n_events"] == 3
    assert np.allclose(arrays["beam_E_GeV"], [3.0, 4.0, 5.0])
    assert "Q2" in arrays
    assert "topology_qe_like" in arrays




def test_explorer_has_no_hardcoded_lxplus_or_ssh_wrappers():
    src = inspect.getsource(explorer_mod)
    assert "lxplus.cern.ch" not in src
    assert not hasattr(explorer_mod, "DEFAULT_REMOTE_HOST")
    assert not hasattr(explorer_mod, "run_remote_cache_query")


def test_v2_hyperon_lambda0_exact_charge_and_baryon_conservation(tmp_path):
    """Regression check: 545-species ParticleRegistry v2 resolves Lambda0 (3122) charge=0, baryon=1 cleanly."""
    shard = tmp_path / "hyperon_v2.h5"
    m_ar40 = ground_state_nuclear_mass(40, 18)
    m_cl39 = ground_state_nuclear_mass(39, 17)
    # nu_mu (14) + Ar40 (1000180400) -> mu- (13) + K+ (321) + Lambda0 (3122) + Cl39 remnant (A=39, Z=17)
    # Initial: Q=18, B=40, L_mu=1. Final: mu- (Q=-1,L_mu=1) + K+ (Q=+1,B=0) + Lambda0 (Q=0,B=1) + Cl39 (Q=17,B=39)?
    # Wait: Q_final = -1 + 1 + 0 + 17 = 17 != 18! Use Ar39 remnant (A=39, Z=18): Q_final = -1 + 1 + 0 + 18 = 18, B_final = 1 + 39 = 40!
    m_ar39 = ground_state_nuclear_mass(39, 18)
    del m_cl39
    final_pdg = np.asarray([[13, 321, 3122]], dtype=np.int64)
    final_p3 = np.asarray([[[0.1, 0.0, 1.5], [-0.1, 0.1, 0.6], [0.0, -0.1, 0.8]]], dtype=np.float32)
    final_p4 = p4_from_pdg_p3_numpy(final_pdg, final_p3)
    e_sum_vis = float(final_p4[0, :, 0].sum())
    e_nu = e_sum_vis + m_ar39 - m_ar40
    rem_p3 = np.asarray([[0.0, 0.0, e_nu]], dtype=np.float64) - final_p4[0, :, 1:].sum(axis=0, keepdims=True)
    rem_e = float(np.sqrt(m_ar39**2 + float((rem_p3**2).sum())))
    # Adjust e_nu so energy closes too (solve E_nu + m_Ar40 = E_vis + sqrt(m_Ar39^2 + (E_nu - pz_vis)^2 + pT_vis^2))
    pz_vis = float(final_p4[0, :, 3].sum())
    pt2_vis = float(final_p4[0, :, 1].sum() ** 2 + final_p4[0, :, 2].sum() ** 2)
    # Let A_const = e_sum_vis - m_ar40; (E_nu - A_const)^2 = m_ar39^2 + pt2_vis + (E_nu - pz_vis)^2
    a_const = e_sum_vis - m_ar40
    e_nu_exact = (m_ar39**2 + pt2_vis + pz_vis**2 - a_const**2) / (2.0 * (pz_vis - a_const))
    rem_p3_exact = np.asarray([[-float(final_p4[0, :, 1].sum()), -float(final_p4[0, :, 2].sum()), e_nu_exact - pz_vis]], dtype=np.float32)
    del rem_e

    initial_pdg = np.asarray([[14, 1000180400]], dtype=np.int64)
    initial_p4 = np.asarray([[[e_nu_exact, 0.0, 0.0, e_nu_exact], [m_ar40, 0.0, 0.0, 0.0]]], dtype=np.float32)
    write_generated_h5_shard(
        shard,
        {
            "initial_pdg": initial_pdg,
            "initial_p4": initial_p4,
            "initial_mask": np.ones((1, 2), dtype=np.bool_),
            "final_pdg": final_pdg,
            "final_p3": final_p3,
            "final_p4": final_p4.astype(np.float32),
            "final_mask": np.ones((1, 3), dtype=np.bool_),
            "remnant_present": np.asarray([True]),
            "remnant_A": np.asarray([39], dtype=np.int64),
            "remnant_Z": np.asarray([18], dtype=np.int64),
            "remnant_N": np.asarray([21], dtype=np.int64),
            "remnant_ground_mass": np.asarray([m_ar39], dtype=np.float32),
            "remnant_p3": rem_p3_exact,
            "remnant_excitation": np.asarray([0.0], dtype=np.float32),
            "remnant_valid_AZ": np.asarray([True]),
            "remnant_valid_closure": np.asarray([True]),
        },
        split="val",
    )
    out_npz = tmp_path / "hyperon_obs.npz"
    build_observable_cache(shard, split="val", output=out_npz, max_events=1)
    arrays, _ = load_observable_cache(out_npz)
    assert np.isfinite(arrays["charge_residual"][0]) and arrays["charge_residual"][0] == 0.0
    assert np.isfinite(arrays["baryon_residual"][0]) and arrays["baryon_residual"][0] == 0.0
