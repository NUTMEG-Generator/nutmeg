from __future__ import annotations

import json
import subprocess

import h5py
import numpy as np

from nutmeg.evaluation.h5_physics_explorer import (
    build_observable_cache,
    build_remote_cache_commands,
    bytes_from_gb,
    describe_h5,
    ensure_local_h5,
    ensure_local_h5_set,
    expand_h5_paths,
    load_observable_cache,
    local_raw_cache_path,
    plan_event_indices,
    run_remote_cache_query,
)
from nutmeg.evaluation.observables import p4_from_pdg_p3_numpy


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




def test_local_or_pull_resolves_existing_local_cache(tmp_path):
    remote_path = "/eos/example/large_val.h5"
    target = local_raw_cache_path(remote_path, cache_dir=tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"cached")

    assert ensure_local_h5(remote_path, cache_dir=tmp_path, pull=False) == target


def test_local_or_pull_set_respects_cached_size_limit(tmp_path):
    remote_path = "/eos/example/large_val.h5"
    target = local_raw_cache_path(remote_path, cache_dir=tmp_path)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"cached")

    assert ensure_local_h5_set(remote_path, cache_dir=tmp_path, pull=False, max_total_size_bytes=6) == [target]
    try:
        ensure_local_h5_set(remote_path, cache_dir=tmp_path, pull=False, max_total_size_bytes=2)
    except ValueError as exc:
        assert "exceeding max_total_size_bytes" in str(exc)
    else:
        raise AssertionError("expected size limit to reject cached file")


def test_local_or_pull_remote_glob_limits_before_scp(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[0] == "ssh":
            manifest = [
                {"path": "/eos/example/a.h5", "size": 4},
                {"path": "/eos/example/b.h5", "size": 4},
            ]
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(manifest))
        if command[0] == "scp":
            target = command[-1]
            with open(target, "wb") as handle:
                handle.write(b"data")
            return subprocess.CompletedProcess(command, 0)
        raise AssertionError(command)

    monkeypatch.setattr("subprocess.run", fake_run)

    paths = ensure_local_h5_set(
        "/eos/example/*.h5",
        cache_dir=tmp_path,
        pull=True,
        max_files=1,
        max_total_size_bytes=8,
    )

    assert len(paths) == 1
    assert paths[0].exists()
    assert [call[0] for call in calls] == ["ssh", "scp"]
    assert "/eos/example/a.h5" in calls[1][2]


def test_remote_command_is_bounded_and_not_condor(tmp_path):
    commands = build_remote_cache_commands(
        "/eos/example/large_val.h5",
        split="val",
        max_events=123,
        sample_mode="stride",
        max_files=2,
        max_total_size_bytes=bytes_from_gb(1.0),
        local_cache_dir=tmp_path,
    )

    ssh = commands.ssh_shell
    assert "python -m nutmeg.evaluation.h5_physics_explorer cache" in ssh
    assert "--max-events 123" in ssh
    assert "--max-files 2" in ssh
    assert "--max-size-bytes 1073741824" in ssh
    assert "condor" not in ssh.lower()
    assert str(commands.local_output).startswith(str(tmp_path))


def test_remote_query_dry_run_does_not_execute(tmp_path, monkeypatch):
    calls = []

    def fail_run(*args, **kwargs):
        calls.append(args)
        raise AssertionError("subprocess should not run in dry-run mode")

    monkeypatch.setattr("subprocess.run", fail_run)

    commands = run_remote_cache_query("/eos/example/large_val.h5", local_cache_dir=tmp_path, dry_run=True)

    assert calls == []
    assert commands.scp_command[0] == "scp"
