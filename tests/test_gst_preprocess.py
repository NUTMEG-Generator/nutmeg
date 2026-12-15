from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import pytest

from nutmeg.data.gst import (
    V2DynamicSignatures,
    _convert_arrays,
    _ordered_executor_map,
    _SplitWriter,
    normalize_h5_compression,
)
from nutmeg.data.gst_shards import (
    ShardPlan,
    _completed_h5,
    _concatenate_converted_chunks,
    _files_from_list,
    _keep_pdgs_from_allowed_final_species,
    _load_selection_conditions_json,
    _parse_byte_size,
    _write_shard,
    build_shard_plan,
)
from nutmeg.data.h5_contract import validate_h5_contract
from nutmeg.data.remnant import ground_state_nuclear_mass
from nutmeg.data.vocab import OTHER_SPECIES, PDG_BY_NAME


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
            "iev": [7, 8],
            "Q2": [0.1, 0.2],
            "W": [1.5, 1.6],
            "x": [0.3, 0.4],
            "y": [0.5, 0.6],
            "wght": [0.25, 1.0],
            "XSec": [2.0e-38, 3.0e-38],
            "em": [True, True],
            "cc": [False, False],
            "nc": [False, False],
            "qel": [True, False],
            "mec": [False, False],
            "res": [False, True],
            "dis": [False, False],
            "coh": [False, False],
        }
    )


def below_ground_gst_arrays():
    ar40_mass = ground_state_nuclear_mass(40, 18)
    proton_E = ar40_mass + 1.0 - 0.2 - 36.0
    return ak.Array(
        {
            "neu": [11],
            "fspl": [11],
            "tgt": [1000180400],
            "Z": [18],
            "A": [40],
            "Ev": [1.0],
            "pxv": [0.0],
            "pyv": [0.0],
            "pzv": [1.0],
            "El": [0.2],
            "pxl": [0.0],
            "pyl": [0.0],
            "pzl": [0.2],
            "pdgf": [[2212]],
            "Ef": [[proton_E]],
            "pxf": [[0.0]],
            "pyf": [[0.0]],
            "pzf": [[0.0]],
            "wght": [1.0],
            "XSec": [1.0e-38],
        }
    )


def write_split(path, group_name, chunk):
    with h5py.File(path, "w") as handle:
        group = handle.create_group(group_name)
        for key, value in chunk.items():
            if key == "metadata":
                meta = group.create_group("metadata")
                for meta_key, meta_value in value.items():
                    if meta_key == "source_file":
                        meta.create_dataset(meta_key, data=np.asarray(meta_value, dtype=h5py.string_dtype("utf-8")))
                    else:
                        meta.create_dataset(meta_key, data=meta_value)
            elif key == "metadata_attrs":
                meta = group.require_group("metadata")
                for attr_key, attr_value in value.items():
                    meta.attrs[attr_key] = attr_value
            elif key in {
                "n_final_raw",
                "n_final_kept",
                "was_truncated",
                "remnant_missing_mass",
                "remnant_missing_mass_minus_ground",
                "remnant_mass_approximated",
            }:
                diag = group.require_group("diagnostics")
                diag.create_dataset(key, data=value)
            else:
                group.create_dataset(key, data=value)


def test_gst_conversion_includes_scattered_electron_and_maps_unknowns():
    keep = {11, 22, 211, 2112, 2212}
    chunk = _convert_arrays(tiny_gst_arrays(), "tiny.gst.root", keep, max_final=3)
    other = PDG_BY_NAME[OTHER_SPECIES]
    assert chunk["initial_pdg"][0].tolist() == [11, 1000180400]
    assert chunk["final_pdg"][0].tolist() == [11, other, 2212]
    assert chunk["final_mask"][0].tolist() == [True, True, True]
    assert chunk["was_truncated"][1]
    assert chunk["n_final_raw"].tolist() == [3, 5]
    assert chunk["n_final_kept"].tolist() == [3, 3]
    assert chunk["remnant_A"][0] == 38
    assert chunk["remnant_Z"][0] == 17
    assert chunk["remnant_A"][1] == 39
    assert chunk["remnant_Z"][1] == 17
    assert chunk["metadata"]["source_file"][0] == "tiny.gst.root"
    assert chunk["metadata"]["iev"].tolist() == [7, 8]
    assert chunk["metadata"]["wght"].tolist() == [0.25, 1.0]
    assert chunk["metadata"]["XSec"].tolist() == [2.0e-38, 3.0e-38]
    assert chunk["metadata_attrs"]["wght_source"] == "gst:wght"
    assert np.isclose(chunk["initial_p4"][0, 1, 0], ground_state_nuclear_mass(40, 18), rtol=0.0, atol=1.0e-6)
    assert abs(float(chunk["initial_p4"][0, 1, 0]) - 0.9315 * 40.0) > 0.04
    assert np.all(chunk["remnant_excitation"] == 0.0)


def test_gst_truncation_keeps_highest_momentum_hadrons_before_padding():
    arrays = ak.Array(
        {
            "neu": [11],
            "fspl": [11],
            "tgt": [1000180400],
            "Z": [18],
            "A": [40],
            "Ev": [5.0],
            "pxv": [0.0],
            "pyv": [0.0],
            "pzv": [5.0],
            "El": [1.0],
            "pxl": [0.0],
            "pyl": [0.0],
            "pzl": [1.0],
            "pdgf": [[2212, 2112, 211, 22]],
            "Ef": [[1.0, 1.1, 1.2, 1.3]],
            "pxf": [[0.1, 1.0, 1.0, 2.0]],
            "pyf": [[0.0, 0.0, 0.0, 0.0]],
            "pzf": [[0.0, 0.0, 0.0, 0.0]],
            "wght": [1.0],
            "XSec": [1.0e-38],
        }
    )
    chunk = _convert_arrays(arrays, "ranked.gst.root", {11, 22, 211, 2112, 2212}, max_final=3)

    assert chunk["final_pdg"][0].tolist() == [11, 22, 2112]
    assert chunk["final_p4"][0, :, 1].tolist() == [0.0, 2.0, 1.0]
    assert chunk["n_final_raw"].tolist() == [5]
    assert chunk["n_final_kept"].tolist() == [3]
    assert chunk["was_truncated"].tolist() == [True]


def test_gst_conversion_handles_empty_hadron_rows_after_padding():
    arrays = ak.Array(
        {
            "neu": [11],
            "fspl": [11],
            "tgt": [1000180400],
            "Z": [18],
            "A": [40],
            "Ev": [2.0],
            "pxv": [0.0],
            "pyv": [0.0],
            "pzv": [2.0],
            "El": [1.2],
            "pxl": [0.1],
            "pyl": [0.0],
            "pzl": [1.1],
            "pdgf": [[]],
            "Ef": [[]],
            "pxf": [[]],
            "pyf": [[]],
            "pzf": [[]],
            "wght": [0.75],
            "XSec": [2.0e-38],
        }
    )

    chunk = _convert_arrays(arrays, "empty.gst.root", {11}, max_final=4)

    assert chunk["final_pdg"][0].tolist() == [11, 0, 0, 0]
    assert chunk["final_mask"][0].tolist() == [True, False, False, False]
    assert chunk["final_p4"][0, 1:].tolist() == [[0.0, 0.0, 0.0, 0.0]] * 3
    assert chunk["n_final_raw"].tolist() == [1]
    assert chunk["n_final_kept"].tolist() == [1]
    assert chunk["was_truncated"].tolist() == [False]
    assert chunk["metadata"]["wght"].tolist() == [0.75]


def test_gst_below_ground_missing_mass_is_diagnostic_not_invalid():
    chunk = _convert_arrays(below_ground_gst_arrays(), "below.gst.root", {11, 2212}, max_final=2)
    assert chunk["remnant_present"][0]
    assert chunk["remnant_A"][0] == 39
    assert chunk["remnant_Z"][0] == 17
    assert chunk["remnant_missing_mass_minus_ground"][0] < 0.0
    assert chunk["remnant_valid_closure"][0]


def test_gst_conversion_requires_generator_weight_unless_explicitly_allowed():
    arrays = ak.Array(
        {
            "neu": [11],
            "fspl": [11],
            "tgt": [1000180400],
            "Z": [18],
            "A": [40],
            "Ev": [1.0],
            "pxv": [0.0],
            "pyv": [0.0],
            "pzv": [1.0],
            "El": [0.8],
            "pxl": [0.0],
            "pyl": [0.0],
            "pzl": [0.8],
            "pdgf": [[]],
            "Ef": [[]],
            "pxf": [[]],
            "pyf": [[]],
            "pzf": [[]],
        }
    )
    with pytest.raises(ValueError, match="requires branch 'wght'"):
        _convert_arrays(arrays, "legacy.gst.root", {11}, max_final=1)
    chunk = _convert_arrays(arrays, "legacy.gst.root", {11}, max_final=1, allow_missing_generator_weight=True)
    assert chunk["metadata"]["wght"].tolist() == [1.0]
    assert chunk["metadata_attrs"]["wght_source"] == "unity_fallback_missing_gst_wght"






def test_sharded_preprocess_plan_splits_and_duplicates_audit(tmp_path):
    files = [tmp_path / f"sample_{idx}.gst.root" for idx in range(10)]
    counts = {path: 10 for path in files}
    plans = build_shard_plan(
        files,
        counts,
        tmp_path / "h5",
        "sample",
        target_events_per_shard=20,
        train_fraction=0.6,
        val_fraction=0.2,
        seed=123,
    )
    by_split = {}
    for plan in plans:
        by_split.setdefault(plan.split, []).append(plan)

    assert sum(plan.n_events for plan in by_split["train"]) == 60
    assert sum(plan.n_events for plan in by_split["val"]) == 20
    assert sum(plan.n_events for plan in by_split["test"]) == 20
    assert sum(plan.n_events for plan in by_split["audit"]) == 20
    assert [plan.files for plan in by_split["audit"]] == [plan.files for plan in by_split["test"]]
    assert len(by_split["train"]) == 3


def test_completed_h5_checks_split_and_size(tmp_path):
    path = tmp_path / "train.h5"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("train")
        group.create_dataset("initial_pdg", shape=(7, 2), dtype=np.int64)

    assert not _completed_h5(path, "train", 7)
    with h5py.File(path, "r+") as handle:
        handle["train"].attrs["nutmeg_shard_complete"] = True

    assert _completed_h5(path, "train", 7)
    assert not _completed_h5(path, "train", 8)
    assert not _completed_h5(path, "val", 7)


def test_completed_h5_requires_matching_selection_support(tmp_path):
    path = tmp_path / "train.h5"
    support = _load_selection_conditions_json(
        '{"conditions":[{"observable":"Q2","subject":{"kind":"event"},"min":0.1,"units":"GeV2","hard":true}]}'
    )
    assert support is not None
    with h5py.File(path, "w") as handle:
        group = handle.create_group("train")
        group.create_dataset("initial_pdg", shape=(7, 2), dtype=np.int64)
        group.attrs["nutmeg_shard_complete"] = True

    assert not _completed_h5(path, "train", 7, selection_conditions_json=support)
    with h5py.File(path, "r+") as handle:
        handle.attrs["selection_conditions_json"] = support
        handle["train"].attrs["selection_conditions_json"] = support

    assert _completed_h5(path, "train", 7, selection_conditions_json=support)
    other_support = _load_selection_conditions_json(
        '{"conditions":[{"observable":"Q2","subject":{"kind":"event"},"min":0.25,"units":"GeV2","hard":true}]}'
    )
    assert not _completed_h5(path, "train", 7, selection_conditions_json=other_support)


def test_keep_pdgs_from_allowed_final_species(tmp_path):
    path = tmp_path / "allowed.json"
    path.write_text(
        """
{
  "NULL": 0,
  "names": ["e-", "p", "OTHER"],
  "classes": [
    {"class_index": 1, "species_id": 7, "pdg": 11, "name": "e-"},
    {"class_index": 2, "species_id": 12, "pdg": 2212, "name": "p"},
    {"class_index": 3, "species_id": 25, "pdg": 999999999, "name": "OTHER"}
  ]
}
""",
        encoding="utf-8",
    )
    assert {11, 2212}.issubset(_keep_pdgs_from_allowed_final_species(path))


def test_files_from_list_skips_blanks_and_comments(tmp_path):
    path = tmp_path / "files.txt"
    path.write_text("\n# comment\n/a.gst.root\n\n/b.gst.root\n", encoding="utf-8")
    assert [str(p) for p in _files_from_list(path)] == ["/a.gst.root", "/b.gst.root"]


def test_h5_compression_normalization_and_writer_chunks(tmp_path):
    assert normalize_h5_compression("none") is None
    assert normalize_h5_compression(None) is None
    assert normalize_h5_compression("lzf") == "lzf"

    path = tmp_path / "train.h5"
    writer = _SplitWriter(path, "train", 8, 5, "lzf")
    writer.write(_convert_arrays(tiny_gst_arrays(), "tiny.gst.root", {11, 22, 211, 2112, 2212}, max_final=5), np.asarray([True, True]))
    writer.write(_convert_arrays(tiny_gst_arrays(), "tiny.gst.root", {11, 22, 211, 2112, 2212}, max_final=5), np.asarray([True, True]))
    writer.write(_convert_arrays(tiny_gst_arrays(), "tiny.gst.root", {11, 22, 211, 2112, 2212}, max_final=5), np.asarray([True, True]))
    writer.write(_convert_arrays(tiny_gst_arrays(), "tiny.gst.root", {11, 22, 211, 2112, 2212}, max_final=5), np.asarray([True, True]))
    writer.close()

    with h5py.File(path, "r") as handle:
        dataset = handle["train"]["initial_pdg"]
        assert dataset.compression == "lzf"
        assert dataset.chunks is not None


def test_split_writer_batch_preserves_source_files_and_attrs(tmp_path):
    keep = {11, 22, 211, 2112, 2212}
    first = _convert_arrays(tiny_gst_arrays(), "first.gst.root", keep, max_final=5)
    second = _convert_arrays(tiny_gst_arrays(), "second.gst.root", keep, max_final=5)
    path = tmp_path / "train.h5"
    writer = _SplitWriter(path, "train", 4, 5, "lzf", h5_shuffle=False)

    writer.write_batch([first, second])
    writer.close()

    with h5py.File(path, "r") as handle:
        group = handle["train"]
        np.testing.assert_array_equal(group["initial_pdg"][:2], first["initial_pdg"])
        np.testing.assert_array_equal(group["initial_pdg"][2:], second["initial_pdg"])
        source_file = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in group["metadata/source_file"][:]
        ]
        assert source_file == ["first.gst.root", "first.gst.root", "second.gst.root", "second.gst.root"]
        assert group["metadata"].attrs["wght_source"] == "gst:wght"
        assert group["metadata"].attrs["XSec_source"] == "gst:XSec"
        assert group["initial_pdg"].compression == "lzf"
        assert not group["initial_pdg"].shuffle


def test_concatenate_converted_chunks_preserves_order_metadata_and_attrs():
    keep = {11, 22, 211, 2112, 2212}
    first = _convert_arrays(tiny_gst_arrays(), "first.gst.root", keep, max_final=5)
    second = _convert_arrays(tiny_gst_arrays(), "second.gst.root", keep, max_final=5)

    combined = _concatenate_converted_chunks([first, second])

    np.testing.assert_array_equal(
        combined["final_pdg"],
        np.concatenate([first["final_pdg"], second["final_pdg"]], axis=0),
    )
    np.testing.assert_allclose(
        combined["final_p4"],
        np.concatenate([first["final_p4"], second["final_p4"]], axis=0),
        rtol=0.0,
        atol=0.0,
    )
    assert combined["metadata"]["source_file"].tolist() == [
        "first.gst.root",
        "first.gst.root",
        "second.gst.root",
        "second.gst.root",
    ]
    assert combined["metadata"]["wght"].tolist() == [0.25, 1.0, 0.25, 1.0]
    assert combined["metadata_attrs"]["wght_source"] == "gst:wght"
    assert combined["metadata_attrs"]["XSec_source"] == "gst:XSec"


def test_parse_byte_size_accepts_human_suffixes():
    assert _parse_byte_size("0") == 0
    assert _parse_byte_size("256M") == 256 * 1024 * 1024
    assert _parse_byte_size("1.5GiB") == int(1.5 * 1024 * 1024 * 1024)


def test_ordered_executor_map_keeps_output_order_while_tasks_finish_out_of_order():
    def sleepy_identity(item):
        value, delay = item
        time.sleep(delay)
        return value

    with ThreadPoolExecutor(max_workers=2) as executor:
        values = list(
            _ordered_executor_map(
                executor,
                sleepy_identity,
                [(0, 0.04), (1, 0.0), (2, 0.0), (3, 0.0)],
                max_buffered=3,
            )
        )

    assert values == [0, 1, 2, 3]


def test_single_pass_v2_dynamic_signatures_writes_stamped_v2_shard(tmp_path: Path):
    dyn = V2DynamicSignatures()
    first = _convert_arrays(tiny_gst_arrays(), "first.gst.root", set(), max_final=5, particle_signatures=dyn)
    second = _convert_arrays(below_ground_gst_arrays(), "second.gst.root", set(), max_final=5, particle_signatures=dyn)

    out_h5 = tmp_path / "train" / "single_pass_v2.h5"
    out_h5.parent.mkdir(parents=True, exist_ok=True)
    writer = _SplitWriter(out_h5, "train", 3, 5, "lzf", particle_signatures=dyn)
    writer.write(first, np.ones(2, dtype=np.bool_))
    writer.write(second, np.ones(1, dtype=np.bool_))
    writer.close()

    info = validate_h5_contract(out_h5, expected_version="2.0.0", require_known=True)
    assert info.version == "2.0.0"
    with h5py.File(out_h5, "r") as handle:
        sigs = handle["particle_signatures"]
        pdg_table = sigs["raw_pdg"][:]
        # Dynamic signatures collected 11, 22, 211, 2112, 2212, 3122, and 1000180400 in one pass!
        assert {11, 22, 211, 2112, 2212, 3122, 1000180400}.issubset(set(pdg_table.tolist()))
        grp = handle["train"]
        fin_pdg = grp["final_pdg"][:]
        fin_sig = grp["final_property_signature_id"][:]
        fin_mask = grp["final_mask"][:]
        np.testing.assert_array_equal(pdg_table[fin_sig[fin_mask] - 1], fin_pdg[fin_mask])


@pytest.mark.slow
def test_shard_write_retries_writer_constructor_file_not_found(tmp_path, monkeypatch):
    import nutmeg.data.gst_shards as preprocess

    calls = {"writer": 0}

    class DummyWriter:
        def __init__(self, path, group_name, n_events, max_final, compression, h5_shuffle=True):
            calls["writer"] += 1
            if calls["writer"] == 1:
                raise FileNotFoundError("transient split directory race")
            self.path = path
            path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(path, "w") as handle:
                handle.create_group(group_name)

        def close(self):
            pass

        def abort(self):
            pass

    monkeypatch.setattr(preprocess, "_SplitWriter", DummyWriter)
    monkeypatch.setattr(preprocess, "_validate_source_files", lambda files, n_events: None)
    monkeypatch.setattr(preprocess, "_iter_converted_files", lambda files, keep_pdgs, max_final, workers, **kwargs: iter(()))

    plan = ShardPlan(
        split="val",
        index=0,
        files=(tmp_path / "source.gst.root",),
        n_events=0,
        output=tmp_path / "val" / "sample_val_0000.h5",
    )
    result = _write_shard(
        plan,
        keep_pdgs={11},
        max_final_particles=2,
        compression="gzip",
        workers=1,
        resume=False,
        progress=False,
        transient_retries=1,
    )

    assert result["transient_attempts"] == 2
    assert calls["writer"] == 2
    assert plan.output.exists()


def test_shard_write_source_validation_modes(tmp_path, monkeypatch):
    import nutmeg.data.gst_shards as preprocess

    calls = {"validate": 0}

    class DummyWriter:
        def __init__(self, path, group_name, n_events, max_final, compression, h5_shuffle=True):
            self.path = path
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = h5py.File(path, "w")
            self.handle.create_group(group_name)

        def write(self, chunk, mask):
            pass

        def close(self):
            self.handle.close()

        def abort(self):
            self.handle.close()
            self.path.unlink(missing_ok=True)

    def fake_validate(files, n_events):
        calls["validate"] += 1

    monkeypatch.setattr(preprocess, "_SplitWriter", DummyWriter)
    monkeypatch.setattr(preprocess, "_validate_source_files", fake_validate)
    monkeypatch.setattr(preprocess, "_iter_converted_files", lambda files, keep_pdgs, max_final, workers, **kwargs: iter(()))

    plan = ShardPlan(
        split="val",
        index=0,
        files=(tmp_path / "source.gst.root",),
        n_events=0,
        output=tmp_path / "val" / "sample_val_0000.h5",
    )
    _write_shard(
        plan,
        keep_pdgs={11},
        max_final_particles=2,
        compression="lzf",
        workers=1,
        resume=False,
        progress=False,
        source_validation="convert",
    )
    assert calls["validate"] == 0

    plan2 = ShardPlan(
        split="val",
        index=1,
        files=(tmp_path / "source.gst.root",),
        n_events=0,
        output=tmp_path / "val" / "sample_val_0001.h5",
    )
    _write_shard(
        plan2,
        keep_pdgs={11},
        max_final_particles=2,
        compression="lzf",
        workers=1,
        resume=False,
        progress=False,
        source_validation="metadata",
    )
    assert calls["validate"] == 1


def test_shard_write_respects_batch_byte_budget(tmp_path, monkeypatch):
    import nutmeg.data.gst_shards as preprocess

    keep = {11, 22, 211, 2112, 2212}
    chunks = [
        _convert_arrays(tiny_gst_arrays(), "first.gst.root", keep, max_final=5),
        _convert_arrays(tiny_gst_arrays(), "second.gst.root", keep, max_final=5),
    ]
    files = (tmp_path / "first.gst.root", tmp_path / "second.gst.root")

    def fake_iter_converted_files(paths, keep_pdgs, max_final, workers, **kwargs):
        for path, chunk in zip(paths, chunks, strict=True):
            yield path, chunk, 0.0

    monkeypatch.setattr(preprocess, "_iter_converted_files", fake_iter_converted_files)

    plan = ShardPlan(
        split="val",
        index=0,
        files=files,
        n_events=4,
        output=tmp_path / "val" / "sample_val_0000.h5",
    )
    support = _load_selection_conditions_json(
        '{"conditions":[{"observable":"Q2","subject":{"kind":"event"},"min":0.1,"units":"GeV2","hard":true}]}'
    )
    result = _write_shard(
        plan,
        keep_pdgs=keep,
        max_final_particles=5,
        compression="lzf",
        workers=1,
        resume=False,
        progress=False,
        write_batch_files=99,
        write_batch_bytes=1,
        selection_conditions_json=support,
    )

    assert result["h5_write_batches"] == 2
    with h5py.File(plan.output, "r") as handle:
        source_file = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in handle["val/metadata/source_file"][:]
        ]
        assert handle.attrs["selection_conditions_json"] == support
        assert handle["val"].attrs["selection_conditions_json"] == support
    assert source_file == ["first.gst.root", "first.gst.root", "second.gst.root", "second.gst.root"]










