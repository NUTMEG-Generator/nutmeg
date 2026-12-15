from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from nutmeg.data.h5_contract import (
    CONTRACT_HASH_ATTR,
    CONTRACT_JSON_ATTR,
    CONTRACT_NAME_ATTR,
    CONTRACT_VERSION_ATTR,
    STATUS_LEGACY_UNSTAMPED,
    STATUS_STAMPED,
    H5ContractError,
    audit_h5_tree,
    contract_hash,
    known_contract_hash,
    load_contract_spec,
    read_h5_contract,
    validate_h5_contract,
)
from nutmeg.data.h5_contract import (
    main as h5_contract_main,
)
from nutmeg.data.h5_writer import write_generated_h5_shard


def _write_minimal_rate_file(path):
    with h5py.File(path, "w") as handle:
        split = handle.create_group("train")
        split.attrs["nutmeg_shard_complete"] = True
        split.attrs["nutmeg_shard_events"] = 3
        split.create_dataset("initial_pdg", data=np.asarray([[14, 1000180400]] * 3, dtype=np.int64))

        rate = handle.create_group("rate")
        rate.attrs["contract_version"] = "event_intensity_v1"
        rate.attrs["rate_supervision"] = "event_intensity"
        rate.attrs["rate_contract_hash"] = "abc123def4567890"

        groups = rate.create_group("groups")
        groups.create_dataset("group_id", data=np.asarray([0], dtype=np.int64))

        normalization = rate.create_group("normalization")
        normalization.create_dataset("norm_group_id", data=np.asarray([0], dtype=np.int64))

        group_stats = rate.create_group("group_stats").create_group("train")
        group_stats.create_dataset("group_id", data=np.asarray([0], dtype=np.int64))

        split_rate = split.create_group("rate")
        split_rate.attrs["rate_event_weight_kind"] = "unit_occurrence"


def test_known_gst_event_shard_contract_hash_is_stable():
    spec = load_contract_spec("gst_event_shard", "1.0.0")

    assert spec["name"] == "gst_event_shard"
    assert spec["version"] == "1.0.0"
    assert known_contract_hash("gst_event_shard", "1.0.0") == contract_hash(spec)
    assert known_contract_hash("gst_event_shard", "1.0.0").startswith("sha256:")


def test_unstamped_file_is_legacy_and_rate_contract_is_summarized(tmp_path):
    path = tmp_path / "legacy.h5"
    _write_minimal_rate_file(path)

    info = read_h5_contract(path)

    assert info.status == STATUS_LEGACY_UNSTAMPED
    assert info.split_groups == ["train"]
    assert info.rate_contract is not None
    assert info.rate_contract.root_attrs["rate_contract_hash"] == "abc123def4567890"
    assert info.rate_contract.group_count == 1
    assert info.rate_contract.normalization_count == 1
    assert info.rate_contract.group_stats_counts == {"train": 1}
    assert info.rate_contract.split_rate_attrs["train"]["rate_event_weight_kind"] == "unit_occurrence"
    validate_h5_contract(path, allow_legacy=True)
    with pytest.raises(H5ContractError, match="missing NUTMEG H5 contract stamp"):
        validate_h5_contract(path)


def test_stamped_file_can_be_checked_against_checked_out_spec(tmp_path):
    path = tmp_path / "stamped.h5"
    _write_minimal_rate_file(path)
    spec = load_contract_spec("gst_event_shard", "1.0.0")
    digest = contract_hash(spec)

    with h5py.File(path, "r+") as handle:
        handle.attrs[CONTRACT_NAME_ATTR] = "gst_event_shard"
        handle.attrs[CONTRACT_VERSION_ATTR] = "1.0.0"
        handle.attrs[CONTRACT_HASH_ATTR] = digest
        handle.attrs[CONTRACT_JSON_ATTR] = json.dumps(spec, sort_keys=True, separators=(",", ":"))

    info = validate_h5_contract(path, require_known=True)

    assert info.status == STATUS_STAMPED
    assert info.name == "gst_event_shard"
    assert info.version == "1.0.0"
    assert info.contract_hash == digest
    assert info.contract_json_hash == digest


def test_require_known_rejects_stamped_hash_that_differs_from_spec(tmp_path):
    path = tmp_path / "bad_hash.h5"
    _write_minimal_rate_file(path)
    spec = load_contract_spec("gst_event_shard", "1.0.0")

    with h5py.File(path, "r+") as handle:
        handle.attrs[CONTRACT_NAME_ATTR] = "gst_event_shard"
        handle.attrs[CONTRACT_VERSION_ATTR] = "1.0.0"
        handle.attrs[CONTRACT_HASH_ATTR] = "sha256:bad"
        handle.attrs[CONTRACT_JSON_ATTR] = json.dumps(spec, sort_keys=True, separators=(",", ":"))

    with pytest.raises(H5ContractError, match="does not match checked-out spec"):
        validate_h5_contract(path, require_known=True)


def test_inspector_cli_json_reports_legacy_status(tmp_path, capsys):
    path = tmp_path / "legacy_cli.h5"
    _write_minimal_rate_file(path)

    rc = h5_contract_main(["--json", str(path)])
    out = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert out["status"] == STATUS_LEGACY_UNSTAMPED
    assert out["rate_contract"]["root_attrs"]["contract_version"] == "event_intensity_v1"


def test_wheel_safe_importlib_resources_and_audit_h5_tree(tmp_path):
    spec_v1 = load_contract_spec("gst_event_shard", "1.0.0")
    spec_v2 = load_contract_spec("gst_event_shard", "2.0.0")
    assert spec_v1["version"] == "1.0.0"
    assert spec_v2["version"] == "2.0.0"
    assert known_contract_hash("gst_event_shard", "2.0.0") == contract_hash(spec_v2)

    shard = tmp_path / "generated" / "sample_0000.h5"
    initial_pdg = np.asarray([[14, 1000180400], [14, 1000180400]], dtype=np.int64)
    initial_p4 = np.asarray(
        [[[2.0, 0.0, 0.0, 2.0], [37.2155, 0.0, 0.0, 0.0]], [[3.0, 0.0, 0.0, 3.0], [37.2155, 0.0, 0.0, 0.0]]],
        dtype=np.float32,
    )
    final_pdg = np.asarray([[13, 2212, 0], [13, 3122, 211]], dtype=np.int64)
    final_p3 = np.asarray(
        [[[0.1, 0.0, 1.2], [-0.1, 0.0, 0.8], [0.0, 0.0, 0.0]], [[0.2, 0.0, 1.8], [-0.1, 0.1, 0.7], [-0.1, -0.1, 0.5]]],
        dtype=np.float32,
    )
    final_mask = final_pdg != 0
    write_generated_h5_shard(
        shard,
        {
            "initial_pdg": initial_pdg,
            "initial_p4": initial_p4,
            "initial_mask": np.ones((2, 2), dtype=np.bool_),
            "final_pdg": final_pdg,
            "final_p3": final_p3,
            "final_mask": final_mask,
        },
        split="generated",
    )
    report = audit_h5_tree(tmp_path, expected_version="2.0.0", require_known=True)
    assert report["summary"]["status_counts"] == {"ok": 1}
    assert report["files"][0]["contract"]["version"] == "2.0.0"
