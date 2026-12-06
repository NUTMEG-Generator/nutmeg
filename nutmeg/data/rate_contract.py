from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import yaml

from .rate_normalization import (
    load_group_spline_xsec_table,
    materialize_normalization_sources,
    rate_flux_values,
)
from .selection import selection_tensors_from_conditions
from .vocab import SpeciesTable, default_species_table

if TYPE_CHECKING:
    # Only used in type annotations; h5py is imported lazily at runtime inside
    # the functions that actually touch HDF5 (keeps it an optional/local dep).
    import h5py


RATE_CONTRACT_VERSION = "event_intensity_v1"
# Optional /rate (and reference-table) attribute: what a reference row measures.
REFERENCE_MEASURE_DISCRETE = "discrete_energy_points_unit_fluence"
REFERENCE_MEASURE_FLUX_HISTOGRAM = "flux_histogram_with_bin_widths"
RATE_SUPERVISION_EVENT_INTENSITY = "event_intensity"
RATE_SUPERVISION_SPLINE_XSEC_LOG = "spline_xsec_log"
RATE_SUPERVISION_LABEL_REGRESSION = "label_regression"
BEAM_LEPTON_ABS_PDGS = {11, 12, 13, 14, 15, 16}
GENERATOR_EVENT_WEIGHT_KINDS = {"genie_wght", "generator_event_weight"}
# NUISANCE NUISFLAT banks: metadata/wght x fScaleFactor of the source file x a
# per-cell exposure factor (see nutmeg.data.nuisflat_rate).
NUISANCE_FSCALE_EVENT_WEIGHT_KIND = "nuisance_fscale_wght"

RATE_SELECTION_DATASET_NAMES = {
    "selection_observable_id": "observable_id",
    "selection_subject_kind_id": "subject_kind_id",
    "selection_subject_species_id": "subject_species_id",
    "selection_subject_group_id": "subject_group_id",
    "selection_subject_role_id": "subject_role_id",
    "selection_value": "value",
    "selection_bound_mask": "bound_mask",
    "selection_hard_mask": "hard_mask",
    "selection_mask": "mask",
}


@dataclass(frozen=True)
class RateCampaignSpec:
    payload: dict[str, Any]
    hash: str
    source_path: Path | None = None


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)


def load_rate_campaign_spec(path: str | Path) -> RateCampaignSpec:
    source = Path(path).expanduser()
    with source.open("r", encoding="utf-8") as handle:
        if source.suffix.lower() in {".yaml", ".yml"}:
            payload = yaml.safe_load(handle) or {}
        else:
            payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"rate campaign spec must be a mapping: {source}")
    normalized = normalize_rate_campaign_spec(dict(payload))
    return RateCampaignSpec(
        payload=normalized,
        hash=hashlib.sha256(canonical_json(normalized).encode("utf-8")).hexdigest()[:16],
        source_path=source,
    )


def normalize_rate_campaign_spec(payload: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    groups_raw = out.get("groups")
    if groups_raw is None:
        groups_raw = [out.get("group", out)]
    if not isinstance(groups_raw, Sequence) or isinstance(groups_raw, (str, bytes)):
        raise ValueError("rate campaign spec requires a groups list")
    groups: list[dict[str, Any]] = []
    seen: set[int] = set()
    for index, raw_group in enumerate(groups_raw):
        if not isinstance(raw_group, Mapping):
            raise ValueError(f"rate campaign groups[{index}] must be a mapping")
        group = dict(raw_group)
        group_id = int(group.get("group_id", index))
        if group_id in seen:
            raise ValueError(f"duplicate rate group_id={group_id}")
        seen.add(group_id)
        group["group_id"] = group_id
        group["name"] = str(group.get("name", f"group_{group_id}"))
        group["norm_group_id"] = int(group.get("norm_group_id", group_id))
        if "projectile_pdg" in group:
            group["projectile_pdg"] = int(group["projectile_pdg"])
        if "target_pdg_or_code" in group:
            group["target_pdg_or_code"] = int(group["target_pdg_or_code"])
        elif "target_pdg" in group:
            group["target_pdg_or_code"] = int(group["target_pdg"])
        group["support"] = dict(group.get("support", group.get("final_support", {"conditions": []})) or {"conditions": []})
        group["exposure_domain"] = dict(group.get("exposure_domain", {}) or {})
        group["flux"] = _normalize_kind_params(group.get("flux"), "uniform")
        group["proposal"] = _normalize_kind_params(group.get("proposal"), "explicit_reference")
        group["event_weight"] = _normalize_event_weight(group.get("event_weight"))
        group["reference"] = _normalize_reference(group.get("reference"), group["name"])
        group["absolute_normalization_mode"] = str(group.get("absolute_normalization_mode", group.get("normalization_mode", "frozen_offset")) or "frozen_offset")
        group["absolute_calibrated"] = bool(group.get("absolute_calibrated", False))
        groups.append(group)
    out["groups"] = groups
    out = materialize_normalization_sources(out)
    if "normalization" in out and out["normalization"] is None:
        out["normalization"] = []
    return out


def write_rate_contract_to_h5(
    handle: h5py.File,
    split: str,
    spec: RateCampaignSpec,
    *,
    force: bool = False,
    compression: str | None = "gzip",
    validate_scan_rows: bool = True,
) -> dict[str, Any]:
    import h5py  # noqa: F401

    if split not in handle:
        raise ValueError(f"HDF5 file has no split group {split!r}")
    split_group = handle[split]
    if "/rate" in handle:
        existing_hash = _decode_attr(handle["/rate"].attrs.get("rate_contract_hash"))
        if existing_hash == spec.hash and not force:
            validate_rate_contract(handle, split, expected_hash=spec.hash)
            return {"skipped": True, "rate_contract_hash": spec.hash}
        if not force:
            raise ValueError("HDF5 file already has a different /rate contract; pass force=True to replace it")
    if "rate" in split_group:
        if not force:
            raise ValueError(f"HDF5 split {split!r} already has rate fields; pass force=True to replace them")

    n_events = _event_count(split_group)
    event_payload = _event_rate_payload(split_group, spec.payload, n_events)

    if "/rate" in handle:
        del handle["/rate"]
    if "rate" in split_group:
        del split_group["rate"]

    rate_root = handle.create_group("rate")
    rate_root.attrs["contract_version"] = RATE_CONTRACT_VERSION
    rate_root.attrs["rate_supervision"] = RATE_SUPERVISION_EVENT_INTENSITY
    rate_root.attrs["rate_contract_hash"] = spec.hash
    rate_root.attrs["description"] = str(spec.payload.get("description", "event-intensity rate learning contract"))
    if spec.source_path is not None:
        rate_root.attrs["spec_source_path"] = str(spec.source_path)
    rate_root.attrs["spec_json"] = canonical_json(spec.payload)
    if spec.payload.get("reference_measure"):
        # Descriptive marker (optional): e.g. discrete energy points with unit
        # fluence, whose rate_ref_bin_volume = 1 is not an energy width.
        rate_root.attrs["reference_measure"] = str(spec.payload["reference_measure"])

    rate_split = split_group.create_group("rate")
    for key, value in event_payload.items():
        if key == "attrs":
            continue
        rate_split.create_dataset(key, data=value, compression=compression)
    for key, value in event_payload["attrs"].items():
        rate_split.attrs[key] = value

    _write_groups(rate_root, spec.payload, compression=compression)
    _write_group_stats(rate_root, split, event_payload, compression=compression)
    _write_references(rate_root, split_group, spec.payload, compression=compression)
    _write_normalization(rate_root, spec.payload, compression=compression)
    validate_rate_contract(handle, split, expected_hash=spec.hash, scan_rows=bool(validate_scan_rows))
    return {"skipped": False, "rate_contract_hash": spec.hash, "active_events": int(event_payload["rate_learning_mask"].sum())}


def validate_rate_contract(
    handle: h5py.File,
    split: str,
    *,
    expected_hash: str | None = None,
    scan_rows: bool = True,
    row_indices: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    diagnostics = rate_contract_diagnostics(
        handle,
        split,
        expected_hash=expected_hash,
        scan_rows=scan_rows,
        row_indices=row_indices,
    )
    if diagnostics.get("target_group_mismatch_count", 0):
        raise ValueError(_format_rate_row_mismatch(diagnostics))
    if diagnostics.get("active_rows_without_group_count", 0):
        examples = diagnostics.get("active_rows_without_group_examples", [])
        raise ValueError(
            "active rate rows have no matching /rate/groups initial-state entry: "
            f"count={diagnostics['active_rows_without_group_count']} examples={examples}"
        )
    missing_generator_weight = diagnostics.get("missing_generator_weight_metadata_groups", [])
    if missing_generator_weight:
        raise ValueError(f"genie_wght event weights require <split>/metadata/wght for groups={missing_generator_weight}")
    mismatched_generator_weight = diagnostics.get("genie_wght_event_weight_mismatch_groups", [])
    if mismatched_generator_weight:
        raise ValueError(
            "genie_wght rate_event_weight must match <split>/metadata/wght for active rows: "
            f"{mismatched_generator_weight[:8]}"
        )
    nuisance_mismatch = diagnostics.get("nuisance_fscale_wght_mismatch_groups", [])
    if nuisance_mismatch:
        raise ValueError(
            f"{NUISANCE_FSCALE_EVENT_WEIGHT_KIND} rate_event_weight does not match metadata/wght x "
            f"/source_files/fScaleFactor x the declared cell exposure: {nuisance_mismatch[:8]}"
        )
    unit_nonunit = diagnostics.get("unit_occurrence_nonunit_generator_weight_groups", [])
    if unit_nonunit:
        raise ValueError(
            "unit_occurrence event weights require preserved generator weights to be unity for active rows: "
            f"{unit_nonunit[:8]}"
        )
    spline_nonunit = diagnostics.get("spline_xsec_nonunit_generator_weight_groups", [])
    if spline_nonunit:
        raise ValueError(
            "spline_xsec event weights cannot ignore non-unit preserved generator weights without "
            f"an explicit override: {spline_nonunit[:8]}"
        )
    bad_proposal = diagnostics.get("spline_xsec_reference_proposal_mismatch_groups", [])
    if bad_proposal:
        raise ValueError(
            "spline_xsec event weights require event rows sampled from the declared reference proposal; "
            f"energy histogram is inconsistent for groups={bad_proposal[:8]}"
        )
    missing_stats = diagnostics.get("missing_group_stats", [])
    extra_stats = diagnostics.get("extra_group_stats", [])
    if missing_stats or extra_stats:
        raise ValueError(f"/rate/group_stats/{split} does not match active rows: missing={missing_stats} extra={extra_stats}")
    mismatched_stats = diagnostics.get("mismatched_group_stats", [])
    if mismatched_stats:
        raise ValueError(f"/rate/group_stats/{split} values do not match event rows: {mismatched_stats[:8]}")
    missing_ref = diagnostics.get("missing_reference_groups", [])
    if missing_ref:
        raise ValueError(f"active rate groups missing positive-weight reference rows: {missing_ref}")
    missing_norm = diagnostics.get("missing_normalization_norm_groups", [])
    if missing_norm:
        raise ValueError(f"active rate norm groups missing /rate/normalization rows: {missing_norm}")
    invalid_norm = diagnostics.get("invalid_normalization_norm_groups", [])
    if invalid_norm:
        raise ValueError(f"active rate norm groups have invalid /rate/normalization rows: {invalid_norm}")
    return diagnostics


def rate_contract_diagnostics(
    handle: h5py.File,
    split: str,
    *,
    expected_hash: str | None = None,
    scan_rows: bool = True,
    row_indices: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Return structural and row-level diagnostics for an event-intensity H5 contract."""

    if "rate" not in handle:
        raise ValueError("event-intensity rate learning requires /rate contract group")
    root = handle["rate"]
    if _decode_attr(root.attrs.get("contract_version")) != RATE_CONTRACT_VERSION:
        raise ValueError(f"/rate contract_version must be {RATE_CONTRACT_VERSION!r}")
    if _decode_attr(root.attrs.get("rate_supervision")) != RATE_SUPERVISION_EVENT_INTENSITY:
        raise ValueError("/rate rate_supervision must be 'event_intensity'")
    if expected_hash is not None and _decode_attr(root.attrs.get("rate_contract_hash")) != str(expected_hash):
        raise ValueError("HDF5 /rate contract hash does not match the requested campaign spec")
    if split not in handle:
        raise ValueError(f"HDF5 file has no split group {split!r}")
    group = handle[split]
    if "rate" not in group:
        raise ValueError(f"HDF5 split {split!r} has no rate group")
    rate_group = group["rate"]
    n = _event_count(group)
    required = ("rate_learning_mask", "rate_event_weight", "rate_group_id", "rate_norm_group_id")
    for key in required:
        if key not in rate_group:
            raise ValueError(f"HDF5 split {split!r}/rate missing {key}")
        if int(rate_group[key].shape[0]) != n:
            raise ValueError(f"HDF5 split {split!r}/rate/{key} has wrong row count")
    if "reference" not in root or not root["reference"].keys():
        raise ValueError("/rate/reference must contain at least one table")
    if "group_stats" not in root or split not in root["group_stats"]:
        raise ValueError(f"/rate/group_stats/{split} is required")
    stats = root["group_stats"][split]
    for key in ("group_id", "event_count", "event_weight_sum"):
        if key not in stats:
            raise ValueError(f"/rate/group_stats/{split} missing {key}")
    group_records = _read_rate_group_records(root)
    out: dict[str, Any] = {
        "split": split,
        "n_events": n,
        "contract_version": _decode_attr(root.attrs.get("contract_version")),
        "rate_supervision": _decode_attr(root.attrs.get("rate_supervision")),
        "rate_contract_hash": _decode_attr(root.attrs.get("rate_contract_hash")),
        "root_group_count": len(group_records),
        "target_pdg_or_code_by_group": {int(g["group_id"]): int(g.get("target_pdg_or_code", 0)) for g in group_records},
        "norm_group_id_by_group": {int(g["group_id"]): int(g.get("norm_group_id", g["group_id"])) for g in group_records},
        "normalization_row_count": int(root["normalization"]["group_id"].shape[0]) if "normalization" in root else 0,
        "active_event_count": 0,
        "active_group_count": 0,
        "active_groups": [],
        "active_norm_groups": [],
        "target_unique_count": 0,
        "target_pdg_or_code": [],
        "target_group_mismatch_count": 0,
        "active_rows_without_group_count": 0,
        "missing_group_stats": [],
        "extra_group_stats": [],
        "mismatched_group_stats": [],
        "missing_reference_groups": [],
        "missing_normalization_norm_groups": [],
        "invalid_normalization_norm_groups": [],
        "spline_xsec_reference_proposal_mismatch_groups": [],
        "missing_generator_weight_metadata_groups": [],
        "genie_wght_event_weight_mismatch_groups": [],
        "unit_occurrence_nonunit_generator_weight_groups": [],
        "spline_xsec_nonunit_generator_weight_groups": [],
        "nuisance_fscale_wght_mismatch_groups": [],
    }
    if not scan_rows:
        return out
    row_indices_arr = _normalize_row_indices(row_indices, n)
    selector: slice | np.ndarray = slice(None) if row_indices_arr is None else row_indices_arr
    row_numbers = np.arange(n, dtype=np.int64) if row_indices_arr is None else row_indices_arr

    active = np.asarray(rate_group["rate_learning_mask"][selector], dtype=np.bool_)
    weights = np.asarray(rate_group["rate_event_weight"][selector], dtype=np.float64)
    group_id = np.asarray(rate_group["rate_group_id"][selector], dtype=np.int64)
    norm_group_id = np.asarray(rate_group["rate_norm_group_id"][selector], dtype=np.int64)
    if active.any() and (not np.isfinite(weights[active]).all() or (weights[active] < 0.0).any()):
        raise ValueError("rate_event_weight must be finite and nonnegative for active rows")
    active_groups = set(int(x) for x in np.unique(group_id[active]))
    active_norm_groups = set(int(x) for x in np.unique(norm_group_id[active]))
    out["active_event_count"] = int(active.sum())
    out["active_group_count"] = len(active_groups)
    out["active_groups"] = sorted(active_groups)
    out["active_norm_groups"] = sorted(active_norm_groups)
    if active.any() and (np.any(group_id[active] < 0) or np.any(norm_group_id[active] < 0)):
        bad_rows = row_numbers[active & ((group_id < 0) | (norm_group_id < 0))]
        out["active_rows_without_group_count"] = int(bad_rows.shape[0])
        out["active_rows_without_group_examples"] = [int(x) for x in bad_rows[:8]]

    if "initial_pdg" in group:
        initial_pdg = np.asarray(group["initial_pdg"][selector], dtype=np.int64)
        initial_p4 = np.asarray(group["initial_p4"][selector], dtype=np.float32) if "initial_p4" in group else np.zeros((*initial_pdg.shape, 4), dtype=np.float32)
        initial_mask = np.asarray(
            group["initial_mask"][selector] if "initial_mask" in group else np.ones(initial_pdg.shape, dtype=np.bool_),
            dtype=np.bool_,
        )
        beam_idx = _beam_slot(initial_pdg, initial_mask)
        projectile_pdg = _initial_projectile_pdg(initial_pdg, beam_idx)
        target_pdg = _initial_target_pdg(initial_pdg, initial_mask, beam_idx)
        target_basis = target_pdg[active] if active.any() else target_pdg
        target_values = sorted(int(x) for x in np.unique(target_basis))
        out["target_unique_count"] = len(target_values)
        out["target_pdg_or_code"] = target_values
        expected_group_id, expected_norm_group_id = _expected_event_rate_ids(group_records, projectile_pdg, target_pdg)
        check_rows = active | (group_id >= 0) | (norm_group_id >= 0)
        group_mismatch = check_rows & ((expected_group_id != group_id) | (expected_norm_group_id != norm_group_id))
        if bool(group_mismatch.any()):
            mismatch_idx = np.flatnonzero(group_mismatch)
            out["target_group_mismatch_count"] = int(mismatch_idx.shape[0])
            out["target_group_mismatch_examples"] = [
                {
                    "row": int(row_numbers[i]),
                    "projectile_pdg": int(projectile_pdg[i]),
                    "target_pdg_or_code": int(target_pdg[i]),
                    "expected_rate_group_id": int(expected_group_id[i]),
                    "actual_rate_group_id": int(group_id[i]),
                    "expected_rate_norm_group_id": int(expected_norm_group_id[i]),
                    "actual_rate_norm_group_id": int(norm_group_id[i]),
                }
                for i in mismatch_idx[:8]
            ]
        unmatched_active = active & (expected_group_id < 0)
        if bool(unmatched_active.any()) and not _rate_contract_allows_unmatched(root):
            bad_rows = row_numbers[unmatched_active]
            out["active_rows_without_group_count"] = int(out["active_rows_without_group_count"]) + int(bad_rows.shape[0])
            out["active_rows_without_group_examples"] = [int(x) for x in bad_rows[:8]]
        if row_indices_arr is None:
            projectile_energy = initial_p4[np.arange(initial_p4.shape[0]), beam_idx, 0].astype(np.float64)
            out["spline_xsec_reference_proposal_mismatch_groups"] = _spline_xsec_reference_proposal_mismatches(
                root,
                rate_group,
                active,
                group_id,
                projectile_energy,
            )

    out.update(_generator_event_weight_diagnostics(root, group, rate_group, active, group_id, weights))
    if row_indices_arr is None:
        out["nuisance_fscale_wght_mismatch_groups"] = _nuisance_fscale_weight_mismatches(
            root, group, rate_group, active, group_id, weights
        )

    stats_groups = set(int(x) for x in np.asarray(stats["group_id"][:], dtype=np.int64).tolist())
    if len(stats_groups) != int(stats["group_id"].shape[0]):
        raise ValueError(f"/rate/group_stats/{split}/group_id contains duplicate group ids")
    missing_stats = active_groups - stats_groups
    extra_stats = stats_groups - active_groups if row_indices_arr is None else set()
    out["missing_group_stats"] = sorted(missing_stats)
    out["extra_group_stats"] = sorted(extra_stats)
    if row_indices_arr is None:
        out["mismatched_group_stats"] = _group_stats_mismatches(stats, group_id, weights, active)
    ref_groups: set[int] = set()
    for ref in root["reference"].values():
        for key in ("initial_pdg", "initial_p4", "initial_mask", "rate_ref_weight", "rate_group_id", "rate_norm_group_id", "rate_ref_mask"):
            if key not in ref:
                raise ValueError(f"reference table {ref.name} missing {key}")
        ref_mask = np.asarray(ref["rate_ref_mask"][:], dtype=np.bool_)
        ref_weight = np.asarray(ref["rate_ref_weight"][:], dtype=np.float64)
        if ref_mask.any() and (not np.isfinite(ref_weight[ref_mask]).all() or (ref_weight[ref_mask] < 0.0).any()):
            raise ValueError(f"reference table {ref.name} has invalid rate_ref_weight")
        for gid in np.unique(np.asarray(ref["rate_group_id"][:], dtype=np.int64)[ref_mask & (ref_weight > 0.0)]):
            ref_groups.add(int(gid))
    out["missing_reference_groups"] = sorted(active_groups - ref_groups)
    out["missing_normalization_norm_groups"] = _missing_required_normalization_groups(root, group_records, active_groups, active_norm_groups)
    out["invalid_normalization_norm_groups"] = _invalid_required_normalization_groups(root, group_records, active_groups, active_norm_groups)
    return out


def rate_contract_signature(path: str | Path, split: str) -> dict[str, Any]:
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            root = handle.get("rate")
            if root is None:
                return {}
            out = {
                "contract_version": _decode_attr(root.attrs.get("contract_version")),
                "rate_supervision": _decode_attr(root.attrs.get("rate_supervision")),
                "rate_contract_hash": _decode_attr(root.attrs.get("rate_contract_hash")),
            }
            if "groups" in root and "group_id" in root["groups"]:
                out["root_group_count"] = int(root["groups"]["group_id"].shape[0])
            if "normalization" in root and "group_id" in root["normalization"]:
                out["normalization_row_count"] = int(root["normalization"]["group_id"].shape[0])
            if split in handle and "rate" in handle[split]:
                out["split_rate_fields"] = sorted(handle[split]["rate"].keys())
            return out
    except OSError:
        return {}


def _normalize_row_indices(row_indices: Sequence[int] | np.ndarray | None, n_events: int) -> np.ndarray | None:
    if row_indices is None:
        return None
    out = np.asarray(row_indices, dtype=np.int64).reshape(-1)
    if out.size and (int(out.min()) < 0 or int(out.max()) >= int(n_events)):
        raise ValueError("rate contract row_indices are outside the split event range")
    return out


def _read_rate_group_records(root: h5py.Group) -> list[dict[str, Any]]:
    if "groups" not in root:
        raise ValueError("/rate/groups table is required")
    table = root["groups"]
    required = ("group_id", "norm_group_id", "projectile_pdg", "target_pdg_or_code")
    for key in required:
        if key not in table:
            raise ValueError(f"/rate/groups missing {key}")
    gids = np.asarray(table["group_id"][:], dtype=np.int64)
    if len(set(int(x) for x in gids.tolist())) != int(gids.shape[0]):
        raise ValueError("/rate/groups/group_id contains duplicate group ids")
    norm_ids = np.asarray(table["norm_group_id"][:], dtype=np.int64)
    projectile = np.asarray(table["projectile_pdg"][:], dtype=np.int64)
    target = np.asarray(table["target_pdg_or_code"][:], dtype=np.int64)
    modes = (
        [_decode_attr(value) or "frozen_offset" for value in table["absolute_normalization_mode"][:]]
        if "absolute_normalization_mode" in table
        else ["frozen_offset"] * int(gids.shape[0])
    )
    calibrated = (
        np.asarray(table["absolute_calibrated"][:], dtype=np.bool_)
        if "absolute_calibrated" in table
        else np.zeros(int(gids.shape[0]), dtype=np.bool_)
    )
    return [
        {
            "group_id": int(gid),
            "norm_group_id": int(norm),
            "projectile_pdg": int(proj),
            "target_pdg_or_code": int(tgt),
            "absolute_normalization_mode": str(mode or "frozen_offset"),
            "absolute_calibrated": bool(cal),
        }
        for gid, norm, proj, tgt, mode, cal in zip(gids, norm_ids, projectile, target, modes, calibrated, strict=True)
    ]


def _expected_event_rate_ids(
    groups: Sequence[Mapping[str, Any]],
    projectile_pdg: np.ndarray,
    target_pdg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    expected_group_id = np.full(projectile_pdg.shape[0], -1, dtype=np.int64)
    expected_norm_group_id = np.full(projectile_pdg.shape[0], -1, dtype=np.int64)
    assigned = np.zeros(projectile_pdg.shape[0], dtype=np.bool_)
    for group, rows in _rate_group_row_assignments(groups, projectile_pdg, target_pdg):
        group_id = int(group["group_id"])
        norm_group_id = int(group.get("norm_group_id", group_id))
        overlap = rows & assigned
        if bool(overlap.any()):
            raise ValueError(
                f"/rate/groups are not disjoint; group_id={group_id} overlaps "
                f"{int(overlap.sum())} already-assigned event rows"
            )
        assigned |= rows
        expected_group_id[rows] = group_id
        expected_norm_group_id[rows] = norm_group_id
    return expected_group_id, expected_norm_group_id


def _rate_contract_allows_unmatched(root: h5py.Group) -> bool:
    raw = _decode_attr(root.attrs.get("spec_json"))
    if not raw:
        return False
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return False
    return bool(payload.get("allow_unmatched_initial_state", False)) if isinstance(payload, Mapping) else False


def _group_stats_mismatches(
    stats: h5py.Group,
    group_id: np.ndarray,
    weights: np.ndarray,
    active: np.ndarray,
) -> list[dict[str, Any]]:
    stat_gid = np.asarray(stats["group_id"][:], dtype=np.int64)
    stat_count = np.asarray(stats["event_count"][:], dtype=np.int64)
    stat_sum = np.asarray(stats["event_weight_sum"][:], dtype=np.float64)
    stat_sum2 = (
        np.asarray(stats["event_weight2_sum"][:], dtype=np.float64)
        if "event_weight2_sum" in stats
        else None
    )
    stat_index = {int(gid): idx for idx, gid in enumerate(stat_gid.tolist())}
    out: list[dict[str, Any]] = []
    for gid in sorted(int(x) for x in np.unique(group_id[active])):
        rows = active & (group_id == gid)
        idx = stat_index.get(gid)
        if idx is None:
            continue
        expected_count = int(rows.sum())
        expected_sum = float(weights[rows].sum())
        if int(stat_count[idx]) != expected_count or not np.isclose(float(stat_sum[idx]), expected_sum, rtol=1.0e-8, atol=1.0e-10):
            out.append(
                {
                    "group_id": gid,
                    "event_count": int(stat_count[idx]),
                    "expected_event_count": expected_count,
                    "event_weight_sum": float(stat_sum[idx]),
                    "expected_event_weight_sum": expected_sum,
                }
            )
            continue
        if stat_sum2 is not None:
            expected_sum2 = float(np.square(weights[rows]).sum())
            if not np.isclose(float(stat_sum2[idx]), expected_sum2, rtol=1.0e-8, atol=1.0e-10):
                out.append(
                    {
                        "group_id": gid,
                        "event_weight2_sum": float(stat_sum2[idx]),
                        "expected_event_weight2_sum": expected_sum2,
                    }
                )
    return out


def _generator_event_weight_diagnostics(
    root: h5py.Group,
    split_group: h5py.Group,
    split_rate_group: h5py.Group,
    active: np.ndarray,
    group_id: np.ndarray,
    rate_event_weight: np.ndarray,
) -> dict[str, list[dict[str, Any]] | list[int]]:
    event_weight_kind = _event_weight_kind_by_group(split_rate_group)
    overrides = _event_weight_nonunit_generator_weight_override_by_group(split_rate_group)
    out: dict[str, list[dict[str, Any]] | list[int]] = {
        "missing_generator_weight_metadata_groups": [],
        "genie_wght_event_weight_mismatch_groups": [],
        "unit_occurrence_nonunit_generator_weight_groups": [],
        "spline_xsec_nonunit_generator_weight_groups": [],
    }
    if not active.any():
        return out
    metadata = split_group.get("metadata")
    source_weight = None
    if metadata is not None and "wght" in metadata:
        source_weight = np.asarray(metadata["wght"][:], dtype=np.float64)
        if source_weight.shape != rate_event_weight.shape:
            raise ValueError(f"{split_group.name}/metadata/wght has wrong row count")
    for gid in sorted(int(x) for x in np.unique(group_id[active])):
        kind = event_weight_kind.get(gid, event_weight_kind.get(-1, ""))
        if kind not in {"genie_wght", "unit_occurrence", "spline_xsec"}:
            continue
        rows = active & (group_id == gid)
        if source_weight is None:
            if kind == "genie_wght":
                out["missing_generator_weight_metadata_groups"].append(gid)
            continue
        source = source_weight[rows]
        if source.size and (not np.isfinite(source).all() or (source < 0.0).any()):
            raise ValueError(f"{split_group.name}/metadata/wght must be finite and nonnegative for active rate rows")
        nonunit = _nonunit_mask(source)
        if kind == "genie_wght":
            target = rate_event_weight[rows]
            mismatch = not np.allclose(target, source, rtol=1.0e-8, atol=1.0e-10)
            if mismatch:
                out["genie_wght_event_weight_mismatch_groups"].append(
                    _generator_weight_summary(gid, source, target)
                )
        elif kind == "unit_occurrence" and bool(nonunit.any()):
            out["unit_occurrence_nonunit_generator_weight_groups"].append(
                _generator_weight_summary(gid, source, rate_event_weight[rows])
            )
        elif kind == "spline_xsec" and bool(nonunit.any()) and not bool(overrides.get(gid, overrides.get(-1, False))):
            out["spline_xsec_nonunit_generator_weight_groups"].append(
                _generator_weight_summary(gid, source, rate_event_weight[rows])
            )
    return out


def _nuisance_fscale_weight_mismatches(
    root: h5py.Group,
    split_group: h5py.Group,
    split_rate_group: h5py.Group,
    active: np.ndarray,
    group_id: np.ndarray,
    rate_event_weight: np.ndarray,
) -> list[dict[str, Any]]:
    """Recompute ``nuisance_fscale_wght`` rows from metadata/wght and /source_files."""

    kinds = _event_weight_kind_by_group(split_rate_group)
    if NUISANCE_FSCALE_EVENT_WEIGHT_KIND not in set(kinds.values()):
        return []
    from .nuisflat_rate import nuisance_event_weights

    spec = json.loads(_decode_attr(root.attrs.get("spec_json")) or "{}")
    groups = {int(g["group_id"]): g for g in spec.get("groups", []) if isinstance(g, Mapping)}
    out: list[dict[str, Any]] = []
    for gid in sorted(int(x) for x in np.unique(group_id[active])):
        if kinds.get(gid, kinds.get(-1, "")) != NUISANCE_FSCALE_EVENT_WEIGHT_KIND:
            continue
        group = groups.get(gid)
        rows = active & (group_id == gid)
        if group is None:
            out.append({"group_id": gid, "error": "group missing from spec_json"})
            continue
        try:
            expected = nuisance_event_weights(split_group, group, rows)
        except (KeyError, ValueError) as exc:
            out.append({"group_id": gid, "error": str(exc)})
            continue
        actual = rate_event_weight[rows]
        if not np.allclose(actual, expected, rtol=1.0e-9, atol=0.0):
            out.append(
                {
                    "group_id": gid,
                    "event_count": int(rows.sum()),
                    "max_rel_dev": float(np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1.0e-300))),
                }
            )
    return out


def _nonunit_mask(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.isfinite(values) & ~np.isclose(values, 1.0, rtol=1.0e-8, atol=1.0e-10)


def _generator_weight_summary(gid: int, source: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    finite_source = source[np.isfinite(source)]
    finite_target = target[np.isfinite(target)]
    summary: dict[str, Any] = {"group_id": int(gid), "event_count": int(source.shape[0])}
    if finite_source.size:
        summary.update(
            {
                "source_wght_min": float(finite_source.min()),
                "source_wght_max": float(finite_source.max()),
                "source_wght_mean": float(finite_source.mean()),
            }
        )
    if finite_target.size:
        summary.update(
            {
                "rate_event_weight_min": float(finite_target.min()),
                "rate_event_weight_max": float(finite_target.max()),
                "rate_event_weight_mean": float(finite_target.mean()),
            }
        )
    return summary


def _spline_xsec_reference_proposal_mismatches(
    root: h5py.Group,
    split_rate_group: h5py.Group,
    active: np.ndarray,
    group_id: np.ndarray,
    projectile_energy: np.ndarray,
) -> list[dict[str, Any]]:
    event_weight_kind = _event_weight_kind_by_group(split_rate_group)
    proposal_kind = _proposal_kind_by_group(root)
    reference = _reference_by_group(root)
    out: list[dict[str, Any]] = []
    for gid in sorted(int(x) for x in np.unique(group_id[active])):
        if event_weight_kind.get(gid, event_weight_kind.get(-1, "")) != "spline_xsec":
            continue
        proposal = proposal_kind.get(gid, "")
        if proposal not in {"explicit_reference", "reference", "uniform", "flat"}:
            continue
        ref = reference.get(gid)
        if ref is None:
            continue
        rows = active & (group_id == gid) & np.isfinite(projectile_energy)
        n_events = int(rows.sum())
        edges = _reference_energy_edges(ref["energy"], ref["width"])
        if edges is None or edges.size < 3:
            continue
        n_bins = int(edges.size - 1)
        if n_events < max(200, 5 * n_bins):
            continue
        counts, _ = np.histogram(projectile_energy[rows], bins=edges)
        q_i, _ = np.histogram(ref["energy"], bins=edges, weights=ref["weight"])
        finite = q_i > 0.0
        if int(finite.sum()) < 3:
            continue
        expected = float(n_events) * q_i[finite] / max(float(q_i[finite].sum()), 1.0e-12)
        valid = expected >= 5.0
        if int(valid.sum()) < 3:
            continue
        observed = counts[finite][valid].astype(np.float64)
        expected = expected[valid]
        ratio = observed / np.maximum(expected, 1.0e-12)
        positive = ratio > 0.0
        if int(positive.sum()) < 3:
            continue
        ratio_spread = float(np.max(ratio[positive]) / max(float(np.min(ratio[positive])), 1.0e-12))
        chi2_per_bin = float(np.mean(np.square(observed - expected) / np.maximum(expected, 1.0)))
        if ratio_spread > 4.0 and chi2_per_bin > 25.0:
            out.append(
                {
                    "group_id": gid,
                    "proposal_kind": proposal,
                    "event_weight_kind": "spline_xsec",
                    "event_count": n_events,
                    "reference_bin_count": n_bins,
                    "count_ratio_spread": ratio_spread,
                    "chi2_per_bin": chi2_per_bin,
                }
            )
    return out


def _event_weight_kind_by_group(split_rate_group: h5py.Group) -> dict[int, str]:
    raw = _decode_attr(split_rate_group.attrs.get("rate_event_weight_kinds_json"))
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, Mapping):
            out: dict[int, str] = {}
            for key, value in parsed.items():
                try:
                    out[int(key)] = _normalize_event_weight_kind(str(value))
                except (TypeError, ValueError):
                    continue
            if out:
                return out
    kind = _decode_attr(split_rate_group.attrs.get("rate_event_weight_kind")) or ""
    return {} if not kind or kind == "mixed" else {-1: _normalize_event_weight_kind(kind)}


def _event_weight_nonunit_generator_weight_override_by_group(split_rate_group: h5py.Group) -> dict[int, bool]:
    raw = _decode_attr(split_rate_group.attrs.get("rate_event_weight_nonunit_generator_weight_override_json"))
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {}
        if isinstance(parsed, Mapping):
            out: dict[int, bool] = {}
            for key, value in parsed.items():
                try:
                    out[int(key)] = bool(value)
                except (TypeError, ValueError):
                    continue
            if out:
                return out
    raw_single = _decode_attr(split_rate_group.attrs.get("rate_event_weight_nonunit_generator_weight_override"))
    if raw_single is None:
        return {}
    return {-1: raw_single.lower() in {"1", "true", "yes", "y"}}


def _proposal_kind_by_group(root: h5py.Group) -> dict[int, str]:
    if "groups" not in root or "group_id" not in root["groups"] or "proposal_kind" not in root["groups"]:
        return {}
    gids = np.asarray(root["groups"]["group_id"][:], dtype=np.int64)
    kinds = [_decode_attr(value) or "" for value in root["groups"]["proposal_kind"][:]]
    return {int(gid): str(kind) for gid, kind in zip(gids, kinds, strict=True)}


def _reference_by_group(root: h5py.Group) -> dict[int, dict[str, np.ndarray]]:
    out: dict[int, dict[str, np.ndarray]] = {}
    if "reference" not in root:
        return out
    for table in root["reference"].values():
        required = ("initial_pdg", "initial_p4", "initial_mask", "rate_ref_weight", "rate_group_id", "rate_ref_mask")
        if any(key not in table for key in required):
            continue
        ref_mask = np.asarray(table["rate_ref_mask"][:], dtype=np.bool_)
        ref_weight = np.asarray(table["rate_ref_weight"][:], dtype=np.float64)
        ref_gid = np.asarray(table["rate_group_id"][:], dtype=np.int64)
        ref_pdg = np.asarray(table["initial_pdg"][:], dtype=np.int64)
        ref_p4 = np.asarray(table["initial_p4"][:], dtype=np.float32)
        ref_initial_mask = np.asarray(table["initial_mask"][:], dtype=np.bool_)
        ref_beam = _beam_slot(ref_pdg, ref_initial_mask)
        ref_energy = ref_p4[np.arange(ref_p4.shape[0]), ref_beam, 0].astype(np.float64)
        if "rate_ref_bin_volume" in table:
            ref_width = np.asarray(table["rate_ref_bin_volume"][:], dtype=np.float64)
        else:
            ref_width = np.ones_like(ref_weight, dtype=np.float64)
        for gid in np.unique(ref_gid[ref_mask & (ref_weight > 0.0)]):
            rows = (ref_gid == int(gid)) & ref_mask & (ref_weight > 0.0)
            out[int(gid)] = {
                "energy": ref_energy[rows],
                "weight": ref_weight[rows],
                "width": ref_width[rows],
            }
    return out


def _reference_energy_edges(energy: np.ndarray, width: np.ndarray) -> np.ndarray | None:
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    width = np.asarray(width, dtype=np.float64).reshape(-1)
    finite = np.isfinite(energy) & np.isfinite(width) & (width > 0.0)
    if energy.shape != width.shape or not bool(finite.any()):
        return None
    cells = []
    for center, cell_width in sorted(zip(energy[finite], width[finite], strict=False), key=lambda item: float(item[0])):
        lo = float(center) - 0.5 * float(cell_width)
        hi = float(center) + 0.5 * float(cell_width)
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            cells.append((lo, hi))
    if not cells:
        return None
    edges = [cells[0][0]]
    tol = 1.0e-5 * max(1.0, abs(cells[-1][1] - cells[0][0]))
    for lo, hi in cells:
        if lo > edges[-1] + tol:
            edges.append(lo)
        if hi > edges[-1] + tol:
            edges.append(hi)
    out = np.asarray(edges, dtype=np.float64)
    if out.size < 2 or not np.all(np.diff(out) > 0.0):
        return None
    return out


def _missing_required_normalization_groups(
    root: h5py.Group,
    groups: Sequence[Mapping[str, Any]],
    active_groups: set[int],
    active_norm_groups: set[int],
) -> list[int]:
    if not active_norm_groups:
        return []
    active_records = [group for group in groups if int(group["group_id"]) in active_groups]
    requires_normalization = "normalization" in root or any(
        bool(group.get("absolute_calibrated", False))
        or str(group.get("absolute_normalization_mode", "frozen_offset") or "frozen_offset") != "frozen_offset"
        for group in active_records
    )
    if not requires_normalization:
        return []
    if "normalization" not in root:
        return sorted(active_norm_groups)
    table = root["normalization"]
    key = "norm_group_id" if "norm_group_id" in table else "group_id"
    present = set(int(x) for x in np.asarray(table[key][:], dtype=np.int64).tolist())
    return sorted(active_norm_groups - present)


def _invalid_required_normalization_groups(
    root: h5py.Group,
    groups: Sequence[Mapping[str, Any]],
    active_groups: set[int],
    active_norm_groups: set[int],
) -> list[int]:
    if "normalization" not in root or not active_norm_groups:
        return []
    active_records = [group for group in groups if int(group["group_id"]) in active_groups]
    required_norms = {
        int(group.get("norm_group_id", group["group_id"]))
        for group in active_records
        if bool(group.get("absolute_calibrated", False))
        or str(group.get("absolute_normalization_mode", "frozen_offset") or "frozen_offset") != "frozen_offset"
    }
    if not required_norms:
        return []
    table = root["normalization"]
    key = "norm_group_id" if "norm_group_id" in table else "group_id"
    norm_ids = np.asarray(table[key][:], dtype=np.int64)
    log_target = (
        np.asarray(table["log_integral_target"][:], dtype=np.float64)
        if "log_integral_target" in table
        else np.full(norm_ids.shape, np.nan, dtype=np.float64)
    )
    integral = (
        np.asarray(table["integral_target"][:], dtype=np.float64)
        if "integral_target" in table
        else np.full(norm_ids.shape, np.nan, dtype=np.float64)
    )
    calibrated = (
        np.asarray(table["absolute_calibrated"][:], dtype=np.bool_)
        if "absolute_calibrated" in table
        else np.zeros(norm_ids.shape, dtype=np.bool_)
    )
    invalid: list[int] = []
    for norm_id in sorted(required_norms & active_norm_groups):
        rows = norm_ids == norm_id
        if not bool(rows.any()):
            continue
        row_ok = calibrated[rows] & (np.isfinite(log_target[rows]) | (np.isfinite(integral[rows]) & (integral[rows] > 0.0)))
        if not bool(row_ok.any()):
            invalid.append(int(norm_id))
    return invalid


def _format_rate_row_mismatch(diagnostics: Mapping[str, Any]) -> str:
    return (
        "rate row initial-state/group mismatch: "
        f"mismatch_count={diagnostics.get('target_group_mismatch_count', 0)} "
        f"target_unique_count={diagnostics.get('target_unique_count', 0)} "
        f"active_group_count={diagnostics.get('active_group_count', 0)} "
        f"examples={diagnostics.get('target_group_mismatch_examples', [])}"
    )


def _event_rate_payload(split_group: h5py.Group, payload: Mapping[str, Any], n_events: int) -> dict[str, Any]:
    groups = payload["groups"]
    if not groups:
        raise ValueError("rate campaign spec defines no groups")

    initial_pdg = np.asarray(split_group["initial_pdg"][:], dtype=np.int64)
    initial_mask = np.asarray(
        split_group["initial_mask"][:] if "initial_mask" in split_group else np.ones(initial_pdg.shape, dtype=np.bool_),
        dtype=np.bool_,
    )
    beam_idx = _beam_slot(initial_pdg, initial_mask)
    projectile_pdg = _initial_projectile_pdg(initial_pdg, beam_idx)
    target_pdg = _initial_target_pdg(initial_pdg, initial_mask, beam_idx)
    projectile_energy: np.ndarray | None = None

    mask = np.zeros(n_events, dtype=np.bool_)
    weight = np.zeros(n_events, dtype=np.float64)
    rate_group_id = np.full(n_events, -1, dtype=np.int64)
    rate_norm_group_id = np.full(n_events, -1, dtype=np.int64)
    assigned = np.zeros(n_events, dtype=np.bool_)
    max_constraints = _max_rate_selection_constraints(groups)
    empty_selection = selection_tensors_from_conditions({"conditions": []}, default_species_table(), max_constraints=max_constraints)
    event_selection = {
        f"rate_{key}": np.repeat(values[None, ...], n_events, axis=0)
        for key, values in empty_selection.items()
    }
    event_weight_kinds: dict[int, str] = {
        int(group["group_id"]): _event_weight_kind(group)
        for group in groups
    }
    event_weight_sources: dict[int, str] = {
        int(group["group_id"]): _event_weight_source(group)
        for group in groups
    }
    event_weight_corrections: dict[int, dict[str, Any]] = {
        int(group["group_id"]): _event_weight_correction(group)
        for group in groups
    }
    event_weight_nonunit_overrides: dict[int, bool] = {
        int(group["group_id"]): _event_weight_allows_nonunit_generator_weight_override(group)
        for group in groups
    }

    for group, rows in _rate_group_row_assignments(groups, projectile_pdg, target_pdg):
        group_id = int(group["group_id"])
        norm_group_id = int(group["norm_group_id"])
        overlap = rows & assigned
        if bool(overlap.any()):
            raise ValueError(
                f"rate campaign groups are not disjoint; group_id={group_id} overlaps "
                f"{int(overlap.sum())} already-assigned event rows"
            )
        assigned |= rows
        rate_group_id[rows] = group_id
        rate_norm_group_id[rows] = norm_group_id
        event_weight_kind = _event_weight_kind(group)
        if projectile_energy is None and event_weight_kind == "spline_xsec":
            projectile_energy = _projectile_energy(split_group)
        active_rows, group_weight = _group_event_weights(
            split_group,
            group,
            rows,
            projectile_energy,
        )
        mask[active_rows] = True
        weight[active_rows] = group_weight
        selection = selection_tensors_from_conditions(
            group.get("support", {"conditions": []}),
            default_species_table(),
            max_constraints=max_constraints,
        )
        for key, values in selection.items():
            event_selection[f"rate_{key}"][rows] = values

    unmatched = ~assigned
    if bool(unmatched.any()) and not bool(payload.get("allow_unmatched_initial_state", False)):
        examples = sorted(int(x) for x in np.unique(target_pdg[unmatched]))[:10]
        raise ValueError(
            "rate campaign spec did not match all initial projectile/target rows; "
            f"unmatched_rows={int(unmatched.sum())} example_target_pdg_or_code={examples}"
        )
    kind_values = sorted(set(event_weight_kinds.values()))
    event_weight_kind_attr = kind_values[0] if len(groups) == 1 and len(kind_values) == 1 else "mixed"
    source_values = sorted(set(event_weight_sources.values()))
    event_weight_source_attr = source_values[0] if len(groups) == 1 and len(source_values) == 1 else "mixed"
    correction_values = sorted(canonical_json(value) for value in event_weight_corrections.values())
    event_weight_correction_attr = correction_values[0] if len(groups) == 1 and len(correction_values) == 1 else "mixed"
    out: dict[str, Any] = {
        "rate_learning_mask": mask,
        "rate_event_weight": weight,
        "rate_group_id": rate_group_id,
        "rate_norm_group_id": rate_norm_group_id,
        "attrs": {
            "rate_event_weight_kind": event_weight_kind_attr,
            "rate_event_weight_kinds_json": canonical_json(event_weight_kinds),
            "rate_event_weight_source": event_weight_source_attr,
            "rate_event_weight_sources_json": canonical_json(event_weight_sources),
            "rate_event_weight_correction": event_weight_correction_attr,
            "rate_event_weight_corrections_json": canonical_json(event_weight_corrections),
            "rate_event_weight_nonunit_generator_weight_override_json": canonical_json(event_weight_nonunit_overrides),
            "rate_initial_unmatched_count": int(unmatched.sum()),
        },
    }
    out.update(event_selection)
    return out


def _group_event_weights(
    split_group: h5py.Group,
    group: Mapping[str, Any],
    rows: np.ndarray,
    projectile_energy: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    event_weight_kind = _event_weight_kind(group)
    if event_weight_kind == "disabled":
        return np.zeros(rows.shape, dtype=np.bool_), np.zeros(0, dtype=np.float64)
    if event_weight_kind == "unit_occurrence":
        _require_generator_weights_unity_if_present(split_group, group, rows)
        return rows, np.ones(int(rows.sum()), dtype=np.float64)
    if event_weight_kind == "genie_wght":
        weights = _generator_event_weights(split_group, group, rows)
        return rows, weights
    if event_weight_kind == "generator_event_weight":
        weights = _generator_event_weights(split_group, group, rows)
        return rows, weights
    if event_weight_kind == NUISANCE_FSCALE_EVENT_WEIGHT_KIND:
        from .nuisflat_rate import nuisance_event_weights

        return rows, nuisance_event_weights(split_group, group, rows)
    if event_weight_kind == "spline_xsec":
        _reject_spline_xsec_if_nonunit_generator_weights(split_group, group, rows)
        support_conditions = group.get("support", {}).get("conditions", []) if isinstance(group.get("support", {}), Mapping) else []
        if support_conditions:
            raise ValueError("spline_xsec event weights currently support only no-support total-rate contracts")
        energy = projectile_energy if projectile_energy is not None else _projectile_energy(split_group)
        table = load_group_spline_xsec_table(group)
        return rows, table.xsec_at(energy[rows]) * rate_flux_values(group, energy[rows])
    raise ValueError(
        f"unsupported rate event_weight.kind={event_weight_kind!r}; "
        f"use unit_occurrence, genie_wght, spline_xsec, {NUISANCE_FSCALE_EVENT_WEIGHT_KIND}, or disabled, "
        "or add an explicit audited weighting implementation"
    )


def _generator_event_weights(split_group: h5py.Group, group: Mapping[str, Any], rows: np.ndarray) -> np.ndarray:
    source = _event_weight_source(group)
    if source != "metadata/wght":
        raise ValueError(f"genie_wght event weights currently require source='metadata/wght', got {source!r}")
    correction = _event_weight_correction(group)
    if str(correction.get("kind", "identity")) != "identity":
        raise ValueError(f"genie_wght event weights currently support only identity correction, got {correction!r}")
    metadata = split_group.get("metadata")
    if metadata is None or "wght" not in metadata:
        raise ValueError(f"{split_group.name} missing metadata/wght required by genie_wght event weights")
    values = np.asarray(metadata["wght"][:], dtype=np.float64)
    if values.shape[0] != rows.shape[0]:
        raise ValueError(f"{split_group.name}/metadata/wght has wrong row count")
    out = values[rows]
    if out.size and (not np.isfinite(out).all() or (out < 0.0).any()):
        raise ValueError("metadata/wght must be finite and nonnegative for genie_wght event weights")
    return out


def _require_generator_weights_unity_if_present(split_group: h5py.Group, group: Mapping[str, Any], rows: np.ndarray) -> None:
    metadata = split_group.get("metadata")
    if metadata is None or "wght" not in metadata:
        return
    values = np.asarray(metadata["wght"][:], dtype=np.float64)
    selected = values[rows]
    if selected.size and not np.allclose(selected, 1.0, rtol=1.0e-8, atol=1.0e-10):
        raise ValueError(
            "unit_occurrence event weights require preserved generator weights to be unity; "
            f"group_id={int(group['group_id'])}"
        )


def _reject_spline_xsec_if_nonunit_generator_weights(split_group: h5py.Group, group: Mapping[str, Any], rows: np.ndarray) -> None:
    if _event_weight_allows_nonunit_generator_weight_override(group):
        return
    metadata = split_group.get("metadata")
    if metadata is None or "wght" not in metadata:
        return
    values = np.asarray(metadata["wght"][:], dtype=np.float64)
    selected = values[rows]
    if selected.size and not np.allclose(selected, 1.0, rtol=1.0e-8, atol=1.0e-10):
        raise ValueError(
            "spline_xsec event weights cannot ignore non-unit preserved generator weights without "
            f"event_weight.allow_nonunit_generator_weight_override=true; group_id={int(group['group_id'])}"
        )


def _event_weight_kind(group: Mapping[str, Any]) -> str:
    event_weight = group.get("event_weight", {})
    kind = str(event_weight.get("kind", "unit_occurrence") if isinstance(event_weight, Mapping) else "unit_occurrence")
    return _normalize_event_weight_kind(kind)


def _event_weight_source(group: Mapping[str, Any]) -> str:
    event_weight = group.get("event_weight", {})
    if not isinstance(event_weight, Mapping):
        return ""
    if _event_weight_kind(group) == "genie_wght":
        return str(event_weight.get("source", event_weight.get("params", {}).get("source", "metadata/wght")))
    return str(event_weight.get("source", event_weight.get("params", {}).get("source", "")))


def _event_weight_correction(group: Mapping[str, Any]) -> dict[str, Any]:
    event_weight = group.get("event_weight", {})
    if not isinstance(event_weight, Mapping):
        return {"kind": "identity"}
    correction = event_weight.get("correction", event_weight.get("params", {}).get("correction"))
    if correction is None:
        return {"kind": "identity"}
    if isinstance(correction, str):
        return {"kind": correction}
    if not isinstance(correction, Mapping):
        raise ValueError("event_weight.correction must be a mapping or string")
    out = dict(correction)
    out["kind"] = str(out.get("kind", out.get("type", "identity")))
    return out


def _event_weight_allows_nonunit_generator_weight_override(group: Mapping[str, Any]) -> bool:
    event_weight = group.get("event_weight", {})
    if not isinstance(event_weight, Mapping):
        return False
    return bool(
        event_weight.get(
            "allow_nonunit_generator_weight_override",
            event_weight.get("params", {}).get("allow_nonunit_generator_weight_override", False),
        )
    )


def _projectile_energy(split_group: h5py.Group) -> np.ndarray:
    initial_pdg = np.asarray(split_group["initial_pdg"][:], dtype=np.int64)
    initial_p4 = np.asarray(split_group["initial_p4"][:], dtype=np.float32)
    initial_mask = np.asarray(
        split_group["initial_mask"][:] if "initial_mask" in split_group else np.ones(initial_pdg.shape, dtype=np.bool_),
        dtype=np.bool_,
    )
    beam_idx = _beam_slot(initial_pdg, initial_mask)
    return initial_p4[np.arange(initial_p4.shape[0]), beam_idx, 0].astype(np.float64)


def _group_event_match(group: Mapping[str, Any], projectile_pdg: np.ndarray, target_pdg: np.ndarray) -> np.ndarray:
    match = np.ones(projectile_pdg.shape, dtype=np.bool_)
    projectile = int(group.get("projectile_pdg", 0) or 0)
    target = int(group.get("target_pdg_or_code", 0) or group.get("target_pdg", 0) or 0)
    if projectile:
        match &= projectile_pdg == projectile
    if target:
        match &= target_pdg == target
    return match


def _rate_group_row_assignments(
    groups: Sequence[Mapping[str, Any]],
    projectile_pdg: np.ndarray,
    target_pdg: np.ndarray,
) -> list[tuple[Mapping[str, Any], np.ndarray]]:
    exact_groups: dict[tuple[int, int], Mapping[str, Any]] = {}
    for group in groups:
        projectile = int(group.get("projectile_pdg", 0) or 0)
        target = int(group.get("target_pdg_or_code", 0) or group.get("target_pdg", 0) or 0)
        if not projectile or not target:
            return [(group, _group_event_match(group, projectile_pdg, target_pdg)) for group in groups]
        key = (projectile, target)
        if key in exact_groups:
            raise ValueError(f"duplicate rate group initial-state key projectile/target={key}")
        exact_groups[key] = group
    if projectile_pdg.shape[0] == 0:
        return []
    pairs = np.stack((projectile_pdg, target_pdg), axis=1)
    unique_pairs, inverse = np.unique(pairs, axis=0, return_inverse=True)
    assignments: list[tuple[Mapping[str, Any], np.ndarray]] = []
    for pair_index, pair in enumerate(unique_pairs):
        group = exact_groups.get((int(pair[0]), int(pair[1])))
        if group is not None:
            assignments.append((group, inverse == pair_index))
    return assignments


def _initial_projectile_pdg(initial_pdg: np.ndarray, beam_idx: np.ndarray) -> np.ndarray:
    if initial_pdg.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    return initial_pdg[np.arange(initial_pdg.shape[0]), beam_idx].astype(np.int64, copy=False)


def _initial_target_pdg(initial_pdg: np.ndarray, initial_mask: np.ndarray, beam_idx: np.ndarray) -> np.ndarray:
    n_events = int(initial_pdg.shape[0])
    if n_events == 0:
        return np.empty(0, dtype=np.int64)
    target_slots = np.asarray(initial_mask, dtype=np.bool_).copy()
    target_slots[np.arange(n_events), beam_idx] = False
    has_target = target_slots.any(axis=1)
    target_idx = np.argmax(target_slots, axis=1)
    out = np.zeros(n_events, dtype=np.int64)
    rows = np.flatnonzero(has_target)
    out[rows] = initial_pdg[rows, target_idx[rows]]
    return out


def _max_rate_selection_constraints(groups: Sequence[Mapping[str, Any]]) -> int:
    max_constraints = 0
    for group in groups:
        support = group.get("support", {"conditions": []})
        conditions = support.get("conditions", []) if isinstance(support, Mapping) else []
        if isinstance(conditions, Sequence) and not isinstance(conditions, (str, bytes)):
            max_constraints = max(max_constraints, len(conditions))
    return max_constraints


def _write_groups(root: h5py.Group, payload: Mapping[str, Any], *, compression: str | None) -> None:
    import h5py

    groups = payload["groups"]
    dst = root.create_group("groups")
    string_dtype = h5py.string_dtype("utf-8")
    fields: dict[str, tuple[Any, Any]] = {
        "group_id": ([int(g["group_id"]) for g in groups], np.int64),
        "name": ([str(g["name"]) for g in groups], string_dtype),
        "norm_group_id": ([int(g["norm_group_id"]) for g in groups], np.int64),
        "projectile_pdg": ([int(g.get("projectile_pdg", 0)) for g in groups], np.int32),
        "target_pdg_or_code": ([int(g.get("target_pdg_or_code", 0)) for g in groups], np.int64),
        "support_hash": ([_hash_payload(g.get("support", {})) for g in groups], string_dtype),
        "support_json": ([canonical_json(g.get("support", {})) for g in groups], string_dtype),
        "exposure_domain_json": ([canonical_json(g.get("exposure_domain", {})) for g in groups], string_dtype),
        "flux_kind": ([str(g.get("flux", {}).get("kind", "")) for g in groups], string_dtype),
        "flux_params_json": ([canonical_json(g.get("flux", {}).get("params", {})) for g in groups], string_dtype),
        "proposal_kind": ([str(g.get("proposal", {}).get("kind", "")) for g in groups], string_dtype),
        "proposal_params_json": ([canonical_json(g.get("proposal", {}).get("params", {})) for g in groups], string_dtype),
        "event_weight_kind": ([_event_weight_kind(g) for g in groups], string_dtype),
        "event_weight_source": ([_event_weight_source(g) for g in groups], string_dtype),
        "event_weight_correction_json": ([canonical_json(_event_weight_correction(g)) for g in groups], string_dtype),
        "ref_table_name": ([str(g.get("reference", {}).get("name", "default")) for g in groups], string_dtype),
        "absolute_normalization_mode": ([str(g.get("absolute_normalization_mode", "frozen_offset")) for g in groups], string_dtype),
        "absolute_calibrated": ([bool(g.get("absolute_calibrated", False)) for g in groups], np.bool_),
    }
    for key, (values, dtype) in fields.items():
        dst.create_dataset(key, data=np.asarray(values, dtype=dtype), compression=compression)


def _write_group_stats(root: h5py.Group, split: str, event_payload: Mapping[str, Any], *, compression: str | None) -> None:
    stats_root = root.require_group("group_stats")
    dst = stats_root.create_group(split)
    mask = np.asarray(event_payload["rate_learning_mask"], dtype=np.bool_)
    group_id = np.asarray(event_payload["rate_group_id"], dtype=np.int64)
    weight = np.asarray(event_payload["rate_event_weight"], dtype=np.float64)
    active_groups = sorted(int(x) for x in np.unique(group_id[mask]))
    dst.create_dataset("group_id", data=np.asarray(active_groups, dtype=np.int64), compression=compression)
    event_count = []
    weight_sum = []
    weight2_sum = []
    for gid in active_groups:
        rows = mask & (group_id == gid)
        event_count.append(int(rows.sum()))
        weight_sum.append(float(weight[rows].sum()))
        weight2_sum.append(float(np.square(weight[rows]).sum()))
    dst.create_dataset("event_count", data=np.asarray(event_count, dtype=np.int64), compression=compression)
    dst.create_dataset("event_weight_sum", data=np.asarray(weight_sum, dtype=np.float64), compression=compression)
    dst.create_dataset("event_weight2_sum", data=np.asarray(weight2_sum, dtype=np.float64), compression=compression)


def _write_references(root: h5py.Group, split_group: h5py.Group, payload: Mapping[str, Any], *, compression: str | None) -> None:
    ref_root = root.create_group("reference")
    for group in payload["groups"]:
        reference = group["reference"]
        name = str(reference.get("name", "default"))
        if name in ref_root:
            continue
        rows = _build_reference_rows(split_group, group)
        dst = ref_root.create_group(name)
        for key in ("initial_pdg", "initial_p4", "initial_mask", "rate_ref_weight", "rate_group_id", "rate_norm_group_id", "rate_ref_mask"):
            dst.create_dataset(key, data=rows[key], compression=compression)
        dst.attrs["reference_hash"] = _hash_payload(
            {
                "initial_pdg": rows["initial_pdg"].tolist(),
                "initial_p4": np.round(rows["initial_p4"], 9).tolist(),
                "rate_ref_weight": rows["rate_ref_weight"].tolist(),
                "rate_group_id": rows["rate_group_id"].tolist(),
            }
        )
        if reference.get("measure"):
            dst.attrs["reference_measure"] = str(reference["measure"])
        selection_dst = dst.create_group("rate_selection")
        for selection_key, dataset_name in RATE_SELECTION_DATASET_NAMES.items():
            selection_dst.create_dataset(dataset_name, data=rows[f"rate_{selection_key}"], compression=compression)
        for key in ("rate_ref_bin_volume", "rate_ref_flux_value", "rate_ref_proposal_density", "rate_ref_log_measure"):
            if key in rows:
                dst.create_dataset(key, data=rows[key], compression=compression)


def _write_normalization(root: h5py.Group, payload: Mapping[str, Any], *, compression: str | None) -> None:
    import h5py

    rows = payload.get("normalization", []) or []
    if isinstance(rows, Mapping):
        rows = [rows]
    if not rows:
        return
    dst = root.create_group("normalization")
    string_dtype = h5py.string_dtype("utf-8")
    group_id = []
    norm_group_id = []
    mode = []
    log_integral_target = []
    integral_target = []
    uncertainty_log = []
    weight = []
    exposure = []
    observed_weight_sum = []
    absolute_calibrated = []
    source = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            raise ValueError("rate normalization entries must be mappings")
        g = int(raw.get("group_id", raw.get("norm_group_id", -1)))
        ng = int(raw.get("norm_group_id", g))
        target = raw.get("integral_target")
        log_target = raw.get("log_integral_target")
        if log_target is None and target is not None:
            log_target = float(np.log(max(float(target), 1.0e-300)))
        group_id.append(g)
        norm_group_id.append(ng)
        mode.append(str(raw.get("mode", "integral_anchor")))
        log_integral_target.append(float(log_target if log_target is not None else np.nan))
        integral_target.append(float(target if target is not None else np.nan))
        uncertainty_log.append(float(raw.get("uncertainty_log", np.nan)))
        weight.append(float(raw.get("weight", 1.0)))
        exposure.append(float(raw.get("exposure", np.nan)))
        observed_weight_sum.append(float(raw.get("observed_weight_sum", np.nan)))
        absolute_calibrated.append(bool(raw.get("absolute_calibrated", False)))
        source.append(str(raw.get("source", "")))
    datasets: dict[str, tuple[Any, Any]] = {
        "group_id": (group_id, np.int64),
        "norm_group_id": (norm_group_id, np.int64),
        "mode": (mode, string_dtype),
        "log_integral_target": (log_integral_target, np.float64),
        "integral_target": (integral_target, np.float64),
        "uncertainty_log": (uncertainty_log, np.float64),
        "weight": (weight, np.float64),
        "exposure": (exposure, np.float64),
        "observed_weight_sum": (observed_weight_sum, np.float64),
        "absolute_calibrated": (absolute_calibrated, np.bool_),
        "source": (source, string_dtype),
    }
    for key, (values, dtype) in datasets.items():
        dst.create_dataset(key, data=np.asarray(values, dtype=dtype), compression=compression)


def _build_reference_rows(split_group: h5py.Group, group: Mapping[str, Any]) -> dict[str, np.ndarray]:
    initial_pdg, initial_p4, initial_mask = _initial_template(split_group, group)
    energies, weights, widths, flux_values = _reference_energy_grid(group)
    n = int(energies.shape[0])
    beam_idx = _beam_slot(initial_pdg[None, :], initial_mask[None, :])[0]
    direction = initial_p4[beam_idx, 1:4].astype(np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 0.0:
        direction = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        direction = direction / norm
    species = default_species_table()
    mass = _mass_for_pdg(int(initial_pdg[beam_idx]), species)
    p_mag = np.sqrt(np.maximum(np.square(energies.astype(np.float64)) - mass * mass, 0.0))
    ref_initial_pdg = np.repeat(initial_pdg[None, :], n, axis=0).astype(np.int64)
    ref_initial_p4 = np.repeat(initial_p4[None, :, :], n, axis=0).astype(np.float32)
    ref_initial_mask = np.repeat(initial_mask[None, :], n, axis=0).astype(np.bool_)
    ref_initial_p4[:, beam_idx, 0] = energies.astype(np.float32)
    ref_initial_p4[:, beam_idx, 1:4] = (p_mag[:, None] * direction[None, :]).astype(np.float32)
    selection = selection_tensors_from_conditions(group.get("support", {"conditions": []}), species)
    out: dict[str, np.ndarray] = {
        "initial_pdg": ref_initial_pdg,
        "initial_p4": ref_initial_p4,
        "initial_mask": ref_initial_mask,
        "rate_ref_weight": weights.astype(np.float64),
        "rate_group_id": np.full(n, int(group["group_id"]), dtype=np.int64),
        "rate_norm_group_id": np.full(n, int(group["norm_group_id"]), dtype=np.int64),
        "rate_ref_mask": weights > 0.0,
        "rate_ref_bin_volume": widths.astype(np.float64),
        "rate_ref_flux_value": flux_values.astype(np.float64),
        "rate_ref_proposal_density": np.ones(n, dtype=np.float64),
        "rate_ref_log_measure": np.log(np.clip(weights, 1.0e-300, None)).astype(np.float64),
    }
    for key, values in selection.items():
        out[f"rate_{key}"] = np.repeat(values[None, ...], n, axis=0)
    return out


def _reference_energy_grid(group: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    reference = group.get("reference", {})
    if "energies_GeV" in reference:
        energies = np.asarray(reference["energies_GeV"], dtype=np.float64)
        if "weights" in reference:
            weights = np.asarray(reference["weights"], dtype=np.float64)
            if "bin_volumes_GeV" in reference:
                # Explicit cells (e.g. a flux histogram): weight = flux density x width.
                widths = np.asarray(reference["bin_volumes_GeV"], dtype=np.float64)
                if widths.shape != weights.shape or not (widths > 0.0).all():
                    raise ValueError("reference bin_volumes_GeV must be positive and match weights")
                flux = weights / widths
            else:
                widths = np.ones_like(weights)
                flux = weights.copy()
        else:
            widths = np.full_like(energies, 1.0 / max(energies.size, 1))
            flux = _flux_values(group, energies)
            weights = widths * flux
        return _validate_reference_arrays(energies, weights, widths, flux)
    if "energy_edges_GeV" in reference:
        edges = np.asarray(reference["energy_edges_GeV"], dtype=np.float64)
    else:
        bounds = (((group.get("exposure_domain") or {}).get("bounds") or {}).get("projectile_energy_GeV"))
        if bounds is None:
            bounds = reference.get("projectile_energy_bounds_GeV")
        if bounds is None:
            raise ValueError("rate reference requires energies_GeV, energy_edges_GeV, or exposure_domain.bounds.projectile_energy_GeV")
        lo, hi = float(bounds[0]), float(bounds[1])
        n_points = int(reference.get("n_points", reference.get("n_bins", 64)) or 64)
        edges = np.linspace(lo, hi, n_points + 1, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0.0):
        raise ValueError("reference energy edges must be a strictly increasing 1D array")
    energies = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    flux = _flux_values(group, energies)
    weights = widths * flux
    return _validate_reference_arrays(energies, weights, widths, flux)


def _validate_reference_arrays(
    energies: np.ndarray,
    weights: np.ndarray,
    widths: np.ndarray,
    flux: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if energies.ndim != 1 or energies.size == 0:
        raise ValueError("reference grid must contain at least one energy")
    if weights.shape != energies.shape:
        raise ValueError("reference weights must match reference energies")
    if not np.isfinite(energies).all() or not np.isfinite(weights).all() or (weights < 0.0).any() or not (weights > 0.0).any():
        raise ValueError("reference energies and weights must be finite, nonnegative, and include positive weight")
    return energies, weights, widths, flux


def _flux_values(group: Mapping[str, Any], energies: np.ndarray) -> np.ndarray:
    flux = group.get("flux", {}) or {}
    kind = str(flux.get("kind", "uniform") or "uniform")
    params = flux.get("params", {}) if isinstance(flux.get("params", {}), Mapping) else {}
    if kind in {"uniform", "flat"}:
        return np.full_like(energies, float(params.get("value", 1.0)), dtype=np.float64)
    if kind == "power_law":
        power = float(params.get("power", 0.0))
        reference = float(params.get("reference_GeV", 1.0))
        return np.power(np.clip(energies / max(reference, 1.0e-12), 1.0e-12, None), power)
    raise ValueError(f"unsupported rate flux.kind={kind!r}; materialize explicit reference weights instead")


def _initial_template(split_group: h5py.Group, group: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    override = group.get("initial_state")
    if isinstance(override, Mapping):
        return (
            np.asarray(override["initial_pdg"], dtype=np.int64),
            np.asarray(override["initial_p4"], dtype=np.float32),
            np.asarray(override.get("initial_mask", np.ones(len(override["initial_pdg"]), dtype=bool)), dtype=np.bool_),
        )
    if _event_count(split_group) <= 0:
        raise ValueError("cannot build reference rows for an empty split without group.initial_state")
    initial_pdg = np.asarray(split_group["initial_pdg"][0], dtype=np.int64)
    initial_p4 = np.asarray(split_group["initial_p4"][0], dtype=np.float32)
    initial_mask = np.asarray(split_group["initial_mask"][0] if "initial_mask" in split_group else np.ones(initial_pdg.shape, dtype=bool), dtype=np.bool_)
    return initial_pdg, initial_p4, initial_mask


def _event_count(group: h5py.Group) -> int:
    if "initial_pdg" in group:
        return int(group["initial_pdg"].shape[0])
    if "initial_mask" in group:
        return int(group["initial_mask"].shape[0])
    raise ValueError(f"cannot determine event count for {group.name}")


def _beam_slot(initial_pdg: np.ndarray, initial_mask: np.ndarray) -> np.ndarray:
    if initial_pdg.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    beam = initial_mask & np.isin(np.abs(initial_pdg), list(BEAM_LEPTON_ABS_PDGS))
    has_beam = beam.any(axis=1)
    first_active = np.argmax(initial_mask, axis=1)
    beam_idx = np.argmax(beam, axis=1)
    return np.where(has_beam, beam_idx, first_active).astype(np.int64)


def _mass_for_pdg(pdg: int, species: SpeciesTable) -> float:
    sid = species.pdg_to_id.get(int(pdg))
    if sid is None:
        return 0.0
    return float(species.properties_for_id(int(sid)).mass_GeV)


def _normalize_kind_params(value: Any, default_kind: str) -> dict[str, Any]:
    if value is None:
        return {"kind": default_kind, "params": {}}
    if isinstance(value, str):
        return {"kind": value, "params": {}}
    if not isinstance(value, Mapping):
        raise ValueError("rate spec kind/params blocks must be mappings or strings")
    out = dict(value)
    if "kind" not in out and "type" in out:
        out["kind"] = out["type"]
    out["kind"] = str(out.get("kind", default_kind))
    params = out.get("params", {})
    out["params"] = dict(params) if isinstance(params, Mapping) else {}
    return out


def _normalize_event_weight(value: Any) -> dict[str, Any]:
    out = _normalize_kind_params(value, "unit_occurrence")
    out["kind"] = _normalize_event_weight_kind(str(out.get("kind", "unit_occurrence")))
    if out["kind"] == "genie_wght":
        out.setdefault("source", out.get("params", {}).get("source", "metadata/wght"))
        out.setdefault("correction", out.get("params", {}).get("correction", {"kind": "identity"}))
    return out


def _normalize_event_weight_kind(kind: str) -> str:
    kind = str(kind)
    if kind in GENERATOR_EVENT_WEIGHT_KINDS:
        return "genie_wght"
    return kind


def _normalize_reference(value: Any, group_name: str) -> dict[str, Any]:
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError("rate reference spec must be a mapping")
    out = dict(value)
    out["name"] = str(out.get("name", f"{group_name}_reference"))
    return out


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def _decode_attr(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot encode {type(value)!r}")
