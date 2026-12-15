"""HDF5 event-selection condition schema, canonical JSON, and tensor serialization."""
from __future__ import annotations

import json
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .vocab import RoleID, SpeciesTable, default_species_table

SELECTION_ATTR = "selection_conditions_json"
SELECTION_GROUP = "selection"

SELECTION_KEYS = (
    "selection_observable_id",
    "selection_subject_kind_id",
    "selection_subject_species_id",
    "selection_subject_group_id",
    "selection_subject_role_id",
    "selection_value",
    "selection_bound_mask",
    "selection_hard_mask",
    "selection_mask",
)
SELECTION_LONG_KEYS = (
    "selection_observable_id",
    "selection_subject_kind_id",
    "selection_subject_species_id",
    "selection_subject_group_id",
    "selection_subject_role_id",
)
SELECTION_BOOL_KEYS = (
    "selection_bound_mask",
    "selection_hard_mask",
    "selection_mask",
)


class SelectionObservableID(IntEnum):
    NONE = 0
    Q2 = 1
    W_LEPTONIC = 2
    P = 3
    THETA_BEAM = 4
    OMEGA = 5


class SelectionSubjectKindID(IntEnum):
    NONE = 0
    EVENT = 1
    DISTINGUISHED = 2
    SPECIES = 3
    GROUP = 4


class SelectionSubjectGroupID(IntEnum):
    NONE = 0
    ANY_FINAL_LEPTON = 1
    ANY_FINAL_HADRON = 2


OBSERVABLE_ALIASES = {
    "q2": SelectionObservableID.Q2,
    "Q2": SelectionObservableID.Q2,
    "w": SelectionObservableID.W_LEPTONIC,
    "W": SelectionObservableID.W_LEPTONIC,
    "w_leptonic": SelectionObservableID.W_LEPTONIC,
    "W_leptonic": SelectionObservableID.W_LEPTONIC,
    "omega": SelectionObservableID.OMEGA,
    "energy_transfer": SelectionObservableID.OMEGA,
    "p": SelectionObservableID.P,
    "momentum": SelectionObservableID.P,
    "theta": SelectionObservableID.THETA_BEAM,
    "theta_beam": SelectionObservableID.THETA_BEAM,
}
SUBJECT_KIND_ALIASES = {
    "event": SelectionSubjectKindID.EVENT,
    "distinguished": SelectionSubjectKindID.DISTINGUISHED,
    "projectile_continuation": SelectionSubjectKindID.DISTINGUISHED,
    "species": SelectionSubjectKindID.SPECIES,
    "particle": SelectionSubjectKindID.SPECIES,
    "group": SelectionSubjectKindID.GROUP,
}
GROUP_ALIASES = {
    "any_final_lepton": SelectionSubjectGroupID.ANY_FINAL_LEPTON,
    "final_lepton": SelectionSubjectGroupID.ANY_FINAL_LEPTON,
    "lepton": SelectionSubjectGroupID.ANY_FINAL_LEPTON,
    "any_final_hadron": SelectionSubjectGroupID.ANY_FINAL_HADRON,
    "final_hadron": SelectionSubjectGroupID.ANY_FINAL_HADRON,
    "hadron": SelectionSubjectGroupID.ANY_FINAL_HADRON,
}
ROLE_ALIASES = {
    "initial": RoleID.INITIAL_OBJECT,
    "initial_object": RoleID.INITIAL_OBJECT,
    "final": RoleID.FINAL_EMITTED_PARTICLE,
    "output": RoleID.FINAL_EMITTED_PARTICLE,
    "final_emitted": RoleID.FINAL_EMITTED_PARTICLE,
    "final_emitted_particle": RoleID.FINAL_EMITTED_PARTICLE,
    "remnant": RoleID.REMNANT,
}


def selection_enabled(config: Mapping[str, Any] | None) -> bool:
    if not isinstance(config, Mapping):
        return False
    if bool(config.get("enabled", False)):
        return True
    conditions = config.get("conditions")
    return isinstance(conditions, Sequence) and not isinstance(conditions, (str, bytes)) and len(conditions) > 0


def selection_max_constraints(config: Mapping[str, Any] | None, minimum: int = 0) -> int:
    cfg = config or {}
    default = max(int(minimum), len(cfg.get("conditions", []) or []), 0)
    if selection_enabled(cfg):
        default = max(default, 8)
    return max(int(cfg.get("max_constraints", default) or default), default)


def empty_selection_tensors(max_constraints: int) -> dict[str, np.ndarray]:
    k = max(int(max_constraints), 0)
    return {
        "selection_observable_id": np.zeros((k,), dtype=np.int64),
        "selection_subject_kind_id": np.zeros((k,), dtype=np.int64),
        "selection_subject_species_id": np.zeros((k,), dtype=np.int64),
        "selection_subject_group_id": np.zeros((k,), dtype=np.int64),
        "selection_subject_role_id": np.zeros((k,), dtype=np.int64),
        "selection_value": np.zeros((k, 2), dtype=np.float32),
        "selection_bound_mask": np.zeros((k, 2), dtype=np.bool_),
        "selection_hard_mask": np.zeros((k,), dtype=np.bool_),
        "selection_mask": np.zeros((k,), dtype=np.bool_),
    }


def _decode_attr(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    text = str(value)
    return text if text.strip() else None


def _conditions_payload(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, Mapping):
        payload = payload.get("conditions", [])
    if not isinstance(payload, Sequence) or isinstance(payload, (str, bytes)):
        raise ValueError("selection conditions must be a list or a mapping with a conditions list")
    return [dict(item) for item in payload]


def _observable_id(value: Any) -> SelectionObservableID:
    if isinstance(value, (int, np.integer)):
        try:
            return SelectionObservableID(int(value))
        except ValueError as exc:
            raise ValueError(f"unknown selection observable id={value!r}") from exc
    key = str(value).strip()
    if key not in OBSERVABLE_ALIASES:
        raise ValueError(f"unknown selection observable={value!r}")
    return OBSERVABLE_ALIASES[key]


def _role_id(value: Any | None) -> RoleID:
    if value is None:
        return RoleID.FINAL_EMITTED_PARTICLE
    if isinstance(value, (int, np.integer)):
        try:
            return RoleID(int(value))
        except ValueError as exc:
            raise ValueError(f"unknown selection role id={value!r}") from exc
    key = str(value).strip()
    if key not in ROLE_ALIASES:
        raise ValueError(f"unknown selection role={value!r}")
    return ROLE_ALIASES[key]


def _subject_ids(
    subject: Mapping[str, Any], species_table: SpeciesTable
) -> tuple[SelectionSubjectKindID, int, int, RoleID]:
    kind_value = subject.get("kind", "event")
    if isinstance(kind_value, (int, np.integer)):
        try:
            kind = SelectionSubjectKindID(int(kind_value))
        except ValueError as exc:
            raise ValueError(f"unknown selection subject kind id={kind_value!r}") from exc
    else:
        key = str(kind_value).strip()
        if key not in SUBJECT_KIND_ALIASES:
            raise ValueError(f"unknown selection subject kind={kind_value!r}")
        kind = SUBJECT_KIND_ALIASES[key]
    role = _role_id(subject.get("role"))
    species_id = 0
    group_id = SelectionSubjectGroupID.NONE
    if kind == SelectionSubjectKindID.SPECIES:
        if "species_id" in subject:
            species_id = int(subject["species_id"])
        elif "pdg" in subject:
            species_id = int(species_table.encode_pdg(int(subject["pdg"])))
        elif "name" in subject:
            species_id = int(species_table.encode_name(str(subject["name"])))
        else:
            raise ValueError("selection subject kind='species' requires species_id, pdg, or name")
        if species_id < 0 or species_id >= species_table.size:
            raise ValueError(f"selection species_id={species_id} outside species table")
    elif kind == SelectionSubjectKindID.GROUP:
        group_value = subject.get("group", subject.get("name"))
        if group_value is None:
            raise ValueError("selection subject kind='group' requires group or name")
        if isinstance(group_value, (int, np.integer)):
            try:
                group_id = SelectionSubjectGroupID(int(group_value))
            except ValueError as exc:
                raise ValueError(f"unknown selection subject group id={group_value!r}") from exc
        else:
            group_key = str(group_value).strip()
            if group_key not in GROUP_ALIASES:
                raise ValueError(f"unknown selection subject group={group_value!r}")
            group_id = GROUP_ALIASES[group_key]
    elif kind == SelectionSubjectKindID.DISTINGUISHED:
        if "species_id" in subject:
            species_id = int(subject["species_id"])
        elif "pdg" in subject:
            species_id = int(species_table.encode_pdg(int(subject["pdg"])))
        elif "name" in subject:
            species_id = int(species_table.encode_name(str(subject["name"])))
    return kind, int(species_id), int(group_id), role


def _normalize_condition(condition: Mapping[str, Any], species_table: SpeciesTable) -> dict[str, Any]:
    observable = _observable_id(condition.get("observable"))
    subject_payload = condition.get("subject")
    if subject_payload is None and "subject_kind" in condition:
        kind = SelectionSubjectKindID(int(condition["subject_kind"]))
        species_id = int(condition.get("subject_species_id", 0))
        group_id = int(condition.get("subject_group", SelectionSubjectGroupID.NONE))
        role = _role_id(condition.get("subject_role"))
    else:
        if subject_payload is None and "applies_to" in condition:
            subject_payload = {"kind": condition["applies_to"]}
        if subject_payload is None:
            subject_payload = {"kind": "event"}
        if not isinstance(subject_payload, Mapping):
            raise ValueError("selection condition subject must be a mapping")
        kind, species_id, group_id, role = _subject_ids(subject_payload, species_table)
    has_min = "min" in condition and condition["min"] is not None
    has_max = "max" in condition and condition["max"] is not None
    if not has_min and not has_max:
        raise ValueError("selection condition requires at least one of min or max")
    return {
        "observable": int(observable),
        "subject_kind": int(kind),
        "subject_species_id": int(species_id),
        "subject_group": int(group_id),
        "subject_role": int(role),
        "min": float(condition["min"]) if has_min else None,
        "max": float(condition["max"]) if has_max else None,
        "hard": bool(condition.get("hard", True)),
        "units": None if condition.get("units") is None else str(condition.get("units")),
    }


def normalize_conditions(payload: Any, species_table: SpeciesTable | None = None) -> list[dict[str, Any]]:
    table = species_table or default_species_table()
    return [_normalize_condition(condition, table) for condition in _conditions_payload(payload)]


def selection_tensors_from_conditions(
    payload: Any,
    species_table: SpeciesTable | None = None,
    max_constraints: int | None = None,
) -> dict[str, np.ndarray]:
    conditions = normalize_conditions(payload, species_table)
    return _selection_tensors_from_normalized_conditions(conditions, max_constraints)


def _selection_tensors_from_normalized_conditions(
    conditions: Sequence[Mapping[str, Any]],
    max_constraints: int | None = None,
) -> dict[str, np.ndarray]:
    k = len(conditions) if max_constraints is None else int(max_constraints)
    if len(conditions) > k:
        raise ValueError(f"selection defines {len(conditions)} constraints but max_constraints={k}")
    tensors = empty_selection_tensors(k)
    for i, condition in enumerate(conditions):
        tensors["selection_observable_id"][i] = condition["observable"]
        tensors["selection_subject_kind_id"][i] = condition["subject_kind"]
        tensors["selection_subject_species_id"][i] = condition["subject_species_id"]
        tensors["selection_subject_group_id"][i] = condition["subject_group"]
        tensors["selection_subject_role_id"][i] = condition["subject_role"]
        if condition["min"] is not None:
            tensors["selection_value"][i, 0] = float(condition["min"])
            tensors["selection_bound_mask"][i, 0] = True
        if condition["max"] is not None:
            tensors["selection_value"][i, 1] = float(condition["max"])
            tensors["selection_bound_mask"][i, 1] = True
        tensors["selection_hard_mask"][i] = bool(condition["hard"])
        tensors["selection_mask"][i] = True
    return tensors


def canonical_selection_json(payload: Any, species_table: SpeciesTable | None = None) -> str:
    conditions = normalize_conditions(payload, species_table)
    return json.dumps({"conditions": conditions}, sort_keys=True, separators=(",", ":"))


def _pad_selection_tensors(tensors: Mapping[str, Any], max_constraints: int) -> dict[str, np.ndarray]:
    out = empty_selection_tensors(max_constraints)
    for key in SELECTION_KEYS:
        if key not in tensors:
            continue
        arr = np.asarray(tensors[key])
        k = min(arr.shape[0], max_constraints) if arr.ndim else 0
        if k:
            out[key][:k] = arr[:k].astype(out[key].dtype, copy=False)
    return out


def selection_tensors_equal(
    left: Mapping[str, Any], right: Mapping[str, Any], max_constraints: int | None = None
) -> bool:
    if max_constraints is None:
        left_k = int(np.asarray(left["selection_mask"]).shape[0])
        right_k = int(np.asarray(right["selection_mask"]).shape[0])
        max_constraints = max(left_k, right_k)
    a = _pad_selection_tensors(left, int(max_constraints))
    b = _pad_selection_tensors(right, int(max_constraints))
    for key in SELECTION_KEYS:
        if not np.array_equal(a[key], b[key]):
            return False
    return True


def _selection_group(group: Any) -> Any | None:
    if SELECTION_GROUP in group:
        return group[SELECTION_GROUP]
    if all(key in group for key in SELECTION_KEYS):
        return group
    return None


def h5_has_per_event_selection(group: Any) -> bool:
    selection = _selection_group(group)
    return selection is not None and all(key in selection for key in SELECTION_KEYS)


def h5_selection_signature(path: str | Path, split: str) -> dict[str, Any]:
    try:
        import h5py

        with h5py.File(path, "r") as handle:
            group = handle[split] if split in handle else next(iter(handle.values()))
            selection = _selection_group(group)
            signature: dict[str, Any] = {
                "root_attr": _decode_attr(handle.attrs.get(SELECTION_ATTR)),
                "split_attr": _decode_attr(group.attrs.get(SELECTION_ATTR)),
                "per_event": False,
            }
            if selection is not None:
                signature["per_event"] = True
                signature["datasets"] = {
                    key: {
                        "shape": tuple(int(x) for x in selection[key].shape),
                        "dtype": str(selection[key].dtype),
                    }
                    for key in SELECTION_KEYS
                    if key in selection
                }
            return signature
    except OSError:
        return {}


__all__ = [
    "GROUP_ALIASES",
    "OBSERVABLE_ALIASES",
    "ROLE_ALIASES",
    "SELECTION_ATTR",
    "SELECTION_BOOL_KEYS",
    "SELECTION_GROUP",
    "SELECTION_KEYS",
    "SELECTION_LONG_KEYS",
    "SUBJECT_KIND_ALIASES",
    "SelectionObservableID",
    "SelectionSubjectGroupID",
    "SelectionSubjectKindID",
    "canonical_selection_json",
    "empty_selection_tensors",
    "h5_has_per_event_selection",
    "h5_selection_signature",
    "normalize_conditions",
    "selection_enabled",
    "selection_max_constraints",
    "selection_tensors_equal",
    "selection_tensors_from_conditions",
]
