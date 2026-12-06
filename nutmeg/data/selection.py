from __future__ import annotations

import json
from dataclasses import dataclass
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
OBSERVABLE_DEFAULT_SCALES = {
    SelectionObservableID.Q2: 1.0,
    SelectionObservableID.W_LEPTONIC: 1.0,
    SelectionObservableID.P: 1.0,
    SelectionObservableID.THETA_BEAM: 1.0,
    SelectionObservableID.OMEGA: 1.0,
}


@dataclass(frozen=True)
class SelectionSource:
    default: dict[str, np.ndarray] | None
    max_constraints: int
    active: bool
    has_per_event: bool = False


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


def _subject_ids(subject: Mapping[str, Any], species_table: SpeciesTable) -> tuple[SelectionSubjectKindID, int, int, RoleID]:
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


def selection_tensors_equal(left: Mapping[str, Any], right: Mapping[str, Any], max_constraints: int | None = None) -> bool:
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


def read_h5_selection_batch(group: Any, sl: slice, max_constraints: int) -> dict[str, np.ndarray] | None:
    selection = _selection_group(group)
    if selection is None:
        return None
    missing = [key for key in SELECTION_KEYS if key not in selection]
    if missing:
        raise ValueError(f"incomplete HDF5 selection group; missing {missing}")
    batch: dict[str, np.ndarray] = {}
    for key in SELECTION_KEYS:
        arr = np.asarray(selection[key][sl])
        shape0 = arr.shape[0]
        if arr.shape[1] == max_constraints:
            batch[key] = arr.astype(empty_selection_tensors(max_constraints)[key].dtype, copy=False)
            continue
        padded = np.stack([empty_selection_tensors(max_constraints)[key] for _ in range(shape0)], axis=0)
        k = min(arr.shape[1], max_constraints)
        padded[:, :k] = arr[:, :k].astype(padded.dtype, copy=False)
        batch[key] = padded
    return batch


def read_h5_selection_item(group: Any, idx: int, max_constraints: int) -> dict[str, np.ndarray] | None:
    batch = read_h5_selection_batch(group, slice(int(idx), int(idx) + 1), max_constraints)
    if batch is None:
        return None
    return {key: value[0] for key, value in batch.items()}


def _apply_selection_default(item: dict[str, Any], default: Mapping[str, Any] | None, max_constraints: int) -> dict[str, Any]:
    has_selection = all(key in item for key in SELECTION_KEYS)
    if has_selection:
        row = _pad_selection_tensors(item, max_constraints)
        if bool(row["selection_mask"].any()) or default is None:
            item.update(row)
            return item
    if default is not None:
        item.update({key: np.asarray(value).copy() for key, value in _pad_selection_tensors(default, max_constraints).items()})
    return item


def ensure_item_selection(item: dict[str, Any], default: Mapping[str, Any] | None, max_constraints: int) -> dict[str, Any]:
    return _apply_selection_default(item, default, max_constraints)


def ensure_batch_selection(batch: dict[str, Any], default: Mapping[str, Any] | None, max_constraints: int) -> dict[str, Any]:
    if default is None and not all(key in batch for key in SELECTION_KEYS):
        return batch
    n = None
    for value in batch.values():
        if hasattr(value, "shape") and len(value.shape) > 0:
            n = int(value.shape[0])
            break
    if n is None:
        return batch
    default_row = empty_selection_tensors(max_constraints) if default is None else _pad_selection_tensors(default, max_constraints)
    for key in SELECTION_KEYS:
        if key not in batch:
            batch[key] = np.stack([default_row[key] for _ in range(n)], axis=0)
            continue
        value = np.asarray(batch[key])
        if value.shape[1] == max_constraints:
            out = value.copy()
        else:
            out = np.stack([empty_selection_tensors(max_constraints)[key] for _ in range(n)], axis=0)
            k = min(value.shape[1], max_constraints)
            out[:, :k] = value[:, :k]
        if default is not None and key == "selection_mask":
            empty_rows = ~out.any(axis=1)
            if empty_rows.any():
                for fill_key in SELECTION_KEYS:
                    if fill_key in batch:
                        fill_value = np.asarray(batch[fill_key])
                        if fill_value.shape[1] == max_constraints:
                            fill_out = fill_value.copy()
                        else:
                            fill_out = np.stack([empty_selection_tensors(max_constraints)[fill_key] for _ in range(n)], axis=0)
                            k2 = min(fill_value.shape[1], max_constraints)
                            fill_out[:, :k2] = fill_value[:, :k2]
                    else:
                        fill_out = np.stack([empty_selection_tensors(max_constraints)[fill_key] for _ in range(n)], axis=0)
                    fill_out[empty_rows] = default_row[fill_key]
                    batch[fill_key] = fill_out
                return batch
        batch[key] = out
    return batch


def resolve_selection_source(
    path: str | Path | None,
    split: str,
    config: Mapping[str, Any] | None = None,
    species_table: SpeciesTable | None = None,
) -> SelectionSource:
    table = species_table or default_species_table()
    cfg = config or {}
    composition = str(cfg.get("composition", "match")).strip().lower()
    if composition not in {"match", "append"}:
        raise ValueError(
            "selection.composition must be either 'match' or 'append', "
            f"got {composition!r}"
        )
    raw_config_conditions = cfg.get("conditions", [])
    config_present = isinstance(raw_config_conditions, Sequence) and not isinstance(raw_config_conditions, (str, bytes)) and len(raw_config_conditions) > 0
    config_conditions = raw_config_conditions if config_present else []
    config_k = selection_max_constraints(cfg, len(config_conditions) if isinstance(config_conditions, Sequence) else 0)
    h5_split_text = h5_root_text = None
    has_per_event = False
    per_event_k = 0
    split_conditions: list[dict[str, Any]] = []
    root_conditions: list[dict[str, Any]] = []
    if path is not None:
        import h5py

        with h5py.File(path, "r") as handle:
            group = handle[split] if split in handle else next(iter(handle.values()))
            h5_split_text = _decode_attr(group.attrs.get(SELECTION_ATTR))
            h5_root_text = _decode_attr(handle.attrs.get(SELECTION_ATTR))
            if h5_split_text:
                split_conditions = normalize_conditions(json.loads(h5_split_text), table)
            if h5_root_text:
                root_conditions = normalize_conditions(json.loads(h5_root_text), table)
            selection = _selection_group(group)
            if selection is not None:
                missing = [key for key in SELECTION_KEYS if key not in selection]
                if missing:
                    raise ValueError(f"incomplete HDF5 selection group in {path}:{split}; missing {missing}")
                has_per_event = True
                per_event_k = int(selection["selection_mask"].shape[1])
    if composition == "append" and config_present and has_per_event:
        raise ValueError(
            "selection.composition='append' is not supported for HDF5 per-event "
            f"selection tensors in {path}:{split}; materialize the composed rows first"
        )
    appended_conditions = normalize_conditions(
        {"conditions": config_conditions}, table
    ) if config_present else []
    combined_condition_count = (
        max(len(split_conditions), len(root_conditions)) + len(appended_conditions)
        if composition == "append"
        else len(appended_conditions)
    )
    lengths = [config_k, per_event_k, len(split_conditions), len(root_conditions), combined_condition_count]
    max_constraints = max([value for value in lengths if value is not None] or [0])
    h5_specs: list[tuple[str, dict[str, np.ndarray]]] = []
    if h5_split_text:
        h5_specs.append(("split_attr", selection_tensors_from_conditions(json.loads(h5_split_text), table, max_constraints)))
    if h5_root_text:
        h5_specs.append(("root_attr", selection_tensors_from_conditions(json.loads(h5_root_text), table, max_constraints)))
    h5_default = h5_specs[0][1] if h5_specs else None
    for name, tensors in h5_specs[1:]:
        if not selection_tensors_equal(h5_default, tensors, max_constraints):
            raise ValueError(
                f"conflicting selection conditions between {h5_specs[0][0]} and {name} "
                f"for {path or '<memory>'}:{split}"
            )

    if composition == "append":
        base_conditions = split_conditions or root_conditions
        base_identities = {
            (
                row["observable"],
                row["subject_kind"],
                row["subject_species_id"],
                row["subject_group"],
                row["subject_role"],
            )
            for row in base_conditions
        }
        for row in appended_conditions:
            identity = (
                row["observable"],
                row["subject_kind"],
                row["subject_species_id"],
                row["subject_group"],
                row["subject_role"],
            )
            if identity in base_identities:
                raise ValueError(
                    "selection.composition='append' cannot overwrite or duplicate an "
                    f"HDF5 selection identity for {path or '<memory>'}:{split}"
                )
            base_identities.add(identity)
        combined_conditions = [*base_conditions, *appended_conditions]
        default = (
            _selection_tensors_from_normalized_conditions(
                combined_conditions, max_constraints
            )
            if combined_conditions
            else None
        )
    else:
        specs = list(h5_specs)
        if config_present:
            specs.append(
                (
                    "config",
                    selection_tensors_from_conditions(
                        {"conditions": config_conditions}, table, max_constraints
                    ),
                )
            )
        default = specs[0][1] if specs else None
        for name, tensors in specs[1:]:
            if not selection_tensors_equal(default, tensors, max_constraints):
                raise ValueError(
                    f"conflicting selection conditions between {specs[0][0]} and {name} "
                    f"for {path or '<memory>'}:{split}"
                )
    if path is not None and has_per_event and default is not None:
        import h5py

        with h5py.File(path, "r") as handle:
            group = handle[split] if split in handle else next(iter(handle.values()))
            n_events = int(group["selection"]["selection_mask"].shape[0]) if SELECTION_GROUP in group else int(group["selection_mask"].shape[0])
            batch_size = 8192
            for start in range(0, n_events, batch_size):
                stop = min(start + batch_size, n_events)
                batch = read_h5_selection_batch(group, slice(start, stop), max_constraints)
                if batch is None:
                    continue
                mask = np.asarray(batch["selection_mask"], dtype=np.bool_)
                for local in np.nonzero(mask.any(axis=1))[0].tolist():
                    row = {key: value[local] for key, value in batch.items()}
                    if not selection_tensors_equal(row, default, max_constraints):
                        raise ValueError(
                            f"conflicting per-event selection row {start + local} with fallback selection for {path}:{split}"
                        )
    active = has_per_event or default is not None or selection_enabled(cfg)
    if default is None and active:
        default = empty_selection_tensors(max_constraints)
    return SelectionSource(default=default, max_constraints=max_constraints, active=active, has_per_event=has_per_event)


def hard_selection_acceptance_from_observables(
    selection: Mapping[str, Any],
    observables: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluate one canonical hard-selection tensor row on event observables.

    This is the deployment/evaluation counterpart of the ordinary ``S``
    tensor contract.  It intentionally accepts the canonical tensors emitted
    by :func:`resolve_selection_source`, rather than a second ad-hoc list of
    cuts.  Lower bounds are inclusive and upper bounds are exclusive, matching
    indexed-view filtering and the Q2/theta checkpoint gates.

    The compact event-observable table currently supports the event-level
    leptonic observables plus distinguished-particle momentum and beam angle.
    Species/group subjects require a particle-level table and therefore fail
    closed here instead of silently evaluating the wrong particle.
    """

    required = (
        "selection_observable_id",
        "selection_subject_kind_id",
        "selection_value",
        "selection_bound_mask",
        "selection_hard_mask",
        "selection_mask",
    )
    missing = [key for key in required if key not in selection]
    if missing:
        raise KeyError(f"selection tensors missing keys: {missing}")

    tensors = {key: np.asarray(selection[key]) for key in required}
    for key, value in tensors.items():
        expected_ndim = 2 if key == "selection_value" or key == "selection_bound_mask" else 1
        if value.ndim != expected_ndim:
            raise ValueError(
                "hard observable acceptance requires one canonical selection row; "
                f"{key} has shape {value.shape}"
            )
    k = int(tensors["selection_mask"].shape[0])
    if any(int(value.shape[0]) != k for value in tensors.values()):
        raise ValueError("selection tensor widths do not match")
    if tensors["selection_value"].shape[1:] != (2,) or tensors[
        "selection_bound_mask"
    ].shape[1:] != (2,):
        raise ValueError("selection bound tensors must have trailing width two")

    n_events: int | None = None
    for key, value in observables.items():
        array = np.asarray(value)
        if array.ndim < 1:
            continue
        if n_events is None:
            n_events = int(array.shape[0])
        elif int(array.shape[0]) != n_events:
            raise ValueError(
                f"observable row-count mismatch for {key!r}: "
                f"{array.shape[0]} != {n_events}"
            )
    if n_events is None:
        raise ValueError("observable table is empty")

    accepted = np.ones(n_events, dtype=np.bool_)
    reports: list[dict[str, Any]] = []
    active = tensors["selection_mask"].astype(np.bool_) & tensors[
        "selection_hard_mask"
    ].astype(np.bool_)
    event_level = {
        int(SelectionObservableID.Q2): ("Q2", 1.0),
        int(SelectionObservableID.W_LEPTONIC): ("W_leptonic", 1.0),
        int(SelectionObservableID.OMEGA): ("omega", 1.0),
    }
    distinguished = {
        int(SelectionObservableID.P): ("lepton_p", 1.0),
        int(SelectionObservableID.THETA_BEAM): (
            "lepton_theta_deg",
            np.pi / 180.0,
        ),
    }
    for slot in np.nonzero(active)[0].tolist():
        observable_id = int(tensors["selection_observable_id"][slot])
        subject_kind = int(tensors["selection_subject_kind_id"][slot])
        if observable_id in event_level:
            if subject_kind not in {
                int(SelectionSubjectKindID.EVENT),
                int(SelectionSubjectKindID.DISTINGUISHED),
            }:
                raise ValueError(
                    f"observable id {observable_id} with subject kind {subject_kind} "
                    "requires a particle-level acceptance table"
                )
            key, conversion = event_level[observable_id]
        elif observable_id in distinguished:
            if subject_kind != int(SelectionSubjectKindID.DISTINGUISHED):
                raise ValueError(
                    f"observable id {observable_id} requires a distinguished subject, "
                    f"got kind {subject_kind}"
                )
            key, conversion = distinguished[observable_id]
        else:
            raise ValueError(
                f"hard selection observable id {observable_id} is not available in "
                "the compact generated-observable table"
            )
        if key not in observables:
            raise KeyError(
                f"hard selection observable id {observable_id} requires generated key {key!r}"
            )
        values = np.asarray(observables[key], dtype=np.float64).reshape(-1) * float(
            conversion
        )
        if values.size != n_events:
            raise ValueError(
                f"generated key {key!r} has {values.size} rows, expected {n_events}"
            )
        finite = np.isfinite(values)
        local = finite.copy()
        bounds = tensors["selection_bound_mask"][slot].astype(np.bool_)
        limits = tensors["selection_value"][slot].astype(np.float64)
        lower_failed = np.zeros(n_events, dtype=np.bool_)
        upper_failed = np.zeros(n_events, dtype=np.bool_)
        if bool(bounds[0]):
            lower_failed = finite & (values < float(limits[0]))
            local &= values >= float(limits[0])
        if bool(bounds[1]):
            upper_failed = finite & (values >= float(limits[1]))
            local &= values < float(limits[1])
        accepted &= local
        reports.append(
            {
                "slot": int(slot),
                "observable_id": observable_id,
                "subject_kind_id": subject_kind,
                "generated_key": key,
                "conversion_to_selection_units": float(conversion),
                "lower_active": bool(bounds[0]),
                "lower": float(limits[0]) if bool(bounds[0]) else None,
                "upper_active": bool(bounds[1]),
                "upper": float(limits[1]) if bool(bounds[1]) else None,
                "accepted_count": int(local.sum()),
                "lower_rejected_count": int(lower_failed.sum()),
                "upper_rejected_count": int(upper_failed.sum()),
                "nonfinite_rejected_count": int((~finite).sum()),
            }
        )
    receipt = {
        "schema": "canonical_hard_selection_observable_acceptance_v1",
        "interval_semantics": "lower_inclusive_upper_exclusive",
        "event_count": int(n_events),
        "hard_constraint_count": int(active.sum()),
        "accepted_count": int(accepted.sum()),
        "rejected_count": int((~accepted).sum()),
        "constraints": reports,
    }
    return accepted, receipt


def selection_scale_tensor(device, dtype=None):
    import torch

    if dtype is None:
        dtype = torch.float32
    size = max(int(obs) for obs in SelectionObservableID) + 1
    values = torch.ones(size, dtype=dtype, device=device)
    for obs, scale in OBSERVABLE_DEFAULT_SCALES.items():
        values[int(obs)] = float(scale)
    return values
