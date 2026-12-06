from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import Dataset

from .selection import (
    SELECTION_BOOL_KEYS,
    SELECTION_KEYS,
    SELECTION_LONG_KEYS,
    selection_tensors_from_conditions,
)
from .vocab import SpeciesTable, default_species_table

RATE_SELECTION_KEYS = tuple(f"rate_{key}" for key in SELECTION_KEYS)
RATE_LONG_KEYS = {
    "rate_label_kind",
    "rate_row_id",
    "rate_group_id",
    "rate_parent_id",
    "rate_partition_id",
    "rate_norm_group_id",
    "rate_ratio_pairs",
    "rate_partition_parent",
    "rate_partition_children",
    "rate_monotonic_pairs",
    *tuple(f"rate_{key}" for key in SELECTION_LONG_KEYS),
}
RATE_BOOL_KEYS = {
    "rate_mask",
    "rate_has_absolute_target",
    "rate_has_shape_target",
    "rate_has_normalization_target",
    *tuple(f"rate_{key}" for key in SELECTION_BOOL_KEYS),
}
RATE_FLOAT_KEYS = {
    "log_rate_target",
    "rate_target",
    "log_rate_shape_target",
    "rate_shape_target",
    "log_rate_norm_target",
    "rate_norm_target",
    "rate_weight",
    "rate_count",
    "rate_parent_count",
    "rate_weight_sum",
    "rate_parent_weight_sum",
    "rate_effective_n",
    "rate_exposure",
    "rate_mc_var_log",
    "rate_bin_volume",
    "rate_ratio_target",
}
CROSS_ROW_LONG_KEYS = {
    "rate_ratio_pairs",
    "rate_partition_parent",
    "rate_partition_children",
    "rate_monotonic_pairs",
}
CROSS_ROW_FLOAT_KEYS = {"rate_ratio_target"}
CROSS_ROW_KEYS = CROSS_ROW_LONG_KEYS | CROSS_ROW_FLOAT_KEYS


@dataclass(frozen=True)
class RateQueryRow:
    initial_species_id: Any
    initial_properties: Any
    initial_p4: Any
    initial_p4_feat: Any
    initial_mask: Any
    rate_selection: Mapping[str, Any] | None = None
    log_rate_target: float | None = None
    rate_target: float | None = None
    log_rate_shape_target: float | None = None
    rate_shape_target: float | None = None
    log_rate_norm_target: float | None = None
    rate_norm_target: float | None = None
    rate_weight: float = 1.0
    rate_label_kind: int = 0
    rate_group_id: int = -1
    rate_parent_id: int = -1
    rate_partition_id: int = -1
    rate_norm_group_id: int = 0
    rate_label_source: str = ""


def _selection_to_rate(selection: Mapping[str, Any] | None, max_constraints: int = 0, species_table: SpeciesTable | None = None) -> dict[str, torch.Tensor]:
    if selection is None:
        tensors = selection_tensors_from_conditions({"conditions": []}, species_table, max_constraints=max_constraints)
    elif all(key in selection for key in SELECTION_KEYS):
        tensors = {key: selection[key] for key in SELECTION_KEYS}
    else:
        tensors = selection_tensors_from_conditions(selection, species_table, max_constraints=max_constraints or None)
    return {f"rate_{key}": torch.as_tensor(value, dtype=torch.long if key in SELECTION_LONG_KEYS else torch.bool if key in SELECTION_BOOL_KEYS else torch.float32) for key, value in tensors.items()}


def _tensor_for_key(key: str, value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value
    else:
        tensor = torch.as_tensor(value)
    if key in RATE_LONG_KEYS or key in {"initial_species_id", "initial_pdg"}:
        return tensor.to(dtype=torch.long)
    if key in RATE_BOOL_KEYS or key == "initial_mask":
        return tensor.to(dtype=torch.bool)
    return tensor.to(dtype=torch.float32)


class RateSupervisionDataset(Dataset):
    """One-row-per-query scalar rate supervision dataset.

    Rows are expected to already contain model-facing initial-state tensors. JSON
    and JSONL inputs are supported for small calibration sets; tensor-heavy
    production rate tables should normally use a prebuilt torch or HDF5 wrapper.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        rows: Sequence[Mapping[str, Any] | RateQueryRow] | None = None,
        *,
        species_table: SpeciesTable | None = None,
        max_rate_constraints: int = 0,
    ) -> None:
        self.path = None if path is None else Path(path).expanduser()
        self.species_table = species_table or default_species_table()
        self.max_rate_constraints = int(max_rate_constraints)
        if rows is not None:
            self.rows = [self._normalize_row(row) for row in rows]
        elif self.path is not None:
            self.rows = [self._normalize_row(row) for row in self._read_rows(self.path)]
        else:
            raise ValueError("RateSupervisionDataset requires path or rows")

    def _read_rows(self, path: Path) -> list[Mapping[str, Any]]:
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix.lower() in {".jsonl", ".ndjson"}:
            rows: list[Mapping[str, Any]] = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    text = line.strip()
                    if text:
                        rows.append(json.loads(text))
            return rows
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                payload = payload.get("rows", [])
            if not isinstance(payload, Sequence):
                raise ValueError(f"rate JSON must be a list or {{'rows': list}}: {path}")
            return [dict(row) for row in payload]
        if path.suffix.lower() in {".pt", ".pth"}:
            payload = torch.load(path, map_location="cpu")
            if isinstance(payload, Mapping):
                payload = payload.get("rows", payload)
                if isinstance(payload, Mapping):
                    n = int(next(value.shape[0] for value in payload.values() if torch.is_tensor(value) and value.ndim > 0))
                    return [{key: value[i] if torch.is_tensor(value) and value.shape[:1] else value for key, value in payload.items()} for i in range(n)]
            return list(payload)
        raise ValueError(f"unsupported rate supervision file extension: {path.suffix}")

    def _normalize_row(self, row: Mapping[str, Any] | RateQueryRow) -> dict[str, torch.Tensor | str]:
        raw = row if isinstance(row, Mapping) else row.__dict__
        out: dict[str, torch.Tensor | str] = {}
        required = ("initial_species_id", "initial_properties", "initial_p4", "initial_p4_feat", "initial_mask")
        missing = [key for key in required if key not in raw]
        if missing:
            raise ValueError(f"rate row missing required initial-state keys: {missing}")
        for key, value in raw.items():
            if key == "rate_selection":
                continue
            if key == "rate_label_source":
                out[key] = str(value)
                continue
            if key in required or key in RATE_FLOAT_KEYS or key in RATE_LONG_KEYS or key in RATE_BOOL_KEYS or key in RATE_SELECTION_KEYS:
                out[key] = _tensor_for_key(key, value)
        if not any(key in out for key in RATE_SELECTION_KEYS):
            out.update(_selection_to_rate(raw.get("rate_selection"), self.max_rate_constraints, self.species_table))
        if "rate_mask" not in out:
            out["rate_mask"] = torch.tensor(True, dtype=torch.bool)
        if "rate_weight" not in out:
            out["rate_weight"] = torch.tensor(1.0, dtype=torch.float32)
        return out

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        return self.rows[int(idx)]


def collate_rate_queries(rows: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor | list[str]]:
    if not rows:
        raise ValueError("cannot collate an empty rate batch")
    out: dict[str, torch.Tensor | list[str]] = {}
    keys = set().union(*(row.keys() for row in rows))
    global_to_local: dict[int, int] | None = None
    if all("rate_row_id" in row and torch.is_tensor(row["rate_row_id"]) for row in rows):
        global_to_local = {int(torch.as_tensor(row["rate_row_id"]).reshape(()).item()): i for i, row in enumerate(rows)}

    def _first_cross_tensor(key: str) -> torch.Tensor | None:
        for row in rows:
            value = row.get(key)
            if torch.is_tensor(value):
                return value
        return None

    def _remap_pairs(pairs: torch.Tensor, targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if global_to_local is None:
            return pairs.long(), targets
        remapped: list[list[int]] = []
        kept_targets: list[torch.Tensor] = []
        for i, pair in enumerate(pairs.reshape(-1, 2).long()):
            a = int(pair[0].item())
            b = int(pair[1].item())
            if a in global_to_local and b in global_to_local:
                remapped.append([global_to_local[a], global_to_local[b]])
                if targets is not None and i < targets.reshape(-1).shape[0]:
                    kept_targets.append(targets.reshape(-1)[i])
        if not remapped:
            empty_pairs = torch.empty((0, 2), dtype=torch.long)
            empty_targets = torch.empty((0,), dtype=targets.dtype if targets is not None else torch.float32) if targets is not None else None
            return empty_pairs, empty_targets
        out_pairs = torch.tensor(remapped, dtype=torch.long)
        out_targets = torch.stack(kept_targets).to(dtype=targets.dtype) if targets is not None and kept_targets else None
        return out_pairs, out_targets

    def _remap_partitions(parent: torch.Tensor, children: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parent = parent.reshape(-1).long()
        children = children.long()
        if children.ndim == 1:
            children = children.unsqueeze(0)
        if global_to_local is None:
            return parent, children
        kept_parent: list[int] = []
        kept_children: list[list[int]] = []
        for i in range(min(parent.shape[0], children.shape[0])):
            p = int(parent[i].item())
            raw = [int(x.item()) for x in children[i] if int(x.item()) >= 0]
            if p not in global_to_local or not raw or any(child not in global_to_local for child in raw):
                continue
            kept_parent.append(global_to_local[p])
            kept_children.append([global_to_local[child] for child in raw])
        if not kept_parent:
            return torch.empty((0,), dtype=torch.long), torch.empty((0, 0), dtype=torch.long)
        width = max(len(row) for row in kept_children)
        child_out = torch.full((len(kept_children), width), -1, dtype=torch.long)
        for i, row in enumerate(kept_children):
            child_out[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        return torch.tensor(kept_parent, dtype=torch.long), child_out

    ratio_target_out: torch.Tensor | None = None
    for key in sorted(keys):
        if key == "rate_ratio_target" and ratio_target_out is not None:
            out[key] = ratio_target_out
            continue
        if key == "rate_ratio_pairs":
            pairs = _first_cross_tensor(key)
            if pairs is None:
                continue
            target = _first_cross_tensor("rate_ratio_target")
            remapped_pairs, ratio_target_out = _remap_pairs(pairs, target)
            out[key] = remapped_pairs
            if ratio_target_out is not None:
                out["rate_ratio_target"] = ratio_target_out
            continue
        if key == "rate_monotonic_pairs":
            pairs = _first_cross_tensor(key)
            if pairs is None:
                continue
            out[key] = _remap_pairs(pairs)[0]
            continue
        if key == "rate_partition_parent":
            parent = _first_cross_tensor(key)
            children = _first_cross_tensor("rate_partition_children")
            if parent is None or children is None:
                continue
            out_parent, out_children = _remap_partitions(parent, children)
            out[key] = out_parent
            out["rate_partition_children"] = out_children
            continue
        if key == "rate_partition_children" and "rate_partition_children" in out:
            continue
        if key in CROSS_ROW_KEYS:
            value = _first_cross_tensor(key)
            if value is not None:
                out[key] = value
            continue
        values = [row[key] for row in rows if key in row]
        if not values:
            continue
        if key == "rate_label_source":
            out[key] = [str(row.get(key, "")) for row in rows]
            continue
        if all(torch.is_tensor(value) for value in values):
            out[key] = torch.stack([value for value in values], dim=0)
    return out


def prefixed_rate_selection_to_selection(batch: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy with rate_selection_* keys mapped to selection_*."""

    out = dict(batch)
    for key in SELECTION_KEYS:
        rate_key = f"rate_{key}"
        if rate_key in batch:
            out[key] = batch[rate_key]
    return out
