from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from nutmeg.data.h5_contract import read_h5_contract
from nutmeg.physics.nuclear import (
    ELEMENT_SYMBOLS,
    ion_pdg_array_to_AZ,
)
from nutmeg.physics.registry import p4_from_pdg_p3_numpy

from .schema import InputSampleSpec

ELEMENT_SYMBOL = ELEMENT_SYMBOLS
SUPPORTED_GST_EVENT_SHARD_MAJOR_VERSIONS = frozenset({"1", "2"})


@dataclass
class EventData:
    events: dict[str, np.ndarray]
    particles: dict[str, np.ndarray]
    source_metadata: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n_events(self) -> int:
        if not self.events:
            return 0
        first = next(iter(self.events.values()))
        return int(np.asarray(first).shape[0])


def event_data_has_invalid_sampled_energy_rate_context(data: EventData) -> bool:
    for source in data.source_metadata:
        if source.get("sampled_projectile_energy_rate_valid") is False:
            return True
    return False


def compute_content_hash(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_input_sample(spec: InputSampleSpec, *, verify_hash: bool | None = None) -> EventData:
    if spec.h5_path is not None:
        return load_h5_event_shard(spec, verify_hash=verify_hash)
    if spec.events_path is not None and spec.particles_path is not None:
        return load_event_particle_tables(spec, verify_hash=verify_hash)
    raise ValueError("input sample must provide either h5_path or events_path plus particles_path")


def combine_event_data(samples: Sequence[EventData]) -> EventData:
    if not samples:
        raise ValueError("at least one input sample is required")
    if len(samples) == 1:
        return samples[0]

    event_keys = sorted(set().union(*(sample.events.keys() for sample in samples)) | {"source_index"})
    particle_keys = sorted(set().union(*(sample.particles.keys() for sample in samples)))
    events: dict[str, list[np.ndarray]] = {key: [] for key in event_keys}
    particles: dict[str, list[np.ndarray]] = {key: [] for key in particle_keys}
    metadata: list[dict[str, Any]] = []
    event_offset = 0
    for sample in samples:
        n = sample.n_events
        source_offset = len(metadata)
        if sample.source_metadata:
            metadata.extend(sample.source_metadata)
        else:
            metadata.append({})
        for key in event_keys:
            if key == "source_index":
                raw_idx = sample.events.get("source_index")
                if raw_idx is None:
                    value = np.full(n, source_offset, dtype=np.int32)
                else:
                    value = np.asarray(raw_idx, dtype=np.int32) + source_offset
            elif key in sample.events:
                value = np.asarray(sample.events[key])
            else:
                value = _missing_event_column(key, n)
            if key == "event_index":
                value = np.arange(event_offset, event_offset + n, dtype=np.int64)
            events[key].append(value)
        m = int(np.asarray(sample.particles.get("event_index", [])).shape[0])
        for key in particle_keys:
            if key in sample.particles:
                value = np.asarray(sample.particles[key])
            else:
                value = _missing_particle_column(key, m)
            if key == "event_index":
                value = value.astype(np.int64, copy=False) + event_offset
            particles[key].append(value)
        event_offset += n
    return EventData(
        events={key: np.concatenate(parts, axis=0) for key, parts in events.items()},
        particles={key: np.concatenate(parts, axis=0) for key, parts in particles.items()},
        source_metadata=metadata,
    )


def load_h5_event_shard(spec: InputSampleSpec, *, verify_hash: bool | None = None) -> EventData:
    import h5py

    do_hash = spec.verify_hash if verify_hash is None else bool(verify_hash)
    path = Path(spec.h5_path or "").expanduser()
    info = read_h5_contract(path, split=spec.h5_split)
    _check_supported_h5_contract(info, allow_legacy=spec.allow_legacy_h5)
    with h5py.File(path, "r") as handle:
        if spec.h5_split not in handle:
            available = _split_group_names(handle)
            raise ValueError(
                f"{path} has no requested H5 split {spec.h5_split!r}; "
                f"available split groups: {available}"
            )
        split_name = spec.h5_split
        group = handle[split_name]
        _require_group_datasets(group, ["initial_pdg", "final_pdg", "final_mask"])
        initial_pdg = np.asarray(group["initial_pdg"][:], dtype=np.int64)
        n_events = int(initial_pdg.shape[0])
        initial_mask = (
            np.asarray(group["initial_mask"][:], dtype=np.bool_)
            if "initial_mask" in group
            else np.ones(initial_pdg.shape, dtype=np.bool_)
        )
        initial_p4 = (
            np.asarray(group["initial_p4"][:], dtype=np.float32)
            if "initial_p4" in group
            else np.zeros((*initial_pdg.shape, 4), dtype=np.float32)
        )
        projectile_slot, target_slot = _infer_initial_slots(initial_pdg, initial_mask)
        row_arange = np.arange(n_events, dtype=np.int64)
        projectile_pdg = initial_pdg[row_arange, projectile_slot]
        target_pdg = initial_pdg[row_arange, target_slot]
        projectile_p4 = initial_p4[row_arange, projectile_slot]

        is_ion, signed_A, signed_Z = ion_pdg_array_to_AZ(target_pdg)
        target_A = np.where(
            is_ion,
            np.abs(signed_A),
            np.where(np.isin(target_pdg, (2212, 2112)), 1, 0),
        ).astype(np.int64)
        target_Z = np.where(
            is_ion,
            np.abs(signed_Z),
            np.where(target_pdg == 2212, 1, 0),
        ).astype(np.int64)

        event_weight = np.ones(n_events, dtype=np.float64)
        event_weight_source = "unit"
        total_xsec_weight = np.full(n_events, np.nan, dtype=np.float64)
        sampled_projectile_energy_rate_valid: bool | None = None
        generated_source_row_rate_fields = False
        metadata_group = group.get("metadata")
        requested_weight_dataset = str(spec.event_weight_dataset or "").strip("/")
        if requested_weight_dataset:
            if requested_weight_dataset in group:
                event_weight = np.asarray(group[requested_weight_dataset][:], dtype=np.float64).reshape(n_events)
                event_weight_source = requested_weight_dataset
            else:
                raise ValueError(
                    f"{path} split {split_name!r} has no event weight dataset {requested_weight_dataset!r}"
                )
        if metadata_group is not None:
            if not requested_weight_dataset and "wght" in metadata_group:
                event_weight = np.asarray(metadata_group["wght"][:], dtype=np.float64).reshape(n_events)
                event_weight_source = "metadata/wght"
            if "XSec" in metadata_group:
                xsec_dataset = metadata_group["XSec"]
                total_xsec_weight = np.asarray(xsec_dataset[:], dtype=np.float64).reshape(n_events)
                if "sampled_projectile_energy_rate_valid" in xsec_dataset.attrs:
                    sampled_projectile_energy_rate_valid = bool(
                        xsec_dataset.attrs["sampled_projectile_energy_rate_valid"]
                    )
                if bool(xsec_dataset.attrs.get("generated_source_row_field", False)):
                    generated_source_row_rate_fields = True
        rate_group = group.get("rate")
        if rate_group is not None:
            if "sampled_projectile_energy_rate_valid" in rate_group.attrs:
                sampled_projectile_energy_rate_valid = bool(
                    rate_group.attrs["sampled_projectile_energy_rate_valid"]
                )
            if bool(rate_group.attrs.get("generated_source_row_field", False)):
                generated_source_row_rate_fields = True

        final_pdg = np.asarray(group["final_pdg"][:], dtype=np.int64)
        final_mask = np.asarray(group["final_mask"][:], dtype=np.bool_)
        if "final_p4" in group:
            final_p4 = np.asarray(group["final_p4"][:], dtype=np.float32)
        else:
            final_p3 = np.asarray(group["final_p3"][:], dtype=np.float32)
            final_p4 = _p4_from_p3(final_pdg, final_p3)
        particles = _flatten_final_particles(final_pdg, final_p4, final_mask)

        events: dict[str, np.ndarray] = {
            "event_index": row_arange,
            "event_id": row_arange.copy(),
            "source_index": np.zeros(n_events, dtype=np.int32),
            "projectile_pdg": projectile_pdg.astype(np.int64, copy=False),
            "projectile_energy": projectile_p4[:, 0].astype(np.float32, copy=False),
            "projectile_E": projectile_p4[:, 0].astype(np.float32, copy=False),
            "projectile_px": projectile_p4[:, 1].astype(np.float32, copy=False),
            "projectile_py": projectile_p4[:, 2].astype(np.float32, copy=False),
            "projectile_pz": projectile_p4[:, 3].astype(np.float32, copy=False),
            "target_pdg": target_pdg.astype(np.int64, copy=False),
            "target_A": target_A,
            "target_Z": target_Z,
            "event_weight": event_weight,
            "total_xsec_weight": total_xsec_weight,
        }
        for key in (
            "remnant_present",
            "remnant_A",
            "remnant_Z",
            "remnant_N",
            "remnant_ground_mass",
            "remnant_p3",
            "remnant_p4",
            "remnant_excitation",
        ):
            if key in group:
                events[key] = np.asarray(group[key][:])
        if "remnant_p3" not in events and "remnant_p4" in events:
            events["remnant_p3"] = np.asarray(events["remnant_p4"][:, 1:4], dtype=np.float32)
        if "source_event_index" in group:
            source_event_index = np.asarray(group["source_event_index"][:], dtype=np.int64).reshape(n_events)
            events["source_event_index"] = source_event_index
            events.setdefault("initial_row_id", source_event_index)
        adaptation_group = group.get("adaptation")
        if adaptation_group is not None:
            for dataset_name, event_name, dtype in (
                ("source_model_index", "source_model_index", np.int64),
                ("source_fraction", "source_fraction", np.float64),
                ("source_samples_per_initial", "source_samples_per_initial", np.int64),
                ("initial_row_id", "initial_row_id", np.int64),
                ("initial_weight", "initial_weight", np.float64),
                ("base_proposal_mass", "base_proposal_mass", np.float64),
            ):
                dataset = adaptation_group.get(dataset_name)
                if dataset is not None and int(dataset.shape[0]) == n_events:
                    events[event_name] = np.asarray(dataset[:], dtype=dtype).reshape(n_events)

    source = {
        "sample_id": spec.sample_id,
        "generator": spec.generator,
        "generator_tune": spec.generator_tune,
        "flux_id": spec.flux_id or "unspecified_flux",
        "target_label_override": spec.target_label,
        "input_h5_file": str(path),
        "input_h5_split": split_name,
        "event_weight_source": event_weight_source,
        "event_weight_sum": float(np.sum(event_weight)),
        "event_weight_nonunit_count": int(np.count_nonzero(~np.isclose(event_weight, 1.0))),
        "sampled_projectile_energy_rate_valid": sampled_projectile_energy_rate_valid,
        "generated_source_row_rate_fields": bool(generated_source_row_rate_fields),
        "content_hash": compute_content_hash(path) if do_hash else None,
        "h5_contract": {k: v for k, v in info.to_dict().items() if k != "root_attrs"},
    }
    return EventData(events=events, particles=particles, source_metadata=[source])


def _check_supported_h5_contract(info: Any, *, allow_legacy: bool) -> None:
    if info.status == "invalid_metadata":
        raise ValueError(f"invalid H5 contract metadata in {info.path}: {'; '.join(info.errors)}")
    if info.status == "legacy_unstamped":
        if allow_legacy:
            return
        raise ValueError(f"{info.path} is missing a NUTMEG H5 contract stamp")
    if info.name != "gst_event_shard":
        raise ValueError(f"unsupported H5 contract name {info.name!r}; expected 'gst_event_shard'")
    major = str(info.version or "").split(".", 1)[0]
    if major not in SUPPORTED_GST_EVENT_SHARD_MAJOR_VERSIONS:
        supported = ", ".join(f"{value}.x" for value in sorted(SUPPORTED_GST_EVENT_SHARD_MAJOR_VERSIONS))
        raise ValueError(
            f"unsupported gst_event_shard major version {info.version!r}; "
            f"expected one of: {supported}"
        )


def load_event_particle_tables(spec: InputSampleSpec, *, verify_hash: bool | None = None) -> EventData:
    do_hash = spec.verify_hash if verify_hash is None else bool(verify_hash)
    events = _load_table(Path(spec.events_path or ""))
    particles = _load_table(Path(spec.particles_path or ""))
    required_events = {"event_id", "projectile_pdg", "projectile_energy", "target_A", "target_Z", "target_label"}
    required_particles = {"event_id", "particle_index", "pdg", "px", "py", "pz", "E"}
    missing_events = sorted(required_events - set(events))
    missing_particles = sorted(required_particles - set(particles))
    if missing_events:
        raise ValueError(f"event table missing required columns: {missing_events}")
    if missing_particles:
        raise ValueError(f"particle table missing required columns: {missing_particles}")
    n_events = int(np.asarray(events["event_id"]).shape[0])
    events = {key: np.asarray(value) for key, value in events.items()}
    particles = {key: np.asarray(value) for key, value in particles.items()}
    events.setdefault("event_index", np.arange(n_events, dtype=np.int64))
    events.setdefault("source_index", np.zeros(n_events, dtype=np.int32))
    events.setdefault("event_weight", np.ones(n_events, dtype=np.float64))
    events.setdefault("total_xsec_weight", np.full(n_events, np.nan, dtype=np.float64))
    events.setdefault("projectile_E", np.asarray(events["projectile_energy"], dtype=np.float32))
    events.setdefault("projectile_px", np.zeros(n_events, dtype=np.float32))
    events.setdefault("projectile_py", np.zeros(n_events, dtype=np.float32))
    events.setdefault("projectile_pz", np.asarray(events["projectile_energy"], dtype=np.float32))
    particles = _ensure_particle_event_index(events, particles)
    source = {
        "sample_id": spec.sample_id,
        "generator": spec.generator,
        "generator_tune": spec.generator_tune,
        "flux_id": spec.flux_id or "unspecified_flux",
        "target_label_override": spec.target_label,
        "input_event_file": str(spec.events_path),
        "input_particle_file": str(spec.particles_path),
        "event_content_hash": compute_content_hash(spec.events_path) if do_hash else None,
        "particle_content_hash": compute_content_hash(spec.particles_path) if do_hash else None,
        "h5_contract": None,
    }
    return EventData(events=events, particles=particles, source_metadata=[source])


def _split_group_names(handle: Any) -> list[str]:
    required = {"initial_pdg", "final_pdg", "final_mask"}
    return [
        str(key)
        for key, value in handle.items()
        if hasattr(value, "keys") and required.issubset(value.keys())
    ]


def _require_group_datasets(group: Any, keys: Sequence[str]) -> None:
    missing = [key for key in keys if key not in group]
    if missing:
        raise ValueError(f"{group.name} missing required H5 datasets: {missing}")


def _infer_initial_slots(initial_pdg: np.ndarray, initial_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized slot inference for ``(projectile_slot, target_slot)`` without Python row loops."""
    n_events, n_slots = initial_pdg.shape
    if n_events == 0 or n_slots == 0:
        zeros = np.zeros(n_events, dtype=np.int64)
        return zeros, zeros.copy()
    valid = np.asarray(initial_mask, dtype=np.bool_)
    is_ion, _, _ = ion_pdg_array_to_AZ(initial_pdg)
    ion_valid = valid & is_ion
    has_ion = np.any(ion_valid, axis=1)
    first_ion_slot = np.argmax(ion_valid, axis=1)
    has_valid = np.any(valid, axis=1)
    last_valid_slot = (n_slots - 1) - np.argmax(valid[:, ::-1], axis=1)
    target = np.where(has_ion, first_ion_slot, np.where(has_valid, last_valid_slot, 0)).astype(np.int64)

    slot_indices = np.arange(n_slots, dtype=np.int64)[None, :]
    proj_candidates = valid & (slot_indices != target[:, None])
    has_proj = np.any(proj_candidates, axis=1)
    first_proj = np.argmax(proj_candidates, axis=1)
    first_valid = np.argmax(valid, axis=1)
    projectile = np.where(has_proj, first_proj, np.where(has_valid, first_valid, 0)).astype(np.int64)
    return projectile, target


def _p4_from_p3(pdgs: np.ndarray, p3: np.ndarray) -> np.ndarray:
    return p4_from_pdg_p3_numpy(pdgs, p3, dtype=np.float32)


def _flatten_final_particles(
    final_pdg: np.ndarray, final_p4: np.ndarray, final_mask: np.ndarray
) -> dict[str, np.ndarray]:
    active = np.asarray(final_mask, dtype=np.bool_) & (np.asarray(final_pdg) != 0)
    event_index, particle_index = np.nonzero(active)
    p4 = np.asarray(final_p4, dtype=np.float32)[event_index, particle_index]
    pdgs = np.asarray(final_pdg, dtype=np.int64)[event_index, particle_index]
    return {
        "event_index": event_index.astype(np.int64, copy=False),
        "event_id": event_index.astype(np.int64, copy=False),
        "particle_index": particle_index.astype(np.int64, copy=False),
        "pdg": pdgs,
        "px": p4[:, 1].astype(np.float32, copy=False),
        "py": p4[:, 2].astype(np.float32, copy=False),
        "pz": p4[:, 3].astype(np.float32, copy=False),
        "E": p4[:, 0].astype(np.float32, copy=False),
    }


def _load_table(path: Path) -> dict[str, np.ndarray]:
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as handle:
            return {key: np.asarray(handle[key]) for key in handle.files}
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            return {str(key): np.asarray(value) for key, value in payload.items()}
        return _records_to_columns(payload)
    if suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return _records_to_columns(records)
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return _records_to_columns(list(csv.DictReader(handle)))
    if suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("reading Parquet inputs requires optional pandas/pyarrow dependencies") from exc
        frame = pd.read_parquet(path)
        return {str(key): frame[key].to_numpy() for key in frame.columns}
    raise ValueError(f"unsupported table format: {path}")


def _records_to_columns(records: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    keys = sorted(set().union(*(record.keys() for record in records))) if records else []
    return {key: np.asarray([_coerce_scalar(record.get(key)) for record in records]) for key in keys}


def _coerce_scalar(value: Any) -> Any:
    if value is None:
        return value
    if isinstance(value, str):
        try:
            if any(ch in value for ch in ".eE"):
                return float(value)
            return int(value)
        except ValueError:
            return value
    return value


def _ensure_particle_event_index(
    events: Mapping[str, np.ndarray], particles: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    out = {key: np.asarray(value) for key, value in particles.items()}
    if "event_index" in out:
        return out
    lookup = {event_id: int(i) for i, event_id in enumerate(np.asarray(events["event_id"]).tolist())}
    out["event_index"] = np.asarray([lookup[event_id] for event_id in out["event_id"].tolist()], dtype=np.int64)
    return out


def _missing_event_column(key: str, n: int) -> np.ndarray:
    if key == "source_index":
        return np.zeros(n, dtype=np.int32)
    if key in {"remnant_p3"}:
        return np.full((n, 3), np.nan, dtype=np.float32)
    if key in {"remnant_p4"}:
        return np.full((n, 4), np.nan, dtype=np.float32)
    if key.endswith("_id") or key.endswith("_label") or key in {"sample_id", "generator", "generator_tune", "flux_id"}:
        return np.asarray([""] * n, dtype=object)
    return np.full(n, np.nan, dtype=np.float64)


def _missing_particle_column(key: str, n: int) -> np.ndarray:
    if key == "status":
        return np.asarray([""] * n, dtype=object)
    return np.full(n, np.nan, dtype=np.float32)
