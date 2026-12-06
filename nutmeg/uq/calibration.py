from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
import yaml

from nutmeg.data.truth_only import is_truth_only_path
from nutmeg.mockexp.event_table import (
    EventData,
    combine_event_data,
    event_data_has_invalid_sampled_energy_rate_context,
    load_input_sample,
)
from nutmeg.mockexp.observables import compute_observable
from nutmeg.mockexp.schema import (
    CutSpec,
    InputSampleSpec,
    MeasurementSpec,
    NormalizationSpec,
    ObservableSpec,
    SelectionSpec,
    Thresholds,
    UncertaintySpec,
)
from nutmeg.mockexp.selections import (
    EventSummary,
    build_selection_mask,
    compute_event_summary,
    filter_sample_projectile_target_flux,
)
from nutmeg.mockexp.support import apply_unsupported_bin_policy, unsupported_bin_details

_CATEGORY_ANCHOR_OBSERVABLES = {"n_pions_total", "topology_category"}
_PION_CATEGORY_SIGNALS = {"cc0pi", "cc0pi1p", "cc1pi", "cc1piNp", "cc_ge2pi"}


@dataclass(frozen=True)
class CalibrationOptions:
    steps: int = 600
    lr: float = 0.05
    kl_strength: float = 1.0e-2
    l2_strength: float = 1.0e-4
    log_weight_clip: float = 3.0
    preservation_strength: float = 10.0
    count_mode: str = "shape"
    seed: int = 12345
    device: str = "cpu"
    unsupported_bin_policy: str = "warn"
    preserve_initial_mass: str = "none"
    temper_eta: float | str = 1.0
    auto_temper_min_ess_fraction: float = 0.25
    resampling_mode: str = "multinomial"
    pseudo_sampling_mode: str = "target"
    pseudo_energy_num_bins: int = 64
    pseudo_energy_min_GeV: float | None = None
    pseudo_energy_max_GeV: float | None = None
    solver_backend: str = "row-sparse"
    solver_dtype: str = "float64"


@dataclass(frozen=True)
class MeasurementTarget:
    spec: MeasurementSpec
    target: np.ndarray
    effective_kind: str
    bin_index: np.ndarray
    selected_mask: np.ndarray
    valid_mask: np.ndarray
    n_bins: int
    target_positive_unsupported_bins: list[int]
    proposal_entries: np.ndarray
    target_positive_unsupported_bin_details: list[dict[str, Any]] = field(default_factory=list)
    support_repairs: list[dict[str, Any]] = field(default_factory=list)
    preserve_total: bool = False
    base_selected_fraction: float = 0.0
    feature_offset: int = 0


@dataclass(frozen=True)
class CalibrationResult:
    base_weight: np.ndarray
    calibrated_weight: np.ndarray
    tempered_weight: np.ndarray
    calibrated_probability: np.ndarray
    log_weight_ratio: np.ndarray
    resampled_indices: np.ndarray | None
    resampled_event_weight: np.ndarray | None
    measurements: list[MeasurementTarget]
    measurement_scores: list[dict[str, Any]]
    summary: dict[str, Any]
    resampling_summary: dict[str, Any] | None = None
    trace: list[dict[str, float]] = field(default_factory=list)


@dataclass(frozen=True)
class CompiledCalibrationData:
    base_weight: np.ndarray
    measurements: list[MeasurementTarget]
    initial_ids: np.ndarray | None = None
    source_indices: np.ndarray | None = None


def calibrate_mockexp_lora(
    *,
    target_mockexp_dir: str | Path,
    proposal_input: InputSampleSpec,
    output_event_count: int | None = None,
    measurement_splits: Sequence[str] = ("train",),
    include_measurements: Sequence[str] = ("*",),
    exclude_measurements: Sequence[str] = (),
    include_normalization_kinds: Sequence[str] = (),
    exclude_normalization_kinds: Sequence[str] = (),
    options: CalibrationOptions | None = None,
) -> CalibrationResult:
    options = options or CalibrationOptions()
    t0 = time.perf_counter()
    data = load_input_sample(proposal_input)
    t_load = time.perf_counter()
    auto_shape_only_for_sampled_energy_rate = (
        event_data_has_invalid_sampled_energy_rate_context(data)
        and not include_normalization_kinds
        and not exclude_normalization_kinds
    )
    effective_include_normalization_kinds = (
        ("shape",) if auto_shape_only_for_sampled_energy_rate else include_normalization_kinds
    )
    targets = load_measurement_targets(
        Path(target_mockexp_dir),
        splits=measurement_splits,
        include_patterns=include_measurements,
        exclude_patterns=exclude_measurements,
        include_normalization_kinds=effective_include_normalization_kinds,
        exclude_normalization_kinds=exclude_normalization_kinds,
    )
    t_targets = time.perf_counter()
    anchored_signals = _anchored_signals(targets)
    compiled_measurements = compile_measurements(data, targets, anchored_signals, options=options)
    t_compile = time.perf_counter()
    if not compiled_measurements:
        raise ValueError("no usable mockexp measurements selected for calibration")
    _validate_options(options)
    base_weight = _base_event_weight(data)
    initial_ids = _initial_mass_ids(data)
    if options.preserve_initial_mass in {"exact", "penalty"} and initial_ids is None:
        raise ValueError(
            "preserve_initial_mass requires proposal rows to carry adaptation/initial_row_id "
            "or source_event_index"
        )
    compiled = CompiledCalibrationData(
        base_weight=base_weight,
        measurements=compiled_measurements,
        initial_ids=initial_ids,
        source_indices=_source_indices(data),
    )
    calibrated, trace = _solve_calibration(
        compiled.base_weight,
        compiled.measurements,
        options,
        initial_ids=compiled.initial_ids,
    )
    t_solve = time.perf_counter()
    resolved_temper_eta, auto_temper_summary = _resolve_temper_eta(
        base_weight,
        calibrated,
        initial_ids=initial_ids,
        options=options,
    )
    tempered = _temper_weights(
        base_weight,
        calibrated,
        initial_ids=initial_ids,
        eta=resolved_temper_eta,
        preserve_initial_mass=options.preserve_initial_mass == "exact",
    )
    probability = (
        tempered / tempered.sum()
        if tempered.sum() > 0.0
        else np.full_like(tempered, 1.0 / tempered.size)
    )
    rng = np.random.default_rng(options.seed)
    resampled = None
    resampled_event_weight = None
    resampling_summary = None
    if output_event_count is not None:
        if options.pseudo_sampling_mode == "energy_uniform":
            resampled, resampled_event_weight, resampling_summary = (
                _energy_uniform_resample_indices(
                    energy=np.asarray(data.events["projectile_energy"], dtype=np.float64),
                    target_weight=tempered,
                    n_events=int(output_event_count),
                    mode=str(options.resampling_mode),
                    rng=rng,
                    num_bins=int(options.pseudo_energy_num_bins),
                    min_GeV=options.pseudo_energy_min_GeV,
                    max_GeV=options.pseudo_energy_max_GeV,
                )
            )
        elif options.pseudo_sampling_mode == "energy_topology_uniform":
            resampled, resampled_event_weight, resampling_summary = (
                _energy_topology_uniform_resample_indices(
                    data=data,
                    energy=np.asarray(data.events["projectile_energy"], dtype=np.float64),
                    target_weight=tempered,
                    n_events=int(output_event_count),
                    mode=str(options.resampling_mode),
                    rng=rng,
                    num_bins=int(options.pseudo_energy_num_bins),
                    min_GeV=options.pseudo_energy_min_GeV,
                    max_GeV=options.pseudo_energy_max_GeV,
                )
            )
        else:
            resampled = _resample_indices(
                base_weight=base_weight,
                sample_weight=tempered,
                initial_ids=initial_ids,
                n_events=int(output_event_count),
                mode=str(options.resampling_mode),
                rng=rng,
            )
    scores = _measurement_scores(base_weight, calibrated, compiled.measurements)
    summary = _calibration_summary(
        base_weight,
        calibrated,
        tempered,
        compiled.measurements,
        scores,
        options,
        initial_ids=compiled.initial_ids,
        source_indices=compiled.source_indices,
        resolved_temper_eta=resolved_temper_eta,
        auto_temper_summary=auto_temper_summary,
    )
    _attach_performance_summary(
        summary,
        t0=t0,
        t_load=t_load,
        t_targets=t_targets,
        t_compile=t_compile,
        t_solve=t_solve,
        t_end=time.perf_counter(),
        row_count=base_weight.size,
        feature_count=sum(measurement.n_bins for measurement in compiled.measurements),
    )
    if auto_shape_only_for_sampled_energy_rate:
        summary["sampled_energy_rate_filter"] = {
            "active": True,
            "include_normalization_kinds": ["shape"],
            "reason": "proposal H5 marks copied sampled-energy rate fields as diagnostic-only",
        }
    return CalibrationResult(
        base_weight=base_weight,
        calibrated_weight=calibrated,
        tempered_weight=tempered,
        calibrated_probability=probability,
        log_weight_ratio=np.log(np.clip(calibrated, 1.0e-300, None))
        - np.log(np.clip(base_weight, 1.0e-300, None)),
        resampled_indices=resampled,
        resampled_event_weight=resampled_event_weight,
        measurements=compiled.measurements,
        measurement_scores=scores,
        summary=summary,
        resampling_summary=resampling_summary,
        trace=trace,
    )


def calibrate_mockexp_lora_from_proposal_view(
    *,
    target_mockexp_dir: str | Path,
    proposal_view: str | Path,
    base_weight_override: np.ndarray | None = None,
    base_weight_override_source: str | None = None,
    output_event_count: int | None = None,
    measurement_splits: Sequence[str] = ("train",),
    include_measurements: Sequence[str] = ("*",),
    exclude_measurements: Sequence[str] = (),
    include_normalization_kinds: Sequence[str] = (),
    exclude_normalization_kinds: Sequence[str] = (),
    options: CalibrationOptions | None = None,
) -> tuple[CalibrationResult, dict[str, Any]]:
    t0 = time.perf_counter()
    data, manifest = load_proposal_view_event_data(proposal_view)
    if base_weight_override is not None:
        override = np.asarray(base_weight_override, dtype=np.float64).reshape(-1)
        if int(override.size) != data.n_events:
            raise ValueError(
                "proposal-view base-weight override row count mismatch: "
                f"weights={int(override.size)} events={data.n_events}"
            )
        if not np.all(np.isfinite(override)) or np.any(override <= 0.0):
            raise ValueError(
                "proposal-view base-weight override must contain finite positive weights"
            )
        data.events["base_proposal_mass"] = override
    t_load = time.perf_counter()
    options = options or CalibrationOptions()
    auto_shape_only_for_sampled_energy_rate = (
        event_data_has_invalid_sampled_energy_rate_context(data)
        and not include_normalization_kinds
        and not exclude_normalization_kinds
    )
    effective_include_normalization_kinds = (
        ("shape",) if auto_shape_only_for_sampled_energy_rate else include_normalization_kinds
    )
    targets = load_measurement_targets(
        Path(target_mockexp_dir),
        splits=measurement_splits,
        include_patterns=include_measurements,
        exclude_patterns=exclude_measurements,
        include_normalization_kinds=effective_include_normalization_kinds,
        exclude_normalization_kinds=exclude_normalization_kinds,
    )
    t_targets = time.perf_counter()
    anchored_signals = _anchored_signals(targets)
    compiled_measurements = compile_measurements(data, targets, anchored_signals, options=options)
    t_compile = time.perf_counter()
    if not compiled_measurements:
        raise ValueError("no usable mockexp measurements selected for calibration")
    _validate_options(options)
    base_weight = _base_event_weight(data)
    initial_ids = _initial_mass_ids(data)
    if options.preserve_initial_mass in {"exact", "penalty"} and initial_ids is None:
        raise ValueError(
            "preserve_initial_mass requires proposal rows to carry adaptation/initial_row_id "
            "or source_event_index"
        )
    compiled = CompiledCalibrationData(
        base_weight=base_weight,
        measurements=compiled_measurements,
        initial_ids=initial_ids,
        source_indices=_source_indices(data),
    )
    calibrated, trace = _solve_calibration(
        compiled.base_weight,
        compiled.measurements,
        options,
        initial_ids=compiled.initial_ids,
    )
    t_solve = time.perf_counter()
    resolved_temper_eta, auto_temper_summary = _resolve_temper_eta(
        base_weight,
        calibrated,
        initial_ids=initial_ids,
        options=options,
    )
    tempered = _temper_weights(
        base_weight,
        calibrated,
        initial_ids=initial_ids,
        eta=resolved_temper_eta,
        preserve_initial_mass=options.preserve_initial_mass == "exact",
    )
    probability = (
        tempered / tempered.sum()
        if tempered.sum() > 0.0
        else np.full_like(tempered, 1.0 / tempered.size)
    )
    rng = np.random.default_rng(options.seed)
    resampled = None
    resampled_event_weight = None
    resampling_summary = None
    if output_event_count is not None:
        if options.pseudo_sampling_mode != "target":
            raise ValueError(
                "--proposal-view currently supports --resample-size only with "
                "--pseudo-sampling-mode target; write copied pseudo H5s from materialized proposal H5s"
            )
        resampled = _resample_indices(
            base_weight=base_weight,
            sample_weight=tempered,
            initial_ids=initial_ids,
            n_events=int(output_event_count),
            mode=str(options.resampling_mode),
            rng=rng,
        )
    scores = _measurement_scores(base_weight, calibrated, compiled.measurements)
    summary = _calibration_summary(
        base_weight,
        calibrated,
        tempered,
        compiled.measurements,
        scores,
        options,
        initial_ids=compiled.initial_ids,
        source_indices=compiled.source_indices,
        resolved_temper_eta=resolved_temper_eta,
        auto_temper_summary=auto_temper_summary,
    )
    _attach_performance_summary(
        summary,
        t0=t0,
        t_load=t_load,
        t_targets=t_targets,
        t_compile=t_compile,
        t_solve=t_solve,
        t_end=time.perf_counter(),
        row_count=base_weight.size,
        feature_count=sum(measurement.n_bins for measurement in compiled.measurements),
    )
    summary["proposal_view"] = {
        "schema": manifest.get("schema"),
        "path": str(Path(proposal_view)),
        "shard_count": int(len(manifest.get("shards", []))),
        "selected_rows": int(manifest.get("total_selected_rows", base_weight.size)),
        "loader_split": manifest.get("loader_split"),
        "h5_split": manifest.get("h5_split"),
    }
    if base_weight_override is not None:
        summary["base_weight_override"] = {
            "active": True,
            "source": str(base_weight_override_source or "caller-provided-array"),
            "rows": int(base_weight.size),
            "sum": float(base_weight.sum()),
            "ess": float(_ess(base_weight)),
            "ess_fraction": float(_ess(base_weight) / base_weight.size),
        }
    if auto_shape_only_for_sampled_energy_rate:
        summary["sampled_energy_rate_filter"] = {
            "active": True,
            "include_normalization_kinds": ["shape"],
            "reason": "proposal view marks copied sampled-energy rate fields as diagnostic-only",
        }
    return (
        CalibrationResult(
            base_weight=base_weight,
            calibrated_weight=calibrated,
            tempered_weight=tempered,
            calibrated_probability=probability,
            log_weight_ratio=np.log(np.clip(calibrated, 1.0e-300, None))
            - np.log(np.clip(base_weight, 1.0e-300, None)),
            resampled_indices=resampled,
            resampled_event_weight=resampled_event_weight,
            measurements=compiled.measurements,
            measurement_scores=scores,
            summary=summary,
            resampling_summary=resampling_summary,
            trace=trace,
        ),
        manifest,
    )


def load_proposal_view_event_data(proposal_view: str | Path) -> tuple[EventData, dict[str, Any]]:
    manifest_path = Path(proposal_view).expanduser()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["manifest_path"] = str(manifest_path.resolve())
    if manifest.get("schema") != "mockexp_lora_proposal_view_v1":
        raise ValueError(f"{manifest_path} is not a mockexp_lora_proposal_view_v1 manifest")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"{manifest_path} contains no proposal-view shards")
    samples: list[EventData] = []
    for shard_index, shard in enumerate(shards):
        if not isinstance(shard, Mapping):
            raise ValueError(f"{manifest_path}: shard {shard_index} is not a mapping")
        source_path = _proposal_view_source_path(shard)
        split = str(shard.get("split") or manifest.get("h5_split") or "train")
        _validate_proposal_view_shard_source(shard, source_path, split)
        indices = _load_proposal_view_indices(shard, manifest_path)
        data = load_input_sample(
            InputSampleSpec(
                sample_id=str(shard.get("sample_id") or f"proposal_view_shard_{shard_index:04d}"),
                h5_path=source_path,
                h5_split=split,
            )
        )
        samples.append(_subset_event_data(data, indices))
    combined = combine_event_data(samples)
    expected = int(manifest.get("total_selected_rows", combined.n_events))
    if combined.n_events != expected:
        raise ValueError(
            f"{manifest_path}: selected row count mismatch; manifest says {expected}, "
            f"loaded {combined.n_events}"
        )
    return combined, manifest


def write_weight_sidecars(
    result: CalibrationResult,
    proposal_view_manifest: Mapping[str, Any],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    out = Path(output_dir).expanduser()
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"weight sidecar directory already exists and is not empty: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    shards = proposal_view_manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError("proposal view manifest contains no shards")
    view_manifest_path = Path(str(proposal_view_manifest.get("manifest_path") or "."))
    counts = [int(shard.get("selected_count", 0)) for shard in shards]
    total = int(sum(counts))
    weights = np.asarray(result.calibrated_weight, dtype=np.float64).reshape(-1)
    if int(weights.size) != total:
        raise ValueError(f"calibrated weight length {weights.size} does not match proposal view rows {total}")
    sidecar_shards: list[dict[str, Any]] = []
    cursor = 0
    for shard_index, shard in enumerate(shards):
        if not isinstance(shard, Mapping):
            raise ValueError(f"proposal view shard {shard_index} is not a mapping")
        count = int(shard.get("selected_count", 0))
        source_path = _proposal_view_source_path(shard)
        split = str(shard.get("split") or proposal_view_manifest.get("h5_split") or "train")
        _validate_proposal_view_shard_source(shard, source_path, split)
        selected_indices = _load_proposal_view_indices(shard, view_manifest_path)
        selected_path = out / f"shard_{shard_index:04d}_selected_indices.npy"
        weight_path = out / f"shard_{shard_index:04d}_event_loss_weight.npy"
        with selected_path.open("wb") as handle:
            np.save(handle, np.asarray(selected_indices, dtype=np.int64))
        with weight_path.open("wb") as handle:
            np.save(handle, weights[cursor : cursor + count].astype(np.float64, copy=False))
        stat = source_path.stat()
        sidecar_shards.append(
            {
                "shard_index": int(shard_index),
                "source_path": str(source_path.resolve()),
                "split": split,
                "row_count": int(shard.get("row_count", 0)),
                "selected_count": count,
                "source_size": int(stat.st_size),
                "source_mtime_ns": int(stat.st_mtime_ns),
                "selected_indices_path": selected_path.name,
                "selected_indices_sha256": _array_sha256(selected_indices),
                "weights_path": weight_path.name,
                "weights_sha256": _array_sha256(weights[cursor : cursor + count]),
            }
        )
        cursor += count
    manifest = {
        "schema": "mockexp_lora_weight_sidecars_v1",
        "proposal_view_schema": proposal_view_manifest.get("schema"),
        "proposal_view": proposal_view_manifest.get("manifest_path"),
        "loader_split": proposal_view_manifest.get("loader_split"),
        "h5_split": proposal_view_manifest.get("h5_split"),
        "total_selected_rows": total,
        "weight_dataset_key": "event_loss_weight",
        "calibration_summary": result.summary,
        "shards": sidecar_shards,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(
        json.dumps(_jsonable(manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest_path


def _proposal_view_source_path(shard: Mapping[str, Any]) -> Path:
    raw = shard.get("source_path") or shard.get("path") or shard.get("h5_path")
    if not raw:
        raise ValueError("proposal-view shard is missing source_path")
    return Path(str(raw)).expanduser()


def _validate_proposal_view_shard_source(
    shard: Mapping[str, Any],
    source_path: Path,
    split: str,
) -> None:
    if not source_path.is_file():
        raise FileNotFoundError(f"proposal-view source shard does not exist: {source_path}")
    stat = source_path.stat()
    expected_size = shard.get("source_size", shard.get("size"))
    if expected_size is not None and int(expected_size) != int(stat.st_size):
        raise ValueError(
            f"proposal-view source shard size mismatch for {source_path}: "
            f"manifest={int(expected_size)} actual={int(stat.st_size)}"
        )
    expected_mtime = shard.get("source_mtime_ns", shard.get("mtime_ns"))
    if expected_mtime is not None and int(expected_mtime) != int(stat.st_mtime_ns):
        raise ValueError(
            f"proposal-view source shard mtime mismatch for {source_path}: "
            f"manifest={int(expected_mtime)} actual={int(stat.st_mtime_ns)}"
        )
    expected_split = str(shard.get("split") or split)
    if expected_split != str(split):
        raise ValueError(
            f"proposal-view split mismatch for {source_path}: manifest={expected_split!r} "
            f"requested={split!r}"
        )


def _load_proposal_view_indices(shard: Mapping[str, Any], manifest_path: Path) -> np.ndarray:
    raw = shard.get("selected_indices_path") or shard.get("indices_path")
    if not raw:
        raise ValueError("proposal-view shard is missing selected_indices_path")
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        base = manifest_path.parent if manifest_path.name else Path(".")
        path = base / path
    if not path.is_file():
        raise FileNotFoundError(f"proposal-view selected-index file does not exist: {path}")
    indices = np.load(path, allow_pickle=False, mmap_mode="r")
    indices = np.asarray(indices, dtype=np.int64)
    expected_count = shard.get("selected_count")
    if expected_count is not None and int(expected_count) != int(indices.shape[0]):
        raise ValueError(
            f"proposal-view selected-index count mismatch for {path}: "
            f"manifest={int(expected_count)} actual={int(indices.shape[0])}"
        )
    expected_digest = shard.get("selected_indices_sha256") or shard.get("indices_sha256")
    if expected_digest is not None:
        actual = _array_sha256(indices)
        if str(expected_digest) != actual:
            raise ValueError(
                f"proposal-view selected-index digest mismatch for {path}: "
                f"manifest={expected_digest} actual={actual}"
            )
    return indices


def _subset_event_data(data: EventData, indices: np.ndarray) -> EventData:
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= data.n_events):
        raise IndexError("proposal-view selected indices are outside the source shard row range")
    events: dict[str, np.ndarray] = {}
    for key, value in data.events.items():
        arr = np.asarray(value)
        if arr.shape and int(arr.shape[0]) == data.n_events:
            events[key] = arr[idx]
        else:
            events[key] = arr
    if "event_index" in events:
        events["event_index"] = np.arange(int(idx.size), dtype=np.int64)
    if "event_id" in events:
        events["event_id"] = np.arange(int(idx.size), dtype=np.int64)
    particles: dict[str, np.ndarray] = {}
    event_index = np.asarray(data.particles.get("event_index", []), dtype=np.int64).reshape(-1)
    if event_index.size:
        position = np.full(data.n_events, -1, dtype=np.int64)
        position[idx] = np.arange(int(idx.size), dtype=np.int64)
        keep = position[event_index] >= 0
        for key, value in data.particles.items():
            arr = np.asarray(value)
            particles[key] = arr[keep] if arr.shape and int(arr.shape[0]) == event_index.size else arr
        particles["event_index"] = position[event_index[keep]].astype(np.int64, copy=False)
        if "event_id" in particles:
            particles["event_id"] = particles["event_index"].astype(np.int64, copy=False)
    else:
        particles = {key: np.asarray(value) for key, value in data.particles.items()}
    metadata = [dict(item) for item in data.source_metadata]
    for item in metadata:
        item["proposal_view_selected_rows"] = int(idx.size)
    return EventData(events=events, particles=particles, source_metadata=metadata)


def _array_sha256(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(arr.dtype.str.encode("utf-8"))
    digest.update(str(tuple(int(dim) for dim in arr.shape)).encode("utf-8"))
    digest.update(arr.view(np.uint8))
    return f"sha256:{digest.hexdigest()}"


def load_measurement_targets(
    dataset_dir: Path,
    *,
    splits: Sequence[str],
    include_patterns: Sequence[str],
    exclude_patterns: Sequence[str],
    include_normalization_kinds: Sequence[str] = (),
    exclude_normalization_kinds: Sequence[str] = (),
) -> list[tuple[MeasurementSpec, np.ndarray]]:
    manifest_path = dataset_dir / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    selected: list[tuple[MeasurementSpec, np.ndarray]] = []
    split_set = set(splits)
    include_kind_set = _normalization_kind_filter(
        include_normalization_kinds, option_name="include_normalization_kinds"
    )
    exclude_kind_set = _normalization_kind_filter(
        exclude_normalization_kinds, option_name="exclude_normalization_kinds"
    )
    for row in manifest.get("measurements", []):
        measurement_id = str(row["measurement_id"])
        if str(row.get("split")) not in split_set:
            continue
        if not _matches_any(measurement_id, include_patterns):
            continue
        if exclude_patterns and _matches_any(measurement_id, exclude_patterns):
            continue
        meta_path = dataset_dir / str(row["metadata_file"])
        array_path = dataset_dir / str(row["array_file"])
        metadata = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        spec = _measurement_from_metadata(metadata)
        normalization_kind = str(spec.normalization.kind)
        if include_kind_set and normalization_kind not in include_kind_set:
            continue
        if exclude_kind_set and normalization_kind in exclude_kind_set:
            continue
        with np.load(array_path) as arrays:
            target = np.asarray(arrays["values"], dtype=np.float64)
        selected.append((spec, target))
    return selected


def compile_measurements(
    data: EventData,
    targets: Sequence[tuple[MeasurementSpec, np.ndarray]],
    anchored_signals: set[str],
    *,
    options: CalibrationOptions,
) -> list[MeasurementTarget]:
    summary_cache: dict[tuple[tuple[tuple[str, float], ...], bool], EventSummary] = {}
    compiled: list[MeasurementTarget] = []
    offset = 0
    base = _base_event_weight(data)
    base_total = float(base.sum())
    for spec, target_values in targets:
        if spec.normalization.kind == "ratio":
            continue
        summary = _summary_for_spec(data, spec, summary_cache)
        sample_mask = filter_sample_projectile_target_flux(
            data, replace(spec, truth_sample_id=None)
        )
        selected = sample_mask & build_selection_mask(data, summary, spec.support)
        observables = [
            compute_observable(data, summary, observable.name) for observable in spec.observables
        ]
        edges = [np.asarray(observable.bins, dtype=np.float64) for observable in spec.observables]
        bin_index, valid_mask, n_bins = _event_bin_indices(observables, edges, selected)
        target, effective_kind = _effective_target(target_values, spec.normalization.kind, options)
        if int(target.size) != n_bins:
            raise ValueError(
                f"{spec.measurement_id}: target has {target.size} bins but proposal evaluation has {n_bins}"
            )
        proposal_entries = np.bincount(bin_index[valid_mask], minlength=n_bins).astype(np.int64)
        unsupported = np.flatnonzero((target > 0.0) & (proposal_entries == 0)).astype(int).tolist()
        initial_unsupported_details = unsupported_bin_details(
            spec, edges, target, proposal_entries, unsupported
        )
        target, support_repairs = apply_unsupported_bin_policy(
            spec,
            edges,
            target,
            proposal_entries,
            initial_unsupported_details,
            effective_kind=effective_kind,
            policy=options.unsupported_bin_policy,
        )
        unsupported = np.flatnonzero((target > 0.0) & (proposal_entries == 0)).astype(int).tolist()
        unresolved_unsupported_details = unsupported_bin_details(
            spec, edges, target, proposal_entries, unsupported
        )
        preserve = _should_preserve_total(spec, effective_kind, anchored_signals)
        base_fraction = 0.0
        if preserve and base_total > 0.0:
            base_fraction = float(base[selected].sum() / base_total)
        compiled.append(
            MeasurementTarget(
                spec=spec,
                target=target,
                effective_kind=effective_kind,
                bin_index=bin_index,
                selected_mask=selected,
                valid_mask=valid_mask,
                n_bins=n_bins,
                target_positive_unsupported_bins=unsupported,
                proposal_entries=proposal_entries,
                target_positive_unsupported_bin_details=unresolved_unsupported_details,
                support_repairs=support_repairs,
                preserve_total=preserve,
                base_selected_fraction=base_fraction,
                feature_offset=offset,
            )
        )
        offset += n_bins
    return compiled


def write_calibration_outputs(
    result: CalibrationResult, output_dir: str | Path, *, overwrite: bool = False
) -> None:
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory already exists and is not empty: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "base_weight": result.base_weight,
        "calibrated_weight": result.calibrated_weight,
        "tempered_weight": result.tempered_weight,
        "calibrated_probability": result.calibrated_probability,
        "log_weight_ratio": result.log_weight_ratio,
    }
    if result.resampled_indices is not None:
        arrays["resampled_indices"] = result.resampled_indices
    if result.resampled_event_weight is not None:
        arrays["resampled_event_weight"] = result.resampled_event_weight
    np.savez(out / "weights.npz", **arrays)
    summary = dict(result.summary)
    if result.resampling_summary is not None:
        summary["resampling"] = result.resampling_summary
    (out / "calibration_summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out / "optimization_trace.jsonl").write_text(
        "".join(json.dumps(_jsonable(row), sort_keys=True) + "\n" for row in result.trace),
        encoding="utf-8",
    )
    _write_scores_csv(out / "measurement_scores.csv", result.measurement_scores)


def write_resampled_h5(
    source_h5: str | Path,
    output_h5: str | Path,
    indices: Sequence[int],
    *,
    source_split: str = "train",
    output_split: str | None = None,
    event_weight_mode: str = "unit",
    event_weights: Sequence[float] | None = None,
    overwrite: bool = False,
) -> None:
    output_split = output_split or source_split
    source = Path(source_h5)
    output = Path(output_h5)
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"output H5 already exists: {output}")
        output.unlink()
    idx = np.asarray(indices, dtype=np.int64)
    with h5py.File(source, "r") as src, h5py.File(output, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        if source_split not in src:
            raise ValueError(f"{source} does not contain split group {source_split!r}")
        src_group = src[source_split]
        dst_group = dst.create_group(output_split)
        _copy_attrs(src_group, dst_group)
        _copy_group_rows(src_group, dst_group, source_rows=_split_row_count(src_group), indices=idx)
        dst_group.attrs["nutmeg_shard_events"] = int(idx.size)
        dst_group.attrs["mockexp_lora_resampled"] = True
        adapt = dst_group.require_group("adaptation")
        _replace_nested_dataset(adapt, "source_event_index", idx.astype(np.int64))
        _replace_nested_dataset(adapt, "proposal_row_index", idx.astype(np.int64))
        if event_weight_mode not in {"unit", "copy", "corrected"}:
            raise ValueError("event_weight_mode must be 'unit', 'copy', or 'corrected'")
        if event_weight_mode == "unit":
            resolved_event_weight = np.ones(idx.size, dtype=np.float64)
        elif event_weight_mode == "copy":
            if "metadata/wght" not in dst_group:
                raise ValueError(
                    "event_weight_mode='copy' requires source metadata/wght"
                )
            resolved_event_weight = np.asarray(
                dst_group["metadata/wght"][:], dtype=np.float64
            ).reshape(-1)
        elif event_weight_mode == "corrected":
            if event_weights is None:
                raise ValueError("event_weight_mode='corrected' requires event_weights")
            resolved_event_weight = np.asarray(event_weights, dtype=np.float64).reshape(-1)
            if int(resolved_event_weight.size) != int(idx.size):
                raise ValueError(
                    "event_weights length "
                    f"{resolved_event_weight.size} does not match resampled row count {idx.size}"
                )
        if not np.isfinite(resolved_event_weight).all():
            raise ValueError(f"{event_weight_mode} event weights contain nonfinite values")
        if np.any(resolved_event_weight < 0.0):
            raise ValueError(f"{event_weight_mode} event weights contain negative values")
        if float(resolved_event_weight.sum()) <= 0.0:
            raise ValueError(f"{event_weight_mode} event weights must have positive total mass")

        # Pseudo rows always expose one canonical ordinary-training measure. Keep
        # metadata/wght for histogram replay/provenance and mirror that exact vector
        # into the loader-facing calibrated paths. In particular, unit mode must
        # overwrite any calibrated vector inherited from the proposal source.
        resolved_event_weight = resolved_event_weight.astype(np.float64)
        dst_group.attrs["event_loss_weight_dataset"] = "adaptation/calibrated_weight"
        dst_group.attrs["mockexp_lora_event_weight_mode"] = event_weight_mode
        metadata = dst_group.require_group("metadata")
        _replace_nested_dataset(adapt, "calibrated_weight", resolved_event_weight)
        _replace_nested_dataset(metadata, "event_loss_weight", resolved_event_weight)
        _replace_nested_dataset(metadata, "wght", resolved_event_weight)
        if event_weight_mode == "corrected":
            _replace_nested_dataset(
                adapt, "resampling_correction_weight", resolved_event_weight
            )


def write_weighted_h5(
    source_h5: str | Path,
    output_h5: str | Path,
    weights: Sequence[float],
    *,
    source_split: str = "train",
    output_split: str | None = None,
    weight_dataset: str = "adaptation/calibrated_weight",
    metadata_weight_dataset: str = "metadata/event_loss_weight",
    event_weight_mode: str = "preserve",
    overwrite: bool = False,
) -> None:
    output_split = output_split or source_split
    source = Path(source_h5)
    output = Path(output_h5)
    if output.exists():
        if not overwrite:
            raise FileExistsError(f"output H5 already exists: {output}")
        output.unlink()
    weight = np.asarray(weights, dtype=np.float64).reshape(-1)
    event_weight_mode = str(event_weight_mode or "preserve").strip().lower()
    if event_weight_mode not in {"preserve", "calibrated"}:
        raise ValueError("event_weight_mode must be 'preserve' or 'calibrated'")
    with h5py.File(source, "r") as src, h5py.File(output, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        if source_split not in src:
            raise ValueError(f"{source} does not contain split group {source_split!r}")
        src_group = src[source_split]
        source_rows = _split_row_count(src_group)
        if int(weight.size) != source_rows:
            raise ValueError(
                f"weights length {weight.size} does not match {source_split!r} row count {source_rows}"
            )
        src.copy(src_group, dst, name=output_split)
        dst_group = dst[output_split]
        dst_group.attrs["mockexp_lora_weighted"] = True
        dst_group.attrs["event_loss_weight_dataset"] = weight_dataset
        dst_group.attrs["mockexp_lora_event_weight_mode"] = event_weight_mode
        _replace_nested_dataset(dst_group, weight_dataset, weight.astype(np.float64))
        if metadata_weight_dataset:
            _replace_nested_dataset(dst_group, metadata_weight_dataset, weight.astype(np.float64))
        if event_weight_mode == "calibrated":
            _replace_nested_dataset(dst_group, "metadata/wght", weight.astype(np.float64))


def _solve_calibration(
    base_weight: np.ndarray,
    measurements: Sequence[MeasurementTarget],
    options: CalibrationOptions,
    *,
    initial_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    backend = str(options.solver_backend or "row-sparse").strip().lower()
    if backend != "row-sparse":
        raise ValueError("CalibrationOptions.solver_backend currently supports only 'row-sparse'")
    dtype = _solver_torch_dtype(options.solver_dtype)
    feature_count = sum(measurement.n_bins for measurement in measurements)
    device = torch.device(options.device)
    base = torch.as_tensor(base_weight, dtype=dtype, device=device).clamp_min(1.0e-300)
    if int(options.steps) <= 0:
        return base.detach().cpu().numpy().astype(np.float64), []
    base_prob = base / base.sum().clamp_min(1.0e-300)
    preserve_mode = str(options.preserve_initial_mass or "none").strip().lower()
    group_index = None
    base_group_mass = None
    if preserve_mode in {"exact", "penalty"} and initial_ids is not None:
        _unique, inverse = np.unique(
            np.asarray(initial_ids, dtype=np.int64).reshape(-1), return_inverse=True
        )
        group_index = torch.as_tensor(inverse.astype(np.int64), dtype=torch.long, device=device)
        base_group_mass = torch.zeros(int(_unique.size), dtype=dtype, device=device)
        base_group_mass.scatter_add_(0, group_index, base)
    lam = torch.zeros(feature_count, dtype=dtype, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([lam], lr=float(options.lr))
    tensors = [_torch_measurement(measurement, device=device, dtype=dtype) for measurement in measurements]
    trace: list[dict[str, float]] = []
    log_every = max(1, int(options.steps) // 20)
    eps = torch.tensor(1.0e-12, dtype=dtype, device=device)

    for step in range(max(0, int(options.steps))):
        optimizer.zero_grad(set_to_none=True)
        log_ratio = _row_sparse_log_ratio(
            lam,
            tensors,
            n_rows=int(base.numel()),
            dtype=dtype,
            device=device,
            clip=float(options.log_weight_clip),
        )
        raw_weights = base * torch.exp(log_ratio)
        weights = raw_weights
        if preserve_mode == "exact" and group_index is not None and base_group_mass is not None:
            denom = torch.zeros_like(base_group_mass)
            denom.scatter_add_(0, group_index, raw_weights)
            weights = base_group_mass[group_index] * raw_weights / denom[group_index].clamp_min(eps)
        loss = torch.zeros((), dtype=dtype, device=device)
        total = weights.sum().clamp_min(eps)
        for measurement, tensor_payload in zip(measurements, tensors, strict=True):
            mass = torch.zeros(measurement.n_bins, dtype=dtype, device=device)
            if tensor_payload["rows"].numel():
                mass.scatter_add_(0, tensor_payload["bins"], weights[tensor_payload["rows"]])
            target = tensor_payload["target"]
            if measurement.effective_kind == "absolute":
                active = (target > 0.0) | (mass > 0.0)
                if bool(active.any()):
                    residual = torch.log(mass[active] + eps) - torch.log(target[active] + eps)
                    loss = loss + float(measurement.spec.weight) * residual.square().mean()
            else:
                pred = mass / mass.sum().clamp_min(eps)
                loss = loss + float(measurement.spec.weight) * _hellinger_torch(pred, target)
            if measurement.preserve_total and tensor_payload["selected_rows"].numel():
                frac = weights[tensor_payload["selected_rows"]].sum() / total
                target_frac = torch.tensor(
                    measurement.base_selected_fraction, dtype=dtype, device=device
                )
                loss = loss + float(options.preservation_strength) * (frac - target_frac).square()
        if preserve_mode == "penalty" and group_index is not None and base_group_mass is not None:
            group_mass = torch.zeros_like(base_group_mass)
            group_mass.scatter_add_(0, group_index, weights)
            rel = group_mass / base_group_mass.clamp_min(eps) - 1.0
            loss = loss + float(options.preservation_strength) * rel.square().mean()
        prob = weights / total
        kl = (prob * (torch.log(prob + eps) - torch.log(base_prob + eps))).sum()
        loss = (
            loss
            + float(options.kl_strength) * kl
            + float(options.l2_strength) * lam.square().mean()
        )
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % log_every == 0 or step + 1 == int(options.steps):
            with torch.no_grad():
                ess = total.square() / weights.square().sum().clamp_min(eps)
                trace.append(
                    {
                        "step": float(step + 1),
                        "loss": float(loss.detach().cpu()),
                        "kl": float(kl.detach().cpu()),
                        "ess_fraction": float((ess / base.numel()).detach().cpu()),
                        "max_probability": float(prob.max().detach().cpu()),
                    }
                )

    with torch.no_grad():
        log_ratio = _row_sparse_log_ratio(
            lam,
            tensors,
            n_rows=int(base.numel()),
            dtype=dtype,
            device=device,
            clip=float(options.log_weight_clip),
        )
        raw_weights = base * torch.exp(log_ratio)
        if preserve_mode == "exact" and group_index is not None and base_group_mass is not None:
            denom = torch.zeros_like(base_group_mass)
            denom.scatter_add_(0, group_index, raw_weights)
            raw_weights = (
                base_group_mass[group_index] * raw_weights / denom[group_index].clamp_min(eps)
            )
        calibrated = raw_weights.detach().cpu().numpy()
    return calibrated.astype(np.float64), trace


def _solver_torch_dtype(value: str) -> torch.dtype:
    key = str(value or "float64").strip().lower()
    if key in {"float64", "double", "fp64"}:
        return torch.float64
    if key in {"float32", "single", "fp32"}:
        return torch.float32
    raise ValueError("--solver-dtype must be 'float64' or 'float32'")


def _row_sparse_log_ratio(
    lam: torch.Tensor,
    tensors: Sequence[Mapping[str, torch.Tensor]],
    *,
    n_rows: int,
    dtype: torch.dtype,
    device: torch.device,
    clip: float,
) -> torch.Tensor:
    log_ratio = torch.zeros(int(n_rows), dtype=dtype, device=device)
    for payload in tensors:
        rows = payload["rows"]
        if not rows.numel():
            continue
        cols = payload["feature_cols"]
        log_ratio.index_add_(0, rows, lam[cols])
    return torch.clamp(log_ratio, -float(clip), float(clip))


def _torch_measurement(
    measurement: MeasurementTarget, *, device: torch.device, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    rows = np.flatnonzero(measurement.valid_mask).astype(np.int64)
    selected_rows = np.flatnonzero(measurement.selected_mask).astype(np.int64)
    feature_cols = measurement.feature_offset + measurement.bin_index[rows]
    return {
        "rows": torch.as_tensor(rows, dtype=torch.long, device=device),
        "bins": torch.as_tensor(measurement.bin_index[rows], dtype=torch.long, device=device),
        "feature_cols": torch.as_tensor(feature_cols, dtype=torch.long, device=device),
        "selected_rows": torch.as_tensor(selected_rows, dtype=torch.long, device=device),
        "target": torch.as_tensor(measurement.target, dtype=dtype, device=device),
    }


def _measurement_reduction_mode(measurement: MeasurementTarget) -> str:
    if measurement.effective_kind == "absolute":
        return "weighted_absolute_bin_mass"
    return "weighted_normalized_shape"


def _measurement_term_class(measurement: MeasurementTarget) -> str:
    if measurement.effective_kind == "absolute":
        if measurement.spec.normalization.kind == "count":
            return "count_absolute_anchor"
        return "absolute_anchor"
    if measurement.preserve_total:
        return "shape_preserve_selected_category_mass"
    if measurement.spec.support.signal in _PION_CATEGORY_SIGNALS:
        return "shape_category_mass_allowed_by_parent_anchor"
    return "shape_conditional"


def _measurement_scores(
    base_weight: np.ndarray,
    calibrated_weight: np.ndarray,
    measurements: Sequence[MeasurementTarget],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for measurement in measurements:
        base_pred = _prediction(measurement, base_weight)
        final_pred = _prediction(measurement, calibrated_weight)
        if measurement.effective_kind == "absolute":
            base_distance = _log_mse(base_pred, measurement.target)
            final_distance = _log_mse(final_pred, measurement.target)
            base_l1 = float(np.nansum(np.abs(base_pred - measurement.target)))
            final_l1 = float(np.nansum(np.abs(final_pred - measurement.target)))
        else:
            base_distance = _hellinger_np(base_pred, measurement.target)
            final_distance = _hellinger_np(final_pred, measurement.target)
            base_l1 = float(np.nansum(np.abs(base_pred - measurement.target)))
            final_l1 = float(np.nansum(np.abs(final_pred - measurement.target)))
        rows.append(
            {
                "measurement_id": measurement.spec.measurement_id,
                "split": measurement.spec.split,
                "signal": measurement.spec.support.signal,
                "normalization_kind": measurement.spec.normalization.kind,
                "effective_kind": measurement.effective_kind,
                "calibration_term_class": _measurement_term_class(measurement),
                "calibration_reduction": _measurement_reduction_mode(measurement),
                "n_bins": measurement.n_bins,
                "selected_events": int(measurement.selected_mask.sum()),
                "valid_events": int(measurement.valid_mask.sum()),
                "unsupported_target_bins": measurement.target_positive_unsupported_bins,
                "unsupported_target_bin_details": measurement.target_positive_unsupported_bin_details,
                "support_repairs": measurement.support_repairs,
                "preserve_total": bool(measurement.preserve_total),
                "base_distance": float(base_distance),
                "calibrated_distance": float(final_distance),
                "distance_improvement": float(base_distance - final_distance),
                "base_l1": base_l1,
                "calibrated_l1": final_l1,
            }
        )
    return rows


def _calibration_summary(
    base_weight: np.ndarray,
    calibrated_weight: np.ndarray,
    tempered_weight: np.ndarray,
    measurements: Sequence[MeasurementTarget],
    scores: Sequence[Mapping[str, Any]],
    options: CalibrationOptions,
    *,
    initial_ids: np.ndarray | None,
    source_indices: np.ndarray | None,
    resolved_temper_eta: float,
    auto_temper_summary: Mapping[str, Any],
) -> dict[str, Any]:
    total = float(calibrated_weight.sum())
    ess = _ess(calibrated_weight)
    tempered_total = float(tempered_weight.sum())
    tempered_ess = _ess(tempered_weight)
    base_total = float(base_weight.sum())
    base_ess = _ess(base_weight)
    unsupported = sum(
        len(measurement.target_positive_unsupported_bins) for measurement in measurements
    )
    support_repairs = [
        repair for measurement in measurements for repair in measurement.support_repairs
    ]
    support_issues = [
        detail
        for measurement in measurements
        for detail in measurement.target_positive_unsupported_bin_details
    ]
    distances = [float(row["calibrated_distance"]) for row in scores]
    base_distances = [float(row["base_distance"]) for row in scores]
    normalization_kind_counts: dict[str, int] = {}
    effective_kind_counts: dict[str, int] = {}
    term_class_counts: dict[str, int] = {}
    reduction_counts: dict[str, int] = {}
    for measurement in measurements:
        kind = str(measurement.spec.normalization.kind)
        normalization_kind_counts[kind] = normalization_kind_counts.get(kind, 0) + 1
        effective = str(measurement.effective_kind)
        effective_kind_counts[effective] = effective_kind_counts.get(effective, 0) + 1
        term_class = _measurement_term_class(measurement)
        term_class_counts[term_class] = term_class_counts.get(term_class, 0) + 1
        reduction = _measurement_reduction_mode(measurement)
        reduction_counts[reduction] = reduction_counts.get(reduction, 0) + 1
    ess_fraction = ess / float(base_weight.size) if base_weight.size else 0.0
    tempered_ess_fraction = tempered_ess / float(base_weight.size) if base_weight.size else 0.0
    base_ess_fraction = base_ess / float(base_weight.size) if base_weight.size else 0.0
    ess_fraction_relative_to_base = ess / base_ess if base_ess > 0.0 else 0.0
    tempered_ess_fraction_relative_to_base = tempered_ess / base_ess if base_ess > 0.0 else 0.0
    return {
        "proposal_events": int(base_weight.size),
        "measurement_count": int(len(measurements)),
        "normalization_kind_counts": normalization_kind_counts,
        "effective_kind_counts": effective_kind_counts,
        "term_class_counts": term_class_counts,
        "reduction_counts": reduction_counts,
        "preserve_total_measurements": int(sum(1 for item in measurements if item.preserve_total)),
        "unsupported_target_positive_bins": int(unsupported),
        "support_repair_count": int(len(support_repairs)),
        "support_repairs": support_repairs,
        "support_issues": support_issues,
        "base_weight_sum": base_total,
        "calibrated_weight_sum": total,
        "tempered_weight_sum": tempered_total,
        "base_ess": base_ess,
        "base_ess_fraction": base_ess_fraction,
        "ess": ess,
        "ess_fraction": ess_fraction,
        "ess_fraction_relative_to_base": ess_fraction_relative_to_base,
        "tempered_ess": tempered_ess,
        "tempered_ess_fraction": tempered_ess_fraction,
        "tempered_ess_fraction_relative_to_base": tempered_ess_fraction_relative_to_base,
        "resolved_temper_eta": float(resolved_temper_eta),
        "auto_temper": dict(auto_temper_summary),
        "max_probability": float((calibrated_weight / total).max()) if total > 0.0 else 0.0,
        "max_tempered_probability": float((tempered_weight / tempered_total).max())
        if tempered_total > 0.0
        else 0.0,
        "max_weight_ratio": float(np.max(calibrated_weight / np.clip(base_weight, 1.0e-300, None))),
        "max_tempered_weight_ratio": float(
            np.max(tempered_weight / np.clip(base_weight, 1.0e-300, None))
        ),
        "initial_mass_drift": _initial_mass_drift_summary(
            base_weight, calibrated_weight, initial_ids
        ),
        "tempered_initial_mass_drift": _initial_mass_drift_summary(
            base_weight, tempered_weight, initial_ids
        ),
        "source_mass": _source_mass_summary(calibrated_weight, source_indices),
        "tempered_source_mass": _source_mass_summary(tempered_weight, source_indices),
        "mean_base_distance": float(np.mean(base_distances)) if base_distances else math.nan,
        "mean_calibrated_distance": float(np.mean(distances)) if distances else math.nan,
        "options": asdict(options),
        "stop_recommended": bool(unsupported > 0 or tempered_ess_fraction < 0.1),
    }


def _attach_performance_summary(
    summary: dict[str, Any],
    *,
    t0: float,
    t_load: float,
    t_targets: float,
    t_compile: float,
    t_solve: float,
    t_end: float,
    row_count: int,
    feature_count: int,
) -> None:
    row_count = int(row_count)
    feature_count = int(feature_count)
    dense_values = row_count * feature_count
    summary["performance"] = {
        "load_seconds": float(t_load - t0),
        "target_load_seconds": float(t_targets - t_load),
        "compile_seconds": float(t_compile - t_targets),
        "solve_seconds": float(t_solve - t_compile),
        "postprocess_seconds": float(t_end - t_solve),
        "total_seconds": float(t_end - t0),
        "row_count": row_count,
        "feature_count": feature_count,
        "dense_feature_matrix_gib_float32": float(dense_values * 4 / (1024**3)),
        "dense_feature_matrix_gib_float64": float(dense_values * 8 / (1024**3)),
    }


def _prediction(measurement: MeasurementTarget, weights: np.ndarray) -> np.ndarray:
    mass = np.bincount(
        measurement.bin_index[measurement.valid_mask],
        weights=np.asarray(weights, dtype=np.float64)[measurement.valid_mask],
        minlength=measurement.n_bins,
    ).astype(np.float64)
    if measurement.effective_kind == "absolute":
        return mass
    total = float(mass.sum())
    return mass / total if total > 0.0 else np.zeros_like(mass)


def _event_bin_indices(
    observables: Sequence[np.ndarray],
    edges: Sequence[np.ndarray],
    selected: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    n_events = int(selected.shape[0])
    if not edges:
        idx = np.full(n_events, -1, dtype=np.int64)
        valid = selected.copy()
        idx[valid] = 0
        return idx, valid, 1
    valid = selected.copy()
    coords: list[np.ndarray] = []
    dims: list[int] = []
    for values, edge in zip(observables, edges, strict=True):
        arr = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(arr)
        under = arr < edge[0]
        over = arr > edge[-1]
        valid &= finite & ~under & ~over
        coord = np.searchsorted(edge, arr, side="right") - 1
        coord[arr == edge[-1]] = len(edge) - 2
        coord = np.clip(coord, 0, len(edge) - 2)
        coords.append(coord.astype(np.int64))
        dims.append(len(edge) - 1)
    idx = np.full(n_events, -1, dtype=np.int64)
    if int(valid.sum()):
        idx[valid] = np.ravel_multi_index(tuple(coord[valid] for coord in coords), tuple(dims))
    return idx, valid, int(np.prod(dims, dtype=np.int64))


def _effective_target(
    values: np.ndarray,
    normalization_kind: str,
    options: CalibrationOptions,
) -> tuple[np.ndarray, str]:
    target = np.asarray(values, dtype=np.float64).reshape(-1)
    kind = normalization_kind
    if kind == "count" and options.count_mode == "shape":
        kind = "shape"
    if kind == "shape":
        total = float(np.nansum(target))
        target = target / total if total > 0.0 else np.zeros_like(target)
    elif kind == "absolute":
        target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    elif kind == "count":
        target = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        kind = "absolute"
    else:
        raise ValueError(f"unsupported calibration normalization kind: {normalization_kind}")
    target[target < 0.0] = 0.0
    return target.astype(np.float64), kind


def _summary_for_spec(
    data: EventData,
    spec: MeasurementSpec,
    cache: dict[tuple[tuple[tuple[str, float], ...], bool], EventSummary],
) -> EventSummary:
    threshold_key = tuple(sorted(spec.support.thresholds.to_dict().items()))
    key = (threshold_key, bool(spec.support.allow_any_charged_lepton_anchor))
    if key not in cache:
        cache[key] = compute_event_summary(
            data,
            spec.support.thresholds,
            allow_any_charged_lepton_anchor=spec.support.allow_any_charged_lepton_anchor,
        )
    return cache[key]


def _anchored_signals(targets: Sequence[tuple[MeasurementSpec, np.ndarray]]) -> set[str]:
    anchored: set[str] = set()
    for spec, _target in targets:
        signal = spec.support.signal
        names = {observable.name for observable in spec.observables}
        if spec.normalization.kind == "absolute":
            anchored.add(signal)
        if names & _CATEGORY_ANCHOR_OBSERVABLES and signal in {"inclusive_cc", "inclusive"}:
            anchored.update(_PION_CATEGORY_SIGNALS)
    return anchored


def _should_preserve_total(
    spec: MeasurementSpec, effective_kind: str, anchored_signals: set[str]
) -> bool:
    if effective_kind != "shape":
        return False
    signal = spec.support.signal
    if signal not in _PION_CATEGORY_SIGNALS:
        return False
    return signal not in anchored_signals


def _base_event_weight(data: EventData) -> np.ndarray:
    n = data.n_events
    raw = np.asarray(
        data.events.get("base_proposal_mass", data.events.get("event_weight", np.ones(n))),
        dtype=np.float64,
    ).reshape(n)
    raw = np.where(np.isfinite(raw) & (raw > 0.0), raw, 1.0)
    return raw.astype(np.float64)


def _validate_options(options: CalibrationOptions) -> None:
    backend = str(options.solver_backend or "row-sparse").strip().lower()
    if backend != "row-sparse":
        raise ValueError("solver_backend must be 'row-sparse'")
    _solver_torch_dtype(options.solver_dtype)
    preserve = str(options.preserve_initial_mass or "none").strip().lower()
    if preserve not in {"none", "exact", "penalty"}:
        raise ValueError("preserve_initial_mass must be 'none', 'exact', or 'penalty'")
    mode = str(options.resampling_mode or "multinomial").strip().lower()
    if mode not in {"multinomial", "residual", "systematic", "stratified"}:
        raise ValueError(
            "resampling_mode must be 'multinomial', 'residual', 'systematic', or 'stratified'"
        )
    pseudo_sampling = str(options.pseudo_sampling_mode or "target").strip().lower()
    if pseudo_sampling not in {"target", "energy_uniform", "energy_topology_uniform"}:
        raise ValueError(
            "pseudo_sampling_mode must be 'target', 'energy_uniform', or 'energy_topology_uniform'"
        )
    if int(options.pseudo_energy_num_bins) <= 0:
        raise ValueError("pseudo_energy_num_bins must be positive")
    raw_eta = options.temper_eta
    if isinstance(raw_eta, str) and raw_eta.strip().lower() == "auto":
        target_ess = float(options.auto_temper_min_ess_fraction)
        if not (math.isfinite(target_ess) and 0.0 < target_ess <= 1.0):
            raise ValueError("auto_temper_min_ess_fraction must be in (0, 1]")
    else:
        eta = float(raw_eta)
        if not (math.isfinite(eta) and eta > 0.0):
            raise ValueError("temper_eta must be finite and positive or 'auto'")


def _initial_mass_ids(data: EventData) -> np.ndarray | None:
    n = data.n_events
    for key in ("initial_row_id", "source_event_index"):
        if key not in data.events:
            continue
        values = np.asarray(data.events[key], dtype=np.int64).reshape(-1)
        if int(values.shape[0]) == n:
            return values
    return None


def _source_indices(data: EventData) -> np.ndarray | None:
    values = data.events.get("source_model_index")
    if values is None:
        return None
    indices = np.asarray(values, dtype=np.int64).reshape(-1)
    return indices if int(indices.shape[0]) == data.n_events else None


def _ess(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=np.float64).reshape(-1)
    values = np.where(np.isfinite(values) & (values > 0.0), values, 0.0)
    total = float(values.sum())
    if total <= 0.0 or values.size == 0:
        return 0.0
    return float(total * total / float(np.square(values).sum()))


def _ess_fraction(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return 0.0
    ess = _ess(values)
    return float(ess / float(values.size))


def _resolve_temper_eta(
    base_weight: np.ndarray,
    calibrated_weight: np.ndarray,
    *,
    initial_ids: np.ndarray | None,
    options: CalibrationOptions,
) -> tuple[float, dict[str, Any]]:
    raw_eta = options.temper_eta
    if not (isinstance(raw_eta, str) and raw_eta.strip().lower() == "auto"):
        eta = float(raw_eta)
        return eta, {"enabled": False, "resolved_eta": eta}

    preserve_initial_mass = options.preserve_initial_mass == "exact"
    target = min(max(float(options.auto_temper_min_ess_fraction), 0.0), 1.0)
    eta_one = 1.0
    eta_zero = 0.0
    base_like = _temper_weights(
        base_weight,
        calibrated_weight,
        initial_ids=initial_ids,
        eta=eta_zero,
        preserve_initial_mass=preserve_initial_mass,
    )
    base_eta0_ess = _ess_fraction(base_like)
    full = _temper_weights(
        base_weight,
        calibrated_weight,
        initial_ids=initial_ids,
        eta=eta_one,
        preserve_initial_mass=preserve_initial_mass,
    )
    full_ess = _ess_fraction(full)
    target_reachable = base_eta0_ess >= target
    common_summary = {
        "enabled": True,
        "target_ess_fraction": target,
        "calibrated_eta1_ess_fraction": full_ess,
        "base_eta0_ess_fraction": base_eta0_ess,
        "max_reachable_ess_fraction": base_eta0_ess,
        "target_reachable": bool(target_reachable),
    }
    if full_ess >= target:
        return eta_one, {
            **common_summary,
            "resolved_eta": eta_one,
            "resolved_ess_fraction": full_ess,
        }
    if not target_reachable:
        return eta_zero, {
            **common_summary,
            "resolved_eta": eta_zero,
            "resolved_ess_fraction": base_eta0_ess,
            "reason": "target_ess_unreachable_even_at_eta0",
        }

    lo = 0.0
    hi = 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        candidate = _temper_weights(
            base_weight,
            calibrated_weight,
            initial_ids=initial_ids,
            eta=mid,
            preserve_initial_mass=preserve_initial_mass,
        )
        if _ess_fraction(candidate) >= target:
            lo = mid
        else:
            hi = mid
    resolved = lo
    tempered = _temper_weights(
        base_weight,
        calibrated_weight,
        initial_ids=initial_ids,
        eta=resolved,
        preserve_initial_mass=preserve_initial_mass,
    )
    return resolved, {
        **common_summary,
        "resolved_eta": resolved,
        "resolved_ess_fraction": _ess_fraction(tempered),
    }


def _temper_weights(
    base_weight: np.ndarray,
    calibrated_weight: np.ndarray,
    *,
    initial_ids: np.ndarray | None,
    eta: float,
    preserve_initial_mass: bool,
) -> np.ndarray:
    base = np.asarray(base_weight, dtype=np.float64).reshape(-1)
    calibrated = np.asarray(calibrated_weight, dtype=np.float64).reshape(-1)
    ratio = np.clip(calibrated, 1.0e-300, None) / np.clip(base, 1.0e-300, None)
    raw = base * np.power(ratio, float(eta))
    raw = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)
    if initial_ids is not None and preserve_initial_mass:
        _unique, inverse = np.unique(
            np.asarray(initial_ids, dtype=np.int64).reshape(-1), return_inverse=True
        )
        base_group = np.bincount(inverse, weights=base, minlength=_unique.size).astype(np.float64)
        raw_group = np.bincount(inverse, weights=raw, minlength=_unique.size).astype(np.float64)
        scale = np.divide(
            base_group, raw_group, out=np.zeros_like(base_group), where=raw_group > 0.0
        )
        tempered = raw * scale[inverse]
    else:
        total = float(raw.sum())
        scale = float(base.sum()) / total if total > 0.0 else 1.0
        tempered = raw * scale
    return tempered.astype(np.float64)


def _resample_indices(
    *,
    base_weight: np.ndarray,
    sample_weight: np.ndarray,
    initial_ids: np.ndarray | None,
    n_events: int,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    n_events = int(n_events)
    if n_events < 0:
        raise ValueError("output_event_count must be nonnegative")
    mode = str(mode or "multinomial").strip().lower()
    weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    if n_events == 0:
        return np.zeros(0, dtype=np.int64)
    if initial_ids is None or mode == "multinomial":
        probability = _normalized_probability(weights)
        return rng.choice(
            np.arange(weights.size, dtype=np.int64), size=n_events, replace=True, p=probability
        )

    ids = np.asarray(initial_ids, dtype=np.int64).reshape(-1)
    unique, inverse = np.unique(ids, return_inverse=True)
    base_group = np.bincount(
        inverse, weights=np.asarray(base_weight, dtype=np.float64), minlength=unique.size
    )
    group_probability = _normalized_probability(base_group)
    group_draws = _resample_from_probability(group_probability, n_events, mode=mode, rng=rng)
    draw_counts = np.bincount(group_draws, minlength=unique.size).astype(np.int64)
    out_parts: list[np.ndarray] = []
    for group_id, count in enumerate(draw_counts.tolist()):
        if count <= 0:
            continue
        rows = np.flatnonzero(inverse == group_id).astype(np.int64)
        row_probability = _normalized_probability(weights[rows])
        out_parts.append(rng.choice(rows, size=int(count), replace=True, p=row_probability))
    if not out_parts:
        return np.zeros(0, dtype=np.int64)
    out = np.concatenate(out_parts).astype(np.int64, copy=False)
    rng.shuffle(out)
    return out


def _energy_uniform_resample_indices(
    *,
    energy: np.ndarray,
    target_weight: np.ndarray,
    n_events: int,
    mode: str,
    rng: np.random.Generator,
    num_bins: int,
    min_GeV: float | None,
    max_GeV: float | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    n_events = int(n_events)
    if n_events < 0:
        raise ValueError("output_event_count must be nonnegative")
    weights = np.asarray(target_weight, dtype=np.float64).reshape(-1)
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    if int(energy.size) != int(weights.size):
        raise ValueError("energy and target_weight row counts do not match")
    if n_events == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            {
                "mode": "energy_uniform",
                "events": 0,
            },
        )
    positive = np.isfinite(weights) & (weights > 0.0)
    finite_energy = np.isfinite(energy)
    if not bool((positive & finite_energy).any()):
        raise ValueError(
            "energy-uniform pseudo sampling needs positive target weight with finite projectile energy"
        )
    lo = float(min_GeV) if min_GeV is not None else float(np.min(energy[positive & finite_energy]))
    hi = float(max_GeV) if max_GeV is not None else float(np.max(energy[positive & finite_energy]))
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError("invalid energy-uniform range")
    edges = np.linspace(lo, hi, int(num_bins) + 1, dtype=np.float64)
    coord = np.searchsorted(edges, energy, side="right") - 1
    coord[energy == edges[-1]] = int(num_bins) - 1
    in_range = positive & finite_energy & (coord >= 0) & (coord < int(num_bins))
    outside_mass = float(weights[positive & ~in_range].sum())
    total_mass = float(weights[positive].sum())
    if outside_mass > max(1.0e-10, 1.0e-8 * total_mass):
        raise ValueError(
            "energy-uniform pseudo range excludes positive target mass: "
            f"outside_mass={outside_mass:.8g} total_mass={total_mass:.8g} range=[{lo:.8g}, {hi:.8g}]"
        )
    bin_mass = np.bincount(
        coord[in_range], weights=weights[in_range], minlength=int(num_bins)
    ).astype(np.float64)
    active = bin_mass > 0.0
    active_count = int(np.count_nonzero(active))
    if active_count <= 0:
        raise ValueError("energy-uniform pseudo sampling found no active energy bins")
    probability = np.zeros_like(weights, dtype=np.float64)
    active_rows = in_range & active[coord]
    probability[active_rows] = (
        weights[active_rows] / bin_mass[coord[active_rows]] / float(active_count)
    )
    probability = _normalized_probability(probability)
    indices = _resample_from_probability(probability, n_events, mode=mode, rng=rng)
    selected_q = np.clip(probability[indices], 1.0e-300, None)
    corrected = np.clip(weights[indices], 0.0, None) / selected_q
    correction_total = float(corrected.sum())
    if correction_total <= 0.0:
        raise ValueError("energy-uniform correction weights have nonpositive total")
    corrected = corrected * (float(corrected.size) / correction_total)
    selected_bins = coord[indices]
    draw_counts = np.bincount(
        selected_bins[(selected_bins >= 0) & (selected_bins < int(num_bins))],
        minlength=int(num_bins),
    )
    summary = {
        "mode": "energy_uniform",
        "events": int(indices.size),
        "num_bins": int(num_bins),
        "active_bins": active_count,
        "min_GeV": lo,
        "max_GeV": hi,
        "target_mass": total_mass,
        "target_mass_outside_range": outside_mass,
        "draw_count_min_active": int(draw_counts[active].min()) if active_count else 0,
        "draw_count_max_active": int(draw_counts[active].max()) if active_count else 0,
        "event_weight_min": float(corrected.min()) if corrected.size else 0.0,
        "event_weight_mean": float(corrected.mean()) if corrected.size else 0.0,
        "event_weight_max": float(corrected.max()) if corrected.size else 0.0,
    }
    return indices.astype(np.int64), corrected.astype(np.float64), summary


_ENERGY_TOPOLOGY_LABELS = (
    "noncc",
    "cc_0pi_0p",
    "cc_0pi_1p",
    "cc_0pi_ge2p",
    "cc_1pi_0p",
    "cc_1pi_1p",
    "cc_1pi_ge2p",
    "cc_ge2pi_0p",
    "cc_ge2pi_1p",
    "cc_ge2pi_ge2p",
)


def _energy_topology_uniform_resample_indices(
    *,
    data: EventData,
    energy: np.ndarray,
    target_weight: np.ndarray,
    n_events: int,
    mode: str,
    rng: np.random.Generator,
    num_bins: int,
    min_GeV: float | None,
    max_GeV: float | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    n_events = int(n_events)
    if n_events < 0:
        raise ValueError("output_event_count must be nonnegative")
    weights = np.asarray(target_weight, dtype=np.float64).reshape(-1)
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    if int(energy.size) != int(weights.size):
        raise ValueError("energy and target_weight row counts do not match")
    topology_id, topology_labels = _energy_topology_stratum_ids(data)
    if int(topology_id.size) != int(weights.size):
        raise ValueError("topology stratum row count does not match target_weight")
    if n_events == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            {
                "mode": "energy_topology_uniform",
                "events": 0,
                "topology_labels": list(topology_labels),
            },
        )
    positive = np.isfinite(weights) & (weights > 0.0)
    finite_energy = np.isfinite(energy)
    if not bool((positive & finite_energy).any()):
        raise ValueError(
            "energy-topology-uniform pseudo sampling needs positive target weight with finite projectile energy"
        )
    lo = float(min_GeV) if min_GeV is not None else float(np.min(energy[positive & finite_energy]))
    hi = float(max_GeV) if max_GeV is not None else float(np.max(energy[positive & finite_energy]))
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError("invalid energy-topology-uniform range")
    num_bins = int(num_bins)
    if num_bins <= 0:
        raise ValueError("pseudo_energy_num_bins must be positive")
    edges = np.linspace(lo, hi, num_bins + 1, dtype=np.float64)
    energy_bin = np.searchsorted(edges, energy, side="right") - 1
    energy_bin[energy == edges[-1]] = num_bins - 1
    n_topology = len(topology_labels)
    valid_topology = (topology_id >= 0) & (topology_id < n_topology)
    in_range = (
        positive & finite_energy & valid_topology & (energy_bin >= 0) & (energy_bin < num_bins)
    )
    outside_mass = float(weights[positive & ~in_range].sum())
    total_mass = float(weights[positive].sum())
    if outside_mass > max(1.0e-10, 1.0e-8 * total_mass):
        raise ValueError(
            "energy-topology-uniform pseudo range excludes positive target mass: "
            f"outside_mass={outside_mass:.8g} total_mass={total_mass:.8g} range=[{lo:.8g}, {hi:.8g}]"
        )
    cell_id = energy_bin * n_topology + topology_id
    n_cells = int(num_bins * n_topology)
    cell_mass = np.bincount(cell_id[in_range], weights=weights[in_range], minlength=n_cells).astype(
        np.float64
    )
    active = cell_mass > 0.0
    active_count = int(np.count_nonzero(active))
    if active_count <= 0:
        raise ValueError("energy-topology-uniform pseudo sampling found no active cells")
    probability = np.zeros_like(weights, dtype=np.float64)
    active_rows = in_range & active[cell_id]
    probability[active_rows] = (
        weights[active_rows] / cell_mass[cell_id[active_rows]] / float(active_count)
    )
    probability = _normalized_probability(probability)
    indices = _resample_from_probability(probability, n_events, mode=mode, rng=rng)
    selected_q = np.clip(probability[indices], 1.0e-300, None)
    corrected = np.clip(weights[indices], 0.0, None) / selected_q
    correction_total = float(corrected.sum())
    if correction_total <= 0.0:
        raise ValueError("energy-topology-uniform correction weights have nonpositive total")
    corrected = corrected * (float(corrected.size) / correction_total)
    selected_cells = cell_id[indices]
    draw_counts = np.bincount(
        selected_cells[(selected_cells >= 0) & (selected_cells < n_cells)],
        minlength=n_cells,
    )
    active_matrix = active.reshape(num_bins, n_topology)
    draw_matrix = draw_counts.reshape(num_bins, n_topology)
    mass_matrix = cell_mass.reshape(num_bins, n_topology)
    topology_mass = mass_matrix.sum(axis=0)
    topology_draws = draw_matrix.sum(axis=0)
    selected_topology = topology_id[indices]
    topology_weighted_draws = np.bincount(
        selected_topology[(selected_topology >= 0) & (selected_topology < n_topology)],
        weights=corrected[(selected_topology >= 0) & (selected_topology < n_topology)],
        minlength=n_topology,
    )
    weighted_total = float(topology_weighted_draws.sum())
    summary = {
        "mode": "energy_topology_uniform",
        "events": int(indices.size),
        "num_energy_bins": int(num_bins),
        "topology_strata": int(n_topology),
        "topology_labels": list(topology_labels),
        "active_cells": active_count,
        "active_topology_strata": int(np.count_nonzero(topology_mass > 0.0)),
        "min_GeV": lo,
        "max_GeV": hi,
        "target_mass": total_mass,
        "target_mass_outside_range": outside_mass,
        "draw_count_min_active_cell": int(draw_counts[active].min()) if active_count else 0,
        "draw_count_max_active_cell": int(draw_counts[active].max()) if active_count else 0,
        "event_weight_min": float(corrected.min()) if corrected.size else 0.0,
        "event_weight_mean": float(corrected.mean()) if corrected.size else 0.0,
        "event_weight_max": float(corrected.max()) if corrected.size else 0.0,
        "active_energy_bins_by_topology": {
            str(label): int(np.count_nonzero(active_matrix[:, index]))
            for index, label in enumerate(topology_labels)
            if topology_mass[index] > 0.0
        },
        "target_mass_fraction_by_topology": {
            str(label): float(topology_mass[index] / total_mass) if total_mass > 0.0 else 0.0
            for index, label in enumerate(topology_labels)
            if topology_mass[index] > 0.0
        },
        "draw_fraction_by_topology": {
            str(label): float(topology_draws[index] / max(int(indices.size), 1))
            for index, label in enumerate(topology_labels)
            if topology_draws[index] > 0
        },
        "weighted_draw_fraction_by_topology": {
            str(label): float(topology_weighted_draws[index] / weighted_total)
            if weighted_total > 0.0
            else 0.0
            for index, label in enumerate(topology_labels)
            if topology_weighted_draws[index] > 0.0
        },
    }
    return indices.astype(np.int64), corrected.astype(np.float64), summary


def _energy_topology_stratum_ids(data: EventData) -> tuple[np.ndarray, tuple[str, ...]]:
    summary = compute_event_summary(data, thresholds=Thresholds())
    projectile = np.asarray(
        data.events.get("projectile_pdg", np.zeros(data.n_events)), dtype=np.int64
    ).reshape(-1)
    neutrino_projectile = np.isin(np.abs(projectile), [12, 14, 16])
    cc = neutrino_projectile & np.asarray(summary.lepton_valid, dtype=np.bool_)
    pion_count = np.asarray(summary.counts["N_pi_total_above_threshold"], dtype=np.int64)
    proton_count = np.asarray(summary.counts["N_p_above_threshold"], dtype=np.int64)
    pion_bucket = np.where(pion_count == 0, 0, np.where(pion_count == 1, 1, 2))
    proton_bucket = np.where(proton_count == 0, 0, np.where(proton_count == 1, 1, 2))
    topology_id = np.zeros(data.n_events, dtype=np.int64)
    topology_id[cc] = 1 + 3 * pion_bucket[cc] + proton_bucket[cc]
    return topology_id, _ENERGY_TOPOLOGY_LABELS


def _resample_from_probability(
    probability: np.ndarray,
    n_events: int,
    *,
    mode: str,
    rng: np.random.Generator,
) -> np.ndarray:
    probability = _normalized_probability(probability)
    n = int(n_events)
    if mode == "residual":
        expected = n * probability
        copies = np.floor(expected).astype(np.int64)
        deterministic = np.repeat(np.arange(probability.size, dtype=np.int64), copies)
        remaining = n - int(deterministic.size)
        if remaining <= 0:
            out = deterministic[:n].copy()
            rng.shuffle(out)
            return out
        residual = expected - copies
        residual_probability = _normalized_probability(residual)
        random_part = rng.choice(
            np.arange(probability.size, dtype=np.int64),
            size=remaining,
            replace=True,
            p=residual_probability,
        )
        out = np.concatenate([deterministic, random_part]).astype(np.int64, copy=False)
        rng.shuffle(out)
        return out
    cdf = np.cumsum(probability)
    cdf[-1] = 1.0
    if mode == "systematic":
        positions = (rng.random() + np.arange(n, dtype=np.float64)) / float(n)
    elif mode == "stratified":
        positions = (np.arange(n, dtype=np.float64) + rng.random(n)) / float(n)
    else:
        return rng.choice(
            np.arange(probability.size, dtype=np.int64), size=n, replace=True, p=probability
        )
    return np.searchsorted(cdf, positions, side="right").astype(np.int64)


def _normalized_probability(weights: np.ndarray) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64).reshape(-1)
    values = np.where(np.isfinite(values) & (values > 0.0), values, 0.0)
    total = float(values.sum())
    if total <= 0.0:
        return np.full(values.shape, 1.0 / float(values.size), dtype=np.float64)
    return values / total


def _initial_mass_drift_summary(
    base_weight: np.ndarray,
    candidate_weight: np.ndarray,
    initial_ids: np.ndarray | None,
) -> dict[str, Any] | None:
    if initial_ids is None:
        return None
    _unique, inverse = np.unique(
        np.asarray(initial_ids, dtype=np.int64).reshape(-1), return_inverse=True
    )
    base = np.bincount(
        inverse, weights=np.asarray(base_weight, dtype=np.float64), minlength=_unique.size
    )
    candidate = np.bincount(
        inverse, weights=np.asarray(candidate_weight, dtype=np.float64), minlength=_unique.size
    )
    rel = np.divide(candidate - base, np.clip(base, 1.0e-300, None))
    return {
        "groups": int(_unique.size),
        "max_abs_relative": float(np.max(np.abs(rel))) if rel.size else 0.0,
        "mean_abs_relative": float(np.mean(np.abs(rel))) if rel.size else 0.0,
        "rms_relative": float(np.sqrt(np.mean(np.square(rel)))) if rel.size else 0.0,
    }


def _source_mass_summary(
    weights: np.ndarray, source_indices: np.ndarray | None
) -> dict[str, float] | None:
    if source_indices is None:
        return None
    source = np.asarray(source_indices, dtype=np.int64).reshape(-1)
    values = np.asarray(weights, dtype=np.float64).reshape(-1)
    total = float(values.sum())
    if total <= 0.0:
        return {}
    out: dict[str, float] = {}
    for index in sorted(int(item) for item in np.unique(source)):
        out[str(index)] = float(values[source == index].sum() / total)
    return out


def _measurement_from_metadata(metadata: Mapping[str, Any]) -> MeasurementSpec:
    support = dict(metadata.get("support") or {})
    norm = dict(metadata.get("normalization") or {})
    uncertainty = dict(metadata.get("uncertainty") or {})
    return MeasurementSpec(
        measurement_id=str(metadata["measurement_id"]),
        suite_id=str(metadata["suite_id"]),
        split=str(metadata["split"]),  # type: ignore[arg-type]
        truth_sample_id=metadata.get("truth_sample_id"),
        projectile=dict(metadata.get("projectile") or {}),
        target=dict(metadata.get("target") or {}),
        beam=dict(metadata.get("beam") or {}),
        support=SelectionSpec(
            signal=str(support["signal"]),
            fiducial_cuts=tuple(
                _cut_from_mapping(item) for item in support.get("fiducial_cuts", [])
            ),
            thresholds=Thresholds.from_mapping(support.get("thresholds")),
            allow_any_charged_lepton_anchor=bool(
                support.get("allow_any_charged_lepton_anchor", False)
            ),
        ),
        observables=tuple(
            ObservableSpec(
                name=str(item["name"]),
                bins=item.get("bins"),
                unit=item.get("unit"),
                label=item.get("label"),
                binning=item.get("binning"),
            )
            for item in metadata.get("observables", [])
        ),
        normalization=NormalizationSpec(
            kind=str(norm.get("kind", "shape")),  # type: ignore[arg-type]
            density=bool(norm.get("density", False)),
            bin_width_normalized=bool(norm.get("bin_width_normalized", False)),
            count_measure=str(norm.get("count_measure", "entry")),  # type: ignore[arg-type]
            rate_weight_column=norm.get("rate_weight_column"),
            denominator_measurement_id=norm.get("denominator_measurement_id"),
            units=norm.get("units"),
        ),
        uncertainty=UncertaintySpec(
            kind=str(uncertainty.get("kind", "none")),  # type: ignore[arg-type]
            fractional=uncertainty.get("fractional"),
            include_covariance=bool(uncertainty.get("include_covariance", False)),
            include_correlation=bool(uncertainty.get("include_correlation", False)),
            systematic_scale=float(uncertainty.get("systematic_scale", 1.0) or 1.0),
            profile=uncertainty.get("profile"),
            statistical_fraction=uncertainty.get("statistical_fraction"),
            nuisance_components=tuple(uncertainty.get("nuisance_components") or ()),
        ),
        weight=float(metadata.get("weight", 1.0) or 1.0),
        tags=tuple(metadata.get("tags", [])),
    )


def _cut_from_mapping(payload: Mapping[str, Any]) -> CutSpec:
    return CutSpec(
        variable=str(payload["variable"]),
        op=str(payload["op"]),
        value=payload["value"],
        unit=payload.get("unit"),
    )


def _copy_group_rows(
    src: h5py.Group,
    dst: h5py.Group,
    *,
    source_rows: int,
    indices: np.ndarray,
    include_truth_only: bool = False,
) -> None:
    for name, item in src.items():
        if not include_truth_only and is_truth_only_path(item.name):
            continue
        if isinstance(item, h5py.Dataset):
            if item.shape and int(item.shape[0]) == source_rows:
                data = np.asarray(item[...])[indices]
                dst.create_dataset(name, data=data)
            else:
                dst.create_dataset(name, data=np.asarray(item[...]))
            _copy_attrs(item, dst[name])
        elif isinstance(item, h5py.Group):
            child = dst.create_group(name)
            _copy_attrs(item, child)
            _copy_group_rows(
                item,
                child,
                source_rows=source_rows,
                indices=indices,
                include_truth_only=include_truth_only,
            )


def _copy_attrs(src: h5py.Dataset | h5py.Group, dst: h5py.Dataset | h5py.Group) -> None:
    for key, value in src.attrs.items():
        dst.attrs[key] = value


def _replace_nested_dataset(group: h5py.Group, path: str, data: np.ndarray) -> None:
    parts = [part for part in str(path).strip("/").split("/") if part]
    if not parts:
        raise ValueError("dataset path must not be empty")
    parent = group
    for part in parts[:-1]:
        parent = parent.require_group(part)
    name = parts[-1]
    if name in parent:
        del parent[name]
    parent.create_dataset(name, data=data)


def _split_row_count(group: h5py.Group) -> int:
    for key in ("initial_pdg", "final_pdg", "final_mask"):
        if key in group:
            return int(group[key].shape[0])
    raise ValueError(f"{group.name} does not contain a recognizable event-row dataset")


def _write_scores_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fields})


def _matches_any(value: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(value, pattern) for pattern in patterns)


def _normalization_kind_filter(kinds: Sequence[str], *, option_name: str) -> set[str]:
    allowed = {"shape", "absolute", "count", "ratio"}
    values = {str(kind).strip().lower() for kind in kinds if str(kind).strip()}
    unknown = sorted(values - allowed)
    if unknown:
        raise ValueError(
            f"{option_name} contains unsupported normalization kind(s): {', '.join(unknown)}; "
            f"expected one of {', '.join(sorted(allowed))}"
        )
    return values


def _hellinger_torch(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (
        0.5
        * (torch.sqrt(pred.clamp_min(0.0) + 1.0e-12) - torch.sqrt(target.clamp_min(0.0) + 1.0e-12))
        .square()
        .sum()
    )


def _hellinger_np(pred: np.ndarray, target: np.ndarray) -> float:
    return float(
        0.5
        * np.square(np.sqrt(np.clip(pred, 0.0, None)) - np.sqrt(np.clip(target, 0.0, None))).sum()
    )


def _log_mse(pred: np.ndarray, target: np.ndarray) -> float:
    active = (pred > 0.0) | (target > 0.0)
    if not bool(active.any()):
        return 0.0
    residual = np.log(np.clip(pred[active], 1.0e-12, None)) - np.log(
        np.clip(target[active], 1.0e-12, None)
    )
    return float(np.mean(np.square(residual)))


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(_jsonable(value), sort_keys=True)
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
