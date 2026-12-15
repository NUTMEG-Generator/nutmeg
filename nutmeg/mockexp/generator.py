from __future__ import annotations

import shutil
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .event_table import (
    EventData,
    combine_event_data,
    event_data_has_invalid_sampled_energy_rate_context,
    load_input_sample,
)
from .families import measurement_families, normalize_family_name
from .histogramming import HistogramRaw, fill_histogram
from .io import write_npz, write_summary_table, write_yaml
from .normalization import normalize_histogram
from .observables import compute_observable
from .schema import GeneratorConfig, InputSampleSpec, MeasurementSpec, UncertaintySpec
from .selections import (
    EventSummary,
    build_selection_mask,
    compute_event_summary_vectorized,
    filter_sample_projectile_target_flux,
)
from .suites import build_suites
from .uncertainty import build_uncertainty_arrays
from .validation import validate_dataset


def generate_mock_dataset(
    event_inputs: Sequence[InputSampleSpec],
    suite_ids: Sequence[str],
    output_dir: str | Path,
    config: GeneratorConfig,
    *,
    uncertainty: UncertaintySpec | None = None,
    extra_measurements: Sequence[MeasurementSpec] = (),
) -> dict[str, Any]:
    output = Path(output_dir)
    _prepare_output_dir(output, overwrite=config.overwrite)
    data = combine_event_data([load_input_sample(spec) for spec in event_inputs])
    measurements = build_suites(suite_ids, uncertainty=uncertainty)
    measurements.extend(extra_measurements)
    measurements = [_with_default_truth_sample(spec, event_inputs) for spec in measurements]
    measurements, filter_metadata = _filter_measurements_by_family(measurements, config)
    warnings: list[str] = []
    if bool(config.skip_invalid_sampled_energy_absolute) and event_data_has_invalid_sampled_energy_rate_context(data):
        kept: list[MeasurementSpec] = []
        for spec in measurements:
            if spec.normalization.kind == "absolute":
                warnings.append(
                    f"{spec.measurement_id}: skipped absolute normalization because an input H5 marks "
                    "sampled projectile-energy rate fields as diagnostic-only"
                )
                continue
            kept.append(spec)
        measurements = kept

    summary_cache: dict[tuple[tuple[tuple[str, float], ...], bool], EventSummary] = {}
    manifest_measurements: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    split_counts = {"train": 0, "validation": 0, "holdout": 0}

    for spec in measurements:
        summary = _summary_for_spec(data, spec, summary_cache)
        result = _generate_measurement(data, summary, spec, config)
        split_counts[spec.split] = split_counts.get(spec.split, 0) + 1
        rel_meta = Path("measurements") / f"{spec.measurement_id}.yaml"
        rel_npz = Path("measurements") / f"{spec.measurement_id}.npz"
        write_npz(output / rel_npz, result["arrays"])
        metadata = result["metadata"]
        families = measurement_families(spec)
        metadata["measurement_families"] = families
        metadata["values"] = {
            "array_file": rel_npz.name,
            "value_key": "values",
            "sumw_key": "sumw",
            "sumw2_key": "sumw2",
            "entries_key": "entries",
        }
        write_yaml(output / rel_meta, metadata)
        manifest_measurements.append(
            {
                "measurement_id": spec.measurement_id,
                "metadata_file": str(rel_meta),
                "array_file": str(rel_npz),
                "split": spec.split,
                "measurement_families": families,
            }
        )
        summary_rows.append(
            result["summary_row"]
            | {
                "metadata_file": str(rel_meta),
                "array_file": str(rel_npz),
                "measurement_families": families,
            }
        )
        warnings.extend(result["warnings"])

    summary_paths = write_summary_table(output, summary_rows)
    manifest = {
        "format": config.output_format,
        "dataset_id": config.dataset_id,
        "dataset_version": int(config.dataset_version),
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "generator_version": None,
        "truth_samples": [dict(source) for source in data.source_metadata],
        "suites": list(dict.fromkeys(spec.suite_id for spec in measurements)),
        "units": dict(config.units),
        "beam_axis": [float(value) for value in config.beam_axis],
        "measurements": manifest_measurements,
        "splits": split_counts,
        "summary_tables": summary_paths,
        "measurement_family_filters": filter_metadata,
        "dataset_metadata": dict(config.dataset_metadata),
        "notes": list(config.notes),
        "warnings": warnings,
    }
    write_yaml(output / "manifest.yaml", manifest)
    report = validate_dataset(
        output,
        write_report=True,
        allow_model_specific_metadata=bool(config.allow_model_specific_metadata),
    )
    return {
        "manifest": manifest,
        "validation": report.to_dict(),
        "summary_rows": summary_rows,
        "output_dir": str(output),
    }


def _filter_measurements_by_family(
    measurements: Sequence[MeasurementSpec],
    config: GeneratorConfig,
) -> tuple[list[MeasurementSpec], dict[str, Any]]:
    include = {
        normalize_family_name(value)
        for value in config.include_measurement_families
        if str(value).strip()
    }
    exclude = {
        normalize_family_name(value)
        for value in config.exclude_measurement_families
        if str(value).strip()
    }
    kept: list[MeasurementSpec] = []
    excluded: list[dict[str, Any]] = []
    available: set[str] = set()
    for spec in measurements:
        families = set(measurement_families(spec))
        available.update(families)
        include_ok = not include or bool(families & include)
        exclude_hit = sorted(families & exclude)
        if include_ok and not exclude_hit:
            kept.append(spec)
            continue
        reason = "not_included" if not include_ok else "excluded"
        excluded.append(
            {
                "measurement_id": spec.measurement_id,
                "split": spec.split,
                "families": sorted(families),
                "reason": reason,
                "matched_exclude_families": exclude_hit,
            }
        )
    if include and not any(set(measurement_families(spec)) & include for spec in measurements):
        raise ValueError(f"measurement family include filter matched no measurements: {sorted(include)}")
    if exclude and not any(row["matched_exclude_families"] for row in excluded):
        raise ValueError(f"measurement family exclude filter matched no measurements: {sorted(exclude)}")
    if not kept:
        raise ValueError("measurement family filters removed every measurement")
    return kept, {
        "include": sorted(include),
        "exclude": sorted(exclude),
        "available_families": sorted(available),
        "kept_measurements": len(kept),
        "excluded_measurements": excluded,
    }


def _prepare_output_dir(path: Path, *, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory already exists and is not empty: {path}")
        shutil.rmtree(path)
    (path / "measurements").mkdir(parents=True, exist_ok=True)
    (path / "summaries").mkdir(parents=True, exist_ok=True)


def _with_default_truth_sample(spec: MeasurementSpec, inputs: Sequence[InputSampleSpec]) -> MeasurementSpec:
    if spec.truth_sample_id is not None or len(inputs) != 1:
        return spec
    return replace(spec, truth_sample_id=inputs[0].sample_id)


def _summary_for_spec(
    data: EventData,
    spec: MeasurementSpec,
    cache: dict[tuple[tuple[tuple[str, float], ...], bool], EventSummary],
) -> EventSummary:
    threshold_key = tuple(sorted(spec.support.thresholds.to_dict().items()))
    key = (threshold_key, bool(spec.support.allow_any_charged_lepton_anchor))
    if key not in cache:
        cache[key] = compute_event_summary_vectorized(
            data,
            spec.support.thresholds,
            allow_any_charged_lepton_anchor=spec.support.allow_any_charged_lepton_anchor,
        )
    return cache[key]


def _generate_measurement(
    data: EventData,
    summary: EventSummary,
    spec: MeasurementSpec,
    config: GeneratorConfig,
) -> dict[str, Any]:
    sample_mask = filter_sample_projectile_target_flux(data, spec)
    selected = sample_mask & build_selection_mask(data, summary, spec.support)
    observables = [compute_observable(data, summary, observable.name) for observable in spec.observables]
    edges = [np.asarray(observable.bins, dtype=np.float64) for observable in spec.observables]
    weights = _weights_for_spec(data, spec, config)
    raw = fill_histogram(observables, weights, edges, selected)
    values, norm_metadata = normalize_histogram(raw, spec.normalization)
    uncertainty_arrays, uncertainty_metadata = build_uncertainty_arrays(
        raw,
        values,
        spec.normalization,
        spec.uncertainty,
        measurement=spec,
    )
    arrays: dict[str, np.ndarray] = {
        "values": values,
        "sumw": raw.sumw,
        "sumw2": raw.sumw2,
        "entries": raw.entries,
        "underflow": np.asarray(raw.underflow, dtype=np.float64),
        "overflow": np.asarray(raw.overflow, dtype=np.float64),
        "valid_events": np.asarray(raw.valid_events, dtype=np.int64),
        **uncertainty_arrays,
    }
    for axis, edge in enumerate(edges):
        arrays[f"bin_edges_{axis}"] = edge
        arrays[f"bin_centers_{axis}"] = 0.5 * (edge[1:] + edge[:-1])
        arrays[f"bin_widths_{axis}"] = np.diff(edge)
    warnings = _measurement_warnings(raw, spec, config)
    metadata = spec.to_metadata_dict()
    metadata["normalization"] = metadata["normalization"] | norm_metadata
    metadata["uncertainty"] = uncertainty_metadata
    metadata["bookkeeping"] = {
        "selected_events": int(raw.selected_events),
        "valid_events": int(raw.valid_events),
        "total_input_events": int(data.n_events),
        "underflow": float(raw.underflow),
        "overflow": float(raw.overflow),
        "nan_dropped": int(raw.nan_dropped),
        "empty_bins": np.argwhere(values == 0.0).tolist(),
        "warnings": warnings,
    }
    row = {
        "measurement_id": spec.measurement_id,
        "suite_id": spec.suite_id,
        "split": spec.split,
        "truth_sample_id": spec.truth_sample_id,
        "projectile_pdg": dict(spec.projectile).get("pdg"),
        "target_label": dict(spec.target).get("label"),
        "flux_id": dict(spec.beam).get("flux_id"),
        "signal": spec.support.signal,
        "observable_names": [observable.name for observable in spec.observables],
        "ndim": len(spec.observables),
        "normalization_kind": spec.normalization.kind,
        "selected_events": int(raw.selected_events),
        "valid_events": int(raw.valid_events),
        "total_input_events": int(data.n_events),
        "sum_values": float(np.nansum(values)),
        "nonzero_bins": int(np.count_nonzero(values)),
        "empty_bins": int(np.size(values) - np.count_nonzero(values)),
        "underflow": float(raw.underflow),
        "overflow": float(raw.overflow),
    }
    return {"arrays": arrays, "metadata": metadata, "summary_row": row, "warnings": warnings, "raw": raw}


def _weights_for_spec(data: EventData, spec: MeasurementSpec, config: GeneratorConfig) -> np.ndarray:
    n = data.n_events
    event_weight = np.asarray(data.events.get(config.event_weight_column, np.ones(n)), dtype=np.float64)
    event_weight = np.where(np.isfinite(event_weight), event_weight, 1.0)
    if spec.normalization.kind == "count":
        if str(spec.normalization.count_measure or "entry") == "event_weight":
            return event_weight * float(spec.weight)
        return np.ones(n, dtype=np.float64) * float(spec.weight)
    if spec.normalization.kind == "absolute":
        column = spec.normalization.rate_weight_column or config.rate_weight_column
        if column in data.events:
            rate = np.asarray(data.events[column], dtype=np.float64)
            rate = np.where(np.isfinite(rate), rate, 1.0)
            return event_weight * rate * float(spec.weight)
    return event_weight * float(spec.weight)


def _measurement_warnings(raw: HistogramRaw, spec: MeasurementSpec, config: GeneratorConfig) -> list[str]:
    warnings: list[str] = []
    allow_empty = config.allow_empty_measurements if spec.allow_empty is None else bool(spec.allow_empty)
    if raw.selected_events == 0:
        message = f"{spec.measurement_id}: selected no events"
        if allow_empty:
            warnings.append(message)
        else:
            raise ValueError(message)
    if raw.selected_events < int(config.min_selected_events):
        warnings.append(
            f"{spec.measurement_id}: selected_events={raw.selected_events} below min_selected_events={config.min_selected_events}"
        )
    total_flow = float(raw.sumw.sum() + raw.underflow + raw.overflow)
    if total_flow > 0.0:
        frac = float((raw.underflow + raw.overflow) / total_flow)
        if frac > float(config.overflow_warning_fraction):
            warnings.append(f"{spec.measurement_id}: underflow+overflow fraction {frac:.3f} exceeds threshold")
    return warnings
