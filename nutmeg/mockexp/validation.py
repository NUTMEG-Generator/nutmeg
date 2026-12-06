from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .io import read_yaml, write_yaml

BANNED_MODEL_STRINGS = [
    "lora",
    "flow_matching",
    "transport_kernel",
    "measure_corrected",
    "mechanism_token",
    "neural_model",
    "checkpoint",
    "adapter",
]

PATH_PROVENANCE_KEYS = {
    "bank_config",
    "covariance_file",
    "input_h5_file",
    "input_table_file",
    "input_events_file",
    "input_particles_file",
    "path",
}


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_measurements: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked_measurements": self.checked_measurements,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def validate_dataset(
    dataset_dir: str | Path,
    *,
    write_report: bool = False,
    allow_model_specific_metadata: bool = False,
) -> ValidationReport:
    root = Path(dataset_dir)
    report = ValidationReport()
    manifest_path = root / "manifest.yaml"
    if not manifest_path.exists():
        report.errors.append("missing manifest.yaml")
        return report
    manifest = read_yaml(manifest_path)
    if manifest.get("format") != "mockexp_histogram_dataset_v1":
        report.errors.append(f"unsupported manifest format {manifest.get('format')!r}")
    if not allow_model_specific_metadata:
        _validate_no_model_specific_fields(manifest, report, context="manifest")
    for row in manifest.get("measurements", []):
        report.checked_measurements += 1
        _validate_measurement(root, row, report, allow_model_specific_metadata=allow_model_specific_metadata)
    split_counts = manifest.get("splits", {})
    if not any(int(value) > 0 for value in split_counts.values()):
        report.warnings.append("manifest split counts are all zero")
    if write_report:
        report_path = root / "summaries" / "validation_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return report


def _validate_measurement(
    root: Path,
    manifest_row: Mapping[str, Any],
    report: ValidationReport,
    *,
    allow_model_specific_metadata: bool,
) -> None:
    metadata_path = root / str(manifest_row.get("metadata_file", ""))
    array_path = root / str(manifest_row.get("array_file", ""))
    if not metadata_path.exists():
        report.errors.append(f"missing measurement metadata: {metadata_path}")
        return
    if not array_path.exists():
        report.errors.append(f"missing measurement arrays: {array_path}")
        return
    metadata = read_yaml(metadata_path)
    if not allow_model_specific_metadata:
        _validate_no_model_specific_fields(metadata, report, context=str(metadata_path))
    try:
        arrays = np.load(array_path, allow_pickle=False)
    except Exception as exc:
        report.errors.append(f"cannot read {array_path}: {exc}")
        return
    with arrays:
        required = ["values", "sumw", "sumw2", "entries"]
        for key in required:
            if key not in arrays:
                report.errors.append(f"{array_path} missing required array {key!r}")
                return
        values = np.asarray(arrays["values"], dtype=np.float64)
        sumw = np.asarray(arrays["sumw"], dtype=np.float64)
        sumw2 = np.asarray(arrays["sumw2"], dtype=np.float64)
        entries = np.asarray(arrays["entries"])
        if not (values.shape == sumw.shape == sumw2.shape == entries.shape):
            report.errors.append(f"{array_path} histogram arrays have mismatched shapes")
        edge_keys = sorted(key for key in arrays.files if key.startswith("bin_edges_"))
        expected_shape = tuple(len(np.asarray(arrays[key])) - 1 for key in edge_keys) or (1,)
        if values.shape != expected_shape:
            report.errors.append(f"{array_path} values shape {values.shape} does not match bin edges {expected_shape}")
        for key in edge_keys:
            edges = np.asarray(arrays[key], dtype=np.float64)
            if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0.0):
                report.errors.append(f"{array_path} has nonmonotonic edges in {key}")
        if not np.isfinite(values).all():
            report.errors.append(f"{array_path} values contain non-finite entries")
        norm = metadata.get("normalization", {})
        if norm.get("kind") == "shape":
            total = float(values.sum())
            selected = int(metadata.get("bookkeeping", {}).get("selected_events", 0))
            valid = int(metadata.get("bookkeeping", {}).get("valid_events", 0))
            if selected > 0 and valid > 0 and not np.isclose(total, 1.0, atol=1e-8):
                report.errors.append(f"{array_path} shape histogram sums to {total}, not 1")
        if norm.get("kind") in {"absolute", "count"} and (values < 0.0).any():
            report.errors.append(f"{array_path} has negative {norm.get('kind')} values")
        if "covariance" in arrays:
            covariance = np.asarray(arrays["covariance"], dtype=np.float64)
            flat = int(values.size)
            if covariance.shape != (flat, flat):
                report.errors.append(f"{array_path} covariance shape {covariance.shape} does not match {flat} bins")
            if not np.allclose(covariance, covariance.T, atol=1e-12):
                report.errors.append(f"{array_path} covariance is not symmetric")


def _validate_no_model_specific_fields(payload: Any, report: ValidationReport, *, context: str) -> None:
    text = json.dumps(_without_path_provenance(payload), sort_keys=True, default=str).lower()
    for banned in BANNED_MODEL_STRINGS:
        if banned in text:
            report.errors.append(f"{context} contains model-specific token {banned!r}")


def _without_path_provenance(payload: Any) -> Any:
    if isinstance(payload, Mapping):
        return {
            key: _without_path_provenance(value)
            for key, value in payload.items()
            if str(key) not in PATH_PROVENANCE_KEYS
        }
    if isinstance(payload, list):
        return [_without_path_provenance(value) for value in payload]
    return payload


def write_validation_report(dataset_dir: str | Path) -> ValidationReport:
    report = validate_dataset(dataset_dir, write_report=False)
    write_yaml(Path(dataset_dir) / "summaries" / "validation_report.yaml", report.to_dict())
    return report
