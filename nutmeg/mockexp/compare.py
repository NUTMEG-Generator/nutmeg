from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from nutmeg.uq.chi2 import full_covariance_chi2, shape_chi2

from .histogramming import bin_volumes

UNCERTAINTY_MODES = ("total", "statistical", "none")
SUBPLOT_TITLE_WRAP_WIDTH = 34


@dataclass(frozen=True)
class MeasurementArtifact:
    measurement_id: str
    metadata_file: Path
    array_file: Path
    split: str
    metadata: dict[str, Any]
    arrays: dict[str, np.ndarray]

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self.arrays["values"], dtype=np.float64)

    @property
    def bin_edges(self) -> list[np.ndarray]:
        keys = sorted(key for key in self.arrays if key.startswith("bin_edges_"))
        return [np.asarray(self.arrays[key], dtype=np.float64) for key in keys]


@dataclass(frozen=True)
class CandidateDataset:
    root: Path
    label: str
    measurements: dict[str, MeasurementArtifact]
    summary: dict[str, Any]


def _set_compact_subplot_title(ax: Any, title: str) -> None:
    """Set a readable title on narrow multi-panel comparison axes."""
    wrapped = textwrap.fill(
        str(title),
        width=SUBPLOT_TITLE_WRAP_WIDTH,
        break_long_words=False,
        break_on_hyphens=False,
    )
    ax.set_title(wrapped, fontsize="small")


def _histogram_step_coordinates(
    edges: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return post-step coordinates spanning every histogram bin edge."""
    edges_array = np.asarray(edges, dtype=np.float64)
    values_array = np.asarray(values, dtype=np.float64)
    if edges_array.ndim != 1 or values_array.ndim != 1:
        raise ValueError("histogram step coordinates require 1D arrays")
    if edges_array.size != values_array.size + 1:
        raise ValueError("histogram bin edges must contain one more entry than values")
    if values_array.size == 0:
        return edges_array, values_array
    return edges_array, np.concatenate([values_array, values_array[-1:]])


def compare_datasets(
    reference_dir: str | Path,
    candidate_dir: str | Path,
    output_dir: str | Path,
    *,
    measurement_patterns: Sequence[str] | None = None,
    max_plots: int = 20,
    reference_label: str = "reference",
    candidate_label: str = "candidate",
    uncertainty_mode: str = "total",
    candidate_uncertainty_mode: str | None = None,
    reference_uncertainty_label: str | None = None,
) -> dict[str, Any]:
    uncertainty_mode = _validate_uncertainty_mode(uncertainty_mode)
    candidate_uncertainty_mode = _resolve_candidate_uncertainty_mode(
        candidate_uncertainty_mode,
        reference_mode=uncertainty_mode,
    )
    reference_root = Path(reference_dir)
    candidate_root = Path(candidate_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    plot_root = output_root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)
    covariance_plot_root = plot_root / "covariance"
    covariance_plot_root.mkdir(parents=True, exist_ok=True)

    reference = _load_measurements(reference_root)
    candidate = _load_measurements(candidate_root)
    ids = sorted(set(reference) & set(candidate))
    if measurement_patterns:
        ids = [measurement_id for measurement_id in ids if _matches_any(measurement_id, measurement_patterns)]
    rows: list[dict[str, Any]] = []
    plot_count = 0
    for measurement_id in ids:
        left = reference[measurement_id]
        right = candidate[measurement_id]
        row = compare_measurement(
            left,
            right,
            uncertainty_mode=uncertainty_mode,
            candidate_uncertainty_mode=candidate_uncertainty_mode,
        )
        if row["compatible"]:
            if plot_count < max_plots and row["ndim"] in {1, 2}:
                plot_path = plot_root / f"{measurement_id}.png"
                plot_measurement_pair(
                    left,
                    right,
                    plot_path,
                    reference_label=reference_label,
                    candidate_label=candidate_label,
                    uncertainty_mode=uncertainty_mode,
                    candidate_uncertainty_mode=candidate_uncertainty_mode,
                    reference_uncertainty_label=reference_uncertainty_label,
                )
                row["plot_file"] = str(plot_path.relative_to(output_root))
                if (
                    uncertainty_mode == "total"
                    and candidate_uncertainty_mode == "total"
                    and (
                        measurement_covariance(left) is not None
                        or measurement_covariance(right) is not None
                    )
                ):
                    covariance_plot_path = covariance_plot_root / f"{measurement_id}_covariance.png"
                    plot_covariance_pair(
                        left,
                        right,
                        covariance_plot_path,
                        reference_label=reference_label,
                        candidate_label=candidate_label,
                    )
                    row["covariance_plot_file"] = str(covariance_plot_path.relative_to(output_root))
                plot_count += 1
        rows.append(row)

    missing_reference = sorted(set(candidate) - set(reference))
    missing_candidate = sorted(set(reference) - set(candidate))
    summary = {
        "reference_dir": str(reference_root),
        "candidate_dir": str(candidate_root),
        "reference_label": reference_label,
        "candidate_label": candidate_label,
        "uncertainty_mode": uncertainty_mode,
        "reference_uncertainty_mode": uncertainty_mode,
        "candidate_uncertainty_mode": candidate_uncertainty_mode,
        "reference_uncertainty_label": reference_uncertainty_label,
        "reference_dataset": _dataset_summary(reference_root),
        "candidate_dataset": _dataset_summary(candidate_root),
        "measurement_patterns": list(measurement_patterns or []),
        "matched_measurements": len(ids),
        "plotted_measurements": plot_count,
        "covariance_plotted_measurements": sum(1 for row in rows if row.get("covariance_plot_file")),
        "missing_in_reference": missing_reference,
        "missing_in_candidate": missing_candidate,
        "rows": rows,
    }
    pdf_path = output_root / "master_plots.pdf"
    write_master_pdf(summary, output_root, pdf_path)
    summary["master_pdf"] = str(pdf_path.relative_to(output_root))
    _write_rows(output_root / "comparison_summary.jsonl", rows)
    _write_csv(output_root / "comparison_summary.csv", rows)
    (output_root / "comparison_summary.json").write_text(
        json.dumps(_plain(summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def compare_many_datasets(
    reference_dir: str | Path,
    candidates: Sequence[tuple[str | Path, str]],
    output_dir: str | Path,
    *,
    measurement_patterns: Sequence[str] | None = None,
    max_plots: int = 20,
    reference_label: str = "reference",
    uncertainty_mode: str = "total",
    candidate_uncertainty_mode: str | None = None,
    reference_uncertainty_label: str | None = None,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("at least one candidate dataset is required")
    uncertainty_mode = _validate_uncertainty_mode(uncertainty_mode)
    candidate_uncertainty_mode = _resolve_candidate_uncertainty_mode(
        candidate_uncertainty_mode,
        reference_mode=uncertainty_mode,
    )
    reference_root = Path(reference_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    plot_root = output_root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)

    reference = _load_measurements(reference_root)
    candidate_sets = [
        CandidateDataset(
            root=Path(path),
            label=str(label),
            measurements=_load_measurements(Path(path)),
            summary=_dataset_summary(Path(path)),
        )
        for path, label in candidates
    ]
    ids = set(reference)
    for candidate in candidate_sets:
        ids &= set(candidate.measurements)
    matched_ids = sorted(ids)
    if measurement_patterns:
        matched_ids = [measurement_id for measurement_id in matched_ids if _matches_any(measurement_id, measurement_patterns)]

    rows: list[dict[str, Any]] = []
    plot_rows: list[dict[str, Any]] = []
    plot_count = 0
    for measurement_id in matched_ids:
        left = reference[measurement_id]
        candidate_measurements = [candidate.measurements[measurement_id] for candidate in candidate_sets]
        candidate_rows: list[dict[str, Any]] = []
        for idx, (candidate, right) in enumerate(zip(candidate_sets, candidate_measurements, strict=True)):
            row = compare_measurement(
                left,
                right,
                uncertainty_mode=uncertainty_mode,
                candidate_uncertainty_mode=candidate_uncertainty_mode,
            )
            row["candidate_label"] = candidate.label
            row["candidate_index"] = idx
            row["candidate_dir"] = str(candidate.root)
            candidate_rows.append(row)
            rows.append(row)
        compatible_rows = [row for row in candidate_rows if row.get("compatible")]
        if (
            len(compatible_rows) == len(candidate_rows)
            and plot_count < max_plots
            and int(compatible_rows[0].get("ndim", -1)) in {1, 2}
        ):
            plot_path = plot_root / f"{measurement_id}.png"
            plot_measurement_many(
                left,
                candidate_measurements,
                plot_path,
                reference_label=reference_label,
                candidate_labels=[candidate.label for candidate in candidate_sets],
                uncertainty_mode=uncertainty_mode,
                candidate_uncertainty_mode=candidate_uncertainty_mode,
                reference_uncertainty_label=reference_uncertainty_label,
            )
            plot_row = _plot_row_from_candidate_rows(left, compatible_rows)
            plot_row["plot_file"] = str(plot_path.relative_to(output_root))
            plot_rows.append(plot_row)
            plot_count += 1

    missing = {
        candidate.label: {
            "missing_in_reference": sorted(set(candidate.measurements) - set(reference)),
            "missing_in_candidate": sorted(set(reference) - set(candidate.measurements)),
        }
        for candidate in candidate_sets
    }
    summary = {
        "reference_dir": str(reference_root),
        "candidate_dirs": [str(candidate.root) for candidate in candidate_sets],
        "reference_label": reference_label,
        "uncertainty_mode": uncertainty_mode,
        "reference_uncertainty_mode": uncertainty_mode,
        "candidate_uncertainty_mode": candidate_uncertainty_mode,
        "reference_uncertainty_label": reference_uncertainty_label,
        "candidate_labels": [candidate.label for candidate in candidate_sets],
        "candidate_label": ", ".join(candidate.label for candidate in candidate_sets),
        "reference_dataset": _dataset_summary(reference_root),
        "candidate_datasets": [candidate.summary for candidate in candidate_sets],
        "candidate_dataset": candidate_sets[0].summary,
        "measurement_patterns": list(measurement_patterns or []),
        "matched_measurements": len(matched_ids),
        "plotted_measurements": plot_count,
        "covariance_plotted_measurements": 0,
        "missing_by_candidate": missing,
        "missing_in_reference": sorted({item for candidate in missing.values() for item in candidate["missing_in_reference"]}),
        "missing_in_candidate": sorted({item for candidate in missing.values() for item in candidate["missing_in_candidate"]}),
        "rows": rows,
        "plot_rows": plot_rows,
    }
    pdf_path = output_root / "master_plots.pdf"
    write_master_pdf({**summary, "rows": plot_rows}, output_root, pdf_path)
    summary["master_pdf"] = str(pdf_path.relative_to(output_root))
    _write_rows(output_root / "comparison_summary.jsonl", rows)
    _write_csv(output_root / "comparison_summary.csv", rows)
    _write_csv(output_root / "plot_summary.csv", plot_rows)
    (output_root / "comparison_summary.json").write_text(
        json.dumps(_plain(summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary


def compare_measurement(
    reference: MeasurementArtifact,
    candidate: MeasurementArtifact,
    *,
    uncertainty_mode: str = "total",
    candidate_uncertainty_mode: str | None = None,
) -> dict[str, Any]:
    uncertainty_mode = _validate_uncertainty_mode(uncertainty_mode)
    candidate_uncertainty_mode = _resolve_candidate_uncertainty_mode(
        candidate_uncertainty_mode,
        reference_mode=uncertainty_mode,
    )
    values_ref = reference.values
    values_cand = candidate.values
    observable_names = [obs.get("name") for obs in reference.metadata.get("observables", [])]
    pn_proxy_alias = observable_names == ["pn_proxy"]
    row: dict[str, Any] = {
        "measurement_id": reference.measurement_id,
        "split": reference.split,
        "suite_id": reference.metadata.get("suite_id"),
        "signal": reference.metadata.get("support", {}).get("signal"),
        "normalization_kind": reference.metadata.get("normalization", {}).get("kind"),
        "reference_uncertainty_kind": reference.metadata.get("uncertainty", {}).get("kind"),
        "candidate_uncertainty_kind": candidate.metadata.get("uncertainty", {}).get("kind"),
        "reference_uncertainty_profile": reference.metadata.get("uncertainty", {}).get("profile"),
        "candidate_uncertainty_profile": candidate.metadata.get("uncertainty", {}).get("profile"),
        "uncertainty_mode": uncertainty_mode,
        "reference_uncertainty_mode": uncertainty_mode,
        "candidate_uncertainty_mode": candidate_uncertainty_mode,
        "observable_names": observable_names,
        # pn_proxy_tki is exactly delta_pt in the current v0 observable
        # contract. Keep the row for compatibility and holdout reporting, but
        # mark it as an alias so aggregate score builders do not count the same
        # physical discrepancy twice.
        "nonalias_for_descriptive_summary": not pn_proxy_alias,
        "metric_alias_of_observable": "delta_pt" if pn_proxy_alias else "",
        "ndim": int(values_ref.ndim),
        "compatible": True,
        "reason": "",
        "reference_sum": float(np.nansum(values_ref)),
        "candidate_sum": float(np.nansum(values_cand)),
    }
    if values_ref.shape != values_cand.shape:
        row["compatible"] = False
        row["reason"] = f"shape mismatch {values_ref.shape} != {values_cand.shape}"
        return row
    if len(reference.bin_edges) != len(candidate.bin_edges):
        row["compatible"] = False
        row["reason"] = "bin-edge dimension mismatch"
        return row
    for left, right in zip(reference.bin_edges, candidate.bin_edges, strict=True):
        if not np.array_equal(left, right):
            row["compatible"] = False
            row["reason"] = "bin edges differ"
            return row

    diff = values_cand - values_ref
    finite = np.isfinite(diff) & np.isfinite(values_ref) & np.isfinite(values_cand)
    if not bool(finite.any()):
        row["compatible"] = False
        row["reason"] = "no finite overlapping values"
        return row
    ref_unc = measurement_uncertainty(reference, mode=uncertainty_mode)
    cand_unc = measurement_uncertainty(
        candidate,
        mode=candidate_uncertainty_mode,
    )
    ref_flat = values_ref[finite].reshape(-1)
    diff_flat = diff[finite].reshape(-1)
    denom = float(np.sum(np.abs(ref_flat)))
    denom_l2 = float(np.linalg.norm(ref_flat))
    row.update(
        {
            "finite_bins": int(finite.sum()),
            "l1_abs": float(np.sum(np.abs(diff_flat))),
            "l1_relative_to_reference": float(np.sum(np.abs(diff_flat)) / denom) if denom > 0.0 else float("nan"),
            "l2_abs": float(np.linalg.norm(diff_flat)),
            "l2_relative_to_reference": float(np.linalg.norm(diff_flat) / denom_l2) if denom_l2 > 0.0 else float("nan"),
            "max_abs_diff": float(np.max(np.abs(diff_flat))),
            "mean_abs_diff": float(np.mean(np.abs(diff_flat))),
            "signed_sum_diff": float(np.nansum(diff)),
        }
    )
    if ref_unc is not None:
        row["reference_uncertainty_mean"] = float(np.nanmean(ref_unc))
    if cand_unc is not None:
        row["candidate_uncertainty_mean"] = float(np.nanmean(cand_unc))
    if ref_unc is not None or cand_unc is not None:
        combined = np.zeros_like(values_ref, dtype=np.float64)
        if ref_unc is not None:
            combined += np.square(ref_unc)
        if cand_unc is not None:
            combined += np.square(cand_unc)
        combined = np.sqrt(combined)
        chi_mask = finite & (combined > 0.0)
        if bool(chi_mask.any()):
            row["diag_chi2"] = float(np.sum(np.square(diff[chi_mask] / combined[chi_mask])))
            row["diag_chi2_ndof"] = int(chi_mask.sum())
    cov_ref = measurement_covariance(reference, mode=uncertainty_mode)
    cov_cand = measurement_covariance(
        candidate,
        mode=candidate_uncertainty_mode,
    )
    if cov_ref is not None or cov_cand is not None:
        n_flat = int(values_ref.size)
        combined_covariance = np.zeros((n_flat, n_flat), dtype=np.float64)
        if cov_ref is not None:
            combined_covariance += cov_ref
        if cov_cand is not None:
            combined_covariance += cov_cand
        flat_finite = np.flatnonzero(finite.reshape(-1))
        residual = diff.reshape(-1)[flat_finite]
        restricted = combined_covariance[np.ix_(flat_finite, flat_finite)]
        try:
            if row.get("normalization_kind") == "shape":
                result = shape_chi2(residual, restricted, values_ref.reshape(-1)[flat_finite])
            else:
                result = full_covariance_chi2(residual, restricted)
        except ValueError as exc:
            row["cov_chi2_error"] = str(exc)
            result = None
        if result is not None:
            row["cov_chi2"] = result.chi2
            row["cov_chi2_ndof"] = result.ndof
            row["cov_chi2_per_ndof"] = result.chi2_per_ndof
            row["cov_chi2_method"] = result.method
            row["cov_chi2_treatment"] = result.treatment
            row["cov_chi2_rank"] = result.rank
            row["cov_chi2_dropped_modes"] = result.dropped_modes
            row["cov_chi2_null_residual_fraction"] = result.null_residual_fraction
    return row


def _plot_row_from_candidate_rows(reference: MeasurementArtifact, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    compatible = [row for row in rows if row.get("compatible")]
    max_l1_row = _max_finite_row(compatible, "l1_relative_to_reference")
    max_chi2_row = _max_finite_row(compatible, "diag_chi2")
    max_l1 = float(max_l1_row["l1_relative_to_reference"]) if max_l1_row else None
    max_chi2 = float(max_chi2_row["diag_chi2"]) if max_chi2_row else None
    metric_by_candidate = {
        str(row.get("candidate_label")): {
            "l1_relative_to_reference": row.get("l1_relative_to_reference"),
            "l2_relative_to_reference": row.get("l2_relative_to_reference"),
            "max_abs_diff": row.get("max_abs_diff"),
            "diag_chi2": row.get("diag_chi2"),
            "diag_chi2_ndof": row.get("diag_chi2_ndof"),
            "cov_chi2": row.get("cov_chi2"),
            "cov_chi2_ndof": row.get("cov_chi2_ndof"),
        }
        for row in rows
    }
    return {
        "measurement_id": reference.measurement_id,
        "split": reference.split,
        "suite_id": reference.metadata.get("suite_id"),
        "signal": reference.metadata.get("support", {}).get("signal"),
        "normalization_kind": reference.metadata.get("normalization", {}).get("kind"),
        "uncertainty_mode": (
            str(rows[0].get("uncertainty_mode", "total")) if rows else "total"
        ),
        "reference_uncertainty_mode": (
            str(rows[0].get("reference_uncertainty_mode", "total"))
            if rows
            else "total"
        ),
        "candidate_uncertainty_mode": (
            str(rows[0].get("candidate_uncertainty_mode", "total"))
            if rows
            else "total"
        ),
        "reference_uncertainty_kind": reference.metadata.get("uncertainty", {}).get(
            "kind"
        ),
        "reference_uncertainty_profile": reference.metadata.get("uncertainty", {}).get(
            "profile"
        ),
        "reference_uncertainty_mean": (
            compatible[0].get("reference_uncertainty_mean") if compatible else None
        ),
        "candidate_uncertainty_mean": (
            max(
                (
                    float(row["candidate_uncertainty_mean"])
                    for row in compatible
                    if row.get("candidate_uncertainty_mean") is not None
                ),
                default=None,
            )
        ),
        "observable_names": [obs.get("name") for obs in reference.metadata.get("observables", [])],
        "ndim": int(reference.values.ndim),
        "compatible": bool(len(compatible) == len(rows)),
        "candidate_labels": [str(row.get("candidate_label")) for row in rows],
        "candidate_metrics": metric_by_candidate,
        "l1_relative_to_reference": max_l1,
        "max_l1_candidate_label": max_l1_row.get("candidate_label") if max_l1_row else None,
        "diag_chi2": max_chi2,
        "diag_chi2_ndof": max_chi2_row.get("diag_chi2_ndof") if max_chi2_row else None,
        "max_diag_chi2_candidate_label": max_chi2_row.get("candidate_label") if max_chi2_row else None,
    }


def _max_finite_row(rows: Sequence[Mapping[str, Any]], key: str) -> Mapping[str, Any]:
    best: Mapping[str, Any] = {}
    best_value = -np.inf
    for row in rows:
        try:
            value = float(row.get(key))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > best_value:
            best_value = value
            best = row
    return best


def _validate_uncertainty_mode(mode: str) -> str:
    normalized = str(mode or "total").strip().lower().replace("-", "_")
    aliases = {
        "stat": "statistical",
        "stat_only": "statistical",
        "statistical_only": "statistical",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in UNCERTAINTY_MODES:
        raise ValueError(
            f"unsupported uncertainty mode {mode!r}; expected one of "
            f"{', '.join(UNCERTAINTY_MODES)}"
        )
    return normalized


def _resolve_candidate_uncertainty_mode(
    mode: str | None,
    *,
    reference_mode: str,
) -> str:
    """Resolve a candidate-side mode while preserving legacy symmetric use."""
    if mode is None:
        return _validate_uncertainty_mode(reference_mode)
    return _validate_uncertainty_mode(mode)


def _default_uncertainty_label(label: str, mode: str) -> str:
    mode = _validate_uncertainty_mode(mode)
    if mode == "statistical":
        return f"{label} finite-event stat. 1 sigma"
    if mode == "total":
        return f"{label} total 1 sigma"
    return f"{label} uncertainty"


def _difference_reference_label(label: str) -> str:
    return "target" if "pseudo-target" in str(label).lower() else str(label)


def _compact_candidate_label(label: str) -> str:
    normalized = str(label).strip().lower()
    if "residual" in normalized:
        return "residual"
    if "plain" in normalized:
        return "plain"
    if "pristine" in normalized and "base" in normalized:
        return "pristine base"
    if "accepted" in normalized and "central" in normalized:
        return "accepted central"
    if "central" in normalized:
        return "central"
    if "base" in normalized:
        return "base"
    return str(label)


def measurement_uncertainty(
    measurement: MeasurementArtifact,
    *,
    mode: str = "total",
) -> np.ndarray | None:
    mode = _validate_uncertainty_mode(mode)
    if mode == "none":
        return None
    if mode == "statistical":
        return measurement_statistical_uncertainty(measurement)
    if "covariance" in measurement.arrays:
        covariance = np.asarray(measurement.arrays["covariance"], dtype=np.float64)
        if covariance.ndim == 2 and covariance.shape[0] == covariance.shape[1]:
            return np.sqrt(np.maximum(np.diag(covariance), 0.0)).reshape(measurement.values.shape)
    for key in ("stat_unc", "syst_unc"):
        if key in measurement.arrays:
            return np.asarray(measurement.arrays[key], dtype=np.float64)
    stat = statistical_uncertainty_from_raw(measurement)
    if stat is not None:
        return stat
    return None


def measurement_statistical_uncertainty(
    measurement: MeasurementArtifact,
) -> np.ndarray | None:
    """Return finite-event statistical uncertainty without systematic content."""

    if "stat_unc" in measurement.arrays:
        stat = np.asarray(measurement.arrays["stat_unc"], dtype=np.float64)
        if stat.shape == measurement.values.shape:
            return stat
    if "covariance_stat" in measurement.arrays:
        covariance = np.asarray(
            measurement.arrays["covariance_stat"],
            dtype=np.float64,
        )
        if (
            covariance.ndim == 2
            and covariance.shape[0] == covariance.shape[1]
            and covariance.shape[0] == measurement.values.size
        ):
            return np.sqrt(np.maximum(np.diag(covariance), 0.0)).reshape(
                measurement.values.shape
            )
    return statistical_uncertainty_from_raw(measurement)


def statistical_uncertainty_from_raw(measurement: MeasurementArtifact) -> np.ndarray | None:
    if "sumw2" not in measurement.arrays:
        return None
    values = measurement.values
    sumw2 = np.asarray(measurement.arrays["sumw2"], dtype=np.float64)
    if sumw2.shape != values.shape:
        return None
    normalization = measurement.metadata.get("normalization", {})
    kind = str(normalization.get("kind") or "")
    if kind == "shape":
        total = float(normalization.get("shape_sumw_total") or 0.0)
        if total <= 0.0 and "sumw" in measurement.arrays:
            total = float(np.asarray(measurement.arrays["sumw"], dtype=np.float64).sum())
        variance = sumw2 / (total * total) if total > 0.0 else np.zeros_like(sumw2, dtype=np.float64)
    elif kind == "count":
        if "entries" in measurement.arrays and np.asarray(measurement.arrays["entries"]).shape == values.shape:
            variance = np.asarray(measurement.arrays["entries"], dtype=np.float64)
        else:
            variance = np.asarray(values, dtype=np.float64)
    elif kind == "absolute":
        variance = sumw2.astype(np.float64, copy=True)
        if bool(normalization.get("bin_width_normalized")) and measurement.bin_edges:
            volumes = bin_volumes(measurement.bin_edges)
            if volumes.shape == variance.shape:
                variance = variance / np.square(volumes)
    else:
        return None
    return np.sqrt(np.maximum(variance, 0.0))


def measurement_covariance(
    measurement: MeasurementArtifact,
    *,
    mode: str = "total",
) -> np.ndarray | None:
    mode = _validate_uncertainty_mode(mode)
    if mode == "none":
        return None
    key = "covariance" if mode == "total" else "covariance_stat"
    if key in measurement.arrays:
        covariance = np.asarray(measurement.arrays[key], dtype=np.float64)
    elif mode == "statistical":
        statistical = measurement_statistical_uncertainty(measurement)
        if statistical is None:
            return None
        covariance = np.diag(np.square(np.asarray(statistical).reshape(-1)))
    else:
        return None
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        return None
    if covariance.shape[0] != measurement.values.size:
        return None
    return covariance


def measurement_correlation(measurement: MeasurementArtifact) -> np.ndarray | None:
    if "correlation" in measurement.arrays:
        correlation = np.asarray(measurement.arrays["correlation"], dtype=np.float64)
        covariance = measurement_covariance(measurement)
        if covariance is not None and correlation.shape == covariance.shape:
            return correlation
    covariance = measurement_covariance(measurement)
    if covariance is None:
        return None
    diagonal = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denom = np.outer(diagonal, diagonal)
    out = np.zeros_like(covariance, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = covariance[valid] / denom[valid]
    return out


def combined_uncertainty(
    reference_uncertainty: np.ndarray | None,
    candidate_uncertainty: np.ndarray | None,
    shape: tuple[int, ...],
) -> np.ndarray | None:
    if reference_uncertainty is None and candidate_uncertainty is None:
        return None
    combined = np.zeros(shape, dtype=np.float64)
    if reference_uncertainty is not None:
        combined += np.square(np.asarray(reference_uncertainty, dtype=np.float64).reshape(shape))
    if candidate_uncertainty is not None:
        combined += np.square(np.asarray(candidate_uncertainty, dtype=np.float64).reshape(shape))
    return np.sqrt(combined)


def plot_covariance_pair(
    reference: MeasurementArtifact,
    candidate: MeasurementArtifact,
    output_path: str | Path,
    *,
    reference_label: str,
    candidate_label: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cov_ref = measurement_covariance(reference)
    cov_cand = measurement_covariance(candidate)
    corr_ref = measurement_correlation(reference)
    corr_cand = measurement_correlation(candidate)
    if cov_ref is None and cov_cand is None:
        return
    shape = cov_ref.shape if cov_ref is not None else cov_cand.shape
    assert shape is not None
    cov_ref = np.zeros(shape, dtype=np.float64) if cov_ref is None else cov_ref
    cov_cand = np.zeros(shape, dtype=np.float64) if cov_cand is None else cov_cand
    corr_ref = np.zeros(shape, dtype=np.float64) if corr_ref is None else corr_ref
    corr_cand = np.zeros(shape, dtype=np.float64) if corr_cand is None else corr_cand
    cov_diff = cov_cand - cov_ref
    corr_diff = corr_cand - corr_ref

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False)
    cov_scale = _symmetric_limit(np.concatenate([cov_ref.reshape(-1), cov_cand.reshape(-1)]))
    cov_diff_scale = _symmetric_limit(cov_diff)
    matrices = [
        (cov_ref, f"{reference_label} covariance", "coolwarm", -cov_scale, cov_scale),
        (cov_cand, f"{candidate_label} covariance", "coolwarm", -cov_scale, cov_scale),
        (cov_diff, "candidate - reference covariance", "coolwarm", -cov_diff_scale, cov_diff_scale),
        (corr_ref, f"{reference_label} correlation", "coolwarm", -1.0, 1.0),
        (corr_cand, f"{candidate_label} correlation", "coolwarm", -1.0, 1.0),
        (corr_diff, "candidate - reference correlation", "coolwarm", -2.0, 2.0),
    ]
    for ax, (matrix, title, cmap, vmin, vmax) in zip(axes.reshape(-1), matrices, strict=True):
        im = ax.imshow(matrix, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("flattened bin index")
        ax.set_ylabel("flattened bin index")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{reference.measurement_id} covariance diagnostics")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_measurement_pair(
    reference: MeasurementArtifact,
    candidate: MeasurementArtifact,
    output_path: str | Path,
    *,
    reference_label: str,
    candidate_label: str,
    uncertainty_mode: str = "total",
    candidate_uncertainty_mode: str | None = None,
    reference_uncertainty_label: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    uncertainty_mode = _validate_uncertainty_mode(uncertainty_mode)
    candidate_uncertainty_mode = _resolve_candidate_uncertainty_mode(
        candidate_uncertainty_mode,
        reference_mode=uncertainty_mode,
    )
    values_ref = reference.values
    values_cand = candidate.values
    unc_ref = _reshape_optional(
        measurement_uncertainty(reference, mode=uncertainty_mode),
        values_ref.shape,
    )
    unc_cand = _reshape_optional(
        measurement_uncertainty(
            candidate,
            mode=candidate_uncertainty_mode,
        ),
        values_cand.shape,
    )
    combined_unc = combined_uncertainty(unc_ref, unc_cand, values_ref.shape)
    edges = reference.bin_edges
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = reference.measurement_id
    if values_ref.ndim == 1:
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(8.5, 7.5),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1.25, 1.25]},
        )
        diff = values_cand - values_ref
        pull = _safe_pull(diff, combined_unc)
        if edges:
            centers = 0.5 * (edges[0][1:] + edges[0][:-1])
            step_x, step_ref = _histogram_step_coordinates(edges[0], values_ref)
            _, step_cand = _histogram_step_coordinates(edges[0], values_cand)
            axes[0].step(step_x, step_ref, where="post", label=reference_label, color="tab:blue")
            axes[0].step(step_x, step_cand, where="post", label=candidate_label, color="tab:orange")
            if unc_ref is not None:
                axes[0].errorbar(
                    centers,
                    values_ref,
                    yerr=unc_ref,
                    fmt="o",
                    markersize=2.5,
                    capsize=2.0,
                    linewidth=0.8,
                    color="tab:blue",
                    label=reference_uncertainty_label
                    or _default_uncertainty_label(reference_label, uncertainty_mode),
                )
                if uncertainty_mode == "total":
                    _, lower_ref = _histogram_step_coordinates(
                        edges[0], values_ref - unc_ref
                    )
                    _, upper_ref = _histogram_step_coordinates(
                        edges[0], values_ref + unc_ref
                    )
                    axes[0].fill_between(
                        step_x,
                        lower_ref,
                        upper_ref,
                        step="post",
                        alpha=0.18,
                        color="tab:blue",
                    )
            if unc_cand is not None:
                axes[0].errorbar(
                    centers,
                    values_cand,
                    yerr=unc_cand,
                    fmt="o",
                    markersize=2.5,
                    capsize=2.0,
                    linewidth=0.8,
                    color="tab:orange",
                    label=_default_uncertainty_label(
                        candidate_label,
                        candidate_uncertainty_mode,
                    ),
                )
                if candidate_uncertainty_mode == "total":
                    _, lower_cand = _histogram_step_coordinates(
                        edges[0], values_cand - unc_cand
                    )
                    _, upper_cand = _histogram_step_coordinates(
                        edges[0], values_cand + unc_cand
                    )
                    axes[0].fill_between(
                        step_x,
                        lower_cand,
                        upper_cand,
                        step="post",
                        alpha=0.18,
                        color="tab:orange",
                    )
            _, step_diff = _histogram_step_coordinates(edges[0], diff)
            axes[1].step(
                step_x,
                step_diff,
                where="post",
                color="tab:red",
                label=(
                    f"{_compact_candidate_label(candidate_label)} - "
                    f"{_difference_reference_label(reference_label)}"
                ),
            )
            if combined_unc is not None:
                axes[1].errorbar(
                    centers,
                    diff,
                    yerr=combined_unc,
                    fmt="none",
                    capsize=2.0,
                    linewidth=0.8,
                    color="tab:red",
                    label="combined 1 sigma",
                )
                if (
                    uncertainty_mode == "total"
                    or candidate_uncertainty_mode == "total"
                ):
                    _, lower_combined = _histogram_step_coordinates(
                        edges[0], -combined_unc
                    )
                    _, upper_combined = _histogram_step_coordinates(
                        edges[0], combined_unc
                    )
                    axes[1].fill_between(
                        step_x,
                        lower_combined,
                        upper_combined,
                        step="post",
                        alpha=0.14,
                        color="tab:red",
                    )
            _, step_pull = _histogram_step_coordinates(edges[0], pull)
            axes[2].step(step_x, step_pull, where="post", color="tab:purple")
        else:
            centers = np.arange(values_ref.size, dtype=np.float64)
            width = 0.35
            yerr_ref = unc_ref.reshape(values_ref.shape) if unc_ref is not None else None
            yerr_cand = unc_cand.reshape(values_cand.shape) if unc_cand is not None else None
            axes[0].bar(
                centers - 0.5 * width,
                values_ref,
                width=width,
                yerr=yerr_ref,
                capsize=3 if yerr_ref is not None else 0,
                label=reference_label,
            )
            axes[0].bar(
                centers + 0.5 * width,
                values_cand,
                width=width,
                yerr=yerr_cand,
                capsize=3 if yerr_cand is not None else 0,
                label=candidate_label,
            )
            axes[1].bar(centers, diff, width=0.5, color="tab:red", label="difference")
            if combined_unc is not None:
                axes[1].errorbar(
                    centers,
                    diff,
                    yerr=combined_unc,
                    fmt="none",
                    capsize=3,
                    linewidth=0.8,
                    color="black",
                    label="combined 1 sigma",
                )
            axes[2].bar(centers, pull, width=0.5, color="tab:purple")
        axes[0].set_ylabel("value")
        axes[0].set_title(title)
        axes[0].legend(fontsize="small")
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_ylabel("diff")
        if combined_unc is not None:
            axes[1].legend(fontsize="small")
        axes[2].axhspan(-1.0, 1.0, color="0.90", zorder=-1)
        axes[2].axhline(0.0, color="black", linewidth=0.8)
        axes[2].axhline(1.0, color="0.35", linewidth=0.8, linestyle="--")
        axes[2].axhline(-1.0, color="0.35", linewidth=0.8, linestyle="--")
        if combined_unc is None:
            axes[2].text(0.5, 0.5, "pull unavailable: no uncertainty arrays", ha="center", va="center")
        else:
            _set_pull_limits(axes[2], pull)
        axes[2].set_ylabel("pull")
        if reference.metadata.get("observables"):
            xlabel = reference.metadata.get("observables", [{}])[0].get("name", "observable")
        else:
            xlabel = "single_bin"
        axes[2].set_xlabel(xlabel)
    elif values_ref.ndim == 2:
        mesh_kwargs = {"origin": "lower", "aspect": "auto"}
        extent = [edges[0][0], edges[0][-1], edges[1][0], edges[1][-1]]
        diff = values_cand - values_ref
        pull = _safe_pull(diff, combined_unc)
        if combined_unc is not None:
            fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False)
            im0 = axes[0, 0].imshow(values_ref.T, extent=extent, **mesh_kwargs)
            _set_compact_subplot_title(axes[0, 0], reference_label)
            fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)
            im1 = axes[0, 1].imshow(values_cand.T, extent=extent, **mesh_kwargs)
            _set_compact_subplot_title(axes[0, 1], candidate_label)
            fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)
            diff_scale = _symmetric_limit(diff)
            im2 = axes[0, 2].imshow(
                diff.T,
                extent=extent,
                vmin=-diff_scale,
                vmax=diff_scale,
                cmap="coolwarm",
                **mesh_kwargs,
            )
            _set_compact_subplot_title(
                axes[0, 2],
                f"{_compact_candidate_label(candidate_label)} - "
                f"{_difference_reference_label(reference_label)}",
            )
            fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)
            im3 = axes[1, 0].imshow(_zero_if_none(unc_ref, values_ref.shape).T, extent=extent, **mesh_kwargs)
            _set_compact_subplot_title(
                axes[1, 0],
                reference_uncertainty_label
                or _default_uncertainty_label(reference_label, uncertainty_mode),
            )
            fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)
            im4 = axes[1, 1].imshow(_zero_if_none(unc_cand, values_ref.shape).T, extent=extent, **mesh_kwargs)
            _set_compact_subplot_title(
                axes[1, 1],
                _default_uncertainty_label(candidate_label, uncertainty_mode)
                if candidate_uncertainty_mode == uncertainty_mode
                else _default_uncertainty_label(
                    candidate_label,
                    candidate_uncertainty_mode,
                ),
            )
            fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)
            pull_scale = max(1.0, _symmetric_limit(pull))
            im5 = axes[1, 2].imshow(
                pull.T,
                extent=extent,
                vmin=-pull_scale,
                vmax=pull_scale,
                cmap="coolwarm",
                **mesh_kwargs,
            )
            _set_compact_subplot_title(axes[1, 2], "pull")
            fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)
            axes_flat = list(axes.reshape(-1))
        else:
            fig, axes_1d = plt.subplots(1, 3, figsize=(12, 4))
            im0 = axes_1d[0].imshow(values_ref.T, extent=extent, **mesh_kwargs)
            _set_compact_subplot_title(axes_1d[0], reference_label)
            fig.colorbar(im0, ax=axes_1d[0], fraction=0.046)
            im1 = axes_1d[1].imshow(values_cand.T, extent=extent, **mesh_kwargs)
            _set_compact_subplot_title(axes_1d[1], candidate_label)
            fig.colorbar(im1, ax=axes_1d[1], fraction=0.046)
            diff_scale = _symmetric_limit(diff)
            im2 = axes_1d[2].imshow(
                diff.T,
                extent=extent,
                vmin=-diff_scale,
                vmax=diff_scale,
                cmap="coolwarm",
                **mesh_kwargs,
            )
            _set_compact_subplot_title(axes_1d[2], "candidate - reference")
            fig.colorbar(im2, ax=axes_1d[2], fraction=0.046)
            axes_flat = list(axes_1d)
        x_name = reference.metadata.get("observables", [{}, {}])[0].get("name", "x")
        y_name = reference.metadata.get("observables", [{}, {}])[1].get("name", "y")
        for ax in axes_flat:
            ax.set_xlabel(x_name)
            ax.set_ylabel(y_name)
        fig.suptitle(title)
    else:
        return
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_measurement_many(
    reference: MeasurementArtifact,
    candidates: Sequence[MeasurementArtifact],
    output_path: str | Path,
    *,
    reference_label: str,
    candidate_labels: Sequence[str],
    uncertainty_mode: str = "total",
    candidate_uncertainty_mode: str | None = None,
    reference_uncertainty_label: str | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(candidates) != len(candidate_labels):
        raise ValueError("candidate and label counts differ")
    uncertainty_mode = _validate_uncertainty_mode(uncertainty_mode)
    candidate_uncertainty_mode = _resolve_candidate_uncertainty_mode(
        candidate_uncertainty_mode,
        reference_mode=uncertainty_mode,
    )
    values_ref = reference.values
    values_cands = [candidate.values for candidate in candidates]
    edges = reference.bin_edges
    unc_ref = _reshape_optional(
        measurement_uncertainty(reference, mode=uncertainty_mode),
        values_ref.shape,
    )
    unc_cands = [
        _reshape_optional(
            measurement_uncertainty(
                candidate,
                mode=candidate_uncertainty_mode,
            ),
            candidate.values.shape,
        )
        for candidate in candidates
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = reference.measurement_id
    colors = plt.rcParams["axes.prop_cycle"].by_key().get(
        "color",
        ["tab:orange", "tab:green", "tab:red", "tab:purple"],
    )
    linestyles = ["--", "-.", ":", (0, (5, 2, 1, 2))]

    if values_ref.ndim == 1:
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(9.5, 8.0),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1.25, 1.25]},
        )
        if edges:
            centers = 0.5 * (edges[0][1:] + edges[0][:-1])
            step_x, step_ref = _histogram_step_coordinates(edges[0], values_ref)
            axes[0].step(step_x, step_ref, where="post", label=reference_label, color="black", linewidth=1.8)
            if unc_ref is not None:
                axes[0].errorbar(
                    centers,
                    values_ref,
                    yerr=unc_ref,
                    fmt="none",
                    capsize=2.0,
                    linewidth=0.8,
                    color="black",
                    label=reference_uncertainty_label
                    or _default_uncertainty_label(reference_label, uncertainty_mode),
                )
                if uncertainty_mode == "total":
                    _, lower_ref = _histogram_step_coordinates(
                        edges[0], values_ref - unc_ref
                    )
                    _, upper_ref = _histogram_step_coordinates(
                        edges[0], values_ref + unc_ref
                    )
                    axes[0].fill_between(
                        step_x,
                        lower_ref,
                        upper_ref,
                        step="post",
                        alpha=0.18,
                        color="0.35",
                        label=f"{reference_label} total 1 sigma",
                    )
            pulls: list[np.ndarray] = []
            for idx, (values_cand, unc_cand, label) in enumerate(zip(values_cands, unc_cands, candidate_labels, strict=True)):
                color = colors[idx % len(colors)]
                linestyle = linestyles[idx % len(linestyles)]
                _, step_cand = _histogram_step_coordinates(edges[0], values_cand)
                axes[0].step(
                    step_x,
                    step_cand,
                    where="post",
                    label=label,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.6,
                )
                if unc_cand is not None:
                    axes[0].errorbar(
                        centers,
                        values_cand,
                        yerr=unc_cand,
                        fmt="none",
                        capsize=2.0,
                        linewidth=0.8,
                        color=color,
                        alpha=0.95,
                    )
                diff = values_cand - values_ref
                combined_unc = combined_uncertainty(unc_ref, unc_cand, values_ref.shape)
                pull = _safe_pull(diff, combined_unc)
                pulls.append(pull)
                _, step_diff = _histogram_step_coordinates(edges[0], diff)
                axes[1].step(
                    step_x,
                    step_diff,
                    where="post",
                    label=(
                        f"{_compact_candidate_label(label)} - "
                        f"{_difference_reference_label(reference_label)}"
                    ),
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.3,
                )
                if combined_unc is not None:
                    axes[1].errorbar(
                        centers,
                        diff,
                        yerr=combined_unc,
                        fmt="none",
                        capsize=2.0,
                        linewidth=0.7,
                        color=color,
                        alpha=0.9,
                    )
                    if (
                        uncertainty_mode == "total"
                        or candidate_uncertainty_mode == "total"
                    ):
                        _, lower_combined = _histogram_step_coordinates(
                            edges[0], -combined_unc
                        )
                        _, upper_combined = _histogram_step_coordinates(
                            edges[0], combined_unc
                        )
                        axes[1].fill_between(
                            step_x,
                            lower_combined,
                            upper_combined,
                            step="post",
                            alpha=0.08,
                            color=color,
                        )
                _, step_pull = _histogram_step_coordinates(edges[0], pull)
                axes[2].step(
                    step_x,
                    step_pull,
                    where="post",
                    label=label,
                    color=color,
                    linestyle=linestyle,
                    linewidth=1.3,
                )
        else:
            centers = np.arange(values_ref.size, dtype=np.float64)
            width = min(0.8 / (len(candidates) + 1), 0.25)
            axes[0].bar(
                centers - width * len(candidates) / 2.0,
                values_ref,
                width=width,
                yerr=unc_ref,
                capsize=3 if unc_ref is not None else 0,
                label=reference_label,
                color="black",
            )
            pulls = []
            for idx, (values_cand, unc_cand, label) in enumerate(zip(values_cands, unc_cands, candidate_labels, strict=True)):
                color = colors[idx % len(colors)]
                offset = centers + width * (idx + 1 - len(candidates) / 2.0)
                axes[0].bar(
                    offset,
                    values_cand,
                    width=width,
                    yerr=unc_cand,
                    capsize=3 if unc_cand is not None else 0,
                    label=label,
                    color=color,
                )
                diff = values_cand - values_ref
                combined_unc = combined_uncertainty(unc_ref, unc_cand, values_ref.shape)
                pull = _safe_pull(diff, combined_unc)
                pulls.append(pull)
                axes[1].bar(
                    offset,
                    diff,
                    width=width,
                    yerr=combined_unc,
                    capsize=3 if combined_unc is not None else 0,
                    label=(
                        f"{_compact_candidate_label(label)} - "
                        f"{_difference_reference_label(reference_label)}"
                    ),
                    color=color,
                )
                axes[2].bar(offset, pull, width=width, label=label, color=color)
        axes[0].set_ylabel("value")
        axes[0].set_title(title)
        axes[0].legend(fontsize="x-small", ncols=min(2, len(candidates) + 1))
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_ylabel("diff")
        axes[1].legend(fontsize="x-small", ncols=min(2, len(candidates)))
        axes[2].axhspan(-1.0, 1.0, color="0.90", zorder=-1)
        axes[2].axhline(0.0, color="black", linewidth=0.8)
        axes[2].axhline(1.0, color="0.35", linewidth=0.8, linestyle="--")
        axes[2].axhline(-1.0, color="0.35", linewidth=0.8, linestyle="--")
        pull_concat = np.concatenate([pull.reshape(-1) for pull in pulls]) if pulls else np.asarray([], dtype=np.float64)
        if pull_concat.size == 0 or not np.isfinite(pull_concat).any():
            axes[2].text(0.5, 0.5, "pull unavailable: no uncertainty arrays", ha="center", va="center")
            axes[2].set_ylim(-1.5, 1.5)
        else:
            _set_pull_limits(axes[2], pull_concat)
        axes[2].set_ylabel("pull")
        axes[2].legend(fontsize="x-small", ncols=min(2, len(candidates)))
        if reference.metadata.get("observables"):
            xlabel = reference.metadata.get("observables", [{}])[0].get("name", "observable")
        else:
            xlabel = "single_bin"
        axes[2].set_xlabel(xlabel)
    elif values_ref.ndim == 2:
        ncols = 1 + len(candidates)
        fig, axes = plt.subplots(2, ncols, figsize=(4.2 * ncols, 7.4), squeeze=False)
        mesh_kwargs: dict[str, Any] = {"origin": "lower", "aspect": "auto"}
        if len(edges) >= 2:
            mesh_kwargs["extent"] = [edges[0][0], edges[0][-1], edges[1][0], edges[1][-1]]
        all_values = np.concatenate([values_ref.reshape(-1), *(values.reshape(-1) for values in values_cands)])
        finite_values = all_values[np.isfinite(all_values)]
        vmin = float(np.nanmin(finite_values)) if finite_values.size else None
        vmax = float(np.nanmax(finite_values)) if finite_values.size else None
        im = axes[0, 0].imshow(values_ref.T, vmin=vmin, vmax=vmax, **mesh_kwargs)
        _set_compact_subplot_title(axes[0, 0], reference_label)
        fig.colorbar(im, ax=axes[0, 0], fraction=0.046)
        diffs = [values - values_ref for values in values_cands]
        diff_scale = _symmetric_limit(np.concatenate([diff.reshape(-1) for diff in diffs])) if diffs else 1.0
        for idx, (values_cand, diff, label) in enumerate(zip(values_cands, diffs, candidate_labels, strict=True), start=1):
            im_value = axes[0, idx].imshow(values_cand.T, vmin=vmin, vmax=vmax, **mesh_kwargs)
            _set_compact_subplot_title(axes[0, idx], label)
            fig.colorbar(im_value, ax=axes[0, idx], fraction=0.046)
            im_diff = axes[1, idx].imshow(diff.T, vmin=-diff_scale, vmax=diff_scale, cmap="coolwarm", **mesh_kwargs)
            _set_compact_subplot_title(
                axes[1, idx],
                f"{_compact_candidate_label(label)} - "
                f"{_difference_reference_label(reference_label)}",
            )
            fig.colorbar(im_diff, ax=axes[1, idx], fraction=0.046)
        if unc_ref is not None:
            im_unc = axes[1, 0].imshow(unc_ref.T, **mesh_kwargs)
            _set_compact_subplot_title(
                axes[1, 0],
                reference_uncertainty_label
                or _default_uncertainty_label(reference_label, uncertainty_mode),
            )
            fig.colorbar(im_unc, ax=axes[1, 0], fraction=0.046)
        else:
            axes[1, 0].axis("off")
        x_name = reference.metadata.get("observables", [{}, {}])[0].get("name", "x")
        y_name = reference.metadata.get("observables", [{}, {}])[1].get("name", "y")
        for ax in axes.reshape(-1):
            if ax.axison:
                ax.set_xlabel(x_name)
                ax.set_ylabel(y_name)
        fig.suptitle(title)
    else:
        return
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_master_pdf(summary: Mapping[str, Any], output_root: str | Path, output_path: str | Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    root = Path(output_root)
    pdf_path = Path(output_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(summary.get("rows", []))
    plotted_rows = [row for row in rows if row.get("plot_file")]
    covariance_rows = [row for row in plotted_rows if row.get("covariance_plot_file")]
    index_pages = _chunked(plotted_rows, 9) or [[]]
    central_start = 1 + len(index_pages) + 1
    central_page_by_id = {
        str(row.get("measurement_id")): central_start + idx for idx, row in enumerate(plotted_rows)
    }
    covariance_start = central_start + len(plotted_rows)
    covariance_page_by_id = {
        str(row.get("measurement_id")): covariance_start + idx for idx, row in enumerate(covariance_rows)
    }
    total_pages = 1 + len(index_pages) + len(plotted_rows) + len(covariance_rows)

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11.0, 8.5))
        _draw_master_summary_page(fig, summary)
        pdf.savefig(fig)
        plt.close(fig)

        page_number = 2
        for chunk_index, page_rows in enumerate(index_pages, start=1):
            fig = plt.figure(figsize=(11.0, 8.5))
            _draw_plot_index_page(
                fig,
                page_rows,
                central_page_by_id=central_page_by_id,
                covariance_page_by_id=covariance_page_by_id,
                page_number=page_number,
                total_pages=total_pages,
                chunk_index=chunk_index,
                chunk_count=len(index_pages),
            )
            pdf.savefig(fig)
            plt.close(fig)
            page_number += 1

        for row in plotted_rows:
            plot_path = root / str(row["plot_file"])
            if not plot_path.exists():
                continue
            fig = plt.figure(figsize=(11.0, 8.5))
            _draw_plot_page(
                fig,
                plot_path,
                row,
                page_number=page_number,
                total_pages=total_pages,
                page_title=str(row.get("measurement_id", plot_path.stem)),
            )
            pdf.savefig(fig)
            plt.close(fig)
            page_number += 1

        for row in covariance_rows:
            plot_path = root / str(row["covariance_plot_file"])
            if not plot_path.exists():
                continue
            fig = plt.figure(figsize=(11.0, 8.5))
            _draw_plot_page(
                fig,
                plot_path,
                row,
                page_number=page_number,
                total_pages=total_pages,
                page_title=f"{row.get('measurement_id', plot_path.stem)} covariance",
                metric_prefix="covariance diagnostics",
            )
            pdf.savefig(fig)
            plt.close(fig)
            page_number += 1


def _draw_master_summary_page(fig: Any, summary: Mapping[str, Any]) -> None:
    fig.patch.set_facecolor("white")
    fig.text(0.05, 0.94, "Mock Experiment Comparison", fontsize=22, weight="bold", ha="left", va="top")
    subtitle = textwrap.fill(
        f"{summary.get('reference_label')} vs {summary.get('candidate_label')}",
        width=105,
    )
    fig.text(
        0.05,
        0.895,
        subtitle,
        fontsize=11.5,
        color="0.25",
        ha="left",
        va="top",
        linespacing=1.1,
    )
    fig.text(0.95, 0.95, "master_plots.pdf", fontsize=9, color="0.35", ha="right", va="top")

    y = 0.82
    left_lines = _dataset_lines(
        str(summary.get("reference_label", "reference")),
        summary.get("reference_dataset", {}),
        summary.get("reference_dir"),
    )
    right_lines = _dataset_lines(
        str(summary.get("candidate_label", "candidate")),
        summary.get("candidate_dataset", {}),
        summary.get("candidate_dir"),
    )
    _draw_text_box(fig, 0.05, y, 0.43, "Reference Dataset", left_lines)
    _draw_text_box(fig, 0.53, y, 0.42, "Candidate Dataset", right_lines)

    overview_lines = [
        f"Matched measurements: {summary.get('matched_measurements', 0)}",
        f"Plotted measurements: {summary.get('plotted_measurements', 0)}",
        f"Covariance plots: {summary.get('covariance_plotted_measurements', 0)}",
        f"Missing in reference: {len(summary.get('missing_in_reference', []))}",
        f"Missing in candidate: {len(summary.get('missing_in_candidate', []))}",
        f"Measurement filters: {', '.join(summary.get('measurement_patterns') or ['<none>'])}",
    ]
    _draw_text_box(fig, 0.05, 0.54, 0.90, "Comparison Overview", overview_lines)

    rows = [row for row in summary.get("rows", []) if row.get("compatible")]
    top_rows = sorted(
        rows,
        key=lambda row: (
            -float(row.get("l1_relative_to_reference") or 0.0),
            str(row.get("measurement_id", "")),
        ),
    )[:6]
    uncertainty_mode = _validate_uncertainty_mode(
        str(summary.get("uncertainty_mode") or "total")
    )
    candidate_uncertainty_mode = _resolve_candidate_uncertainty_mode(
        summary.get("candidate_uncertainty_mode"),
        reference_mode=uncertainty_mode,
    )
    chi2_label = (
        "stat-only diag chi2/ndof"
        if uncertainty_mode == "statistical"
        else "diag chi2/ndof"
    )
    sigma_label = (
        "mean stat sigma ref/cand"
        if uncertainty_mode == "statistical"
        else "mean sigma ref/cand"
    )
    table_lines = [
        f"measurement_id | max L1/ref(candidate) | max {chi2_label}(candidate) | {sigma_label}",
        "-" * 84,
    ]
    for row in top_rows:
        chi2 = row.get("diag_chi2")
        ndof = row.get("diag_chi2_ndof")
        chi = f"{_format_number(chi2)}/{ndof}" if chi2 is not None and ndof is not None else "n/a"
        if row.get("max_diag_chi2_candidate_label"):
            chi = f"{chi} ({row.get('max_diag_chi2_candidate_label')})"
        l1 = _format_number(row.get("l1_relative_to_reference"))
        if row.get("max_l1_candidate_label"):
            l1 = f"{l1} ({row.get('max_l1_candidate_label')})"
        sigma = f"{_format_number(row.get('reference_uncertainty_mean'))}/{_format_number(row.get('candidate_uncertainty_mean'))}"
        table_lines.append(f"{row.get('measurement_id')} | {l1} | {chi} | {sigma}")
    _draw_text_box(
        fig,
        0.05,
        0.39,
        0.90,
        "Largest Shape Differences",
        table_lines,
        monospace=True,
        body_fontsize=7.4,
        body_linespacing=1.08,
    )

    uncertainty_lines = _uncertainty_lines(
        rows,
        uncertainty_mode=uncertainty_mode,
        candidate_uncertainty_mode=candidate_uncertainty_mode,
        reference_uncertainty_label=summary.get("reference_uncertainty_label"),
    )
    _draw_text_box(
        fig,
        0.05,
        0.235,
        0.90,
        "Uncertainty Content",
        uncertainty_lines,
        body_fontsize=7.8,
        body_linespacing=1.08,
        wrap_width=115,
    )
    fig.text(0.5, 0.035, "Page 1", fontsize=9, color="0.35", ha="center", va="center")


def _draw_plot_index_page(
    fig: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    central_page_by_id: Mapping[str, int],
    covariance_page_by_id: Mapping[str, int],
    page_number: int,
    total_pages: int,
    chunk_index: int,
    chunk_count: int,
) -> None:
    fig.patch.set_facecolor("white")
    title = "Generated Plot Index"
    if chunk_count > 1:
        title = f"{title} ({chunk_index}/{chunk_count})"
    fig.text(0.05, 0.94, title, fontsize=20, weight="bold", ha="left", va="top")
    fig.text(
        0.05,
        0.90,
        "Each row lists central-value and covariance page numbers plus the suite-level measurement context.",
        fontsize=9,
        color="0.30",
        ha="left",
        va="top",
    )
    if not rows:
        fig.text(0.05, 0.82, "No plots were generated.", fontsize=10, ha="left", va="top")
    else:
        y = 0.84
        for row in rows:
            measurement_id = str(row.get("measurement_id", ""))
            central_page = central_page_by_id.get(measurement_id)
            covariance_page = covariance_page_by_id.get(measurement_id)
            observables = ", ".join(str(obs) for obs in row.get("observable_names", []) if obs)
            first_line = (
                f"central p{central_page or '-'}"
                f" | cov p{covariance_page or '-'}"
                f" | suite={row.get('suite_id', '<unknown>')}"
                f" | split={row.get('split', '<unknown>')}"
                f" | signal={row.get('signal', '<unknown>')}"
                f" | norm={row.get('normalization_kind', '<unknown>')}"
            )
            fig.text(0.05, y, first_line, fontsize=8.4, family="monospace", ha="left", va="top")
            fig.text(
                0.075,
                y - 0.025,
                f"{measurement_id} | observables={observables or '<single-bin>'}",
                fontsize=8.2,
                family="monospace",
                color="0.20",
                ha="left",
                va="top",
            )
            y -= 0.078
    fig.text(0.5, 0.028, f"Page {page_number} of {total_pages}", fontsize=9, color="0.35", ha="center", va="center")


def _draw_plot_page(
    fig: Any,
    plot_path: Path,
    row: Mapping[str, Any],
    *,
    page_number: int,
    total_pages: int,
    page_title: str | None = None,
    metric_prefix: str | None = None,
) -> None:
    import matplotlib.image as mpimg

    fig.patch.set_facecolor("white")
    title = str(page_title or row.get("measurement_id", plot_path.stem))
    metric_text = _plot_page_metric_text(row)
    if metric_prefix:
        metric_text = f"{metric_prefix}  {metric_text}"
    subtitle = _plot_page_subtitle(row, metric_text)
    fig.text(0.04, 0.965, title, fontsize=14, weight="bold", ha="left", va="top")
    split_label, split_color = _plot_page_split_label(row)
    fig.text(0.96, 0.965, split_label, fontsize=14, weight="bold", color=split_color, ha="right", va="top")
    fig.text(
        0.04,
        0.935,
        subtitle,
        fontsize=8.4,
        color="0.30",
        ha="left",
        va="top",
        linespacing=1.15,
    )
    image = mpimg.imread(plot_path)
    ax = fig.add_axes([0.035, 0.065, 0.93, 0.815])
    ax.imshow(image)
    ax.axis("off")
    fig.text(0.5, 0.028, f"Page {page_number} of {total_pages}", fontsize=9, color="0.35", ha="center", va="center")


def _plot_page_subtitle(row: Mapping[str, Any], metric_text: str) -> str:
    context = (
        f"suite={row.get('suite_id')}  split={row.get('split')}  "
        f"signal={row.get('signal')}  norm={row.get('normalization_kind')}"
    )
    return f"{context}\n{metric_text}"


def _plot_page_metric_text(row: Mapping[str, Any]) -> str:
    l1 = _format_number(row.get("l1_relative_to_reference"))
    chi = f"{_format_number(row.get('diag_chi2'))}/{row.get('diag_chi2_ndof', 'n/a')}"
    uncertainty_mode = _validate_uncertainty_mode(
        str(row.get("uncertainty_mode") or "total")
    )
    chi_metric_label = (
        "stat-only diag chi2/ndof"
        if uncertainty_mode == "statistical"
        else "diag chi2/ndof"
    )
    if row.get("candidate_metrics"):
        l1_label = row.get("max_l1_candidate_label")
        chi_candidate_label = row.get("max_diag_chi2_candidate_label")
        if l1_label:
            l1 = f"{l1} ({_compact_candidate_label(str(l1_label))})"
        if chi_candidate_label:
            chi = f"{chi} ({_compact_candidate_label(str(chi_candidate_label))})"
        return f"max L1/ref={l1}  max {chi_metric_label}={chi}"
    return f"L1/ref={l1}  {chi_metric_label}={chi}"


def _plot_page_split_label(row: Mapping[str, Any]) -> tuple[str, str]:
    split = str(row.get("split") or "unknown").strip().lower()
    colors = {
        "train": "tab:blue",
        "validation": "tab:orange",
        "holdout": "tab:red",
    }
    return split.upper(), colors.get(split, "0.35")


def _draw_text_box(
    fig: Any,
    x: float,
    y_top: float,
    width: float,
    title: str,
    lines: Sequence[str],
    *,
    monospace: bool = False,
    body_fontsize: float | None = None,
    body_linespacing: float = 1.28,
    wrap_width: int | None = None,
) -> None:
    fig.text(x, y_top, title, fontsize=11, weight="bold", ha="left", va="top")
    wrapped: list[str] = []
    resolved_wrap_width = (
        max(32, int(width * 105)) if wrap_width is None else max(32, int(wrap_width))
    )
    for line in lines:
        if monospace or len(line) <= resolved_wrap_width:
            wrapped.append(line)
        else:
            wrapped.extend(
                textwrap.wrap(
                    line,
                    width=resolved_wrap_width,
                    subsequent_indent="  ",
                )
            )
    body = "\n".join(wrapped)
    fig.text(
        x,
        y_top - 0.03,
        body,
        fontsize=(8.4 if monospace else 9.0) if body_fontsize is None else body_fontsize,
        family="monospace" if monospace else "sans-serif",
        color="0.15",
        ha="left",
        va="top",
        linespacing=body_linespacing,
    )


def _dataset_lines(label: str, dataset: Any, path: Any) -> list[str]:
    if not isinstance(dataset, Mapping):
        dataset = {}
    lines = [
        f"Label: {label}",
        f"Path: {path}",
        f"Dataset id: {dataset.get('dataset_id', '<unknown>')}",
        f"Format/version: {dataset.get('format', '<unknown>')} / {dataset.get('dataset_version', '<unknown>')}",
        f"Suites: {', '.join(dataset.get('suites') or ['<unknown>'])}",
    ]
    samples = dataset.get("truth_samples") or []
    for idx, sample in enumerate(samples[:2], start=1):
        if not isinstance(sample, Mapping):
            continue
        contract = sample.get("h5_contract") if isinstance(sample.get("h5_contract"), Mapping) else {}
        contract_name = contract.get("name") or contract.get("status") or "<unknown>"
        sample_bits = [
            str(sample.get("sample_id", f"sample_{idx}")),
            str(sample.get("generator", "") or ""),
            str(sample.get("generator_tune", "") or ""),
            f"h5={contract_name}",
        ]
        lines.append("Truth sample: " + " | ".join(bit for bit in sample_bits if bit))
    if len(samples) > 2:
        lines.append(f"Truth samples omitted: {len(samples) - 2}")
    return lines


def _uncertainty_lines(
    rows: Sequence[Mapping[str, Any]],
    *,
    uncertainty_mode: str = "total",
    candidate_uncertainty_mode: str | None = None,
    reference_uncertainty_label: Any = None,
) -> list[str]:
    if not rows:
        return ["No compatible measurements were compared."]
    ref_kinds = sorted({str(row.get("reference_uncertainty_kind")) for row in rows if row.get("reference_uncertainty_kind")})
    cand_kinds = sorted({str(row.get("candidate_uncertainty_kind")) for row in rows if row.get("candidate_uncertainty_kind")})
    ref_profiles = sorted({str(row.get("reference_uncertainty_profile")) for row in rows if row.get("reference_uncertainty_profile")})
    cand_profiles = sorted({str(row.get("candidate_uncertainty_profile")) for row in rows if row.get("candidate_uncertainty_profile")})
    ref_unc = [float(row["reference_uncertainty_mean"]) for row in rows if row.get("reference_uncertainty_mean") is not None]
    cand_unc = [float(row["candidate_uncertainty_mean"]) for row in rows if row.get("candidate_uncertainty_mean") is not None]
    uncertainty_mode = _validate_uncertainty_mode(uncertainty_mode)
    candidate_uncertainty_mode = _resolve_candidate_uncertainty_mode(
        candidate_uncertainty_mode,
        reference_mode=uncertainty_mode,
    )
    lines = [
        (
            "Displayed/metric uncertainty modes: "
            f"reference={uncertainty_mode}; "
            f"candidate={candidate_uncertainty_mode}"
        ),
        f"Uncertainty kinds: ref={', '.join(ref_kinds or ['<none>'])}; cand={', '.join(cand_kinds or ['<none>'])}",
    ]
    if reference_uncertainty_label:
        lines.append(f"Reference error bars: {reference_uncertainty_label}")
    if ref_profiles or cand_profiles:
        lines.append(f"Profiles: ref={', '.join(ref_profiles or ['<none>'])}; cand={', '.join(cand_profiles or ['<none>'])}")
    if ref_unc or cand_unc:
        ref_range = f"{_format_number(min(ref_unc))} to {_format_number(max(ref_unc))}" if ref_unc else "n/a"
        cand_range = f"{_format_number(min(cand_unc))} to {_format_number(max(cand_unc))}" if cand_unc else "n/a"
        lines.append(f"Mean diagonal sigma ranges: ref={ref_range}; cand={cand_range}")
    if (
        uncertainty_mode == "statistical"
        and candidate_uncertainty_mode == "none"
    ):
        lines.append(
            "Reference error bars, pulls, and diagonal chi2 values use only "
            "the reference finite-event statistical uncertainty. Candidate "
            "uncertainty is deliberately absent; no systematic/total "
            "covariance band is drawn."
        )
        lines.append(
            "Candidate finite-generation Monte Carlo uncertainty is deliberately "
            "not included. These target-sigma pulls and chi2 diagnostics are not "
            "formal two-sample goodness-of-fit tests or p-values."
        )
        lines.append(
            "For normalized shape histograms, diagonal pulls use the "
            "unprojected per-bin variance; covariance chi2 applies the "
            "shape-sum projection."
        )
    elif uncertainty_mode == "statistical":
        lines.append(
            "Error bars, pulls, and diagonal chi2 values use finite-event "
            "statistical uncertainty only; no systematic/total covariance band is drawn."
        )
    elif uncertainty_mode == "none":
        lines.append("No uncertainty bars, pulls, covariance bands, or chi2 metrics are used.")
    else:
        lines.append(
            "Pulls and chi2 values use the diagonal of the available total "
            "covariance when present."
        )
    return lines


def _format_number(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "nan"
    abs_number = abs(number)
    if abs_number == 0.0:
        return "0"
    if abs_number < 1e-3 or abs_number >= 1e4:
        return f"{number:.3e}"
    return f"{number:.3g}"


def _chunked(rows: Sequence[Mapping[str, Any]], size: int) -> list[list[Mapping[str, Any]]]:
    return [list(rows[start : start + size]) for start in range(0, len(rows), size)]


def _dataset_summary(root: Path) -> dict[str, Any]:
    manifest_path = root / "manifest.yaml"
    if not manifest_path.exists():
        return {}
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    keys = [
        "format",
        "dataset_id",
        "dataset_version",
        "created_at",
        "truth_samples",
        "suites",
        "splits",
        "warnings",
    ]
    return {key: manifest.get(key) for key in keys if key in manifest}


def _reshape_optional(array: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray | None:
    if array is None:
        return None
    return np.asarray(array, dtype=np.float64).reshape(shape)


def _zero_if_none(array: np.ndarray | None, shape: tuple[int, ...]) -> np.ndarray:
    if array is None:
        return np.zeros(shape, dtype=np.float64)
    return np.asarray(array, dtype=np.float64).reshape(shape)


def _safe_pull(diff: np.ndarray, uncertainty: np.ndarray | None) -> np.ndarray:
    if uncertainty is None:
        return np.full(diff.shape, np.nan, dtype=np.float64)
    pull = np.full(diff.shape, np.nan, dtype=np.float64)
    np.divide(diff, uncertainty, out=pull, where=uncertainty > 0.0)
    return pull


def _symmetric_limit(values: np.ndarray) -> float:
    finite = np.asarray(values)[np.isfinite(values)]
    if finite.size == 0:
        return 1.0
    scale = float(np.max(np.abs(finite)))
    return scale if scale > 0.0 else 1.0


def _set_pull_limits(ax: Any, pull: np.ndarray) -> None:
    finite = np.asarray(pull)[np.isfinite(pull)]
    if finite.size == 0:
        ax.set_ylim(-1.5, 1.5)
        return
    scale = max(1.5, float(np.max(np.abs(finite))) * 1.10)
    ax.set_ylim(-scale, scale)


def _load_measurements(root: Path) -> dict[str, MeasurementArtifact]:
    manifest_path = root / "manifest.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    out: dict[str, MeasurementArtifact] = {}
    for row in manifest.get("measurements", []):
        measurement_id = str(row["measurement_id"])
        metadata_file = root / str(row["metadata_file"])
        array_file = root / str(row["array_file"])
        metadata = yaml.safe_load(metadata_file.read_text(encoding="utf-8")) or {}
        with np.load(array_file, allow_pickle=False) as handle:
            arrays = {key: np.asarray(handle[key]) for key in handle.files}
        out[measurement_id] = MeasurementArtifact(
            measurement_id=measurement_id,
            metadata_file=metadata_file,
            array_file=array_file,
            split=str(row.get("split") or metadata.get("split") or ""),
            metadata=dict(metadata),
            arrays=arrays,
        )
    return out


def _matches_any(value: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(value, pattern) for pattern in patterns)


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_plain(row), sort_keys=True) + "\n")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    keys = sorted(set().union(*(row.keys() for row in rows))) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in keys})


def _csv_value(value: Any) -> Any:
    value = _plain(value)
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare mock experimental histogram datasets.")
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path, nargs="?", help="Candidate dataset directory for pairwise comparison.")
    parser.add_argument(
        "--candidate",
        action="append",
        default=None,
        help="Multi-candidate item as LABEL=DIR or DIR::LABEL; may be repeated.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output comparison directory")
    parser.add_argument("--measurement", action="append", help="Measurement id or glob pattern; may be repeated")
    parser.add_argument("--max-plots", type=int, default=20)
    parser.add_argument("--reference-label", default="reference")
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument(
        "--uncertainty-mode",
        choices=UNCERTAINTY_MODES,
        default="total",
        help=(
            "Uncertainty content used for error bars, pulls, and diagonal chi2. "
            "'statistical' suppresses all systematic/total covariance bands."
        ),
    )
    parser.add_argument(
        "--candidate-uncertainty-mode",
        choices=UNCERTAINTY_MODES,
        default=None,
        help=(
            "Optional candidate-side uncertainty content. Defaults to "
            "--uncertainty-mode for backward compatibility. Use 'none' when "
            "generated candidates are deterministic comparison curves and "
            "only reference finite-event errors belong in bars, pulls, and "
            "diagonal chi2."
        ),
    )
    parser.add_argument(
        "--reference-uncertainty-label",
        default=None,
        help=(
            "Explicit reference error-bar legend text, useful when an injected "
            "pseudo-target carries statistical errors copied from its central source."
        ),
    )
    args = parser.parse_args(argv)
    if args.candidate:
        candidates = [_parse_candidate_arg(item) for item in args.candidate]
        summary = compare_many_datasets(
            args.reference_dir,
            candidates,
            args.out,
            measurement_patterns=args.measurement,
            max_plots=int(args.max_plots),
            reference_label=args.reference_label,
            uncertainty_mode=args.uncertainty_mode,
            candidate_uncertainty_mode=args.candidate_uncertainty_mode,
            reference_uncertainty_label=args.reference_uncertainty_label,
        )
    else:
        if args.candidate_dir is None:
            parser.error("candidate_dir is required unless --candidate is provided")
        summary = compare_datasets(
            args.reference_dir,
            args.candidate_dir,
            args.out,
            measurement_patterns=args.measurement,
            max_plots=int(args.max_plots),
            reference_label=args.reference_label,
            candidate_label=args.candidate_label,
            uncertainty_mode=args.uncertainty_mode,
            candidate_uncertainty_mode=args.candidate_uncertainty_mode,
            reference_uncertainty_label=args.reference_uncertainty_label,
        )
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2, sort_keys=True))
    return 0


def _parse_candidate_arg(value: str) -> tuple[Path, str]:
    if "=" in value:
        label, raw_path = value.split("=", 1)
        return Path(raw_path), label
    if "::" in value:
        raw_path, label = value.rsplit("::", 1)
        return Path(raw_path), label
    path = Path(value)
    return path, path.name


if __name__ == "__main__":
    raise SystemExit(main())
