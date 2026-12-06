from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .electron_scattering import load_electron_scattering_bank
from .event_table import compute_content_hash
from .families import measurement_families
from .io import write_npz, write_summary_table, write_yaml
from .schema import MeasurementSpec, NormalizationSpec
from .uncertainty import covariance_to_correlation
from .validation import validate_dataset

GENERIC_REQUIRED_COLUMNS = {
    "setting_id",
    "omega_low_GeV",
    "omega_high_GeV",
    "value",
    "stat_unc",
}

CANONICAL_SCHEMA = "arxiv_2009_07228_points_v1"
CANONICAL_REQUIRED_COLUMNS = {
    "point_id",
    "series_id",
    "paper_figure",
    "in_paper_plot_window",
    "target",
    "target_Z",
    "target_A",
    "beam_energy_GeV",
    "theta_deg",
    "omega_GeV",
    "cross_section_nb_per_sr_GeV",
    "uncertainty_stat_nb_per_sr_GeV",
    "uncertainty_syst_point_to_point_nb_per_sr_GeV",
    "uncertainty_total_nb_per_sr_GeV",
    "uncertainty_archive_nb_per_sr_GeV",
    "uncertainty_norm_fraction",
    "uncertainty_semantics",
    "citation_key",
    "source_id",
    "source_url",
    "source_row",
}
MIDPOINT_BINNING_CONVENTION = (
    "unique_center_midpoints_with_half_nearest_spacing_endpoints_and_equal_tie_cell_subdivision"
)


@dataclass(frozen=True)
class _ImportedSeries:
    edges: np.ndarray
    values: np.ndarray
    covariance_components: Mapping[str, np.ndarray]
    assembled_components: tuple[str, ...]
    source_arrays: Mapping[str, np.ndarray]
    provenance: Mapping[str, Any]


def import_electron_scattering_table(
    *,
    bank_config: str | Path,
    table_path: str | Path,
    output_dir: str | Path,
    dataset_id: str | None = None,
    normalization: str = "shape",
    value_units: str | None = None,
    covariance_npz: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    if normalization not in {"shape", "absolute"}:
        raise ValueError("normalization must be 'shape' or 'absolute'")
    bank = load_electron_scattering_bank(bank_config)
    rows, table_schema = _read_rows(Path(table_path))
    group_column = "series_id" if table_schema == CANONICAL_SCHEMA else "setting_id"
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row[group_column]), []).append(row)
    spec_by_setting = {
        item.measurement_id.removeprefix("mxeincl_"): item for item in bank.measurements
    }
    unknown = sorted(set(grouped) - set(bank.setting_aliases))
    if unknown:
        raise ValueError(f"binned table has setting ids absent from the bank config: {unknown}")
    if not grouped:
        raise ValueError("binned table contains no rows")
    resolved_units = value_units or (
        "nb/sr/GeV" if table_schema == CANONICAL_SCHEMA else "ub/sr/GeV"
    )
    table = Path(table_path).expanduser().resolve()
    source_manifest = table.with_name("manifest.json")
    if table_schema != CANONICAL_SCHEMA or not source_manifest.is_file():
        source_manifest = None

    external_covariance = _load_covariance_npz(covariance_npz)
    output = Path(output_dir)
    _prepare_output(output, overwrite=overwrite)
    manifest_measurements: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    split_counts = {"train": 0, "validation": 0, "holdout": 0}

    for input_setting_id, setting_rows in grouped.items():
        setting_id = bank.setting_aliases[input_setting_id]
        source_spec = spec_by_setting[setting_id]
        if table_schema == CANONICAL_SCHEMA:
            _validate_canonical_mapping(setting_rows, source_spec, input_setting_id)
        imported = (
            _canonical_setting_arrays(setting_rows, input_setting_id)
            if table_schema == CANONICAL_SCHEMA
            else _generic_setting_arrays(setting_rows, setting_id)
        )
        edges = imported.edges
        values = imported.values
        covariance_components = dict(imported.covariance_components)
        assembled_components = imported.assembled_components
        external = _covariance_for_alias(
            external_covariance, setting_id, input_setting_id, "covariance"
        )
        external_stat = _covariance_for_alias(
            external_covariance, setting_id, input_setting_id, "covariance_stat"
        )
        external_syst = _covariance_for_alias(
            external_covariance, setting_id, input_setting_id, "covariance_syst"
        )
        if external is not None and (external_stat is not None or external_syst is not None):
            raise ValueError(
                f"{setting_id}: provide total covariance or stat/syst covariance components, not both"
            )
        if external_stat is not None:
            covariance_components["stat"] = _checked_covariance(
                external_stat, values.size, setting_id
            )
        if external_syst is not None:
            covariance_components["syst"] = _checked_covariance(
                external_syst, values.size, setting_id
            )
        if external_stat is not None or external_syst is not None:
            assembled_components = tuple(
                key
                for key in (*assembled_components, "stat", "syst")
                if key in covariance_components
            )
            assembled_components = tuple(dict.fromkeys(assembled_components))
        elif table_schema != CANONICAL_SCHEMA:
            assembled_components = tuple(
                key for key in ("stat", "syst") if key in covariance_components
            )
        covariance = _sum_covariances(
            covariance_components,
            assembled_components,
            values.size,
        )
        if external is not None:
            covariance = _checked_covariance(external, values.size, setting_id)

        if normalization == "shape":
            widths = np.diff(edges)
            bin_mass = values * widths
            covariance_mass = covariance * np.outer(widths, widths)
            covariance_component_mass = {
                key: component * np.outer(widths, widths)
                for key, component in covariance_components.items()
            }
            transformed = _normalize_with_covariance(bin_mass, covariance_mass)
            artifact_values, covariance = transformed
            covariance_components = {
                key: _normalize_with_covariance(bin_mass, component)[1]
                for key, component in covariance_component_mass.items()
            }
            raw_sumw = bin_mass
            raw_sumw2 = np.maximum(
                np.diag(covariance_component_mass.get("stat", np.zeros_like(covariance))),
                0.0,
            )
            norm_spec = NormalizationSpec(kind="shape")
        else:
            artifact_values = values
            raw_sumw = values
            raw_sumw2 = np.maximum(
                np.diag(covariance_components.get("stat", np.zeros_like(covariance))),
                0.0,
            )
            norm_spec = NormalizationSpec(
                kind="absolute",
                bin_width_normalized=True,
                units=resolved_units,
            )

        spec = replace(
            source_spec,
            observables=(replace(source_spec.observables[0], bins=edges),),
            normalization=norm_spec,
            truth_sample_id=None,
        )
        measurement_id = spec.measurement_id
        rel_meta = Path("measurements") / f"{measurement_id}.yaml"
        rel_npz = Path("measurements") / f"{measurement_id}.npz"
        arrays = {
            "values": artifact_values,
            "sumw": raw_sumw,
            "sumw2": raw_sumw2,
            "entries": np.zeros(values.size, dtype=np.int64),
            "underflow": np.asarray(0.0),
            "overflow": np.asarray(0.0),
            "valid_events": np.asarray(0, dtype=np.int64),
            "bin_edges_0": edges,
            "bin_centers_0": 0.5 * (edges[1:] + edges[:-1]),
            "bin_widths_0": np.diff(edges),
            "covariance": covariance,
            "correlation": covariance_to_correlation(covariance),
            **imported.source_arrays,
        }
        for component_name, component in covariance_components.items():
            arrays[f"covariance_{component_name}"] = component
            arrays[f"{component_name}_unc"] = np.sqrt(np.maximum(np.diag(component), 0.0))
        write_npz(output / rel_npz, arrays)
        metadata = spec.to_metadata_dict()
        metadata["measurement_families"] = measurement_families(spec)
        metadata["normalization"] |= {
            "source_values_are_bin_width_normalized": True,
            "source_value_units": resolved_units,
        }
        metadata["uncertainty"] = {
            "kind": "imported_binned",
            "covariance": "covariance",
            "correlation": "correlation",
            "source": "input table and optional covariance NPZ",
            "source_schema": table_schema,
            "component_covariances": {key: f"covariance_{key}" for key in covariance_components},
            "working_covariance_components": list(assembled_components),
            **dict(imported.provenance.get("uncertainty", {})),
        }
        metadata["binning_provenance"] = dict(imported.provenance.get("binning", {}))
        metadata["source_provenance"] = dict(imported.provenance.get("source", {}))
        metadata["bookkeeping"] = {
            "source_kind": (
                "arxiv_2009_07228_canonical_points"
                if table_schema == CANONICAL_SCHEMA
                else "binned_table"
            ),
            "selected_events": 0,
            "valid_events": 0,
            "event_counts_available": False,
            "input_bins": int(values.size),
            "underflow": 0.0,
            "overflow": 0.0,
            "nan_dropped": 0,
            "empty_bins": np.flatnonzero(artifact_values == 0.0).astype(int).tolist(),
            "warnings": [],
        }
        metadata["values"] = {
            "array_file": rel_npz.name,
            "value_key": "values",
            "sumw_key": "sumw",
            "sumw2_key": "sumw2",
            "entries_key": "entries",
        }
        write_yaml(output / rel_meta, metadata)
        families = measurement_families(spec)
        manifest_measurements.append(
            {
                "measurement_id": measurement_id,
                "metadata_file": str(rel_meta),
                "array_file": str(rel_npz),
                "split": spec.split,
                "measurement_families": families,
            }
        )
        split_counts[spec.split] += 1
        summary_rows.append(
            {
                "measurement_id": measurement_id,
                "suite_id": spec.suite_id,
                "split": spec.split,
                "truth_sample_id": None,
                "projectile_pdg": 11,
                "target_label": spec.target.get("label"),
                "signal": spec.support.signal,
                "observable_names": ["electron_omega"],
                "ndim": 1,
                "normalization_kind": normalization,
                "selected_events": 0,
                "valid_events": 0,
                "total_input_events": 0,
                "input_bins": int(values.size),
                "input_setting_id": input_setting_id,
                "sum_values": float(np.sum(artifact_values)),
                "nonzero_bins": int(np.count_nonzero(artifact_values)),
                "empty_bins": int(values.size - np.count_nonzero(artifact_values)),
                "underflow": 0.0,
                "overflow": 0.0,
                "metadata_file": str(rel_meta),
                "array_file": str(rel_npz),
                "measurement_families": families,
            }
        )

    summary_paths = write_summary_table(output, summary_rows)
    dataset_metadata = dict(bank.metadata)
    if table_schema == CANONICAL_SCHEMA:
        dataset_metadata["artifact_semantics"] = (
            "imported_experimental_electron_scattering_points_adapted_to_mockexp_contract"
        )
    manifest = {
        "format": "mockexp_histogram_dataset_v1",
        "dataset_id": dataset_id
        or (
            "electron_inclusive_arxiv_2009_07228_imported_v1"
            if table_schema == CANONICAL_SCHEMA
            else f"{bank.dataset_id}_imported"
        ),
        "dataset_version": 1,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "generator_version": None,
        "truth_samples": [],
        "binned_sources": [
            {
                "source_kind": (
                    "arxiv_2009_07228_canonical_points"
                    if table_schema == CANONICAL_SCHEMA
                    else "binned_electron_scattering_table"
                ),
                "source_schema": table_schema,
                "input_table_file": str(table),
                "input_table_hash": compute_content_hash(table_path),
                "source_manifest_file": str(source_manifest) if source_manifest else None,
                "source_manifest_hash": compute_content_hash(source_manifest),
                "covariance_file": (
                    str(Path(covariance_npz).expanduser().resolve()) if covariance_npz else None
                ),
                "covariance_hash": compute_content_hash(covariance_npz),
            }
        ],
        "suites": [bank.suite_id],
        "units": {"energy": "GeV", "cross_section": resolved_units},
        "beam_axis": [0.0, 0.0, 1.0],
        "measurements": manifest_measurements,
        "splits": split_counts,
        "summary_tables": summary_paths,
        "measurement_family_filters": {},
        "dataset_metadata": dataset_metadata,
        "input_table_schema": table_schema,
        "notes": [
            "Values were imported from a user-supplied binned table.",
            (
                "Canonical arXiv:2009.07228 point centers were converted to bin edges "
                f"using {MIDPOINT_BINNING_CONVENTION}."
                if table_schema == CANONICAL_SCHEMA
                else "The input table supplied explicit bin edges."
            ),
            (
                "Canonical rows are extracted experimental points; midpoint/tie cells are a "
                "representation for the histogram contract and are not published experimental bins."
                if table_schema == CANONICAL_SCHEMA
                else "Generic rows are user supplied and are not relabeled as measurements."
            ),
        ],
        "warnings": [],
    }
    write_yaml(output / "manifest.yaml", manifest)
    report = validate_dataset(output, write_report=True)
    return {
        "manifest": manifest,
        "validation": report.to_dict(),
        "summary_rows": summary_rows,
        "output_dir": str(output),
    }


def electron_import_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import binned inclusive electron-scattering data into a mockexp artifact."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--covariance-npz", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-id")
    parser.add_argument("--normalization", choices=["shape", "absolute"], default="shape")
    parser.add_argument(
        "--value-units",
        help="Override source units (canonical arXiv:2009.07228 tables auto-detect nb/sr/GeV)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    result = import_electron_scattering_table(
        bank_config=args.config,
        table_path=args.table,
        covariance_npz=args.covariance_npz,
        output_dir=args.out,
        dataset_id=args.dataset_id,
        normalization=args.normalization,
        value_units=args.value_units,
        overwrite=bool(args.overwrite),
    )
    print(
        json.dumps(
            {"output_dir": result["output_dir"], "validation": result["validation"]},
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result["validation"]["ok"] else 1


def _read_rows(path: Path) -> tuple[list[dict[str, Any]], str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if CANONICAL_REQUIRED_COLUMNS <= fields:
            schema = CANONICAL_SCHEMA
        elif GENERIC_REQUIRED_COLUMNS <= fields:
            schema = "mockexp_electron_binned_table_v1"
        else:
            canonical_missing = sorted(CANONICAL_REQUIRED_COLUMNS - fields)
            generic_missing = sorted(GENERIC_REQUIRED_COLUMNS - fields)
            raise ValueError(
                "binned electron table matches neither supported schema; "
                f"canonical missing={canonical_missing}, generic missing={generic_missing}"
            )
        rows = []
        for row in reader:
            parsed = dict(row)
            if schema == CANONICAL_SCHEMA:
                for key in (
                    "target_Z",
                    "target_A",
                    "beam_energy_GeV",
                    "theta_deg",
                    "omega_GeV",
                    "cross_section_nb_per_sr_GeV",
                ):
                    parsed[key] = float(row[key])
                for key in (
                    "uncertainty_stat_nb_per_sr_GeV",
                    "uncertainty_syst_point_to_point_nb_per_sr_GeV",
                    "uncertainty_total_nb_per_sr_GeV",
                    "uncertainty_archive_nb_per_sr_GeV",
                    "uncertainty_norm_fraction",
                ):
                    parsed[key] = _optional_float(row.get(key))
            else:
                for key in ("omega_low_GeV", "omega_high_GeV", "value", "stat_unc"):
                    parsed[key] = float(row[key])
                parsed["syst_unc"] = float(row.get("syst_unc") or 0.0)
            rows.append(parsed)
    return rows, schema


def _generic_setting_arrays(rows: Sequence[Mapping[str, Any]], setting_id: str) -> _ImportedSeries:
    ordered = sorted(rows, key=lambda row: float(row["omega_low_GeV"]))
    lows = np.asarray([row["omega_low_GeV"] for row in ordered], dtype=np.float64)
    highs = np.asarray([row["omega_high_GeV"] for row in ordered], dtype=np.float64)
    values = np.asarray([row["value"] for row in ordered], dtype=np.float64)
    stat = np.asarray([row["stat_unc"] for row in ordered], dtype=np.float64)
    syst = np.asarray([row["syst_unc"] for row in ordered], dtype=np.float64)
    if not all(np.isfinite(array).all() for array in (lows, highs, values, stat, syst)):
        raise ValueError(f"{setting_id}: binned table contains non-finite values")
    if np.any(highs <= lows) or not np.allclose(highs[:-1], lows[1:], atol=1.0e-10):
        raise ValueError(f"{setting_id}: bins must be positive-width, ordered, and contiguous")
    if np.any(values < 0.0) or np.any(stat < 0.0) or np.any(syst < 0.0):
        raise ValueError(f"{setting_id}: cross sections and uncertainties must be non-negative")
    return _ImportedSeries(
        edges=np.concatenate((lows[:1], highs)),
        values=values,
        covariance_components={
            "stat": np.diag(np.square(stat)),
            "syst": np.diag(np.square(syst)),
        },
        assembled_components=("stat", "syst"),
        source_arrays={},
        provenance={
            "binning": {"source": "explicit_low_high_edges"},
            "uncertainty": {
                "working_covariance_components": ["stat", "syst"],
            },
            "source": {"input_setting_id": setting_id},
        },
    )


def _canonical_setting_arrays(rows: Sequence[Mapping[str, Any]], series_id: str) -> _ImportedSeries:
    ordered = sorted(rows, key=lambda row: float(row["omega_GeV"]))
    centers = np.asarray([row["omega_GeV"] for row in ordered], dtype=np.float64)
    values = np.asarray([row["cross_section_nb_per_sr_GeV"] for row in ordered], dtype=np.float64)
    if centers.size < 2:
        raise ValueError(f"{series_id}: midpoint binning requires at least two point centers")
    if not np.isfinite(centers).all() or np.any(np.diff(centers) < 0.0):
        raise ValueError(f"{series_id}: omega point centers must be finite and nondecreasing")
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError(f"{series_id}: cross sections must be finite and non-negative")

    edges = _midpoint_edges(centers)
    uncertainty_columns = {
        "stat": "uncertainty_stat_nb_per_sr_GeV",
        "syst_point_to_point": "uncertainty_syst_point_to_point_nb_per_sr_GeV",
        "reported_total": "uncertainty_total_nb_per_sr_GeV",
        "archive": "uncertainty_archive_nb_per_sr_GeV",
        "normalization": "uncertainty_norm_fraction",
    }
    covariance_components: dict[str, np.ndarray] = {}
    source_arrays: dict[str, np.ndarray] = {
        "source_point_centers_0": centers,
        "source_cross_section_nb_per_sr_GeV": values,
        "source_point_id": np.asarray([str(row["point_id"]) for row in ordered]),
        "source_in_paper_plot_window": np.asarray(
            [_parse_bool(row.get("in_paper_plot_window")) for row in ordered], dtype=np.bool_
        ),
    }
    for component, column in uncertainty_columns.items():
        optional = [row.get(column) for row in ordered]
        present = [value is not None for value in optional]
        if any(present) and not all(present):
            raise ValueError(
                f"{series_id}: uncertainty column {column} is only partially populated"
            )
        if not all(present):
            continue
        component_array = np.asarray(optional, dtype=np.float64)
        if not np.isfinite(component_array).all() or np.any(component_array < 0.0):
            raise ValueError(f"{series_id}: uncertainty column {column} is invalid")
        source_arrays[f"source_{column}"] = component_array
        if component == "normalization":
            shift = values * component_array
            covariance_components[component] = np.outer(shift, shift)
        else:
            covariance_components[component] = np.diag(np.square(component_array))

    assembled: list[str] = []
    for component in ("stat", "syst_point_to_point"):
        if component in covariance_components:
            assembled.append(component)
    if not assembled and "reported_total" in covariance_components:
        assembled.append("reported_total")
    if not assembled and "archive" in covariance_components:
        assembled.append("archive")
    if "normalization" in covariance_components:
        assembled.append("normalization")
    if not assembled:
        raise ValueError(f"{series_id}: no usable source uncertainty component")

    semantics = sorted({str(row.get("uncertainty_semantics") or "") for row in ordered})
    component_metadata = {}
    for component, column in uncertainty_columns.items():
        if component not in covariance_components:
            continue
        role = "working_covariance"
        if component == "reported_total" and component not in assembled:
            role = "reported_total_preserved_not_double_counted"
        component_metadata[component] = {
            "source_column": column,
            "role": role,
            "correlation_model": (
                "fully_correlated_rank_one"
                if component == "normalization"
                else "diagonal_working_assumption"
            ),
        }
    if "archive" in component_metadata:
        component_metadata["archive"]["semantic_guard"] = (
            "source is untyped; retained as archive uncertainty and never relabeled statistical"
        )

    source_arrays.update(_optional_source_arrays(ordered))
    return _ImportedSeries(
        edges=edges,
        values=values,
        covariance_components=covariance_components,
        assembled_components=tuple(assembled),
        source_arrays=source_arrays,
        provenance={
            "binning": {
                "source": "point_centers",
                "source_array": "source_point_centers_0",
                "source_column": "omega_GeV",
                "convention": MIDPOINT_BINNING_CONVENTION,
                "internal_edges": "adjacent unique-center midpoints",
                "endpoint_edges": "half nearest-neighbor spacing extrapolation",
                "duplicate_center_policy": (
                    "retain every source row and divide its unique-center cell equally among ties"
                ),
                "duplicate_center_rows": int(centers.size - np.unique(centers).size),
                "source_points_are_not_published_bin_integrals": True,
            },
            "uncertainty": {
                "source_semantics": semantics,
                "components": component_metadata,
                "working_covariance_components": assembled,
                "reported_total_is_not_added_when_components_are_available": True,
                "point_component_correlations_unavailable": True,
            },
            "source": {
                "input_series_id": series_id,
                "point_count": len(ordered),
                "paper_figures": sorted({str(row.get("paper_figure") or "") for row in ordered}),
                "citation_keys": sorted({str(row.get("citation_key") or "") for row in ordered}),
                "source_ids": sorted({str(row.get("source_id") or "") for row in ordered}),
                "source_urls": sorted({str(row.get("source_url") or "") for row in ordered}),
                "paper_plot_window_points": int(
                    sum(_parse_bool(row.get("in_paper_plot_window")) for row in ordered)
                ),
            },
        },
    )


def _midpoint_edges(centers: np.ndarray) -> np.ndarray:
    unique_centers, counts = np.unique(centers, return_counts=True)
    if unique_centers.size < 2:
        raise ValueError("midpoint binning requires at least two unique point centers")
    spacings = np.diff(unique_centers)
    unique_edges = np.empty(unique_centers.size + 1, dtype=np.float64)
    unique_edges[1:-1] = 0.5 * (unique_centers[:-1] + unique_centers[1:])
    unique_edges[0] = unique_centers[0] - 0.5 * spacings[0]
    unique_edges[-1] = unique_centers[-1] + 0.5 * spacings[-1]
    pieces = [np.linspace(unique_edges[0], unique_edges[1], int(counts[0]) + 1)]
    for index in range(1, unique_centers.size):
        pieces.append(
            np.linspace(unique_edges[index], unique_edges[index + 1], int(counts[index]) + 1)[1:]
        )
    edges = np.concatenate(pieces)
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError("midpoint-derived bin edges must be strictly increasing")
    return edges


def _optional_source_arrays(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for column in (
        "outgoing_energy_GeV",
        "Q2_GeV2",
        "W2_GeV2",
        "bjorken_x",
        "beam_energy_archive_GeV",
    ):
        values = [_optional_float(row.get(column)) for row in rows]
        if any(value is not None for value in values):
            arrays[f"source_{column}"] = np.asarray(
                [np.nan if value is None else value for value in values], dtype=np.float64
            )
    source_rows = [_optional_float(row.get("source_row")) for row in rows]
    if any(value is not None for value in source_rows):
        arrays["source_row"] = np.asarray(
            [-1 if value is None else int(value) for value in source_rows], dtype=np.int64
        )
    return arrays


def _validate_canonical_mapping(
    rows: Sequence[Mapping[str, Any]], source_spec: MeasurementSpec, series_id: str
) -> None:
    expected_series_id = source_spec.beam.get("source_series_id")
    if expected_series_id != series_id:
        raise ValueError(
            f"{series_id}: bank mapping points to source_series_id {expected_series_id!r}"
        )
    exact_checks = {
        "target_A": (float(source_spec.target["A"]), {float(row["target_A"]) for row in rows}),
        "target_Z": (float(source_spec.target["Z"]), {float(row["target_Z"]) for row in rows}),
    }
    for field, (expected, observed) in exact_checks.items():
        if len(observed) != 1 or not np.isclose(next(iter(observed)), expected, atol=1.0e-9):
            raise ValueError(
                f"{series_id}: canonical {field}={sorted(observed)} does not match bank {expected}"
            )
    tolerance_checks = {
        "beam_energy_GeV": (
            float(source_spec.beam["projectile_energy_GeV"]),
            float(source_spec.beam["projectile_energy_tolerance_GeV"]),
            np.asarray([row["beam_energy_GeV"] for row in rows], dtype=np.float64),
        ),
        "theta_deg": (
            float(source_spec.beam["scattering_angle_deg"]),
            float(source_spec.beam["angle_acceptance_half_width_deg"]),
            np.asarray([row["theta_deg"] for row in rows], dtype=np.float64),
        ),
    }
    for field, (expected, tolerance, observed) in tolerance_checks.items():
        if not np.isfinite(observed).all() or np.any(np.abs(observed - expected) > tolerance):
            raise ValueError(
                f"{series_id}: canonical {field} range [{observed.min()}, {observed.max()}] "
                f"falls outside bank {expected} +/- {tolerance}"
            )


def _sum_covariances(
    components: Mapping[str, np.ndarray], names: Sequence[str], size: int
) -> np.ndarray:
    if not names:
        raise ValueError("no covariance components selected for the working covariance")
    result = np.zeros((size, size), dtype=np.float64)
    for name in names:
        result += components[name]
    return result


def _covariance_for_alias(
    arrays: Mapping[str, np.ndarray], setting_id: str, input_setting_id: str, suffix: str
) -> np.ndarray | None:
    for alias in dict.fromkeys((input_setting_id, setting_id)):
        value = arrays.get(f"{alias}__{suffix}")
        if value is not None:
            return value
    return None


def _optional_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value or "").strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"invalid boolean value {value!r}")


def _normalize_with_covariance(
    bin_mass: np.ndarray, covariance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    total = float(np.sum(bin_mass))
    if total <= 0.0:
        raise ValueError("shape-normalized binned data need positive total cross section")
    probability = bin_mass / total
    jacobian = (np.eye(bin_mass.size) - probability[:, None]) / total
    transformed = jacobian @ covariance @ jacobian.T
    return probability, 0.5 * (transformed + transformed.T)


def _load_covariance_npz(path: str | Path | None) -> dict[str, np.ndarray]:
    if path is None:
        return {}
    with np.load(Path(path), allow_pickle=False) as arrays:
        return {key: np.asarray(arrays[key], dtype=np.float64) for key in arrays.files}


def _checked_covariance(values: np.ndarray, size: int, setting_id: str) -> np.ndarray:
    covariance = np.asarray(values, dtype=np.float64)
    if covariance.shape != (size, size):
        raise ValueError(
            f"{setting_id}: covariance shape {covariance.shape} does not match {(size, size)}"
        )
    if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T, atol=1.0e-12):
        raise ValueError(f"{setting_id}: covariance must be finite and symmetric")
    return covariance


def _prepare_output(path: Path, *, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory already exists and is not empty: {path}")
        shutil.rmtree(path)
    (path / "measurements").mkdir(parents=True, exist_ok=True)
    (path / "summaries").mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    raise SystemExit(electron_import_main())
