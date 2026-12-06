from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from .generator import generate_mock_dataset
from .schema import (
    CutSpec,
    GeneratorConfig,
    InputSampleSpec,
    MeasurementSpec,
    NormalizationSpec,
    ObservableSpec,
    SelectionSpec,
    Thresholds,
    UncertaintySpec,
)

BANK_SCHEMA = "mockexp_electron_scattering_bank_v1"
DEFAULT_SUITE_ID = "mockexp-electron-inclusive-literature-bank-v1"
_SPLITS = {"train", "validation", "holdout"}


@dataclass(frozen=True)
class ElectronScatteringBank:
    path: Path
    content_hash: str
    suite_id: str
    dataset_id: str
    measurements: tuple[MeasurementSpec, ...]
    setting_aliases: Mapping[str, str]
    metadata: Mapping[str, Any]


def load_electron_scattering_bank(
    path: str | Path,
    *,
    truth_sample_id: str | None = None,
) -> ElectronScatteringBank:
    config_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"electron-scattering bank must be a YAML mapping: {config_path}")
    if payload.get("schema") != BANK_SCHEMA:
        raise ValueError(
            f"unsupported electron-scattering bank schema {payload.get('schema')!r}; "
            f"expected {BANK_SCHEMA!r}"
        )

    dataset = _mapping(payload.get("dataset"), "dataset")
    suite_id = str(dataset.get("suite_id") or DEFAULT_SUITE_ID)
    dataset_id = str(dataset.get("dataset_id") or suite_id.replace("-", "_"))
    defaults = _mapping(payload.get("defaults"), "defaults")
    profiles = _mapping(payload.get("uncertainty_profiles"), "uncertainty_profiles")
    raw_settings = payload.get("settings")
    if not isinstance(raw_settings, Sequence) or isinstance(raw_settings, (str, bytes)):
        raise ValueError("settings must be a non-empty sequence")
    if not raw_settings:
        raise ValueError("settings must not be empty")

    measurements: list[MeasurementSpec] = []
    setting_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    setting_aliases: dict[str, str] = {}
    for raw_setting in raw_settings:
        setting = _mapping(raw_setting, "settings[]")
        setting_id = _safe_identifier(str(setting.get("id") or ""))
        if not setting_id:
            raise ValueError("every electron-scattering setting needs a non-empty id")
        if setting_id in seen_ids:
            raise ValueError(f"duplicate electron-scattering setting id {setting_id!r}")
        seen_ids.add(setting_id)
        source_series_id = str(setting.get("source_series_id") or "")
        for alias in (setting_id, source_series_id):
            if not alias:
                continue
            if alias in setting_aliases:
                raise ValueError(f"duplicate electron-scattering setting alias {alias!r}")
            setting_aliases[alias] = setting_id
        spec, summary = _measurement_from_setting(
            setting,
            defaults=defaults,
            profiles=profiles,
            suite_id=suite_id,
            truth_sample_id=truth_sample_id,
        )
        measurements.append(spec)
        setting_rows.append(summary)

    content_hash = _sha256_file(config_path)
    source_rows = payload.get("literature_sources") or []
    if not isinstance(source_rows, Sequence) or isinstance(source_rows, (str, bytes)):
        raise ValueError("literature_sources must be a sequence")
    split_counts = {split: 0 for split in sorted(_SPLITS)}
    for measurement in measurements:
        split_counts[measurement.split] += 1
    metadata = {
        "schema": BANK_SCHEMA,
        "artifact_semantics": "mock_electron_scattering_dataset_inspired_by_experiments",
        "description": dataset.get("description"),
        "bank_config": str(config_path),
        "bank_config_hash": content_hash,
        "literature_sources": [
            dict(_mapping(item, "literature_sources[]")) for item in source_rows
        ],
        "benchmark_split_strategy": dataset.get("benchmark_split_strategy"),
        "split_counts": split_counts,
        "settings": setting_rows,
    }
    return ElectronScatteringBank(
        path=config_path,
        content_hash=content_hash,
        suite_id=suite_id,
        dataset_id=dataset_id,
        measurements=tuple(measurements),
        setting_aliases=setting_aliases,
        metadata=metadata,
    )


def generate_electron_scattering_bank(
    *,
    bank_config: str | Path,
    event_inputs: Sequence[InputSampleSpec],
    output_dir: str | Path,
    dataset_id: str | None = None,
    overwrite: bool = False,
    allow_empty_measurements: bool = True,
    min_selected_events: int = 0,
) -> dict[str, Any]:
    truth_sample_id = event_inputs[0].sample_id if len(event_inputs) == 1 else None
    bank = load_electron_scattering_bank(bank_config, truth_sample_id=truth_sample_id)
    config = GeneratorConfig(
        dataset_id=dataset_id or bank.dataset_id,
        overwrite=overwrite,
        allow_empty_measurements=allow_empty_measurements,
        min_selected_events=min_selected_events,
        dataset_metadata=bank.metadata,
        notes=(
            "This artifact contains mock electron-scattering spectra derived from the supplied "
            "event sample; it does not contain measured cross-section points.",
            "The default shape normalization intentionally removes absolute exposure and "
            "cross-section scale information.",
        ),
    )
    return generate_mock_dataset(
        event_inputs,
        [],
        output_dir,
        config,
        extra_measurements=bank.measurements,
    )


def electron_bank_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a configurable fixed-energy/fixed-angle inclusive electron-scattering "
            "mock experimental bank."
        )
    )
    parser.add_argument("--config", type=Path, required=True, help="Electron bank YAML config")
    parser.add_argument("--input-h5", type=Path, help="NUTMEG HDF5 event shard input")
    parser.add_argument("--split", default="train", help="HDF5 split group to read")
    parser.add_argument("--events", type=Path, help="Columnar event table input")
    parser.add_argument("--particles", type=Path, help="Columnar particle table input")
    parser.add_argument("--sample-id", default="electron_truth", help="Truth sample identifier")
    parser.add_argument("--out", type=Path, help="Output dataset directory")
    parser.add_argument("--dataset-id", help="Override output dataset id")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict-empty", action="store_true")
    parser.add_argument("--min-selected-events", type=int, default=0)
    parser.add_argument("--generator", help="Truth generator name")
    parser.add_argument("--generator-tune", help="Truth generator tune name")
    parser.add_argument("--event-weight-dataset")
    parser.add_argument(
        "--list-settings",
        action="store_true",
        help="Print the resolved measurement bank without loading events",
    )
    args = parser.parse_args(argv)

    bank = load_electron_scattering_bank(args.config, truth_sample_id=args.sample_id)
    if args.list_settings:
        print(
            json.dumps(
                {
                    "schema": BANK_SCHEMA,
                    "config": str(bank.path),
                    "config_hash": bank.content_hash,
                    "dataset_id": bank.dataset_id,
                    "suite_id": bank.suite_id,
                    "measurements": [
                        {
                            "measurement_id": item.measurement_id,
                            "split": item.split,
                            "target": dict(item.target),
                            "beam": dict(item.beam),
                            "bins": len(item.observables[0].bins or ()) - 1,
                        }
                        for item in bank.measurements
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.out is None:
        parser.error("--out is required unless --list-settings is used")
    if args.input_h5 is None and (args.events is None or args.particles is None):
        parser.error("provide --input-h5 or both --events and --particles")
    sample = InputSampleSpec(
        sample_id=args.sample_id,
        h5_path=args.input_h5,
        h5_split=args.split,
        events_path=args.events,
        particles_path=args.particles,
        generator=args.generator,
        generator_tune=args.generator_tune,
        event_weight_dataset=args.event_weight_dataset,
    )
    result = generate_electron_scattering_bank(
        bank_config=args.config,
        event_inputs=[sample],
        output_dir=args.out,
        dataset_id=args.dataset_id,
        overwrite=bool(args.overwrite),
        allow_empty_measurements=not bool(args.strict_empty),
        min_selected_events=int(args.min_selected_events),
    )
    print(
        json.dumps(
            {"output_dir": result["output_dir"], "validation": result["validation"]},
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if result["validation"]["ok"] else 1


def _measurement_from_setting(
    setting: Mapping[str, Any],
    *,
    defaults: Mapping[str, Any],
    profiles: Mapping[str, Any],
    suite_id: str,
    truth_sample_id: str | None,
) -> tuple[MeasurementSpec, dict[str, Any]]:
    setting_id = _safe_identifier(str(setting["id"]))
    split = str(setting.get("split") or defaults.get("split") or "train")
    if split not in _SPLITS:
        raise ValueError(f"{setting_id}: invalid split {split!r}")
    target = _mapping(setting.get("target"), f"{setting_id}.target")
    target_label = str(target.get("label") or "")
    target_A = int(target.get("A", 0))
    target_Z = int(target.get("Z", 0))
    if not target_label or target_A <= 0 or target_Z <= 0 or target_Z > target_A:
        raise ValueError(f"{setting_id}: target needs valid label, A, and Z")

    beam = _mapping(setting.get("beam"), f"{setting_id}.beam")
    energy = float(beam.get("energy_GeV"))
    angle_deg = float(beam.get("scattering_angle_deg"))
    if energy <= 0.0 or not 0.0 < angle_deg < 180.0:
        raise ValueError(f"{setting_id}: invalid beam energy or scattering angle")
    energy_tolerance = float(
        beam.get(
            "energy_tolerance_GeV",
            defaults.get("beam_energy_tolerance_GeV", 0.005),
        )
    )
    angle_half_width = float(
        beam.get(
            "angle_acceptance_half_width_deg",
            defaults.get("angle_acceptance_half_width_deg", 0.75),
        )
    )
    if energy_tolerance <= 0.0 or angle_half_width <= 0.0:
        raise ValueError(f"{setting_id}: energy and angle tolerances must be positive")

    edges = _bin_edges(setting.get("omega_bins_GeV"), setting_id=setting_id)
    normalization = str(setting.get("normalization") or defaults.get("normalization") or "shape")
    if normalization not in {"shape", "absolute"}:
        raise ValueError(f"{setting_id}: normalization must be 'shape' or 'absolute'")
    profile_name = str(
        setting.get("uncertainty_profile")
        or defaults.get("uncertainty_profile")
        or "electron_scattering_mock_v1"
    )
    if profile_name not in profiles:
        raise ValueError(f"{setting_id}: unknown uncertainty profile {profile_name!r}")
    profile = _mapping(profiles[profile_name], f"uncertainty_profiles.{profile_name}")
    nuisance_components = profile.get("nuisance_components") or []
    if not isinstance(nuisance_components, Sequence) or isinstance(
        nuisance_components, (str, bytes)
    ):
        raise ValueError(f"{setting_id}: nuisance_components must be a sequence")

    source_ids = tuple(str(value) for value in (setting.get("literature_source_ids") or ()))
    source_series_id = str(setting.get("source_series_id") or "") or None
    cuts = (
        CutSpec("projectile_energy", ">=", energy - energy_tolerance, unit="GeV"),
        CutSpec("projectile_energy", "<=", energy + energy_tolerance, unit="GeV"),
        CutSpec(
            "electron_scattered_angle",
            ">=",
            math.radians(max(angle_deg - angle_half_width, 0.0)),
            unit="rad",
        ),
        CutSpec(
            "electron_scattered_angle",
            "<=",
            math.radians(min(angle_deg + angle_half_width, 180.0)),
            unit="rad",
        ),
    )
    metadata_beam = {
        "mode": "fixed_energy_fixed_angle",
        "projectile_energy_GeV": energy,
        "projectile_energy_tolerance_GeV": energy_tolerance,
        "scattering_angle_deg": angle_deg,
        "angle_acceptance_half_width_deg": angle_half_width,
        "q2_qe_GeV2": setting.get("q2_qe_GeV2"),
        "source_series_id": source_series_id,
        "literature_source_ids": list(source_ids),
    }
    metadata_target = {
        "label": target_label,
        "A": target_A,
        "Z": target_Z,
    }
    measurement = MeasurementSpec(
        measurement_id=f"mxeincl_{setting_id}",
        suite_id=suite_id,
        split=split,  # type: ignore[arg-type]
        truth_sample_id=truth_sample_id,
        projectile={"pdg": 11, "label": "electron"},
        target=metadata_target,
        beam=metadata_beam,
        support=SelectionSpec(
            signal="inclusive_e_scattering",
            fiducial_cuts=cuts,
            thresholds=Thresholds(lepton_momentum_min=0.02),
        ),
        observables=(
            ObservableSpec(
                name="electron_omega",
                bins=edges,
                unit="GeV",
                label="energy transfer omega",
                binning={
                    "axis": "energy_transfer",
                    "source": "benchmark_analysis_grid",
                    "not_published_point_binning": True,
                },
            ),
        ),
        normalization=NormalizationSpec(
            kind=normalization,  # type: ignore[arg-type]
            bin_width_normalized=False,
            units=None if normalization == "shape" else "generator_weight_per_bin",
        ),
        uncertainty=UncertaintySpec(
            kind="electron_scattering",
            include_covariance=True,
            include_correlation=True,
            profile=profile_name,
            statistical_fraction=float(profile.get("statistical_fraction", 0.02)),
            nuisance_components=tuple(
                dict(_mapping(item, f"{setting_id}.nuisance_components[]"))
                for item in nuisance_components
            ),
        ),
        tags=(
            "electron_scattering",
            "inclusive",
            "fixed_beam_energy",
            "fixed_scattering_angle",
            f"benchmark_role:{split}",
            *(f"literature_source:{source_id}" for source_id in source_ids),
        ),
        allow_empty=setting.get("allow_empty"),
    )
    summary = {
        "id": setting_id,
        "source_series_id": source_series_id,
        "measurement_id": measurement.measurement_id,
        "split": split,
        "target": metadata_target,
        "beam": metadata_beam,
        "omega_bin_count": len(edges) - 1,
        "omega_min_GeV": edges[0],
        "omega_max_GeV": edges[-1],
        "normalization": normalization,
        "uncertainty_profile": profile_name,
    }
    return measurement, summary


def _bin_edges(raw: Any, *, setting_id: str) -> list[float]:
    payload = _mapping(raw, f"{setting_id}.omega_bins_GeV")
    if "edges" in payload:
        edges = np.asarray(payload["edges"], dtype=np.float64)
    else:
        low = float(payload.get("min"))
        high = float(payload.get("max"))
        width = float(payload.get("width"))
        if not high > low or width <= 0.0:
            raise ValueError(f"{setting_id}: invalid omega bin range")
        n_bins = int(round((high - low) / width))
        if n_bins <= 0 or not np.isclose(low + n_bins * width, high, atol=1.0e-9):
            raise ValueError(
                f"{setting_id}: omega range [{low}, {high}] is not divisible by width {width}"
            )
        edges = np.linspace(low, high, n_bins + 1, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all():
        raise ValueError(f"{setting_id}: omega bin edges must be finite and one-dimensional")
    if not np.all(np.diff(edges) > 0.0):
        raise ValueError(f"{setting_id}: omega bin edges must be strictly increasing")
    return [float(value) for value in edges]


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping")
    return dict(value)


def _safe_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


if __name__ == "__main__":
    raise SystemExit(electron_bank_main())
