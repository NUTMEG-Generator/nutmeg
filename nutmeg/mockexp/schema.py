from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

SplitName = Literal["train", "validation", "holdout"]
NormalizationKind = Literal["shape", "absolute", "count", "ratio"]
CountMeasure = Literal["entry", "event_weight"]


@dataclass(frozen=True)
class Thresholds:
    proton_momentum_min: float = 0.45
    pion_momentum_min: float = 0.15
    photon_energy_min: float = 0.03
    lepton_momentum_min: float = 0.2
    neutron_momentum_min: float = 0.0

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None = None) -> "Thresholds":
        payload = payload or {}
        values = asdict(cls())
        values.update({key: value for key, value in payload.items() if key in values})
        return cls(**values)

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class ObservableSpec:
    name: str
    bins: Sequence[float] | None = None
    unit: str | None = None
    label: str | None = None
    binning: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name,
            "unit": self.unit,
            "label": self.label or self.name,
        }
        if self.bins is not None:
            out["bins"] = [float(value) for value in self.bins]
        if self.binning is not None:
            out["binning"] = dict(self.binning)
        return {key: value for key, value in out.items() if value is not None}


@dataclass(frozen=True)
class CutSpec:
    variable: str
    op: str
    value: float | int | str | Sequence[float | int | str]
    unit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {"variable": self.variable, "op": self.op, "value": self.value}
        if self.unit is not None:
            out["unit"] = self.unit
        return out


@dataclass(frozen=True)
class SelectionSpec:
    signal: str
    fiducial_cuts: Sequence[CutSpec] = field(default_factory=tuple)
    thresholds: Thresholds = field(default_factory=Thresholds)
    allow_any_charged_lepton_anchor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "fiducial_cuts": [cut.to_dict() for cut in self.fiducial_cuts],
            "thresholds": self.thresholds.to_dict(),
            "allow_any_charged_lepton_anchor": bool(self.allow_any_charged_lepton_anchor),
        }


@dataclass(frozen=True)
class NormalizationSpec:
    kind: NormalizationKind = "shape"
    density: bool = False
    bin_width_normalized: bool = False
    count_measure: CountMeasure = "entry"
    rate_weight_column: str | None = None
    denominator_measurement_id: str | None = None
    units: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "kind": self.kind,
            "density": bool(self.density),
            "bin_width_normalized": bool(self.bin_width_normalized),
            "count_measure": self.count_measure if self.kind == "count" else None,
            "rate_weight_column": self.rate_weight_column,
            "denominator_measurement_id": self.denominator_measurement_id,
            "units": self.units,
        }
        return {key: value for key, value in out.items() if value is not None}


@dataclass(frozen=True)
class UncertaintySpec:
    kind: Literal[
        "none", "poisson", "fractional", "experimental", "electron_scattering"
    ] = "none"
    fractional: float | None = None
    include_covariance: bool = False
    include_correlation: bool = False
    systematic_scale: float = 1.0
    profile: str | None = None
    statistical_fraction: float | None = None
    nuisance_components: Sequence[Mapping[str, Any]] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "fractional": self.fractional,
            "include_covariance": bool(self.include_covariance),
            "include_correlation": bool(self.include_correlation),
            "systematic_scale": float(self.systematic_scale),
            "profile": self.profile,
            "statistical_fraction": self.statistical_fraction,
            "nuisance_components": [dict(item) for item in self.nuisance_components],
        }


@dataclass(frozen=True)
class MeasurementSpec:
    measurement_id: str
    suite_id: str
    split: SplitName
    support: SelectionSpec
    observables: Sequence[ObservableSpec] = field(default_factory=tuple)
    normalization: NormalizationSpec = field(default_factory=NormalizationSpec)
    projectile: Mapping[str, Any] = field(default_factory=dict)
    target: Mapping[str, Any] = field(default_factory=dict)
    beam: Mapping[str, Any] = field(default_factory=dict)
    truth_sample_id: str | None = None
    uncertainty: UncertaintySpec = field(default_factory=UncertaintySpec)
    weight: float = 1.0
    tags: Sequence[str] = field(default_factory=tuple)
    allow_empty: bool | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "format": "mockexp_measurement_v1",
            "measurement_id": self.measurement_id,
            "suite_id": self.suite_id,
            "split": self.split,
            "truth_sample_id": self.truth_sample_id,
            "projectile": dict(self.projectile),
            "beam": dict(self.beam),
            "target": dict(self.target),
            "support": self.support.to_dict(),
            "observables": [observable.to_dict() for observable in self.observables],
            "normalization": self.normalization.to_dict(),
            "uncertainty": self.uncertainty.to_dict(),
            "weight": float(self.weight),
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class InputSampleSpec:
    sample_id: str
    h5_path: Path | None = None
    h5_split: str = "train"
    events_path: Path | None = None
    particles_path: Path | None = None
    generator: str | None = None
    generator_tune: str | None = None
    flux_id: str | None = None
    target_label: str | None = None
    allow_legacy_h5: bool = True
    event_weight_dataset: str | None = None
    verify_hash: bool = False


@dataclass(frozen=True)
class GeneratorConfig:
    dataset_id: str
    dataset_version: int = 1
    output_format: str = "mockexp_histogram_dataset_v1"
    beam_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    event_weight_column: str = "event_weight"
    rate_weight_column: str = "total_xsec_weight"
    allow_empty_measurements: bool = True
    min_selected_events: int = 0
    overflow_warning_fraction: float = 0.05
    overwrite: bool = False
    allow_model_specific_metadata: bool = False
    skip_invalid_sampled_energy_absolute: bool = True
    include_measurement_families: Sequence[str] = field(default_factory=tuple)
    exclude_measurement_families: Sequence[str] = field(default_factory=tuple)
    dataset_metadata: Mapping[str, Any] = field(default_factory=dict)
    notes: Sequence[str] = field(default_factory=tuple)
    units: Mapping[str, str] = field(
        default_factory=lambda: {
            "energy": "GeV",
            "momentum": "GeV",
            "angle": "rad",
        }
    )


def dataclass_to_plain(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {key: dataclass_to_plain(item) for key, item in asdict(value).items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): dataclass_to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [dataclass_to_plain(item) for item in value]
    return value
