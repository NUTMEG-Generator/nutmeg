from __future__ import annotations

from typing import Any

import numpy as np

from .histogramming import HistogramRaw
from .schema import MeasurementSpec, NormalizationSpec, UncertaintySpec


def build_uncertainty_arrays(
    raw: HistogramRaw,
    values: np.ndarray,
    normalization: NormalizationSpec,
    spec: UncertaintySpec,
    *,
    measurement: MeasurementSpec | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {
        "kind": spec.kind,
        "covariance": None,
        "stat_unc": None,
        "syst_unc": None,
        "systematic_scale": float(spec.systematic_scale),
    }
    if spec.kind == "none":
        return arrays, metadata

    flat_values = np.asarray(values, dtype=np.float64).reshape(-1)
    if spec.kind == "poisson":
        variance = _poisson_variance(raw, normalization).reshape(-1)
        stat = np.sqrt(np.maximum(variance, 0.0)).reshape(values.shape)
        arrays["stat_unc"] = stat
        metadata["stat_unc"] = "stat_unc"
        covariance = np.diag(np.asarray(variance, dtype=np.float64))
    elif spec.kind == "fractional":
        frac = float(0.0 if spec.fractional is None else spec.fractional)
        variance = np.square(frac * flat_values)
        syst = np.abs(frac * np.asarray(values, dtype=np.float64))
        arrays["syst_unc"] = syst
        metadata["syst_unc"] = "syst_unc"
        metadata["fractional"] = frac
        covariance = np.diag(np.asarray(variance, dtype=np.float64))
    elif spec.kind == "experimental":
        stat_variance = _poisson_variance(raw, normalization).reshape(-1)
        stat_covariance = np.diag(stat_variance)
        stat = np.sqrt(np.maximum(stat_variance, 0.0)).reshape(values.shape)
        arrays["stat_unc"] = stat
        metadata["stat_unc"] = "stat_unc"
        syst_covariance, components, shifts, component_metadata = _experimental_systematic_covariance(
            raw,
            values,
            normalization,
            spec,
            measurement,
        )
        syst = np.sqrt(np.maximum(np.diag(syst_covariance), 0.0)).reshape(values.shape)
        arrays["syst_unc"] = syst
        metadata["syst_unc"] = "syst_unc"
        metadata["profile"] = "experimental_neutrino_v1"
        metadata["components"] = component_metadata
        covariance = stat_covariance + syst_covariance
        if spec.include_covariance:
            arrays["covariance_stat"] = stat_covariance
            arrays["covariance_syst"] = syst_covariance
            for name, component_covariance in components.items():
                arrays[f"covariance_{name}"] = component_covariance
            for name, shift in shifts.items():
                arrays[f"shift_{name}"] = shift.reshape(values.shape)
            for entry in component_metadata:
                if entry["name"] in shifts:
                    entry["shift"] = f"shift_{entry['name']}"
    elif spec.kind == "electron_scattering":
        stat_covariance, stat = _electron_statistical_covariance(raw, values, normalization, spec)
        arrays["stat_unc"] = stat
        metadata["stat_unc"] = "stat_unc"
        syst_covariance, components, shifts, component_metadata = (
            _configured_systematic_covariance(raw, values, normalization, spec)
        )
        arrays["syst_unc"] = np.sqrt(np.maximum(np.diag(syst_covariance), 0.0)).reshape(
            values.shape
        )
        metadata["syst_unc"] = "syst_unc"
        metadata["profile"] = spec.profile or "electron_scattering_mock_v1"
        metadata["components"] = component_metadata
        covariance = stat_covariance + syst_covariance
        if spec.include_covariance:
            arrays["covariance_stat"] = stat_covariance
            arrays["covariance_syst"] = syst_covariance
            for name, component_covariance in components.items():
                arrays[f"covariance_{name}"] = component_covariance
            for name, shift in shifts.items():
                arrays[f"shift_{name}"] = shift.reshape(values.shape)
            for entry in component_metadata:
                if entry["name"] in shifts:
                    entry["shift"] = f"shift_{entry['name']}"
    else:
        raise ValueError(f"unsupported uncertainty mode: {spec.kind}")

    if spec.include_covariance:
        arrays["covariance"] = covariance
        metadata["covariance"] = "covariance"
        if spec.include_correlation:
            arrays["correlation"] = covariance_to_correlation(covariance)
            metadata["correlation"] = "correlation"
    return arrays, metadata


def _electron_statistical_covariance(
    raw: HistogramRaw,
    values: np.ndarray,
    normalization: NormalizationSpec,
    spec: UncertaintySpec,
) -> tuple[np.ndarray, np.ndarray]:
    if spec.statistical_fraction is None:
        variance = _poisson_variance(raw, normalization).reshape(-1)
    else:
        fraction = max(float(spec.statistical_fraction), 0.0)
        variance = np.square(fraction * _safe_value_scale(np.asarray(values).reshape(-1)))
    covariance = np.diag(np.asarray(variance, dtype=np.float64))
    if normalization.kind == "shape":
        covariance = _project_shape_covariance(covariance, np.asarray(values).reshape(-1))
    stat = np.sqrt(np.maximum(np.diag(covariance), 0.0)).reshape(values.shape)
    return covariance, stat


def _configured_systematic_covariance(
    raw: HistogramRaw,
    values: np.ndarray,
    normalization: NormalizationSpec,
    spec: UncertaintySpec,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    flat_values = np.asarray(values, dtype=np.float64).reshape(-1)
    safe_values = _safe_value_scale(flat_values)
    coords = _bin_coordinates(raw)
    scale = max(float(spec.systematic_scale), 0.0)
    components: dict[str, np.ndarray] = {}
    shifts: dict[str, np.ndarray] = {}
    metadata: list[dict[str, Any]] = []
    allowed_models = {"rank_one", "rbf", "diagonal", "shape_tilt"}

    for raw_component in spec.nuisance_components:
        component = dict(raw_component)
        name = str(component.get("name") or "").strip()
        if not name:
            raise ValueError("electron-scattering nuisance component is missing a name")
        if name in components:
            raise ValueError(f"duplicate electron-scattering nuisance component {name!r}")
        fraction = max(float(component.get("fractional", 0.0)), 0.0) * scale
        model = str(component.get("correlation", "rank_one"))
        if model not in allowed_models:
            raise ValueError(
                f"electron-scattering nuisance {name!r} has unsupported correlation {model!r}"
            )
        if model == "rank_one":
            shift = fraction * flat_values
            covariance = np.outer(shift, shift)
            shifts[name] = shift
        elif model == "rbf":
            length_scale = max(float(component.get("length_scale", 0.35)), 1.0e-6)
            amplitude = fraction * safe_values
            covariance = np.outer(amplitude, amplitude) * _rbf_correlation(
                coords, length_scale
            )
            component["length_scale"] = length_scale
        elif model == "shape_tilt":
            templates = _shape_templates(coords)
            template = templates[0] if templates else np.zeros_like(flat_values)
            shift = fraction * flat_values * template
            covariance = np.outer(shift, shift)
            shifts[name] = shift
        else:
            covariance = np.diag(np.square(fraction * safe_values))
        if normalization.kind == "shape":
            covariance = _project_shape_covariance(covariance, flat_values)
            if name in shifts:
                shifts[name] = _project_shape_shift(shifts[name], flat_values)
        components[name] = covariance
        metadata.append(
            {
                "name": name,
                "fractional_scale": fraction,
                "correlation_model": model,
                "length_scale": component.get("length_scale") if model == "rbf" else None,
                "description": str(component.get("description") or "mock nuisance component"),
                "source": component.get("source"),
            }
        )

    covariance = np.zeros((flat_values.size, flat_values.size), dtype=np.float64)
    for component_covariance in components.values():
        covariance += component_covariance
    return covariance, components, shifts, metadata


def _project_shape_covariance(covariance: np.ndarray, values: np.ndarray) -> np.ndarray:
    flat_values = np.asarray(values, dtype=np.float64).reshape(-1)
    total = float(np.sum(flat_values))
    if total <= 0.0:
        return np.zeros_like(covariance, dtype=np.float64)
    probability = flat_values / total
    projection = np.eye(flat_values.size, dtype=np.float64) - probability[:, None]
    transformed = projection @ np.asarray(covariance, dtype=np.float64) @ projection.T
    return 0.5 * (transformed + transformed.T)


def _project_shape_shift(shift: np.ndarray, values: np.ndarray) -> np.ndarray:
    flat_values = np.asarray(values, dtype=np.float64).reshape(-1)
    total = float(np.sum(flat_values))
    if total <= 0.0:
        return np.zeros_like(shift, dtype=np.float64)
    probability = flat_values / total
    projection = np.eye(flat_values.size, dtype=np.float64) - probability[:, None]
    return projection @ np.asarray(shift, dtype=np.float64).reshape(-1)


def _poisson_variance(raw: HistogramRaw, normalization: NormalizationSpec) -> np.ndarray:
    if normalization.kind == "shape":
        total = float(raw.sumw.sum())
        return raw.sumw2 / (total * total) if total > 0.0 else np.zeros_like(raw.sumw2)
    if normalization.kind == "count":
        return raw.entries.astype(np.float64)
    return raw.sumw2.astype(np.float64)


def _experimental_systematic_covariance(
    raw: HistogramRaw,
    values: np.ndarray,
    normalization: NormalizationSpec,
    spec: UncertaintySpec,
    measurement: MeasurementSpec | None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, Any]]]:
    flat_values = np.asarray(values, dtype=np.float64).reshape(-1)
    n_bins = flat_values.size
    scale = max(float(spec.systematic_scale), 0.0)
    fractions = _experimental_fractions(normalization, measurement, scale)
    coords = _bin_coordinates(raw)
    safe_values = _safe_value_scale(flat_values)

    components: dict[str, np.ndarray] = {}
    shifts: dict[str, np.ndarray] = {}
    metadata: list[dict[str, Any]] = []

    def add_rank_one(name: str, vector: np.ndarray, fraction: float, description: str) -> None:
        if fraction <= 0.0:
            return
        shifted = np.asarray(vector, dtype=np.float64).reshape(n_bins)
        covariance = np.outer(shifted, shifted)
        components[name] = covariance
        shifts[name] = shifted
        metadata.append(
            {
                "name": name,
                "fractional_scale": float(fraction),
                "correlation_model": "rank_one",
                "description": description,
            }
        )

    def add_smooth(name: str, fraction: float, length_scale: float, description: str) -> None:
        if fraction <= 0.0:
            return
        amp = fraction * safe_values
        covariance = np.outer(amp, amp) * _rbf_correlation(coords, length_scale)
        components[name] = covariance
        metadata.append(
            {
                "name": name,
                "fractional_scale": float(fraction),
                "correlation_model": "rbf",
                "length_scale": float(length_scale),
                "description": description,
            }
        )

    add_rank_one(
        "flux_norm",
        fractions["flux_norm"] * flat_values,
        fractions["flux_norm"],
        "beam flux and exposure normalization; mostly correlated across bins",
    )
    add_rank_one(
        "target_norm",
        fractions["target_norm"] * flat_values,
        fractions["target_norm"],
        "target counting and POT-like normalization uncertainty",
    )
    add_smooth(
        "flux_shape",
        fractions["flux_shape"],
        0.55,
        "smooth flux-shape variations across neighboring kinematic bins",
    )
    add_smooth(
        "detector_response",
        fractions["detector_response"],
        0.30,
        "detector efficiency, response, and unfolding-like migration uncertainty",
    )
    add_smooth(
        "interaction_fsi",
        fractions["interaction_fsi"],
        0.45,
        "interaction-model and final-state-interaction shape uncertainty",
    )

    for axis, template in enumerate(_shape_templates(coords)):
        add_rank_one(
            f"shape_tilt_axis{axis}",
            fractions["shape_tilt"] * flat_values * template,
            fractions["shape_tilt"],
            "anti-correlated shape deformation across the measured phase space",
        )

    local_sigma = fractions["local"] * safe_values
    if np.any(local_sigma > 0.0):
        components["local_residual"] = np.diag(np.square(local_sigma))
        metadata.append(
            {
                "name": "local_residual",
                "fractional_scale": float(fractions["local"]),
                "correlation_model": "diagonal",
                "description": "bin-local residual systematic and finite-control-sample uncertainty",
            }
        )

    covariance = np.zeros((n_bins, n_bins), dtype=np.float64)
    for component in components.values():
        covariance += component
    return covariance, components, shifts, metadata


def _experimental_fractions(
    normalization: NormalizationSpec,
    measurement: MeasurementSpec | None,
    scale: float,
) -> dict[str, float]:
    signal = ""
    observable_names: list[str] = []
    if measurement is not None:
        signal = str(measurement.support.signal).lower()
        observable_names = [observable.name.lower() for observable in measurement.observables]

    channel_factor = 1.0
    if any(token in signal for token in ("cc1pi", "pion", "ge2pi", "photon", "neutron")):
        channel_factor = 1.45
    elif any(token in signal for token in ("cc0pi", "qe", "proton")):
        channel_factor = 1.15
    if any("n_" in name or "topology" in name for name in observable_names):
        channel_factor = max(channel_factor, 1.35)
    if any(token in name for name in observable_names for token in ("pion", "photon", "neutron")):
        channel_factor = max(channel_factor, 1.45)

    if normalization.kind == "shape":
        fractions = {
            "flux_norm": 0.0,
            "target_norm": 0.0,
            "flux_shape": 0.040,
            "detector_response": 0.055,
            "interaction_fsi": 0.080 * channel_factor,
            "shape_tilt": 0.050 * channel_factor,
            "local": 0.030 * channel_factor,
        }
    else:
        fractions = {
            "flux_norm": 0.075,
            "target_norm": 0.022,
            "flux_shape": 0.050,
            "detector_response": 0.060,
            "interaction_fsi": 0.090 * channel_factor,
            "shape_tilt": 0.045 * channel_factor,
            "local": 0.030 * channel_factor,
        }
    return {key: value * scale for key, value in fractions.items()}


def _safe_value_scale(flat_values: np.ndarray) -> np.ndarray:
    values = np.abs(np.asarray(flat_values, dtype=np.float64))
    positive = values[(values > 0.0) & np.isfinite(values)]
    if positive.size == 0:
        return np.zeros_like(values)
    floor = 0.02 * float(np.median(positive))
    return np.where(values > 0.0, values, floor)


def _bin_coordinates(raw: HistogramRaw) -> np.ndarray:
    if not raw.bin_edges:
        return np.zeros((1, 1), dtype=np.float64)
    axes: list[np.ndarray] = []
    for edge in raw.bin_edges:
        centers = 0.5 * (np.asarray(edge[1:], dtype=np.float64) + np.asarray(edge[:-1], dtype=np.float64))
        span = float(centers[-1] - centers[0]) if centers.size > 1 else 0.0
        if span > 0.0:
            axes.append((centers - centers[0]) / span)
        else:
            axes.append(np.zeros_like(centers))
    meshes = np.meshgrid(*axes, indexing="ij")
    return np.stack([mesh.reshape(-1) for mesh in meshes], axis=-1)


def _shape_templates(coords: np.ndarray) -> list[np.ndarray]:
    if coords.size == 0:
        return []
    templates: list[np.ndarray] = []
    for axis in range(coords.shape[1]):
        vector = coords[:, axis] - float(np.mean(coords[:, axis]))
        norm = float(np.sqrt(np.mean(np.square(vector)))) if vector.size else 0.0
        if norm > 0.0:
            templates.append(vector / norm)
    if not templates and coords.shape[0] > 1:
        vector = np.linspace(-1.0, 1.0, coords.shape[0])
        templates.append(vector / float(np.sqrt(np.mean(np.square(vector)))))
    return templates


def _rbf_correlation(coords: np.ndarray, length_scale: float) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    if coords.shape[0] == 1:
        return np.ones((1, 1), dtype=np.float64)
    delta = coords[:, None, :] - coords[None, :, :]
    dist2 = np.sum(np.square(delta), axis=-1)
    length2 = max(float(length_scale) ** 2, 1e-12)
    return np.exp(-0.5 * dist2 / length2)


def covariance_to_correlation(covariance: np.ndarray) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=np.float64)
    diagonal = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denom = np.outer(diagonal, diagonal)
    out = np.zeros_like(covariance, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = covariance[valid] / denom[valid]
    return out
