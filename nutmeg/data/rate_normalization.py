from __future__ import annotations

import glob
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from xml.etree import ElementTree as ET

import numpy as np

EPS_RATE = 1.0e-300


@dataclass(frozen=True)
class SplineCurve:
    name: str
    energy: np.ndarray
    xsec: np.ndarray


@dataclass
class SplineXSecTable:
    curves: list[SplineCurve]
    paths: list[str]
    tune_names: list[str]
    use_log_energy: bool
    name_regexes: list[str]

    def __post_init__(self) -> None:
        if not self.curves:
            raise ValueError("spline table requires at least one selected curve")
        for curve in self.curves:
            if curve.energy.ndim != 1 or curve.xsec.ndim != 1 or curve.energy.shape != curve.xsec.shape:
                raise ValueError(f"malformed spline curve {curve.name!r}")
            if curve.energy.size < 2:
                raise ValueError(f"spline curve {curve.name!r} has fewer than two knots")
            if not np.all(np.diff(curve.energy) > 0.0):
                raise ValueError(f"spline curve {curve.name!r} has non-increasing energy knots")

    @property
    def selected_count(self) -> int:
        return len(self.curves)

    @property
    def energy_min(self) -> float:
        return max(float(curve.energy[0]) for curve in self.curves)

    @property
    def energy_max(self) -> float:
        return min(float(curve.energy[-1]) for curve in self.curves)

    def xsec_at(self, energy: np.ndarray | float) -> np.ndarray:
        energy_arr = np.asarray(energy, dtype=np.float64)
        if np.any(~np.isfinite(energy_arr)):
            raise ValueError("spline evaluation energy contains non-finite values")
        if np.any(energy_arr < self.energy_min) or np.any(energy_arr > self.energy_max):
            raise ValueError(
                f"requested energy outside common spline range "
                f"[{self.energy_min:.8g}, {self.energy_max:.8g}] GeV"
            )
        out = np.zeros_like(energy_arr, dtype=np.float64)
        if self.use_log_energy:
            eval_x = np.log(np.maximum(energy_arr, np.finfo(np.float64).tiny))
            for curve in self.curves:
                out += np.interp(eval_x, np.log(curve.energy), curve.xsec)
        else:
            for curve in self.curves:
                out += np.interp(energy_arr, curve.energy, curve.xsec)
        return out

    def integrate(
        self,
        energy_lo: float,
        energy_hi: float,
        *,
        measure_density: Callable[[np.ndarray], np.ndarray],
        n_points: int = 256,
    ) -> float:
        if not energy_hi > energy_lo:
            raise ValueError(f"invalid energy bounds [{energy_lo}, {energy_hi}]")
        nodes, weights = np.polynomial.legendre.leggauss(max(int(n_points), 2))
        mid = 0.5 * (float(energy_lo) + float(energy_hi))
        half_width = 0.5 * (float(energy_hi) - float(energy_lo))
        energies = mid + half_width * nodes
        values = self.xsec_at(energies) * measure_density(energies)
        integral = half_width * float(np.dot(weights, values))
        if not math.isfinite(integral) or integral <= 0.0:
            raise ValueError(f"spline integral is not positive and finite: {integral}")
        return integral

    def metadata(self) -> dict[str, Any]:
        names = [curve.name for curve in self.curves]
        return {
            "spline_xml_paths": list(self.paths),
            "spline_tune_names": list(self.tune_names),
            "spline_use_log_energy": bool(self.use_log_energy),
            "spline_name_regexes": list(self.name_regexes),
            "spline_selected_count": len(self.curves),
            "spline_selected_names_preview": names[:8] + names[-8:] if len(names) > 16 else names,
            "spline_common_energy_range_GeV": [self.energy_min, self.energy_max],
        }


def load_spline_xsec_table(
    paths: Sequence[str | Path],
    *,
    name_regexes: Sequence[str],
    use_log_energy: bool | None = None,
) -> SplineXSecTable:
    compiled = [re.compile(pattern) for pattern in name_regexes]
    if not compiled:
        raise ValueError("at least one spline name regex is required")
    selected: list[SplineCurve] = []
    tune_names: list[str] = []
    resolved_paths: list[str] = []
    detected_use_log: bool | None = None
    for item in paths:
        path = Path(item).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)
        resolved_paths.append(str(path))
        root = ET.parse(path).getroot()
        if detected_use_log is None:
            detected_use_log = str(root.attrib.get("uselog", "0")).strip() in {"1", "true", "True"}
        for tune in root.findall(".//genie_tune"):
            tune_name = str(tune.attrib.get("name", ""))
            if tune_name and tune_name not in tune_names:
                tune_names.append(tune_name)
        for spline in root.findall(".//spline"):
            name = str(spline.attrib.get("name", ""))
            if not all(pattern.search(name) for pattern in compiled):
                continue
            energy: list[float] = []
            xsec: list[float] = []
            for knot in spline.findall("knot"):
                e_node = knot.find("E")
                x_node = knot.find("xsec")
                if e_node is None or x_node is None or e_node.text is None or x_node.text is None:
                    continue
                energy.append(float(e_node.text.strip()))
                xsec.append(float(x_node.text.strip()))
            if energy:
                selected.append(
                    SplineCurve(
                        name=name,
                        energy=np.asarray(energy, dtype=np.float64),
                        xsec=np.asarray(xsec, dtype=np.float64),
                    )
                )
    if not selected:
        raise ValueError(f"no spline curves matched all requested regexes {list(name_regexes)} in {resolved_paths}")
    return SplineXSecTable(
        curves=selected,
        paths=resolved_paths,
        tune_names=tune_names,
        use_log_energy=bool(detected_use_log if use_log_energy is None else use_log_energy),
        name_regexes=[str(pattern) for pattern in name_regexes],
    )


def load_group_spline_xsec_table(group: Mapping[str, Any], source: Mapping[str, Any] | None = None) -> SplineXSecTable:
    """Load the calibrated total cross-section spline for one rate group."""
    source = _normalization_source(group) if source is None else source
    if source is None:
        raise ValueError("spline_xsec event weights require absolute_normalization or normalization_source")
    kind = str(source.get("source", source.get("kind", "spline_xml_absolute")) or "spline_xml_absolute")
    if kind != "spline_xml_absolute":
        raise ValueError(f"spline_xsec event weights require spline_xml_absolute normalization, got {kind!r}")
    paths = _string_list(source, "spline_xml", aliases=("spline_xmls", "paths", "path"))
    regexes = _string_list(source, "spline_name_regexes", aliases=("spline_name_regex", "name_regexes", "name_regex"))
    if not regexes:
        regexes = _default_spline_regexes(group)
    use_log_raw = source.get("use_log_energy")
    use_log_energy = None if use_log_raw is None else bool(use_log_raw)
    return load_spline_xsec_table(paths, name_regexes=regexes, use_log_energy=use_log_energy)


def rate_flux_values(group: Mapping[str, Any], energies: np.ndarray) -> np.ndarray:
    return _flux_values(group, energies)


def materialize_normalization_sources(payload: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    groups = [dict(group) for group in out.get("groups", [])]
    rows = _normalization_rows(out.get("normalization", []) or [])
    auto_group_ids: set[int] = set()
    auto_rows: list[dict[str, Any]] = []
    for group in groups:
        source = _normalization_source(group)
        if source is None:
            continue
        existing = _resolved_row_for_group(rows, group)
        if existing is not None:
            group["absolute_calibrated"] = True
            group["absolute_normalization_mode"] = str(existing.get("mode", "integral_anchor"))
            continue
        row = _resolve_group_normalization(group, source)
        group["absolute_calibrated"] = True
        group["absolute_normalization_mode"] = str(row.get("mode", "integral_anchor"))
        auto_group_ids.add(int(row["group_id"]))
        auto_rows.append(row)
    if auto_rows:
        rows = [row for row in rows if int(row.get("group_id", row.get("norm_group_id", -1))) not in auto_group_ids]
        out["normalization"] = rows + auto_rows
    elif rows:
        out["normalization"] = rows
    out["groups"] = groups
    return out


def _resolved_row_for_group(rows: Sequence[Mapping[str, Any]], group: Mapping[str, Any]) -> Mapping[str, Any] | None:
    group_id = int(group["group_id"])
    for row in rows:
        if int(row.get("group_id", row.get("norm_group_id", -1))) != group_id:
            continue
        target = row.get("integral_target")
        log_target = row.get("log_integral_target")
        if target is None and log_target is None:
            continue
        target_ok = target is None or (math.isfinite(float(target)) and float(target) > 0.0)
        log_ok = log_target is None or math.isfinite(float(log_target))
        if bool(row.get("absolute_calibrated", False)) and target_ok and log_ok:
            return row
    return None


def _normalization_source(group: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for key in ("absolute_normalization", "normalization_source"):
        value = group.get(key)
        if value is None:
            continue
        if not isinstance(value, Mapping):
            raise ValueError(f"rate group {group.get('name', group.get('group_id'))} {key} must be a mapping")
        return value
    return None


def _resolve_group_normalization(group: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(source.get("source", source.get("kind", "spline_xml_absolute")) or "spline_xml_absolute")
    if kind == "spline_xml_absolute":
        try:
            return _spline_normalization_row(group, source)
        except Exception as exc:
            fallback = source.get("fallback")
            if fallback is None:
                raise
            if not isinstance(fallback, Mapping):
                raise ValueError("absolute_normalization.fallback must be a mapping") from exc
            row = _gst_xsec_normalization_row(group, fallback)
            row["source"] = f"{row['source']};primary_spline_error={type(exc).__name__}:{exc}"
            return row
    if kind in {"gst_xsec_sampled_absolute", "gst_xsec_fallback"}:
        return _gst_xsec_normalization_row(group, source)
    raise ValueError(f"unsupported absolute normalization source {kind!r}")


def _spline_normalization_row(group: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    paths = _string_list(source, "spline_xml", aliases=("spline_xmls", "paths", "path"))
    regexes = _string_list(source, "spline_name_regexes", aliases=("spline_name_regex", "name_regexes", "name_regex"))
    if not regexes:
        regexes = _default_spline_regexes(group)
    use_log_raw = source.get("use_log_energy")
    use_log_energy = None if use_log_raw is None else bool(use_log_raw)
    table = load_spline_xsec_table(paths, name_regexes=regexes, use_log_energy=use_log_energy)
    energy_lo, energy_hi = _energy_bounds(group)
    n_points = int(source.get("integration_n_points", source.get("n_points", 256)) or 256)
    integral = table.integrate(
        energy_lo,
        energy_hi,
        measure_density=lambda energy: _flux_values(group, energy),
        n_points=n_points,
    )
    exposure = _integrate_flux(group, energy_lo, energy_hi, n_points=n_points)
    metadata = table.metadata()
    source_text = (
        "spline_xml_absolute:"
        f"paths={','.join(paths)};"
        f"regexes={','.join(regexes)};"
        f"energy_GeV=[{energy_lo:.8g},{energy_hi:.8g}];"
        f"selected={metadata['spline_selected_count']};"
        f"flux={_flux_label(group)}"
    )
    return _normalization_row(
        group,
        integral=integral,
        uncertainty_log=float(source.get("uncertainty_log", 0.0)),
        exposure=exposure,
        source=source_text,
    )


def _gst_xsec_normalization_row(group: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    paths = _gst_paths(source)
    if not paths:
        raise ValueError("GST XSec normalization fallback requires gst_files, gst_filelist, or gst_glob")
    max_files = source.get("max_files")
    if max_files is not None:
        paths = _evenly_spaced(paths, int(max_files))
    energy_lo, energy_hi = _energy_bounds(group)
    max_events = int(source.get("max_events", 250_000) or 250_000)
    energy, xsec = _read_gst_xsec_samples(
        paths,
        group,
        energy_lo=energy_lo,
        energy_hi=energy_hi,
        max_events=max_events,
        multiply_weight_branch=bool(source.get("multiply_weight_branch", False)),
    )
    n_bins = int(source.get("energy_bins", min(256, max(16, int(math.sqrt(max(len(energy), 1)))))) or 64)
    integral, rel_unc = _integrate_sampled_xsec(group, energy, xsec, energy_lo=energy_lo, energy_hi=energy_hi, n_bins=n_bins)
    exposure = _integrate_flux(group, energy_lo, energy_hi, n_points=max(n_bins, 16))
    source_text = (
        "gst_xsec_sampled_absolute:"
        f"files={len(paths)};"
        f"events={len(energy)};"
        f"energy_GeV=[{energy_lo:.8g},{energy_hi:.8g}];"
        f"bins={n_bins};"
        f"flux={_flux_label(group)}"
    )
    return _normalization_row(
        group,
        integral=integral,
        uncertainty_log=float(source.get("uncertainty_log", rel_unc)),
        exposure=exposure,
        source=source_text,
    )


def _normalization_row(
    group: Mapping[str, Any],
    *,
    integral: float,
    uncertainty_log: float,
    exposure: float,
    source: str,
) -> dict[str, Any]:
    integral = float(integral)
    if not math.isfinite(integral) or integral <= 0.0:
        raise ValueError(f"absolute normalization integral must be positive and finite, got {integral}")
    return {
        "group_id": int(group["group_id"]),
        "norm_group_id": int(group.get("norm_group_id", group["group_id"])),
        "mode": "integral_anchor",
        "integral_target": integral,
        "log_integral_target": float(math.log(max(integral, EPS_RATE))),
        "uncertainty_log": float(uncertainty_log),
        "weight": 1.0,
        "exposure": float(exposure),
        "observed_weight_sum": float("nan"),
        "absolute_calibrated": True,
        "source": source,
    }


def _read_gst_xsec_samples(
    paths: Sequence[Path],
    group: Mapping[str, Any],
    *,
    energy_lo: float,
    energy_hi: float,
    max_events: int,
    multiply_weight_branch: bool,
) -> tuple[np.ndarray, np.ndarray]:
    import uproot

    energies: list[np.ndarray] = []
    xsecs: list[np.ndarray] = []
    remaining = max(int(max_events), 1)
    for path in paths:
        if remaining <= 0:
            break
        with uproot.open(path) as handle:
            tree = handle["gst"]
            branches = ["Ev", "XSec"]
            if "Q2" in tree.keys():
                branches.append("Q2")
            if multiply_weight_branch and "wght" in tree.keys():
                branches.append("wght")
            arrays = {branch: tree[branch].array(library="np", entry_stop=remaining) for branch in branches}
        energy = np.asarray(arrays["Ev"], dtype=np.float64)
        value = np.asarray(arrays["XSec"], dtype=np.float64)
        if multiply_weight_branch and "wght" in arrays:
            value = value * np.asarray(arrays["wght"], dtype=np.float64)
        mask = (energy >= energy_lo) & (energy <= energy_hi) & np.isfinite(energy) & np.isfinite(value) & (value >= 0.0)
        if "Q2" in arrays:
            mask &= _q2_mask(np.asarray(arrays["Q2"], dtype=np.float64), group)
        if mask.any():
            energies.append(energy[mask])
            xsecs.append(value[mask])
            remaining -= int(mask.sum())
    if not energies:
        raise ValueError("no finite GST XSec samples survived the normalization selection")
    energy_all = np.concatenate(energies)
    xsec_all = np.concatenate(xsecs)
    if energy_all.size < 2:
        raise ValueError("GST XSec fallback requires at least two selected samples")
    return energy_all, xsec_all


def _integrate_sampled_xsec(
    group: Mapping[str, Any],
    energy: np.ndarray,
    xsec: np.ndarray,
    *,
    energy_lo: float,
    energy_hi: float,
    n_bins: int,
) -> tuple[float, float]:
    bins = np.linspace(float(energy_lo), float(energy_hi), max(int(n_bins), 2) + 1, dtype=np.float64)
    sums, _ = np.histogram(energy, bins=bins, weights=xsec)
    counts, _ = np.histogram(energy, bins=bins)
    active = counts > 0
    if int(active.sum()) < 2:
        raise ValueError("GST XSec fallback needs at least two populated energy bins")
    centers = 0.5 * (bins[:-1] + bins[1:])
    mean_xsec = sums[active] / counts[active]
    center_active = centers[active]
    eval_energy = np.concatenate([[energy_lo], center_active, [energy_hi]]).astype(np.float64)
    eval_xsec = np.interp(eval_energy, center_active, mean_xsec)
    values = eval_xsec * _flux_values(group, eval_energy)
    integral = float(_trapezoid(values, eval_energy))
    if not math.isfinite(integral) or integral <= 0.0:
        raise ValueError(f"sampled GST XSec integral is not positive and finite: {integral}")
    rel_unc = float(np.std(xsec, ddof=1) / max(math.sqrt(float(len(xsec))) * float(np.mean(xsec)), EPS_RATE)) if len(xsec) > 1 else float("nan")
    return integral, rel_unc


def _q2_mask(q2: np.ndarray, group: Mapping[str, Any]) -> np.ndarray:
    mask = np.ones(q2.shape, dtype=np.bool_)
    support = group.get("support", {}) or {}
    conditions = support.get("conditions", []) if isinstance(support, Mapping) else []
    for cond in conditions:
        if not isinstance(cond, Mapping):
            continue
        if str(cond.get("observable", "")).lower() != "q2":
            continue
        if "min" in cond:
            mask &= q2 >= float(cond["min"])
        if "max" in cond:
            mask &= q2 <= float(cond["max"])
    return mask


def _energy_bounds(group: Mapping[str, Any]) -> tuple[float, float]:
    domain = group.get("exposure_domain", {}) if isinstance(group.get("exposure_domain", {}), Mapping) else {}
    bounds = domain.get("bounds", {}) if isinstance(domain.get("bounds", {}), Mapping) else {}
    energy_bounds = bounds.get("projectile_energy_GeV")
    if energy_bounds is None:
        reference = group.get("reference", {}) if isinstance(group.get("reference", {}), Mapping) else {}
        energy_bounds = reference.get("projectile_energy_bounds_GeV")
    if energy_bounds is None or len(energy_bounds) != 2:
        raise ValueError("absolute normalization requires projectile_energy_GeV bounds")
    lo, hi = float(energy_bounds[0]), float(energy_bounds[1])
    if not hi > lo:
        raise ValueError(f"invalid projectile_energy_GeV bounds: {energy_bounds}")
    return lo, hi


def _flux_values(group: Mapping[str, Any], energies: np.ndarray) -> np.ndarray:
    flux = group.get("flux", {}) or {}
    kind = str(flux.get("kind", "uniform") or "uniform") if isinstance(flux, Mapping) else "uniform"
    params = flux.get("params", {}) if isinstance(flux, Mapping) and isinstance(flux.get("params", {}), Mapping) else {}
    if kind in {"uniform", "flat"}:
        return np.full_like(energies, float(params.get("value", 1.0)), dtype=np.float64)
    if kind == "power_law":
        power = float(params.get("power", 0.0))
        reference = float(params.get("reference_GeV", 1.0))
        return np.power(np.clip(energies / max(reference, 1.0e-12), 1.0e-12, None), power)
    raise ValueError(f"unsupported rate flux.kind={kind!r}; materialize explicit normalization rows instead")


def _integrate_flux(group: Mapping[str, Any], energy_lo: float, energy_hi: float, *, n_points: int) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(max(int(n_points), 2))
    mid = 0.5 * (float(energy_lo) + float(energy_hi))
    half_width = 0.5 * (float(energy_hi) - float(energy_lo))
    energies = mid + half_width * nodes
    return half_width * float(np.dot(weights, _flux_values(group, energies)))


def _flux_label(group: Mapping[str, Any]) -> str:
    flux = group.get("flux", {}) if isinstance(group.get("flux", {}), Mapping) else {}
    return f"{flux.get('kind', 'uniform')}:{flux.get('params', {})}"


def _default_spline_regexes(group: Mapping[str, Any]) -> list[str]:
    regexes: list[str] = []
    if "projectile_pdg" in group:
        regexes.append(rf"nu:{int(group['projectile_pdg'])};")
    if "target_pdg_or_code" in group:
        regexes.append(rf"tgt:{int(group['target_pdg_or_code'])};")
    if not regexes:
        raise ValueError("spline normalization needs spline_name_regexes or projectile/target ids")
    return regexes


def _string_list(source: Mapping[str, Any], key: str, *, aliases: Sequence[str] = ()) -> list[str]:
    value = source.get(key)
    for alias in aliases:
        if value is None:
            value = source.get(alias)
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    if isinstance(value, Sequence):
        return [str(item) for item in value]
    raise ValueError(f"{key} must be a string or list of strings")


def _normalization_rows(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [dict(value)]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [dict(row) for row in value]
    raise ValueError("rate normalization entries must be a mapping or list of mappings")


def _gst_paths(source: Mapping[str, Any]) -> list[Path]:
    paths: list[Path] = []
    for item in _string_list(source, "gst_files", aliases=("gst",)):
        paths.append(Path(item).expanduser())
    for filelist in _string_list(source, "gst_filelist", aliases=("gst_filelists",)):
        with Path(filelist).expanduser().open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    paths.append(Path(stripped).expanduser())
    for pattern in _string_list(source, "gst_glob", aliases=("gst_globs",)):
        paths.extend(Path(item).expanduser() for item in glob.glob(pattern))
    return sorted(dict.fromkeys(paths))


def _evenly_spaced(paths: Sequence[Path], max_count: int) -> list[Path]:
    if max_count <= 0 or len(paths) <= max_count:
        return list(paths)
    indices = np.linspace(0, len(paths) - 1, max_count, dtype=int)
    return [paths[int(index)] for index in indices]


def _trapezoid(values: np.ndarray, coordinates: np.ndarray) -> float:
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(values, coordinates))
    return float(np.trapz(values, coordinates))
