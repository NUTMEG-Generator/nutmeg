from __future__ import annotations

import json
import math
import os
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .rate_contract import (
    RATE_SELECTION_DATASET_NAMES,
    validate_rate_contract,
)
from .rate_normalization import load_group_spline_xsec_table, rate_flux_values
from .selection import SELECTION_BOOL_KEYS, SELECTION_KEYS, SELECTION_LONG_KEYS
from .species_mapping import encoded_properties_for_pdgs, map_pdg_to_species_id
from .transforms import P4Stats, P4TransformConfig, transform_p4
from .vocab import (
    AllowedFinalSpecies,
    SpeciesTable,
    default_allowed_final_species,
    default_species_table,
)

NORMALIZATION_MODE_ID = {
    "none": 0,
    "frozen_offset": 1,
    "integral_anchor": 2,
    "poisson_exposure": 3,
}

BEAM_LEPTON_ABS_PDGS = {11, 12, 13, 14, 15, 16}


@dataclass(frozen=True)
class _ActiveRows:
    count: int
    dense: bool
    indices: Sequence[int] | np.ndarray | None = None

    def local_index(self, active_index: int) -> int:
        if active_index < 0 or active_index >= self.count:
            raise IndexError(active_index)
        if self.dense:
            return int(active_index)
        if self.indices is None:
            raise RuntimeError("sparse active rows require explicit indices")
        return int(self.indices[active_index])


def _serialize_int64_index_array(indices: Sequence[int] | np.ndarray) -> dict[str, Any]:
    array = indices if isinstance(indices, np.ndarray) and indices.dtype == np.int64 else np.asarray(indices, dtype=np.int64)
    if isinstance(array, np.memmap) and array.flags.c_contiguous:
        return {
            "kind": "memmap",
            "filename": str(array.filename),
            "dtype": array.dtype.str,
            "shape": tuple(int(dim) for dim in array.shape),
            "offset": int(array.offset),
        }
    return {"kind": "array", "array": array}


def _restore_int64_index_array(state: Mapping[str, Any]) -> np.ndarray:
    if state.get("kind") == "memmap":
        return np.memmap(
            state["filename"],
            dtype=np.dtype(state.get("dtype", np.dtype(np.int64).str)),
            mode="r",
            offset=int(state.get("offset", 0)),
            shape=tuple(int(dim) for dim in state["shape"]),
        )
    return np.asarray(state["array"], dtype=np.int64)


def _serialize_active_rows(
    rows: Sequence[_ActiveRows],
    event_indices_by_shard: Sequence[np.ndarray] | None,
) -> tuple[dict[str, Any], ...]:
    event_index_ids = {id(indices): shard_index for shard_index, indices in enumerate(event_indices_by_shard or ())}
    out: list[dict[str, Any]] = []
    for row in rows:
        if row.indices is None:
            indices_state = None
        elif id(row.indices) in event_index_ids:
            indices_state = {"kind": "event_indices_by_shard", "shard_index": event_index_ids[id(row.indices)]}
        else:
            indices_state = _serialize_int64_index_array(row.indices)
        out.append({"count": int(row.count), "dense": bool(row.dense), "indices": indices_state})
    return tuple(out)


def _restore_active_rows(
    rows_state: Sequence[Mapping[str, Any]],
    event_indices_by_shard: Sequence[np.ndarray] | None,
) -> list[_ActiveRows]:
    out: list[_ActiveRows] = []
    for row_state in rows_state:
        indices_state = row_state.get("indices")
        indices: np.ndarray | None
        if indices_state is None:
            indices = None
        elif indices_state.get("kind") == "event_indices_by_shard":
            if event_indices_by_shard is None:
                raise ValueError("active-row state references missing event_indices_by_shard")
            indices = event_indices_by_shard[int(indices_state["shard_index"])]
        else:
            indices = _restore_int64_index_array(indices_state)
        out.append(_ActiveRows(count=int(row_state["count"]), dense=bool(row_state["dense"]), indices=indices))
    return out


@dataclass(frozen=True)
class _H5RowPlan:
    unique_indices: np.ndarray
    inverse: np.ndarray


@dataclass(frozen=True)
class EffectiveRateContract:
    projectile_energy_ranges_GeV: tuple[tuple[float, float], ...]
    exclude_projectile_energy_ranges_GeV: tuple[tuple[float, float], ...]
    require_base_contract_hash: str | None = None
    require_base_contract_hashes: tuple[str, ...] = ()
    integration_n_points: int = 512
    require_spline_normalization: bool = True

    @property
    def enabled(self) -> bool:
        return bool(self.projectile_energy_ranges_GeV or self.exclude_projectile_energy_ranges_GeV)


@dataclass(frozen=True)
class ReferenceEnergySamplingConfig:
    mode: str = "fixed"
    random_mode: str = "log_energy"
    anchor_fraction: float = 1.0
    seed: int = 0
    include_endpoints: bool = True
    interval_space: str = "log"

    @property
    def enabled(self) -> bool:
        return self.mode != "fixed"


def normalize_effective_rate_contract(value: Mapping[str, Any] | None) -> EffectiveRateContract | None:
    if not value:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("rate.effective_contract must be a mapping")
    if not bool(value.get("enabled", False)):
        return None
    base_hashes = _normalize_string_tuple(
        value.get(
            "require_base_contract_hashes",
            value.get("base_contract_hashes"),
        ),
        "rate.effective_contract.require_base_contract_hashes",
    )
    single_base_hash = (
        None
        if value.get("require_base_contract_hash", value.get("base_contract_hash")) in {None, ""}
        else str(value.get("require_base_contract_hash", value.get("base_contract_hash")))
    )
    if single_base_hash is not None:
        base_hashes = tuple(dict.fromkeys((single_base_hash, *base_hashes)))
    contract = EffectiveRateContract(
        projectile_energy_ranges_GeV=_normalize_energy_ranges(
            value.get("projectile_energy_ranges_GeV"),
            "rate.effective_contract.projectile_energy_ranges_GeV",
        ),
        exclude_projectile_energy_ranges_GeV=_normalize_energy_ranges(
            value.get("exclude_projectile_energy_ranges_GeV"),
            "rate.effective_contract.exclude_projectile_energy_ranges_GeV",
        ),
        require_base_contract_hash=single_base_hash,
        require_base_contract_hashes=base_hashes,
        integration_n_points=max(int(value.get("integration_n_points", 512) or 512), 2),
        require_spline_normalization=bool(value.get("require_spline_normalization", True)),
    )
    if not contract.enabled:
        raise ValueError(
            "rate.effective_contract.enabled=true requires projectile_energy_ranges_GeV "
            "or exclude_projectile_energy_ranges_GeV"
        )
    return contract


def normalize_reference_energy_sampling_config(value: Any) -> ReferenceEnergySamplingConfig:
    if value is None or value is False or value == "":
        return ReferenceEnergySamplingConfig()
    if value is True:
        value = {"enabled": True}
    elif isinstance(value, str):
        value = {"mode": value}
    if not isinstance(value, Mapping):
        raise ValueError("rate.reference_energy_sampling must be a mapping, string, or boolean")

    enabled = value.get("enabled")
    raw_mode = value.get("mode")
    if raw_mode is None:
        raw_mode = "mixture" if enabled is True else "fixed"
    mode = str(raw_mode or "fixed").strip().lower()
    if mode in {"none", "disabled", "off"}:
        mode = "fixed"
    if mode in {"mixed", "anchor_mixture", "random_mixture"}:
        mode = "mixture"
    if mode in {"random_only", "dense_random"}:
        mode = "random"
    if enabled is False:
        mode = "fixed"
    if mode not in {"fixed", "mixture", "random"}:
        raise ValueError("rate.reference_energy_sampling.mode must be 'fixed', 'mixture', or 'random'")

    if mode == "fixed":
        anchor_fraction = 1.0
    elif mode == "random":
        anchor_fraction = float(value.get("anchor_fraction", 0.0) or 0.0)
    else:
        anchor_fraction = float(value.get("anchor_fraction", 0.25) or 0.0)
    if not (math.isfinite(anchor_fraction) and 0.0 <= anchor_fraction <= 1.0):
        raise ValueError("rate.reference_energy_sampling.anchor_fraction must be in [0, 1]")

    random_mode = str(value.get("random_mode", value.get("draw_mode", "log_energy")) or "log_energy").strip().lower()
    if random_mode in {"log", "log_uniform", "log-energy"}:
        random_mode = "log_energy"
    if random_mode in {"knot", "knots", "spline_knot", "spline_knots", "knot_interval", "knot_intervals"}:
        random_mode = "spline_knot_interval"
    if random_mode not in {"log_energy", "spline_knot_interval"}:
        raise ValueError("rate.reference_energy_sampling.random_mode must be 'log_energy' or 'spline_knot_interval'")

    interval_space = str(value.get("interval_space", value.get("knot_interval_space", "log")) or "log").strip().lower()
    if interval_space in {"loge", "log_energy"}:
        interval_space = "log"
    if interval_space not in {"log", "linear"}:
        raise ValueError("rate.reference_energy_sampling.interval_space must be 'log' or 'linear'")

    return ReferenceEnergySamplingConfig(
        mode=mode,
        random_mode=random_mode,
        anchor_fraction=anchor_fraction,
        seed=int(value.get("seed", 0) or 0),
        include_endpoints=bool(value.get("include_endpoints", True)),
        interval_space=interval_space,
    )


def _normalize_string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        raise ValueError(f"{field_name} must be a string or list of strings")
    out: list[str] = []
    for item in values:
        text = str(item).strip()
        if text and text not in out:
            out.append(text)
    return tuple(out)


def _normalize_energy_ranges(value: Any, field_name: str) -> tuple[tuple[float, float], ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of [low, high] pairs")
    ranges: list[tuple[float, float]] = []
    for index, item in enumerate(value):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"{field_name}[{index}] must be a [low, high] pair")
        lo = float(item[0])
        hi = float(item[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"{field_name}[{index}] has invalid bounds: {item!r}")
        ranges.append((lo, hi))
    return tuple(ranges)


def _decode_attr(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def _map_pdg(values: np.ndarray, species: SpeciesTable) -> np.ndarray:
    return map_pdg_to_species_id(values, species)


def _beam_slot(initial_pdg: np.ndarray, initial_mask: np.ndarray) -> np.ndarray:
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_mask = np.asarray(initial_mask, dtype=np.bool_)
    active = initial_mask & (initial_pdg != 0)
    beam = active & np.isin(np.abs(initial_pdg), list(BEAM_LEPTON_ABS_PDGS))
    has_beam = beam.any(axis=1)
    first_active = np.argmax(active, axis=1)
    beam_idx = np.argmax(beam, axis=1)
    return np.where(has_beam, beam_idx, first_active).astype(np.int64, copy=False)


def _projectile_energy_from_initial_arrays(
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
) -> np.ndarray:
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_p4 = np.asarray(initial_p4, dtype=np.float64)
    initial_mask = np.asarray(initial_mask, dtype=np.bool_)
    idx = _beam_slot(initial_pdg, initial_mask)
    return initial_p4[np.arange(initial_p4.shape[0]), idx, 0].astype(np.float64, copy=False)


def _projectile_energy_and_axis_from_initial_arrays(
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_p4 = np.asarray(initial_p4, dtype=np.float64)
    initial_mask = np.asarray(initial_mask, dtype=np.bool_)
    idx = _beam_slot(initial_pdg, initial_mask)
    rows = np.arange(initial_p4.shape[0])
    energy = initial_p4[rows, idx, 0].astype(np.float64, copy=False)
    p3 = initial_p4[rows, idx, 1:4].astype(np.float64, copy=False)
    norm = np.linalg.norm(p3, axis=1)
    axis = np.zeros_like(p3)
    nonzero = norm > 0.0
    axis[nonzero] = p3[nonzero] / norm[nonzero, None]
    axis[~nonzero, 2] = 1.0
    return energy, axis


def _lepton_kappa_from_arrays(
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
    lepton_p4: np.ndarray,
    lepton_mask: np.ndarray,
    *,
    epsilon: float = 1.0e-6,
    variables: str = "e_costheta",
    target_mass_GeV: float = 0.9382720813,
    w_min_GeV: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-event kappa from the slot-0 scattered lepton.

    The legacy ``e_costheta`` coordinates are ``(E_lepton / E_projectile,
    cos(theta_lepton))``.  ``bounded_q2`` coordinates are
    ``(omega / (E_projectile - m_lepton), q2_frac)``, where ``q2_frac`` is the
    fractional location inside the physically allowed Q2 interval at fixed
    omega.  The bounded coordinates match the leptonic distinguished-flow
    support and avoid snapping physical events onto unphysical e/c cell centers.
    """
    key = str(variables or "e_costheta").strip().lower()
    if key in {"ecostheta", "e_cos_theta", "e_costheta", "e_cos", "energy_costheta"}:
        key = "e_costheta"
    if key in {"bounded_q2", "leptonic_bounded_q2", "omega_q2", "omega_q2_frac"}:
        key = "bounded_q2"
    if key not in {"e_costheta", "bounded_q2"}:
        raise ValueError("kappa variables must be 'e_costheta' or 'bounded_q2'")
    energy, axis = _projectile_energy_and_axis_from_initial_arrays(initial_pdg, initial_p4, initial_mask)
    lepton_p4 = np.asarray(lepton_p4, dtype=np.float64)
    lepton_mask = np.asarray(lepton_mask, dtype=np.bool_).reshape(-1)
    lepton_energy = lepton_p4[:, 0]
    lepton_p3 = lepton_p4[:, 1:4]
    lepton_p = np.linalg.norm(lepton_p3, axis=1)
    mass2 = np.maximum(lepton_energy * lepton_energy - lepton_p * lepton_p, 0.0)
    mass = np.sqrt(mass2)
    valid = (
        lepton_mask
        & np.isfinite(lepton_energy)
        & np.isfinite(lepton_p3).all(axis=1)
        & np.isfinite(energy)
        & (lepton_energy > 0.0)
        & (energy > 0.0)
    )
    safe_energy = np.where(energy > 0.0, energy, 1.0)
    e = np.clip(lepton_energy / safe_energy, float(epsilon), 1.0)
    safe_p = np.where(lepton_p > 0.0, lepton_p, 1.0)
    cos = np.clip((lepton_p3 * axis).sum(axis=1) / safe_p, -1.0, 1.0)
    cos = np.where(lepton_p > 0.0, cos, 1.0)
    if key == "bounded_q2":
        projectile_p = np.linalg.norm(initial_p4[:, :, 1:4], axis=2)
        abs_pdg = np.abs(np.asarray(initial_pdg))
        beam_mask = np.isin(abs_pdg, list(BEAM_LEPTON_ABS_PDGS)) & np.asarray(initial_mask, dtype=np.bool_)
        first_active = np.argmax(np.asarray(initial_mask, dtype=np.int64), axis=1)
        beam_idx = np.argmax(beam_mask.astype(np.int64), axis=1)
        idx = np.where(beam_mask.any(axis=1), beam_idx, first_active)
        rows = np.arange(initial_p4.shape[0])
        p_beam = projectile_p[rows, idx]
        omega = energy - lepton_energy
        omega_max = np.maximum(energy - mass, float(epsilon))
        omega_upper = np.maximum(omega_max - float(epsilon), float(epsilon))
        omega = np.minimum(np.maximum(omega, float(epsilon)), omega_upper)
        omega_frac = np.clip(omega / omega_max, float(epsilon), 1.0 - float(epsilon))
        q2 = p_beam * p_beam + lepton_p * lepton_p - 2.0 * p_beam * lepton_p * cos - omega * omega
        q2_theta_min = (p_beam - lepton_p) ** 2 - omega * omega
        q2_theta_max = (p_beam + lepton_p) ** 2 - omega * omega
        q2_min = np.maximum(q2_theta_min, 0.0)
        q2_w_max = float(target_mass_GeV) ** 2 + 2.0 * float(target_mass_GeV) * omega - float(w_min_GeV) ** 2
        q2_max = np.maximum(np.minimum(q2_theta_max, q2_w_max), q2_min + float(epsilon))
        q2_frac = np.clip((q2 - q2_min) / np.maximum(q2_max - q2_min, float(epsilon)), float(epsilon), 1.0 - float(epsilon))
        valid = valid & np.isfinite(q2) & np.isfinite(q2_frac) & (omega > 0.0) & (q2 >= q2_min - 1.0e-5) & (q2 <= q2_max + 1.0e-5)
        kappa = np.stack((omega_frac, q2_frac), axis=1).astype(np.float32, copy=False)
    else:
        kappa = np.stack((e, cos), axis=1).astype(np.float32, copy=False)
    kappa[~valid] = 0.0
    return kappa, valid


def _set_projectile_energy(
    initial_pdg: torch.Tensor,
    initial_p4: torch.Tensor,
    initial_mask: torch.Tensor,
    new_energy: np.ndarray,
) -> torch.Tensor:
    out = initial_p4.clone()
    pdg_np = initial_pdg.detach().cpu().numpy().astype(np.int64, copy=False)
    mask_np = initial_mask.detach().cpu().numpy().astype(np.bool_, copy=False)
    p4_np = initial_p4.detach().cpu().numpy().astype(np.float64, copy=True)
    idx = _beam_slot(pdg_np, mask_np)
    rows = np.arange(p4_np.shape[0])
    old_p3 = p4_np[rows, idx, 1:4]
    old_energy = p4_np[rows, idx, 0]
    old_p = np.linalg.norm(old_p3, axis=1)
    mass2 = np.maximum(np.square(old_energy) - np.square(old_p), 0.0)
    direction = np.zeros_like(old_p3)
    nonzero = old_p > 0.0
    direction[nonzero] = old_p3[nonzero] / old_p[nonzero, None]
    direction[~nonzero, 2] = 1.0
    energy = np.asarray(new_energy, dtype=np.float64).reshape(-1)
    new_p = np.sqrt(np.maximum(np.square(energy) - mass2, 0.0))
    out[torch.arange(out.shape[0]), torch.as_tensor(idx, device=out.device), 0] = torch.as_tensor(
        energy,
        dtype=out.dtype,
        device=out.device,
    )
    out[torch.arange(out.shape[0]), torch.as_tensor(idx, device=out.device), 1:4] = torch.as_tensor(
        direction * new_p[:, None],
        dtype=out.dtype,
        device=out.device,
    )
    return out


def _intersect_intervals(
    first: Sequence[tuple[float, float]],
    second: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for lo_a, hi_a in first:
        for lo_b, hi_b in second:
            lo = max(float(lo_a), float(lo_b))
            hi = min(float(hi_a), float(hi_b))
            if hi > lo:
                out.append((lo, hi))
    return out


def _subtract_intervals(
    intervals: Sequence[tuple[float, float]],
    excluded: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    out = [(float(lo), float(hi)) for lo, hi in intervals if hi > lo]
    for ex_lo, ex_hi in excluded:
        next_out: list[tuple[float, float]] = []
        for lo, hi in out:
            if ex_hi <= lo or ex_lo >= hi:
                next_out.append((lo, hi))
                continue
            if ex_lo > lo:
                next_out.append((lo, min(ex_lo, hi)))
            if ex_hi < hi:
                next_out.append((max(ex_hi, lo), hi))
        out = [(lo, hi) for lo, hi in next_out if hi > lo]
    return out


def _allowed_intervals_for_bounds(
    lo: float,
    hi: float,
    contract: EffectiveRateContract,
) -> list[tuple[float, float]]:
    intervals = [(float(lo), float(hi))]
    if contract.projectile_energy_ranges_GeV:
        intervals = _intersect_intervals(intervals, contract.projectile_energy_ranges_GeV)
    if contract.exclude_projectile_energy_ranges_GeV:
        intervals = _subtract_intervals(intervals, contract.exclude_projectile_energy_ranges_GeV)
    return [(lo_i, hi_i) for lo_i, hi_i in intervals if hi_i > lo_i]


def _reference_cell_segments(
    center: float,
    width: float,
    contract: EffectiveRateContract,
) -> list[tuple[float, float, float]]:
    width = float(width)
    if not (math.isfinite(center) and math.isfinite(width) and width > 0.0):
        return []
    lo = float(center) - 0.5 * width
    hi = float(center) + 0.5 * width
    return [
        (0.5 * (allowed_lo + allowed_hi), allowed_hi - allowed_lo, (allowed_hi - allowed_lo) / width)
        for allowed_lo, allowed_hi in _allowed_intervals_for_bounds(lo, hi, contract)
        if allowed_hi > allowed_lo
    ]


def _integrate_flux(group: Mapping[str, Any], lo: float, hi: float, *, n_points: int) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(max(int(n_points), 2))
    mid = 0.5 * (float(lo) + float(hi))
    half_width = 0.5 * (float(hi) - float(lo))
    energies = mid + half_width * nodes
    return half_width * float(np.dot(weights, rate_flux_values(group, energies)))


def _group_energy_bounds(group: Mapping[str, Any]) -> tuple[float, float]:
    domain = group.get("exposure_domain", {}) if isinstance(group.get("exposure_domain", {}), Mapping) else {}
    bounds = domain.get("bounds", {}) if isinstance(domain.get("bounds", {}), Mapping) else {}
    raw = bounds.get("projectile_energy_GeV")
    if raw is None:
        reference = group.get("reference", {}) if isinstance(group.get("reference", {}), Mapping) else {}
        if "energy_edges_GeV" in reference:
            edges = np.asarray(reference.get("energy_edges_GeV"), dtype=np.float64).reshape(-1)
            if edges.size >= 2 and np.isfinite(edges).all():
                raw = [float(edges[0]), float(edges[-1])]
        if raw is None:
            raw = reference.get("projectile_energy_bounds_GeV")
    if raw is None or len(raw) != 2:
        raise ValueError(f"rate group {group.get('group_id')} has no projectile_energy_GeV bounds")
    lo = float(raw[0])
    hi = float(raw[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"rate group {group.get('group_id')} has invalid projectile_energy_GeV bounds: {raw!r}")
    return lo, hi


def _spline_xml_search_candidates(directory: Path, path: Path) -> list[Path]:
    candidates: list[Path] = []

    def add(candidate: Path) -> None:
        if candidate not in candidates:
            candidates.append(candidate)

    add(directory / path.name)
    parts = path.parts
    for marker in ("splines-new", "splines"):
        if marker not in parts:
            continue
        tail = parts[parts.index(marker) + 1 :]
        if tail:
            add(directory.joinpath(*tail))
    if "mixed_targets" in parts:
        tail = parts[parts.index("mixed_targets") :]
        add(directory.joinpath(*tail))
    return candidates


def _resolve_spline_xml_paths(paths: Sequence[Any], *, source_h5_path: str | Path | None) -> list[str] | None:
    search_dirs: list[Path] = []
    raw_env = os.environ.get("NUTMEG_SPLINE_SEARCH_DIRS", "")
    for item in raw_env.split(os.pathsep):
        if item.strip():
            search_dirs.append(Path(item).expanduser())
    if source_h5_path not in {None, ""}:
        source_parent = Path(str(source_h5_path)).expanduser().parent
        search_dirs.extend((source_parent, source_parent / "splines"))
    search_dirs.extend((Path.cwd(), Path.cwd() / "data" / "splines"))

    resolved: list[str] = []
    for raw in paths:
        path = Path(str(raw)).expanduser()
        if path.exists():
            resolved.append(str(path))
            continue
        match: Path | None = None
        for directory in search_dirs:
            for candidate in _spline_xml_search_candidates(directory, path):
                if candidate.exists():
                    match = candidate
                    break
            if match is not None:
                break
        if match is None:
            return None
        resolved.append(str(match))
    return resolved


def _materialize_initial_batch(
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    initial_mask: np.ndarray,
    *,
    species: SpeciesTable,
    preprocess_stats: Mapping[str, Any],
    transform_config: P4TransformConfig,
) -> dict[str, torch.Tensor]:
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_p4 = np.asarray(initial_p4, dtype=np.float32)
    initial_mask = np.asarray(initial_mask, dtype=np.bool_)
    species_id = _map_pdg(initial_pdg, species)
    p4_stats = P4Stats.from_mapping(dict(preprocess_stats.get("initial_p4", {})))
    return {
        "initial_species_id": torch.as_tensor(species_id, dtype=torch.long),
        "initial_pdg": torch.as_tensor(initial_pdg, dtype=torch.long),
        "initial_properties": torch.as_tensor(encoded_properties_for_pdgs(initial_pdg, species, species_id), dtype=torch.float32),
        "initial_p4": torch.as_tensor(initial_p4, dtype=torch.float32),
        "initial_p4_feat": transform_p4(torch.from_numpy(initial_p4), p4_stats, transform_config).to(dtype=torch.float32),
        "initial_mask": torch.as_tensor(initial_mask, dtype=torch.bool),
    }


def _selection_to_prefixed_tensors(raw: Mapping[str, Any], prefix: str = "rate_selection_") -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key in SELECTION_KEYS:
        source_key = f"rate_{key}"
        if source_key not in raw:
            continue
        dst_key = f"{prefix}{key.removeprefix('selection_')}"
        value = raw[source_key]
        if key in SELECTION_LONG_KEYS:
            out[dst_key] = torch.as_tensor(value, dtype=torch.long)
        elif key in SELECTION_BOOL_KEYS:
            out[dst_key] = torch.as_tensor(value, dtype=torch.bool)
        else:
            out[dst_key] = torch.as_tensor(value, dtype=torch.float32)
    return out


def _reference_row_count(rows: Mapping[str, torch.Tensor]) -> int:
    for value in rows.values():
        if torch.is_tensor(value) and value.ndim > 0:
            return int(value.shape[0])
    return 0


def _reference_energy_rng(seed: int, group_id: int, draw_index: int) -> np.random.Generator:
    return np.random.default_rng(
        np.random.SeedSequence(
            [
                int(seed) & 0xFFFFFFFF,
                int(group_id) & 0xFFFFFFFF,
                int(draw_index) & 0xFFFFFFFF,
            ]
        )
    )


def _reference_anchor_mask(
    energy: np.ndarray,
    *,
    anchor_fraction: float,
    include_endpoints: bool,
) -> np.ndarray:
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    n_rows = int(energy.size)
    mask = np.zeros(n_rows, dtype=np.bool_)
    if n_rows == 0 or anchor_fraction <= 0.0:
        return mask
    if anchor_fraction >= 1.0:
        mask[:] = True
        return mask
    finite = np.isfinite(energy)
    if not finite.any():
        return mask
    order = np.argsort(np.where(finite, energy, np.inf), kind="stable")
    order = order[np.isfinite(energy[order])]
    if order.size == 0:
        return mask
    n_anchor = min(n_rows, max(1, int(math.ceil(float(anchor_fraction) * float(n_rows)))))
    positions = np.rint(np.linspace(0, order.size - 1, n_anchor)).astype(np.int64)
    mask[order[np.unique(positions)]] = True
    if include_endpoints:
        mask[order[0]] = True
        mask[order[-1]] = True
    if int(mask.sum()) < n_anchor:
        for index in order:
            mask[int(index)] = True
            if int(mask.sum()) >= n_anchor:
                break
    return mask


def _reference_sampling_bounds(energy: np.ndarray, table: Any | None) -> tuple[float, float]:
    energy = np.asarray(energy, dtype=np.float64).reshape(-1)
    finite = energy[np.isfinite(energy) & (energy > 0.0)]
    if finite.size == 0:
        raise ValueError("reference energy sampling requires positive finite reference energies")
    lo = float(finite.min())
    hi = float(finite.max())
    if table is not None:
        lo = max(lo, float(table.energy_min))
        hi = min(hi, float(table.energy_max))
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo and lo > 0.0):
        raise ValueError(f"reference energy sampling has invalid bounds [{lo}, {hi}]")
    return lo, hi


def _spline_knot_intervals(table: Any, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    knots: list[float] = [float(lo), float(hi)]
    for curve in getattr(table, "curves", []):
        for value in np.asarray(curve.energy, dtype=np.float64).reshape(-1):
            value_f = float(value)
            if lo <= value_f <= hi:
                knots.append(value_f)
    edges = np.unique(np.asarray(knots, dtype=np.float64))
    edges.sort()
    if edges.size < 2:
        edges = np.asarray([lo, hi], dtype=np.float64)
    lower = edges[:-1]
    upper = edges[1:]
    valid = np.isfinite(lower) & np.isfinite(upper) & (upper > lower) & (lower > 0.0)
    if not valid.any():
        raise ValueError("spline-knot reference energy sampling found no positive intervals")
    return lower[valid], upper[valid]


def sample_reference_energies(
    energy: np.ndarray,
    *,
    table: Any | None,
    config: ReferenceEnergySamplingConfig | Mapping[str, Any] | None,
    group_id: int,
    draw_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    cfg = config if isinstance(config, ReferenceEnergySamplingConfig) else normalize_reference_energy_sampling_config(config)
    base = np.asarray(energy, dtype=np.float64).reshape(-1)
    if cfg.mode == "fixed" or base.size == 0:
        return base.copy(), np.ones(base.shape, dtype=np.bool_)
    lo, hi = _reference_sampling_bounds(base, table)
    anchor_mask = _reference_anchor_mask(
        base,
        anchor_fraction=cfg.anchor_fraction,
        include_endpoints=cfg.include_endpoints,
    )
    if cfg.mode == "random":
        anchor_mask[:] = False
    out = np.clip(base.copy(), lo, hi)
    random_rows = np.flatnonzero(~anchor_mask)
    if random_rows.size == 0:
        return out, anchor_mask
    rng = _reference_energy_rng(cfg.seed, int(group_id), int(draw_index))
    if cfg.random_mode == "log_energy":
        u = rng.random(random_rows.size)
        out[random_rows] = np.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    else:
        if table is None:
            raise ValueError("spline-knot reference energy sampling requires GENIE XML spline table metadata")
        lower, upper = _spline_knot_intervals(table, lo, hi)
        assignment = np.arange(random_rows.size, dtype=np.int64) % lower.size
        rng.shuffle(assignment)
        u = rng.random(random_rows.size)
        if cfg.interval_space == "log":
            out[random_rows] = np.exp(np.log(lower[assignment]) + u * (np.log(upper[assignment]) - np.log(lower[assignment])))
        else:
            out[random_rows] = lower[assignment] + u * (upper[assignment] - lower[assignment])
    return out, anchor_mask


_DISCRETE_REFERENCE_WARNED: set[str] = set()


def _warn_discrete_reference(table: h5py.Group, path: Path, *, effective_contract: bool) -> None:
    """Discrete-point references carry rate_ref_bin_volume = 1, which is not an energy width."""

    measure = _decode_attr(table.attrs.get("reference_measure"))
    if measure != "discrete_energy_points_unit_fluence":
        return
    key = f"{path}:{table.name}:{effective_contract}"
    if key in _DISCRETE_REFERENCE_WARNED:
        return
    _DISCRETE_REFERENCE_WARNED.add(key)
    import warnings

    message = (
        f"{path}:{table.name} reference rows are discrete energy points with unit fluence; "
        "rate_ref_bin_volume = 1 is not an energy width (do not build histogram edges or cell fractions from it)"
    )
    if effective_contract:
        message += (
            "; the effective rate contract splits reference cells by bin volume, which is wrong for discrete "
            "points: apply projectile-energy filters to actual rows instead"
        )
    warnings.warn(message, RuntimeWarning, stacklevel=3)


class ExposureRateDataset(Dataset):
    """Event-intensity scalar-rate dataset backed by amended HDF5 event shards."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        split: str = "train",
        preprocess_stats: Mapping[str, Any] | None = None,
        species_table: SpeciesTable | None = None,
        allowed_final: AllowedFinalSpecies | None = None,
        transform_config: P4TransformConfig | None = None,
        close_hdf5_after_read: bool = False,
        require_active_events: bool = True,
        event_indices_by_shard: Sequence[Sequence[int] | np.ndarray] | None = None,
        effective_contract: Mapping[str, Any] | None = None,
        include_kappa: bool = False,
        kappa_require_lepton: bool = True,
        kappa_epsilon: float = 1.0e-6,
        kappa_variables: str = "e_costheta",
        kappa_target_mass_GeV: float = 0.9382720813,
        kappa_w_min_GeV: float = 0.0,
    ) -> None:
        if not paths:
            raise ValueError("ExposureRateDataset requires at least one HDF5 shard")
        self.paths = tuple(Path(path).expanduser() for path in paths)
        if event_indices_by_shard is not None and len(event_indices_by_shard) != len(self.paths):
            raise ValueError("event_indices_by_shard must match the number of HDF5 shards")
        self.event_indices_by_shard = (
            tuple(
                indices if isinstance(indices, np.ndarray) and indices.dtype == np.int64 else np.asarray(indices, dtype=np.int64)
                for indices in event_indices_by_shard
            )
            if event_indices_by_shard is not None
            else None
        )
        self.split = str(split)
        self.preprocess_stats = dict(preprocess_stats or {})
        self.species_table = species_table or default_species_table()
        self.allowed_final = allowed_final or default_allowed_final_species(self.species_table)
        self.transform_config = transform_config or P4TransformConfig()
        self.close_hdf5_after_read = bool(close_hdf5_after_read)
        self.include_kappa = bool(include_kappa)
        self.kappa_require_lepton = bool(kappa_require_lepton)
        self.kappa_epsilon = float(kappa_epsilon)
        if self.kappa_epsilon <= 0.0:
            raise ValueError("ExposureRateDataset kappa_epsilon must be positive")
        self.kappa_variables = str(kappa_variables or "e_costheta").strip().lower()
        if self.kappa_variables in {"ecostheta", "e_cos_theta", "e_costheta", "e_cos", "energy_costheta"}:
            self.kappa_variables = "e_costheta"
        if self.kappa_variables in {"bounded_q2", "leptonic_bounded_q2", "omega_q2", "omega_q2_frac"}:
            self.kappa_variables = "bounded_q2"
        if self.kappa_variables not in {"e_costheta", "bounded_q2"}:
            raise ValueError("ExposureRateDataset kappa_variables must be 'e_costheta' or 'bounded_q2'")
        self.kappa_target_mass_GeV = float(kappa_target_mass_GeV)
        self.kappa_w_min_GeV = float(kappa_w_min_GeV)
        self.effective_contract = normalize_effective_rate_contract(effective_contract)
        self._active_rows: list[_ActiveRows] = []
        self._cumulative_counts: list[int] = []
        self._rate_handles: dict[int, h5py.File] = {}
        self.group_info: dict[int, dict[str, Any]] = {}
        self.reference_by_group: dict[int, dict[str, torch.Tensor]] = {}
        self._active_group_ids_from_stats: set[int] = set()
        self._group_modes_cache: dict[int, str] | None = None
        self._group_norm_ids_cache: dict[int, int] | None = None
        self._group_target_codes_cache: dict[int, int] | None = None
        self._group_projectile_codes_cache: dict[int, int] | None = None
        self._spline_table_cache: dict[int, Any] = {}
        self._normalization_loaded = False
        self._effective_group_specs: dict[int, tuple[dict[str, Any], Path]] = {}
        self.contract_hash: str | None = None
        for shard_index, path in enumerate(self.paths):
            self._load_shard_metadata(shard_index, path)
        if self.effective_contract is not None:
            self._finalize_effective_contract()
        if require_active_events and len(self) == 0:
            raise ValueError("event-intensity rate dataset has zero active rate-learning event rows")

    def close(self) -> None:
        for handle in self._rate_handles.values():
            handle.close()
        self._rate_handles.clear()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        for handle in state.get("_rate_handles", {}).values():
            handle.close()
        state["_rate_handles"] = {}
        event_indices_by_shard = state.get("event_indices_by_shard")
        if event_indices_by_shard is not None:
            state["_event_indices_by_shard_state"] = tuple(_serialize_int64_index_array(indices) for indices in event_indices_by_shard)
            state.pop("event_indices_by_shard", None)
        state["_active_rows_state"] = _serialize_active_rows(state.get("_active_rows", ()), event_indices_by_shard)
        state.pop("_active_rows", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        event_indices_state = state.pop("_event_indices_by_shard_state", None)
        active_rows_state = state.pop("_active_rows_state", None)
        self.__dict__.update(state)
        self.event_indices_by_shard = (
            tuple(_restore_int64_index_array(indices_state) for indices_state in event_indices_state)
            if event_indices_state is not None
            else None
        )
        if active_rows_state is not None:
            self._active_rows = _restore_active_rows(active_rows_state, self.event_indices_by_shard)

    def _load_shard_metadata(self, shard_index: int, path: Path) -> None:
        with h5py.File(path, "r") as handle:
            validate_rate_contract(handle, self.split, scan_rows=False)
            root = handle["rate"]
            contract_hash = _decode_attr(root.attrs.get("rate_contract_hash"))
            allowed_hashes = self.effective_contract.require_base_contract_hashes if self.effective_contract is not None else ()
            if self.contract_hash is None:
                self.contract_hash = contract_hash
                if allowed_hashes and str(contract_hash) not in allowed_hashes:
                    raise ValueError(
                        "effective rate contract expected base rate_contract_hash in "
                        f"{list(allowed_hashes)}, got {contract_hash}"
                    )
            elif allowed_hashes:
                if str(contract_hash) not in allowed_hashes:
                    raise ValueError(
                        "event-intensity rate shard has unexpected rate_contract_hash="
                        f"{contract_hash}; expected one of {list(allowed_hashes)}"
                    )
            elif self.contract_hash != contract_hash:
                raise ValueError("event-intensity rate shards must share one rate_contract_hash")
            self._merge_effective_group_specs(root, path)
            split_group = handle[self.split] if self.split in handle else next(iter(handle.values()))
            if self.include_kappa and ("final_p4" not in split_group or "final_mask" not in split_group):
                raise ValueError(
                    "ExposureRateDataset(include_kappa=True) requires event shards with final_p4 and "
                    f"final_mask datasets for the slot-0 scattered lepton; missing in {path}:{self.split}"
                )
            rate_group = split_group["rate"]
            n_rate_rows = int(rate_group["rate_learning_mask"].shape[0])
            weight_kind = _decode_attr(rate_group.attrs.get("rate_event_weight_kind"))
            row_filter = self.event_indices_by_shard[shard_index] if self.event_indices_by_shard is not None else None
            if row_filter is not None:
                if row_filter.size and (int(row_filter.min()) < 0 or int(row_filter.max()) >= n_rate_rows):
                    raise ValueError(f"event_indices_by_shard[{shard_index}] contains rows outside {path}:{self.split}")
                filter_mask = np.zeros(n_rate_rows, dtype=np.bool_)
                filter_mask[row_filter] = True
            else:
                filter_mask = None
            if weight_kind == "disabled":
                mask = np.zeros(n_rate_rows, dtype=np.bool_)
            elif weight_kind == "unit_occurrence":
                mask = np.ones(n_rate_rows, dtype=np.bool_)
            else:
                mask = np.asarray(rate_group["rate_learning_mask"][:], dtype=np.bool_)
            if filter_mask is not None:
                mask &= filter_mask
            active_count = int(mask.sum())
            active = _ActiveRows(active_count, dense=bool(active_count == mask.shape[0]))
            if not active.dense:
                if row_filter is not None and active_count == int(row_filter.shape[0]):
                    active = _ActiveRows(active_count, dense=False, indices=row_filter)
                else:
                    active = _ActiveRows(active_count, dense=False, indices=np.flatnonzero(mask).astype(np.int64, copy=False))
            active_count = active.count
            self._active_rows.append(active)
            previous = self._cumulative_counts[-1] if self._cumulative_counts else 0
            self._cumulative_counts.append(previous + active_count)
            if self.effective_contract is None:
                self._merge_group_stats(root, path)
            else:
                self._merge_group_stats_from_mask(root, rate_group, mask, path)
            self._merge_reference_tables(root, path)
            if self.effective_contract is None:
                self._merge_normalization(root)

    def _merge_group_stats(self, root: h5py.Group, path: Path) -> None:
        stats = root["group_stats"][self.split]
        gids = np.asarray(stats["group_id"][:], dtype=np.int64)
        counts = np.asarray(stats["event_count"][:], dtype=np.int64)
        sums = np.asarray(stats["event_weight_sum"][:], dtype=np.float64)
        sums2 = np.asarray(stats["event_weight2_sum"][:], dtype=np.float64) if "event_weight2_sum" in stats else np.zeros_like(sums)
        modes = self._group_modes(root)
        norm_ids = self._group_norm_ids(root)
        target_codes = self._group_target_codes(root)
        projectile_codes = self._group_projectile_codes(root)
        for gid, count, weight_sum, weight2_sum in zip(gids, counts, sums, sums2, strict=True):
            gid_i = int(gid)
            info = self.group_info.setdefault(gid_i, {"rate_group_id": gid_i})
            self._ensure_group_info_defaults(
                gid_i,
                info,
                norm_group_id=int(norm_ids.get(gid_i, gid_i)),
                normalization_mode=modes.get(gid_i, "frozen_offset"),
                target_pdg_or_code=int(target_codes.get(gid_i, 0)),
                projectile_pdg=int(projectile_codes.get(gid_i, 0)),
            )
            info["rate_group_event_count"] += int(count)
            info["rate_group_event_weight_sum"] += float(weight_sum)
            info["rate_group_event_weight2_sum"] += float(weight2_sum)
            if int(count) > 0:
                self._active_group_ids_from_stats.add(gid_i)
            if info["rate_group_event_weight_sum"] <= 0.0 and info["rate_group_event_count"] > 0:
                raise ValueError(f"{path}:{self.split} group {gid_i} has nonpositive event_weight_sum")

    def _merge_group_stats_from_mask(
        self,
        root: h5py.Group,
        rate_group: h5py.Group,
        active_mask: np.ndarray,
        path: Path,
    ) -> None:
        active_mask = np.asarray(active_mask, dtype=np.bool_)
        if active_mask.size == 0 or not active_mask.any():
            return
        gids_all = np.asarray(rate_group["rate_group_id"][:], dtype=np.int64)
        weights_all = np.asarray(rate_group["rate_event_weight"][:], dtype=np.float64)
        if gids_all.shape != active_mask.shape or weights_all.shape != active_mask.shape:
            raise ValueError(f"{path}:{self.split} effective rate contract cannot align group ids, weights, and active mask")
        bad_active_weights = active_mask & (~np.isfinite(weights_all) | (weights_all < 0.0))
        if bad_active_weights.any():
            bad_count = int(bad_active_weights.sum())
            raise ValueError(f"{path}:{self.split} has {bad_count} active rows with invalid rate_event_weight")
        selected = active_mask
        if not selected.any():
            return
        gids = gids_all[selected]
        weights = weights_all[selected]
        modes = self._group_modes(root)
        norm_ids = self._group_norm_ids(root)
        target_codes = self._group_target_codes(root)
        projectile_codes = self._group_projectile_codes(root)
        for gid in sorted(int(value) for value in np.unique(gids) if int(value) >= 0):
            rows = gids == gid
            group_weights = weights[rows]
            gid_i = int(gid)
            info = self.group_info.setdefault(gid_i, {"rate_group_id": gid_i})
            self._ensure_group_info_defaults(
                gid_i,
                info,
                norm_group_id=int(norm_ids.get(gid_i, gid_i)),
                normalization_mode=modes.get(gid_i, "frozen_offset"),
                target_pdg_or_code=int(target_codes.get(gid_i, 0)),
                projectile_pdg=int(projectile_codes.get(gid_i, 0)),
            )
            info["rate_group_event_count"] += int(group_weights.size)
            info["rate_group_event_weight_sum"] += float(np.sum(group_weights))
            info["rate_group_event_weight2_sum"] += float(np.sum(np.square(group_weights)))
            if group_weights.size:
                self._active_group_ids_from_stats.add(gid_i)
            if info["rate_group_event_weight_sum"] <= 0.0 and info["rate_group_event_count"] > 0:
                raise ValueError(f"{path}:{self.split} group {gid_i} has nonpositive filtered event_weight_sum")

    def _merge_effective_group_specs(self, root: h5py.Group, path: Path) -> None:
        raw = root.attrs.get("spec_json")
        if raw is None:
            return
        spec_text = _decode_attr(raw)
        if not spec_text:
            return
        try:
            spec = json.loads(spec_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} has malformed /rate spec_json") from exc
        groups = spec.get("groups", []) if isinstance(spec, Mapping) else []
        if not isinstance(groups, list):
            return
        for group in groups:
            if not isinstance(group, Mapping):
                continue
            try:
                gid = int(group.get("group_id", group.get("rate_group_id", -1)))
            except (TypeError, ValueError, OverflowError):
                continue
            if gid not in self._effective_group_specs:
                self._effective_group_specs[gid] = (dict(group), path)

    def _merge_reference_tables(self, root: h5py.Group, path: Path) -> None:
        needed_gids = set(self._active_group_ids_from_stats).difference(self.reference_by_group)
        if not needed_gids:
            return
        for table in root["reference"].values():
            if not needed_gids:
                return
            _warn_discrete_reference(table, path, effective_contract=self.effective_contract is not None)
            ref_mask = np.asarray(table["rate_ref_mask"][:], dtype=np.bool_)
            ref_weight = np.asarray(table["rate_ref_weight"][:], dtype=np.float64)
            ref_group = np.asarray(table["rate_group_id"][:], dtype=np.int64)
            for gid in sorted(int(x) for x in np.unique(ref_group[ref_mask & (ref_weight > 0.0)])):
                if gid not in needed_gids:
                    continue
                rows = ref_mask & (ref_group == gid)
                if not rows.any():
                    continue
                candidate = self._read_reference_rows(table, rows)
                if self.effective_contract is not None:
                    candidate = self._filter_reference_rows_for_effective_contract(gid, candidate)
                candidate = self._attach_spline_xsec_targets(gid, candidate)
                self.reference_by_group[gid] = candidate
                needed_gids.discard(gid)

    def _merge_normalization(self, root: h5py.Group) -> None:
        if self._normalization_loaded:
            return
        if "normalization" not in root:
            return
        norm = root["normalization"]
        gids = np.asarray(norm["group_id"][:], dtype=np.int64)
        modes = [_decode_attr(value) or "" for value in norm["mode"][:]] if "mode" in norm else ["integral_anchor"] * len(gids)
        log_targets = np.asarray(norm["log_integral_target"][:], dtype=np.float64) if "log_integral_target" in norm else np.full(len(gids), np.nan)
        weights = np.asarray(norm["weight"][:], dtype=np.float64) if "weight" in norm else np.ones(len(gids), dtype=np.float64)
        exposure = np.asarray(norm["exposure"][:], dtype=np.float64) if "exposure" in norm else np.full(len(gids), np.nan)
        observed = np.asarray(norm["observed_weight_sum"][:], dtype=np.float64) if "observed_weight_sum" in norm else np.full(len(gids), np.nan)
        calibrated = np.asarray(norm["absolute_calibrated"][:], dtype=np.bool_) if "absolute_calibrated" in norm else np.zeros(len(gids), dtype=np.bool_)
        for gid, mode, log_target, weight, expo, obs, is_cal in zip(gids, modes, log_targets, weights, exposure, observed, calibrated, strict=True):
            gid_i = int(gid)
            info = self.group_info.setdefault(gid_i, {"rate_group_id": gid_i})
            self._ensure_group_info_defaults(gid_i, info, norm_group_id=gid_i)
            info["normalization_mode"] = str(mode or "integral_anchor")
            info["normalization_has_anchor"] = bool(is_cal) and np.isfinite(log_target)
            info["log_integral_target"] = float(log_target)
            info["normalization_weight"] = float(weight)
            info["exposure"] = float(expo)
            info["observed_weight_sum"] = float(obs)
        self._normalization_loaded = True

    def _filter_reference_rows_for_effective_contract(
        self,
        gid: int,
        rows: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        if self.effective_contract is None:
            return dict(rows)
        required = ("initial_pdg", "initial_p4", "initial_mask", "rate_ref_weight", "rate_ref_bin_volume")
        if any(key not in rows or not torch.is_tensor(rows[key]) for key in required):
            raise ValueError("effective rate contract requires reference rows with initial state, weight, and bin volume")
        energy = _projectile_energy_from_initial_arrays(
            rows["initial_pdg"].detach().cpu().numpy(),
            rows["initial_p4"].detach().cpu().numpy(),
            rows["initial_mask"].detach().cpu().numpy(),
        )
        widths = rows["rate_ref_bin_volume"].detach().cpu().double().reshape(-1).numpy()
        source_indices: list[int] = []
        centers: list[float] = []
        new_widths: list[float] = []
        fractions: list[float] = []
        for index, (center, width) in enumerate(zip(energy, widths, strict=True)):
            for new_center, new_width, fraction in _reference_cell_segments(float(center), float(width), self.effective_contract):
                source_indices.append(index)
                centers.append(new_center)
                new_widths.append(new_width)
                fractions.append(fraction)
        if not source_indices:
            raise ValueError(f"effective rate contract removed all reference rows for rate group {gid}")
        idx = torch.as_tensor(source_indices, dtype=torch.long)
        fraction_t = torch.as_tensor(fractions, dtype=torch.float32)
        width_t = torch.as_tensor(new_widths, dtype=torch.float32)
        out: dict[str, torch.Tensor] = {}
        for key, value in rows.items():
            if not torch.is_tensor(value):
                continue
            selected = value[idx].clone()
            if key == "initial_p4":
                selected = _set_projectile_energy(
                    rows["initial_pdg"][idx],
                    selected,
                    rows["initial_mask"][idx],
                    np.asarray(centers, dtype=np.float64),
                )
            elif key == "rate_ref_weight":
                selected = selected * fraction_t.to(dtype=selected.dtype)
            elif key == "rate_ref_bin_volume":
                selected = width_t.to(dtype=selected.dtype)
            elif key == "rate_ref_mask":
                selected = selected.bool() & (fraction_t > 0.0)
            out[key] = selected
        return out

    def _finalize_effective_contract(self) -> None:
        if self.effective_contract is None:
            return
        missing_refs = sorted(set(self._active_group_ids_from_stats) - set(self.reference_by_group))
        if missing_refs:
            raise ValueError(f"effective rate contract missing filtered reference rows for active groups: {missing_refs[:20]}")
        for gid in sorted(self._active_group_ids_from_stats):
            info = self.group_info.get(int(gid))
            if info is None:
                continue
            mode = str(info.get("normalization_mode", "frozen_offset") or "frozen_offset")
            if mode == "frozen_offset" or not self.effective_contract.require_spline_normalization:
                info["normalization_has_anchor"] = False
                info["log_integral_target"] = float("nan")
                info["normalization_weight"] = 0.0
                info["exposure"] = self._effective_reference_exposure(int(gid))
                info["observed_weight_sum"] = float(info.get("rate_group_event_weight_sum", np.nan))
                continue
            if mode != "integral_anchor":
                raise ValueError(f"effective rate contract does not support normalization_mode={mode!r} for group {gid}")
            integral, exposure, source = self._effective_normalization_for_group(int(gid))
            info["normalization_has_anchor"] = True
            info["log_integral_target"] = float(math.log(max(integral, 1.0e-300)))
            info["normalization_weight"] = float(info.get("normalization_weight", 1.0) or 1.0)
            info["exposure"] = float(exposure)
            info["observed_weight_sum"] = float(info.get("rate_group_event_weight_sum", np.nan))
            info["effective_contract_source"] = source
        self._normalization_loaded = True

    def _effective_reference_exposure(self, gid: int) -> float:
        ref = self.reference_by_group.get(int(gid), {})
        weight = ref.get("rate_ref_weight") if isinstance(ref, Mapping) else None
        if not torch.is_tensor(weight):
            return float("nan")
        return float(weight.detach().cpu().double().sum().item())

    def _effective_group_intervals(self, group: Mapping[str, Any]) -> list[tuple[float, float]]:
        if self.effective_contract is None:
            return []
        lo, hi = _group_energy_bounds(group)
        intervals = _allowed_intervals_for_bounds(lo, hi, self.effective_contract)
        if not intervals:
            raise ValueError(f"effective rate contract leaves no projectile-energy support for group {group.get('group_id')}")
        return intervals

    def _effective_normalization_for_group(self, gid: int) -> tuple[float, float, str]:
        if self.effective_contract is None:
            raise RuntimeError("effective normalization requested without effective contract")
        if gid not in self._effective_group_specs:
            raise ValueError(f"effective rate contract missing spec_json group for active group {gid}")
        group, source_h5_path = self._effective_group_specs[gid]
        source = group.get("absolute_normalization")
        if not isinstance(source, Mapping):
            if self.effective_contract.require_spline_normalization:
                raise ValueError(f"effective rate contract group {gid} has no absolute_normalization source")
            return float("nan"), self._effective_reference_exposure(gid), ""
        kind = str(source.get("source", source.get("kind", "")) or "")
        if kind != "spline_xml_absolute":
            if self.effective_contract.require_spline_normalization:
                raise ValueError(f"effective rate contract group {gid} requires spline_xml_absolute normalization, got {kind!r}")
            return float("nan"), self._effective_reference_exposure(gid), ""
        paths_raw = source.get("spline_xml", source.get("paths", source.get("path", [])))
        if isinstance(paths_raw, (str, Path)):
            paths = [paths_raw]
        else:
            try:
                paths = list(paths_raw)
            except TypeError:
                paths = []
        resolved = _resolve_spline_xml_paths(paths, source_h5_path=source_h5_path)
        if resolved is None:
            raise FileNotFoundError(
                f"effective rate contract could not resolve spline XML paths for group {gid}: {[str(path) for path in paths]}"
            )
        source_copy = dict(source)
        source_copy["spline_xml"] = [str(Path(path).expanduser().resolve()) for path in resolved]
        group_copy = dict(group)
        group_copy["absolute_normalization"] = source_copy
        table = load_group_spline_xsec_table(group_copy, source_copy)
        total = 0.0
        exposure = 0.0
        for lo, hi in self._effective_group_intervals(group_copy):
            eval_lo = max(float(lo), float(table.energy_min))
            eval_hi = min(float(hi), float(table.energy_max))
            if eval_hi <= eval_lo:
                continue
            total += table.integrate(
                eval_lo,
                eval_hi,
                measure_density=lambda energy, group_ref=group_copy: rate_flux_values(group_ref, energy),
                n_points=self.effective_contract.integration_n_points,
            )
            exposure += _integrate_flux(group_copy, eval_lo, eval_hi, n_points=self.effective_contract.integration_n_points)
        if not (math.isfinite(total) and total > 0.0):
            raise ValueError(f"effective rate contract group {gid} has nonpositive filtered normalization integral")
        source_text = (
            "effective_contract:spline_xml_absolute:"
            f"base_hash={self.contract_hash};"
            f"projectile_energy_ranges_GeV={list(map(list, self.effective_contract.projectile_energy_ranges_GeV))};"
            f"exclude_projectile_energy_ranges_GeV={list(map(list, self.effective_contract.exclude_projectile_energy_ranges_GeV))};"
            f"paths={','.join(Path(path).name for path in source_copy['spline_xml'])}"
        )
        return float(total), float(exposure), source_text

    def _spline_table_for_group(self, gid: int) -> Any | None:
        gid = int(gid)
        if gid in self._spline_table_cache:
            return self._spline_table_cache[gid]
        if gid not in self._effective_group_specs:
            return None
        group, source_h5_path = self._effective_group_specs[gid]
        source = group.get("absolute_normalization")
        if not isinstance(source, Mapping):
            return None
        kind = str(source.get("source", source.get("kind", "")) or "")
        if kind != "spline_xml_absolute":
            return None
        paths_raw = source.get("spline_xml", source.get("paths", source.get("path", [])))
        if isinstance(paths_raw, (str, Path)):
            paths = [paths_raw]
        else:
            try:
                paths = list(paths_raw)
            except TypeError:
                paths = []
        resolved = _resolve_spline_xml_paths(paths, source_h5_path=source_h5_path)
        if resolved is None:
            return None
        source_copy = dict(source)
        source_copy["spline_xml"] = [str(Path(path).expanduser().resolve()) for path in resolved]
        group_copy = dict(group)
        group_copy["absolute_normalization"] = source_copy
        table = load_group_spline_xsec_table(group_copy, source_copy)
        self._spline_table_cache[gid] = table
        return table

    def _attach_spline_xsec_targets(self, gid: int, rows: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = dict(rows)
        if "rate_ref_xsec" in out and torch.is_tensor(out["rate_ref_xsec"]):
            return out
        table = self._spline_table_for_group(int(gid))
        if table is None:
            return out
        required = ("initial_pdg", "initial_p4", "initial_mask")
        if any(key not in out or not torch.is_tensor(out[key]) for key in required):
            return out
        energy = _projectile_energy_from_initial_arrays(
            out["initial_pdg"].detach().cpu().numpy(),
            out["initial_p4"].detach().cpu().numpy(),
            out["initial_mask"].detach().cpu().numpy(),
        )
        xsec = table.xsec_at(energy)
        out["rate_ref_xsec"] = torch.as_tensor(np.asarray(xsec, dtype=np.float32), dtype=torch.float32)
        return out

    @staticmethod
    def _ensure_group_info_defaults(
        gid: int,
        info: dict[str, Any],
        *,
        norm_group_id: int | None = None,
        normalization_mode: str = "frozen_offset",
        target_pdg_or_code: int = 0,
        projectile_pdg: int = 0,
    ) -> None:
        info.setdefault("rate_group_id", int(gid))
        info.setdefault("rate_norm_group_id", int(norm_group_id if norm_group_id is not None else gid))
        info.setdefault("rate_group_event_count", 0)
        info.setdefault("rate_group_event_weight_sum", 0.0)
        info.setdefault("rate_group_event_weight2_sum", 0.0)
        info.setdefault("normalization_mode", normalization_mode)
        info.setdefault("normalization_has_anchor", False)
        info.setdefault("log_integral_target", np.nan)
        info.setdefault("normalization_weight", 0.0)
        info.setdefault("exposure", np.nan)
        info.setdefault("observed_weight_sum", np.nan)
        info.setdefault("target_pdg_or_code", int(target_pdg_or_code))
        info.setdefault("projectile_pdg", int(projectile_pdg))

    def _group_modes(self, root: h5py.Group) -> dict[int, str]:
        if self._group_modes_cache is not None:
            return self._group_modes_cache
        if "groups" not in root:
            self._group_modes_cache = {}
            return self._group_modes_cache
        groups = root["groups"]
        gids = np.asarray(groups["group_id"][:], dtype=np.int64)
        modes = [_decode_attr(value) or "frozen_offset" for value in groups["absolute_normalization_mode"][:]]
        self._group_modes_cache = {int(gid): mode for gid, mode in zip(gids, modes, strict=True)}
        return self._group_modes_cache

    def _group_norm_ids(self, root: h5py.Group) -> dict[int, int]:
        if self._group_norm_ids_cache is not None:
            return self._group_norm_ids_cache
        if "groups" not in root:
            self._group_norm_ids_cache = {}
            return self._group_norm_ids_cache
        groups = root["groups"]
        gids = np.asarray(groups["group_id"][:], dtype=np.int64)
        norm_ids = np.asarray(groups["norm_group_id"][:], dtype=np.int64)
        self._group_norm_ids_cache = {int(gid): int(norm) for gid, norm in zip(gids, norm_ids, strict=True)}
        return self._group_norm_ids_cache

    def _group_target_codes(self, root: h5py.Group) -> dict[int, int]:
        if self._group_target_codes_cache is not None:
            return self._group_target_codes_cache
        if "groups" not in root:
            self._group_target_codes_cache = {}
            return self._group_target_codes_cache
        groups = root["groups"]
        if "target_pdg_or_code" not in groups:
            self._group_target_codes_cache = {}
            return self._group_target_codes_cache
        gids = np.asarray(groups["group_id"][:], dtype=np.int64)
        targets = np.asarray(groups["target_pdg_or_code"][:], dtype=np.int64)
        self._group_target_codes_cache = {int(gid): int(target) for gid, target in zip(gids, targets, strict=True)}
        return self._group_target_codes_cache

    def _group_projectile_codes(self, root: h5py.Group) -> dict[int, int]:
        if self._group_projectile_codes_cache is not None:
            return self._group_projectile_codes_cache
        if "groups" not in root:
            self._group_projectile_codes_cache = {}
            return self._group_projectile_codes_cache
        groups = root["groups"]
        if "projectile_pdg" not in groups:
            self._group_projectile_codes_cache = {}
            return self._group_projectile_codes_cache
        gids = np.asarray(groups["group_id"][:], dtype=np.int64)
        projectiles = np.asarray(groups["projectile_pdg"][:], dtype=np.int64)
        self._group_projectile_codes_cache = {int(gid): int(pdg) for gid, pdg in zip(gids, projectiles, strict=True)}
        return self._group_projectile_codes_cache

    def _read_reference_rows(self, table: h5py.Group, rows: np.ndarray) -> dict[str, torch.Tensor]:
        raw = {
            "initial_pdg": np.asarray(table["initial_pdg"][:][rows], dtype=np.int64),
            "initial_p4": np.asarray(table["initial_p4"][:][rows], dtype=np.float32),
            "initial_mask": np.asarray(table["initial_mask"][:][rows], dtype=np.bool_),
        }
        out = _materialize_initial_batch(
            raw["initial_pdg"],
            raw["initial_p4"],
            raw["initial_mask"],
            species=self.species_table,
            preprocess_stats=self.preprocess_stats,
            transform_config=self.transform_config,
        )
        selection_group = table["rate_selection"]
        for selection_key, dataset_name in RATE_SELECTION_DATASET_NAMES.items():
            dst_key = f"rate_selection_{selection_key.removeprefix('selection_')}"
            value = np.asarray(selection_group[dataset_name][:][rows])
            if selection_key in SELECTION_LONG_KEYS:
                out[dst_key] = torch.as_tensor(value, dtype=torch.long)
            elif selection_key in SELECTION_BOOL_KEYS:
                out[dst_key] = torch.as_tensor(value, dtype=torch.bool)
            else:
                out[dst_key] = torch.as_tensor(value, dtype=torch.float32)
        for key, dtype in (
            ("rate_ref_weight", torch.float32),
            ("rate_ref_bin_volume", torch.float32),
            ("rate_group_id", torch.long),
            ("rate_norm_group_id", torch.long),
            ("rate_ref_mask", torch.bool),
            ("rate_ref_xsec", torch.float32),
        ):
            if key in table:
                out[key] = torch.as_tensor(np.asarray(table[key][:][rows]), dtype=dtype)
        return out

    def __len__(self) -> int:
        return int(self._cumulative_counts[-1]) if self._cumulative_counts else 0

    def _locate(self, idx: int) -> tuple[int, int]:
        n_items = len(self)
        idx = int(idx)
        if idx < 0:
            idx += n_items
        if idx < 0 or idx >= n_items:
            raise IndexError(idx)
        shard_index = bisect_right(self._cumulative_counts, idx)
        previous = self._cumulative_counts[shard_index - 1] if shard_index > 0 else 0
        local_active_index = idx - previous
        return shard_index, self._active_rows[shard_index].local_index(local_active_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        shard_index, local_index = self._locate(int(idx))
        kappa = valid = class_id = None
        if self.close_hdf5_after_read:
            with h5py.File(self.paths[shard_index], "r") as handle:
                event_batch = self._read_initial_rows_from_handle(handle, [local_index])
                rate_rows = self._read_rate_rows_from_handle(handle, [local_index])
                if self.include_kappa:
                    kappa, valid, class_id = self._read_event_kappa_from_handle(
                        handle,
                        [local_index],
                        initial_pdg=event_batch["initial_pdg"],
                        initial_p4=event_batch["initial_p4"],
                        initial_mask=event_batch["initial_mask"],
                    )
        else:
            handle = self._handle_for_shard(shard_index)
            event_batch = self._read_initial_rows_from_handle(handle, [local_index])
            rate_rows = self._read_rate_rows_from_handle(handle, [local_index])
            if self.include_kappa:
                kappa, valid, class_id = self._read_event_kappa_from_handle(
                    handle,
                    [local_index],
                    initial_pdg=event_batch["initial_pdg"],
                    initial_p4=event_batch["initial_p4"],
                    initial_mask=event_batch["initial_mask"],
                )
        event = {key: value[0] for key, value in event_batch.items()}
        return self._row_from_event(
            shard_index,
            local_index,
            event,
            _rate_row_at(rate_rows, 0),
            kappa=None if kappa is None else kappa[0],
            kappa_valid=None if valid is None else bool(valid[0]),
            kappa_class_id=None if class_id is None else int(class_id[0]),
        )

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, Any]]:
        if not indices:
            return []
        idx = [int(i) for i in indices]
        locations = [self._locate(i) for i in idx]
        rows_by_shard: dict[int, list[tuple[int, int]]] = {}
        for out_idx, (shard_index, local_index) in enumerate(locations):
            rows_by_shard.setdefault(shard_index, []).append((out_idx, local_index))
        rows: list[dict[str, Any] | None] = [None] * len(locations)
        for shard_index, positioned_indices in rows_by_shard.items():
            local_indices = [local_index for _, local_index in positioned_indices]
            kappa = valid = class_id = None
            if self.close_hdf5_after_read:
                with h5py.File(self.paths[shard_index], "r") as handle:
                    event_batch = self._read_initial_rows_from_handle(handle, local_indices)
                    rate_rows = self._read_rate_rows_from_handle(handle, local_indices)
                    if self.include_kappa:
                        kappa, valid, class_id = self._read_event_kappa_from_handle(
                            handle,
                            local_indices,
                            initial_pdg=event_batch["initial_pdg"],
                            initial_p4=event_batch["initial_p4"],
                            initial_mask=event_batch["initial_mask"],
                        )
            else:
                handle = self._handle_for_shard(shard_index)
                event_batch = self._read_initial_rows_from_handle(handle, local_indices)
                rate_rows = self._read_rate_rows_from_handle(handle, local_indices)
                if self.include_kappa:
                    kappa, valid, class_id = self._read_event_kappa_from_handle(
                        handle,
                        local_indices,
                        initial_pdg=event_batch["initial_pdg"],
                        initial_p4=event_batch["initial_p4"],
                        initial_mask=event_batch["initial_mask"],
                    )
            for row_idx, (out_idx, local_index) in enumerate(positioned_indices):
                event = {
                    key: value[row_idx]
                    for key, value in event_batch.items()
                    if torch.is_tensor(value)
                }
                rows[out_idx] = self._row_from_event(
                    shard_index,
                    local_index,
                    event,
                    _rate_row_at(rate_rows, row_idx),
                    kappa=None if kappa is None else kappa[row_idx],
                    kappa_valid=None if valid is None else bool(valid[row_idx]),
                    kappa_class_id=None if class_id is None else int(class_id[row_idx]),
                )
        if any(row is None for row in rows):
            raise RuntimeError("internal error while materializing batched exposure-rate rows")
        return [row for row in rows if row is not None]

    def _handle_for_shard(self, shard_index: int) -> h5py.File:
        handle = self._rate_handles.get(shard_index)
        if handle is None:
            handle = h5py.File(self.paths[shard_index], "r")
            self._rate_handles[shard_index] = handle
        return handle

    def _read_initial_rows_from_handle(self, handle: h5py.File, local_indices: Sequence[int]) -> dict[str, torch.Tensor]:
        group = handle[self.split] if self.split in handle else next(iter(handle.values()))
        row_plan = _h5_row_plan(local_indices)
        return _materialize_initial_batch(
            _read_h5_rows(group["initial_pdg"], row_plan, dtype=np.int64),
            _read_h5_rows(group["initial_p4"], row_plan, dtype=np.float32),
            _read_h5_rows(group["initial_mask"], row_plan, dtype=np.bool_),
            species=self.species_table,
            preprocess_stats=self.preprocess_stats,
            transform_config=self.transform_config,
        )

    def _read_event_kappa_from_handle(
        self,
        handle: h5py.File,
        local_indices: Sequence[int],
        *,
        initial_pdg: np.ndarray | torch.Tensor | None = None,
        initial_p4: np.ndarray | torch.Tensor | None = None,
        initial_mask: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        group = handle[self.split] if self.split in handle else next(iter(handle.values()))
        row_plan = _h5_row_plan(local_indices)
        if initial_pdg is None:
            initial_pdg = _read_h5_rows(group["initial_pdg"], row_plan, dtype=np.int64)
        if initial_p4 is None:
            initial_p4 = _read_h5_rows(group["initial_p4"], row_plan, dtype=np.float64)
        if initial_mask is None:
            initial_mask = _read_h5_rows(group["initial_mask"], row_plan, dtype=np.bool_)
        final_p4 = _read_h5_rows_tail(group["final_p4"], row_plan, (0, slice(None)), dtype=np.float64)
        final_mask = _read_h5_rows_tail(group["final_mask"], row_plan, (0,), dtype=np.bool_)
        kappa, valid = _lepton_kappa_from_arrays(
            np.asarray(initial_pdg, dtype=np.int64),
            np.asarray(initial_p4, dtype=np.float64),
            np.asarray(initial_mask, dtype=np.bool_),
            final_p4,
            final_mask,
            epsilon=self.kappa_epsilon,
            variables=self.kappa_variables,
            target_mass_GeV=self.kappa_target_mass_GeV,
            w_min_GeV=self.kappa_w_min_GeV,
        )
        class_id = np.zeros(len(local_indices), dtype=np.int64)
        if "final_pdg" in group:
            final_pdg = _read_h5_rows_tail(group["final_pdg"], row_plan, (0,), dtype=np.int64)
            flat_pdg = np.asarray(final_pdg, dtype=np.int64).reshape(-1)
            class_id = np.asarray(
                [
                    self.allowed_final.class_id_for_pdg(int(pdg)) if bool(ok) and int(pdg) != 0 else 0
                    for pdg, ok in zip(flat_pdg, valid, strict=True)
                ],
                dtype=np.int64,
            )
        return kappa, valid, class_id

    def _read_rate_rows(self, shard_index: int, local_indices: Sequence[int]) -> dict[str, np.ndarray]:
        if not local_indices:
            return {}
        if self.close_hdf5_after_read:
            with h5py.File(self.paths[shard_index], "r") as handle:
                return self._read_rate_rows_from_handle(handle, local_indices)
        return self._read_rate_rows_from_handle(self._handle_for_shard(shard_index), local_indices)

    def _read_rate_rows_from_handle(self, handle: h5py.File, local_indices: Sequence[int]) -> dict[str, np.ndarray]:
        rate_group = (handle[self.split] if self.split in handle else next(iter(handle.values())))["rate"]
        row_plan = _h5_row_plan(local_indices)
        out = {
            "rate_learning_mask": _read_h5_rows(rate_group["rate_learning_mask"], row_plan, dtype=np.bool_),
            "rate_event_weight": _read_h5_rows(rate_group["rate_event_weight"], row_plan, dtype=np.float64),
            "rate_group_id": _read_h5_rows(rate_group["rate_group_id"], row_plan, dtype=np.int64),
            "rate_norm_group_id": _read_h5_rows(rate_group["rate_norm_group_id"], row_plan, dtype=np.int64),
        }
        for key in SELECTION_KEYS:
            source_key = f"rate_{key}"
            if source_key in rate_group:
                out[source_key] = _read_h5_rows(rate_group[source_key], row_plan)
        return out

    def _row_from_event(
        self,
        shard_index: int,
        local: int,
        event: Mapping[str, Any],
        rate: Mapping[str, Any],
        *,
        kappa: np.ndarray | None = None,
        kappa_valid: bool | None = None,
        kappa_class_id: int | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            key: event[key]
            for key in ("initial_species_id", "initial_pdg", "initial_properties", "initial_p4", "initial_p4_feat", "initial_mask")
            if key in event
        }
        out.update(
            {
                "rate_learning_mask": torch.tensor(bool(rate["rate_learning_mask"]), dtype=torch.bool),
                "rate_event_weight": torch.tensor(float(rate["rate_event_weight"]), dtype=torch.float32),
                "rate_group_id": torch.tensor(int(rate["rate_group_id"]), dtype=torch.long),
                "rate_norm_group_id": torch.tensor(int(rate["rate_norm_group_id"]), dtype=torch.long),
            }
        )
        if self.include_kappa:
            if kappa is None or kappa_valid is None:
                raise RuntimeError("internal error: include_kappa dataset produced a row without kappa values")
            if self.kappa_require_lepton and bool(rate["rate_learning_mask"]) and not bool(kappa_valid):
                raise ValueError(
                    f"rate event row {local} in {self.paths[shard_index]}:{self.split} has no valid slot-0 "
                    "scattered lepton; set rate.kappa.require_lepton=false to mask such rows instead"
                )
            out["rate_kappa"] = torch.as_tensor(np.asarray(kappa, dtype=np.float32))
            out["rate_kappa_valid"] = torch.tensor(bool(kappa_valid), dtype=torch.bool)
            out["rate_kappa_class_id"] = torch.tensor(int(kappa_class_id or 0), dtype=torch.long)
        selection_raw = {key: value for key, value in rate.items() if key.startswith("rate_selection_")}
        out.update(_selection_to_prefixed_tensors(selection_raw))
        out["__reference_by_group__"] = self.reference_by_group
        out["__group_info__"] = self.group_info
        return out


@dataclass(frozen=True)
class _ReferenceRow:
    group_id: int
    row_index: int


class SplineReferenceRateDataset(Dataset):
    """Balanced in-memory dataset over XML-spline reference rows.

    ExposureRateDataset samples event rows and attaches reference tables for
    groups touched by each event batch. This dataset flattens those active
    reference tables directly so direct spline supervision can optimize the
    actual (target, energy) grid without event-row occurrence weighting.
    """

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        split: str = "train",
        preprocess_stats: Mapping[str, Any] | None = None,
        species_table: SpeciesTable | None = None,
        allowed_final: AllowedFinalSpecies | None = None,
        transform_config: P4TransformConfig | None = None,
        close_hdf5_after_read: bool = False,
        require_active_events: bool = True,
        event_indices_by_shard: Sequence[Sequence[int] | np.ndarray] | None = None,
        effective_contract: Mapping[str, Any] | None = None,
        prebatch_reference_rows: bool = False,
        cache_full_reference_batch: bool = True,
        reference_energy_sampling: Mapping[str, Any] | ReferenceEnergySamplingConfig | bool | str | None = None,
    ) -> None:
        self.prebatch_reference_rows = bool(prebatch_reference_rows)
        self.cache_full_reference_batch = bool(cache_full_reference_batch)
        self._cached_full_reference_batch: dict[str, Any] | None = None
        self.reference_energy_sampling = (
            reference_energy_sampling
            if isinstance(reference_energy_sampling, ReferenceEnergySamplingConfig)
            else normalize_reference_energy_sampling_config(reference_energy_sampling)
        )
        self._reference_energy_sampling_draw = 0
        self.exposure_dataset = ExposureRateDataset(
            paths,
            split=split,
            preprocess_stats=preprocess_stats,
            species_table=species_table,
            allowed_final=allowed_final,
            transform_config=transform_config,
            close_hdf5_after_read=close_hdf5_after_read,
            require_active_events=require_active_events,
            event_indices_by_shard=event_indices_by_shard,
            effective_contract=effective_contract,
        )
        self.reference_by_group = self.exposure_dataset.reference_by_group
        self.group_info = self.exposure_dataset.group_info
        rows: list[_ReferenceRow] = []
        for gid, reference in sorted(self.reference_by_group.items()):
            n_rows = _reference_row_count(reference)
            if n_rows <= 0:
                continue
            mask = torch.ones(n_rows, dtype=torch.bool)
            ref_mask = reference.get("rate_ref_mask")
            if torch.is_tensor(ref_mask) and ref_mask.numel() == n_rows:
                mask &= ref_mask.detach().cpu().bool().reshape(-1)
            xsec = reference.get("rate_ref_xsec")
            if torch.is_tensor(xsec) and xsec.numel() == n_rows:
                xsec_flat = xsec.detach().cpu().float().reshape(-1)
                mask &= torch.isfinite(xsec_flat) & (xsec_flat > 0.0)
            weight = reference.get("rate_ref_weight")
            if torch.is_tensor(weight) and weight.numel() == n_rows:
                weight_flat = weight.detach().cpu().float().reshape(-1)
                mask &= torch.isfinite(weight_flat) & (weight_flat > 0.0)
            for row_index in torch.nonzero(mask, as_tuple=False).reshape(-1).tolist():
                rows.append(_ReferenceRow(group_id=int(gid), row_index=int(row_index)))
        if not rows:
            raise ValueError("spline reference-rate dataset has no finite positive reference rows")
        self._rows = tuple(rows)
        self._row_group_ids = torch.as_tensor([row.group_id for row in self._rows], dtype=torch.long)
        self._row_indices = torch.as_tensor([row.row_index for row in self._rows], dtype=torch.long)

    def close(self) -> None:
        self.exposure_dataset.close()

    def __getstate__(self) -> dict[str, Any]:
        self.exposure_dataset.close()
        return dict(self.__dict__)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self._rows[int(idx)]
        reference = self.reference_by_group[row.group_id]
        ref_row: dict[str, torch.Tensor] = {}
        for key, value in reference.items():
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] > row.row_index:
                ref_row[key] = value[row.row_index]
        if self.reference_energy_sampling.enabled:
            ref_row = self._sample_single_reference_row(row.group_id, ref_row)
        return {
            "reference": ref_row,
            "__group_info__": self.group_info,
        }

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, Any]]:
        if self.prebatch_reference_rows:
            return [self._prebatched_rows(indices)]
        return [self[int(idx)] for idx in indices]

    def _prebatched_rows(self, indices: Sequence[int]) -> dict[str, Any]:
        if not indices:
            raise ValueError("cannot prebatch an empty spline-reference index list")
        idx = torch.as_tensor([int(index) for index in indices], dtype=torch.long)
        if bool((idx < 0).any()) or bool((idx >= len(self)).any()):
            bad = int(idx[(idx < 0) | (idx >= len(self))][0].item())
            raise IndexError(bad)
        if self.cache_full_reference_batch and idx.numel() == len(self) and torch.equal(
            idx,
            torch.arange(len(self), dtype=torch.long),
        ):
            if self._cached_full_reference_batch is None:
                self._cached_full_reference_batch = self._materialize_prebatched_rows(idx)
            if self.reference_energy_sampling.enabled:
                return self._sample_prebatched_reference_rows(self._cached_full_reference_batch)
            return self._cached_full_reference_batch
        batch = self._materialize_prebatched_rows(idx)
        if self.reference_energy_sampling.enabled:
            return self._sample_prebatched_reference_rows(batch)
        return batch

    def _materialize_prebatched_rows(self, idx: torch.Tensor) -> dict[str, Any]:
        gids = self._row_group_ids.index_select(0, idx)
        row_indices = self._row_indices.index_select(0, idx)
        unique_gids = torch.unique(gids, sorted=True)
        references = [self.reference_by_group[int(gid.item())] for gid in unique_gids]
        common_keys = set.intersection(
            *(
                {
                    key
                    for key, value in reference.items()
                    if torch.is_tensor(value) and value.ndim > 0
                }
                for reference in references
            )
        )
        reference_batch: dict[str, torch.Tensor] = {}
        for key in sorted(common_keys):
            template = references[0][key]
            if not torch.is_tensor(template) or template.ndim == 0:
                continue
            out = torch.empty((idx.numel(), *template.shape[1:]), dtype=template.dtype)
            for gid_t in unique_gids:
                gid = int(gid_t.item())
                reference = self.reference_by_group[gid]
                value = reference.get(key)
                if not torch.is_tensor(value) or value.ndim == 0:
                    continue
                positions = torch.nonzero(gids == gid, as_tuple=False).reshape(-1)
                source_rows = row_indices.index_select(0, positions)
                out.index_copy_(0, positions, value.index_select(0, source_rows))
            reference_batch[key] = out
        group_rows = [_group_info_to_tensors(self.group_info[int(gid.item())]) for gid in unique_gids]
        return {
            "reference": reference_batch,
            "group": _cat_rows(group_rows),
            "__prebatched_reference__": True,
        }

    def _next_reference_energy_sampling_draw(self) -> int:
        draw = int(self._reference_energy_sampling_draw)
        self._reference_energy_sampling_draw += 1
        return draw

    def _sample_single_reference_row(self, gid: int, row: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch = {
            "reference": {
                key: value.unsqueeze(0) if torch.is_tensor(value) and value.ndim >= 0 else value
                for key, value in row.items()
            },
            "group": _group_info_to_tensors(self.group_info[int(gid)]),
            "__prebatched_reference__": True,
        }
        sampled = self._sample_prebatched_reference_rows(batch)["reference"]
        return {
            key: value.squeeze(0) if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == 1 else value
            for key, value in sampled.items()
        }

    def _sample_prebatched_reference_rows(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        reference = batch.get("reference")
        if not isinstance(reference, Mapping):
            return dict(batch)
        required = ("initial_pdg", "initial_p4", "initial_mask", "rate_group_id")
        if any(key not in reference or not torch.is_tensor(reference[key]) for key in required):
            raise ValueError("reference energy sampling requires initial_pdg, initial_p4, initial_mask, and rate_group_id")
        ref_out: dict[str, torch.Tensor] = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in reference.items()
        }
        group_out = {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in (batch.get("group", {}) if isinstance(batch.get("group"), Mapping) else {}).items()
        }
        gids = ref_out["rate_group_id"].long().reshape(-1)
        draw_index = self._next_reference_energy_sampling_draw()
        for gid_t in torch.unique(gids, sorted=True):
            gid = int(gid_t.item())
            rows = gids == gid
            if not bool(rows.any().item()):
                continue
            row_idx = torch.nonzero(rows, as_tuple=False).reshape(-1)
            table = self.exposure_dataset._spline_table_for_group(gid)
            if table is None:
                raise ValueError(f"reference energy sampling requires a resolved GENIE XML spline table for rate group {gid}")
            base_energy = _projectile_energy_from_initial_arrays(
                ref_out["initial_pdg"][row_idx].detach().cpu().numpy(),
                ref_out["initial_p4"][row_idx].detach().cpu().numpy(),
                ref_out["initial_mask"][row_idx].detach().cpu().numpy(),
            )
            sampled_energy, _anchor_mask = sample_reference_energies(
                base_energy,
                table=table,
                config=self.reference_energy_sampling,
                group_id=gid,
                draw_index=draw_index,
            )
            sampled_p4 = _set_projectile_energy(
                ref_out["initial_pdg"][row_idx],
                ref_out["initial_p4"][row_idx],
                ref_out["initial_mask"][row_idx],
                sampled_energy,
            )
            ref_out["initial_p4"].index_copy_(0, row_idx, sampled_p4)
            sampled_xsec = table.xsec_at(sampled_energy)
            xsec_t = torch.as_tensor(sampled_xsec, dtype=torch.float32)
            if "rate_ref_xsec" not in ref_out or not torch.is_tensor(ref_out["rate_ref_xsec"]):
                ref_out["rate_ref_xsec"] = torch.empty(gids.shape[0], dtype=torch.float32)
            ref_out["rate_ref_xsec"].index_copy_(0, row_idx, xsec_t.to(dtype=ref_out["rate_ref_xsec"].dtype))
        if "initial_p4_feat" in ref_out and torch.is_tensor(ref_out["initial_p4_feat"]):
            p4_stats = P4Stats.from_mapping(dict(self.exposure_dataset.preprocess_stats.get("initial_p4", {})))
            ref_out["initial_p4_feat"] = transform_p4(
                ref_out["initial_p4"],
                p4_stats,
                self.exposure_dataset.transform_config,
            ).to(dtype=torch.float32)
        return {
            "reference": ref_out,
            "group": group_out,
            "__prebatched_reference__": True,
        }


_H5_ROW_SPAN_FACTOR = 8
_H5_ROW_SPAN_MIN = 4096


def _h5_row_plan(local_indices: Sequence[int]) -> _H5RowPlan:
    idx = np.asarray([int(i) for i in local_indices], dtype=np.int64)
    if idx.ndim != 1 or idx.size == 0:
        raise ValueError("HDF5 row reads require at least one one-dimensional row index")
    unique_idx, inverse = np.unique(idx, return_inverse=True)
    if unique_idx[0] < 0:
        raise IndexError(int(unique_idx[0]))
    if unique_idx.size == idx.size and np.array_equal(idx, unique_idx):
        inverse = np.arange(idx.size, dtype=np.int64)
    return _H5RowPlan(unique_idx.astype(np.int64, copy=False), inverse.astype(np.int64, copy=False))


def _read_h5_rows(
    dataset: h5py.Dataset,
    row_plan: _H5RowPlan,
    *,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    unique_idx = row_plan.unique_indices
    first = int(unique_idx[0])
    last = int(unique_idx[-1])
    span = last - first + 1
    if span <= max(_H5_ROW_SPAN_MIN, int(unique_idx.size) * _H5_ROW_SPAN_FACTOR):
        value = np.asarray(dataset[first : last + 1])
        if span != unique_idx.size:
            value = value[unique_idx - first]
    else:
        chunks = []
        start = first
        previous = first
        for raw_current in unique_idx[1:]:
            current = int(raw_current)
            if current == previous + 1:
                previous = current
                continue
            chunks.append(np.asarray(dataset[start : previous + 1]))
            start = previous = current
        chunks.append(np.asarray(dataset[start : previous + 1]))
        value = np.concatenate(chunks, axis=0)
    if not np.array_equal(row_plan.inverse, np.arange(row_plan.inverse.size, dtype=np.int64)):
        value = value[row_plan.inverse]
    if dtype is not None:
        value = value.astype(dtype, copy=False)
    return value


def _read_h5_rows_tail(
    dataset: h5py.Dataset,
    row_plan: _H5RowPlan,
    tail: tuple[Any, ...],
    *,
    dtype: np.dtype | type | None = None,
) -> np.ndarray:
    unique_idx = row_plan.unique_indices
    first = int(unique_idx[0])
    last = int(unique_idx[-1])
    span = last - first + 1

    def read_span(start: int, stop: int) -> np.ndarray:
        return np.asarray(dataset[(slice(start, stop + 1), *tail)])

    if span <= max(_H5_ROW_SPAN_MIN, int(unique_idx.size) * _H5_ROW_SPAN_FACTOR):
        value = read_span(first, last)
        if span != unique_idx.size:
            value = value[unique_idx - first]
    else:
        chunks = []
        start = first
        previous = first
        for raw_current in unique_idx[1:]:
            current = int(raw_current)
            if current == previous + 1:
                previous = current
                continue
            chunks.append(read_span(start, previous))
            start = previous = current
        chunks.append(read_span(start, previous))
        value = np.concatenate(chunks, axis=0)
    if not np.array_equal(row_plan.inverse, np.arange(row_plan.inverse.size, dtype=np.int64)):
        value = value[row_plan.inverse]
    if dtype is not None:
        value = value.astype(dtype, copy=False)
    return value


def _rate_row_at(rows: Mapping[str, np.ndarray], row_idx: int) -> dict[str, Any]:
    return {key: value[int(row_idx)] for key, value in rows.items()}


def collate_exposure_rate_batches(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot collate an empty exposure-rate batch")
    ref_by_group = rows[0]["__reference_by_group__"]
    group_info = rows[0]["__group_info__"]
    event_rows = [{key: value for key, value in row.items() if not key.startswith("__")} for row in rows]
    event = _stack_rows(event_rows)
    gids = event["rate_group_id"].long()
    unique_gids = torch.unique(gids, sorted=True)
    estimator = torch.zeros_like(event["rate_event_weight"], dtype=torch.float32)
    group_rows: list[dict[str, torch.Tensor]] = []
    reference_rows: list[dict[str, torch.Tensor]] = []
    for gid_t in unique_gids:
        gid = int(gid_t.item())
        if gid not in ref_by_group:
            raise ValueError(f"rate group {gid} has no loaded reference rows")
        if gid not in group_info:
            raise ValueError(f"rate group {gid} has no loaded group stats")
        rows_in_group = gids == gid
        n_batch = int(rows_in_group.sum().item())
        n_full = max(int(group_info[gid].get("rate_group_event_count", 0)), 1)
        estimator[rows_in_group] = event["rate_event_weight"][rows_in_group] * (float(n_full) / float(max(n_batch, 1)))
        reference_rows.append(ref_by_group[gid])
        group_rows.append(_group_info_to_tensors(group_info[gid]))
    event["rate_event_estimator_weight"] = estimator
    return {
        "event": event,
        "reference": _cat_rows(reference_rows),
        "group": _cat_rows(group_rows),
    }


def collate_spline_reference_rate_batches(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot collate an empty spline-reference rate batch")
    if len(rows) == 1 and rows[0].get("__prebatched_reference__"):
        return {
            "reference": dict(rows[0]["reference"]),
            "group": dict(rows[0]["group"]),
        }
    group_info = rows[0]["__group_info__"]
    reference = _stack_rows([row["reference"] for row in rows])
    if "rate_group_id" not in reference:
        raise ValueError("spline-reference rate rows are missing rate_group_id")
    unique_gids = torch.unique(reference["rate_group_id"].long(), sorted=True)
    group_rows: list[dict[str, torch.Tensor]] = []
    for gid_t in unique_gids:
        gid = int(gid_t.item())
        if gid not in group_info:
            raise ValueError(f"rate group {gid} has no loaded group stats")
        group_rows.append(_group_info_to_tensors(group_info[gid]))
    return {
        "reference": reference,
        "group": _cat_rows(group_rows),
    }


def _stack_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
    keys = set().union(*(row.keys() for row in rows))
    out: dict[str, torch.Tensor] = {}
    for key in sorted(keys):
        values = [row[key] for row in rows if key in row]
        if values and all(torch.is_tensor(value) for value in values):
            out[key] = torch.stack([value for value in values], dim=0)
    return out


def _cat_rows(rows: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    if not rows:
        raise ValueError("cannot concatenate empty rows")
    keys = set(rows[0])
    out: dict[str, torch.Tensor] = {}
    for key in sorted(keys):
        if any(key not in row for row in rows):
            continue
        values = [row[key] for row in rows]
        if all(torch.is_tensor(value) for value in values):
            out[key] = torch.cat(values, dim=0)
    return out


def _group_info_to_tensors(info: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    mode = str(info.get("normalization_mode", "frozen_offset"))
    return {
        "rate_group_id": torch.tensor([int(info["rate_group_id"])], dtype=torch.long),
        "rate_norm_group_id": torch.tensor([int(info.get("rate_norm_group_id", info["rate_group_id"]))], dtype=torch.long),
        "rate_group_event_count": torch.tensor([int(info.get("rate_group_event_count", 0))], dtype=torch.long),
        "rate_group_event_weight_sum": torch.tensor([float(info.get("rate_group_event_weight_sum", 0.0))], dtype=torch.float32),
        "rate_group_event_weight2_sum": torch.tensor([float(info.get("rate_group_event_weight2_sum", 0.0))], dtype=torch.float32),
        "target_pdg_or_code": torch.tensor([int(info.get("target_pdg_or_code", 0))], dtype=torch.long),
        "projectile_pdg": torch.tensor([int(info.get("projectile_pdg", 0))], dtype=torch.long),
        "normalization_mode_id": torch.tensor([NORMALIZATION_MODE_ID.get(mode, -1)], dtype=torch.long),
        "normalization_has_anchor": torch.tensor([bool(info.get("normalization_has_anchor", False))], dtype=torch.bool),
        "log_integral_target": torch.tensor([float(info.get("log_integral_target", np.nan))], dtype=torch.float32),
        "normalization_weight": torch.tensor([float(info.get("normalization_weight", 0.0))], dtype=torch.float32),
        "exposure": torch.tensor([float(info.get("exposure", np.nan))], dtype=torch.float32),
        "observed_weight_sum": torch.tensor([float(info.get("observed_weight_sum", np.nan))], dtype=torch.float32),
    }
