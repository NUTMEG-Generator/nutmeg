from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .schema import MeasurementSpec


def unsupported_bin_details(
    spec: MeasurementSpec,
    edges: Sequence[np.ndarray],
    target: np.ndarray,
    proposal_entries: np.ndarray,
    flat_bins: Sequence[int],
) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    dims = _bin_dims(edges)
    target_arr = np.asarray(target, dtype=np.float64).reshape(-1)
    entries = np.asarray(proposal_entries, dtype=np.int64).reshape(-1)
    for flat in flat_bins:
        flat_i = int(flat)
        coords = _flat_bin_coords(flat_i, dims)
        details.append(
            {
                "measurement_id": spec.measurement_id,
                "split": spec.split,
                "signal": spec.support.signal,
                "flat_bin": flat_i,
                "bin_coords": coords,
                "observable_bins": _observable_bin_ranges(spec, edges, coords),
                "target_mass": float(target_arr[flat_i]) if 0 <= flat_i < target_arr.size else 0.0,
                "proposal_entries": int(entries[flat_i]) if 0 <= flat_i < entries.size else 0,
            }
        )
    return details


def apply_unsupported_bin_policy(
    spec: MeasurementSpec,
    edges: Sequence[np.ndarray],
    target: np.ndarray,
    proposal_entries: np.ndarray,
    unsupported_details: Sequence[dict[str, Any]],
    *,
    effective_kind: str,
    policy: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    policy = _normalize_policy(policy)
    repaired = np.asarray(target, dtype=np.float64).reshape(-1).copy()
    if not unsupported_details or policy == "warn":
        return repaired, []
    if policy == "stop":
        first = unsupported_details[0]
        raise ValueError(
            f"{spec.measurement_id}: target has {len(unsupported_details)} positive bin(s) with no proposal support; "
            f"first unsupported flat bin is {first.get('flat_bin')}"
        )
    if policy != "redistribute-nearest":
        raise ValueError(f"unsupported unsupported-bin policy: {policy}")
    if effective_kind != "shape":
        raise ValueError(
            f"{spec.measurement_id}: unsupported-bin policy 'redistribute-nearest' is only valid for shape targets; "
            f"got effective kind {effective_kind!r}"
        )

    entries = np.asarray(proposal_entries, dtype=np.int64).reshape(-1)
    supported = np.flatnonzero(entries > 0)
    if supported.size == 0:
        raise ValueError(f"{spec.measurement_id}: cannot redistribute unsupported bins because proposal has no supported bins")
    dims = _bin_dims(edges)
    centers = _flat_bin_centers(edges, dims)
    repairs: list[dict[str, Any]] = []
    for detail in unsupported_details:
        source = int(detail["flat_bin"])
        if source < 0 or source >= repaired.size:
            continue
        mass = float(repaired[source])
        if mass <= 0.0:
            continue
        destination = int(_nearest_supported_bin(source, supported, centers))
        if destination == source:
            continue
        repaired[source] = 0.0
        repaired[destination] += mass
        dest_coords = _flat_bin_coords(destination, dims)
        repairs.append(
            {
                "measurement_id": spec.measurement_id,
                "split": spec.split,
                "signal": spec.support.signal,
                "policy": policy,
                "source_flat_bin": source,
                "source_bin_coords": list(detail.get("bin_coords", [])),
                "destination_flat_bin": destination,
                "destination_bin_coords": dest_coords,
                "destination_observable_bins": _observable_bin_ranges(spec, edges, dest_coords),
                "moved_target_mass": mass,
            }
        )
    total = float(np.nansum(repaired))
    if total > 0.0:
        repaired /= total
    return repaired, repairs


def _normalize_policy(policy: str) -> str:
    value = str(policy or "warn").strip().lower().replace("_", "-")
    aliases = {
        "none": "warn",
        "report": "warn",
        "error": "stop",
        "raise": "stop",
        "nearest": "redistribute-nearest",
        "merge-nearest": "redistribute-nearest",
    }
    return aliases.get(value, value)


def _bin_dims(edges: Sequence[np.ndarray]) -> tuple[int, ...]:
    if not edges:
        return (1,)
    return tuple(max(int(len(edge)) - 1, 1) for edge in edges)


def _flat_bin_coords(flat_bin: int, dims: Sequence[int]) -> list[int]:
    if not dims:
        return [0]
    return [int(value) for value in np.unravel_index(int(flat_bin), tuple(int(dim) for dim in dims))]


def _observable_bin_ranges(
    spec: MeasurementSpec,
    edges: Sequence[np.ndarray],
    coords: Sequence[int],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, observable in enumerate(spec.observables):
        edge = np.asarray(edges[idx], dtype=np.float64)
        coord = int(coords[idx]) if idx < len(coords) else 0
        lo_i = int(np.clip(coord, 0, max(edge.size - 2, 0)))
        hi_i = lo_i + 1
        out.append(
            {
                "observable": observable.name,
                "bin": coord,
                "low": float(edge[lo_i]) if edge.size else None,
                "high": float(edge[hi_i]) if hi_i < edge.size else None,
            }
        )
    return out


def _flat_bin_centers(edges: Sequence[np.ndarray], dims: Sequence[int]) -> np.ndarray:
    if not edges:
        return np.zeros((1, 1), dtype=np.float64)
    axes: list[np.ndarray] = []
    for edge in edges:
        edge = np.asarray(edge, dtype=np.float64)
        center = 0.5 * (edge[:-1] + edge[1:])
        span = float(np.nanmax(center) - np.nanmin(center)) if center.size else 0.0
        if span > 0.0:
            center = (center - float(np.nanmin(center))) / span
        axes.append(center.astype(np.float64))
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return coords.reshape(int(np.prod(dims, dtype=np.int64)), len(axes))


def _nearest_supported_bin(source: int, supported: np.ndarray, centers: np.ndarray) -> int:
    if centers.shape[0] <= int(source):
        return int(supported[0])
    delta = centers[supported] - centers[int(source)]
    dist2 = np.square(delta).sum(axis=1)
    return int(supported[int(np.argmin(dist2))])
