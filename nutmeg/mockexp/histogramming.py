from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class HistogramRaw:
    sumw: np.ndarray
    sumw2: np.ndarray
    entries: np.ndarray
    bin_edges: list[np.ndarray]
    selected_events: int
    valid_events: int
    underflow: float
    overflow: float
    nan_dropped: int
    in_range_mask: np.ndarray


def fill_histogram(
    values: Sequence[np.ndarray],
    weights: np.ndarray,
    bin_edges: Sequence[np.ndarray],
    selected_mask: np.ndarray,
    *,
    drop_nan: bool = True,
) -> HistogramRaw:
    selected = np.asarray(selected_mask, dtype=np.bool_)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape[0] != selected.shape[0]:
        raise ValueError("weights and selected_mask must have matching row counts")
    edges = [np.asarray(edge, dtype=np.float64) for edge in bin_edges]
    for edge in edges:
        if edge.ndim != 1 or edge.size < 2 or not np.all(np.diff(edge) > 0.0):
            raise ValueError("bin edges must be one-dimensional and strictly increasing")

    selected_count = int(selected.sum())
    if not edges:
        valid = selected & np.isfinite(weights)
        sumw = np.asarray([weights[valid].sum()], dtype=np.float64)
        sumw2 = np.asarray([np.square(weights[valid]).sum()], dtype=np.float64)
        entries = np.asarray([valid.sum()], dtype=np.int64)
        return HistogramRaw(
            sumw=sumw,
            sumw2=sumw2,
            entries=entries,
            bin_edges=[],
            selected_events=selected_count,
            valid_events=int(valid.sum()),
            underflow=0.0,
            overflow=0.0,
            nan_dropped=selected_count - int(valid.sum()),
            in_range_mask=valid,
        )

    arrays = [np.asarray(value, dtype=np.float64) for value in values]
    if len(arrays) != len(edges):
        raise ValueError("number of observable arrays must match number of bin-edge arrays")
    finite = np.isfinite(weights)
    for array in arrays:
        if array.shape[0] != selected.shape[0]:
            raise ValueError("observable arrays and selected_mask must have matching row counts")
        finite &= np.isfinite(array)
    valid = selected & finite if drop_nan else selected
    nan_dropped = int(selected_count - valid.sum())

    under = np.zeros(selected.shape, dtype=np.bool_)
    over = np.zeros(selected.shape, dtype=np.bool_)
    in_range = valid.copy()
    for array, edge in zip(arrays, edges, strict=True):
        dim_under = array < edge[0]
        dim_over = array > edge[-1]
        under |= valid & dim_under
        over |= valid & dim_over
        in_range &= ~(dim_under | dim_over)

    sample = np.stack([array[in_range] for array in arrays], axis=-1) if int(in_range.sum()) else np.empty((0, len(arrays)))
    hist, _ = np.histogramdd(sample, bins=edges, weights=weights[in_range])
    hist2, _ = np.histogramdd(sample, bins=edges, weights=np.square(weights[in_range]))
    entries, _ = np.histogramdd(sample, bins=edges)
    return HistogramRaw(
        sumw=np.asarray(hist, dtype=np.float64),
        sumw2=np.asarray(hist2, dtype=np.float64),
        entries=np.asarray(entries, dtype=np.int64),
        bin_edges=edges,
        selected_events=selected_count,
        valid_events=int(in_range.sum()),
        underflow=float(weights[under].sum()),
        overflow=float(weights[over].sum()),
        nan_dropped=nan_dropped,
        in_range_mask=in_range,
    )


def bin_volumes(bin_edges: Sequence[np.ndarray]) -> np.ndarray:
    if not bin_edges:
        return np.ones((1,), dtype=np.float64)
    widths = [np.diff(np.asarray(edge, dtype=np.float64)) for edge in bin_edges]
    volume = widths[0]
    for width in widths[1:]:
        volume = np.multiply.outer(volume, width)
    return np.asarray(volume, dtype=np.float64)
