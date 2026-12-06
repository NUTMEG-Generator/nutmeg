from __future__ import annotations

import numpy as np

from .histogramming import HistogramRaw, bin_volumes
from .schema import NormalizationSpec


def normalize_histogram(raw: HistogramRaw, spec: NormalizationSpec) -> tuple[np.ndarray, dict[str, object]]:
    kind = spec.kind
    metadata: dict[str, object] = {"kind": kind}
    if kind == "shape":
        total = float(raw.sumw.sum())
        values = raw.sumw / total if total > 0.0 else np.zeros_like(raw.sumw, dtype=np.float64)
        metadata["shape_sumw_total"] = total
    elif kind == "absolute":
        values = raw.sumw.astype(np.float64, copy=True)
        if spec.bin_width_normalized:
            values = values / bin_volumes(raw.bin_edges)
        metadata["units"] = spec.units or "arbitrary_weighted_events"
    elif kind == "count":
        measure = str(spec.count_measure or "entry")
        if measure == "entry":
            values = raw.entries.astype(np.float64, copy=True)
        elif measure == "event_weight":
            values = raw.sumw.astype(np.float64, copy=True)
        else:
            raise ValueError(f"unsupported count measure: {measure}")
        metadata["count_measure"] = measure
    elif kind == "ratio":
        raise ValueError("ratio normalization is built from numerator/denominator histograms")
    else:
        raise ValueError(f"unsupported normalization mode: {kind}")
    metadata["density"] = bool(spec.density)
    metadata["bin_width_normalized"] = bool(spec.bin_width_normalized)
    return values, metadata


def normalize_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    numerator_edges: list[np.ndarray],
    denominator_edges: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if len(numerator_edges) != len(denominator_edges):
        raise ValueError("ratio numerator and denominator dimensions differ")
    for left, right in zip(numerator_edges, denominator_edges, strict=True):
        if not np.array_equal(np.asarray(left), np.asarray(right)):
            raise ValueError("ratio numerator and denominator bin edges differ")
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    if numerator.shape != denominator.shape:
        raise ValueError("ratio numerator and denominator shapes differ")
    invalid = denominator == 0.0
    ratio = np.full(numerator.shape, np.nan, dtype=np.float64)
    ratio[~invalid] = numerator[~invalid] / denominator[~invalid]
    return ratio, invalid
