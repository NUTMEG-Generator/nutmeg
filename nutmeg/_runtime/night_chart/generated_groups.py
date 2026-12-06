"""Keep all emitted groups when replaying generated events through the scorer."""
from __future__ import annotations

from contextlib import contextmanager

import torch


def _tape(stats):
    top = stats["c59_top"]
    sub = torch.cat([stats.get(k, torch.zeros_like(top)) for k in ("c59_sub", "c61_rem")], 1)
    top_valid = top != 0
    sub_valid = sub != 0
    inside = sub_valid[:, None] & ((top[:, :, None] & sub[:, None]) == sub[:, None])
    exact_parents = (inside.sum(1) == sub_valid).all(1)
    return top, sub, top_valid, inside, exact_parents


def layout(stats):
    """Per-row capacities; report structurally invalid rows without truncating."""
    top, _, top_valid, inside, exact_parents = _tape(stats)
    top_counts = top_valid.sum(1)
    sub_counts = inside.sum(2).max(1).values if top.shape[1] else torch.zeros_like(top_counts)
    return top_counts, sub_counts, exact_parents


@contextmanager
def builder_capacity(rows):
    """Allow the native builder to consume the exact generated tape shape."""
    import bld61

    previous = bld61.NT_ROW, bld61.NSUB
    bld61.NT_ROW = rows["g61_top"].shape[1]
    bld61.NSUB = rows["g61_sub"].shape[2]
    try:
        yield
    finally:
        bld61.NT_ROW, bld61.NSUB = previous


def emission_rows(bt, p, stats):
    """Serialize the entire tape, validating unique parentage before scoring."""
    from t7_draws91 import emission_rows as native_emission_rows
    import bld61

    top, sub, _, _, exact_parents = _tape(stats)
    if not bool(exact_parents.all()):
        raise ValueError("Every generated inner group must belong to exactly one top group")
    tops, subs, _ = layout(stats)
    nt = max(bld61.NT_ROW, int(tops.max()) if len(tops) else 0)
    ns = max(bld61.NSUB, int(subs.max()) if len(subs) else 0)
    stub = dict(g61_top=top.new_empty((0, nt)), g61_sub=sub.new_empty((0, nt, ns)))
    with builder_capacity(stub):
        return native_emission_rows(bt, p, stats)
