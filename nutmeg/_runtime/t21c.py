"""Lightweight BRC chart compatibility shim for NUTMEG internal runtime."""
from __future__ import annotations

from pathlib import Path

import torch

from nutmeg._runtime._brc import (
    full_event_cm_angular_chart as angular_chart,
    full_event_cm_brc as brc,
    full_event_cm_brc_stage_a as brc_stage_a,
    full_event_cm_invariants_first as invariants_first,
    full_event_cm_peel as peel,
)

ROOT = str(Path(__file__).resolve().parent)
SRC = ROOT
INIT_KEYS = (
    "initial_p4",
    "initial_mask",
    "initial_species_id",
    "initial_properties",
    "projectile_index",
    "initial_masses",
)
MN = 0.9382720813
WIN = dict(
    qe=(0.90, 1.00),
    dip1=(1.07, 1.15),
    delta=(1.18, 1.30),
    dip2=(1.36, 1.44),
    second=(1.48, 1.66),
)
POLAR_KINDS = {
    "merc": dict(polar="mercator", lam=None),
    "tlin1": dict(polar="tlin", lam=1.0),
    "tlin0p01": dict(polar="tlin", lam=0.01),
}

brc_kmag = brc_stage_a.brc_kmag
scalar_context = invariants_first.scalar_context
mercator_from_direction = angular_chart.mercator_from_direction
direction_from_mercator = angular_chart.direction_from_mercator


@torch.no_grad()
def add_block_u(tab, chunk: int = 262144):
    """Mercator polar u per split recovered from t-code (c, logY; float64 inverse)."""
    out = torch.zeros_like(tab["c"])
    for s in range(0, len(out), chunk):
        c = tab["c"][s : s + chunk].double()
        Y = torch.exp(tab["logY"][s : s + chunk].double()).clamp_min(1e-300)
        u = brc.u_from_tlin(c, Y)
        out[s : s + chunk] = u.masked_fill(~tab["present"][s : s + chunk, :, 1], 0).float()
    tab["u_blk"] = out
    return tab
