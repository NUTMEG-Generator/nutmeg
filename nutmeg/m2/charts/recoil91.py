"""Precision91 v9 Dekker mass-margin, remnant-recoil shell rounding, and subnormal group-excess helpers."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from . import chart91 as H

UNIT_WIDTH = 1e-100
LOG_UNIT_WIDTH = math.log(UNIT_WIDTH)


def signed_mass_margin(p: Tensor, floor: Tensor) -> Tensor:
    """Compute ``E^2 - |p|^2 - floor^2`` using Dekker two-product and two-sum error compensation."""
    values = torch.cat((p, floor[:, None]), dim=1)
    squares = values.square()
    split = (2**27 + 1.0) * values
    high = split - (split - values)
    low = values - high
    residuals = ((high.square() - squares) + 2 * high * low) + low.square()
    total = squares[:, 0].clone()
    error = residuals[:, 0].clone()
    for j in range(1, values.shape[1]):
        item = -squares[:, j]
        rounded = total + item
        other = rounded - total
        lost = (total - (rounded - other)) + (item - other)
        error = error + (lost - residuals[:, j])
        total = rounded
    return total + error


def carried_excess(raw_gap: Tensor, mass: Tensor, floor: Tensor, previous_floor: Tensor, sampled_gap: Tensor):
    eps = torch.finfo(mass.dtype).eps
    scale = torch.maximum(mass.abs(), previous_floor.abs())
    compare = 64 * eps * scale
    use = (
        torch.isfinite(sampled_gap)
        & (sampled_gap > 0)
        & ((floor - previous_floor).abs() <= compare)
        & (raw_gap.abs() <= compare)
        & ((raw_gap - sampled_gap).abs() <= compare)
    )
    return torch.where(use, sampled_gap, raw_gap), use


def encode_massive_remnant(recoil: Tensor, floor: Tensor, above: Tensor, active: Tensor) -> Tensor:
    eps = torch.finfo(recoil.dtype).eps
    E = recoil[:, 0]
    tiny = active & (floor > 0) & (above > 0) & (above <= 64 * eps * E.square())
    rows = tiny.nonzero().flatten()
    if not len(rows):
        return recoil
    delta = signed_mass_margin(recoil[rows], floor[rows])
    eligible = (delta <= 0) & ((above[rows] - delta).abs() <= 256 * eps * E[rows].square())
    rows, delta = rows[eligible], delta[eligible]
    if not len(rows):
        return recoil
    original = E[rows]
    difference = above[rows] - delta
    nearest = original + difference / (torch.sqrt(original.square() + difference) + original)
    candidate = recoil[rows].clone()
    candidate[:, 0] = nearest
    rounded_outside = signed_mass_margin(candidate, floor[rows]) <= 0
    candidate[:, 0] = torch.where(
        rounded_outside, torch.nextafter(nearest, torch.full_like(nearest, torch.inf)), nearest
    )
    result = recoil.clone()
    result[rows] = candidate
    return result


def emit_terminal_zero_floor(recoil: Tensor, boost: Tensor, basis: Tensor, direction: Tensor, parent_mass: Tensor,
                             daughter_mass: Tensor, remnant_mass: Tensor, pstar: Tensor, floor: Tensor,
                             active: Tensor) -> Tensor:
    eligible = active & (floor == 0) & (remnant_mass > 0)
    idx = eligible.nonzero().flatten()
    if not len(idx):
        return recoil
    original = recoil[idx]
    raw_margin = signed_mass_margin(original, floor[idx])
    epsilon = torch.finfo(parent_mass.dtype).eps
    at_threshold = (parent_mass[idx] - daughter_mass[idx]).abs() <= 64 * epsilon * parent_mass[idx].abs()
    idx = idx[at_threshold | (raw_margin <= 0) | (original[:, 0] <= 0)]
    if not len(idx):
        return recoil
    normal = torch.einsum("bij,bj->bi", basis[idx], direction[idx])
    spatial = -pstar[idx, None] * normal
    energy = torch.hypot(torch.linalg.vector_norm(spatial, dim=1), remnant_mass[idx])
    vector = torch.einsum("bij,bj->bi", boost[idx], torch.cat((energy[:, None], spatial), dim=1))
    uncertain = (signed_mass_margin(vector, floor[idx]) <= 0) | (vector[:, 0] <= 0)
    if bool(uncertain.any()):
        sub = idx[uncertain]
        candidate = vector[uncertain].clone()
        nearest = torch.hypot(torch.linalg.vector_norm(candidate[:, 1:], dim=1), remnant_mass[sub])
        candidate[:, 0] = nearest
        outside = signed_mass_margin(candidate, floor[sub]) <= 0
        candidate[:, 0] = torch.where(outside, torch.nextafter(nearest, torch.full_like(nearest, torch.inf)), nearest)
        vector[uncertain] = candidate
    result = recoil.clone()
    result[idx] = vector
    return result


def encode_terminal_photon(photon: Tensor, daughter_mass: Tensor, floor: Tensor, active: Tensor) -> Tensor:
    eligible = active & (daughter_mass == 0) & (floor == 0) & (photon[:, 0] > 0)
    idx = eligible.nonzero().flatten()
    if not len(idx):
        return photon
    candidate = photon[idx]
    margin = signed_mass_margin(candidate, floor[idx])
    eps = torch.finfo(photon.dtype).eps
    idx = idx[margin.abs() > 32 * eps * candidate[:, 0].square()]
    if not len(idx):
        return photon
    revised = photon.clone()
    revised[idx, 0] = torch.linalg.vector_norm(photon[idx, 1:], dim=1)
    return revised


def _gx_log_h(log_x: Tensor, scale: float, exponent: Tensor) -> Tensor:
    log_ratio = -torch.logaddexp(torch.zeros_like(log_x), math.log(scale) - log_x)
    return log_x + exponent * torch.where(exponent == 0, 0.0, log_ratio)


def group_xs_log_width(top: Tensor, scale: float, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    first = _gx_log_h(top.log(), scale, a)
    return first, _gx_log_h(first, scale, b)


def group_xs_needs_unit(top: Tensor, scale: float, a: Tensor, b: Tensor) -> Tensor:
    _, width = group_xs_log_width(top, scale, a, b)
    return (top > 0) & torch.isfinite(width) & (width < math.log(torch.finfo(top.dtype).tiny))


def group_xs_distances(x: Tensor, lo: Tensor, hi: Tensor, sl: float, sh: float, a: Tensor, b: Tensor):
    left, right, mapped_width, jac = H.bounded_distances(x, lo, hi, sl, sh, a, b)
    normalized = group_xs_needs_unit(hi, sl, a, b) & (lo == 0) & (sl == sh)
    if bool(normalized.any()):
        xx, top, aa, bb = x[normalized], hi[normalized], a[normalized], b[normalized]
        log_first, log_mapped = group_xs_log_width(top, sl, aa, bb)
        edge, ratio, _, _ = H._h_difference_factors(xx, top - xx, sl, aa)
        log_other = _gx_log_h(edge.log(), sl, aa) + ratio.log()
        r = torch.exp(_gx_log_h(xx.log(), sl, aa) - log_first).clamp(0.0, 1.0)
        near_lo = r < 0.5
        log_other = torch.where(near_lo, log_first + torch.log1p(-r), log_other)
        log_ratio = torch.where(near_lo, torch.log1p(-r), log_other - log_first)
        shape = torch.log1p(-r * torch.sigmoid(math.log(sh) - log_other))
        log_from_right = torch.where(near_lo, log_ratio + bb * shape, _gx_log_h(log_other, sh, bb) - log_mapped)
        unit_left = torch.where(xx == 0, 0.0, -torch.expm1(log_from_right))
        unit_right = torch.exp(log_from_right)
        left[normalized] = UNIT_WIDTH * unit_left
        right[normalized] = UNIT_WIDTH * unit_right
        mapped_width[normalized] = UNIT_WIDTH
        jac[normalized] = jac[normalized] - log_mapped + LOG_UNIT_WIDTH
    return left, right, mapped_width, jac


def partner_score_grid(head, g: Tensor, x: Tensor, lo: Tensor, hi: Tensor,
                       left: Tensor, right: Tensor, width: Tensor) -> tuple[Tensor, Tensor]:
    """precision91 grid scorer supporting negative log-width encoding on ultra-narrow partner windows."""
    from .c2f import c2f91_log_prob_xi, tb_single_leaf

    tiny = width < 0
    if not bool(tiny.any()):
        return c2f91_log_prob_xi(head, g, x, lo, hi, left=left, right=right, width=width)
    lp, valid = torch.full_like(width, -torch.inf), torch.zeros_like(tiny)
    if bool((~tiny).any()):
        nt = ~tiny
        lp[nt], valid[nt] = c2f91_log_prob_xi(
            head, g[nt], x[nt], lo[nt], hi[nt], left=left[nt], right=right[nt], width=width[nt]
        )
    _, ok = tb_single_leaf(head, lo[tiny], width[tiny])
    valid[tiny] = ok
    lp[tiny] = torch.where(ok, -width[tiny], -torch.inf)
    return lp, valid


def partner_sample_bounded(head, h: Tensor, args: tuple, gen) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    from .c2f import (
        regular_grid_sample_xi,
        tb_draw_single_leaf,
        tb_invert_fraction,
        tb_log_width,
        tb_requires_log_width,
    )

    def _subset(tup, mask):
        return tuple(x[mask] if isinstance(x, Tensor) and x.ndim else x for x in tup)

    def _regular(h_sub, args_sub):
        lo_s, hi_s = args_sub[:2]
        _, w_s = H.bounded_window(*args_sub, centered=True)
        _, _, _, val_s, l_s, r_s = regular_grid_sample_xi(head, h_sub, lo_s, lo_s + w_s, generator=gen, width=w_s)
        a_s, b_s = H.bounded_inverse_distances(l_s, r_s, *args_sub)
        return torch.where(a_s <= b_s, lo_s + a_s, hi_s - b_s), val_s, a_s, b_s

    lo, hi = args[:2]
    logw = tb_log_width(*args)
    tiny = tb_requires_log_width(logw)
    if not bool(tiny.any()):
        return _regular(h, args)
    value, a, b = (torch.zeros_like(lo) for _ in range(3))
    valid = torch.zeros_like(tiny)
    if bool((~tiny).any()):
        value[~tiny], valid[~tiny], a[~tiny], b[~tiny] = _regular(h[~tiny], _subset(args, ~tiny))
    z0, z1, ok = tb_draw_single_leaf(head, lo[tiny], logw[tiny], gen)
    x, y = tb_invert_fraction(z0, z1, *_subset(args, tiny))
    a[tiny], b[tiny] = x, y
    valid[tiny] = ok & (x > 0) & (y > 0)
    value[tiny] = torch.where(x <= y, lo[tiny] + x, hi[tiny] - y)
    return value, valid, a, b
