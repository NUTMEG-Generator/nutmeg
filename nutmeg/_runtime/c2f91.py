"""Endpoint-relative overlap arithmetic for K91's fixed asinh-grid heads."""
from __future__ import annotations

from decimal import Decimal, localcontext
from functools import lru_cache
import math

import torch


def _hypot(x, scale):
    return torch.hypot(x, torch.full_like(x, scale))


def asinh_difference(x, other, distance, scale):
    """asinh(other/scale)-asinh(x/scale) with a supplied physical difference."""
    ratio = distance / (_hypot(x, scale) + _hypot(other, scale))
    small = ratio.abs() < 0.75
    stable = 2 * torch.atanh(torch.where(small, ratio, 0.0))
    return torch.where(small, stable, torch.asinh(other / scale) - torch.asinh(x / scale))


def sinh_difference(x, delta, scale):
    """s*sinh(asinh(x/s)+delta)-x without subtracting nearly equal x values."""
    half = delta / 2
    midpoint = torch.asinh(x / scale) + half
    return 2 * (scale * torch.cosh(midpoint)) * torch.sinh(half)


def _window(head, width, upper):
    lower = upper - width
    span = asinh_difference(lower, upper, width, head.s)
    # The ordinary implementation remains exact for its original inputs.
    # Only shift windows for which subtracting two rounded asinh values would
    # lose substantial information about overlap or leaf position.
    abs_u = torch.asinh(upper / head.s)
    threshold = (2 ** 24 * torch.finfo(upper.dtype).eps) * abs_u.abs().clamp_min(1)
    return lower, span, abs_u, (span <= threshold) & (width > 0)


@lru_cache(maxsize=2048)
def _edge_expansion(u, scale):
    """Split the exact physical inverse of a rounded grid edge into two floats."""
    with localcontext() as ctx:
        ctx.prec = 60
        eu = Decimal.from_float(u).exp()
        x = Decimal.from_float(scale) * (eu - 1 / eu) / 2
        rounded = float(x)
        return rounded, float(x - Decimal.from_float(rounded))


def _edge_relative(head, edge_u, upper):
    edge_x = head.s * torch.sinh(edge_u)
    # A rounded inverse moves a mathematical leaf edge by roughly an ulp.
    # Resolve that last bit only when it can affect the relative calculation.
    # Subtracting its leading float from the nearby physical anchor is exact
    # by Sterbenz's lemma; the second float locates even sub-ulp overlaps.
    distance = edge_x - upper
    threshold = (16 * torch.finfo(upper.dtype).eps) * _hypot(edge_x, head.s)
    close = distance.abs() <= threshold
    if bool(close.any()):
        values = torch.unique(edge_u[close])
        for u in values.detach().cpu().tolist():
            high, low = _edge_expansion(u, head.s)
            distance = torch.where(edge_u == u, (high - upper) + low, distance)
    return asinh_difference(upper, edge_x, distance, head.s)


def _children(head, g, upper, span, abs_u, parent, level):
    extent = head.K ** (head.D - 1 - level)
    child = torch.arange(head.K, device=parent.device)
    index = (parent[:, None] * head.K + child[None]) * extent
    e0, e1 = head.edge(index), head.edge(index + extent)
    upper = upper[:, None]
    d0 = _edge_relative(head, e0, upper)
    d1 = _edge_relative(head, e1, upper)
    low = torch.maximum(d0, -span[:, None])
    high = torch.minimum(d1, torch.zeros_like(d1))
    overlap = high - low
    mask = overlap > 0
    ulo = (abs_u - span).clamp(head.u0, head.u1)
    uhi = abs_u.clamp(head.u0, head.u1)
    raw = head.mlp(head._features(g, ulo, uhi, parent, level)).double()
    if head.overlap_offset:
        raw = raw + torch.log(torch.where(mask, overlap, 1.0)) - torch.log(e1 - e0)
    # An invalid ancestor still needs finite backward values. Its mask is
    # returned separately and it is never admitted as a scored or drawn point.
    soft_mask = mask | ~mask.any(-1, keepdim=True)
    return raw.masked_fill(~soft_mask, -torch.inf), mask, low, high, overlap


def _leaf_relative(head, x, upper, right, abs_u):
    point = asinh_difference(upper, x, -right, head.s)
    j, _ = head.leaf_of(abs_u + point)
    d0 = _edge_relative(head, head.edge(j), upper)
    j = torch.where(point < d0, j - 1, j).clamp(0, head.N - 1)
    d1 = _edge_relative(head, head.edge(j + 1), upper)
    j = torch.where(point >= d1, j + 1, j).clamp(0, head.N - 1)
    grid_lo = _edge_relative(head, head.edge(torch.zeros_like(j)), upper)
    grid_hi = _edge_relative(head, head.edge(torch.full_like(j, head.N)), upper)
    return j, (point >= grid_lo) & (point <= grid_hi)


def _score_relative(head, g, upper, width, left, right):
    _, span, abs_u, _ = _window(head, width, upper)
    x = upper - right
    leaf, grid_ok = _leaf_relative(head, x, upper, right, abs_u)
    valid = (left >= 0) & (right >= 0) & (width > 0) & grid_ok
    lp = torch.zeros_like(upper)
    for level in range(head.D):
        extent = head.K ** (head.D - 1 - level)
        parent, digit = leaf // (head.K * extent), (leaf // extent) % head.K
        logits, good, _, _, overlap = _children(head, g, upper, span, abs_u, parent, level)
        digit = digit[:, None]
        valid = valid & good.gather(-1, digit)[:, 0]
        lp = lp + torch.log_softmax(logits, -1).gather(-1, digit)[:, 0]
    leaf_overlap = overlap.gather(-1, digit)[:, 0]
    logp = lp - torch.log(torch.where(leaf_overlap > 0, leaf_overlap, 1.0)) - torch.log(_hypot(x, head.s))
    return torch.where(valid, logp, -torch.inf), valid


def log_prob_xi(head, g, x, xlo, xhi, *, left, right, width):
    """Evaluate the original C2F measure with exact distances for narrow windows."""
    _, _, _, narrow = _window(head, width, xhi)
    if not bool(narrow.any()):
        return head.log_prob_xi(g, x, xlo, xhi)
    if bool(narrow.all()):
        return _score_relative(head, g, xhi, width, left, right)
    base = ~narrow
    logits, ok = head.log_prob_xi(g[base], x[base], xlo[base], xhi[base])
    special, special_ok = _score_relative(head, g[narrow], xhi[narrow], width[narrow], left[narrow], right[narrow])
    result = torch.empty_like(xhi)
    valid = torch.empty_like(narrow)
    result[base], result[narrow] = logits, special
    valid[base], valid[narrow] = ok, special_ok
    return result, valid


def _sample_relative(head, g, upper, width, generator):
    lower, span, abs_u, _ = _window(head, width, upper)
    parent = torch.zeros(len(upper), dtype=torch.long, device=upper.device)
    valid = width > 0
    for level in range(head.D):
        logits, good, low, high, overlap = _children(head, g, upper, span, abs_u, parent, level)
        digit = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
        valid = valid & good.gather(-1, digit)[:, 0]
        parent = parent * head.K + digit[:, 0]
    a = low.gather(-1, digit)[:, 0]
    b = high.gather(-1, digit)[:, 0]
    overlap = overlap.gather(-1, digit)[:, 0]
    uniform = torch.rand(upper.shape, dtype=torch.float64, device=upper.device, generator=generator)
    du_left = (a + span) + uniform * overlap
    du_right = -b + (1 - uniform) * overlap
    left = sinh_difference(lower, du_left, head.s)
    right = -sinh_difference(upper, -du_right, head.s)
    x = torch.where(left < right, lower + left, upper - right)
    valid = valid & (overlap > 0) & (left > 0) & (right > 0)
    return x, abs_u - du_right, parent, valid, left, right


def _sample_regular(head, g, lower, upper, generator):
    x, u, leaf, valid = head.sample_xi(g, lower, upper, generator=generator)
    ulo, uhi = head.u_window(lower, upper)
    low_clip = torch.asinh(lower / head.s) < head.u0
    high_clip = torch.asinh(upper / head.s) > head.u1
    gridlo = head.s * math.sinh(head.u0)
    gridhi = head.s * math.sinh(head.u1)
    a = torch.where(low_clip, gridlo, lower)
    b = torch.where(high_clip, gridhi, upper)
    left = sinh_difference(a, u - ulo, head.s) + torch.where(low_clip, a - lower, 0.0)
    right = -sinh_difference(b, u - uhi, head.s) + torch.where(high_clip, upper - b, 0.0)
    return x, u, leaf, valid, left, right


@torch.no_grad()
def sample_xi(head, g, xlo, xhi, generator=None, *, width):
    """Draw the standard C2F law; return x, u, leaf, validity and both mapped distances."""
    _, _, _, narrow = _window(head, width, xhi)
    if not bool(narrow.any()):
        return _sample_regular(head, g, xlo, xhi, generator)
    if bool(narrow.all()):
        return _sample_relative(head, g, xhi, width, generator)
    base = ~narrow
    regular = _sample_regular(head, g[base], xlo[base], xhi[base], generator)
    special = _sample_relative(head, g[narrow], xhi[narrow], width[narrow], generator)
    outputs = []
    for regular_value, narrow_value in zip(regular, special):
        result = xhi.new_empty(xhi.shape, dtype=regular_value.dtype)
        result[base], result[narrow] = regular_value, narrow_value
        outputs.append(result)
    return tuple(outputs)
