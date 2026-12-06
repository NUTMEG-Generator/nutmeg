"""Log-width arithmetic for doubly volume-matched partner-Q intervals."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import c2f91
import chart91 as H


_LOG_HALF = -math.log(2.)
# Treat the entire subnormal range and its immediate normal neighborhood.
# At this scale asinh's linear approximation has no representable
# relative error on the fixed GeV-scale grid.
_LOG_TINY = math.log(torch.finfo(torch.float64).tiny) + math.log(1024.)


def _tensor(x, like):
    return torch.as_tensor(x, dtype=like.dtype, device=like.device)


def _map_log(log_x, scale, exponent):
    log_s = _tensor(scale, log_x).log()
    return log_x - exponent * F.softplus(log_s - log_x)


def log_width(lo, hi, scale_lo, scale_hi, a_lo, a_hi):
    raw = (hi - lo).log()
    first = _map_log(raw, scale_lo, a_lo)
    return _map_log(first, scale_hi, a_hi)


def requires_log_width(value):
    return torch.isfinite(value) & (value < _LOG_TINY)


def _log_complement(log_ratio):
    return torch.where(log_ratio < _LOG_HALF, torch.log1p(-log_ratio.exp()),
                       torch.log(-torch.expm1(log_ratio)))


def _invert_ratio(log_target, log_edge, scale, exponent):
    # log_target = log[h(edge*exp(r))/h(edge)].
    # Its derivative with respect to r is between 1 and 1+exponent.
    offset = log_edge - _tensor(scale, log_edge).log()
    frac = torch.sigmoid(offset)
    low = log_target
    high = log_target / (1 + exponent)
    point = high
    for _ in range(9):
        chord = torch.log1p(frac * torch.expm1(point))
        error = (1 + exponent) * point - exponent * chord - log_target
        low = torch.where(error < 0, point, low)
        high = torch.where(error > 0, point, high)
        derivative = 1 + exponent * torch.sigmoid(-offset - point)
        proposal = point - error / derivative
        point = torch.minimum(torch.maximum(proposal, low), high)
    return point


def invert_fraction(left_fraction, right_fraction, lo, hi, scale_lo, scale_hi, a_lo, a_hi):
    """Return both physical endpoint distances for a draw in normalized mapped mass."""
    span = hi - lo
    log_span = span.log()
    first = _map_log(log_span, scale_lo, a_lo)
    lower_half = left_fraction <= right_fraction
    log_right_fraction = torch.where(lower_half, torch.log1p(-left_fraction), right_fraction.log())
    log_remaining = _invert_ratio(log_right_fraction, first, scale_hi, a_hi)
    log_first_fraction = _log_complement(log_remaining)
    log_x = _invert_ratio(log_first_fraction, log_span, scale_lo, a_lo)
    return span * log_x.exp(), span * (-torch.expm1(log_x))


def single_leaf(head, lo, width_log):
    """Verify the full ultra-narrow interval is within one native grid leaf."""
    u = torch.asinh(lo / head.s)
    j, _ = head.leaf_of(u)
    at_lower = c2f91._edge_relative(head, head.edge(j), lo)
    j = torch.where(at_lower > 0, j - 1, j).clamp(0, head.N - 1)
    at_upper = c2f91._edge_relative(head, head.edge(j + 1), lo)
    j = torch.where(at_upper <= 0, j + 1, j).clamp(0, head.N - 1)
    d0 = c2f91._edge_relative(head, head.edge(j), lo)
    d1 = c2f91._edge_relative(head, head.edge(j + 1), lo)
    span_log = width_log - torch.log(torch.hypot(lo, torch.full_like(lo, head.s)))
    return j, (d0 <= 0) & (d1 > 0) & (d1.log() >= span_log)


def draw_single_leaf(head, lo, width_log, generator):
    """Same categorical/uniform draw structure when each level has one child."""
    leaf, valid = single_leaf(head, lo, width_log)
    digit = torch.arange(head.K, device=lo.device)
    for level in range(head.D):
        scale = head.K ** (head.D - 1 - level)
        selected = ((leaf // scale) % head.K)[:, None]
        probability = (digit[None] == selected).double()
        torch.multinomial(probability, 1, generator=generator)
    import tmol91
    uniform = tmol91._open_uniform(lo.shape, lo.device, generator)
    return uniform, 1 - uniform, valid
