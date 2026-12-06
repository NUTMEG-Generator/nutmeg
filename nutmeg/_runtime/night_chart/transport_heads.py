"""Transport individual native scalar conditionals without moving their learned features."""
from __future__ import annotations

from typing import NamedTuple

import torch

import chart91 as H


class GridDraw(NamedTuple):
    x_native: torch.Tensor
    x_chart: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    native_leaf: torch.Tensor
    valid: torch.Tensor


def _window(native_lo, native_hi, chart_args):
    lo, hi = chart_args[:2]
    # A changed physical truncation would change the law. It requires an
    # explicit renormalized model rather than a claimed coordinate transport.
    if bool(((native_lo < lo) | (native_hi > hi) | (native_hi <= native_lo)).any()):
        raise ValueError("Native head window is not inside the declared chart domain")


def bounded_grid_log_prob(head, context, native_lo, native_hi, chart_args, left, right):
    """Score a transported C2F coordinate using the native old grid and window."""
    _window(native_lo, native_hi, chart_args)
    lo, hi = chart_args[:2]
    xl, xr = H.bounded_inverse_distances(left, right, *chart_args)
    x = torch.where(xl <= xr, lo + xl, hi - xr)
    _, _, _, jac = H.bounded_distances(x, *chart_args, distance_lo=xl, distance_hi=xr)
    score, native_ok = head.log_prob_xi(context, x, native_lo, native_hi)
    valid = native_ok & (left > 0) & (right > 0) & torch.isfinite(jac)
    return torch.where(valid, score - jac, -torch.inf), valid


def bounded_grid_sample(head, context, native_lo, native_hi, chart_args, generator=None):
    """Push forward the native C2F draw; return its unchanged physical value."""
    _window(native_lo, native_hi, chart_args)
    x, _, leaf, native_ok = head.sample_xi(context, native_lo, native_hi, generator=generator)
    lo = chart_args[0]
    left, right, width, jac = H.bounded_distances(x, *chart_args)
    value = torch.where(left <= right, lo + left, (lo + width) - right)
    valid = native_ok & (left > 0) & (right > 0) & torch.isfinite(jac)
    return GridDraw(x, value, left, right, leaf, valid)


def radial_log_prob(native_log_prob_xi, mapped_left, mapped_right, radial_args, lo, anchor):
    """Transport a native physical-ξ conditional into the new free radial chart.

    native_log_prob_xi must already include the native radial chart derivative
    (if native density is defined in the old z coordinate).
    """
    above, up = H.radial_inverse(mapped_left, *radial_args, centered=True, upper_distance=mapped_right)
    span, S, d, a0, u0, af, au = radial_args
    mass = torch.sqrt(lo.square() + above)
    xi = (lo - anchor) + above / (mass + lo)
    _, jac, _, _ = H.radial(above, up, S, d, mass, a0, u0, af, au, centered=True)
    native_score = native_log_prob_xi(xi)
    valid = torch.isfinite(native_score) & torch.isfinite(jac) & (above > 0) & (up > 0)
    return torch.where(valid, native_score - jac, -torch.inf), valid
