"""K91 coordinate maps (DERIVATION91.md, sections 1, 3 and 4).

Pass float64 tensors on a common device. The geometry owns validity masks;
these functions preserve the zeros of the Jacobian at physical boundaries.
"""
from __future__ import annotations

import math

import torch

from contract91 import DEFAULT_SCALES, parse_env


def _like(value, ref):
    return torch.as_tensor(value, dtype=ref.dtype, device=ref.device)


def _log_fraction(x, scale):
    return -torch.logaddexp(torch.zeros_like(x), torch.log(scale) - torch.log(x))


def h(x, scale, a):
    """P2 volume matching on the nonnegative half line."""
    scale, a = _like(scale, x), _like(a, x)
    log_ratio = _log_fraction(x, scale)
    return x * torch.exp(a * torch.where(a == 0, 0.0, log_ratio))


def _log_hprime_from_logx(log_x, scale, a):
    scale, a = _like(scale, log_x), _like(a, log_x)
    log_odds = torch.log(scale) - log_x
    log_ratio = -torch.logaddexp(torch.zeros_like(log_x), log_odds)
    return a * torch.where(a == 0, 0.0, log_ratio) + torch.log1p(a * torch.sigmoid(log_odds))


def log_hprime(x, scale, a):
    scale, a = _like(scale, x), _like(a, x)
    log_ratio = _log_fraction(x, scale)
    return a * torch.where(a == 0, 0.0, log_ratio) + torch.log1p(a * (scale / (x + scale)))


def _h_difference_factors(left, width, scale, a):
    right = left + width
    denominator = torch.where(right == 0, 1.0, right)
    frac = (width / denominator).clamp(max=1.0)
    scale = _like(scale, right)
    a = _like(a, right)
    log_ratio = torch.log1p(-frac)
    log_shape = torch.log1p(-(frac * (scale / (left + scale))).clamp(max=1.0))
    log_h_ratio = log_ratio + a * torch.where(a == 0, 0.0, log_shape)
    return right, -torch.expm1(log_h_ratio), scale, a


def h_difference(left, width, scale, a):
    """h(left + width) - h(left), using the supplied distance between arguments."""
    right, factor, scale, a = _h_difference_factors(left, width, scale, a)
    return torch.where(a == 0, width, h(right, scale, a) * factor)


def h_inverse(y, scale, a):
    """Invert P2 in log space, retaining resolution down to subnormal y."""
    scale, a = _like(scale, y), _like(a, y)
    log_y, log_scale = torch.log(y), torch.log(scale)
    log_low = log_y
    # h(x) >= x - a*scale; when x <= scale the small-x bound is tighter.
    log_high = torch.minimum(
        torch.logaddexp(log_y, torch.log(a) + log_scale),
        torch.where(
            y <= scale * torch.exp(-a * math.log(2.0)),
            (log_y + a * (log_scale + math.log(2.0))) / (1.0 + a),
            torch.inf,
        ),
    )
    log_low = torch.where(y > 0, log_low, 0.0)
    log_high = torch.where(y > 0, log_high, 0.0)
    # Because h(x) <= x**(1+a)/scale**a there is also a tight lower bound
    # near zero. Its corresponding upper bound differs by at most log(2).
    log_low = torch.maximum(
        log_low, torch.where(y > 0, (log_y + a * log_scale) / (1 + a), 0.0)
    )
    x_log = log_high
    for _ in range(10):
        ratio = torch.logaddexp(
            torch.zeros_like(x_log), log_scale - x_log
        )
        residual = x_log - a * ratio - log_y
        slope = 1 + a * torch.sigmoid(log_scale - x_log)
        x_log = (x_log - residual / slope).clamp(min=log_low, max=log_high)
    quadratic = 0.5 * y + torch.hypot(0.5 * y, torch.sqrt(y) * torch.sqrt(scale))
    value = torch.where(a == 1, quadratic, torch.exp(x_log))
    return torch.where((y == 0) | (a == 0), y, value)


def _inverse_difference_reference(left, diff, scale, a, upper):
    """Solve h(left + width) - h(left) = diff for width in [0, upper]."""
    # h' is increasing, so the unshifted inverse is also an upper bound.
    tangent_bound = torch.exp(torch.log(diff) - log_hprime(left, scale, a))
    tangent_bound = torch.where(left > 0, tangent_bound, torch.inf)
    hi = torch.minimum(upper, h_inverse(diff, scale, a)).minimum(tangent_bound)
    lo = torch.maximum(diff, torch.zeros_like(hi)).minimum(hi)
    width = hi
    for _ in range(12):
        residual = h_difference(left, width, scale, a) - diff
        hi = torch.where(residual > 0, width, hi)
        lo = torch.where(residual <= 0, width, lo)
        proposal = width - residual * torch.exp(-log_hprime(left + width, scale, a))
        width = torch.where(
            torch.isfinite(proposal) & (proposal >= lo) & (proposal <= hi),
            proposal,
            0.5 * lo + 0.5 * hi,
        )
    return torch.where(diff == 0, diff, width)


def _inverse_difference_reuse(left, diff, scale, a, upper):
    """Solve h(left + width) - h(left) = diff for width in [0, upper]."""
    # h' is increasing, so the unshifted inverse is also an upper bound.
    # Fixed left endpoint and matching shape throughout the safeguarded solve.
    scale, a = _like(scale, left), _like(a, left)
    zero_power = a == 0
    log_scale = torch.log(scale)
    scale_over_left = scale / (left + scale)
    tangent_bound = torch.exp(torch.log(diff) - log_hprime(left, scale, a))
    tangent_bound = torch.where(left > 0, tangent_bound, torch.inf)
    hi = torch.minimum(upper, h_inverse(diff, scale, a)).minimum(tangent_bound)
    lo = torch.maximum(diff, torch.zeros_like(hi)).minimum(hi)
    width = hi
    for _ in range(12):
        right = left + width
        denominator = torch.where(right == 0, 1.0, right)
        frac = (width / denominator).clamp(max=1.0)
        log_shape = torch.log1p(-(frac * scale_over_left).clamp(max=1.0))
        log_h_ratio = torch.log1p(-frac) + a * torch.where(zero_power, 0.0, log_shape)
        # Reuse the common log factor in h(right) and log h'(right).
        log_fraction = -torch.logaddexp(torch.zeros_like(right), log_scale - torch.log(right))
        log_power = a * torch.where(zero_power, 0.0, log_fraction)
        delta = torch.where(
            zero_power, width, right * torch.exp(log_power) * (-torch.expm1(log_h_ratio))
        )
        residual = delta - diff
        hi = torch.where(residual > 0, width, hi)
        lo = torch.where(residual <= 0, width, lo)
        log_slope = log_power + torch.log1p(a * (scale / (right + scale)))
        proposal = width - residual * torch.exp(-log_slope)
        width = torch.where(
            torch.isfinite(proposal) & (proposal >= lo) & (proposal <= hi),
            proposal,
            0.5 * lo + 0.5 * hi,
        )
    return torch.where(diff == 0, diff, width)


def _match(x, y, width, scale_lo, scale_hi, a_lo, a_hi):
    first = h(x, scale_lo, a_lo)
    w1 = h(width, scale_lo, a_lo)
    edge, frac, scale_lo, alo = _h_difference_factors(x, y, scale_lo, a_lo)
    other = torch.where(alo == 0, y, h(edge, scale_lo, alo) * frac)
    # Keep the log of the first match's upper distance independently: a
    # positive physical gap can map below the smallest subnormal, but its
    # log derivative stays representable.
    log_other = torch.log(edge) + alo * torch.where(alo == 0, 0.0, _log_fraction(edge, scale_lo)) + torch.log(frac)
    log_other = torch.where(alo == 0, torch.log(y), log_other)
    mapped_x = h_difference(other, first, scale_hi, a_hi)
    mapped_y = h(other, scale_hi, a_hi)
    log_upper_jac = torch.where(
        other >= torch.finfo(other.dtype).tiny,
        log_hprime(other, scale_hi, a_hi),
        _log_hprime_from_logx(log_other, scale_hi, a_hi),
    )
    jac = log_hprime(x, scale_lo, a_lo) + log_upper_jac
    return mapped_x, mapped_y, h(w1, scale_hi, a_hi), jac


def _unmatch(mapped_x, mapped_y, width, scale_lo, scale_hi, a_lo, a_hi):
    w1 = h(width, scale_lo, a_lo)
    other = h_inverse(mapped_y, scale_hi, a_hi).minimum(w1)
    first = _inverse_difference(other, mapped_x, scale_hi, a_hi, w1)
    x = h_inverse(first, scale_lo, a_lo).minimum(width)
    y = _inverse_difference(x, other, scale_lo, a_lo, width)
    lower_half = x <= y
    return torch.where(lower_half, x, width - y), torch.where(lower_half, width - x, y)


def bounded_distances(x, lo, hi, scale_lo, scale_hi, a_lo, a_hi, *,
                      distance_lo=None, distance_hi=None, physical_width=None):
    """Mapped lower/upper distances, width and log derivative without subtraction."""
    above = x - lo if distance_lo is None else distance_lo
    below = hi - x if distance_hi is None else distance_hi
    width = hi - lo if physical_width is None else physical_width
    return _match(above, below, width, scale_lo, scale_hi, a_lo, a_hi)


def bounded_window(lo, hi, scale_lo, scale_hi, a_lo, a_hi, *, centered=False, physical_width=None):
    span = hi - lo if physical_width is None else physical_width
    width = h(h(span, scale_lo, a_lo), scale_hi, a_hi)
    return (torch.zeros_like(width), width) if centered else (lo, lo + width)


def bounded(x, lo, hi, scale_lo, scale_hi, a_lo, a_hi, *,
            distance_lo=None, distance_hi=None, centered=False, physical_width=None):
    """Two-sided Q, QC or xs map. The physical lower bound is the origin."""
    left, right, width, jac = bounded_distances(
        x, lo, hi, scale_lo, scale_hi, a_lo, a_hi,
        distance_lo=distance_lo, distance_hi=distance_hi, physical_width=physical_width,
    )
    if centered:
        return torch.where(left <= right, left, width - right), jac, torch.zeros_like(width), width
    return torch.where(left <= right, lo + left, (lo + width) - right), jac, lo, lo + width


def bounded_inverse_distances(left, right, lo, hi, scale_lo, scale_hi, a_lo, a_hi, *, physical_width=None):
    width = hi - lo if physical_width is None else physical_width
    return _unmatch(left, right, width, scale_lo, scale_hi, a_lo, a_hi)


def bounded_inverse(q, lo, hi, scale_lo, scale_hi, a_lo, a_hi, *, centered=False, physical_width=None):
    qlo, qhi = bounded_window(lo, hi, scale_lo, scale_hi, a_lo, a_hi, centered=centered, physical_width=physical_width)
    left, right = (q - qlo).clamp_min(0), (qhi - q).clamp_min(0)
    above, below = bounded_inverse_distances(left, right, lo, hi, scale_lo, scale_hi, a_lo, a_hi, physical_width=physical_width)
    return torch.where(above <= below, lo + above, hi - below)


def xi_origin(xlo, xhi, T0, a_up, *, physical_width=None):
    width = xhi - xlo if physical_width is None else physical_width
    return xhi - h(width, T0, a_up)


def xi_window(xlo, xhi, T0, a_up, *, centered=False, physical_width=None):
    span = xhi - xlo if physical_width is None else physical_width
    width = h(span, T0, a_up)
    return (torch.zeros_like(width), width) if centered else (xhi - width, xhi)


def xi_distances(x, xlo, xhi, T0, a_up, *, distance_lo=None, distance_hi=None):
    left = x - xlo if distance_lo is None else distance_lo
    right = xhi - x if distance_hi is None else distance_hi
    return h_difference(right, left, T0, a_up), h(right, T0, a_up)


def xi_inverse_distances(left, right, xlo, xhi, T0, a_up, *, physical_width=None):
    span = xhi - xlo if physical_width is None else physical_width
    physical_right = h_inverse(right, T0, a_up)
    physical_left = _inverse_difference(physical_right, left, T0, a_up, span)
    return physical_left, physical_right


def xi(xi, xlo, xhi, T0, a_up, *, distance_lo=None, distance_hi=None, centered=False, physical_width=None):
    distance = xhi - xi if distance_hi is None else distance_hi
    lo, hi = xi_window(xlo, xhi, T0, a_up, centered=centered, physical_width=physical_width)
    lower = xi - xlo if distance_lo is None else distance_lo
    value = h_difference(distance, lower, T0, a_up) if centered else xhi - h(distance, T0, a_up)
    return value, log_hprime(distance, T0, a_up), lo, hi


def xi_inverse(q, xhi, T0, a_up, *, centered=False, xlo=None, physical_width=None):
    if centered:
        span = xhi - xlo if physical_width is None else physical_width
        right = h(span, T0, a_up) - q
    else:
        right = xhi - q
    return xhi - h_inverse(right.clamp_min(0), T0, a_up)


def polar_window(Y, e):
    e = _like(e, Y)
    edge = torch.log(e) - torch.log1p(e)
    center = torch.log(Y)
    return center + edge, center - edge + Y


def polar(u, Y, e):
    s, t = torch.sigmoid(2 * u), torch.sigmoid(-2 * u)
    c = torch.log(Y) + torch.log(s + e) - torch.log(t + e) + Y * s
    jac = torch.log(1 / (s + e) + 1 / (t + e) + Y) - math.log(2.0)
    return c, jac, *polar_window(Y, e)


def _polar_distances(s, t, Y, e):
    left = torch.log1p(s / e) + torch.log1p(s / (t + e)) + Y * s
    right = torch.log1p(t / e) + torch.log1p(t / (s + e)) + Y * t
    return left, right


def polar_distances(u, Y, e):
    """Independent distances from the lower and upper polar chart bounds."""
    return _polar_distances(torch.sigmoid(2 * u), torch.sigmoid(-2 * u), Y, e)


def polar_inverse_distances_reference(left, right, Y, e):
    toward_left = left <= right
    lo = torch.full_like(left, -400.0)
    hi = torch.full_like(left, 400.0)
    for _ in range(90):
        u = 0.5 * (lo + hi)
        dl, dr = polar_distances(u, Y, e)
        move_right = torch.where(toward_left, dl < left, dr > right)
        lo = torch.where(move_right, u, lo)
        hi = torch.where(move_right, hi, u)
    return 0.5 * (lo + hi)


def polar_inverse_distances_reuse(left, right, Y, e):
    toward_left = left <= right
    lo = torch.full_like(left, -400.0)
    hi = torch.full_like(left, 400.0)
    for _ in range(90):
        u = 0.5 * (lo + hi)
        s, t = torch.sigmoid(2 * u), torch.sigmoid(-2 * u)
        # Evaluate only the selected endpoint distance, using the same operations
        # and bisection comparisons as the two-sided forward map.
        near = torch.where(toward_left, s, t)
        far = torch.where(toward_left, t, s)
        distance = torch.log1p(near / e) + torch.log1p(near / (far + e)) + Y * near
        move_right = torch.where(toward_left, distance < left, distance > right)
        lo = torch.where(move_right, u, lo)
        hi = torch.where(move_right, hi, u)
    return 0.5 * (lo + hi)



def select_inverse_implementation(mode):
    """Choose the versioned eager inverse pair for this worker process."""
    global _inverse_difference, polar_inverse_distances, INVERSE_IMPLEMENTATION
    if mode == "reference":
        _inverse_difference = _inverse_difference_reference
        polar_inverse_distances = polar_inverse_distances_reference
    elif mode == "reuse":
        _inverse_difference = _inverse_difference_reuse
        polar_inverse_distances = polar_inverse_distances_reuse
    else:
        raise ValueError(f"Unknown K91 inverse implementation {mode!r}")
    INVERSE_IMPLEMENTATION = mode


select_inverse_implementation("reference")


def polar_inverse(c, Y, e):
    lo, hi = polar_window(Y, e)
    return polar_inverse_distances(c - lo, hi - c, Y, e)


def _radial_window(span, S, d, a0, u0, a_f, a_up):
    S = _like(S, span)
    tail = S > 0
    anchor, remaining, width, _ = _match(S, span - S, span, a0, u0, a_f, a_up)
    offset = torch.where(tail, _like(d, span), _like(a0, span))
    center = torch.log(offset) - torch.log(remaining + u0)
    slope = (anchor + a0) * (1 / offset + 1 / (remaining + u0))
    below_center = slope * torch.log1p(anchor / a0)
    above_center = torch.log1p(remaining / offset) + torch.log1p(remaining / u0)
    return tail, anchor, remaining, width, offset, center, slope, below_center, above_center


def radial_window(span, S, d, a0, u0, a_f, a_up, *, centered=False):
    *_, center, _, below, above = _radial_window(span, S, d, a0, u0, a_f, a_up)
    if centered:
        return torch.zeros_like(center), below + above
    return center - below, center + above


def radial_origin(span, S, d, a0, u0, a_f, a_up):
    """Absolute z origin for the centered head coordinate."""
    return radial_window(span, S, d, a0, u0, a_f, a_up)[0]


def _radial_values(above, up, S, d, Mnext, a0, u0, a_f, a_up):
    span = above + up
    tail, anchor, remaining, _, offset, center, slope, below_center, above_center = _radial_window(
        span, S, d, a0, u0, a_f, a_up
    )
    left, right, _, jac = _match(above, up, span, a0, u0, a_f, a_up)
    in_tail = tail & (above < S)
    # Choose the stable side for the difference from the anchor.
    jump = torch.where(left < right, left - anchor, remaining - right)
    main_jump = jump.clamp_min(0)
    above_pivot = torch.log1p(main_jump / offset) + torch.log1p(main_jump / (right + u0))
    tail_left = slope * torch.log1p(left / a0)
    tail_right = above_center + slope * torch.log1p((-jump).clamp_min(0) / (left + a0))
    main_right = torch.log1p(right / (main_jump + offset)) + torch.log1p(right / u0)
    dz_left = torch.where(in_tail, tail_left, below_center + above_pivot)
    dz_right = torch.where(in_tail, tail_right, main_right)
    extra = torch.where(
        in_tail, slope / (left + a0), 1 / (main_jump + offset) + 1 / (right + u0)
    )
    lo, hi = center - below_center, center + above_center
    return dz_left, dz_right, below_center + above_center, jac + torch.log(2 * Mnext) + torch.log(extra), lo, hi


def radial_distances(above, up, S, d, Mnext, a0, u0, a_f, a_up):
    """Mapped lower/upper distances, width, and log derivative."""
    return _radial_values(above, up, S, d, Mnext, a0, u0, a_f, a_up)[:4]


def radial(above, up, S, d, Mnext, a0, u0, a_f, a_up, *, centered=False):
    """Radial z coordinate, log derivative with respect to xi, and its window."""
    left, right, width, jac, lo, hi = _radial_values(above, up, S, d, Mnext, a0, u0, a_f, a_up)
    near_left = left <= right
    if centered:
        return torch.where(near_left, left, width - right), jac, torch.zeros_like(width), width
    return torch.where(near_left, lo + left, hi - right), jac, lo, hi


def radial_centered_with_origin(above, up, S, d, Mnext, a0, u0, a_f, a_up):
    """Centered radial coordinate and its absolute lower edge from one window."""
    left, right, width, jac, origin, _ = _radial_values(above, up, S, d, Mnext, a0, u0, a_f, a_up)
    return torch.where(left <= right, left, width - right), jac, torch.zeros_like(width), width, origin


def radial_inverse(z, span, S, d, a0, u0, a_f, a_up, *, centered=False, upper_distance=None):
    tail, anchor, remaining, width, offset, center, slope, below_center, above_center = _radial_window(
        span, S, d, a0, u0, a_f, a_up
    )
    if centered:
        lo, pivot, hi = torch.zeros_like(center), below_center, below_center + above_center
    else:
        lo, pivot, hi = center - below_center, center, center + above_center
    distance_hi = hi - z if upper_distance is None else upper_distance
    in_tail = tail & (z < pivot)
    # P1 log difference gives a logistic in the matched variable. Use the
    # deviation from each endpoint, so an endpoint need not be subtracted
    # from a nearly equal inverse-logistic value.
    bounded_z = z.maximum(pivot).minimum(hi)
    absolute_z = bounded_z + (center - below_center) if centered else bounded_z
    jump = (remaining + u0) * (-torch.expm1(pivot - bounded_z)) * torch.sigmoid(absolute_z)
    right = (remaining + offset) * (-torch.expm1(-distance_hi.clamp_min(0).minimum(above_center))) * torch.sigmoid(-absolute_z)
    left = anchor + jump
    tail_left = a0 * torch.expm1((z.minimum(pivot).maximum(lo) - lo) / slope)
    left = torch.where(in_tail, tail_left, left).clamp_min(0).minimum(width)
    right = torch.where(in_tail, width - tail_left, right).clamp_min(0).minimum(width)
    return _unmatch(left, right, span, a0, u0, a_f, a_up)


def energy_window(ref, e_y):
    e_y = _like(e_y, ref)
    edge = torch.log(e_y) - torch.log1p(e_y)
    return edge.expand_as(ref), (-edge).expand_as(ref)


def _energy_values(y, delta, dE, r0, a_f, e_y, distance_hi):
    """Finite-ended energy logit after matching the shifted downstream fiber."""
    bottom_width = dE * y
    top_width = dE * (1 - y if distance_hi is None else distance_hi)
    room = delta + top_width
    lower = h_difference(room, bottom_width, r0, a_f)
    upper = h_difference(delta, top_width, r0, a_f)
    width = h_difference(delta, dE, r0, a_f)
    lower, upper = lower / width, upper / width
    l, r = lower + e_y, upper + e_y
    jac = torch.log(1 / l + 1 / r) + log_hprime(room, r0, a_f) + torch.log(dE) - torch.log(width)
    return lower, upper, jac


def energy(y, delta, dE, r0, a_f, e_y, *, distance_hi=None):
    lower, upper, jac = _energy_values(y, delta, dE, r0, a_f, e_y, distance_hi)
    return torch.log(lower + e_y) - torch.log(upper + e_y), jac, *energy_window(y, e_y)


def energy_distances(y, delta, dE, r0, a_f, e_y, *, distance_hi=None):
    lower, upper, _ = _energy_values(y, delta, dE, r0, a_f, e_y, distance_hi)
    return (
        torch.log1p(lower / e_y) + torch.log1p(lower / (upper + e_y)),
        torch.log1p(upper / e_y) + torch.log1p(upper / (lower + e_y)),
    )


def energy_inverse_distances(t, delta, dE, r0, a_f, e_y, *, lower_distance=None, upper_distance=None):
    lo, hi = energy_window(t, e_y)
    t = t.maximum(lo).minimum(hi)
    width = h_difference(delta, dE, r0, a_f)
    lower_distance = t - lo if lower_distance is None else lower_distance
    upper_distance = hi - t if upper_distance is None else upper_distance
    low = (1 + e_y) * (-torch.expm1(-lower_distance)) * torch.sigmoid(t) * width
    high = (1 + e_y) * (-torch.expm1(-upper_distance)) * torch.sigmoid(-t) * width
    top_width = _inverse_difference(delta, high, r0, a_f, dE)
    bottom_width = _inverse_difference(delta + top_width, low, r0, a_f, dE)
    left, right = bottom_width / dE, top_width / dE
    lower_half = left < right
    return torch.where(lower_half, left, 1 - right), torch.where(lower_half, 1 - left, right)


def energy_inverse(t, delta, dE, r0, a_f, e_y):
    return energy_inverse_distances(t, delta, dE, r0, a_f, e_y)[0]


def emission_exponent(mass):
    return torch.where(mass == 0, 1.0, 0.5).to(mass.dtype)


def fiber_exponent(k_massive, k_massless, variable=0, *, object_mass=False):
    """Threshold exponent for the rest fiber or composite mass integral."""
    return torch.where(
        k_massive > 0,
        1.5 * k_massive + 2.0 * k_massless - 2.5 + variable,
        2.0 * k_massless - 4.0 + int(object_mass),
    )


def partner_exponents(mi, mj, comove, free, physical_hi, a_f):
    """Partner and swap exponents, including the registered comoving crossover."""
    pair_massless = (mi == 0) & (mj == 0)
    edge = 1 + a_f
    comoving_exponent = torch.where(mj == 0, 1.0, edge / 2)
    free_lower = torch.where(comove, comoving_exponent, edge)
    lower = torch.where(pair_massless, 1.0, torch.where(free, free_lower, 0.0))
    upper = torch.where(free & physical_hi, edge, 0.0)
    return lower, upper


def kmm(Ea, pa, ma, Eb, pb, mb):
    """Cancellation-free p_a · p_b - m_a m_b from on-shell four vectors."""
    a = torch.linalg.vector_norm(pa, dim=-1)
    b = torch.linalg.vector_norm(pb, dim=-1)
    a_den, b_den = torch.where(a > 0, a, 1.0), torch.where(b > 0, b, 1.0)
    na, nb = pa / a_den[..., None], pb / b_den[..., None]
    # E_a E_b - m_a m_b = E_a (E_b - m_b) + m_b (E_a - m_a).
    # In kinetic energies computed from spatial momenta, this stays accurate
    # for slow bodies including those with energies rounding to the mass.
    Ta = a * (a / torch.where(Ea + ma > 0, Ea + ma, 1.0))
    Tb = b * (b / torch.where(Eb + mb > 0, Eb + mb, 1.0))
    den = Ea * Tb + mb * Ta + a * b
    delta = ma * Tb - mb * Ta
    longitudinal = delta * (delta / torch.where(den > 0, den, 1.0))
    transverse = (0.5 * a * b) * (na - nb).square().sum(dim=-1)
    return longitudinal + transverse


def mass_excess(kmm, total_mass):
    mass = torch.hypot(total_mass, math.sqrt(2.0) * torch.sqrt(kmm))
    denom = mass + total_mass
    return 2 * (kmm / torch.where(denom > 0, denom, 1.0)), mass


def pair_excess91(Ea, pa, ma, Eb, pb, mb):
    return mass_excess(kmm(Ea, pa, ma, Eb, pb, mb), ma + mb)


def pstar_over_mass(excess, ma, mb):
    mass = excess + ma + mb
    den = torch.where(mass == 0, 1.0, mass)
    # Separate roots avoid underflow when a member is massless. No subtraction
    # of large, nearly equal invariant masses.
    ratio = (
        0.5 * torch.sqrt(excess / den) * torch.sqrt(1 + (ma + mb) / den)
        * torch.sqrt((excess + 2 * ma) / den) * torch.sqrt((excess + 2 * mb) / den)
    )
    return torch.where((ma == 0) & (mb == 0), 0.5, ratio)


def pstar(excess, ma, mb):
    return (excess + ma + mb) * pstar_over_mass(excess, ma, mb)
