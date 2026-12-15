"""K91 volume-matched coordinate maps, contract records, and optional Triton FP64 fused inverses.

Promotes ``contract91``, ``chart91``, and ``fast91`` into ``nutmeg.m2.charts.chart91``.
"""
from __future__ import annotations

import math
from collections import Counter
from contextvars import ContextVar
from functools import lru_cache

import torch
from torch import Tensor

DEFAULT_SCALES: dict[str, float] = dict(
    T0=1e-8, T0_0=1e-4, D0=1e-7, e=1e-11, m0=1e-5,
    q0_lo=1e-9, q0_hi=1e-5, e_y=1e-11, qc0=1e-8, qc0_hi=1e-5, xs0=1e-3,
)
FIELDS: dict[str, object] = dict(version=1, exponents="fib1", crossover="iii", vm="cart", kmax=3000, kraw="unused")
OPEN_REMNANT: dict[str, object] = dict(
    version=1,
    ledger="numu_ar40_32",
    catalog="reachable_AZ_stock_prefix",
    added_mass="ame2020_nonextrapolated_else_continuum_breakup",
    identity="frozen_v12_nuclear_properties",
)
EXACT_TOPOLOGY91_RECORD: dict[str, object] = dict(
    version=1,
    class_support="strict_positive_completion",
    mode_support="strict_positive_emission_room",
    mass_budget="stored_initial_p4_and_native_fp64_floor",
    continuous_s="native_draw_and_storage",
)
PRECISION91_V9_RECORD: dict[str, object] = dict(
    version=9,
    logistic="two_endpoint_distances",
    grid="two_endpoint_distances_and_partner_log_width",
    recoil="carried_invariant_excess",
    remnant="supported_mass_shell_rounding",
    scorer="measured_terminal_pair_on_invalid_prefix",
    suffix="exclusive_remaining_masses",
    zero_floor="sampled_rest_energy",
    terminal_photon="known_mass_shell_energy",
    internal_zero_floor="sampled_rest_energy",
    comoving="soft_kinetic_inequality",
    group_excess="scaled_subnormal_single_leaf",
)


def scales_of(overrides: dict[str, float] | None = None) -> dict[str, float]:
    if not overrides:
        return dict(DEFAULT_SCALES)
    if set(overrides) - DEFAULT_SCALES.keys():
        raise ValueError(f"unknown K91 scales: {overrides!r}")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
           for x in overrides.values()):
        raise ValueError("K91 scales must be finite positive numbers")
    return {**DEFAULT_SCALES, **overrides}


def _like(value, ref: Tensor) -> Tensor:
    return torch.as_tensor(value, dtype=ref.dtype, device=ref.device)


def _log_fraction(x: Tensor, scale: Tensor) -> Tensor:
    return -torch.logaddexp(torch.zeros_like(x), torch.log(scale) - torch.log(x))


def h(x: Tensor, scale, a) -> Tensor:
    scale_t, a_t = _like(scale, x), _like(a, x)
    log_ratio = _log_fraction(x, scale_t)
    return x * torch.exp(a_t * torch.where(a_t == 0, 0.0, log_ratio))


def _log_hprime_from_logx(log_x: Tensor, scale, a) -> Tensor:
    scale_t, a_t = _like(scale, log_x), _like(a, log_x)
    log_odds = torch.log(scale_t) - log_x
    log_ratio = -torch.logaddexp(torch.zeros_like(log_x), log_odds)
    return a_t * torch.where(a_t == 0, 0.0, log_ratio) + torch.log1p(a_t * torch.sigmoid(log_odds))


def log_hprime(x: Tensor, scale, a) -> Tensor:
    scale_t, a_t = _like(scale, x), _like(a, x)
    log_ratio = _log_fraction(x, scale_t)
    return a_t * torch.where(a_t == 0, 0.0, log_ratio) + torch.log1p(a_t * (scale_t / (x + scale_t)))


def _h_difference_factors(left: Tensor, width: Tensor, scale, a):
    right = left + width
    denominator = torch.where(right == 0, 1.0, right)
    frac = (width / denominator).clamp(max=1.0)
    scale_t, a_t = _like(scale, right), _like(a, right)
    log_ratio = torch.log1p(-frac)
    log_shape = torch.log1p(-(frac * (scale_t / (left + scale_t))).clamp(max=1.0))
    log_h_ratio = log_ratio + a_t * torch.where(a_t == 0, 0.0, log_shape)
    return right, -torch.expm1(log_h_ratio), scale_t, a_t


def h_difference(left: Tensor, width: Tensor, scale, a) -> Tensor:
    right, factor, scale_t, a_t = _h_difference_factors(left, width, scale, a)
    return torch.where(a_t == 0, width, h(right, scale_t, a_t) * factor)


def _h_inverse_eager(y: Tensor, scale, a) -> Tensor:
    scale_t, a_t = _like(scale, y), _like(a, y)
    log_y, log_scale = torch.log(y), torch.log(scale_t)
    log_low = torch.where(y > 0, log_y, 0.0)
    log_high = torch.minimum(
        torch.logaddexp(log_y, torch.log(a_t) + log_scale),
        torch.where(
            y <= scale_t * torch.exp(-a_t * math.log(2.0)),
            (log_y + a_t * (log_scale + math.log(2.0))) / (1.0 + a_t),
            torch.inf,
        ),
    )
    log_high = torch.where(y > 0, log_high, 0.0)
    log_low = torch.maximum(log_low, torch.where(y > 0, (log_y + a_t * log_scale) / (1 + a_t), 0.0))
    x_log = log_high
    for _ in range(10):
        ratio = torch.logaddexp(torch.zeros_like(x_log), log_scale - x_log)
        residual = x_log - a_t * ratio - log_y
        slope = 1 + a_t * torch.sigmoid(log_scale - x_log)
        x_log = (x_log - residual / slope).clamp(min=log_low, max=log_high)
    quadratic = 0.5 * y + torch.hypot(0.5 * y, torch.sqrt(y) * torch.sqrt(scale_t))
    value = torch.where(a_t == 1, quadratic, torch.exp(x_log))
    return torch.where((y == 0) | (a_t == 0), y, value)


h_inverse = _h_inverse_eager


def _inverse_difference_reference(left: Tensor, diff: Tensor, scale, a, upper: Tensor) -> Tensor:
    tangent_bound = torch.where(left > 0, torch.exp(torch.log(diff) - log_hprime(left, scale, a)), torch.inf)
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


def _inverse_difference_reuse(left: Tensor, diff: Tensor, scale, a, upper: Tensor) -> Tensor:
    scale_t, a_t = _like(scale, left), _like(a, left)
    zero_power = a_t == 0
    log_scale = torch.log(scale_t)
    scale_over_left = scale_t / (left + scale_t)
    tangent_bound = torch.where(left > 0, torch.exp(torch.log(diff) - log_hprime(left, scale_t, a_t)), torch.inf)
    hi = torch.minimum(upper, h_inverse(diff, scale_t, a_t)).minimum(tangent_bound)
    lo = torch.maximum(diff, torch.zeros_like(hi)).minimum(hi)
    width = hi
    for _ in range(12):
        right = left + width
        denominator = torch.where(right == 0, 1.0, right)
        frac = (width / denominator).clamp(max=1.0)
        log_shape = torch.log1p(-(frac * scale_over_left).clamp(max=1.0))
        log_h_ratio = torch.log1p(-frac) + a_t * torch.where(zero_power, 0.0, log_shape)
        log_fraction = -torch.logaddexp(torch.zeros_like(right), log_scale - torch.log(right))
        log_power = a_t * torch.where(zero_power, 0.0, log_fraction)
        delta = torch.where(zero_power, width, right * torch.exp(log_power) * (-torch.expm1(log_h_ratio)))
        residual = delta - diff
        hi = torch.where(residual > 0, width, hi)
        lo = torch.where(residual <= 0, width, lo)
        log_slope = log_power + torch.log1p(a_t * (scale_t / (right + scale_t)))
        proposal = width - residual * torch.exp(-log_slope)
        width = torch.where(
            torch.isfinite(proposal) & (proposal >= lo) & (proposal <= hi),
            proposal,
            0.5 * lo + 0.5 * hi,
        )
    return torch.where(diff == 0, diff, width)


def _match(x: Tensor, y: Tensor, width: Tensor, scale_lo, scale_hi, a_lo, a_hi):
    first = h(x, scale_lo, a_lo)
    w1 = h(width, scale_lo, a_lo)
    edge, frac, scale_lo_t, alo = _h_difference_factors(x, y, scale_lo, a_lo)
    other = torch.where(alo == 0, y, h(edge, scale_lo_t, alo) * frac)
    log_other = torch.log(edge) + alo * torch.where(alo == 0, 0.0, _log_fraction(edge, scale_lo_t)) + torch.log(frac)
    log_other = torch.where(alo == 0, torch.log(y), log_other)
    mapped_x = h_difference(other, first, scale_hi, a_hi)
    mapped_y = h(other, scale_hi, a_hi)
    log_upper_jac = torch.where(
        other >= torch.finfo(other.dtype).tiny,
        log_hprime(other, scale_hi, a_hi),
        _log_hprime_from_logx(log_other, scale_hi, a_hi),
    )
    jac = log_hprime(x, scale_lo_t, alo) + log_upper_jac
    return mapped_x, mapped_y, h(w1, scale_hi, a_hi), jac


def _unmatch(mapped_x: Tensor, mapped_y: Tensor, width: Tensor, scale_lo, scale_hi, a_lo, a_hi):
    w1 = h(width, scale_lo, a_lo)
    other = h_inverse(mapped_y, scale_hi, a_hi).minimum(w1)
    first = _inverse_difference(other, mapped_x, scale_hi, a_hi, w1)
    x = h_inverse(first, scale_lo, a_lo).minimum(width)
    y = _inverse_difference(x, other, scale_lo, a_lo, width)
    lower_half = x <= y
    return torch.where(lower_half, x, width - y), torch.where(lower_half, width - x, y)


def bounded_distances(x: Tensor, lo: Tensor, hi: Tensor, scale_lo, scale_hi, a_lo, a_hi, *,
                      distance_lo=None, distance_hi=None, physical_width=None):
    above = x - lo if distance_lo is None else distance_lo
    below = hi - x if distance_hi is None else distance_hi
    width = hi - lo if physical_width is None else physical_width
    return _match(above, below, width, scale_lo, scale_hi, a_lo, a_hi)


def bounded_window(lo: Tensor, hi: Tensor, scale_lo, scale_hi, a_lo, a_hi, *, centered=False, physical_width=None):
    span = hi - lo if physical_width is None else physical_width
    width = h(h(span, scale_lo, a_lo), scale_hi, a_hi)
    return (torch.zeros_like(width), width) if centered else (lo, lo + width)


def bounded(x: Tensor, lo: Tensor, hi: Tensor, scale_lo, scale_hi, a_lo, a_hi, *,
            distance_lo=None, distance_hi=None, centered=False, physical_width=None):
    left, right, width, jac = bounded_distances(
        x, lo, hi, scale_lo, scale_hi, a_lo, a_hi,
        distance_lo=distance_lo, distance_hi=distance_hi, physical_width=physical_width,
    )
    if centered:
        return torch.where(left <= right, left, width - right), jac, torch.zeros_like(width), width
    return torch.where(left <= right, lo + left, (lo + width) - right), jac, lo, lo + width


def bounded_inverse_distances(left: Tensor, right: Tensor, lo: Tensor, hi: Tensor, scale_lo, scale_hi,
                              a_lo, a_hi, *, physical_width=None):
    width = hi - lo if physical_width is None else physical_width
    return _unmatch(left, right, width, scale_lo, scale_hi, a_lo, a_hi)


def bounded_inverse(q: Tensor, lo: Tensor, hi: Tensor, scale_lo, scale_hi, a_lo, a_hi, *,
                    centered=False, physical_width=None):
    qlo, qhi = bounded_window(lo, hi, scale_lo, scale_hi, a_lo, a_hi, centered=centered, physical_width=physical_width)
    left, right = (q - qlo).clamp_min(0), (qhi - q).clamp_min(0)
    above, below = bounded_inverse_distances(left, right, lo, hi, scale_lo, scale_hi, a_lo, a_hi,
                                             physical_width=physical_width)
    return torch.where(above <= below, lo + above, hi - below)


def polar_window(Y: Tensor, e) -> tuple[Tensor, Tensor]:
    e_t = _like(e, Y)
    edge = torch.log(e_t) - torch.log1p(e_t)
    center = torch.log(Y)
    return center + edge, center - edge + Y


def polar(u: Tensor, Y: Tensor, e):
    s, t = torch.sigmoid(2 * u), torch.sigmoid(-2 * u)
    c = torch.log(Y) + torch.log(s + e) - torch.log(t + e) + Y * s
    jac = torch.log(1 / (s + e) + 1 / (t + e) + Y) - math.log(2.0)
    return c, jac, *polar_window(Y, e)


def polar_distances(u: Tensor, Y: Tensor, e) -> tuple[Tensor, Tensor]:
    s, t = torch.sigmoid(2 * u), torch.sigmoid(-2 * u)
    left = torch.log1p(s / e) + torch.log1p(s / (t + e)) + Y * s
    right = torch.log1p(t / e) + torch.log1p(t / (s + e)) + Y * t
    return left, right


def polar_inverse_distances_reference(left: Tensor, right: Tensor, Y: Tensor, e) -> Tensor:
    toward_left = left <= right
    lo, hi = torch.full_like(left, -400.0), torch.full_like(left, 400.0)
    for _ in range(90):
        u = 0.5 * (lo + hi)
        dl, dr = polar_distances(u, Y, e)
        move_right = torch.where(toward_left, dl < left, dr > right)
        lo, hi = torch.where(move_right, u, lo), torch.where(move_right, hi, u)
    return 0.5 * (lo + hi)


def polar_inverse_distances_reuse(left: Tensor, right: Tensor, Y: Tensor, e) -> Tensor:
    toward_left = left <= right
    lo, hi = torch.full_like(left, -400.0), torch.full_like(left, 400.0)
    for _ in range(90):
        u = 0.5 * (lo + hi)
        s, t = torch.sigmoid(2 * u), torch.sigmoid(-2 * u)
        near, far = torch.where(toward_left, s, t), torch.where(toward_left, t, s)
        distance = torch.log1p(near / e) + torch.log1p(near / (far + e)) + Y * near
        move_right = torch.where(toward_left, distance < left, distance > right)
        lo, hi = torch.where(move_right, u, lo), torch.where(move_right, hi, u)
    return 0.5 * (lo + hi)


INVERSE_IMPLEMENTATION = "reference"
_inverse_difference = _inverse_difference_reference
polar_inverse_distances = polar_inverse_distances_reference


def select_inverse_implementation(mode: str) -> None:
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


def polar_inverse(c: Tensor, Y: Tensor, e) -> Tensor:
    lo, hi = polar_window(Y, e)
    return polar_inverse_distances(c - lo, hi - c, Y, e)


def _radial_window(span: Tensor, S, d, a0, u0, a_f, a_up):
    S_t = _like(S, span)
    tail = S_t > 0
    anchor, remaining, width, _ = _match(S_t, span - S_t, span, a0, u0, a_f, a_up)
    offset = torch.where(tail, _like(d, span), _like(a0, span))
    center = torch.log(offset) - torch.log(remaining + u0)
    slope = (anchor + a0) * (1 / offset + 1 / (remaining + u0))
    below_center = slope * torch.log1p(anchor / a0)
    above_center = torch.log1p(remaining / offset) + torch.log1p(remaining / u0)
    return tail, anchor, remaining, width, offset, center, slope, below_center, above_center


def radial_window(span: Tensor, S, d, a0, u0, a_f, a_up, *, centered=False):
    *_, center, _, below, above = _radial_window(span, S, d, a0, u0, a_f, a_up)
    return (torch.zeros_like(center), below + above) if centered else (center - below, center + above)


def radial_origin(span: Tensor, S, d, a0, u0, a_f, a_up) -> Tensor:
    return radial_window(span, S, d, a0, u0, a_f, a_up)[0]


def _radial_values(above: Tensor, up: Tensor, S, d, Mnext: Tensor, a0, u0, a_f, a_up):
    span = above + up
    tail, anchor, remaining, _, offset, center, slope, below_center, above_center = _radial_window(
        span, S, d, a0, u0, a_f, a_up
    )
    left, right, _, jac = _match(above, up, span, a0, u0, a_f, a_up)
    in_tail = tail & (above < S)
    jump = torch.where(left < right, left - anchor, remaining - right)
    main_jump = jump.clamp_min(0)
    above_pivot = torch.log1p(main_jump / offset) + torch.log1p(main_jump / (right + u0))
    tail_left = slope * torch.log1p(left / a0)
    tail_right = above_center + slope * torch.log1p((-jump).clamp_min(0) / (left + a0))
    main_right = torch.log1p(right / (main_jump + offset)) + torch.log1p(right / u0)
    dz_left = torch.where(in_tail, tail_left, below_center + above_pivot)
    dz_right = torch.where(in_tail, tail_right, main_right)
    extra = torch.where(in_tail, slope / (left + a0), 1 / (main_jump + offset) + 1 / (right + u0))
    lo, hi = center - below_center, center + above_center
    return dz_left, dz_right, below_center + above_center, jac + torch.log(2 * Mnext) + torch.log(extra), lo, hi


def radial(above: Tensor, up: Tensor, S, d, Mnext: Tensor, a0, u0, a_f, a_up, *, centered=False):
    left, right, width, jac, lo, hi = _radial_values(above, up, S, d, Mnext, a0, u0, a_f, a_up)
    near_left = left <= right
    if centered:
        return torch.where(near_left, left, width - right), jac, torch.zeros_like(width), width
    return torch.where(near_left, lo + left, hi - right), jac, lo, hi


def radial_centered_with_origin(above: Tensor, up: Tensor, S, d, Mnext: Tensor, a0, u0, a_f, a_up):
    left, right, width, jac, origin, _ = _radial_values(above, up, S, d, Mnext, a0, u0, a_f, a_up)
    return torch.where(left <= right, left, width - right), jac, torch.zeros_like(width), width, origin


def radial_inverse(z: Tensor, span: Tensor, S, d, a0, u0, a_f, a_up, *, centered=False, upper_distance=None):
    tail, anchor, remaining, width, offset, center, slope, below_center, above_center = _radial_window(
        span, S, d, a0, u0, a_f, a_up
    )
    if centered:
        lo, pivot, hi = torch.zeros_like(center), below_center, below_center + above_center
    else:
        lo, pivot, hi = center - below_center, center, center + above_center
    distance_hi = hi - z if upper_distance is None else upper_distance
    in_tail = tail & (z < pivot)
    bounded_z = z.maximum(pivot).minimum(hi)
    absolute_z = bounded_z + (center - below_center) if centered else bounded_z
    jump = (remaining + u0) * (-torch.expm1(pivot - bounded_z)) * torch.sigmoid(absolute_z)
    right = (
        (remaining + offset)
        * (-torch.expm1(-distance_hi.clamp_min(0).minimum(above_center)))
        * torch.sigmoid(-absolute_z)
    )
    left = anchor + jump
    tail_left = a0 * torch.expm1((z.minimum(pivot).maximum(lo) - lo) / slope)
    left = torch.where(in_tail, tail_left, left).clamp_min(0).minimum(width)
    right = torch.where(in_tail, width - tail_left, right).clamp_min(0).minimum(width)
    return _unmatch(left, right, span, a0, u0, a_f, a_up)


def energy_window(ref: Tensor, e_y) -> tuple[Tensor, Tensor]:
    e_y_t = _like(e_y, ref)
    edge = torch.log(e_y_t) - torch.log1p(e_y_t)
    return edge.expand_as(ref), (-edge).expand_as(ref)


def _energy_values(y: Tensor, delta: Tensor, dE: Tensor, r0, a_f, e_y, distance_hi):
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


def energy(y: Tensor, delta: Tensor, dE: Tensor, r0, a_f, e_y, *, distance_hi=None):
    lower, upper, jac = _energy_values(y, delta, dE, r0, a_f, e_y, distance_hi)
    return torch.log(lower + e_y) - torch.log(upper + e_y), jac, *energy_window(y, e_y)


def energy_inverse_distances(t: Tensor, delta: Tensor, dE: Tensor, r0, a_f, e_y, *,
                             lower_distance=None, upper_distance=None):
    lo, hi = energy_window(t, e_y)
    t_b = t.maximum(lo).minimum(hi)
    width = h_difference(delta, dE, r0, a_f)
    ld = t_b - lo if lower_distance is None else lower_distance
    ud = hi - t_b if upper_distance is None else upper_distance
    low = (1 + e_y) * (-torch.expm1(-ld)) * torch.sigmoid(t_b) * width
    high = (1 + e_y) * (-torch.expm1(-ud)) * torch.sigmoid(-t_b) * width
    top_width = _inverse_difference(delta, high, r0, a_f, dE)
    bottom_width = _inverse_difference(delta + top_width, low, r0, a_f, dE)
    left, right = bottom_width / dE, top_width / dE
    lower_half = left < right
    return torch.where(lower_half, left, 1 - right), torch.where(lower_half, 1 - left, right)


def energy_inverse(t: Tensor, delta: Tensor, dE: Tensor, r0, a_f, e_y) -> Tensor:
    return energy_inverse_distances(t, delta, dE, r0, a_f, e_y)[0]


def emission_exponent(mass: Tensor) -> Tensor:
    return torch.where(mass == 0, 1.0, 0.5).to(mass.dtype)


def fiber_exponent(k_massive: Tensor, k_massless: Tensor, variable=0, *, object_mass: bool = False) -> Tensor:
    return torch.where(
        k_massive > 0,
        1.5 * k_massive + 2.0 * k_massless - 2.5 + variable,
        2.0 * k_massless - 4.0 + int(object_mass),
    )


def partner_exponents(mi: Tensor, mj: Tensor, comove: Tensor, free: Tensor, physical_hi: Tensor, a_f):
    pair_massless = (mi == 0) & (mj == 0)
    edge = 1 + a_f
    comoving_exponent = torch.where(mj == 0, 1.0, edge / 2)
    free_lower = torch.where(comove, comoving_exponent, edge)
    lower = torch.where(pair_massless, 1.0, torch.where(free, free_lower, 0.0))
    upper = torch.where(free & physical_hi, edge, 0.0)
    return lower, upper


def kmm(Ea: Tensor, pa: Tensor, ma: Tensor, Eb: Tensor, pb: Tensor, mb: Tensor) -> Tensor:
    a = torch.linalg.vector_norm(pa, dim=-1)
    b = torch.linalg.vector_norm(pb, dim=-1)
    a_den, b_den = torch.where(a > 0, a, 1.0), torch.where(b > 0, b, 1.0)
    na, nb = pa / a_den[..., None], pb / b_den[..., None]
    Ta = a * (a / torch.where(Ea + ma > 0, Ea + ma, 1.0))
    Tb = b * (b / torch.where(Eb + mb > 0, Eb + mb, 1.0))
    den = Ea * Tb + mb * Ta + a * b
    delta = ma * Tb - mb * Ta
    longitudinal = delta * (delta / torch.where(den > 0, den, 1.0))
    transverse = (0.5 * a * b) * (na - nb).square().sum(dim=-1)
    return longitudinal + transverse


def mass_excess(kmm_val: Tensor, total_mass: Tensor) -> tuple[Tensor, Tensor]:
    mass = torch.hypot(total_mass, math.sqrt(2.0) * torch.sqrt(kmm_val))
    denom = mass + total_mass
    return 2 * (kmm_val / torch.where(denom > 0, denom, 1.0)), mass


def pair_excess91(Ea: Tensor, pa: Tensor, ma: Tensor, Eb: Tensor, pb: Tensor, mb: Tensor) -> tuple[Tensor, Tensor]:
    return mass_excess(kmm(Ea, pa, ma, Eb, pb, mb), ma + mb)


def pstar_over_mass(excess: Tensor, ma: Tensor, mb: Tensor) -> Tensor:
    mass = excess + ma + mb
    den = torch.where(mass == 0, 1.0, mass)
    ratio = (
        0.5
        * torch.sqrt(excess / den)
        * torch.sqrt(1 + (ma + mb) / den)
        * torch.sqrt((excess + 2 * ma) / den)
        * torch.sqrt((excess + 2 * mb) / den)
    )
    return torch.where((ma == 0) & (mb == 0), 0.5, ratio)


def pstar(excess: Tensor, ma: Tensor, mb: Tensor) -> Tensor:
    return (excess + ma + mb) * pstar_over_mass(excess, ma, mb)


# ---------------------------------------------------------------------------
# Optional Triton FP64 Fused Inverse Kernels (fast91)
# ---------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None  # type: ignore[assignment]
    _polar_kernel = _shifted_kernel = None
else:
    @triton.jit
    def _polar_kernel(left_ptr, right_ptr, y_ptr, out_ptr, n, E: tl.constexpr, BLOCK: tl.constexpr):
        ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = ix < n
        left = tl.load(left_ptr + ix, valid, other=0)
        right = tl.load(right_ptr + ix, valid, other=0)
        Y = tl.load(y_ptr + ix, valid, other=0)
        toward_left = left <= right
        lo = tl.full((BLOCK,), -400.0, tl.float64)
        hi = tl.full((BLOCK,), 400.0, tl.float64)
        for _ in range(90):
            u = 0.5 * (lo + hi)
            s = 1.0 / (1.0 + libdevice.exp(-2.0 * u))
            t = 1.0 / (1.0 + libdevice.exp(2.0 * u))
            near, far = tl.where(toward_left, s, t), tl.where(toward_left, t, s)
            distance = libdevice.log1p(near / E) + libdevice.log1p(near / (far + E)) + Y * near
            move_right = tl.where(toward_left, distance < left, distance > right)
            lo, hi = tl.where(move_right, u, lo), tl.where(move_right, hi, u)
        tl.store(out_ptr + ix, 0.5 * (lo + hi), valid)

    @triton.jit
    def _tr_logaddexp(a, b):
        same_inf = (a == b) & (tl.abs(a) == float("inf"))
        return tl.where(same_inf, a, tl.maximum(a, b) + libdevice.log1p(libdevice.exp(-tl.abs(a - b))))

    @triton.jit
    def _tr_log_fraction(x, log_scale):
        return -_tr_logaddexp(0.0, log_scale - libdevice.log(x))

    @triton.jit
    def _tr_log_hprime(x, scale, log_scale, a):
        return a * tl.where(a == 0, 0.0, _tr_log_fraction(x, log_scale)) + libdevice.log1p(a * (scale / (x + scale)))

    @triton.jit
    def _tr_h_difference(left, width, scale, log_scale, a):
        right = left + width
        frac = tl.minimum(width / tl.where(right == 0, 1.0, right), 1.0)
        log_shape = libdevice.log1p(-tl.minimum(frac * (scale / (left + scale)), 1.0))
        log_h_ratio = libdevice.log1p(-frac) + a * tl.where(a == 0, 0.0, log_shape)
        hright = right * libdevice.exp(a * tl.where(a == 0, 0.0, _tr_log_fraction(right, log_scale)))
        return tl.where(a == 0, width, hright * (-libdevice.expm1(log_h_ratio)))

    @triton.jit
    def _tr_h_inverse(y, scale, log_scale, a):
        log_y, ln2 = libdevice.log(y), 0.6931471805599453
        log_low = tl.where(y > 0, log_y, 0.0)
        log_high = tl.minimum(
            _tr_logaddexp(log_y, libdevice.log(a) + log_scale),
            tl.where(y <= scale * libdevice.exp(-a * ln2), (log_y + a * (log_scale + ln2)) / (1.0 + a), float("inf")),
        )
        log_high = tl.where(y > 0, log_high, 0.0)
        log_low = tl.maximum(log_low, tl.where(y > 0, (log_y + a * log_scale) / (1 + a), 0.0))
        x_log = log_high
        for _ in range(10):
            ratio = _tr_logaddexp(0.0, log_scale - x_log)
            residual = x_log - a * ratio - log_y
            slope = 1 + a * (1.0 / (1.0 + libdevice.exp(x_log - log_scale)))
            x_log = tl.minimum(tl.maximum(x_log - residual / slope, log_low), log_high)
        quadratic = 0.5 * y + libdevice.hypot(0.5 * y, libdevice.sqrt(y) * libdevice.sqrt(scale))
        return tl.where((y == 0) | (a == 0), y, tl.where(a == 1, quadratic, libdevice.exp(x_log)))

    @triton.jit
    def _shifted_kernel(
        left_ptr, y_ptr, scale_ptr, a_ptr, upper_ptr, out_ptr, n,
        SHIFTED: tl.constexpr, LEFT_SCALAR: tl.constexpr, Y_SCALAR: tl.constexpr,
        SCALE_SCALAR: tl.constexpr, A_SCALAR: tl.constexpr, UPPER_SCALAR: tl.constexpr, BLOCK: tl.constexpr,
    ):
        ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = ix < n
        y = tl.load(y_ptr + tl.where(Y_SCALAR, 0, ix), valid, other=0)
        scale = tl.load(scale_ptr + tl.where(SCALE_SCALAR, 0, ix), valid, other=1)
        a = tl.load(a_ptr + tl.where(A_SCALAR, 0, ix), valid, other=0)
        log_scale = libdevice.log(scale)
        width = _tr_h_inverse(y, scale, log_scale, a)
        if SHIFTED:
            left = tl.load(left_ptr + tl.where(LEFT_SCALAR, 0, ix), valid, other=0)
            upper = tl.load(upper_ptr + tl.where(UPPER_SCALAR, 0, ix), valid, other=0)
            tangent = tl.where(left > 0, libdevice.exp(libdevice.log(y) - _tr_log_hprime(left, scale, log_scale, a)), float("inf"))
            hi = tl.minimum(tl.minimum(upper, width), tangent)
            lo = tl.minimum(tl.maximum(y, 0.0), hi)
            width = hi
            for _ in range(12):
                residual = _tr_h_difference(left, width, scale, log_scale, a) - y
                hi, lo = tl.where(residual > 0, width, hi), tl.where(residual <= 0, width, lo)
                proposal = width - residual * libdevice.exp(-_tr_log_hprime(left + width, scale, log_scale, a))
                proposal_ok = (tl.abs(proposal) < float("inf")) & (proposal >= lo) & (proposal <= hi)
                width = tl.where(proposal_ok, proposal, 0.5 * lo + 0.5 * hi)
            width = tl.where(y == 0, y, width)
        tl.store(out_ptr + ix, width, valid)


def _polar_supported(left: Tensor, right: Tensor, Y: Tensor, e) -> bool:
    values = (left, right, Y)
    return (
        _polar_kernel is not None
        and left.is_cuda
        and left.numel() > 0
        and all(v.device == left.device and v.dtype == torch.float64 and v.shape == left.shape and v.is_contiguous() for v in values)
        and not (torch.is_grad_enabled() and any(v.requires_grad for v in values))
        and isinstance(e, (float, int))
        and not isinstance(e, bool)
        and math.isfinite(e)
        and e > 0
    )


def _run_polar(left: Tensor, right: Tensor, Y: Tensor, e: float) -> Tensor:
    result = torch.empty_like(left)
    block = 128
    with torch.cuda.device(left.device):
        _polar_kernel[(triton.cdiv(left.numel(), block),)](
            left, right, Y, result, left.numel(), float(e), block, num_warps=4, enable_fp_fusion=False
        )
    return result


@lru_cache(maxsize=64)
def _device_scalar(value: float, device: torch.device) -> Tensor:
    return torch.tensor(value, dtype=torch.float64, device=device)


def _shift_eligible(y: Tensor, values: tuple) -> bool:
    if _shifted_kernel is None or not y.is_cuda or y.dtype != torch.float64:
        return False
    tensors = [v for v in values if isinstance(v, Tensor)]
    if torch.is_grad_enabled() and any(v.requires_grad for v in tensors):
        return False
    shapes = {v.shape for v in tensors if v.ndim}
    return (
        len(shapes) <= 1
        and all(v.device == y.device and v.dtype == torch.float64 and v.is_contiguous() and v.numel() > 0 for v in tensors)
        and all(isinstance(v, (float, int, Tensor)) for v in values)
    )


def _run_shift(left, y: Tensor, scale, a, upper, *, shifted: bool) -> Tensor:
    inputs = (left, y, scale, a, upper)
    values = tuple(v if isinstance(v, Tensor) else _device_scalar(float(v), y.device) for v in inputs)
    shape = next((v.shape for v in values if v.ndim), y.shape)
    result = torch.empty(shape, dtype=torch.float64, device=y.device)
    block = 128
    with torch.cuda.device(y.device):
        _shifted_kernel[(triton.cdiv(result.numel(), block),)](
            *values, result, result.numel(), shifted, *(v.ndim == 0 for v in values), block,
            num_warps=4, enable_fp_fusion=False,
        )
    return result


_reference_shifted = ContextVar("nutmeg_m2_fast91_reference_shifted", default=False)


def install_fused_inverse(mode: str = "both") -> tuple[object, Counter]:
    """Enable ``reuse`` inverse + optional CUDA Triton FP64 inverse kernels (CPU-safe fallback)."""
    global h_inverse, _inverse_difference, polar_inverse_distances
    counter: Counter = Counter()
    if mode == "native":
        return (lambda: None), counter
    if mode not in ("polar", "shifted", "both"):
        raise ValueError(f"Unknown fused inverse mode: {mode!r}")
    prev_mode = INVERSE_IMPLEMENTATION
    select_inverse_implementation("reuse")
    if triton is None:
        return (lambda: select_inverse_implementation(prev_mode)), counter

    orig_polar = polar_inverse_distances
    orig_h = h_inverse
    orig_shift = _inverse_difference

    if mode in ("polar", "both"):
        def _fast_polar(left: Tensor, right: Tensor, Y: Tensor, e):
            if _polar_supported(left, right, Y, e):
                counter["_run"] += 1
                return _run_polar(left, right, Y, float(e))
            return orig_polar(left, right, Y, e)
        polar_inverse_distances = _fast_polar

    if mode in ("shifted", "both"):
        def _fast_h(y: Tensor, scale, a):
            if not _reference_shifted.get() and _shift_eligible(y, (y, scale, a)):
                counter["_run_h_inverse"] += 1
                return _run_shift(0.0, y, scale, a, 0.0, shifted=False)
            return orig_h(y, scale, a)

        def _fast_diff(left: Tensor, diff: Tensor, scale, a, upper: Tensor):
            if _shift_eligible(diff, (left, diff, scale, a, upper)):
                counter["_run_inverse_difference"] += 1
                return _run_shift(left, diff, scale, a, upper, shifted=True)
            token = _reference_shifted.set(True)
            try:
                return orig_shift(left, diff, scale, a, upper)
            finally:
                _reference_shifted.reset(token)

        h_inverse = _fast_h
        _inverse_difference = _fast_diff

    def restore() -> None:
        global h_inverse, _inverse_difference, polar_inverse_distances
        h_inverse = orig_h
        _inverse_difference = orig_shift
        polar_inverse_distances = orig_polar
        select_inverse_implementation(prev_mode)

    return restore, counter
