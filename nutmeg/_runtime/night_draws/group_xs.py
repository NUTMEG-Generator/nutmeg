"""Normalize subnormal zero-anchored group-excess grids without changing their law."""
from functools import partial
import math
from types import MethodType

import torch

import chart91 as H
from night_chart import tiny_bounded as TB

# A positive surrogate still inside the same zero-origin leaf. The Jacobian
# exactly accounts for this deterministic rescaling.
UNIT_WIDTH = 1e-100
LOG_UNIT_WIDTH = math.log(UNIT_WIDTH)


def log_h(log_x, scale, exponent):
    log_ratio = -torch.logaddexp(torch.zeros_like(log_x), math.log(scale) - log_x)
    return log_x + exponent * torch.where(exponent == 0, 0., log_ratio)


def log_width(top, scale, a, b):
    first = log_h(top.log(), scale, a)
    return first, log_h(first, scale, b)


def needs_unit(top, scale, a, b):
    _, width = log_width(top, scale, a, b)
    return (top > 0) & torch.isfinite(width) & (width < math.log(torch.finfo(top.dtype).tiny))


def distances(x, lo, hi, sl, sh, a, b):
    left, right, mapped_width, jac = H.bounded_distances(x, lo, hi, sl, sh, a, b)
    normalized = needs_unit(hi, sl, a, b) & (lo == 0) & (sl == sh)
    if bool(normalized.any()):
        xx, top, aa, bb = x[normalized], hi[normalized], a[normalized], b[normalized]
        log_first, log_mapped = log_width(top, sl, aa, bb)
        y = top - xx
        # h(top-x) is not the high distance after the first map.
        edge, ratio, _, _ = H._h_difference_factors(xx, y, sl, aa)
        log_other = log_h(edge.log(), sl, aa) + ratio.log()
        # When the low margin is very small its fraction still controls the
        # high ratio accurately, without subtracting two equal log widths.
        r = torch.exp(log_h(xx.log(), sl, aa) - log_first).clamp(0., 1.)
        near_lo = r < .5
        log_other = torch.where(near_lo, log_first + torch.log1p(-r), log_other)
        log_ratio = torch.where(near_lo, torch.log1p(-r), log_other - log_first)
        shape = torch.log1p(-r * torch.sigmoid(math.log(sh) - log_other))
        log_from_right = torch.where(near_lo, log_ratio + bb * shape,
                                     log_h(log_other, sh, bb) - log_mapped)
        unit_left = -torch.expm1(log_from_right)
        unit_left = torch.where(xx == 0, 0., unit_left)
        unit_right = torch.exp(log_from_right)
        left[normalized] = UNIT_WIDTH * unit_left
        right[normalized] = UNIT_WIDTH * unit_right
        mapped_width[normalized] = UNIT_WIDTH
        jac[normalized] = jac[normalized] - log_mapped + LOG_UNIT_WIDTH
    return left, right, mapped_width, jac


def install_geometry():
    import groupgeom91

    original = groupgeom91._xs_distances
    groupgeom91._xs_distances = distances

    def restore():
        groupgeom91._xs_distances = original

    return restore


def install_model(model):
    native = model._draw_xs91

    def draw(self, h, top, al, ah, gen):
        scale = self.chart91_scales["xs0"]
        narrow = needs_unit(top, scale, al, ah) & torch.isfinite(h).all(1)
        if not bool(narrow.any()):
            return native(h, top, al, ah, gen)
        regular = ~narrow
        xs = torch.zeros_like(top)
        valid = torch.zeros_like(narrow)
        if bool(regular.any()):
            xs[regular], valid[regular] = native(h[regular], top[regular], al[regular], ah[regular], gen)
        zero = torch.zeros_like(top[narrow])
        _, width_log = log_width(top[narrow], scale, al[narrow], ah[narrow])
        u, v, support = TB.draw_single_leaf(self.xs_head, zero, width_log, gen)
        x, room = TB.invert_fraction(u, v, zero, top[narrow], scale, scale, al[narrow], ah[narrow])
        xs[narrow] = x
        valid[narrow] = support & (x > 0) & (room > 0)
        return xs, valid

    model._draw_xs91 = MethodType(draw, model)

    def restore():
        del model._draw_xs91

    return restore
