"""Log-width partner grids on the experimental K91 path, without new weights."""
from __future__ import annotations

from functools import partial
import inspect
import textwrap

import torch

from night_chart import regular_grid, tiny_bounded as TB


def _subset(args, mask):
    return tuple(x[mask] if isinstance(x, torch.Tensor) and x.ndim else x for x in args)


def _regular(head, h, args, gen):
    import chart91 as H

    lo, hi = args[:2]
    _, width = H.bounded_window(*args, centered=True)
    _, _, _, valid, left, right = regular_grid.sample_xi(
        head, h, lo, lo + width, generator=gen, width=width)
    a, b = H.bounded_inverse_distances(left, right, *args)
    point = torch.where(a <= b, lo + a, hi - b)
    return point, valid, a, b


def sample_bounded(head, h, args, gen, *, log_windows=True):
    lo, hi = args[:2]
    if not log_windows:
        return _regular(head, h, args, gen)
    logw = TB.log_width(*args)
    tiny = TB.requires_log_width(logw)
    if not bool(tiny.any()):
        return _regular(head, h, args, gen)
    value, a, b = [torch.zeros_like(lo) for _ in range(3)]
    valid = torch.zeros_like(tiny)
    if bool((~tiny).any()):
        r = _regular(head, h[~tiny], _subset(args, ~tiny), gen)
        value[~tiny], valid[~tiny], a[~tiny], b[~tiny] = r
    z0, z1, ok = TB.draw_single_leaf(head, lo[tiny], logw[tiny], gen)
    x, y = TB.invert_fraction(z0, z1, *_subset(args, tiny))
    a[tiny], b[tiny] = x, y
    valid[tiny] = ok & (x > 0) & (y > 0)
    value[tiny] = torch.where(x <= y, lo[tiny] + x, hi[tiny] - y)
    return value, valid, a, b


def window(model, geometry, mi, mj, fixed, fiber):
    import geom91
    import chart91 as H

    args = geom91.partner_parameters(geometry, mi, mj, fixed, torch.where(fixed, 0., fiber),
                                     model.chart91_scales)
    _, width = H.bounded_window(*args, centered=True)
    logw = TB.log_width(*args)
    tiny = TB.requires_log_width(logw)
    ok = (width > 0) & ~tiny
    if bool(tiny.any()):
        _, ok[tiny] = TB.single_leaf(model.q_head, args[0][tiny], logw[tiny])
    return (geometry["w"] > 1e-12) & (args[1] > args[0]) & ok


def score_grid(original, head, g, x, lo, hi, left, right, width):
    # Only partner and swap carry a negative width, encoding log(width)
    # below the normal floating-point range. Their single native leaf
    # has unit probability, and the local native grid is uniform.
    tiny = width < 0
    if not bool(tiny.any()):
        return original(head, g, x, lo, hi, left, right, width)
    lp, valid = torch.full_like(width, -torch.inf), torch.zeros_like(tiny)
    if bool((~tiny).any()):
        args = [arg[~tiny] for arg in (g, x, lo, hi, left, right, width)]
        lp[~tiny], valid[~tiny] = original(head, *args)
    _, ok = TB.single_leaf(head, lo[tiny], width[tiny])
    valid[tiny] = ok
    lp[tiny] = torch.where(ok, -width[tiny], -torch.inf)
    return lp, valid


def install_geometry(*, broad_clip=False):
    """Only for an opt-in learned model in a dedicated geometry process."""
    import geom91 as G
    from sampler91 import replace_once

    base = G.partner_encode91
    original_window = G.energy_window_details91
    window = partial(original_window, broad_clip=True) if broad_clip else original_window
    src = textwrap.dedent(inspect.getsource(base))
    src = replace_once(
        src, "    qml, qmh = qlo, qlo + qwidth",
        """    qml, qmh = qlo, qlo + qwidth
    logw = log_width(*args)
    use_log = requires_log_width(logw)
    qwidth = torch.where(use_log, logw, qwidth)""",
    )
    src = replace_once(src, "(qwidth > 0)", "((qwidth > 0) | use_log)")
    # The precision scorer copies globals while the sampler resolves the module's
    # function dynamically. Bind the same callable to both before returning.
    ns = dict(base.__globals__, log_width=TB.log_width, requires_log_width=TB.requires_log_width,
              energy_window_details91=window)
    exec(compile(src, "<night_chart.partner_encode>", "exec"), ns)
    G.partner_encode91 = ns["partner_encode91"]
    G.energy_window_details91 = window

    def undo():
        G.partner_encode91 = base
        G.energy_window_details91 = original_window

    return undo
