"""Retain within-leaf offsets before forming a rounded absolute asinh value."""
from __future__ import annotations

import math

import torch

import c2f91
import tmol91


def _regular(head, g, lower, upper, generator):
    ulo, uhi = head.u_window(lower, upper)
    n = len(ulo)
    parent = torch.zeros(n, dtype=torch.long, device=ulo.device)
    valid = uhi > ulo
    for level in range(head.D):
        logits, mask = head._child_logits(g, ulo, uhi, parent, level, 0.)
        mask = torch.where(valid[:, None], mask, torch.ones_like(mask))
        prob = torch.softmax(logits.double().masked_fill(~mask, -torch.inf), -1)
        digit = torch.multinomial(prob.float(), 1, generator=generator)[:, 0]
        valid = valid & mask.gather(-1, digit[:, None])[:, 0]
        parent = parent * head.K + digit
    a = torch.maximum(head.edge(parent), ulo)
    b = torch.minimum(head.edge(parent + 1), uhi)
    uniform = tmol91._open_uniform(ulo.shape, ulo.device, generator)
    span = b - a
    low_clip = torch.asinh(lower / head.s) < head.u0
    high_clip = torch.asinh(upper / head.s) > head.u1
    left_edge = torch.where(low_clip, head.s * math.sinh(head.u0), lower)
    right_edge = torch.where(high_clip, head.s * math.sinh(head.u1), upper)
    below_u = (a - ulo) + uniform * span
    above_u = (uhi - b) + (1. - uniform) * span
    left = (left_edge - lower) + c2f91.sinh_difference(left_edge, below_u, head.s)
    right = (upper - right_edge) - c2f91.sinh_difference(right_edge, -above_u, head.s)
    u = a + uniform * span
    valid = valid & (span > 0) & (left > 0) & (right > 0)
    return head.s * torch.sinh(u), u, parent, valid, left, right


@torch.no_grad()
def sample_xi(head, g, lower, upper, generator=None, *, width):
    _, _, _, narrow = c2f91._window(head, width, upper)
    if not bool(narrow.any()):
        return _regular(head, g, lower, upper, generator)
    if bool(narrow.all()):
        return c2f91._sample_relative(head, g, upper, width, generator)
    use = ~narrow
    regular = _regular(head, g[use], lower[use], upper[use], generator)
    special = c2f91._sample_relative(head, g[narrow], upper[narrow], width[narrow], generator)
    result = []
    for rv, sv in zip(regular, special):
        merged = upper.new_empty(upper.shape, dtype=rv.dtype)
        merged[use], merged[narrow] = rv, sv
        result.append(merged)
    return tuple(result)
