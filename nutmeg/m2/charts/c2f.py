"""Coarse-to-fine fixed asinh-grid head (C2FHead), endpoint-relative c2f91 overlap, and tiny_bounded."""
from __future__ import annotations

import math
from decimal import Decimal, localcontext
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..brc import above_up_to_coord, anchor_masses, coord_to_above_up, mass_window, suffix_mass
from .distributions import _rms70_context, make_rms_mlp, open_uniform


def suffix_masses(fixed: Tensor, lower: Tensor, variable: Tensor, reference: Tensor, slot_mask: Tensor):
    slot_mask = slot_mask.bool()
    variable = variable.bool() & slot_mask
    m_min, m_anchor = anchor_masses(fixed.double(), lower.double(), variable, reference.double(), slot_mask)
    return suffix_mass(m_min, slot_mask), suffix_mass(m_anchor, slot_mask)


def eps_to_z(eps: Tensor, w: dict[str, Tensor], lo: Tensor, A: Tensor):
    M = A + eps
    above = M.square() - lo.square()
    up = w["span"] - above
    z, ok = above_up_to_coord(above, up, w, torch.ones_like(up, dtype=torch.bool))
    x = above - w["S"]
    main = (x >= 0) | ~w["tail"]
    safe = lambda v: torch.where(v > 0, v, torch.ones_like(v))
    g_main = 2 * M / safe(x + w["d"]) + 2 * M / safe(up)
    kap = w["S"] * (1 / safe(w["d"]) + 1 / safe(w["Wm"]))
    g_tail = kap * 2 * M / safe(above)
    dz = torch.where(main, g_main, g_tail)
    ok = ok & torch.isfinite(z) & torch.isfinite(dz) & (dz > 0)
    return z, dz, ok


def z_to_eps(z: Tensor, w: dict[str, Tensor], A: Tensor) -> Tensor:
    above, _ = coord_to_above_up(z.double(), w)
    return (w["lo2"] + above.clamp_min(0)).sqrt() - A


def xi_window_c2f(kappa: Tensor, lo: Tensor, A: Tensor):
    w = mass_window(kappa.double().clamp_min(0), lo.double(), A.double())
    return lo.double() - A.double(), lo.double() + kappa.double().clamp_min(0) - A.double(), w


class C2FHead(nn.Module):
    """Hierarchical categorical density on a fixed asinh grid in ``xi`` (v2 edge-fix + fast context-once)."""

    def __init__(
        self,
        ctx: int,
        *,
        K: int = 32,
        D: int = 3,
        s: float = 1e-3,
        xi_min: float = -40.0,
        xi_max: float = 10.0,
        hidden: int = 512,
        level_dim: int = 16,
        n_freq: int | None = None,
        edge_features: bool = False,
        overlap_offset: bool = False,
        n_norm70: int | None = None,
        fast_context_once: bool = False,
    ) -> None:
        super().__init__()
        self.edge_features = bool(edge_features)
        self.overlap_offset = bool(overlap_offset)
        self.fast_context_once = bool(fast_context_once)
        self.K, self.D, self.s = int(K), int(D), float(s)
        self.xi_min = float(xi_min)
        self.xi_max = float(xi_max)
        self.u0, self.u1 = math.asinh(self.xi_min / self.s), math.asinh(self.xi_max / self.s)
        self.N = self.K**self.D
        self.du = (self.u1 - self.u0) / self.N
        nf = int(n_freq) if n_freq is not None else int(round(math.log2(self.K))) * (self.D - 1) + 1
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(nf, dtype=torch.float64), persistent=False)
        self.level = nn.Embedding(self.D, level_dim)
        self.n_in = ctx + 2 + 1 + 2 * nf + 1 + level_dim + (2 if self.edge_features else 0)
        self.mlp = make_rms_mlp(self.n_in, hidden, self.K, n_norm70=n_norm70)
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.zero_()

    def set_xi_max(self, xi_max: float) -> None:
        self.xi_max = float(xi_max)
        self.u1 = math.asinh(self.xi_max / self.s)
        self.du = (self.u1 - self.u0) / float(self.N)

    def edge(self, m: Tensor) -> Tensor:
        m = m.double()
        return torch.where(m >= self.N, torch.full_like(m, self.u1), self.u0 + m * self.du)

    def leaf_of(self, u: Tensor) -> tuple[Tensor, Tensor]:
        j = torch.floor((u - self.u0) / self.du).clamp(0, self.N - 1).long()
        j = torch.where(u < self.edge(j), j - 1, j).clamp(0, self.N - 1)
        j = torch.where(u >= self.edge(j + 1), j + 1, j).clamp(0, self.N - 1)
        valid = (u >= self.u0) & (u <= self.u1) & torch.isfinite(u)
        return j, valid

    def u_window(self, xlo: Tensor, xhi: Tensor) -> tuple[Tensor, Tensor]:
        return torch.asinh(xlo / self.s).clamp(self.u0, self.u1), torch.asinh(xhi / self.s).clamp(self.u0, self.u1)

    def _features_rest(self, ulo: Tensor, uhi: Tensor, parent: Tensor, level: int, dt: torch.dtype) -> Tensor:
        span = self.K ** (self.D - level)
        a, b = self.edge(parent * span), self.edge((parent + 1) * span)
        half, mid = 0.5 * (self.u1 - self.u0), 0.5 * (self.u1 + self.u0)
        v = (0.5 * (a + b) - mid) / half
        ang = v[:, None] * self.freqs
        lw = torch.log((b - a) / (self.u1 - self.u0)) / math.log(self.N)
        win = torch.stack(((ulo - mid) / half, (uhi - mid) / half), -1)
        lev = self.level(torch.full_like(parent, level))
        parts = [win.to(dt), v[:, None].to(dt), torch.sin(ang).to(dt), torch.cos(ang).to(dt), lw[:, None].to(dt), lev.to(dt)]
        if self.edge_features:
            wc = (b - a) / self.K
            rel = torch.stack((((ulo - a) / wc).clamp(-1, self.K + 1), ((uhi - a) / wc).clamp(-1, self.K + 1)), -1) / self.K
            parts.append(rel.to(dt))
        return torch.cat(parts, -1)

    def _features(self, g: Tensor, ulo: Tensor, uhi: Tensor, parent: Tensor, level: int) -> Tensor:
        dt = self.mlp[0].weight.dtype
        return torch.cat((g.to(dt), self._features_rest(ulo, uhi, parent, level, dt)), -1)

    def _child_logits(self, g: Tensor, ulo: Tensor, uhi: Tensor, parent: Tensor, level: int, masked_value: float):
        f = self.mlp(self._features(g, ulo, uhi, parent, level))
        span = self.K ** (self.D - 1 - level)
        k = torch.arange(self.K, device=parent.device)
        start = (parent[:, None] * self.K + k[None]) * span
        e0, e1 = self.edge(start), self.edge(start + span)
        m = torch.minimum(e1, uhi[:, None]) - torch.maximum(e0, ulo[:, None])
        mask = m > 0
        if self.overlap_offset:
            off = torch.log(torch.where(mask, m, torch.ones_like(m)) / (e1 - e0))
            f = f + off.to(f.dtype)
        return f.masked_fill(~mask, masked_value), mask

    def _path_logp_eager(self, g: Tensor, j: Tensor, ulo: Tensor, uhi: Tensor) -> tuple[Tensor, Tensor]:
        P = len(j)
        feats, masks, digits, offs = [], [], [], []
        k = torch.arange(self.K, device=j.device)
        for l in range(self.D):
            parent = j // (self.K ** (self.D - l))
            digits.append((j // (self.K ** (self.D - 1 - l))) % self.K)
            feats.append(self._features(g, ulo, uhi, parent, l))
            span = self.K ** (self.D - 1 - l)
            start = (parent[:, None] * self.K + k[None]) * span
            e0, e1 = self.edge(start), self.edge(start + span)
            mm = torch.minimum(e1, uhi[:, None]) - torch.maximum(e0, ulo[:, None])
            masks.append(mm > 0)
            offs.append(torch.log(torch.where(mm > 0, mm, torch.ones_like(mm)) / (e1 - e0)))
        logits = self.mlp(torch.cat(feats, 0)).view(self.D, P, self.K)
        mask = torch.stack(masks, 0)
        if self.overlap_offset:
            logits = logits + torch.stack(offs, 0).to(logits.dtype)
        lsm = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
        d = torch.stack(digits, 0)
        lp = lsm.gather(-1, d[..., None])[..., 0].double().sum(0)
        return lp, mask.gather(-1, d[..., None])[..., 0].all(0)

    def _path_logp(self, g: Tensor, j: Tensor, ulo: Tensor, uhi: Tensor) -> tuple[Tensor, Tensor]:
        if not self.fast_context_once:
            return self._path_logp_eager(g, j, ulo, uhi)
        lin0 = self.mlp[0]
        dt = lin0.weight.dtype
        g_in = _rms70_context(g.to(dt), lin0)
        if g_in is None or hasattr(lin0, "lora_ad") or len(lin0._forward_hooks) > 0:
            return self._path_logp_eager(g, j, ulo, uhi)
        P = len(j)
        feats, masks, digits, offs = [], [], [], []
        k = torch.arange(self.K, device=j.device)
        ctx = g_in.shape[-1]
        for l in range(self.D):
            parent = j // (self.K ** (self.D - l))
            digits.append((j // (self.K ** (self.D - 1 - l))) % self.K)
            feats.append(self._features_rest(ulo, uhi, parent, l, dt))
            span = self.K ** (self.D - 1 - l)
            start = (parent[:, None] * self.K + k[None]) * span
            e0, e1 = self.edge(start), self.edge(start + span)
            mm = torch.minimum(e1, uhi[:, None]) - torch.maximum(e0, ulo[:, None])
            masks.append(mm > 0)
            offs.append(torch.log(torch.where(mm > 0, mm, torch.ones_like(mm)) / (e1 - e0)))
        hg = F.linear(g_in, lin0.weight[:, :ctx])
        hf = F.linear(torch.cat(feats, 0), lin0.weight[:, ctx:], lin0.bias)
        x = (hf.view(self.D, P, -1) + hg[None]).view(self.D * P, -1)
        logits = self.mlp[1:](x).view(self.D, P, self.K)
        mask = torch.stack(masks, 0)
        if self.overlap_offset:
            logits = logits + torch.stack(offs, 0).to(logits.dtype)
        lsm = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
        d = torch.stack(digits, 0)
        lp = lsm.gather(-1, d[..., None])[..., 0].double().sum(0)
        return lp, mask.gather(-1, d[..., None])[..., 0].all(0)

    def log_prob_xi(self, g: Tensor, xi: Tensor, xlo: Tensor, xhi: Tensor) -> tuple[Tensor, Tensor]:
        ulo, uhi = self.u_window(xlo, xhi)
        u = torch.asinh(xi / self.s)
        j, valid = self.leaf_of(u)
        lp, dok = self._path_logp(g, j, ulo, uhi)
        ov = torch.minimum(self.edge(j + 1), uhi) - torch.maximum(self.edge(j), ulo)
        valid = valid & dok & (ov > 0)
        sl = torch.log(torch.where(ov > 0, ov, torch.ones_like(ov)))
        lpx = lp - sl - torch.log(torch.hypot(torch.full_like(xi, self.s), xi))
        return torch.where(valid, lpx, torch.full_like(lpx, float("-inf"))), valid

    @torch.no_grad()
    def leaf_probs(self, g: Tensor, xlo: Tensor, xhi: Tensor) -> Tensor:
        ulo, uhi = self.u_window(xlo, xhi)
        P = len(xlo)
        lp = torch.zeros(P, 1, dtype=torch.float64, device=g.device)
        for l in range(self.D):
            n = self.K**l
            parent = torch.arange(n, device=g.device)[None].expand(P, n).reshape(-1)
            gg = g[:, None].expand(P, n, g.shape[-1]).reshape(P * n, -1)
            lo_ = ulo[:, None].expand(P, n).reshape(-1)
            hi_ = uhi[:, None].expand(P, n).reshape(-1)
            logits, _ = self._child_logits(gg, lo_, hi_, parent, l, float("-inf"))
            ls = torch.nan_to_num(torch.log_softmax(logits, -1).double().view(P, n, self.K), nan=float("-inf"))
            lp = (lp[..., None] + ls).reshape(P, n * self.K)
        return torch.exp(lp)

    @torch.no_grad()
    def sample_xi(self, g: Tensor, xlo: Tensor, xhi: Tensor, generator=None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        ulo, uhi = self.u_window(xlo, xhi)
        P = len(xlo)
        parent = torch.zeros(P, dtype=torch.long, device=g.device)
        ok = uhi > ulo
        for l in range(self.D):
            logits, mask = self._child_logits(g, ulo, uhi, parent, l, 0.0)
            mask = torch.where(ok[:, None], mask, torch.ones_like(mask))
            pr = torch.softmax(logits.double().masked_fill(~mask, float("-inf")), -1)
            d = torch.multinomial(pr.float(), 1, generator=generator)[:, 0]
            ok = ok & mask.gather(-1, d[:, None])[:, 0]
            parent = parent * self.K + d
        a, b = torch.maximum(self.edge(parent), ulo), torch.minimum(self.edge(parent + 1), uhi)
        U = torch.rand(P, dtype=torch.float64, device=g.device, generator=generator)
        u = a + U * (b - a)
        xi = self.s * torch.sinh(u)
        ok = ok & (b > a) & (u > ulo) & (u < uhi)
        return xi, u, parent, ok


def _c2f_hypot(x: Tensor, scale: float) -> Tensor:
    return torch.hypot(x, torch.full_like(x, scale))


def asinh_difference(x: Tensor, other: Tensor, distance: Tensor, scale: float) -> Tensor:
    ratio = distance / (_c2f_hypot(x, scale) + _c2f_hypot(other, scale))
    small = ratio.abs() < 0.75
    stable = 2 * torch.atanh(torch.where(small, ratio, 0.0))
    return torch.where(small, stable, torch.asinh(other / scale) - torch.asinh(x / scale))


def sinh_difference(x: Tensor, delta: Tensor, scale: float) -> Tensor:
    half = delta / 2
    midpoint = torch.asinh(x / scale) + half
    return 2 * (scale * torch.cosh(midpoint)) * torch.sinh(half)


def c2f91_window(head: C2FHead, width: Tensor, upper: Tensor):
    lower = upper - width
    span = asinh_difference(lower, upper, width, head.s)
    abs_u = torch.asinh(upper / head.s)
    threshold = (2**24 * torch.finfo(upper.dtype).eps) * abs_u.abs().clamp_min(1)
    return lower, span, abs_u, (span <= threshold) & (width > 0)


@lru_cache(maxsize=2048)
def _edge_expansion(u: float, scale: float) -> tuple[float, float]:
    with localcontext() as ctx:
        ctx.prec = 60
        eu = Decimal.from_float(u).exp()
        x = Decimal.from_float(scale) * (eu - 1 / eu) / 2
        rounded = float(x)
        return rounded, float(x - Decimal.from_float(rounded))


def c2f91_edge_relative(head: C2FHead, edge_u: Tensor, upper: Tensor) -> Tensor:
    edge_x = head.s * torch.sinh(edge_u)
    distance = edge_x - upper
    threshold = (16 * torch.finfo(upper.dtype).eps) * _c2f_hypot(edge_x, head.s)
    close = distance.abs() <= threshold
    if bool(close.any()):
        for u in torch.unique(edge_u[close]).detach().cpu().tolist():
            high, low = _edge_expansion(u, head.s)
            distance = torch.where(edge_u == u, (high - upper) + low, distance)
    return asinh_difference(upper, edge_x, distance, head.s)


def _c2f91_children(head: C2FHead, g: Tensor, upper: Tensor, span: Tensor, abs_u: Tensor, parent: Tensor, level: int):
    extent = head.K ** (head.D - 1 - level)
    child = torch.arange(head.K, device=parent.device)
    index = (parent[:, None] * head.K + child[None]) * extent
    e0, e1 = head.edge(index), head.edge(index + extent)
    upper_col = upper[:, None]
    d0 = c2f91_edge_relative(head, e0, upper_col)
    d1 = c2f91_edge_relative(head, e1, upper_col)
    low, high = torch.maximum(d0, -span[:, None]), torch.minimum(d1, torch.zeros_like(d1))
    overlap = high - low
    mask = overlap > 0
    ulo, uhi = (abs_u - span).clamp(head.u0, head.u1), abs_u.clamp(head.u0, head.u1)
    raw = head.mlp(head._features(g, ulo, uhi, parent, level)).double()
    if head.overlap_offset:
        raw = raw + torch.log(torch.where(mask, overlap, 1.0)) - torch.log(e1 - e0)
    soft_mask = mask | ~mask.any(-1, keepdim=True)
    return raw.masked_fill(~soft_mask, -torch.inf), mask, low, high, overlap


def _c2f91_score_relative(head: C2FHead, g: Tensor, upper: Tensor, width: Tensor, left: Tensor, right: Tensor):
    _, span, abs_u, _ = c2f91_window(head, width, upper)
    x = upper - right
    point = asinh_difference(upper, x, -right, head.s)
    j, _ = head.leaf_of(abs_u + point)
    j = torch.where(point < c2f91_edge_relative(head, head.edge(j), upper), j - 1, j).clamp(0, head.N - 1)
    j = torch.where(point >= c2f91_edge_relative(head, head.edge(j + 1), upper), j + 1, j).clamp(0, head.N - 1)
    grid_lo = c2f91_edge_relative(head, head.edge(torch.zeros_like(j)), upper)
    grid_hi = c2f91_edge_relative(head, head.edge(torch.full_like(j, head.N)), upper)
    valid = (left >= 0) & (right >= 0) & (width > 0) & (point >= grid_lo) & (point <= grid_hi)
    lp = torch.zeros_like(upper)
    for level in range(head.D):
        extent = head.K ** (head.D - 1 - level)
        parent, digit = j // (head.K * extent), ((j // extent) % head.K)[:, None]
        logits, good, _, _, overlap = _c2f91_children(head, g, upper, span, abs_u, parent, level)
        valid = valid & good.gather(-1, digit)[:, 0]
        lp = lp + torch.log_softmax(logits, -1).gather(-1, digit)[:, 0]
    leaf_overlap = overlap.gather(-1, digit)[:, 0]
    logp = lp - torch.log(torch.where(leaf_overlap > 0, leaf_overlap, 1.0)) - torch.log(_c2f_hypot(x, head.s))
    return torch.where(valid, logp, -torch.inf), valid


def c2f91_log_prob_xi(head: C2FHead, g: Tensor, x: Tensor, xlo: Tensor, xhi: Tensor, *,
                      left: Tensor, right: Tensor, width: Tensor) -> tuple[Tensor, Tensor]:
    _, _, _, narrow = c2f91_window(head, width, xhi)
    if not bool(narrow.any()):
        return head.log_prob_xi(g, x, xlo, xhi)
    if bool(narrow.all()):
        return _c2f91_score_relative(head, g, xhi, width, left, right)
    base = ~narrow
    logits, ok = head.log_prob_xi(g[base], x[base], xlo[base], xhi[base])
    special, special_ok = _c2f91_score_relative(head, g[narrow], xhi[narrow], width[narrow], left[narrow], right[narrow])
    result, valid = torch.empty_like(xhi), torch.empty_like(narrow)
    result[base], result[narrow] = logits, special
    valid[base], valid[narrow] = ok, special_ok
    return result, valid


def _c2f91_sample_relative(head: C2FHead, g: Tensor, upper: Tensor, width: Tensor, generator):
    lower, span, abs_u, _ = c2f91_window(head, width, upper)
    parent = torch.zeros(len(upper), dtype=torch.long, device=upper.device)
    valid = width > 0
    for level in range(head.D):
        logits, good, low, high, overlap = _c2f91_children(head, g, upper, span, abs_u, parent, level)
        digit = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)
        valid = valid & good.gather(-1, digit)[:, 0]
        parent = parent * head.K + digit[:, 0]
    a, b, overlap = low.gather(-1, digit)[:, 0], high.gather(-1, digit)[:, 0], overlap.gather(-1, digit)[:, 0]
    uniform = torch.rand(upper.shape, dtype=torch.float64, device=upper.device, generator=generator)
    du_left, du_right = (a + span) + uniform * overlap, -b + (1 - uniform) * overlap
    left, right = sinh_difference(lower, du_left, head.s), -sinh_difference(upper, -du_right, head.s)
    x = torch.where(left < right, lower + left, upper - right)
    valid = valid & (overlap > 0) & (left > 0) & (right > 0)
    return x, abs_u - du_right, parent, valid, left, right


def _regular_grid_draw(head: C2FHead, g: Tensor, lower: Tensor, upper: Tensor, generator):
    ulo, uhi = head.u_window(lower, upper)
    parent = torch.zeros(len(ulo), dtype=torch.long, device=ulo.device)
    valid = uhi > ulo
    for level in range(head.D):
        logits, mask = head._child_logits(g, ulo, uhi, parent, level, 0.0)
        mask = torch.where(valid[:, None], mask, torch.ones_like(mask))
        prob = torch.softmax(logits.double().masked_fill(~mask, -torch.inf), -1)
        digit = torch.multinomial(prob.float(), 1, generator=generator)[:, 0]
        valid = valid & mask.gather(-1, digit[:, None])[:, 0]
        parent = parent * head.K + digit
    a, b = torch.maximum(head.edge(parent), ulo), torch.minimum(head.edge(parent + 1), uhi)
    uniform = open_uniform(ulo.shape, ulo.device, generator)
    span = b - a
    low_clip, high_clip = torch.asinh(lower / head.s) < head.u0, torch.asinh(upper / head.s) > head.u1
    left_edge = torch.where(low_clip, head.s * math.sinh(head.u0), lower)
    right_edge = torch.where(high_clip, head.s * math.sinh(head.u1), upper)
    below_u, above_u = (a - ulo) + uniform * span, (uhi - b) + (1.0 - uniform) * span
    left = (left_edge - lower) + sinh_difference(left_edge, below_u, head.s)
    right = (upper - right_edge) - sinh_difference(right_edge, -above_u, head.s)
    u = a + uniform * span
    valid = valid & (span > 0) & (left > 0) & (right > 0)
    return head.s * torch.sinh(u), u, parent, valid, left, right


@torch.no_grad()
def regular_grid_sample_xi(head: C2FHead, g: Tensor, lower: Tensor, upper: Tensor, generator=None, *, width: Tensor):
    _, _, _, narrow = c2f91_window(head, width, upper)
    if not bool(narrow.any()):
        return _regular_grid_draw(head, g, lower, upper, generator)
    if bool(narrow.all()):
        return _c2f91_sample_relative(head, g, upper, width, generator)
    use = ~narrow
    regular = _regular_grid_draw(head, g[use], lower[use], upper[use], generator)
    special = _c2f91_sample_relative(head, g[narrow], upper[narrow], width[narrow], generator)
    out = []
    for rv, sv in zip(regular, special):
        merged = upper.new_empty(upper.shape, dtype=rv.dtype)
        merged[use], merged[narrow] = rv, sv
        out.append(merged)
    return tuple(out)


_LOG_HALF = -math.log(2.0)
_LOG_TINY = math.log(torch.finfo(torch.float64).tiny) + math.log(1024.0)


def _tb_map_log(log_x: Tensor, scale, exponent) -> Tensor:
    log_s = torch.as_tensor(scale, dtype=log_x.dtype, device=log_x.device).log()
    return log_x - exponent * F.softplus(log_s - log_x)


def tb_log_width(lo: Tensor, hi: Tensor, scale_lo, scale_hi, a_lo, a_hi) -> Tensor:
    return _tb_map_log(_tb_map_log((hi - lo).log(), scale_lo, a_lo), scale_hi, a_hi)


def tb_requires_log_width(value: Tensor) -> Tensor:
    return torch.isfinite(value) & (value < _LOG_TINY)


def _tb_invert_ratio(log_target: Tensor, log_edge: Tensor, scale, exponent) -> Tensor:
    offset = log_edge - torch.as_tensor(scale, dtype=log_edge.dtype, device=log_edge.device).log()
    frac = torch.sigmoid(offset)
    low, high = log_target, log_target / (1 + exponent)
    point = high
    for _ in range(9):
        chord = torch.log1p(frac * torch.expm1(point))
        error = (1 + exponent) * point - exponent * chord - log_target
        low, high = torch.where(error < 0, point, low), torch.where(error > 0, point, high)
        derivative = 1 + exponent * torch.sigmoid(-offset - point)
        point = torch.minimum(torch.maximum(point - error / derivative, low), high)
    return point


def tb_invert_fraction(left_frac: Tensor, right_frac: Tensor, lo: Tensor, hi: Tensor,
                       scale_lo, scale_hi, a_lo, a_hi) -> tuple[Tensor, Tensor]:
    span = hi - lo
    log_span = span.log()
    first = _tb_map_log(log_span, scale_lo, a_lo)
    log_right = torch.where(left_frac <= right_frac, torch.log1p(-left_frac), right_frac.log())
    log_rem = _tb_invert_ratio(log_right, first, scale_hi, a_hi)
    log_first = torch.where(log_rem < _LOG_HALF, torch.log1p(-log_rem.exp()), torch.log(-torch.expm1(log_rem)))
    log_x = _tb_invert_ratio(log_first, log_span, scale_lo, a_lo)
    return span * log_x.exp(), span * (-torch.expm1(log_x))


def tb_single_leaf(head: C2FHead, lo: Tensor, width_log: Tensor) -> tuple[Tensor, Tensor]:
    j, _ = head.leaf_of(torch.asinh(lo / head.s))
    j = torch.where(c2f91_edge_relative(head, head.edge(j), lo) > 0, j - 1, j).clamp(0, head.N - 1)
    j = torch.where(c2f91_edge_relative(head, head.edge(j + 1), lo) <= 0, j + 1, j).clamp(0, head.N - 1)
    d0 = c2f91_edge_relative(head, head.edge(j), lo)
    d1 = c2f91_edge_relative(head, head.edge(j + 1), lo)
    span_log = width_log - torch.log(_c2f_hypot(lo, head.s))
    return j, (d0 <= 0) & (d1 > 0) & (d1.log() >= span_log)


def tb_draw_single_leaf(head: C2FHead, lo: Tensor, width_log: Tensor, generator) -> tuple[Tensor, Tensor, Tensor]:
    leaf, valid = tb_single_leaf(head, lo, width_log)
    digit = torch.arange(head.K, device=lo.device)
    for level in range(head.D):
        scale = head.K ** (head.D - 1 - level)
        selected = ((leaf // scale) % head.K)[:, None]
        torch.multinomial((digit[None] == selected).double(), 1, generator=generator)
    uniform = open_uniform(lo.shape, lo.device, generator)
    return uniform, 1 - uniform, valid
