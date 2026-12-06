"""K91: conditional circular rational-quadratic spline flow for an azimuth (Rezende et al. 2020, 'Normalizing flows on
tori and spheres'; spline of Durkan et al. 2019). Exactly normalised on the circle.

Base theta ~ U[0, 2 pi). Layer l (l = 1..L): y = (T_l(x) + s_l) mod 2 pi, where T_l is a monotone rational-quadratic
spline of [0, 2 pi] onto itself with K bins whose boundary derivatives are EQUAL (one shared parameter), so T_l is a C1
diffeomorphism of the circle, and s_l a rotation. The last rotation s_L = alpha is the learned reference angle (built
equivariantly from the reference directions by the caller); the others are free conditional angles.
log p(phi) = -log(2 pi) + sum_l log |d T_l^{-1} / dy| evaluated along the inverse pass.
All spline arithmetic in float64."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

TWO_PI = 2 * math.pi
MIN_W = 1e-3
MIN_H = 1e-3
MIN_D = 1e-3


def spline_params(raw, K, *, min_width=MIN_W):
    """raw [..., 3K] -> widths [..., K], heights [..., K], derivatives [..., K+1] (periodic: d_K = d_0), float64."""
    raw = raw.double()
    w, h, d = raw[..., :K], raw[..., K:2 * K], raw[..., 2 * K:3 * K]
    w = min_width + (1 - min_width * K) * torch.softmax(w, -1)
    h = MIN_H + (1 - MIN_H * K) * torch.softmax(h, -1)
    d = MIN_D + F.softplus(d + math.log(math.expm1(1 - MIN_D)))       # raw 0 -> derivative 1
    d = torch.cat((d, d[..., :1]), -1)
    return w * TWO_PI, h * TWO_PI, d


def rq_spline(x, w, h, d, inverse=False):
    """Monotone RQ spline on [0, 2 pi] (Durkan et al. 2019 eqs.). x [...] in [0, 2 pi); w, h [..., K], d [..., K+1].
    Returns (y, log|dy/dx|) for the forward map, or (x, log|dx/dy|) when inverse."""
    cw = torch.cat((torch.zeros_like(w[..., :1]), torch.cumsum(w, -1)), -1)
    ch = torch.cat((torch.zeros_like(h[..., :1]), torch.cumsum(h, -1)), -1)
    cw[..., -1] = TWO_PI; ch[..., -1] = TWO_PI
    knots = ch if inverse else cw
    k = torch.searchsorted(knots[..., 1:-1].contiguous(), x[..., None].contiguous(), right=True)
    k = k.clamp(0, w.shape[-1] - 1)
    xk, yk, wk, hk, dk, dk1 = (
        t.gather(-1, k).squeeze(-1) for t in (cw, ch, w, h, d, d[..., 1:])
    )
    sk = hk / wk
    if not inverse:
        th = ((x - xk) / wk).clamp(0, 1)
        t1 = th * (1 - th)
        den = sk + (dk1 + dk - 2 * sk) * t1
        y = yk + hk * (sk * th * th + dk * t1) / den
        dydx = sk * sk * (dk1 * th * th + 2 * sk * t1 + dk * (1 - th) ** 2) / den ** 2
        return y, torch.log(dydx)
    dy = x - yk
    a = hk * (sk - dk) + dy * (dk1 + dk - 2 * sk)
    b = hk * dk - dy * (dk1 + dk - 2 * sk)
    c = -sk * dy
    disc = (b * b - 4 * a * c).clamp_min(0)
    th = (2 * c / (-b - disc.sqrt())).clamp(0, 1)
    xo = xk + th * wk
    t1 = th * (1 - th)
    den = sk + (dk1 + dk - 2 * sk) * t1
    dydx = sk * sk * (dk1 * th * th + 2 * sk * t1 + dk * (1 - th) ** 2) / den ** 2
    return xo, -torch.log(dydx)


def wrap(x):
    return torch.remainder(x, TWO_PI)


def n_params(K, L):
    return L * 3 * K + 2 * (L - 1)


def unpack(raw, K, L, *, shift_rule="atan2", min_width=MIN_W):
    """Unpack spline layers and the rotations between them."""
    if shift_rule not in {"atan2", "stag"}:
        raise ValueError(f"Unknown rotation rule: {shift_rule!r}")
    layers = [spline_params(block, K, min_width=min_width)
              for block in raw[..., :L * 3 * K].split(3 * K, dim=-1)]
    rotation = raw[..., L * 3 * K:].double()
    if shift_rule == "stag":
        shifts = math.pi + (math.pi - math.pi / 4) * rotation[..., ::2].tanh()
    else:
        shifts = torch.atan2(rotation[..., 1::2], rotation[..., ::2] + 1)
    return layers, list(shifts.unbind(-1))


def log_prob(phi, raw, alpha, K, L, *, shift_rule="atan2", min_width=MIN_W):
    """Log density for angles and conditioner outputs with matching batch dimensions."""
    layers, shifts = unpack(raw, K, L, shift_rule=shift_rule, min_width=min_width)
    rots = shifts + [alpha.double()]
    y = wrap(phi.double() - rots[-1])
    lp = torch.full_like(y, -math.log(TWO_PI))
    for l in range(L - 1, -1, -1):
        w, h, d = layers[l]
        x, ld = rq_spline(y, w, h, d, inverse=True)
        lp = lp + ld
        if l > 0:
            y = wrap(x - rots[l - 1])
        else:
            y = x
    return lp


def sample(raw, alpha, K, L, generator=None, *, shift_rule="atan2", min_width=MIN_W):
    layers, shifts = unpack(raw, K, L, shift_rule=shift_rule, min_width=min_width)
    rots = shifts + [alpha.double()]
    x = torch.rand(raw.shape[:-1], dtype=torch.float64, device=raw.device, generator=generator) * TWO_PI
    for l in range(L):
        w, h, d = layers[l]
        x, _ = rq_spline(x, w, h, d)
        x = wrap(x + rots[l])
    return torch.remainder(x + math.pi, TWO_PI) - math.pi
