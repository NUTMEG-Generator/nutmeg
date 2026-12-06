"""Test 30: conditional circular rational-quadratic spline flow for an azimuth (Rezende et al. 2020, 'Normalizing flows on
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


def spline_params(raw, K):
    """raw [..., 3K] -> widths [..., K], heights [..., K], derivatives [..., K+1] (periodic: d_K = d_0), float64."""
    raw = raw.double()
    w, h, d = raw[..., :K], raw[..., K:2 * K], raw[..., 2 * K:3 * K]
    w = MIN_W + (1 - MIN_W * K) * torch.softmax(w, -1)
    h = MIN_H + (1 - MIN_H * K) * torch.softmax(h, -1)
    d = MIN_D + F.softplus(d + math.log(math.expm1(1 - MIN_D)))       # raw 0 -> derivative 1
    d = torch.cat((d, d[..., :1]), -1)
    return w * TWO_PI, h * TWO_PI, d


def rq_spline(x, w, h, d, inverse=False):
    """Monotone RQ spline on [0, 2 pi] (Durkan et al. 2019 eqs.). x [N] in [0, 2 pi); w, h [N, K], d [N, K+1].
    Returns (y, log|dy/dx|) for the forward map, or (x, log|dx/dy|) when inverse."""
    cw = torch.cat((torch.zeros_like(w[:, :1]), torch.cumsum(w, -1)), -1)
    ch = torch.cat((torch.zeros_like(h[:, :1]), torch.cumsum(h, -1)), -1)
    cw[:, -1] = TWO_PI; ch[:, -1] = TWO_PI
    knots = ch if inverse else cw
    k = (torch.searchsorted(knots[:, 1:-1].contiguous(), x[:, None].contiguous(), right=True)[:, 0]).clamp(0, w.shape[1] - 1)
    g = lambda t: t.gather(-1, k[:, None])[:, 0]
    xk, yk, wk, hk, dk, dk1 = g(cw), g(ch), g(w), g(h), g(d), g(d[:, 1:])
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


def unpack(raw, K, L):
    """raw [N, n_params] -> list of (w, h, d) per layer and the free rotations s_1..s_{L-1} (angles)."""
    layers, o = [], 0
    for _ in range(L):
        layers.append(spline_params(raw[:, o:o + 3 * K], K)); o += 3 * K
    shifts = []
    for _ in range(L - 1):
        shifts.append(torch.atan2(raw[:, o + 1].double(), raw[:, o].double() + 1.0)); o += 2   # raw 0 -> rotation 0
    return layers, shifts


def log_prob(phi, raw, alpha, K, L):
    """log density of phi [N] (any real angle) under the flow with conditioner output raw [N, n_params] and reference
    angle alpha [N]."""
    layers, shifts = unpack(raw, K, L)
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


def sample(raw, alpha, K, L, generator=None):
    layers, shifts = unpack(raw, K, L)
    rots = shifts + [alpha.double()]
    x = torch.rand(raw.shape[0], dtype=torch.float64, device=raw.device, generator=generator) * TWO_PI
    for l in range(L):
        w, h, d = layers[l]
        x, _ = rq_spline(x, w, h, d)
        x = wrap(x + rots[l])
    return torch.remainder(x + math.pi, TWO_PI) - math.pi
