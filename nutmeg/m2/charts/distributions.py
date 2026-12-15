"""Continuous K91 chart head distributions: truncated MoL, von Mises, and Test-70 RMSInLinear.

Re-exports ``C2FHead`` and endpoint-relative ``c2f91`` / ``tiny_bounded`` helpers from ``.c2f``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..brc import _mlp


# ---------------------------------------------------------------------------
# 1. Truncated Mixture of Logistics (tmol91 + mol_distances)
# ---------------------------------------------------------------------------
class MoLDraw(NamedTuple):
    value: Tensor
    left: Tensor
    right: Tensor


def tmol_parameters(params: Tensor | tuple[Tensor, Tensor, Tensor] | list[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
    logits, loc, log_scale = params if isinstance(params, (tuple, list)) else params.chunk(3, dim=-1)
    return logits.double(), loc.double(), log_scale.double().clamp(-7, 3)


def tmol_window(params, lo, hi):
    logits, loc, log_scale = tmol_parameters(params)
    lo_t, hi_t = (torch.as_tensor(x, dtype=torch.float64, device=loc.device)[..., None] for x in (lo, hi))
    scale = log_scale.exp()
    alpha, beta = (lo_t - loc) / scale, (hi_t - loc) / scale
    width = (hi_t - lo_t) / scale
    log_interval = torch.log(-torch.expm1(-width))
    log_mass = F.logsigmoid(beta) + F.logsigmoid(-alpha) + log_interval
    return logits, loc, log_scale, lo_t, hi_t, alpha, beta, width, log_mass


def tmol_log_z(params, lo, hi) -> Tensor:
    logits, *_, log_mass = tmol_window(params, lo, hi)
    return torch.logsumexp(torch.log_softmax(logits, -1) + log_mass, -1)


def tmol_log_prob(x, params, lo, hi) -> Tensor:
    logits, loc, log_scale, lo_t, hi_t, _, _, _, log_mass = tmol_window(params, lo, hi)
    x_t = torch.as_tensor(x, dtype=torch.float64, device=loc.device)[..., None]
    y = (x_t - loc) / log_scale.exp()
    lw = torch.log_softmax(logits, -1)
    component = F.logsigmoid(y) + F.logsigmoid(-y) - log_scale
    density = torch.logsumexp(lw + component, -1) - torch.logsumexp(lw + log_mass, -1)
    inside = ((x_t >= lo_t) & (x_t <= hi_t) & (hi_t > lo_t)).squeeze(-1)
    return torch.where(inside, density, -torch.inf)


def open_uniform(shape, device, generator=None) -> Tensor:
    u = torch.rand(shape, dtype=torch.float64, device=device, generator=generator)
    return torch.where(u == 0, torch.finfo(u.dtype).eps / 4, u)


@torch.no_grad()
def tmol_sample(params, lo, hi, generator=None) -> Tensor:
    logits, loc, log_scale, lo_t, hi_t, alpha, beta, width, log_mass = tmol_window(params, lo, hi)
    conditional = torch.softmax(logits + log_mass, -1)
    k = torch.multinomial(conditional.reshape(-1, conditional.shape[-1]), 1, generator=generator)
    k = k.reshape(*conditional.shape[:-1], 1)
    alpha, beta, width, loc, scale = (
        torch.broadcast_to(t, conditional.shape).gather(-1, k).squeeze(-1)
        for t in (alpha, beta, width, loc, log_scale.exp())
    )
    lo_b, hi_b = (torch.broadcast_to(t[..., 0], alpha.shape) for t in (lo_t, hi_t))
    u = open_uniform(alpha.shape, loc.device, generator)
    log_u, log_one_minus_u = u.log(), torch.log1p(-u)
    log_f = torch.logaddexp(log_one_minus_u + F.logsigmoid(alpha), log_u + F.logsigmoid(beta))
    log_s = torch.logaddexp(log_one_minus_u + F.logsigmoid(-alpha), log_u + F.logsigmoid(-beta))
    reflect = beta <= 0
    a, b = torch.where(reflect, -beta, alpha), torch.where(reflect, -alpha, beta)
    v = torch.where(reflect, 1 - u, u)
    log_gap = torch.log(-torch.expm1(-width))
    log_f_increment = v.log() + log_gap + torch.where(b >= 0, -a - F.softplus(-b), width - F.softplus(b))
    s_decrement = v * (-torch.expm1(-width)) * torch.sigmoid(b)
    log_s_ratio = torch.where(
        s_decrement < 0.5,
        torch.log1p(-s_decrement),
        torch.logaddexp(torch.log1p(-v), v.log() + F.logsigmoid(-b) - F.logsigmoid(-a)),
    )
    displacement = scale * (F.softplus(log_f_increment) - log_s_ratio)
    anchored = torch.where(reflect, hi_b - displacement, lo_b + displacement)
    x = torch.where((alpha >= 0) | reflect | (width < 0.5), anchored, loc + scale * (log_f - log_s))
    first, last = torch.nextafter(lo_b, hi_b), torch.nextafter(hi_b, lo_b)
    x = torch.minimum(torch.maximum(x, lo_b), hi_b)
    return torch.where(first <= last, torch.minimum(torch.maximum(x, first), last), x)


def _mol_one_sided(alpha: Tensor, beta: Tensor, width: Tensor, log_u: Tensor, log_uc: Tensor) -> Tensor:
    log_gap = torch.log(-torch.expm1(-width))
    log_f_increment = log_u + log_gap + torch.where(
        beta >= 0, -alpha - F.softplus(-beta), width - F.softplus(beta)
    )
    log_s_decrement = log_u + log_gap + F.logsigmoid(beta)
    log_tail_ratio = torch.where(
        alpha >= 0, -width + F.softplus(-alpha) - F.softplus(-beta), F.softplus(alpha) - F.softplus(beta)
    )
    log_s_ratio = torch.where(
        log_s_decrement < -0.6931471805599453,
        torch.log1p(-log_s_decrement.exp()),
        torch.logaddexp(log_uc, log_u + log_tail_ratio),
    )
    return F.softplus(log_f_increment) - log_s_ratio


@torch.no_grad()
def tmol_sample_distances(params, lo, hi, generator=None) -> MoLDraw:
    """Draw from truncated MoL while retaining exact left/right endpoint offsets (precision91)."""
    logits, loc, logs, lo_t, hi_t, alpha, beta, width, mass = tmol_window(params, lo, hi)
    weights = torch.softmax(logits + mass, -1)
    k = torch.multinomial(weights.reshape(-1, weights.shape[-1]), 1, generator=generator)
    k = k.reshape(*weights.shape[:-1], 1)
    alpha, beta, width, scale = (
        torch.broadcast_to(x, weights.shape).gather(-1, k).squeeze(-1)
        for x in (alpha, beta, width, logs.exp())
    )
    lo_b, hi_b = (torch.broadcast_to(x[..., 0], alpha.shape) for x in (lo_t, hi_t))
    u = open_uniform(alpha.shape, loc.device, generator)
    log_u, log_uc = u.log(), torch.log1p(-u)
    left = scale * _mol_one_sided(alpha, beta, width, log_u, log_uc)
    right = scale * _mol_one_sided(-beta, -alpha, width, log_uc, log_u)
    near_left = left <= right
    phys_w = hi_b - lo_b
    d_left = torch.where(near_left, left, phys_w - right)
    d_right = torch.where(near_left, phys_w - left, right)
    value = torch.where(near_left, lo_b + d_left, hi_b - d_right)
    return MoLDraw(value, d_left, d_right)


# ---------------------------------------------------------------------------
# 2. Cartesian von Mises Mixtures (vm91 with native strided sync option)
# ---------------------------------------------------------------------------
_DEFAULT_VM_SYNC_STRIDE: int | None = None


def set_vm_sync_stride(stride: int | None) -> None:
    """Configure optional rejection-loop device sync stride (None = 1 on CPU, 8 on CUDA)."""
    global _DEFAULT_VM_SYNC_STRIDE
    _DEFAULT_VM_SYNC_STRIDE = None if stride is None else max(1, int(stride))


class LogI0(torch.autograd.Function):
    """``log I0(sqrt(q))`` with a finite derivative at ``q = 0``."""

    @staticmethod
    def forward(ctx, q: Tensor) -> Tensor:
        small = q < 1e-6
        t = torch.where(small, q, 0.0)
        k = torch.where(small, 1.0, q).sqrt()
        i0e = torch.special.i0e(k)
        series = t * (1 / 4 + t * (-1 / 64 + t * (1 / 576 - 11 * t / 49152)))
        derivative = 1 / 4 + t * (-1 / 32 + t * (1 / 192 - 11 * t / 12288))
        ctx.save_for_backward(torch.where(small, derivative, torch.special.i1e(k) / (2 * k * i0e)))
        return torch.where(small, series, i0e.log() + k)

    @staticmethod
    def backward(ctx, grad: Tensor) -> Tensor:
        (slope,) = ctx.saved_tensors
        return grad * slope


def _vm_cap(vx: Tensor, vy: Tensor) -> tuple[Tensor, Tensor]:
    vx, vy = vx.double(), vy.double()
    denom = torch.sqrt(1 + (vx / 3000).square() + (vy / 3000).square())
    return vx / denom, vy / denom


def equivariant_vm91(raw: Tensor, e1: Tensor, e2: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    logits, _, a, b, c, d, ex, ey = raw.double().unbind(-1)
    x1, y1 = e1.double().unsqueeze(-2).unbind(-1)
    x2, y2 = torch.zeros_like(x1), torch.zeros_like(y1)
    if e2 is not None:
        x2, y2 = e2.double().unsqueeze(-2).unbind(-1)
    vx, vy = _vm_cap(a * x1 - b * y1 + c * x2 - d * y2 + ex, a * y1 + b * x1 + c * y2 + d * x2 + ey)
    return logits, vx, vy


def free_vm91(raw: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    logits, _, x, y = raw.double().unbind(-1)
    vx, vy = _vm_cap(x, y)
    return logits, vx, vy


def log_vm_mix91(phi: Tensor, logits: Tensor, vx: Tensor, vy: Tensor) -> Tensor:
    angle = phi.double()[..., None]
    vx, vy = vx.double(), vy.double()
    q = vx.square() + vy.square()
    lp = vx * angle.cos() + vy * angle.sin() - math.log(2 * math.pi) - LogI0.apply(q)
    return torch.logsumexp(torch.log_softmax(logits.double(), -1) + lp, -1)


@torch.no_grad()
def vm_sample91(mu: Tensor, kappa: Tensor, generator=None, *, sync_stride: int | None = None) -> tuple[Tensor, Tensor]:
    """Best-Fisher von Mises sampler with configurable host-sync stride."""
    mu, kappa = torch.broadcast_tensors(mu.double(), kappa.double())
    stride = sync_stride if sync_stride is not None else _DEFAULT_VM_SYNC_STRIDE
    if stride is None:
        stride = 8 if mu.is_cuda else 1
    stride = max(1, int(stride))
    if stride > 1 and mu.numel() == 0:
        return torch.empty_like(mu), torch.zeros(mu.shape, dtype=torch.bool, device=mu.device)

    def uniform() -> Tensor:
        return torch.rand(mu.shape, device=mu.device, dtype=torch.float64, generator=generator)

    todo = kappa >= 1e-8
    out = (2 * uniform() - 1) * math.pi
    k = torch.where(todo, kappa, 1.0)
    tau = 1 + (1 + 4 * k.square()).sqrt()
    rho = 2 * k / (tau + (2 * tau).sqrt())
    inv_rr = 2 * rho / (1 + rho.square())
    if stride <= 1:
        for _ in range(200):
            if not bool(todo.any()):
                break
            u1, u2, u3 = uniform(), uniform(), uniform()
            z = torch.cos(math.pi * u1)
            f = (inv_rr + z) / (1 + inv_rr * z)
            c = k * (1 / inv_rr - f)
            accept = (u2 < c * (2 - c)) | (c.log() - u2.log() + 1 - c >= 0)
            angle = torch.copysign(torch.acos(f.clamp(-1, 1)), u3 - 0.5)
            out = torch.where(todo & accept, angle, out)
            todo = todo & ~accept
    else:
        for it in range(200):
            u1, u2, u3 = uniform(), uniform(), uniform()
            z = torch.cos(math.pi * u1)
            f = (inv_rr + z) / (1 + inv_rr * z)
            c = k * (1 / inv_rr - f)
            accept = (u2 < c * (2 - c)) | (c.log() - u2.log() + 1 - c >= 0)
            angle = torch.copysign(torch.acos(f.clamp(-1, 1)), u3 - 0.5)
            out = torch.where(todo & accept, angle, out)
            todo = todo & ~accept
            if (it + 1) % stride == 0 and not bool(todo.any()):
                break
    angle = torch.remainder(out + mu + math.pi, 2 * math.pi) - math.pi
    return torch.where(todo, torch.nan, angle), todo


@torch.no_grad()
def vm_mix_sample91(logits: Tensor, vx: Tensor, vy: Tensor, generator=None, *, sync_stride: int | None = None):
    logits, vx, vy = torch.broadcast_tensors(logits.double(), vx.double(), vy.double())
    weights = torch.softmax(logits, -1)
    k = torch.multinomial(weights.reshape(-1, weights.shape[-1]), 1, generator=generator)
    k = k.reshape(*weights.shape[:-1], 1)
    x, y = (v.gather(-1, k).squeeze(-1) for v in (vx, vy))
    return vm_sample91(torch.atan2(y, x), torch.hypot(x, y), generator, sync_stride=sync_stride)


# ---------------------------------------------------------------------------
# 3. Test-70 RMSInLinear & Stabilizers (stab70, constructed cleanly without __class__ =)
# ---------------------------------------------------------------------------
M1_MODULES = ("head_z", "head_c", "xi_head", "phi_flow", "phi_head", "xin59")
MIN_D = 1e-3
C0 = math.log(math.expm1(1 - MIN_D))
P_CAP = 4


def rms(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class RMSInLinear(nn.Linear):
    """``nn.Linear`` whose first ``n_norm70`` input features are RMS-normalized before matmul."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        *,
        n_norm70: int | None = None,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.n_norm70 = int(in_features if n_norm70 is None else n_norm70)

    def forward(self, x: Tensor) -> Tensor:
        n = self.n_norm70
        x_norm = rms(x) if n >= x.shape[-1] else torch.cat((rms(x[..., :n]), x[..., n:]), -1)
        return F.linear(x_norm, self.weight, self.bias)


def make_rms_mlp(inputs: int, hidden: int, outputs: int, *, n_norm70: int | None, layers: int = 2,
                 dropout: float = 0.0) -> nn.Sequential:
    if n_norm70 is None:
        return _mlp(inputs, hidden, outputs, layers=layers, dropout=dropout)
    mods: list[nn.Module] = [RMSInLinear(inputs, hidden, n_norm70=n_norm70), nn.SiLU()]
    if dropout:
        mods.append(nn.Dropout(dropout))
    for _ in range(layers - 1):
        mods += [nn.Linear(hidden, hidden), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout else [])
    mods.append(nn.Linear(hidden, outputs))
    return nn.Sequential(*mods)


def _rms70_context(g_in: Tensor, lin0: nn.Module) -> Tensor | None:
    n_norm = getattr(lin0, "n_norm70", None)
    if n_norm is None:
        return g_in
    ctx = g_in.shape[-1]
    if n_norm > ctx:
        return None
    if n_norm == ctx:
        return rms(g_in)
    return torch.cat((rms(g_in[..., :n_norm]), g_in[..., n_norm:]), -1)


def slope_cap(d: Tensor, dmax: float, p: int = P_CAP) -> Tensor:
    u = (d / dmax).clamp(max=1e60)
    return d * ((1 + dmax**-p) / (1 + u**p)) ** (1.0 / p)


def cap_raw(raw: Tensor, K: int, L: int, dmax: float) -> Tensor:
    r = raw.double()
    idx = torch.cat([torch.arange(l * 3 * K + 2 * K, l * 3 * K + 3 * K, device=r.device) for l in range(L)])
    rd = r.index_select(-1, idx)
    d = slope_cap(MIN_D + F.softplus(rd + C0), dmax)
    y = (d - MIN_D).clamp_min(1e-300)
    rn = y + torch.log(-torch.expm1(-y)) - C0
    return r.index_copy(-1, idx, rn)


def wd_params(mdl: nn.Module, mods: set[str] | tuple[str, ...]):
    emb = {id(m.weight) for m in mdl.modules() if isinstance(m, nn.Embedding)}
    return [
        (n, p)
        for n, p in mdl.named_parameters()
        if n.split(".")[0] in mods and p.dim() >= 2 and id(p) not in emb
    ]


def aux_cos(p: float, aux_lambda: float = 0.3, end: float = 0.3) -> float:
    return aux_lambda * 0.5 * (1 + math.cos(math.pi * p / end)) if p < end else 0.0


from .c2f import (  # noqa: E402, F401
    C2FHead,
    asinh_difference,
    c2f91_edge_relative,
    c2f91_log_prob_xi,
    c2f91_window,
    eps_to_z,
    regular_grid_sample_xi,
    sinh_difference,
    suffix_masses,
    tb_draw_single_leaf,
    tb_invert_fraction,
    tb_log_width,
    tb_requires_log_width,
    tb_single_leaf,
    xi_window_c2f,
    z_to_eps,
)
