"""Cartesian von Mises mixtures for the K91 angular conditionals."""
from __future__ import annotations

import math

import torch


class LogI0(torch.autograd.Function):
    """log I0(sqrt(q)) with a finite derivative at q = 0."""

    @staticmethod
    def forward(ctx, q):
        small = q < 1e-6
        t = torch.where(small, q, 0.0)
        k = torch.where(small, 1.0, q).sqrt()
        i0e = torch.special.i0e(k)
        series = t * (1 / 4 + t * (-1 / 64 + t * (1 / 576 - 11 * t / 49152)))
        derivative = 1 / 4 + t * (-1 / 32 + t * (1 / 192 - 11 * t / 12288))
        ctx.save_for_backward(torch.where(small, derivative, torch.special.i1e(k) / (2 * k * i0e)))
        return torch.where(small, series, i0e.log() + k)

    @staticmethod
    def backward(ctx, grad):
        (slope,) = ctx.saved_tensors
        return grad * slope


def _cap(vx, vy):
    vx, vy = vx.double(), vy.double()
    denom = torch.sqrt(1 + (vx / 3000).square() + (vy / 3000).square())
    return vx / denom, vy / denom


def equivariant_vm91(raw, e1, e2=None):
    """Build the capped component vectors from complex-linear reference coefficients."""
    logits, _, a, b, c, d, ex, ey = raw.double().unbind(-1)
    x1, y1 = e1.double().unsqueeze(-2).unbind(-1)
    x2, y2 = torch.zeros_like(x1), torch.zeros_like(y1)
    if e2 is not None:
        x2, y2 = e2.double().unsqueeze(-2).unbind(-1)
    vx, vy = _cap(a * x1 - b * y1 + c * x2 - d * y2 + ex,
                  a * y1 + b * x1 + c * y2 + d * x2 + ey)
    return logits, vx, vy


def free_vm91(raw):
    """Build capped vectors for the unconstrained head, leaving kraw unused."""
    logits, _, x, y = raw.double().unbind(-1)
    return logits, *_cap(x, y)


def log_vm_mix91(phi, logits, vx, vy):
    """Score angles given capped Cartesian vectors."""
    angle = phi.double()[..., None]
    vx, vy = vx.double(), vy.double()
    q = vx.square() + vy.square()
    lp = vx * angle.cos() + vy * angle.sin() - math.log(2 * math.pi) - LogI0.apply(q)
    return torch.logsumexp(torch.log_softmax(logits.double(), -1) + lp, -1)


@torch.no_grad()
def vm_sample91(mu, kappa, generator=None):
    """Best–Fisher sampler with a stable small-concentration parameter."""
    mu, kappa = torch.broadcast_tensors(mu.double(), kappa.double())

    def uniform():
        return torch.rand(mu.shape, device=mu.device, dtype=torch.float64, generator=generator)

    todo = kappa >= 1e-8
    out = (2 * uniform() - 1) * math.pi
    k = torch.where(todo, kappa, 1.0)
    tau = 1 + (1 + 4 * k.square()).sqrt()
    rho = 2 * k / (tau + (2 * tau).sqrt())
    inv_rr = 2 * rho / (1 + rho.square())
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
    angle = torch.remainder(out + mu + math.pi, 2 * math.pi) - math.pi
    return torch.where(todo, torch.nan, angle), todo


@torch.no_grad()
def vm_mix_sample91(logits, vx, vy, generator=None):
    """Draw an angle and return its rejection-exhausted flag."""
    logits, vx, vy = torch.broadcast_tensors(logits.double(), vx.double(), vy.double())
    weights = torch.softmax(logits, -1)
    k = torch.multinomial(weights.reshape(-1, weights.shape[-1]), 1, generator=generator)
    k = k.reshape(*weights.shape[:-1], 1)
    x, y = (v.gather(-1, k).squeeze(-1) for v in (vx, vy))
    return vm_sample91(torch.atan2(y, x), torch.hypot(x, y), generator)
