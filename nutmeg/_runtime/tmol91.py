"""Float64 mixtures of logistics conditioned on a finite interval."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _parameters(params):
    logits, loc, log_scale = params if isinstance(params, (tuple, list)) else params.chunk(3, dim=-1)
    return logits.double(), loc.double(), log_scale.double().clamp(-7, 3)


def _window(params, lo, hi):
    logits, loc, log_scale = _parameters(params)
    lo, hi = (torch.as_tensor(x, dtype=torch.float64, device=loc.device)[..., None] for x in (lo, hi))
    scale = log_scale.exp()
    alpha, beta = (lo - loc) / scale, (hi - loc) / scale
    # Form the standardized width before subtracting the component location.
    width = (hi - lo) / scale
    log_interval = torch.log(-torch.expm1(-width))
    log_mass = F.logsigmoid(beta) + F.logsigmoid(-alpha) + log_interval
    return logits, loc, log_scale, lo, hi, alpha, beta, width, log_mass


def log_z(params, lo, hi):
    """Log of the (unconditioned) mixture mass inside [lo, hi]."""
    logits, *_, log_mass = _window(params, lo, hi)
    return torch.logsumexp(torch.log_softmax(logits, -1) + log_mass, -1)


def log_prob(x, params, lo, hi):
    """Log density with respect to the coordinate used for x, lo, and hi."""
    logits, loc, log_scale, lo, hi, _, _, _, log_mass = _window(params, lo, hi)
    x = torch.as_tensor(x, dtype=torch.float64, device=loc.device)[..., None]
    y = (x - loc) / log_scale.exp()
    lw = torch.log_softmax(logits, -1)
    component = F.logsigmoid(y) + F.logsigmoid(-y) - log_scale
    density = torch.logsumexp(lw + component, -1) - torch.logsumexp(lw + log_mass, -1)
    inside = ((x >= lo) & (x <= hi) & (hi > lo)).squeeze(-1)
    return torch.where(inside, density, -torch.inf)


def _open_uniform(shape, device, generator):
    # rand can return zero. Reflect that one discrete outcome into the first
    # half-bin; all other outcomes retain their original value.
    u = torch.rand(shape, dtype=torch.float64, device=device, generator=generator)
    return torch.where(u == 0, torch.finfo(u.dtype).eps / 4, u)


@torch.no_grad()
def sample(params, lo, hi, generator=None):
    """Draw after reweighting each component by its mass in the interval."""
    logits, loc, log_scale, lo, hi, alpha, beta, width, log_mass = _window(params, lo, hi)
    conditional = torch.softmax(logits + log_mass, -1)
    k = torch.multinomial(conditional.reshape(-1, conditional.shape[-1]), 1, generator=generator)
    k = k.reshape(*conditional.shape[:-1], 1)
    alpha, beta, width, loc, scale = (
        torch.broadcast_to(t, conditional.shape).gather(-1, k).squeeze(-1)
        for t in (alpha, beta, width, loc, log_scale.exp())
    )
    lo, hi = (torch.broadcast_to(t[..., 0], alpha.shape) for t in (lo, hi))
    u = _open_uniform(alpha.shape, loc.device, generator)
    log_u, log_one_minus_u = u.log(), torch.log1p(-u)
    log_f = torch.logaddexp(log_one_minus_u + F.logsigmoid(alpha), log_u + F.logsigmoid(beta))
    log_s = torch.logaddexp(log_one_minus_u + F.logsigmoid(-alpha), log_u + F.logsigmoid(-beta))

    # Anchor same-tail draws at the endpoint nearer the mode. For narrow
    # intervals use the same displacement formula even across the mode.
    reflect = beta <= 0
    a, b = torch.where(reflect, -beta, alpha), torch.where(reflect, -alpha, beta)
    v = torch.where(reflect, 1 - u, u)
    log_gap = torch.log(-torch.expm1(-width))
    log_f_increment = v.log() + log_gap + torch.where(
        b >= 0, -a - F.softplus(-b), width - F.softplus(b)
    )
    s_decrement = v * (-torch.expm1(-width)) * torch.sigmoid(b)
    # For a decrement approaching one, evaluate the remaining survival
    # probability as a sum of the endpoint probabilities.
    log_s_ratio = torch.where(
        s_decrement < 0.5,
        torch.log1p(-s_decrement),
        torch.logaddexp(torch.log1p(-v), v.log() + F.logsigmoid(-b) - F.logsigmoid(-a)),
    )
    displacement = scale * (F.softplus(log_f_increment) - log_s_ratio)
    anchored = torch.where(reflect, hi - displacement, lo + displacement)
    x = torch.where((alpha >= 0) | reflect | (width < 0.5), anchored, loc + scale * (log_f - log_s))

    # Physical inverses require interior samples where representable.
    first, last = torch.nextafter(lo, hi), torch.nextafter(hi, lo)
    x = torch.minimum(torch.maximum(x, lo), hi)
    return torch.where(first <= last, torch.minimum(torch.maximum(x, first), last), x)
