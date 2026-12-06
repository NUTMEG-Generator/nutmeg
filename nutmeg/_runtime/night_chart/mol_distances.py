"""Sample the existing K91 truncated logistic law with both endpoint distances."""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

import tmol91


class Draw(NamedTuple):
    value: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor


def one_sided(alpha, beta, width, log_u, log_uc):
    """Positive standardized distance from the lower end at probability u."""
    log_gap = torch.log(-torch.expm1(-width))
    log_f_increment = log_u + log_gap + torch.where(
        beta >= 0, -alpha - F.softplus(-beta), width - F.softplus(beta)
    )
    log_s_decrement = log_u + log_gap + F.logsigmoid(beta)
    # The second expression retains endpoint mass when subtraction rounds to zero.
    log_tail_ratio = torch.where(
        alpha >= 0, -width + F.softplus(-alpha) - F.softplus(-beta),
        F.softplus(alpha) - F.softplus(beta),
    )
    log_s_ratio = torch.where(
        log_s_decrement < -0.6931471805599453,
        torch.log1p(-log_s_decrement.exp()),
        torch.logaddexp(log_uc, log_u + log_tail_ratio),
    )
    return F.softplus(log_f_increment) - log_s_ratio


def component_distances(alpha, beta, standardized_width, physical_width, scale, u):
    log_u, log_uc = u.log(), torch.log1p(-u)
    left = scale * one_sided(alpha, beta, standardized_width, log_u, log_uc)
    right = scale * one_sided(-beta, -alpha, standardized_width, log_uc, log_u)
    near_left = left <= right
    # The complementary large distance never needs cancellation of near equals.
    return Draw(
        near_left,
        torch.where(near_left, left, physical_width - right),
        torch.where(near_left, physical_width - left, right),
    )


@torch.no_grad()
def sample(params, lo, hi, generator=None):
    """Draw the normal component and uniform stream, retaining exact local offsets.

    The rounded coordinate is suitable for neural conditioning. Physical
    inverses consume left/right directly, and must not recover them by
    subtracting that coordinate from a rounded endpoint.
    """
    logits, loc, logs, lo, hi, alpha, beta, width, mass = tmol91._window(params, lo, hi)
    weights = torch.softmax(logits + mass, -1)
    k = torch.multinomial(weights.reshape(-1, weights.shape[-1]), 1, generator=generator)
    k = k.reshape(*weights.shape[:-1], 1)
    alpha, beta, width, scale = (
        torch.broadcast_to(x, weights.shape).gather(-1, k).squeeze(-1)
        for x in (alpha, beta, width, logs.exp())
    )
    lo, hi = (torch.broadcast_to(x[..., 0], alpha.shape) for x in (lo, hi))
    u = tmol91._open_uniform(alpha.shape, loc.device, generator)
    near_left, left, right = component_distances(alpha, beta, width, hi - lo, scale, u)
    value = torch.where(near_left, lo + left, hi - right)
    return Draw(value, left, right)
