"""Truncated logistic mixtures with near-point-mass atoms (Test 24, 2026-10-26). Reusable API (Test 25).

A density on a scalar x restricted to a window [lo, hi] (lo/hi may be +-inf) built from logistic components
k_a(x) = sigma'((x - mu_a)/s_a) / s_a. A component with tiny s_a is an "atom" (near point mass at mu_a); the same code
gives broad MoL components for larger s_a. Everything is batched over arbitrary leading dims; the LAST dim indexes
components. float64 recommended for atoms (s ~ 1e-4 relative to x ~ 1).

  log_k, log_Z = component_terms(x, mu, s, lo, hi)       per-component log kernel at x and log mass inside [lo, hi]
  log_p = mixture_log_prob(x, logw, mu, s, lo, hi)        exact normalized truncated mixture: logsumexp(logw + log_k)
                                                          - logsumexp(logw + log_Z)   (weights need not be normalized)
  x = mixture_sample(logw, mu, s, lo, hi, generator)      exact draw (component ~ w Z, then truncated inverse CDF)
  x = truncated_logistic_sample(mu, s, lo, hi, generator) one component per element
  s = width_schedule(step, total, s_start, s_end, frac)   geometric anneal s_start -> s_end over frac*total, then fixed

Composition (as in Test 24): when the mixture is one channel among others of a larger exact density, use the
unnormalized pieces: numerator log(w_a) + log_k_a(x) [+ log Jacobian of x(y)], normalizer log(w_a) + log_Z_a; channels
then compete through their total in-window masses and the joint density stays exactly normalized.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def logistic_log_kernel(x: Tensor, mu: Tensor, s: Tensor) -> Tensor:
    z = ((x - mu) / s).abs()
    return -z - 2 * F.softplus(-z) - torch.log(s)


def log_sigmoid_diff(a: Tensor, b: Tensor) -> Tensor:
    """log(sigmoid(a) - sigmoid(b)) for a >= b, stable in both tails (-inf when a == b)."""
    flip = (a + b) > 0
    A = torch.where(flip, -b, a)
    Bv = torch.where(flip, -a, b)
    la, lb = F.logsigmoid(A), F.logsigmoid(Bv)
    d = (lb - la).clamp_max(0)
    return la + torch.log(-torch.expm1(d).clamp_max(-1e-300))


def component_terms(x: Tensor | None, mu: Tensor, s: Tensor, lo: Tensor | None = None, hi: Tensor | None = None):
    """x, lo, hi broadcast against mu[..., A] after unsqueeze(-1). Returns (log_k or None, log_Z)."""
    if lo is None:
        lo = torch.full_like(mu[..., 0], -math.inf)
    if hi is None:
        hi = torch.full_like(mu[..., 0], math.inf)
    a = (lo[..., None] - mu) / s
    b = (hi[..., None] - mu) / s
    log_Z = log_sigmoid_diff(b, a)
    log_k = None if x is None else logistic_log_kernel(x[..., None], mu, s)
    return log_k, log_Z


def mixture_log_prob(x, logw, mu, s, lo=None, hi=None):
    log_k, log_Z = component_terms(x, mu, s, lo, hi)
    return torch.logsumexp(logw + log_k, -1) - torch.logsumexp(logw + log_Z, -1)


def truncated_logistic_sample(mu, s, lo, hi, generator=None):
    a = (lo - mu) / s
    b = (hi - mu) / s
    flip = (a + b) > 0                     # sample the mirrored problem on the lower tail side (precision)
    A = torch.where(flip, -b, a)
    Bv = torch.where(flip, -a, b)
    r = torch.rand(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
    sa, sb = torch.sigmoid(A), torch.sigmoid(Bv)
    u = (sa + r * (sb - sa)).clamp(torch.finfo(mu.dtype).tiny, 1 - torch.finfo(mu.dtype).eps)
    y = torch.log(u) - torch.log1p(-u)
    y = torch.minimum(torch.maximum(y, A), Bv)
    return mu + s * torch.where(flip, -y, y)


def mixture_sample(logw, mu, s, lo=None, hi=None, generator=None):
    if lo is None:
        lo = torch.full_like(mu[..., 0], -math.inf)
    if hi is None:
        hi = torch.full_like(mu[..., 0], math.inf)
    _, log_Z = component_terms(None, mu, s, lo, hi)
    pr = torch.softmax(logw + log_Z, -1)
    idx = torch.multinomial(pr.reshape(-1, pr.shape[-1]), 1, generator=generator).reshape(pr.shape[:-1])
    pick = lambda t: torch.gather(t.expand_as(mu), -1, idx[..., None])[..., 0]
    return truncated_logistic_sample(pick(mu), pick(s), lo, hi, generator)


def width_schedule(step: int, total: int, s_start: float, s_end: float, frac: float = 0.6) -> float:
    f = min(1.0, step / max(1.0, frac * total))
    return math.exp(math.log(s_start) + f * (math.log(s_end) - math.log(s_start)))
