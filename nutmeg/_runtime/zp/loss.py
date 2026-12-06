"""UQ front E: per-row s-loss mask and the capped weighted mean (new file; stock loss unchanged when not used).

Stock G4: loss = sum_i [nll_K,i + nll_list,i + s_loss * nll_s,i] / B over admitted rows (nll_s on for the whole model).
Here:     loss = sum_i w_i [nll_K,i + nll_list,i + m_i * nll_s,i] / sum_i w_i
  m_i = per-row s-loss mode: 1 (flux-sampled unit-weight bank, or flat-E bank weighted by sigma(E)), 0 (fixed-energy grid,
        experiment-flux file: the energy is the experiment's choice, p(s | z') is not learned for that world);
  w_i = min(raw weight / world mean, CAP); 1 for unit-weight worlds.
With every w_i = 1 and m_i = 1 the value equals the stock mean (tested bitwise in tests/test_identity.py).

Weights that depend only on E (flat-E banks weighted by sigma(E)) are a statement about the s marginal only: they enter the
s term (w_s) and leave the conditional terms unit-weighted, which is exact for p(list, momenta | s, z').
"""
from __future__ import annotations

import torch

CAP = 10.0


def capped(raw, world, n_worlds, cap=CAP):
    """raw [B] >= 0, world [B] -> raw / (batch mean of its world), clamped to cap. Returns (w, ess per world [n_worlds])."""
    raw = raw.double()
    ones = torch.ones_like(raw)
    s = torch.zeros(n_worlds, dtype=raw.dtype, device=raw.device).index_add_(0, world, raw)
    n = torch.zeros(n_worlds, dtype=raw.dtype, device=raw.device).index_add_(0, world, ones)
    mean = s / n.clamp_min(1)
    w = (raw / mean[world].clamp_min(1e-300)).clamp_max(cap)
    s2 = torch.zeros(n_worlds, dtype=raw.dtype, device=raw.device).index_add_(0, world, w * w)
    s1 = torch.zeros(n_worlds, dtype=raw.dtype, device=raw.device).index_add_(0, world, w)
    ess = s1 * s1 / s2.clamp_min(1e-300)
    return w, ess


def combine(nll_k, nll_list, nll_s, s_mode, w_cond, w_s, ok):
    """Per-row total (float64) and the weighted mean over admitted rows ok."""
    tot = nll_k.double() + nll_list.double() + torch.where(s_mode.bool(), nll_s.double(), torch.zeros_like(nll_s.double()))
    tz = torch.where(ok, w_cond.double() * (nll_k.double() + nll_list.double())
                     + torch.where(s_mode.bool(), w_s.double() * nll_s.double(), torch.zeros_like(tot)), torch.zeros_like(tot))
    den = torch.where(ok, w_cond.double(), torch.zeros_like(tot)).sum()
    return tot, tz.sum() / den.clamp_min(1e-300)
