"""Test 33' per-particle beam invariants (ARCH_REVIEW_33.md section 3.5 + RO32.md readout C), shared by teacher forcing and
the ancestral sampler so both see bitwise the same function of the realised prefix.

For every emitted particle l (every independent slot, computed identically for every particle and every event; species
enter the model only through its learned tokens):
  Q2_l  = -(k - p_l)^2
  W_l   = sgn(w) sqrt|w|,  w = (k + p_N - p_l)^2
  NPE_l = min_{i<l} [m(p_i + p_l) - m_i - m_l]          (nearest-pair excess with an EARLIER particle; none for l = 0)
and, per split j (the Test 33 cumulative prefix invariants):
  Q2c_j = -(k - sum_{l<j} p_l)^2,   Wc_j = sgn sqrt|(k + p_N - sum_{l<j} p_l)^2|.
k is the beam and p_N a free nucleon at rest in the lab. Both are fixed by the chart context alone: in the CM chart frame
the beam is k = kmag (1, 0, 0, 1) and the target system P_A = (W - kmag, 0, 0, -kmag) is at rest in the lab, so
p_N = (m_N / M_A) P_A with M_A = sqrt(W^2 - 2 W kmag). (Checked against eval24's lab-frame lepton W in check33.py.)

Encoding: fixed scalings and fixed Fourier frequencies only (no learned anchors, no line or step locations):
  W     -> W / 4 and sin/cos(2 pi f W), f = 0.25 * 2^k cycles/GeV, k = 0..5
  Q2    -> u = asinh(Q2 / 0.01 GeV^2) / asinh(2000), u and sin/cos(pi 2^k u), k = 0..5
  NPE   -> geom29.q_feature (the PRE-T pair-excess grid: asinh(Q / 1 MeV) / U, finiteness flag, 11 octaves)
"""
from __future__ import annotations

import math

import torch

import geom29 as G

MN = 0.9382720813
N_WF = 6
N_QF2 = 6
W_FREQ = 0.25 * 2.0 ** torch.arange(N_WF, dtype=torch.float64)      # cycles / GeV
Q2_S = 0.01
Q2_U = math.asinh(2000.0)
D_W = 1 + 2 * N_WF
D_Q = 1 + 2 * N_QF2
D_NPE = 2 + 2 * G.N_FREQ_Q
D_PART = D_W + D_Q + D_NPE           # per-particle features
D_CUM = D_W + D_Q                    # per-split cumulative features


def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def beam_target(W, kmag):
    """k and p_N in the CM chart frame (float64), from the chart scalars only."""
    W, kmag = W.double(), kmag.double()
    z = torch.zeros_like(W)
    k = torch.stack((kmag, z, z, kmag), -1)
    MA = (W * W - 2 * W * kmag).clamp_min(1e-300).sqrt()
    pN = (MN / MA)[:, None] * torch.stack((W - kmag, z, z, -kmag), -1)
    return k, pN


def enc_W(Wv):
    f = 2 * math.pi * W_FREQ.to(Wv.device)
    a = Wv[..., None] * f
    return torch.cat(((Wv / 4)[..., None], torch.sin(a), torch.cos(a)), -1)


def enc_Q2(Q2):
    u = torch.asinh(Q2 / Q2_S) / Q2_U
    f = math.pi * 2.0 ** torch.arange(N_QF2, device=Q2.device, dtype=Q2.dtype)
    a = u[..., None] * f
    return torch.cat((u[..., None], torch.sin(a), torch.cos(a)), -1)


def invariants(q, k, pN):
    """Q2 and signed W of a (sum of) momentum q [..., 4] against beam k and nucleon pN (broadcast over q's middle dims)."""
    d = k - q
    Q2 = -mdot(d, d)
    w = mdot(d + pN, d + pN)
    return Q2, w.sign() * w.abs().sqrt()


def particle_features(p, mask, W, kmag, fixed, variable):
    """p [B, M, 4] CM chart momenta (float64), mask [B, M] (independent emitted slots that are realised); fixed / variable:
    the chart's slot masses and variable-mass flags (the pair excess uses the chart mass of a fixed-mass slot, as the PRE-T
    pair features do: sqrt(p^2) is unstable for massless particles; variable-mass slots use their realised mass).
    Returns F [B, M, D_PART] (zeros where ~mask) and the raw (Q2, W, NPE) [B, M, 3]."""
    p = p.double()
    B, M, _ = p.shape
    k, pN = beam_target(W, kmag)
    Q2, Wl = invariants(p, k[:, None], pN[:, None])
    m = torch.where(variable.bool(), mdot(p, p).clamp_min(0).sqrt(), fixed.double())
    Q, _ = G.pair_excess(p[:, :, None], p[:, None, :], m[:, :, None], m[:, None, :])     # [B, l, i]
    jj = torch.arange(M, device=p.device)
    earlier = (jj[None, None, :] < jj[None, :, None]) & mask[:, None, :] & mask[:, :, None]
    npe = torch.where(earlier, Q, torch.full_like(Q, math.inf)).amin(-1)
    x, fin, fo = G.q_feature(npe)
    Fp = torch.cat((enc_W(Wl), enc_Q2(Q2), x[..., None], fin.to(x)[..., None], fo), -1)
    Fp = torch.where(mask[..., None], Fp, torch.zeros_like(Fp))
    return Fp, torch.stack((Q2, Wl, npe), -1)


def cumulative_features(p, mask, W, kmag):
    """Per split j: invariants of the realised prefix sum_{l<j} p_l. [B, M, D_CUM] and raw (Q2c, Wc) [B, M, 2]."""
    p = p.double()
    k, pN = beam_target(W, kmag)
    pm = p * mask[..., None]
    S = torch.cat((torch.zeros_like(pm[:, :1]), torch.cumsum(pm, 1)[:, :-1]), 1)     # sum over l < j (same partial sums as the sampler)
    Q2c, Wc = invariants(S, k[:, None], pN[:, None])
    return torch.cat((enc_W(Wc), enc_Q2(Q2c)), -1), torch.stack((Q2c, Wc), -1)


@torch.no_grad()
def tf_inv(p, slot_mask, W, kmag, fixed, variable):
    """Teacher-forcing geometry entries: per-particle features of every independent slot (l <= n-2) and the cumulative
    per-split features."""
    mask = slot_mask.bool()
    n = mask.sum(1)
    M = mask.shape[1]
    indep = mask & (torch.arange(M, device=mask.device)[None] <= (n - 2)[:, None])
    Fp, raw = particle_features(p, indep, W, kmag, fixed, variable)
    Fc, rawc = cumulative_features(p, indep, W, kmag)
    return dict(inv_part=Fp, inv_cum=Fc, inv_raw=raw, inv_rawc=rawc, inv_mask=indep)
