"""Test 49 (4 Nov 2026): running-recoil features, shared by teacher forcing and the ancestral sampler (the same function of
the realised prefix on both paths, as inv33).

At split j the remaining system is R_j = P - sum_{l<j} p_l (CM chart frame: P = (W, 0, 0, 0), beam k = kmag (1, 0, 0, 1),
target nucleus at rest in the lab P_A = (W - kmag, 0, 0, -kmag), M_A = sqrt(W^2 - 2 W kmag)). Its LAB momentum (the
nucleus rest frame) is the running missing momentum k_lab - sum_{l<j} p_l,lab; at the last split it is the momentum the
remnant and the last particle must share. Lab frame = a boost along z, so
    p_L = ((W - kmag) R_z + kmag R_0) / M_A,      p_T = |(R_x, R_y)|,      |p| = sqrt(p_L^2 + p_T^2).
Why: the base model's GRU input sees p_T (ref_rho: the total momentum's transverse part in R_j's BRC frame) but p_L only as
a ~kmag p_L / M_j shift inside log E_k (about 0.5 % for a 37 GeV remnant), i.e. not at the resolution the Fermi-sea
remnant needs. Rotation-invariant about the beam (no azimuth), no species, masses, lines or locations.

Encoding (fixed scalings and frequencies only): for x in {p_L (signed), p_T, |p|}: a = asinh(x / 0.02 GeV) / asinh(500)
(|x| = 10 GeV -> 1), [a, sin(pi 2^k a), cos(pi 2^k a)], k = 0..5; plus cos(theta) = p_L / |p| (0 when |p| = 0).
"""
from __future__ import annotations

import math

import torch

S0 = 0.02
U0 = math.asinh(500.0)
NF = 6
D_ONE = 1 + 2 * NF
D_REC = 3 * D_ONE + 1


def lab_parts(R, W, kmag):
    """R [..., 4] (CM chart frame, float64), W / kmag broadcastable to R[..., 0] -> (p_L, p_T, |p|, cos theta)."""
    R = R.double()
    W, kmag = W.double(), kmag.double()
    MA = (W * W - 2 * W * kmag).clamp_min(1e-300).sqrt()
    pL = ((W - kmag) * R[..., 3] + kmag * R[..., 0]) / MA
    pT = R[..., 1:3].square().sum(-1).sqrt()
    pp = (pL.square() + pT.square()).sqrt()
    cs = torch.where(pp > 0, pL / pp.clamp_min(1e-300), torch.zeros_like(pp))
    return pL, pT, pp, cs


def enc_one(x):
    a = torch.asinh(x / S0) / U0
    f = math.pi * 2.0 ** torch.arange(NF, device=x.device, dtype=x.dtype)
    z = a[..., None] * f
    return torch.cat((a[..., None], torch.sin(z), torch.cos(z)), -1)


def encode(R, W, kmag):
    pL, pT, pp, cs = lab_parts(R, W, kmag)
    return torch.cat((enc_one(pL), enc_one(pT), enc_one(pp), cs[..., None]), -1)


def prefix_sum_excl(p, mask):
    """sum over l < j of p_l (independent realised slots), [B, M, 4]; the same partial sums as the sampler's
    torch.cumsum(p[:, :j] * mask[:, :j])[:, -1] (inv33.cumulative_features' convention)."""
    pm = p.double() * mask[..., None]
    return torch.cat((torch.zeros_like(pm[:, :1]), torch.cumsum(pm, 1)[:, :-1]), 1)


@torch.no_grad()
def tf_rec(p, slot_mask, W, kmag):
    """Teacher-forcing entry: per split j the encoded lab momentum of R_j. [B, M, D_REC] float64 (zeros where j > n-2)."""
    mask = slot_mask.bool()
    B, M = mask.shape
    n = mask.sum(1)
    indep = mask & (torch.arange(M, device=mask.device)[None] <= (n - 2)[:, None])
    S = prefix_sum_excl(p, indep)
    Ptot = torch.zeros(B, 1, 4, dtype=torch.float64, device=p.device)
    Ptot[..., 0] = W.double()[:, None]
    F = encode(Ptot - S, W.double()[:, None], kmag.double()[:, None])
    return dict(rec=torch.where(indep[..., None], F, torch.zeros_like(F)), rec_mask=indep)


def step_rec(p, j, mask, n, W, kmag):
    """Sampler: the same features for split j from the realised prefix p[:, :j]. [B, D_REC] float64."""
    B, M = mask.shape
    jj = torch.arange(M, device=mask.device)
    indep = mask & (jj[None] <= (n - 2)[:, None])
    if j > 0:
        S = torch.cumsum(p[:, :j].double() * indep[:, :j, None], 1)[:, -1]
    else:
        S = torch.zeros(B, 4, dtype=torch.float64, device=mask.device)
    Ptot = torch.zeros(B, 4, dtype=torch.float64, device=mask.device)
    Ptot[:, 0] = W.double()
    return encode(Ptot - S, W.double(), kmag.double())


_installed = {}


def install_geometry(GF):
    """Wrap geofast33.geometry so every batch's teacher-forcing geometry also carries 'rec' / 'rec_mask'. Process-local,
    idempotent; models without the recoil input ignore the extra keys."""
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        geo.update(tf_rec(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb], bt['W'], bt['kmag']))
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True
