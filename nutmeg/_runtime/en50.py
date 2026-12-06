"""Test 50 (4 Nov 2026) inputs, shared by teacher forcing and the ancestral sampler (the same function of the realised
prefix on both paths, as rec49).

Arm E (config M0fRgE): the GRU frame input log kappa_j is replaced by the signed physical budget
    b_j = M_j - m_j - sum_{l>j} anchor_l          (anchor = fixed mass, or max(reference, lower) for a variable slot)
instead of kappa_j = M_j - m_j - sum_{l>j} min_l (min = the remnant's support floor). kappa_j - b_j is the floor's slack:
median 9 GeV against a median b of 0.42 GeV on the cohort (SLACK50.json). Encoding a = asinh(b / 20 MeV) / asinh(500)
(|b| = 10 GeV -> 1; signed, since b < 0 in 14 % of splits) in the frame column, plus 6 sin / cos octaves of a in new GRU
columns (period near b = 0 about 9 MeV). Support bounds, windows, coordinates and Jacobians keep the floor (unchanged).
The pair / cluster features keep their floor-based room: the partner energy coordinate yE is normalised to the
floor-based window [E_lo, E_hi], so that room is information the pair heads need; they see b through the GRU state.

Arm W (config M0fRgW): at split j, a flag "the lepton has been emitted" and the event's lepton W,
    W_l = sgn sqrt|(k + p_N - p_lep)^2|           (beam k, free nucleon at rest p_N: inv33's / eval24's convention)
zeros before the lepton. The lepton is the FIRST slot of the species list (emission order) whose species is a lepton
(|PDG| 11-16): an output-only physics rule (no generator record), checked against the data's primary-lepton slot in
check50. Encoding: the flag and inv33.enc_W (W / 4 and sin / cos at 0.25-8 cycles / GeV, the Test 33' encoding).
"""
from __future__ import annotations

import math

import torch

import inv33

S0 = 0.02
U0 = math.asinh(500.0)
NF = 6
D_E = 2 * NF                      # new GRU columns, arm E (the scalar a replaces the log kappa frame column)
D_W = 1 + inv33.D_W               # new GRU columns, arm W
LEPTONS = (11, 12, 13, 14, 15, 16)
_LEP = {}


# ------------------------------------------------------------------------------------------------------------ arm E
def b_scalar(b):
    return torch.asinh(b / S0) / U0


def b_fourier(b):
    a = b_scalar(b)
    f = math.pi * 2.0 ** torch.arange(NF, device=b.device, dtype=b.dtype)
    z = a[..., None] * f
    return torch.cat((torch.sin(z), torch.cos(z)), -1)


def frame_e(b, Ek, M):
    """The arm-E frame [..., 3]: (a(b), log E_k*, log M) -- the v3 frame with log kappa replaced."""
    return torch.stack((b_scalar(b), torch.log(Ek.clamp_min(1e-9)), torch.log(M.clamp_min(1e-9))), -1)


def tf_budget(geo):
    """Teacher forcing: b per split from the base geometry's own M_j, slot mass and anchor suffix."""
    return geo['Mj'].double() - geo['m'].double() - geo['A'].double()


# ------------------------------------------------------------------------------------------------------------ arm W
def lepton_table(device):
    """Boolean [n_classes]: the class is a lepton species (|PDG| 11-16). Built once per process from the catalog."""
    key = str(device)
    if key not in _LEP:
        if 'cpu' not in _LEP:
            import t29
            pdg = torch.as_tensor(t29.t21c.build().catalog.pdg).long()
            _LEP['cpu'] = torch.isin(pdg.abs(), torch.tensor(LEPTONS))
        _LEP[key] = _LEP['cpu'].to(device)
    return _LEP[key]


def lepton_slot(classes, slot_mask):
    """(slot [B] long, ok [B] bool): the first realised slot whose species is a lepton."""
    lep = lepton_table(classes.device)[classes.long()] & slot_mask.bool()
    ok = lep.any(1)
    return lep.to(torch.float32).argmax(1).long(), ok       # argmax returns the first maximal index


def lepton_W(p_lep, W, kmag):
    k, pN = inv33.beam_target(W, kmag)
    return inv33.invariants(p_lep.double(), k, pN)[1]


def w_feats(Wl, flag):
    F = torch.cat((flag.to(Wl.dtype)[..., None], inv33.enc_W(Wl)), -1)
    return torch.where(flag[..., None], F, torch.zeros_like(F))


@torch.no_grad()
def tf_wl(p, slot_mask, W, kmag, classes):
    """Teacher forcing: [B, M, D_W] float64 per split (zeros where the lepton is not yet emitted), plus the slot."""
    mask = slot_mask.bool()
    B, M = mask.shape
    r = torch.arange(B, device=mask.device)
    ls, ok = lepton_slot(classes[:, :M], mask)
    Wl = lepton_W(p.double()[r, ls], W.double(), kmag.double())
    Wl = torch.where(ok, Wl, torch.zeros_like(Wl))
    jj = torch.arange(M, device=mask.device)
    flag = ok[:, None] & (jj[None] > ls[:, None])
    return dict(wl50=w_feats(Wl[:, None].expand(B, M), flag), wl50_slot=ls, wl50_ok=ok)


def step_wl(p, j, W, kmag, ls, ok):
    """Sampler: the same features for split j from the realised prefix p[:, :j]. [B, D_W] float64."""
    r = torch.arange(p.shape[0], device=p.device)
    flag = ok & (ls < j)
    Wl = lepton_W(p[r, ls], W.double(), kmag.double())
    Wl = torch.where(flag, Wl, torch.zeros_like(Wl))
    return w_feats(Wl, flag)


_installed = {}


def install_geometry(GF):
    """Wrap geofast33.geometry so every batch's teacher-forcing geometry also carries 'wl50'. Process-local, idempotent;
    models without the lepton-W input ignore the extra keys."""
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        geo.update(tf_wl(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb], bt['W'], bt['kmag'], bt['classes'][:, :Mb]))
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True
