"""Test 51 (4 Nov 2026): the two-reference (TR) emission chart on the production BRC chart (float64). Generalises Test 41's
massless toy chart (test41_two_reference/geom41.py) to massive emitted particles and references.

At split j of the residual R_j (rest frame by the pure boost L of brc.inverse_boost_matrix), the emitted slot j (chart mass
m_j) is coded, after its energy E (from the recoil mass M' on free splits -- drawn with the plain channel's own M' density --
or fixed by closure at the fixed last split), by
  xi_in  = m(j + a) - m_j - m_a            a = an earlier particle (the inner reference), location-free (as PRE-T partners)
  xi_out = m(j u B) - m_j - S_B            B = a u C, C an earlier PAIR cluster candidate (the outer reference), S_B the sum
                                           of B's chart masses: excess over all constituents, location-free (as clusters)
  b      = mirror bit, sign of n_j . (n_a x n_B)
With p = |q_j| and the reference directions n_a, n_B (c = n_a.n_B) in R_j's rest frame, both invariants are affine in
n_j:  K_in = p_j.p_a = E E_a - p P_a x,  K_out = p_j.P_B = E E_B - p P_B y,  x = n_j.n_a,  y = n_j.n_B, and (x, y) range over
the ellipse G = 1 - c^2 - x^2 - y^2 + 2cxy >= 0. Exact nested windows: x in [-1 + DELTA, 1 - DELTA] (the near-collinear
slivers, measure ~1e-6, are left to the other channels, as Test 41), and given x, y in [cx - r, cx + r],
r = sqrt((1 - c^2)(1 - x^2)).
Measure: the production common measure d^3p/E (the plain and partner channels' convention): p dE dOmega, dE = (M'/M) dM' on
free splits, (p / (2M)) dOmega at the fixed split; dOmega = dx dy / sqrt(G) per mirror branch, |dx / dm_in| = m_in / (p P_a),
|dy / dm_out| = m_out / (p P_B), and d xi = d m. So the density over (M', xi_in, xi_out, b) maps to the common measure with
  free : rho = (M'/M) m_in m_out / (p P_a P_B sqrt(G))        fixed: rho = m_in m_out / (2 M p P_a P_B sqrt(G))
(Test 41's formulas for p = E, P_a = E_a). No species, line location or slot rule enters anywhere.

Candidates (prefix-only, deterministic, identical in teacher forcing and sampling): at split j >= 2, every pair cluster C of
the rule `TR_RULE` (geom31 / geofast33 nn3X pairs of the prefix) combined with each of the TR_KA prefix singletons a not in C
nearest to C by total excess m(C u a) - S_C - m_a (REACH51: C true pair and a among the 3 nearest for 77 % of the nested
eta -> pi+ pi- (gg) groups, 90 % of the photon-closed ones).
"""
from __future__ import annotations

import math

import torch

import pdc29 as pdc
from pdc29 import brc, mass_of
import geom29 as G
import geom31 as G31

TINY = 1e-300
DELTA = 1e-6
TOL = 1e-9
TR_RULE = 'nn3X'
TR_KA = 3
TR_KMAX = 16                                 # cap per split, by the total excess of B (prefix-only)
N_TR = 13                                    # prefix-only candidate features
ENABLED = False                              # set by pret51 at model construction: cfg33.geometry then adds the TR entries


def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(TINY)


# ------------------------------------------------------------------------------------------------------------- frame
def frame(R, M, pa, PB):
    """Reference quantities in R's rest frame (pure boost). R, pa, PB [N, 4], M [N]."""
    L = brc.inverse_boost_matrix(R, M)
    qa = torch.einsum('nxy,ny->nx', L, pa)
    QB = torch.einsum('nxy,ny->nx', L, PB)
    Pa = qa[:, 1:].norm(dim=-1)
    PBm = QB[:, 1:].norm(dim=-1)
    na, nB = unit(qa[:, 1:]), unit(QB[:, 1:])
    c = (na * nB).sum(-1).clamp(-1, 1)
    e = unit(torch.linalg.cross(na, nB, dim=-1))
    return dict(L=L, qa=qa, QB=QB, Ea=qa[:, 0], Pa=Pa, na=na, EB=QB[:, 0], PBm=PBm, nB=nB, MB2=mdot(QB, QB), c=c, e=e)


def prefix_ok(f):
    return (f['Pa'] > 1e-12) & (f['PBm'] > 1e-9) & (1 - f['c'].square() > DELTA)


def _excess(K, m1, m2):
    """m(1+2) - m1 - m2 from K = p1.p2, cancellation-aware; also m(1+2)."""
    m = (m1.square() + m2.square() + 2 * K).clamp_min(0).sqrt()
    return 2 * (K - m1 * m2) / (m + m1 + m2).clamp_min(TINY), m


def windows_in(f, E, p, mj, ma):
    Klo = E * f['Ea'] - p * f['Pa'] * (1 - DELTA)
    Khi = E * f['Ea'] + p * f['Pa'] * (1 - DELTA)
    lo, _ = _excess(Klo, mj, ma)
    hi, _ = _excess(Khi, mj, ma)
    return lo.clamp_min(0), hi.clamp_min(0)


def window_out(f, E, p, x, mj, MB, xiB):
    c = f['c']
    r = ((1 - c.square()).clamp_min(0) * (1 - x.square()).clamp_min(0)).sqrt()
    Klo = E * f['EB'] - p * f['PBm'] * (c * x + r)
    Khi = E * f['EB'] - p * f['PBm'] * (c * x - r)
    lo, _ = _excess(Klo, mj, MB)
    hi, _ = _excess(Khi, mj, MB)
    return lo.clamp_min(0) + xiB, hi.clamp_min(0) + xiB


def log_rho(f, M, Mp, fixed, p, m_in, m_out, Gm):
    base = torch.log(m_in.clamp_min(TINY)) + torch.log(m_out.clamp_min(TINY)) - torch.log(p.clamp_min(TINY)) \
        - torch.log(f['Pa'].clamp_min(TINY)) - torch.log(f['PBm'].clamp_min(TINY)) - 0.5 * torch.log(Gm.clamp_min(TINY))
    return torch.where(fixed, base - torch.log(2 * M), base + torch.log(Mp.clamp_min(TINY)) - torch.log(M))


def x_of_xi_in(f, E, p, mj, ma, xi_in):
    m_in = xi_in + mj + ma
    K = 0.5 * (m_in.square() - mj.square() - ma.square())
    return ((E * f['Ea'] - K) / (p * f['Pa']).clamp_min(TINY)), m_in


def encode(f, M, Mp, fixed, qj, mj, ma, MB, xiB):
    """TR coordinates of the emitted particle (qj [N, 4] in R's rest frame, pure boost)."""
    E = qj[:, 0]
    pv = qj[:, 1:]
    p = pv.norm(dim=-1)
    nj = unit(pv)
    x = (nj * f['na']).sum(-1)
    y = (nj * f['nB']).sum(-1)
    c = f['c']
    Gm = 1 - c.square() - x.square() - y.square() + 2 * c * x * y
    K_in = E * f['qa'][:, 0] - (pv * f['qa'][:, 1:]).sum(-1)
    xi_in, m_in = _excess(K_in, mj, ma)
    K_out = E * f['QB'][:, 0] - (pv * f['QB'][:, 1:]).sum(-1)
    Q_out, m_out = _excess(K_out, mj, MB)
    xi_out = Q_out + xiB
    b = ((nj * f['e']).sum(-1) < 0).long()
    ilo, ihi = windows_in(f, E, p, mj, ma)
    olo, ohi = window_out(f, E, p, x, mj, MB, xiB)
    inside = lambda v, lo, hi: (v >= lo - TOL * (1 + lo.abs())) & (v <= hi + TOL * (1 + hi.abs()))  # noqa: E731
    ok = prefix_ok(f) & inside(xi_in, ilo, ihi) & inside(xi_out, olo, ohi) & (p > 0) & (x.abs() < 1 - DELTA) \
        & torch.isfinite(xi_in) & torch.isfinite(xi_out)
    xi_in = torch.minimum(torch.maximum(xi_in, ilo), ihi)
    xi_out = torch.minimum(torch.maximum(xi_out, olo), ohi)
    lr = log_rho(f, M, Mp, fixed, p, m_in, m_out, Gm)
    return dict(E=E, p=p, xi_in=xi_in, xi_out=xi_out, b=b, ilo=ilo, ihi=ihi, olo=olo, ohi=ohi, logrho=lr, ok=ok & torch.isfinite(lr),
                x=x, G=Gm)


def decode(f, E, p, mj, ma, MB, xiB, xi_in, xi_out, b):
    """Inverse of encode: qj [N, 4] in R's rest frame (pure boost), plus validity."""
    x, m_in = x_of_xi_in(f, E, p, mj, ma, xi_in)
    m_out = (xi_out - xiB) + mj + MB
    K_out = 0.5 * (m_out.square() - mj.square() - f['MB2'])
    y = (E * f['EB'] - K_out) / (p * f['PBm']).clamp_min(TINY)
    c = f['c']
    d = (1 - c.square()).clamp_min(TINY)
    al = (x - c * y) / d
    be = (y - c * x) / d
    Gm = 1 - c.square() - x.square() - y.square() + 2 * c * x * y
    ga = (Gm.clamp_min(0) / d).sqrt() * torch.where(b == 1, -1.0, 1.0).to(Gm)
    n = al[:, None] * f['na'] + be[:, None] * f['nB'] + ga[:, None] * f['e']
    q = torch.cat((E[:, None], p[:, None] * n), -1)
    ok = (Gm > -1e-9) & (x.abs() <= 1) & torch.isfinite(q).all(-1)
    return q, dict(x=x, y=y, G=Gm, m_in=m_in, m_out=m_out, ok=ok)


def features(f, M, mj, ma, MB, xiB, gap):
    """[N, N_TR] prefix-only features of a TR candidate (no property of the emitted particle's momentum)."""
    lg = lambda v: torch.log(v.clamp_min(1e-9)) / 5  # noqa: E731
    return torch.stack((lg(f['Pa']), lg(f['Ea']), lg(f['PBm']), lg(f['EB']), lg(MB), torch.asinh(xiB.clamp_min(0) / G.S_GRID) / G.U_Q,
                        f['c'], torch.log((1 - f['c'].square()).clamp_min(1e-12)) / 5, lg(M), gap / 10,
                        (ma > 0).to(M), (mj > 0).to(M), torch.ones_like(M)), -1)


# ------------------------------------------------------------------------------------------------------------- candidates
def _nearest_a(p, mslot, valid, j, Cbits):
    """For pair clusters Cbits [B, K] at split j: the TR_KA prefix singletons a (not in C, valid, < j) nearest to C by total
    excess, and that excess (= the total excess of B = C u a over its constituents). Returns a [B, K, TR_KA] long (-1 = none),
    d [B, K, TR_KA] float64 (inf where none)."""
    B, K = Cbits.shape
    dev = p.device
    if K == 0 or j < 2:
        return (torch.full((B, K, TR_KA), -1, dtype=torch.long, device=dev),
                torch.full((B, K, TR_KA), math.inf, dtype=p.dtype, device=dev))
    PC = G31.cluster_p4(p, Cbits)                                                   # [B, K, 4]
    SC = torch.einsum('bkm,bm->bk', G31.bits_to_mask(Cbits, p.shape[1]).to(p.dtype), mslot)
    q = p[:, :j]                                                                     # [B, j, 4]
    m = mass_of(PC[:, :, None] + q[:, None])                                        # [B, K, j]
    d = m - SC[..., None] - mslot[:, None, :j]
    inC = G31.bits_to_mask(Cbits, p.shape[1])[..., :j]
    okq = (Cbits[..., None] != 0) & valid[:, None, :j] & ~inC
    d = torch.where(okq, d, torch.full_like(d, math.inf))
    ds, order = torch.sort(d, dim=-1, stable=True)
    k = min(TR_KA, j)
    a = torch.where(torch.isfinite(ds[..., :k]), order[..., :k], torch.full_like(order[..., :k], -1))
    dk = ds[..., :k]
    if k < TR_KA:
        a = torch.cat((a, torch.full((B, K, TR_KA - k), -1, dtype=a.dtype, device=dev)), -1)
        dk = torch.cat((dk, torch.full((B, K, TR_KA - k), math.inf, dtype=dk.dtype, device=dev)), -1)
    return a, dk


def ranked(p, mslot, valid, j, Cbits, kmax=None):
    """All (a, C) of _nearest_a at split j, sorted by the total excess of B = C u a (stable), capped at kmax (default TR_KMAX).
    Returns a [B, k] long (-1 = none), C [B, k] int64, d [B, k] float64."""
    a, d = _nearest_a(p, mslot, valid, j, Cbits)
    B = a.shape[0]
    C = Cbits[..., None].expand_as(a).reshape(B, -1)
    a, d = a.reshape(B, -1), d.reshape(B, -1)
    d = torch.where(a >= 0, d, torch.full_like(d, math.inf))
    # canonical order (d, a, C), independent of the order of the cluster list: the same B can arise as (x, {y, z}) and
    # (y, {x, z}) with EXACTLY equal d, and the cap must not depend on which came first (teacher forcing and the sampler
    # build their cluster lists in different orders). Stable sorts by the minor keys first.
    o = torch.argsort(C, dim=1, stable=True)
    a, C, d = a.gather(1, o), C.gather(1, o), d.gather(1, o)
    o = torch.argsort(a, dim=1, stable=True)                     # the (already C-sorted) a, not the original
    a, C, d = a.gather(1, o), C.gather(1, o), d.gather(1, o)
    ds, order = torch.sort(d, dim=1, stable=True)
    k = min(TR_KMAX if kmax is None else kmax, ds.shape[1])
    a = a.gather(1, order[:, :k]); C = C.gather(1, order[:, :k]); ds = ds[:, :k]
    fin = torch.isfinite(ds)
    return torch.where(fin, a, torch.full_like(a, -1)), torch.where(fin, C, torch.zeros_like(C)), ds


def candidates_at(p, mslot, valid, j):
    """Sampler: TR candidates at split j from the realised prefix: (a [B, KT] long, -1 = none; C [B, KT] int64 bits)."""
    Cbits = G31.candidates_at(p, mslot, valid, j, TR_RULE)                          # [B, K]
    a, C, _ = ranked(p, mslot, valid, j, Cbits)
    return a, C


@torch.no_grad()
def tf_tr(p, slot_mask, mslot, W, geo, nodes=None):
    """Teacher forcing: every TR candidate of every active split as flat lists, with the true particle's TR coordinates.
    p [B, M, 4] chart momenta (float64), mslot [B, M] chart slot masses, W [B]; geo: the base geometry (Mj, Mnext, act,
    fixedE). nodes: optional precomputed rule nodes [B, M, K] (geofast33.rule_nodes(p, mslot, valid, TR_RULE))."""
    import geofast33 as GF
    p = p.double()
    mask = slot_mask.bool()
    B, M, _ = p.shape
    dev = p.device
    if nodes is None:
        nodes = GF.rule_nodes(p, mslot.double(), mask, TR_RULE)
    act = geo['act']
    ent = []
    for j in range(2, M):
        if not bool(act[:, j].any()):
            continue
        Cb = torch.where(act[:, j, None], nodes[:, j], torch.zeros_like(nodes[:, j]))
        a, Cx, _ = ranked(p, mslot.double(), mask, j, Cb)                          # [B, k]
        b_, k_ = (a >= 0).nonzero(as_tuple=True)
        if len(b_):
            ent.append((b_, torch.full_like(b_, j), a[b_, k_], Cx[b_, k_]))
    if not ent:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return dict(r2b=z, r2j=z, r2a=z, r2C=z, r2c=z, r2K=0)
    tb = torch.cat([e[0] for e in ent]); tj = torch.cat([e[1] for e in ent])
    ta = torch.cat([e[2] for e in ent]); tC = torch.cat([e[3] for e in ent])
    key = tb * M + tj                                                                # column index within each (row, split)
    order = torch.argsort(key, stable=True)
    tb, tj, ta, tC, key = tb[order], tj[order], ta[order], tC[order], key[order]
    first = torch.searchsorted(key, key, right=False)
    tc = torch.arange(len(key), device=dev) - first
    pm = p.masked_fill(~mask[..., None], 0)
    Ptot = torch.zeros(B, 4, dtype=p.dtype, device=dev); Ptot[:, 0] = W.double()
    R = Ptot[:, None] - (torch.cumsum(pm, 1) - pm)                                  # R_j = P - sum_{l<j} p_l
    Rj, Mj = R[tb, tj], geo['Mj'][tb, tj].double()
    pa = p[tb, ta]
    PC = G31.cluster_p4(p[tb], tC[:, None])[:, 0]
    PB = PC + pa
    ma = mslot[tb, ta].double()
    SB = torch.einsum('nm,nm->n', G31.bits_to_mask(tC, M).to(p.dtype), mslot[tb].double()) + ma
    MB = mass_of(PB)
    xiB = (MB - SB).clamp_min(0)
    mj = mslot[tb, tj].double()
    f = frame(Rj, Mj, pa, PB)
    qj = torch.einsum('nxy,ny->nx', f['L'], p[tb, tj])
    fixed = geo['fixedE'][tb, tj]
    Mp = geo['Mnext'][tb, tj].double()
    e = encode(f, Mj, Mp, fixed, qj, mj, ma, MB, xiB)
    top = torch.maximum(ta, G31.bits_to_mask(tC, M).to(torch.long).mul(torch.arange(M, device=dev)).amax(1))
    gap = (tj - top).to(p.dtype)
    F = features(f, Mj, mj, ma, MB, xiB, gap)
    return dict(r2b=tb, r2j=tj, r2a=ta, r2C=tC, r2c=tc, r2K=int(tc.max()) + 1, r2G=F, r2pok=prefix_ok(f), r2E=e['E'], r2p=e['p'],
                r2Xi=e['xi_in'], r2XiLo=e['ilo'], r2XiHi=e['ihi'], r2Xo=e['xi_out'], r2XoLo=e['olo'], r2XoHi=e['ohi'], r2bit=e['b'],
                r2logrho=e['logrho'], r2data_ok=e['ok'])


_installed = {}


def install_geometry(GF, rule=None):
    """Wrap geofast33.geometry so every batch's teacher-forcing geometry also carries the TR entries. Process-local."""
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        geo.update(tf_tr(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb], geo['cst']['m'], bt['W'], geo))
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True
