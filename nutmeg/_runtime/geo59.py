"""Test 59 (5 Nov 2026): composite-term geometry (float64, vectorised) and the matching sampler decoders.

Every new density of Test 59 is ONE two-body BRC split of a system S (4-momentum R, mass M) into an emitted object o and
the rest S' (the T51 plain chart, geom29.tf_geometry, applied to S instead of the event's running recoil):
  object o: a particle (mass m_o = its chart mass) or a composite X (mass m_o = M_X, committed first by the excess head);
  rest S':  'free'   -- its mass M' is a coordinate: z (v3 MoL, anchored window brc.mass_window(kappa, lo, A)), or
            'vardep' -- S' is the variable-mass remnant alone: xi = M' - A on the T51 C2F xi head (T51's last split);
            'fixed'  -- S' is one fixed-mass body (a particle, or the fixed-mass remnant): fixed-energy split.
Coordinates (c, phi) of o's direction in S's BRC basis (t-code c, Mercator u, azimuth phi), exactly as T51's plain split.
Measure (BK, NOTES59.md 2): with each split in the chain's own measure (d3p/E free, (p*/2M) dOmega fixed-energy),
   rho = (p* / 2M) prod_{variable-mass bodies B in {o, S'}} (2 M_B) / |dc/dcos th|
which is T51's logrho_plain for a particle and adds log(2 M_X) for a composite object (whose density is over xi = M_X - sum m).
"""
from __future__ import annotations

import math

import torch

import geom29 as G
from pdc29 import brc, mass_of, mercator_from_direction, direction_from_mercator

TINY = 1e-300
REST_FREE, REST_VARDEP, REST_FIXED = 0, 1, 2


def bits_to_mask(b, M):
    """int64 bitmasks [N] -> bool [N, M]."""
    return ((b[:, None] >> torch.arange(M, device=b.device)[None]) & 1).bool()


def popcount(b, M):
    return bits_to_mask(b, M).sum(1)


def sum_p(p, rows, bitsN, M):
    """sum of p[rows, slots in bitsN] (p [B, Mp, 4] float64; slots < M). Returns [N, 4]."""
    mk = bits_to_mask(bitsN, M).to(p.dtype)
    return torch.einsum('nm,nmx->nx', mk, p[rows, :M])


def sum_m(m, rows, bitsN, M):
    mk = bits_to_mask(bitsN, M).to(m.dtype)
    return torch.einsum('nm,nm->n', mk, m[rows, :M])


def split_geometry(R, q, m_o, lo, A, rest_kind, m_rest, kmag, W):
    """Coordinates of object q (4-momentum, mass m_o) emitted from system R, rest lower mass lo, anchor A, rest kind.
    All [N] / [N, 4] float64. Returns dict (z, xi, xlo, xhi, c, u, phi, logY, Ek, ps, logrho (particle measure), ref_phi,
    ref_rho, kap, Mnext, M, ok, zpres, hp)."""
    M = mass_of(R)
    L = brc.inverse_boost_matrix(R, M)
    Bas = brc.frame(R, M)
    own = torch.einsum('nxy,ny->nx', L, q)
    v = torch.einsum('nyx,ny->nx', Bas, own[:, 1:])
    ps = v.norm(dim=-1)
    nrm = v / ps.clamp_min(TINY)[:, None]
    E = own[:, 0]
    fixedE = rest_kind == REST_FIXED
    zpres = ~fixedE
    kap = M - m_o - lo
    span = (kap * (kap + 2 * lo)).clamp_min(0)
    up = 2 * M * ps.square() / (E + m_o).clamp_min(TINY)
    above = span - up
    Mnext = torch.where(zpres, (lo.square() + above.clamp_min(0)).sqrt(), mass_of(R - q))
    xi = Mnext - A
    w = brc.mass_window(kap.clamp_min(0), lo, A)
    z, zok = brc.above_up_to_coord(above, up, w, zpres)
    u, phi = mercator_from_direction(nrm)
    Ek = G.kdot(kmag, R) / M
    Y = (4 * Ek * ps / G.LAM).clamp_min(TINY)
    c = G.tcode(u, Y)
    logrho = torch.where(fixedE, torch.log(ps.clamp_min(TINY)) - torch.log(2 * M),
                         torch.log(ps.clamp_min(TINY)) + torch.log(Mnext.clamp_min(TINY)) - torch.log(M)) - G.log_dc_dcos(u, Y)
    Ptot = torch.zeros_like(R)
    Ptot[:, 0] = W
    refp, refr = G.ref_dir(L, Bas, Ptot)
    hp = zpres & (rest_kind == REST_VARDEP)
    ok = (ps > 1e-12) & torch.isfinite(c) & torch.isfinite(logrho) & (~zpres | (zok & (kap > 0))) & (M > 0)
    return dict(z=torch.where(zpres, z, torch.zeros_like(z)), xi=xi, xlo=lo - A, xhi=lo + kap.clamp_min(0) - A, c=c, u=u,
                phi=phi, logY=torch.log(Y), Ek=Ek, ps=ps, logrho=logrho, ref_phi=refp, ref_rho=refr, kap=kap, Mnext=Mnext, M=M,
                ok=ok, zpres=zpres, hp=hp, lo=lo, A=A)


# ================================================================================================ sampler side
def frame_of(R):
    M = mass_of(R)
    return M, brc.inverse_boost_matrix(R, M), brc.frame(R, M), brc.boost_matrix(R, M)


def window(R, m_o, lo, A, rest_kind, kmag, W):
    """Prefix-only split constants for the sampler (same formulas as split_geometry)."""
    M, L, Bas, Lb = frame_of(R)
    kap = M - m_o - lo
    Ek = G.kdot(kmag, R) / M
    Ptot = torch.zeros_like(R)
    Ptot[:, 0] = W
    refp, refr = G.ref_dir(L, Bas, Ptot)
    return dict(M=M, L=L, Bas=Bas, Lb=Lb, kap=kap, Ek=Ek, ref_phi=refp, ref_rho=refr, lo=lo, A=A, m_o=m_o, rest_kind=rest_kind)


def emit_object(wd, above, up, u_or_c, phi, m_rest, from_c=True):
    """Object and rest 4-momenta (CM chart frame) from the drawn rest coordinate (above, up) and direction.
    from_c: u_or_c is the t-code c (decoded with Y of the drawn |p*|)."""
    fixedE = wd['rest_kind'] == REST_FIXED
    M, m_o = wd['M'], wd['m_o']
    Mn = torch.where(fixedE, m_rest, (wd['lo'].square() + above.clamp_min(0)).sqrt())
    E, ps = brc.two_body(M, m_o, up.clamp_min(0))
    if from_c:
        Y = (4 * wd['Ek'] * ps / G.LAM).clamp_min(TINY)
        u = brc.u_from_tlin(u_or_c, Y)
    else:
        u = u_or_c
    nb = direction_from_mercator(u, phi)
    po, rec = G.emit(wd['Lb'], wd['Bas'], M, m_o, Mn, E, ps, nb)
    return po, rec, Mn, ps, u


def role_feats(code, Msys, MS, kap, nrest, sizeS, restdep, comp):
    """Role inputs of a composite-related term [N, 12] (bld59 and the sampler): kind one-hot (0 main particle while
    composites are open, 1 top opening, 2 member of a top, 3 member of a sub, 4 sub opening), log M_system, log M_S of the
    committed system (0 if none), log kappa, rest size, |S|, rest contains the remnant, composite object."""
    k = torch.nn.functional.one_hot(code.long(), 5).double()
    return torch.cat((k, torch.stack((torch.log(Msys.clamp_min(1e-9)) / 5,
                                      torch.where(MS > 0, torch.log(MS.clamp_min(1e-9)) / 5, torch.zeros_like(MS)),
                                      torch.log(kap.clamp_min(1e-9)) / 5, nrest.double() / 6, sizeS.double() / 6,
                                      restdep.double(), comp.double()), -1)), -1)


def xfeats(size, sx, xshi, Msys, is_sub, span, ngap):
    """Prefix-only conditioning features of the excess head [N, 8]."""
    return torch.stack((size.double() / 6, sx, torch.asinh(xshi.clamp_min(0) / G.S_GRID) / G.U_Q, torch.log(Msys.clamp_min(1e-9)) / 5,
                        is_sub.double(), span.double() / 10, ngap.double() / 10, torch.log(xshi.clamp_min(1e-9)) / 5), -1)


def span_gaps(objb, M):
    """(first, last, gap bits) of member bitmasks [N]."""
    ar = torch.arange(M, device=objb.device)[None]
    mk = bits_to_mask(objb, M)
    first_ = torch.where(mk, ar, M).amin(1)
    last_ = torch.where(mk, ar, -1).amax(1)
    one = torch.ones_like(objb)
    span_bits = ((one << (last_ + 1).clamp(0, 62)) - 1) & ~((one << first_.clamp(0, 62)) - 1)
    return first_, last_, span_bits & ~objb
