"""Test 29 COPY of test28 pair_decay_chart.py (unchanged geometry; source-path bootstrap removed; partner_decode returns a finite direction when p = 0, flagged not ok)."""
"""Test 28 (2026-10-27): pair-decay charts that make narrow pair lines REACHABLE in the BRC cascade.

Prototype, float64, CPU. Reuses the immutable V12/Test-23 BRC chart (``full_event_cm_brc``) for every plain step.
Packed order = descending CM-momentum rank of the independent slots, dependent last; split j takes R_j to slot j plus
R_{j+1}; R_j = sum_{l >= j} p_l. BRC basis of R_j: e_z = beam seen from R_j, e_x = transported CM x axis.

Design (b) -- PARTNER-RELATIVE EMISSION (per split j, partner i < j, any earlier independent slot):
  In R_j's rest frame the partner is (E', v), w = |v|. The emitted slot j has E in [m_j, E_max],
  E_max = (M_j^2 + m_j^2 - lo_j^2) / (2 M_j)  (lo_j = floor of R_{j+1}; fixed dependent at the last split: E = E_max).
  K = p_i . p_j = E' E - w p cos(alpha), m_ij^2 = (m_i + m_j)^2 + 2 (K - m_i m_j).
  Coordinates, in this order:
    m   = m_ij in [m_lo, m_hi]   (K in [K_min, K_max]; K_max = E' E_max + w p_max; K_min = m_i m_j if the partner's
                                  velocity is reachable, m_j E' <= m_i E_max, else E' E_max - w p_max)
    y_E in (0, 1): E = E_lo(K) + y_E (E_hi(K) - E_lo(K)),
          E_lo = (K^2 + w^2 m_j^2) / (E' K + w D),  E_hi = min((E' K + w D) / m_i^2, E_max),  D = sqrt(K^2 - m_i^2 m_j^2)
          (the energies of j at fixed p_i.p_j are gamma_i (K/m_i + beta_i p' cos), an interval; m_i = 0: E_hi = E_max)
    psi in (-pi, pi]: azimuth of n_j about v_hat, zero in the half-plane of the beam axis e_z (rotation invariant
          about the beam); cos(alpha) = (E' E - K) / (w p) computed from the stable pieces (K - f(E)), (g(E) - K).
  Measure: d^3p/E = p dE dOmega and dOmega = dcos(alpha) dpsi, ds = -2 w p dcos(alpha) at fixed E, so
    |d(E, cos th, phi) / d(m, y_E, psi)| = m (E_hi - E_lo) / (w p)       [fixed E: |d(cos th, phi)/d(m, psi)| = m/(w p)]
  Plain BRC step coordinates of the same p_j follow from M_{j+1}^2 = M_j^2 + m_j^2 - 2 M_j E and n_j (Mercator), so
    |d(z_j, u_j, phi_j) / d(m, y_E, psi)| = m (E_hi - E_lo)/(w p) * 2 M_j / |dM_{j+1}^2/dz_j| * cosh^2 u_j.

Design (a) -- LEARNED COMPOSITE PAIR NODE, mass first (pair (a, b), a < b <= n-2):
  y_C = logit((M_C - m_a - m_b) / (W - sum_{l != a,b} m_l^min - m_a - m_b))   [context-only exact window]
  then the plain BRC cascade of the REDUCED event (composite at position a with FIXED mass M_C, slot b removed), and
  the decay direction of slot a in C's rest frame, BRC basis of C (e_z = beam seen from C, e_x transported): (u_D, phi_D).
  Jacobian to the plain chart = ratio of the per-chart phase-space densities (Byckling-Kajantie):
    rho_chart = prod_splits (p*_i / M_i) cosh^-2(u_i) prod_coded |dM^2/dz|   [node: * (p*_D/M_C) cosh^-2(u_D) dM_C^2/dy_C]
    |d q_plain / d q_node| = rho_node / rho_plain.
"""


import math
import os
import sys

import torch

# Test 29 copy: nutmeg resolves to the package already imported by t29 (test21c's copied source tree).
from nutmeg._runtime._brc import full_event_cm_brc as brc  # noqa: E402
from nutmeg._runtime._brc.full_event_cm_angular_chart import mercator_from_direction, direction_from_mercator  # noqa: E402
from nutmeg.data.ordered_cm_phase_space import boost_from_rest_frame  # noqa: E402

TINY = 1e-300


def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def mass_of(p):
    return mdot(p, p).clamp_min(0).sqrt()


def recoils(p, mask):
    """R_j = sum_{l >= j} p_l (chart order) [B, M, 4]."""
    pm = p.masked_fill(~mask[..., None], 0)
    return pm.flip(1).cumsum(1).flip(1)


def setup(fixed, lower, variable, reference, mask):
    variable = variable & mask
    m_min, m_anchor = brc.anchor_masses(fixed, lower, variable, reference, mask)
    return dict(variable=variable, m_min=m_min, m_anchor=m_anchor, lo=brc.suffix_mass(m_min, mask),
                an=brc.suffix_mass(m_anchor, mask), m=torch.where(variable, m_min, fixed).masked_fill(~mask, 0))


def lab_from_cm(p_cm, P, basis):
    sp = torch.einsum('bij,bkj->bki', basis, p_cm[..., 1:])
    return boost_from_rest_frame(torch.cat((p_cm[..., :1], sp), -1), P).p4


def lab_to_cm(p_lab, P, basis):
    W = (P[:, 0] ** 2 - P[:, 1:].square().sum(-1)).sqrt()
    L = brc.inverse_boost_matrix(P, W)
    pc = torch.einsum('bij,bkj->bki', L, p_lab)
    sp = torch.einsum('bji,bkj->bki', basis, pc[..., 1:])
    return torch.cat((pc[..., :1], sp), -1)


# ============================================================================== design (b): partner-relative emission
def rest_view(Rj, Mj, p):
    """p in R_j's rest frame: energy and BRC-basis 3-vector; also the boost and basis."""
    L = brc.inverse_boost_matrix(Rj, Mj)
    B = brc.frame(Rj, Mj)
    q = torch.einsum('bij,bj->bi', L, p)
    return q[:, 0], torch.einsum('bji,bj->bi', B, q[:, 1:]), L, B


def transverse_basis(vh):
    ez = torch.zeros_like(vh); ez[:, 2] = 1
    ex = torch.zeros_like(vh); ex[:, 0] = 1
    r = ez - (ez * vh).sum(-1, keepdim=True) * vh
    bad = r.norm(dim=-1, keepdim=True) < 1e-9
    r = torch.where(bad, ex - (ex * vh).sum(-1, keepdim=True) * vh, r)
    e1 = r / r.norm(dim=-1, keepdim=True)
    return e1, torch.linalg.cross(vh, e1)


def f_lo(E, Ep, w, mi, mj):
    """min over directions of p_i.p_j at energy E: E'E - w p (cancellation-free)."""
    p = ((E - mj) * (E + mj)).clamp_min(0).sqrt()
    return (mi * mi * E * E + w * w * mj * mj) / (Ep * E + w * p).clamp_min(TINY)


def g_hi(E, Ep, w, mi, mj):
    return Ep * E + w * ((E - mj) * (E + mj)).clamp_min(0).sqrt()


def energy_max(Mj, mj, lo_next):
    return ((Mj - lo_next) * (Mj + lo_next) + mj * mj) / (2 * Mj)


def mass_from_K(K, mi, mj):
    return ((mi + mj) ** 2 + 2 * (K - mi * mj)).clamp_min(0).sqrt()


def K_from_mass(m, mi, mj):
    return mi * mj + 0.5 * (m - mi - mj) * (m + mi + mj)


def partner_window(Ep, w, mi, mj, Emax, fixedE):
    """Exact pair-mass window [m_lo, m_hi] of (i, j) given the prefix (R_j, p_i, floors)."""
    pmax = ((Emax - mj) * (Emax + mj)).clamp_min(0).sqrt()
    Kmax = Ep * Emax + w * pmax
    comove = (mi > 0) & (mj * Ep <= Emax * mi) & ~fixedE
    Kmin = torch.where(comove, mi * mj, f_lo(Emax, Ep, w, mi, mj))
    return dict(K_lo=Kmin, K_hi=Kmax, m_lo=mass_from_K(Kmin, mi, mj), m_hi=mass_from_K(Kmax, mi, mj), Emax=Emax,
                threshold=comove)


def energy_window(K, Ep, w, mi, mj, Emax, fixedE):
    D = ((K - mi * mj) * (K + mi * mj)).clamp_min(0).sqrt()
    top = Ep * K + w * D
    Elo = torch.maximum((K * K + w * w * mj * mj) / top.clamp_min(TINY), mj)
    Ehi = torch.where(mi > 0, top / (mi * mi).clamp_min(TINY), torch.full_like(top, math.inf))
    Ehi = torch.minimum(Ehi, Emax)
    Elo = torch.where(fixedE, Emax, Elo); Ehi = torch.where(fixedE, Emax, Ehi)
    return Elo, Ehi


def partner_geometry(Rj, Mj, pi, mi, mj, lo_next, fixedE):
    Ep, v, L, B = rest_view(Rj, Mj, pi)
    w = v.norm(dim=-1)
    vh = v / w.clamp_min(TINY)[:, None]
    e1, e2 = transverse_basis(vh)
    Emax = energy_max(Mj, mj, lo_next)
    win = partner_window(Ep, w, mi, mj, Emax, fixedE)
    return dict(Ep=Ep, v=v, w=w, vh=vh, e1=e1, e2=e2, L=L, B=B, **win)


def partner_encode(Rj, Mj, pi, pj, mi, mj, lo_next, fixedE):
    g = partner_geometry(Rj, Mj, pi, mi, mj, lo_next, fixedE)
    E, pv, _, _ = rest_view(Rj, Mj, pj)
    p = pv.norm(dim=-1)
    n = pv / p.clamp_min(TINY)[:, None]
    K = g['Ep'] * E - (g['v'] * pv).sum(-1)
    m = mass_from_K(K, mi, mj)
    Elo, Ehi = energy_window(K, g['Ep'], g['w'], mi, mj, g['Emax'], fixedE)
    yE = torch.where(fixedE, torch.full_like(E, 0.5), (E - Elo) / (Ehi - Elo).clamp_min(TINY))
    psi = torch.atan2((n * g['e2']).sum(-1), (n * g['e1']).sum(-1))
    ok = (g['w'] > 1e-12) & (p > 1e-12) & torch.isfinite(m) & torch.isfinite(yE) & torch.isfinite(psi)
    return dict(m=m, yE=yE, psi=psi, K=K, E=E, p=p, Elo=Elo, Ehi=Ehi, ok=ok, **{k: g[k] for k in ('m_lo', 'm_hi', 'w', 'Ep', 'Emax')})


def partner_decode(Rj, Mj, pi, mi, mj, lo_next, fixedE, m, yE, psi):
    """p_j (CM chart frame) from the partner coordinates; also the analytic Jacobian factor."""
    g = partner_geometry(Rj, Mj, pi, mi, mj, lo_next, fixedE)
    K = K_from_mass(m, mi, mj)
    Elo, Ehi = energy_window(K, g['Ep'], g['w'], mi, mj, g['Emax'], fixedE)
    E = torch.where(fixedE, g['Emax'], Elo + yE * (Ehi - Elo))
    p = ((E - mj) * (E + mj)).clamp_min(0).sqrt()
    wp = (g['w'] * p).clamp_min(TINY)
    om = (K - f_lo(E, g['Ep'], g['w'], mi, mj)) / wp          # 1 - cos(alpha)
    op = (g_hi(E, g['Ep'], g['w'], mi, mj) - K) / wp          # 1 + cos(alpha)
    c = 0.5 * (op - om)
    s = (om * op).clamp_min(0).sqrt()
    n = c[:, None] * g['vh'] + s[:, None] * (torch.cos(psi)[:, None] * g['e1'] + torch.sin(psi)[:, None] * g['e2'])
    n = torch.where(torch.isfinite(n).all(-1, keepdim=True), n, g['vh'])   # test29: p = 0 (measure zero) -> any direction
    q = torch.cat((E[:, None], p[:, None] * torch.einsum('bij,bj->bi', g['B'], n)), -1)
    pj = torch.einsum('bij,bj->bi', brc.boost_matrix(Rj, Mj), q)
    inside = (m >= g['m_lo'] - 1e-12) & (m <= g['m_hi'] + 1e-12) & (Ehi >= Elo - 1e-12) & (om >= -1e-9) & (op >= -1e-9)
    ok = inside & (g['w'] > 1e-12) & (p > 0) & torch.isfinite(pj).all(-1)
    logJ = torch.log(m) + torch.where(fixedE, torch.zeros_like(m), torch.log((Ehi - Elo).clamp_min(TINY))) - torch.log(wp)
    # cancellation-free kinetic bookkeeping for the next split: M_{j+1}^2 - lo^2 = 2 M_j (E_max - E)
    room = torch.where(fixedE, torch.zeros_like(E), (1 - yE) * (Ehi - Elo) + (g['Emax'] - Ehi).clamp_min(0))
    return dict(pj=pj, E=E, p=p, K=K, Elo=Elo, Ehi=Ehi, ok=ok, logJ_Ecth=logJ, cos_alpha=c, above=2 * Mj * room,
                **{k: g[k] for k in ('m_lo', 'm_hi', 'w')})


# ------------------------------------------------------------------ plain BRC step coordinates of one emission
def split_context(p, mask, st, j):
    """Per-row plain-split constants at split j (j: [N] long, j <= n-2) from a CM configuration p (chart order)."""
    rows = torch.arange(len(j))
    n = mask.sum(1)
    dep = n - 1
    R = recoils(p, mask)
    Rj = R[rows, j]
    Mj = mass_of(Rj)
    mj = st['m'][rows, j]
    lo_next = st['lo'][rows, j]
    last = j == n - 2
    var_dep = st['variable'][rows, dep]
    fixedE = last & ~var_dep
    an_next = torch.where(last, st['m_anchor'][rows, dep], st['an'][rows, j])
    kappa = ((Mj - mj - lo_next) * (Mj + mj + lo_next)) / (Mj + mj + lo_next)
    return dict(Rj=Rj, Mj=Mj, mj=mj, lo_next=lo_next, an_next=an_next, kappa=kappa, last=last, fixedE=fixedE,
                coded=~fixedE)


def plain_step(ctx, pj, above=None):
    """(z_j, u_j, phi_j) of an emission p_j at a split (BRC conventions; z only where coded). ``above``
    (= M_{j+1}^2 - lo^2) may be supplied cancellation-free by the emitting chart."""
    E, pv, _, _ = rest_view(ctx['Rj'], ctx['Mj'], pj)
    pstar = pv.norm(dim=-1)
    n = pv / pstar.clamp_min(TINY)[:, None]
    u, phi = mercator_from_direction(n)
    w = brc.mass_window(ctx['kappa'], ctx['lo_next'], ctx['an_next'])
    if above is None:
        up = 2 * ctx['Mj'] * pstar.square() / (E + ctx['mj'])
        above = w['span'] - up
    else:
        up = w['span'] - above
    z, ok = brc.above_up_to_coord(above, up, w, ctx['coded'])
    return dict(z=z, u=u, phi=phi, n=n, ok=ok | ~ctx['coded'], above=above, w=w, E=E, pstar=pstar)


def dabove_dz(z, w):
    """d(M_next^2)/dz of BRC's anchored map (closed form; main and tail branches)."""
    d, S, Wm, tail = w['d'], w['S'], w['Wm'], w['tail']
    z0 = brc._lg(d, tail & (d > 0)) - brc._lg(Wm, Wm > 0)
    kap = S * (1 / torch.where(tail, d, torch.ones_like(d)) + 1 / torch.where(Wm > 0, Wm, torch.ones_like(Wm)))
    use_tail = tail & (z < z0)
    main = (Wm + d) * torch.sigmoid(z) * torch.sigmoid(-z)
    above_tail = S * torch.exp(torch.where(use_tail, (z - z0) / torch.where(kap > 0, kap, torch.ones_like(kap)), torch.zeros_like(z)))
    return torch.where(use_tail, above_tail / torch.where(kap > 0, kap, torch.ones_like(kap)), main)


def plain_state(p, masses, mask, W, fixed, lower, variable, reference):
    e = brc.encode(p, masses, mask, W, fixed, lower, variable, reference)
    return e


def replace_split(state, mask, variable, j, step):
    """Copy of a brc.encode state with split j's coordinates replaced by ``step`` (from plain_step)."""
    rows = torch.arange(len(j))
    n = mask.sum(1)
    dep = n - 1
    radial = state['radial'].clone(); mc = state['mass_coordinate'].clone(); direction = state['direction'].clone()
    var_dep = (variable & mask)[rows, dep]
    inner = j <= n - 3
    jr = j.clamp_max(radial.shape[1] - 1)
    radial[rows[inner], jr[inner]] = step['z'][inner]
    lastv = (j == n - 2) & var_dep
    mc[rows[lastv], dep[lastv]] = step['z'][lastv]
    direction[rows, j] = step['n']
    return dict(radial=radial, mass_coordinate=mc, direction=direction)


# ====================================================================== design (a): composite pair node, mass first
def node_maps(mask, a, b):
    """Reduced order: positions r < b map to slot r (r == a holds the composite), r >= b to slot r + 1."""
    B, M = mask.shape
    idx = torch.arange(M)[None].expand(B, -1)
    src = torch.where(idx >= b[:, None], idx + 1, idx).clamp_max(M - 1)
    n = mask.sum(1)
    mask_r = idx < (n - 1)[:, None]
    return src, mask_r


def node_window(st, mask, W, a, b):
    rows = torch.arange(len(a))
    ma, mb = st['m'][rows, a], st['m'][rows, b]
    lo = ma + mb
    hi = W - (st['m_min'].masked_fill(~mask, 0).sum(1) - ma - mb)
    return lo, hi


def node_reduced_masses(fixed, lower, variable, reference, mask, a, b, MC):
    src, mask_r = node_maps(mask, a, b)
    rows = torch.arange(len(a))
    g = lambda x: torch.gather(x, 1, src)
    fr, lr, vr, rr = g(fixed), g(lower), g(variable.long()).bool(), g(reference)
    fr[rows, a] = MC; lr[rows, a] = MC; rr[rows, a] = MC; vr[rows, a] = False
    return fr.masked_fill(~mask_r, 0), lr.masked_fill(~mask_r, 0), vr & mask_r, rr.masked_fill(~mask_r, 0), src, mask_r


def node_encode(p, masses, mask, W, fixed, lower, variable, reference, a, b):
    rows = torch.arange(len(a))
    st = setup(fixed, lower, variable, reference, mask)
    C = p[rows, a] + p[rows, b]
    MC = mass_of(C)
    fr, lr, vr, rr, src, mask_r = node_reduced_masses(fixed, lower, variable, reference, mask, a, b, MC)
    pr = torch.gather(p, 1, src[..., None].expand(-1, -1, 4)).clone()
    pr[rows, a] = C
    pr = pr.masked_fill(~mask_r[..., None], 0)
    mr = torch.gather(masses, 1, src).clone(); mr[rows, a] = MC; mr = mr.masked_fill(~mask_r, 0)
    red = brc.encode(pr, mr, mask_r, W, fr, lr, vr, rr)
    lo, hi = node_window(st, mask, W, a, b)
    x = (MC - lo) / (hi - lo)
    yC = torch.log(x) - torch.log1p(-x)
    Ea, pa, _, _ = rest_view(C, MC, p[rows, a])
    nD = pa / pa.norm(dim=-1, keepdim=True)
    uD, phiD = mercator_from_direction(nD)
    return dict(yC=yC, MC=MC, red=red, uD=uD, phiD=phiD, nD=nD, lo=lo, hi=hi, mask_r=mask_r, src=src,
                valid=red['valid'] & torch.isfinite(yC) & (x > 0) & (x < 1))


def two_body_pstar(M, m1, m2):
    return ((M - m1 - m2) * (M + m1 + m2) * (M - m1 + m2) * (M + m1 - m2)).clamp_min(0).sqrt() / (2 * M)


def node_decode(yC, radial_r, direction_r, mcoord_r, nD, fixed, lower, variable, reference, mask, P, basis, W, a, b):
    rows = torch.arange(len(a))
    st = setup(fixed, lower, variable, reference, mask)
    lo, hi = node_window(st, mask, W, a, b)
    MC = lo + (hi - lo) * torch.sigmoid(yC)
    fr, lr, vr, rr, src, mask_r = node_reduced_masses(fixed, lower, variable, reference, mask, a, b, MC)
    out = brc.decode(radial_r, direction_r, mcoord_r, fr, lr, vr, mask_r, P, basis, reference_mass=rr)
    pr = out['p4_cm']
    C = pr[rows, a]
    MCd = mass_of(C)
    ma, mb = st['m'][rows, a], st['m'][rows, b]
    ps = two_body_pstar(MC, ma, mb)
    Ea = (ma * ma + ps * ps).sqrt()
    BC = brc.frame(C, MC)
    nv = torch.einsum('bij,bj->bi', BC, nD / nD.norm(dim=-1, keepdim=True))
    LC = brc.boost_matrix(C, MC)
    pa = torch.einsum('bij,bj->bi', LC, torch.cat((Ea[:, None], ps[:, None] * nv), -1))
    pb = torch.einsum('bij,bj->bi', LC, torch.cat(((MC - Ea)[:, None], -ps[:, None] * nv), -1))
    B_, M_ = mask.shape
    full = torch.zeros(B_, M_, 4, dtype=pr.dtype)
    # scatter-add reduced positions back (masked positions add zero; the composite slot is overwritten below)
    full = full.scatter_add(1, src[..., None].expand(-1, -1, 4), pr.masked_fill(~mask_r[..., None], 0))
    full[rows, a] = pa
    full[rows, b] = pb
    full = full.masked_fill(~mask[..., None], 0)
    closure_cm = (full.sum(1) - torch.cat((W[:, None], torch.zeros(B_, 3, dtype=W.dtype)), -1)).abs().amax(1)
    lab = lab_from_cm(full, P, basis).masked_fill(~mask[..., None], 0)
    closure_lab = (lab.sum(1) - P).abs().amax(1)
    valid = out['valid'] & torch.isfinite(full).all((1, 2)) & (MC > lo) & (ps > 0)
    return dict(p_cm=full, lab=lab, MC=MC, MC_decoded=MCd, valid=valid, closure_cm=closure_cm, closure_lab=closure_lab,
                red_out=out, lo=lo, hi=hi)


# ============================================================================== phase-space densities (Jacobians)
def chart_log_rho(p, mask, st, z_coded, u):
    """log of prod_splits (p*_i/M_i) cosh^-2(u_i) prod_coded |dM_{i+1}^2/dz_i| for a cascade in chart order.
    z_coded [B, M] per split (steps_from_state layout), u [B, M] Mercator polar per split."""
    B, M = mask.shape
    n = mask.sum(1)
    R = recoils(p, mask)
    out = torch.zeros(B, dtype=p.dtype)
    for j in range(int(n.max()) - 1):
        act = j <= n - 2
        if not bool(act.any()):
            continue
        jj = torch.full((B,), j, dtype=torch.long)
        ctx = split_context(p, mask, st, jj)
        step = plain_step(ctx, p[:, j])
        term = torch.log(step['pstar'].clamp_min(TINY)) - torch.log(ctx['Mj']) - 2 * torch.log(torch.cosh(u[:, j]))
        dA = dabove_dz(z_coded[:, j], step['w'])
        term = term + torch.where(ctx['coded'], torch.log(dA.clamp_min(TINY)), torch.zeros_like(term))
        out = out + torch.where(act, term, torch.zeros_like(term))
    return out


def observables_lab(lab, mask, beam, lep_slot):
    rows = torch.arange(len(lab))
    pl = lab[rows, lep_slot]
    qv = beam - pl
    Q2 = qv[:, 1:].square().sum(-1) - qv[:, 0].square()
    MN = 0.9382720813
    W2 = MN ** 2 + 2 * MN * qv[:, 0] - Q2
    return Q2, W2
