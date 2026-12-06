"""Test 23 (2026-10-26): ``brc_trans`` -- the beam-referenced rest-frame cascade (Test 22 design A), with optional
pair nodes (Test 22 design C).

Order. The PACKED slot order (independent slots in descending CM-momentum rank, the dependent identity last); for
pair-node rows the caller has permuted the slots so that the node pair occupies positions (s, s+1) (``s_pair``).
Split i (0-based) takes the remaining system R_i (R_0 = (W, 0)) to packed slot i plus R_{i+1}; R_{n-1} IS the
dependent. Every emission is parametrised in the REST FRAME of R_i (pure boost from the CM chart frame):

  radial[:, i]   (i <= n-3)  anchored coordinate of v = M_{i+1}^2 in its exact window [lo_{i+1}^2, (M_i - m_i)^2]
                             (peel_abs's anchored map written in v; cancellation-free kinetic-room bookkeeping
                             kappa_i = M_i - lo_i, span = kappa (kappa + 2 lo_{i+1}))
  mass_coordinate[dep]       the same coordinate for a variable dependent at the last split (fixed dependent: none)
  direction[:, i] (i <= n-2) unit vector of slot i in R_i's rest frame, in the basis e_z = beam direction seen from
                             R_i (massless projectile: axis (1, 0, 0, 1) of the CM chart frame), e_x = the CM chart x
                             axis carried into R_i's frame by the pure boost and projected orthogonal to e_z
                             (fallback y); evolved as Mercator (u, phi) like the control.
Every finite coordinate decodes to an on-shell event with every recoil mass inside its declared support; the
dependent is the boosted rest-frame recoil (closure to float64 rounding, positive energy).
Pair node at s: radial[:, s] = plain logit of e_C = M_C - m_s - m_{s+1} in (0, kappa_s); radial[:, s+1] (or the
dependent's mass coordinate if s+1 = n-2) = the recoil R' = R_s - C in [lo(R'), M_s - M_C]; direction[:, s] = C in
R_s's frame; direction[:, s+1] = slot s in C's rest frame (slot s+1 back to back).
State keys, masks, base draws and network I/O are those of ``peel_abs_trans``.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from nutmeg.data import full_event_cm_phase_space as geometry
from nutmeg.data.ordered_cm_phase_space import boost_from_rest_frame

CHART = "brc_trans"
DELTA_GEV = 0.05
ANCHOR_CLAMP = 0.5
TAIL_EPS_GEV = 1.0e-9
CROSS_FLOOR = 1.0e-9
LAMBDA_T = 0.1   # GeV^2, linear-in-t polar coordinate scale (Test 21 'tlin')


def m2(p: Tensor) -> Tensor:
    return p[..., 0].square() - p[..., 1:].square().sum(-1)


def boost_matrix(system: Tensor, mass: Tensor) -> Tensor:
    g = system[:, 0] / mass
    gb = system[:, 1:] / mass[:, None]
    top = torch.cat((g[:, None], gb), -1)[:, None, :]
    eye = torch.eye(3, device=system.device, dtype=system.dtype).expand(len(g), 3, 3)
    bottom = torch.cat((gb[:, :, None], eye + gb[:, :, None] * gb[:, None, :] / (1 + g)[:, None, None]), -1)
    return torch.cat((top, bottom), 1)


def inverse_boost_matrix(system: Tensor, mass: Tensor) -> Tensor:
    flip = torch.tensor([1.0, -1.0, -1.0, -1.0], device=system.device, dtype=system.dtype)
    return boost_matrix(system * flip, mass)


def suffix_mass(m: Tensor, slot_mask: Tensor) -> Tensor:
    mm = m.masked_fill(~slot_mask, 0)
    return mm.flip(1).cumsum(1).flip(1) - mm


def _lg(x, ok):
    return torch.where(ok, torch.where(ok, x, torch.ones_like(x)).log(), torch.zeros_like(x))


def frame(R: Tensor, M: Tensor):
    """Basis (columns e_x, e_y, e_z) of R's rest frame; e_z = beam direction (massless beam along +z)."""
    L = inverse_boost_matrix(R, M)
    axis = torch.zeros_like(R)
    axis[:, 0] = 1
    axis[:, 3] = 1
    a = torch.einsum('bij,bj->bi', L, axis)
    ez = a[:, 1:] / a[:, 1:].square().sum(-1, keepdim=True).clamp_min(1e-300).sqrt()
    X = L[:, 1:, 1]
    Y = L[:, 1:, 2]
    rx = X - (X * ez).sum(-1, keepdim=True) * ez
    ry = Y - (Y * ez).sum(-1, keepdim=True) * ez
    bad = rx.square().sum(-1, keepdim=True) < CROSS_FLOOR ** 2
    raw = torch.where(bad, ry, rx)
    ex = raw / raw.square().sum(-1, keepdim=True).sqrt()
    ey = torch.linalg.cross(ez, ex)
    return torch.stack((ex, ey, ez), -1)


def mass_window(kappa: Tensor, lo_next: Tensor, anchor: Tensor) -> dict:
    span = (kappa * (kappa + 2 * lo_next)).clamp_min(0)
    has_tail = (anchor - lo_next) > TAIL_EPS_GEV
    S_raw = ((anchor - lo_next) * (anchor + lo_next)).clamp_min(0)
    S = torch.where(has_tail, torch.where(S_raw > ANCHOR_CLAMP * span, ANCHOR_CLAMP * span, S_raw), torch.zeros_like(span))
    Wm = (span - S).clamp_min(0)
    D = 2 * anchor.clamp_min(1e-3) * DELTA_GEV
    d = torch.where(has_tail, torch.minimum(D, S), torch.zeros_like(S))
    tail = has_tail & (S > 0) & (d > 0)
    return dict(span=span, S=S, Wm=Wm, d=d, tail=tail, lo2=lo_next.square(), feasible=(span > 0) & (Wm > 0))


def above_up_to_coord(above, up, w, active):
    x = above - w['S']
    inside = active & w['feasible'] & (up > 0) & (above > 0) & ((x > 0) | w['tail'])
    main = x >= 0
    d, S, Wm = w['d'], w['S'], w['Wm']
    zm = _lg(x + d, inside & (x + d > 0)) - _lg(up, inside)
    z0 = _lg(d, inside & w['tail']) - _lg(Wm, inside)
    kap = S * (1 / torch.where(w['tail'], d, torch.ones_like(d)) + 1 / torch.where(Wm > 0, Wm, torch.ones_like(Wm)))
    zt = z0 + kap * (_lg(above, inside & w['tail'] & ~main) - _lg(S, inside & w['tail'] & ~main))
    z = torch.where(main | ~w['tail'], zm, zt)
    return torch.where(inside, z, torch.zeros_like(z)), inside


def coord_to_above_up(z, w):
    d, S, Wm, tail = w['d'], w['S'], w['Wm'], w['tail']
    z0 = _lg(d, tail & (d > 0)) - _lg(Wm, Wm > 0)
    up_main = (Wm + d) * torch.sigmoid(-z)
    above_main = S + Wm * torch.sigmoid(z) - d * torch.sigmoid(-z)
    kap = S * (1 / torch.where(tail, d, torch.ones_like(d)) + 1 / torch.where(Wm > 0, Wm, torch.ones_like(Wm)))
    use_tail = tail & (z < z0)
    arg = torch.where(use_tail, (z - z0) / torch.where(kap > 0, kap, torch.ones_like(kap)), torch.zeros_like(z))
    above_tail = S * torch.exp(arg)
    return torch.where(use_tail, above_tail, above_main), torch.where(use_tail, w['span'] - above_tail, up_main)


def two_body(M, m1, up):
    """Rest-frame energy and momentum of the emitted body: up = (M - m1)^2 - M'^2."""
    return m1 + up / (2 * M), (up * (up + 4 * M * m1)).clamp_min(0).sqrt() / (2 * M)


def anchor_masses(fixed, lower, variable, reference, slot_mask):
    m_min = torch.where(variable, lower, fixed).masked_fill(~slot_mask, 0)
    m_anchor = torch.where(variable, torch.maximum(reference, lower), fixed).masked_fill(~slot_mask, 0)
    return m_min, m_anchor


def steps_from_state(radial: Tensor, mass_coordinate: Tensor, slot_mask: Tensor, var_dep: Tensor) -> Tensor:
    """z per split [B, M]: radial[:, i] for i <= n-3; the dependent's mass coordinate at i = n-2 (variable)."""
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    dep = (n - 1).clamp_min(0)
    rows = torch.arange(B, device=slot_mask.device)
    z = radial.new_zeros(B, M)
    if radial.shape[1]:
        z[:, :radial.shape[1]] = radial
    last = (n - 2).clamp_min(0)
    zl = torch.where(var_dep & (n >= 2), mass_coordinate[rows, dep], z[rows, last])
    return z.scatter(1, last[:, None], zl[:, None])


def _setup(fixed_mass, mass_lower, variable, reference, slot_mask):
    variable = variable & slot_mask
    m_min, m_anchor = anchor_masses(fixed_mass, mass_lower, variable, reference, slot_mask)
    return variable, m_min, m_anchor, suffix_mass(m_min, slot_mask), suffix_mass(m_anchor, slot_mask)


def _no_pair(B, device):
    return torch.full((B,), -1, dtype=torch.long, device=device)


def decode(radial, direction, mass_coordinate, fixed_mass, mass_lower, mass_mask, slot_mask, P, basis, *,
           reference_mass, s_pair=None):
    """Exact endpoint (geometry.decode keys + split_ok / p4_unmasked). float64, autograd-safe. Chart order."""
    radial, direction, P, basis = (geometry.work(t) for t in (radial, direction, P, basis))
    dev = P.device
    slot_mask = slot_mask.to(dev).bool()
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    fixed, lower = geometry.work(fixed_mass).to(dev), geometry.work(mass_lower).to(dev)
    variable, m_min, m_anchor, lo, an = _setup(fixed, lower, mass_mask.to(dev).bool(), geometry.work(reference_mass).to(dev), slot_mask)
    s_pair = _no_pair(B, dev) if s_pair is None else s_pair.to(dev).long()
    one = n == 1
    var_dep = variable[rows, dep] & (n > 1)
    m = torch.where(variable, m_min, fixed).masked_fill(~slot_mask, 0)
    W2 = P[:, 0].square() - P[:, 1:].square().sum(-1)
    W = W2.clamp_min(0).sqrt()
    frame_ok = torch.isfinite(P).all(1) & (P[:, 0] > 0) & (W2 > 1e-12) & geometry.valid_basis(basis)
    W = torch.where(frame_ok, W, torch.ones_like(W))
    coord = geometry.work(mass_coordinate).to(dev)
    z_all = steps_from_state(radial, torch.where(torch.isfinite(coord), coord, torch.zeros_like(coord)), slot_mask, var_dep)
    finite_in = torch.isfinite(radial).all(1) & torch.isfinite(coord).all(1) & torch.isfinite(direction).all((1, 2))
    norms = direction.norm(dim=-1)
    masks = geometry.coordinate_masks(slot_mask)
    direction_ok = ((~masks['direction_mask']) | (norms > 1e-10)).all(1)
    unit = torch.where((norms[..., None] > 1e-10) & torch.isfinite(direction), direction,
                       torch.tensor([0.0, 0, 1], device=dev, dtype=direction.dtype))
    unit = unit / unit.square().sum(-1, keepdim=True).sqrt()
    kap0 = W - m_min.sum(1)
    threshold = kap0.abs() <= geometry.THRESHOLD
    out = P.new_zeros(B, M, 4)
    Pcm = torch.zeros(B, 4, device=dev, dtype=P.dtype)
    Pcm[:, 0] = W
    R = Pcm.clone()
    Mc = W.clone()
    kap = kap0.clone()
    ok = (kap0 > 0) | one | threshold
    split_ok = torch.ones(B, M, device=dev, dtype=torch.bool)
    recoil = P.new_zeros(B, M)
    Cvec = Pcm.clone(); MCs = W.clone(); eCs = torch.zeros_like(W)
    for i in range(max(int(n.max()) - 1, 0) if B else 0):
        act = (i < (n - 1)) & ~threshold
        last = i == (n - 2)
        isC = act & (s_pair == i)
        isD = act & (s_pair >= 0) & (s_pair == i - 1)
        good = act & ok
        Rs = torch.where(good[:, None], R, Pcm)
        Ms = torch.where(good, Mc, W)
        ks = torch.where(good, kap, kap0.abs().clamp_min(1e-3))
        mi = m[:, i]
        m2nd = m[:, i + 1] if i + 1 < M else m[:, i]
        eC = ks * torch.sigmoid(z_all[:, i])
        MC = mi + m2nd + eC
        memit = torch.where(isC, MC, mi)
        kC = torch.where(isC, ks * torch.sigmoid(-z_all[:, i]), ks)
        ip1 = min(i + 1, M - 1)
        lo_n = torch.where(isC, lo[:, ip1], lo[:, i])
        last_rec = isC & (i + 1 == n - 2)
        an_n = torch.where(last | last_rec, m_anchor[rows, dep], torch.where(isC, an[:, ip1], an[:, i]))
        w = mass_window(kC, lo_n, an_n)
        zr = torch.where(isC, z_all[:, ip1], z_all[:, i])
        codR = act & ~isD & ((~last & ~last_rec) | var_dep)
        above_c, up_c = coord_to_above_up(zr, w)
        mdep_f = fixed[rows, dep]
        up_f = kC * (kC + 2 * mdep_f)
        up = torch.where(codR, up_c, up_f)
        above = torch.where(codR, above_c, torch.zeros_like(up))
        emit = act & ~isD
        step_ok = ~emit | (torch.where(codR, w['feasible'] & (above > 0), kC > 0) & (up > 0) & torch.isfinite(up))
        step_ok &= ~isC | ((eC > 0) & (kC > 0))
        ok = ok & step_ok
        split_ok[:, i] = ok
        up = torch.where(emit & ok, up, torch.ones_like(up))
        Es, ps = two_body(Ms, memit, up)
        basis_r = frame(Rs, Ms)
        nv = torch.einsum('bij,bj->bi', basis_r, unit[:, i])
        Lb = boost_matrix(Rs, Ms)
        pcm = torch.einsum('bij,bj->bi', Lb, torch.cat((Es[:, None], ps[:, None] * nv), -1))
        Mn = torch.where(codR, (w['lo2'] + above).sqrt(), torch.where(last | last_rec, mdep_f, lo_n))
        Mn2 = torch.where(codR, w['lo2'] + above, Mn.square())
        Erec = ((kC + lo_n) * (Ms + memit) + Mn2) / (2 * Ms)
        rec = torch.einsum('bij,bj->bi', Lb, torch.cat((Erec[:, None], -ps[:, None] * nv), -1))
        out[:, i] = torch.where((emit & ~isC)[:, None], pcm, out[:, i])
        Cvec = torch.where(isC[:, None], pcm, Cvec); MCs = torch.where(isC, MC, MCs); eCs = torch.where(isC, eC, eCs)
        if i >= 1:
            mA, mB = m[:, i - 1], m[:, i]
            upD = eCs * (eCs + 2 * mB)
            EA, pA = two_body(MCs, mA, upD)
            Cs = torch.where(isD[:, None], Cvec, Pcm); MCd = torch.where(isD, MCs, W)
            bC = frame(Cs, MCd)
            nD = torch.einsum('bij,bj->bi', bC, unit[:, i])
            LC = boost_matrix(Cs, MCd)
            pa_ = torch.einsum('bij,bj->bi', LC, torch.cat((EA[:, None], pA[:, None] * nD), -1))
            EB = ((eCs + mB) * (MCs + mA) + mB.square()) / (2 * MCs)
            pb_ = torch.einsum('bij,bj->bi', LC, torch.cat((EB[:, None], -pA[:, None] * nD), -1))
            out[:, i - 1] = torch.where(isD[:, None], pa_, out[:, i - 1])
            out[:, i] = torch.where(isD[:, None], pb_, out[:, i])
        R = torch.where(emit[:, None], rec, R)
        recoil[:, i] = torch.where(emit, Mn, recoil[:, i])
        kap = torch.where(emit, torch.where(codR, above / (Mn + lo_n).clamp_min(1e-300), torch.zeros_like(kap)), kap)
        Mc = torch.where(emit, Mn, Mc)
        if i + 1 < M:
            split_ok[:, i + 1:] = ok[:, None]
    idx = torch.arange(M, device=dev)[None]
    depmask = slot_mask & (idx == dep[:, None])
    out = torch.where(depmask[..., None], R[:, None], out)
    out = torch.where((one[:, None] & depmask)[..., None], Pcm[:, None], out)
    # threshold rows: every slot exactly at rest (geometry.decode convention)
    rest = torch.cat((m[..., None], torch.zeros_like(out[..., 1:])), -1)
    rest = torch.where(depmask[..., None], torch.cat((m_min[..., None], torch.zeros_like(out[..., 1:])), -1), rest)
    out = torch.where((threshold[:, None] & slot_mask)[..., None], rest, out)
    out = out.masked_fill(~slot_mask[..., None], 0)
    md2 = m2(out[rows, dep])
    md = md2.clamp_min(0).sqrt()
    lower_d = m_min[rows, dep]
    tol = 1e-12 * (1 + out[rows, dep, 0]) ** 2
    dep_ok = threshold | ((out[rows, dep, 0] > 0) & torch.where(
        var_dep | (one & variable[rows, dep]), md2 >= lower_d.square() - tol, (md2 - fixed[rows, dep].square()).abs() <= tol + 1e-9 * fixed[rows, dep]))
    masses = torch.where(depmask, md[:, None], m)
    spatial_lab = torch.einsum('bij,bkj->bki', basis, out[..., 1:])
    lab = boost_from_rest_frame(torch.cat((out[..., :1], spatial_lab), -1), P).p4
    lab = lab.masked_fill(~slot_mask[..., None], 0)
    closure = lab.sum(1) - P
    closed = closure.abs().amax(1) <= geometry.ABS_TOL + geometry.REL_TOL * P.abs().amax(1)
    valid = frame_ok & finite_in & direction_ok & ok & dep_ok & closed & (n > 0) & torch.isfinite(lab).all((1, 2))
    return dict(p4=lab.masked_fill(~valid[:, None, None], 0), p4_unmasked=lab, p4_cm=out, masses=masses.masked_fill(~slot_mask, 0),
                valid=valid, closure=closure, threshold=threshold, radial_clipped=torch.zeros_like(masks['radial_mask']),
                mass_valid=torch.ones_like(valid), frame_valid=frame_ok, direction_valid=direction_ok, chart_feasible=ok,
                split_ok=split_ok, dependent_mass_valid=dep_ok, recoil_mass=recoil, scale=torch.ones_like(W))


def encode(p_cm, masses, slot_mask, W, fixed_mass, mass_lower, variable, reference, s_pair=None):
    """Chart coordinates of an exactly on-shell, closed CM configuration (chart order). float64; fail closed."""
    p = geometry.work(p_cm)
    dev = p.device
    slot_mask = slot_mask.to(dev).bool()
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    masses = geometry.work(masses).to(dev)
    W = geometry.work(W).to(dev)
    variable, m_min, m_anchor, lo, an = _setup(geometry.work(fixed_mass).to(dev), geometry.work(mass_lower).to(dev),
                                               variable.to(dev).bool(), geometry.work(reference).to(dev), slot_mask)
    s_pair = _no_pair(B, dev) if s_pair is None else s_pair.to(dev).long()
    var_dep = variable[rows, dep] & (n > 1)
    Pcm = torch.zeros(B, 4, dtype=p.dtype, device=dev)
    Pcm[:, 0] = W
    kap0 = W - m_min.sum(1)
    threshold = kap0.abs() <= geometry.THRESHOLD
    z = p.new_zeros(B, M)
    direction = p.new_zeros(B, M, 3)
    direction[..., 2] = 1
    coded = torch.zeros(B, M, dtype=torch.bool, device=dev)
    okall = torch.ones(B, dtype=torch.bool, device=dev)
    R = Pcm.clone(); Mc = W.clone(); kap = kap0.clone()
    pend = None
    for i in range(max(int(n.max()) - 1, 0) if B else 0):
        act = (i < (n - 1)) & ~threshold
        last = i == (n - 2)
        isC = act & (s_pair == i)
        isD = act & (s_pair >= 0) & (s_pair == i - 1)
        m = masses[:, i]
        ip1 = min(i + 1, M - 1)
        mC_min = masses[:, i] + masses[:, ip1]
        pC = p[:, i] + p[:, ip1]
        Rs = torch.where(act[:, None], R, Pcm); Ms = torch.where(act, Mc, W); ks = kap
        L = inverse_boost_matrix(Rs, Ms)
        pe = torch.where(isC[:, None], pC, p[:, i])
        ps = torch.einsum('bij,bj->bi', L, pe)
        pstar = ps[:, 1:].norm(dim=-1)
        MCtrue = m2(pC).clamp_min(1e-300).sqrt()
        LC = inverse_boost_matrix(torch.where(isC[:, None], pC, Pcm), torch.where(isC, MCtrue, W))
        q = torch.einsum('bij,bj->bi', LC, p[:, i])
        qs = q[:, 1:].norm(dim=-1)
        m2nd = masses[:, ip1]
        eC = qs.square() / ((m.square() + qs.square()).sqrt() + m) + qs.square() / ((m2nd.square() + qs.square()).sqrt() + m2nd)
        MC = mC_min + eC
        memit = torch.where(isC, MC, m)
        Es = (memit.square() + pstar.square()).sqrt()
        basis_r = frame(Rs, Ms)
        nloc = torch.einsum('bji,bj->bi', basis_r, ps[:, 1:] / pstar.clamp_min(1e-300)[:, None])
        okall &= ~(act & ~isD & (pstar <= 1e-12))
        up = 2 * Ms * pstar.square() / (Es + memit)
        zC = torch.log(eC.clamp_min(1e-300)) - torch.log((ks - eC).clamp_min(1e-300))
        kC = torch.where(isC, ks - eC, ks)
        lo_n = torch.where(isC, lo[:, ip1], lo[:, i])
        last_rec = isC & (i + 1 == n - 2)
        an_n = torch.where(last | last_rec, m_anchor[rows, dep], torch.where(isC, an[:, ip1], an[:, i]))
        w = mass_window(kC, lo_n, an_n)
        above = w['span'] - up
        codR = act & ~isD & ((~last & ~last_rec) | var_dep)
        zi, ok = above_up_to_coord(above, up, w, codR)
        okall &= ~(codR & ~ok) & ~(isC & ((eC <= 0) | (eC >= ks)))
        if pend is not None:
            direction[:, i] = torch.where(isD[:, None], pend, direction[:, i])
        normal = act & ~isD
        z[:, i] = torch.where(isC, zC, torch.where(normal & codR, zi, z[:, i]))
        coded[:, i] = isC | (normal & codR)
        if i + 1 < M:
            z[:, i + 1] = torch.where(isC & codR, zi, z[:, i + 1])
            coded[:, i + 1] = coded[:, i + 1] | (isC & codR)
            bC = frame(torch.where(isC[:, None], pC, Pcm), torch.where(isC, MC, W))
            nD = torch.einsum('bji,bj->bi', bC, q[:, 1:] / qs.clamp_min(1e-300)[:, None])
            okall &= ~(isC & (qs <= 1e-12))
            pend = nD
        direction[:, i] = torch.where(normal[:, None], nloc, direction[:, i])
        Mn = (w['lo2'] + above.clamp_min(0)).sqrt()
        upd = act & ~isD
        R = torch.where(upd[:, None], R - pe, R)
        kap = torch.where(upd, above.clamp_min(0) / (Mn + lo_n).clamp_min(1e-300), kap)
        Mc = torch.where(upd, Mn, Mc)
    masks = geometry.coordinate_masks(slot_mask)
    radial_mask = masks['radial_mask'] & ~threshold[:, None]
    direction_mask = masks['direction_mask'] & ~threshold[:, None]
    mass_mask = variable & (n > 1)[:, None] & ~threshold[:, None]
    radial = z[:, :max(M - 2, 0)].masked_fill(~radial_mask, 0)
    mass_coordinate = p.new_zeros(B, M)
    last_idx = (n - 2).clamp_min(0)
    mass_coordinate[rows, dep] = torch.where(var_dep & ~threshold, z[rows, last_idx], mass_coordinate[rows, dep])
    valid = okall & torch.isfinite(z).all(1) & torch.isfinite(direction).all((1, 2))
    return dict(radial=radial, mass_coordinate=mass_coordinate.masked_fill(~mass_mask, 0),
                direction=torch.where(direction_mask[..., None], direction, torch.tensor([0.0, 0, 1], dtype=p.dtype, device=dev)),
                valid=valid, threshold=threshold, radial_mask=radial_mask, direction_mask=direction_mask, mass_mask=mass_mask)


def targets(target: dict, reference_mass: Tensor) -> dict:
    """Exact float64 BRC targets of (possibly node-permuted) packed truth slots; fail closed (no clipping)."""
    from . import full_event_cm_peel as peel
    proj = peel.project_truth(target["p4"], target["masses"], target["slot_mask"], target["P"], target["basis"])
    if not bool(proj["converged"].all()):
        bad = (~proj["converged"]).nonzero().flatten().tolist()
        raise ValueError(f"truth on-shell projection did not converge in rows {bad[:16]}")
    s_pair = target.get("brc_s_pair")
    coded = encode(proj["p4_cm"], target["masses"], target["slot_mask"], proj["W"], target["fixed_mass"],
                   target["mass_lower"], target["variable"], reference_mass, s_pair=s_pair)
    if not bool(coded["valid"].all()):
        bad = (~coded["valid"]).nonzero().flatten().tolist()
        raise ValueError(f"brc boundary (zero split momentum) in rows {bad[:16]}; no clipping")
    like = target["radial"]
    north = torch.zeros_like(coded["direction"])
    north[..., 2] = 1
    dm = target["direction_mask"].to(coded["direction"].device)
    direction = torch.where(dm[..., None], coded["direction"], north)
    return dict(target, radial=coded["radial"].to(like).masked_fill(~target["radial_mask"], 0),
                direction=direction.to(target["direction"]),
                mass_coordinate=coded["mass_coordinate"].to(target["mass_coordinate"]).masked_fill(~target["mass_mask"], 0),
                peel_chart=True, peel_kind="brc", peel_reference_mass=reference_mass)


def velocity_geometry(outputs, batch, scales, state=None):
    """Q2/W2 covectors through the BRC decode (autograd) w.r.t. the control's keys (peel_abs pattern)."""
    from .full_event_cm_q2_velocity import KEYS, MASKS, NUCLEON_MASS_GEV

    target = outputs["target"]
    source_state = outputs["state"] if state is None else state
    with torch.enable_grad():
        st = {k: source_state[k].detach().double().requires_grad_(True) for k in KEYS}
        decoded = decode(st["radial"], st["direction"], st["mass_coordinate"], target["fixed_mass"].detach(),
                         target["mass_lower"].detach(), target["variable"], target["slot_mask"], target["P"].detach(),
                         target["basis"].detach(), reference_mass=target["peel_reference_mass"],
                         s_pair=target.get("brc_s_pair"))
        rows = torch.arange(len(st["direction"]), device=st["direction"].device)
        source = target["source_index"]
        packed_pdg = batch["final_pdg"].gather(1, source.clamp_min(0)).abs()
        projectile = batch["initial_pdg"][rows, batch["projectile_index"]].abs()
        family = ((packed_pdg + 1) // 2 == ((projectile + 1) // 2)[:, None])
        selected = family & (source >= 0) & target["slot_mask"] & ((projectile >= 11) & (projectile <= 16))[:, None]
        eligible = selected.sum(1) == 1
        index = selected.long().argmax(1)
        feasible = decoded["split_ok"][rows, index] & decoded["frame_valid"]
        infeasible = eligible & ~feasible
        eligible = eligible & feasible
        incoming = batch["initial_p4"][rows, batch["projectile_index"]].detach().double()
        transfer = incoming - decoded["p4_unmasked"][rows, index]
        q2 = transfer[:, 1:].square().sum(1) - transfer[:, 0].square()
        w2 = NUCLEON_MASS_GEV ** 2 + 2 * NUCLEON_MASS_GEV * transfer[:, 0] - q2
        observables = {"Q2": q2, "W2": w2}
        jacobians = {}
        for i, (name, scale) in enumerate(scales.items()):
            score = torch.asinh(torch.where(eligible, observables[name], torch.zeros_like(q2)) / scale)
            if not bool(torch.isfinite(score).all()):
                raise ValueError(f"nonfinite {name} brc velocity observable")
            grads = torch.autograd.grad(score.masked_fill(~eligible, 0).sum(), tuple(st.values()),
                                        retain_graph=i + 1 < len(scales))
            jac = {}
            for key, grad in zip(KEYS, grads):
                mask = target[MASKS[key]]
                if key == "direction":
                    mask = mask[..., None]
                if not bool(torch.isfinite(grad).all()):
                    bad = (~torch.isfinite(grad)).flatten(1).any(1).nonzero().flatten().tolist()
                    raise ValueError(f"nonfinite {name} brc velocity Jacobian {key}, rows {bad[:16]}")
                jac[key] = grad.detach().masked_fill(~mask, 0)
            jacobians[name] = jac
    return jacobians, dict(eligible=eligible, current_Q2=q2.detach(), current_W2=w2.detach(), selected_index=index,
                           aux_infeasible=infeasible)


# ------------------------------------------------------------------------------------- Stage-A block scalars
def tlin_from_u(u: Tensor, Y: Tensor) -> Tensor:
    """Linear-in-t polar coordinate (Test 21 'tlin'): c = log y + y - log(1 - y/Y), y = (t_max - t)/LAMBDA_T,
    with cos(theta*) = -tanh(u): y = Y sigmoid(2u), so c = log Y + 2u + Y sigmoid(2u)."""
    return torch.log(Y) + 2 * u + Y * torch.sigmoid(2 * u)


def u_from_tlin(c: Tensor, Y: Tensor, iters: int = 90) -> Tensor:
    g = (c - torch.log(Y)).double()
    Yd = Y.double()
    lo = torch.full_like(g, -400.0); hi = torch.full_like(g, 400.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = 2 * mid + Yd * torch.sigmoid(2 * mid) - g
        lo = torch.where(f < 0, mid, lo); hi = torch.where(f < 0, hi, mid)
    return (0.5 * (lo + hi)).to(c.dtype)


def block_scalars(z: Tensor, u: Tensor, fixed_mass, mass_lower, variable, reference, slot_mask, W, kmag, s_pair=None,
                  upto=None):
    """Boost-free scalar recursion of the cascade from block values only (Stage A): per split i the parent mass M_i,
    its kinetic room kappa_i, the beam energy seen from R_i (= |k*|, massless), the emitted body's rest-frame momentum
    p_i* (from z_i) and Y_i = 4 |k*| p_i* / LAMBDA_T (non-node splits). z [B, M] per split (steps_from_state layout),
    u [B, M] Mercator polar per split. float64; no gradients needed."""
    dev = slot_mask.device
    slot_mask = slot_mask.bool()
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    z, u = z.double(), u.double()
    variable, m_min, m_anchor, lo, an = _setup(fixed_mass.double(), mass_lower.double(), variable.bool(), reference.double(), slot_mask)
    m = torch.where(variable, m_min, fixed_mass.double()).masked_fill(~slot_mask, 0)
    var_dep = variable[rows, dep] & (n > 1)
    s_pair = _no_pair(B, dev) if s_pair is None else s_pair.long()
    W = W.double()
    Mc = W.clone(); kap = W - m_min.sum(1)
    kR = kmag.double() * W
    out = {k: torch.zeros(B, M, dtype=torch.float64, device=dev) for k in ('M', 'kappa', 'Ek', 'pstar', 'Y')}
    stop = max(int(n.max()) - 1, 0) if B else 0
    if upto is not None:
        stop = min(stop, int(upto))
    for i in range(stop):
        act = i < (n - 1)
        last = i == (n - 2)
        isC = act & (s_pair == i)
        isD = act & (s_pair >= 0) & (s_pair == i - 1)
        mi = m[:, i]
        ip1 = min(i + 1, M - 1)
        m2nd = m[:, ip1]
        Ms, ks = Mc, kap.clamp_min(0)
        Ek = (kR / Ms.clamp_min(1e-300)).clamp_min(0)
        out['M'][:, i] = Ms; out['kappa'][:, i] = ks; out['Ek'][:, i] = Ek
        eC = ks * torch.sigmoid(z[:, i])
        memit = torch.where(isC, mi + m2nd + eC, mi)
        kC = torch.where(isC, ks * torch.sigmoid(-z[:, i]), ks)
        lo_n = torch.where(isC, lo[:, ip1], lo[:, i])
        last_rec = isC & (i + 1 == n - 2)
        an_n = torch.where(last | last_rec, m_anchor[rows, dep], torch.where(isC, an[:, ip1], an[:, i]))
        w = mass_window(kC, lo_n, an_n)
        zr = torch.where(isC, z[:, ip1], z[:, i])
        codR = act & ~isD & ((~last & ~last_rec) | var_dep)
        above_c, up_c = coord_to_above_up(zr, w)
        up = torch.where(codR, up_c, kC * (kC + 2 * fixed_mass.double()[rows, dep]))
        above = torch.where(codR, above_c, torch.zeros_like(up))
        up = up.clamp_min(1e-300)
        Es, ps = two_body(Ms, memit, up)
        out['pstar'][:, i] = torch.where(act & ~isD, ps, out['pstar'][:, i])
        out['Y'][:, i] = torch.where(act & ~isD, (4 * Ek * ps / LAMBDA_T).clamp_min(1e-300), out['Y'][:, i])
        cth = -torch.tanh(u[:, i])
        kp = Ek * (Es - ps * cth)              # k.p of the emitted body (massless beam: |k*| = E_k*)
        Mn = torch.where(codR, (w['lo2'] + above).sqrt(), torch.where(last | last_rec, fixed_mass.double()[rows, dep], lo_n))
        emit = act & ~isD
        kR = torch.where(emit, kR - kp, kR)
        kap = torch.where(emit, torch.where(codR, above / (Mn + lo_n).clamp_min(1e-300), torch.zeros_like(kap)), kap)
        Mc = torch.where(emit, Mn, Mc)
        if bool(isD.any()):
            # the internal-decay split of a pair node: frame features of the node's parent split (they must not depend
            # on the node recoil's own coordinate z_{s+1}, which is drawn at this split)
            for key_ in ('M', 'kappa', 'Ek'):
                out[key_][:, i] = torch.where(isD, out[key_][:, i - 1], out[key_][:, i])
    return out
