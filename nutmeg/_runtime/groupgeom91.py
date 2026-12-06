"""K91 composite-group geometry used by all class-first builders."""
from __future__ import annotations

from functools import partial

import torch

import chart91 as H
import geom91 as G

_xs_distances = H.bounded_distances


def bit_counts(m, rows, bits, M, GO):
    members = GO.bits_to_mask(bits, M)
    mm = m[rows, :M] > 0
    return (mm & members).sum(1), (~mm & members).sum(1)


def group_mass(p, m, mask):
    excess, mass = H.mass_excess(G.sum_internal_kmm(G.pair_kmm_matrix(p, m, mask)),
                                 torch.where(mask, m, 0.0).sum(-1))
    return excess, mass


def split_geometry(R, q, m_o, lo, A, rest_kind, m_rest, kmag, W, *,
                   scales, fiber=None, parent_mass=None, stable_above=None, object_rest_excess=None, stable_up=None):
    from geo59 import REST_FREE, REST_VARDEP

    Mtrue = G.P.mass_of(R) if parent_mass is None else parent_mass
    physical = Mtrue > 0
    neutral = torch.zeros_like(R)
    neutral[:, 0] = 1
    R = torch.where(physical[:, None], R, neutral)
    M = torch.where(physical, Mtrue, 1.0)
    E, v, L, Bas = G.P.rest_view(R, M, q)
    boost_ps = v.norm(dim=-1)
    free = rest_kind == REST_FREE
    hp = rest_kind == REST_VARDEP
    zpres = free | hp
    kap = M - m_o - lo
    up = 2 * M * boost_ps.square() / (E + m_o).clamp_min(G.TINY)
    if object_rest_excess is not None:
        stable_next = (lo.square() + stable_above.clamp_min(0)).sqrt()
        next_gap = stable_above / (stable_next + lo).clamp_min(G.TINY)
        kap = object_rest_excess + torch.where(zpres, next_gap, 0.0)
    span = kap * (kap + 2 * lo)
    if object_rest_excess is not None:
        recoil_mass = torch.where(zpres, stable_next, m_rest)
        ps = H.pstar(object_rest_excess, m_o, recoil_mass)
        up = 2 * M * (ps / (torch.hypot(ps, m_o) + m_o).clamp_min(G.TINY)) * ps
    elif stable_up is not None:
        up = stable_up
    above = span - up
    if stable_above is not None:
        above = torch.where(up < span / 2, above, stable_above)
        up = torch.where(up < span / 2, up, span - above)
    Mnext = torch.where(zpres, (lo.square() + above.clamp_min(0)).sqrt(), m_rest)
    _, ps_free = G.brc.two_body(M, m_o, up.clamp_min(0))
    ps = torch.where(zpres, ps_free, H.pstar(kap, m_o, m_rest))
    ps_ratio = torch.where(zpres, ps / M, H.pstar_over_mass(kap, m_o, m_rest))
    u, phi = G.P.mercator_from_direction(v / boost_ps.clamp_min(G.TINY)[:, None])
    kR = G.kdot91(kmag, R, M)
    Ek = kR / M
    Y = (4 * kR * ps_ratio / G.G.LAM).clamp_min(G.TINY)
    if fiber is None:
        fiber = torch.zeros_like(M)
    coords, jac, rok = G.split_coordinates(
        M, m_o, lo, A, kap, above, up, Mnext, u, Y, free, hp, fiber, scales)
    rho = ps_ratio.log() + torch.where(zpres, Mnext.log(), -torch.full_like(M, 2).log())
    _, jc, _, _ = H.polar(u, Y, scales['e'])
    base = rho - jc
    rho = rho - jac
    Ptot = torch.zeros_like(R)
    Ptot[:, 0] = W
    refp, refr = G.G.ref_dir(L, Bas, Ptot)
    physical &= (ps > 0) & torch.isfinite(u) & torch.isfinite(refp) & torch.isfinite(refr)
    ok = physical & rok & torch.isfinite(rho)
    xi_phys = (lo - A) + above / (Mnext + lo).clamp_min(G.TINY)
    return dict(xi_phys=xi_phys, u=u, phi=phi, logY=Y.log(), Ek=Ek, ps=ps, logrho=rho, logrho_base=base, ref_phi=refp,
                ref_rho=refr, kap=kap, Mnext=Mnext, M=Mtrue, ok=ok, zpres=zpres, hp=hp, lo=lo, A=A,
                rem_ok=physical & (above > 0) & (up > 0) & (kap > 0) & torch.isfinite(base), **coords)


def term_fields(rc, tb, tj, kind, sysb, sysdep, objb, restb, restdep, depth, Sb, Mb, *, scales):
    import bld59 as B59
    GO, CM = B59.GO, B59.CM
    p, m = rc['p'], rc['m']
    R = GO.sum_p(p, tb, sysb, Mb) + sysdep.to(p.dtype)[:, None] * rc['pdep'][tb]
    q = GO.sum_p(p, tb, objb, Mb)
    comp = (kind == CM.K_OT) | (kind == CM.K_SOT)
    px, mx = p[tb, :Mb], m[tb, :Mb]
    slots = torch.arange(Mb, device=p.device)[None]
    dep_slot = slots == rc['dep'][tb, None]
    vd = rc['var_dep'][tb]
    actual_m = torch.where(vd[:, None] & dep_slot, G.P.mass_of(px), mx)
    obj_mask = GO.bits_to_mask(objb, Mb)
    xs_raw, mo = group_mass(px, actual_m, obj_mask)
    m_o = torch.where(comp, mo, m[tb, tj])
    sys_mask = GO.bits_to_mask(sysb, Mb) | (sysdep[:, None] & dep_slot)
    sys_excess, M = group_mass(px, actual_m, sys_mask)
    rest_mask = GO.bits_to_mask(restb, Mb) | (restdep[:, None] & dep_slot)
    rest_actual_mass = torch.where(rest_mask, actual_m, 0.0).sum(-1)
    rest_kmm = G.sum_internal_kmm(G.pair_kmm_matrix(px, actual_m, rest_mask))
    nrest = GO.popcount(restb, Mb)
    srest = GO.sum_m(m, tb, restb, Mb)
    lo = srest + restdep.to(p.dtype) * rc['mdep'][tb]
    A = srest + restdep.to(p.dtype) * rc['adep'][tb]
    stable_above = (rest_actual_mass - lo) * (rest_actual_mass + lo) + 2 * rest_kmm
    single = (nrest == 1) & ~restdep
    deponly = (nrest == 0) & restdep
    rk = torch.where(deponly, torch.where(vd, GO.REST_VARDEP, GO.REST_FIXED),
                     torch.where(single, GO.REST_FIXED, GO.REST_FREE))
    m_rest = torch.where(deponly, rc['mdep'][tb], srest)
    km, k0 = bit_counts(m, tb, restb, Mb, GO)
    km = km + (restdep & (rc['mdep'][tb] > 0))
    k0 = k0 + (restdep & (rc['mdep'][tb] == 0))
    variable = vd & restdep
    fiber = G.above_fiber(G.rest_fiber(km, k0, variable, rc['mdep'][tb]).to(m), lo)
    recoil = GO.sum_p(p, tb, restb, Mb) + restdep.to(p.dtype)[:, None] * rc['pdep'][tb]
    recoil_mass = torch.where(rk == GO.REST_FIXED, m_rest, (rest_actual_mass.square() + 2 * rest_kmm).sqrt())
    pair_q, _ = G.pair_excess(q, recoil, m_o, recoil_mass)
    gm = GO.split_geometry(R, q, m_o, lo, A, rk, m_rest, rc['kmag'][tb], rc['W'][tb],
                           fiber=fiber, parent_mass=M, stable_above=stable_above, object_rest_excess=pair_q)
    sx = GO.sum_m(m, tb, objb, Mb)
    _, MS = group_mass(px, actual_m, GO.bits_to_mask(Sb, Mb))
    floor_is_partition = (sys_mask == (rest_mask | obj_mask)).all(1) & ~(rest_mask & obj_mask).any(1)
    floor_delta = torch.where(sys_mask, actual_m - mx, 0.0).sum(-1)
    phys = torch.where(comp & floor_is_partition, sys_excess + floor_delta, gm['M'] - lo - sx)
    cut = torch.minimum(torch.full_like(sx, CM.DELTA), CM.MCAP - sx)
    xshi_raw = torch.minimum(cut, phys)
    axm, ax0 = bit_counts(m, tb, objb, Mb, GO)
    ax = H.fiber_exponent(axm, ax0, object_mass=True).to(m)
    at = torch.where(phys <= cut, G.rest_fiber(km + 1, k0, variable, rc['mdep'][tb]).to(m), 0.0)
    left, right, xshi, jx = _xs_distances(xs_raw, torch.zeros_like(sx), xshi_raw, scales['xs0'], scales['xs0'], ax, at)
    xs = torch.where(left <= right, left, xshi - right)
    code = torch.where(kind == CM.K_MT, 0, torch.where(kind == CM.K_OT, 1, torch.where(kind == CM.K_SOT, 4,
                       torch.where(depth == 2, 3, 2))))
    sizeS = GO.popcount(Sb, Mb)
    role = GO.role_feats(code, gm['M'], MS, gm['kap'], nrest, sizeS, restdep, comp)
    role_x = GO.role_feats(code, gm['M'], torch.where(kind == CM.K_OT, 0.0, MS), gm['M'] - sx - lo,
                           nrest, sizeS, restdep, comp)
    first, last, gbits = GO.span_gaps(objb, Mb)
    gbits = torch.where(comp, gbits, 0)
    xfeat = GO.xfeats(GO.popcount(objb, Mb), sx, xshi_raw, gm['M'], kind == CM.K_SOT, last - first + 1, GO.popcount(gbits, Mb))
    obj_ok = ~comp | ((m_o > 0) & (xs_raw > 0) & (xs_raw <= xshi_raw) & (xshi > 0) & torch.isfinite(jx))
    return dict(gm=gm, comp=comp, m_o=m_o, xs=xs, xshi=xshi, xsleft=left, xsright=right, xlogjac=jx, role=role, role_x=role_x,
                xfeat=xfeat, gbits=gbits, ok=gm['ok'] & obj_ok, R=R, q=q, rk=rk, m_rest=m_rest, lo=lo, A=A, obj_ok=obj_ok)


def remx_geometry(original, scales, bt, Mb, geo, T, c61, dev):
    out = original(bt, Mb, geo, T, c61, dev)
    if 't_xs2' not in out:
        return out
    import bld59 as B59

    rc = B59.row_consts(bt, Mb, geo)
    rows = c61['t_b']
    km, k0 = bit_counts(rc['m'], rows, out['t_xbits2'], Mb, B59.GO)
    al = H.fiber_exponent(km, k0).to(c61['t_Mo'])
    au = H.emission_exponent(c61['t_Mo'])
    ah = torch.where(c61['t_kap'] <= B59.CM.DELTA, au, 0.0)
    raw, rawhi = c61['t_xiphys'], out['t_xshi2']
    left, right, hi, jac = _xs_distances(raw, torch.zeros_like(raw), rawhi, scales['xs0'], scales['xs0'], al, ah)
    xs = torch.where(left <= right, left, hi - right)
    rem = out['t_remx']
    out.update(t_xs2=xs, t_xshi2=hi, t_xs2left=left, t_xs2right=right, t_xs2width=hi, t_xlogjac2=jac)
    c61['t_logrho'] = torch.where(rem, c61['t_logrho_base'], c61['t_logrho'])
    valid = c61['t_rem_ok'] & (raw > 0) & (raw <= rawhi) & (hi > 0) & torch.isfinite(jac)
    c61['t_ok'] = torch.where(rem, valid, c61['t_ok'])
    return out


def install(scales):
    import bld59 as B59
    import bld61
    import geofast33 as GF
    import geo59 as GO

    original = []
    def replace(module, name, value):
        original.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    # Both builders write an explicit field list. Copy the exact reference
    # function bodies and extend those lists; globals must see term_fields91.
    additions = (
        "t_clo=gm['clo'], t_chi=gm['chi'], t_zlo=gm['zlo'], t_zhi=gm['zhi'], "
        "t_z91=gm['z91'], t_zorigin=gm['zorigin'], t_xleft=gm['xleft'], t_xright=gm['xright'], t_xwidth=gm['xwidth'], t_xiphys=gm['xi_phys'], "
        "t_rem_ok=gm['rem_ok'] & f['obj_ok'], t_logrho_base=gm['logrho_base'], t_xlogjac=f['xlogjac'], t_xsleft=f['xsleft'], t_xsright=f['xsright'], t_xswidth=f['xshi'], "
    )
    fields = partial(term_fields, scales=scales)
    for name in ('term_geometry', 'term_geometry_arr'):
        key = "t_logrho=gm['logrho'], "
        replace(B59, name, GF.patched_fn(B59, name, [(key, key + additions)], extra={'term_fields': fields}))
    replace(B59, 'term_fields', fields)
    replace(bld61, 'term_fields', fields)
    replace(GO, 'split_geometry', partial(split_geometry, scales=scales))
    replace(bld61, '_remx_geometry', partial(remx_geometry, bld61._remx_geometry, scales))

    def restore():
        for module, name, value in reversed(original):
            setattr(module, name, value)

    return restore
