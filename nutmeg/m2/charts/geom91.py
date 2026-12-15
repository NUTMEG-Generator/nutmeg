"""K91 V2 + precision91 v9 teacher-forcing geometry, group geometry, and recoil helpers."""
from __future__ import annotations

import math  # noqa: F401

import torch
from torch import Tensor

from ..brc import (
    boost_matrix,
    frame,
    inverse_boost_matrix,
    mass_window,
    mercator_from_direction,
    two_body,
)
from ..brc_peel import energy_max, mass_of, rest_view, setup, transverse_basis
from . import chart91 as H
from .distributions import (
    C2FHead,
    c2f91_log_prob_xi,  # noqa: F401
    regular_grid_sample_xi,  # noqa: F401
    tb_draw_single_leaf,  # noqa: F401
    tb_invert_fraction,  # noqa: F401
    tb_log_width,
    tb_requires_log_width,
    tb_single_leaf,
)
from .geom_base import LAM, TINY, comp_features, pair_features, ref_dir
from .recoil91 import (
    LOG_UNIT_WIDTH,  # noqa: F401
    UNIT_WIDTH,  # noqa: F401
    carried_excess,  # noqa: F401
    emit_terminal_zero_floor,  # noqa: F401
    encode_massive_remnant,  # noqa: F401
    encode_terminal_photon,  # noqa: F401
    group_xs_distances,  # noqa: F401
    group_xs_log_width,  # noqa: F401
    group_xs_needs_unit,  # noqa: F401
    partner_sample_bounded,  # noqa: F401
    partner_score_grid,  # noqa: F401
    signed_mass_margin,
)


# ---------------------------------------------------------------------------
# 3. K91 Teacher-Forcing & Partner Split Coordinates (geom91 + precision91 v9)
# ---------------------------------------------------------------------------
def kdot91(kmag: Tensor, R: Tensor, M: Tensor) -> Tensor:
    E, pz = R[..., 0], R[..., 3]
    denom = (E + pz).clamp_min(TINY)
    px, py = R[..., 1], R[..., 2]
    forward = M * (M / denom) + px * (px / denom) + py * (py / denom)
    return kmag * torch.where(pz >= 0, forward, E - pz)


def rest_fiber(km: Tensor, k0: Tensor, variable: Tensor, variable_floor: Tensor) -> Tensor:
    zero_floor = variable & (variable_floor == 0)
    a = H.fiber_exponent(km, k0, variable.long() + zero_floor.long())
    a = a + 2 * (zero_floor & (km == 0))
    return torch.where(km + k0 > 1, a, 0.0)


def above_fiber(mass_exponent: Tensor, lo: Tensor) -> Tensor:
    return torch.where(lo > 0, mass_exponent, mass_exponent / 2)


def suffix_fiber(m: Tensor, mask: Tensor, var_dep: Tensor) -> Tensor:
    massive = ((m > 0) & mask).long()
    massless = ((m == 0) & mask).long()
    km = massive.flip(1).cumsum(1).flip(1) - massive
    k0 = massless.flip(1).cumsum(1).flip(1) - massless
    dep = (mask.sum(1) - 1).clamp_min(0)
    floor = m.gather(1, dep[:, None])
    lo = m.masked_fill(~mask, 0).flip(1).cumsum(1).flip(1) - m.masked_fill(~mask, 0)
    return above_fiber(rest_fiber(km, k0, var_dep[:, None], floor).to(m), lo)


def radial_parameters(M: Tensor, m: Tensor, lo: Tensor, fiber: Tensor, scales: dict[str, float]):
    T0 = torch.where(m > 0, scales["T0"], scales["T0_0"])
    D0 = scales["D0"]
    return D0 * (2 * lo + D0), 2 * M * T0, fiber, H.emission_exponent(m)


def xi_parameters91(lo: Tensor, kap: Tensor, T0: Tensor, a_up: Tensor, scales: dict[str, float]):
    al = (lo == 0).to(lo)
    return torch.zeros_like(lo), kap, scales["D0"], T0, al, a_up


def xi_window_details91(lo: Tensor, A: Tensor, kap: Tensor, T0: Tensor, a_up: Tensor, scales: dict[str, float]):
    _, width = H.bounded_window(*xi_parameters91(lo, kap, T0, a_up, scales), centered=True)
    return (lo - A) + kap, width


def xi_window91(lo: Tensor, A: Tensor, kap: Tensor, T0: Tensor, a_up: Tensor, scales: dict[str, float]):
    upper, width = xi_window_details91(lo, A, kap, T0, a_up, scales)
    return upper - width, upper


def xi_encode_details91(above_mass: Tensor, up_mass: Tensor, lo: Tensor, A: Tensor, kap: Tensor,
                        T0: Tensor, a_up: Tensor, scales: dict[str, float]):
    args = xi_parameters91(lo, kap, T0, a_up, scales)
    left, right, width, jac = H.bounded_distances(above_mass, *args, distance_hi=up_mass)
    upper = (lo - A) + kap
    lower = upper - width
    value = torch.where(left <= right, lower + left, upper - right)
    return value, jac, lower, upper, left, right, width


def xi_inverse_distances91(left: Tensor, right: Tensor, lo: Tensor, kap: Tensor, T0: Tensor,
                           a_up: Tensor, scales: dict[str, float]):
    return H.bounded_inverse_distances(left, right, *xi_parameters91(lo, kap, T0, a_up, scales))


def split_coordinates(M: Tensor, m: Tensor, lo: Tensor, A: Tensor, kap: Tensor, above: Tensor, up: Tensor,
                      Mnext: Tensor, u: Tensor, Y: Tensor, free: Tensor, vardep: Tensor, fiber: Tensor,
                      scales: dict[str, float], *, max_mass: Tensor | None = None):
    c, jc, clo, chi = H.polar(u, Y, scales["e"])
    a0, u0, af, au = radial_parameters(M, m, lo, fiber, scales)
    w = mass_window(kap.clamp_min(0), lo, A)
    z, jz, zlo, zhi = H.radial(above, up, w["S"], w["d"], Mnext, a0, u0, af, au, centered=True)
    origin = H.radial_origin(above + up, w["S"], w["d"], a0, u0, af, au)
    max_m = M - m if max_mass is None else max_mass
    xi, jx, xlo, xhi, xleft, xright, xwidth = xi_encode_details91(
        above / (Mnext + lo), up / (max_m + Mnext), lo, A, kap, u0 / (2 * M), au, scales
    )
    valid = ~(free | vardep) | ((kap > 0) & (above > 0) & (up > 0))
    valid &= ~free | ((zhi > zlo) & torch.isfinite(z))
    valid &= ~vardep | ((xwidth > 0) & torch.isfinite(xi) & torch.isfinite(xleft) & torch.isfinite(xright))
    jac = jc + torch.where(free, jz, torch.where(vardep, jx, 0.0))
    return (
        dict(
            c=c, clo=clo, chi=chi,
            z=torch.where(free | vardep, origin + z, 0.0),
            z91=torch.where(free, z, 0.0), zorigin=origin, zlo=zlo, zhi=zhi,
            xi=torch.where(vardep, xi, Mnext - A),
            xlo=xlo, xhi=xhi, xleft=xleft, xright=xright, xwidth=xwidth,
        ),
        jac,
        valid,
    )


def pair_excess91_vec(pa: Tensor, pb: Tensor, ma: Tensor, mb: Tensor) -> tuple[Tensor, Tensor]:
    return H.pair_excess91(pa[..., 0], pa[..., 1:], ma, pb[..., 0], pb[..., 1:], mb)


def comoving_gap(E: Tensor, p: Tensor, Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor) -> Tensor:
    Ti = w * (w / (Ep + mi).clamp_min(TINY))
    Tj = p * (p / (E + mj).clamp_min(TINY))
    den = Ep * Tj + mj * Ti + w * p
    delta = mi * Tj - mj * Ti
    return delta * (delta / den.clamp_min(TINY))


def partner_window91(Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor, Emax: Tensor, fixedE: Tensor, *,
                     Tmax: Tensor | None = None) -> dict[str, Tensor]:
    legacy_kinetic = Emax - mj
    soft = (legacy_kinetic.abs() <= 4096 * torch.finfo(Emax.dtype).eps * mj) & (mj > 0)
    has_tmax = Tmax is not None
    if Tmax is None:
        Tmax, soft = legacy_kinetic, torch.zeros_like(soft)
    p2max = torch.where(soft, Tmax * (Tmax + 2 * mj), legacy_kinetic * (Emax + mj))
    pmax = p2max.clamp_min(0).sqrt()
    gap = comoving_gap(Emax, pmax, Ep, w, mi, mj)
    comove = (mi > 0) & (mj * Ep <= Emax * mi) & ~fixedE
    if has_tmax:
        # precision91 v8+: soft_partner comoving predicate via separate kinetic parts
        possible = soft & (mi > 0) & (mj > 0) & ~fixedE & (Tmax > 0)
        if bool(possible.any()):
            mass_shell_energy = torch.hypot(w, mi)
            Ti = w * (w / (mass_shell_energy + mi).clamp_min(TINY))
            physical = mj * Ti <= mi * Tmax
            comove = torch.where(possible, physical, comove)
    k_lo = torch.where(comove, 0.0, gap)
    k_hi = gap + 2 * w * pmax
    Qlo, m_lo = H.mass_excess(k_lo, mi + mj)
    Qhi, m_hi = H.mass_excess(k_hi, mi + mj)
    return dict(
        Qlo=Qlo, Qhi=Qhi, m_lo=m_lo, m_hi=m_hi, k_lo=k_lo, k_hi=k_hi,
        K_lo=k_lo + mi * mj, K_hi=k_hi + mi * mj, Emax=Emax, Tmax=Tmax, pmax=pmax, soft=soft, threshold=comove,
    )


def lower_kinetic91(kmm: Tensor, Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor, Elo: Tensor) -> Tensor:
    K = kmm + mi * mj
    D = (kmm * (kmm + 2 * mi * mj)).clamp_min(0).sqrt()
    Ti = w * (w / (Ep + mi).clamp_min(TINY))
    root_delta = kmm - mj * Ti
    plo = root_delta.abs() * ((K + Ep * mj) / (Ep * D + w * K).clamp_min(TINY))
    return plo * (plo / (Elo + mj).clamp_min(TINY))


def energy_window_details91(kmm: Tensor, Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor, Emax: Tensor,
                            fixedE: Tensor, *, gap_hi=None, gap_lo=None, Tmax=None, soft=None,
                            pmax=None, broad_clip: bool = False):
    K = kmm + mi * mj
    D = (kmm * (kmm + 2 * mi * mj)).clamp_min(0).sqrt()
    top = Ep * K + w * D
    mi2 = mi.square()
    Elo = torch.maximum((K.square() + (w * mj).square()) / top.clamp_min(TINY), mj)
    Ehi_root = torch.where(mi > 0, top / mi2.clamp_min(TINY), torch.inf)
    Ehi = torch.minimum(Ehi_root, Emax)
    clipped = Ehi_root >= Emax
    below = (Emax - Ehi).clamp_min(0)
    room = Ehi - Elo
    pmax_t = ((Emax - mj) * (Emax + mj)).clamp_min(0).sqrt() if pmax is None else pmax
    den = top - mi2 * Emax
    if Tmax is not None:
        phi = (Ep * D + w * K) / mi2.clamp_min(TINY)
        Thi = torch.where(mi > 0, phi * (phi / (Ehi_root + mj).clamp_min(TINY)), torch.inf)
        clipped = torch.where(soft, Thi >= Tmax, clipped)
        below = torch.where(soft, (Tmax - Thi).clamp_min(0), below)
        Ehi = torch.where(soft, mj + torch.minimum(Thi, Tmax), Ehi)
        den = torch.where(soft & (mi > 0), mi2 * (Thi - Tmax), den)
        Tlo = lower_kinetic91(kmm, Ep, w, mi, mj, Elo)
        room = torch.where(soft, torch.minimum(Thi, Tmax) - Tlo, room)
    gap = comoving_gap(Emax, pmax_t, Ep, w, mi, mj)
    if gap_hi is None:
        gap_hi = gap + 2 * w * pmax_t - kmm
    if gap_lo is None:
        gap_lo = kmm - gap
    from_clip = (gap_lo / den.clamp_min(TINY)) * gap_hi
    from_roots = 2 * w * D / mi2.clamp_min(TINY)
    width = torch.where(clipped, torch.where(den > 0, from_clip, room), from_roots)
    if broad_clip:
        separated = clipped & (room > 0.125 * torch.maximum(Ehi.abs(), Elo.abs()))
        if soft is not None:
            separated = separated & ~soft
        width = torch.where(separated, room, width)
    width = torch.where((mi == 0) & (mj == 0) & (kmm == 0), Emax, width)
    return (
        torch.where(fixedE, Emax, Elo),
        torch.where(fixedE, Emax, Ehi),
        torch.where(fixedE, 0.0, width),
        torch.where(fixedE, 0.0, below),
    )


def partner_geometry91(R: Tensor, M: Tensor, pi: Tensor, mi: Tensor, mj: Tensor, lo: Tensor,
                       fixedE: Tensor, *, kinetic_excess: Tensor | None = None) -> dict[str, Tensor]:
    Ep, v, L, B = rest_view(R, M, pi)
    w = v.norm(dim=-1)
    vh = v / w.clamp_min(TINY)[:, None]
    e1, e2 = transverse_basis(vh)
    Emax = energy_max(M, mj, lo)
    Tmax = (M - mj - lo) * (M - mj + lo) / (2 * M)
    if kinetic_excess is not None:
        restored = kinetic_excess != (M - mj - lo)
        accurate = kinetic_excess * (2 * lo + kinetic_excess) / (2 * M)
        Tmax = torch.where(restored, accurate, Tmax)
        Emax = torch.where(restored, mj + accurate, Emax)
    return dict(Ep=Ep, v=v, w=w, vh=vh, e1=e1, e2=e2, L=L, B=B, **partner_window91(Ep, w, mi, mj, Emax, fixedE, Tmax=Tmax))


def partner_parameters(g: dict[str, Tensor], mi: Tensor, mj: Tensor, fixedE: Tensor, fiber: Tensor,
                       scales: dict[str, float], *, qmax: float = 10.0):
    hi = g["Qhi"].clamp_max(qmax)
    al, ah = H.partner_exponents(mi, mj, g["threshold"], ~fixedE, g["Qhi"] <= qmax, fiber)
    sl = torch.where((mi == 0) & (mj == 0), scales["m0"], scales["q0_lo"])
    return g["Qlo"], hi, sl, scales["q0_hi"], al, ah


def partner_value_ok(Q: Tensor, qlo: Tensor, qhi: Tensor, m: Tensor, p: Tensor, w: Tensor,
                     fixedE: Tensor, width: Tensor) -> Tensor:
    return (Q >= qlo) & (Q <= qhi) & (m > 0) & (p > 0) & (w > 1e-12) & (fixedE | (width > 0))


def partner_encode91(R: Tensor, M: Tensor, pi: Tensor, pj: Tensor, mi: Tensor, mj: Tensor, lo: Tensor,
                     fixedE: Tensor, fiber: Tensor, scales: dict[str, float], *,
                     physical_room: Tensor | None = None, qmax: float = 10.0,
                     broad_clip: bool = False) -> dict[str, Tensor]:
    g = partner_geometry91(R, M, pi, mi, mj, lo, fixedE)
    own = torch.einsum("nxy,ny->nx", g["L"], pj)
    E = own[:, 0]
    pv = torch.einsum("nyx,ny->nx", g["B"], own[:, 1:])
    p = pv.norm(dim=-1)
    kmm = H.kmm(pi[:, 0], pi[:, 1:], mi, pj[:, 0], pj[:, 1:], mj)
    Q, mass = H.mass_excess(kmm, mi + mj)
    Emax = g["Emax"]
    room = torch.where(fixedE, 0.0, Emax - E if physical_room is None else physical_room)
    pn = pv / p.clamp_min(TINY)[:, None]
    pmax = g["pmax"]
    p_gap = room * (Emax + E) / (pmax + p).clamp_min(TINY)
    ang_gap = 0.5 * p * g["w"] * (pn + g["vh"]).square().sum(-1)
    K_gap = g["Ep"] * room + g["w"] * p_gap + ang_gap
    direct_gap = g["k_hi"] - kmm
    near_hi = direct_gap.abs() < 1e-6 * g["k_hi"]
    gap_hi = torch.where(near_hi, K_gap, direct_gap)
    delta_lo = kmm - g["k_lo"]
    massless_pair = (mi == 0) & (mj == 0)
    near_roundoff = kmm <= (64 * torch.finfo(kmm.dtype).eps) * g["k_hi"]
    use_lo = ~g["threshold"] & (delta_lo.abs() < 1e-6 * g["k_hi"]) & ~(massless_pair & near_roundoff)
    K_above = room * (g["w"] * (Emax + E) / (pmax + p).clamp_min(TINY) - g["Ep"]) + 0.5 * p * g["w"] * (pn - g["vh"]).square().sum(-1)
    gap_lo_phys = torch.where(use_lo, K_above, delta_lo)
    clip_lower = torch.where(use_lo, K_above, kmm - comoving_gap(Emax, pmax, g["Ep"], g["w"], mi, mj))
    Elo, Ehi, width, delta = energy_window_details91(
        kmm, g["Ep"], g["w"], mi, mj, Emax, fixedE, gap_hi=gap_hi, gap_lo=clip_lower,
        Tmax=g["Tmax"], soft=g["soft"], pmax=pmax, broad_clip=broad_clip,
    )
    T = p * (p / (E + mj).clamp_min(TINY))
    Tlo = lower_kinetic91(kmm, g["Ep"], g["w"], mi, mj, Elo)
    y = torch.where(fixedE, 0.5, torch.where(g["soft"], T - Tlo, E - Elo) / width)
    psi = torch.atan2((pv * g["e2"]).sum(-1), (pv * g["e1"]).sum(-1))
    args = partner_parameters(g, mi, mj, fixedE, fiber, scales, qmax=qmax)
    qlo, qhi = args[:2]
    tol = 1e-12 * qhi
    repair = (Q >= qlo - tol) & (Q <= qhi + tol)
    Q = torch.where(repair, Q.clamp(min=qlo, max=qhi), Q)
    use_room = (~fixedE) & (near_hi | (y > 0.5))
    fraction_hi = (room - delta) / width
    y_phys = torch.where(use_room, 1 - fraction_hi, y)
    y_ok = fixedE | ((y_phys >= -1e-9) & (y_phys <= 1 + 1e-9))
    y = y_phys.clamp(0, 1)
    qhiphys = 2 * gap_hi / (g["m_hi"] + mass).clamp_min(TINY)
    qhi_dist = torch.where((g["Qhi"] <= qmax) & near_hi, qhiphys, qhi - Q)
    qlo_dist = torch.where(use_lo, 2 * gap_lo_phys / (g["m_lo"] + mass).clamp_min(TINY), Q - qlo)
    qleft, qright, qwidth, jq = H.bounded_distances(Q, *args, distance_lo=qlo_dist, distance_hi=qhi_dist)
    qml, qmh = qlo, qlo + qwidth
    # precision91 partner log-width encoding for subnormal doubly volume-matched windows
    logw = tb_log_width(*args)
    use_log = tb_requires_log_width(logw)
    qwidth = torch.where(use_log, logw, qwidth)
    qm = torch.where(qleft <= qright, qml + qleft, qmh - qright)
    r0 = scales["D0"] * (2 * lo + scales["D0"]) / (2 * M)
    yhi = torch.where(use_room, fraction_hi.clamp(0, 1), 1 - y)
    te, je, tl, th = H.energy(y, delta, torch.where(fixedE, torch.ones_like(width), width), r0, fiber, scales["e_y"], distance_hi=yhi)
    rho = mass.log() - g["w"].log() + torch.where(fixedE, -(2 * M).log(), width.log() - je) - jq
    win = (g["w"] > 1e-12) & (qhi > qlo) & ((qwidth > 0) | use_log)
    ok = partner_value_ok(Q, qlo, qhi, mass, p, g["w"], fixedE, width) & y_ok & win
    ok &= (qlo_dist > 0) & ((qhi_dist > 0) | (g["Qhi"] > qmax))
    ok &= torch.isfinite(rho) & torch.isfinite(psi) & (fixedE | torch.isfinite(te))
    return dict(
        **g, width=width, yE=y, psi=psi, Q=qm, Qphys=Q, Qlo91=qml, Qhi91=qmh, t=te, tlo=tl, thi=th,
        Qleft=qleft, Qright=qright, Qwidth=qwidth, rho=rho, ok=ok, win=win, null_low_repair=massless_pair & near_roundoff,
    )


def pair_index91(p: Tensor, pb: Tensor, pj: Tensor, pi: Tensor, R: Tensor, Mj: Tensor, m: Tensor, lo: Tensor,
                 fixedE: Tensor, kap: Tensor, above: Tensor, fiber: Tensor, QN: Tensor,
                 scales: dict[str, float], *, qmax: float = 10.0, broad_clip: bool = False):
    fE = fixedE[pb, pj]
    mi, mj = m[pb, pi], m[pb, pj]
    M, floor = Mj[pb, pj], lo[pb, pj]
    e = partner_encode91(
        R[pb, pj], M, p[pb, pi], p[pb, pj], mi, mj, floor, fE,
        torch.where(fE, 0.0, fiber[pb, pj]), scales, physical_room=above[pb, pj] / (2 * M),
        qmax=qmax, broad_clip=broad_clip,
    )
    v = e["v"]
    features = pair_features(
        e["w"], e["Ep"], e["vh"][:, 2], e["Qlo"], e["Qhi"], e["Emax"],
        mj, M, kap[pb, pj], fE, 0.0, 0.0, (pj - pi).to(m), QN[pb, pi, pj], mi > 0, mj > 0, qmax=qmax,
    )
    return dict(
        pb=pb, pj=pj, pi=pi, pQ=e["Q"], pQlo=e["Qlo91"], pQhi=e["Qhi91"], pQleft=e["Qleft"], pQright=e["Qright"], pQwidth=e["Qwidth"],
        pQphys=e["Qphys"], pQphyslo=e["Qlo"], pQphyshi=e["Qhi"], pyE=e["yE"], pt91=e["t"], pylo=e["tlo"], pyhi=e["thi"], ppsi=e["psi"], pfixed=fE,
        plogrho=e["rho"], pwin_ok=e["win"], pdata_ok=e["ok"], pG=features, pnull_low_repair=e["null_low_repair"], psoft_energy=e["soft"],
        ptphi=torch.atan2(v[:, 1], v[:, 0]), ptrho=v[:, :2].norm(dim=-1),
    )


def polar_geometry(R: Tensor, M: Tensor, q: Tensor, ps: Tensor, Y: Tensor, Ptot: Tensor, scales: dict[str, float]):
    valid = (M > 0) & (ps > 0)
    neutral = torch.zeros_like(R)
    neutral[:, 0] = 1
    R_s = torch.where(valid[:, None], R, neutral)
    M_s = torch.where(valid, M, 1.0)
    _, v, L, B = rest_view(R_s, M_s, q)
    u, phi = mercator_from_direction(v / v.norm(dim=-1, keepdim=True).clamp_min(TINY))
    c, jc, clo, chi = H.polar(u, Y, scales["e"])
    refp, refr = ref_dir(L, B, Ptot)
    valid &= (Y > 0) & (chi > clo)
    for val in (u, phi, c, jc, clo, chi, Y, refp, refr):
        valid &= torch.isfinite(val)
    return u, phi, c, jc, clo, chi, (refp, refr), valid


def tail_geometry91(p: Tensor, mask: Tensor, n: Tensor, var_dep: Tensor, m: Tensor, R: Tensor, Mj: Tensor,
                    Ptot: Tensor, kmag: Tensor, QN: Tensor, scales: dict[str, float], *,
                    qmax: float = 10.0, broad_clip: bool = False):
    tr = ((~var_dep) & (n >= 3)).nonzero().flatten()
    a, b, d = n[tr] - 3, n[tr] - 2, n[tr] - 1
    Ra, Ma = R[tr, a], Mj[tr, a]
    ma, mb, md = m[tr, a], m[tr, b], m[tr, d]
    pa, pb, pd = p[tr, a], p[tr, b], p[tr, d]
    kapa = Ma - ma - mb - md
    C = pa + pb
    QC, MC = pair_excess91_vec(pa, pb, ma, mb)
    psC = H.pstar(kapa - QC, MC, md)
    psD = H.pstar(QC, ma, mb)
    YC = 4 * kdot91(kmag[tr], Ra, Ma) * psC / (Ma * LAM)
    YD = 4 * kdot91(kmag[tr], C, MC) * H.pstar_over_mass(QC, ma, mb) / LAM
    uC, phC, cC, jC, lC, hC, refC, okC = polar_geometry(Ra, Ma, C, psC, YC, Ptot[tr], scales)
    uD, phD, cD, jD, lD, hD, refD, okD = polar_geometry(C, MC, pa, psD, YD, Ptot[tr], scales)
    ac = torch.where((ma > 0) & (mb > 0), 0.5, 1.0).to(QC)
    qlc, qrc, qhi, jq = H.bounded_distances(QC, torch.zeros_like(QC), kapa, scales["qc0"], scales["qc0_hi"], ac, 0.5)
    qm = torch.where(qlc <= qrc, qlc, qhi - qrc)
    rho = psC.log() + psD.log() - (2 * Ma).log() - jC - jD - jq
    out = dict(
        trow=tr, ta=a, cQ=qm, cQhi=qhi, cQphys=QC, cQphyshi=kapa, cQleft=qlc, cQright=qrc, cQwidth=qhi,
        cu=uC, cphi=phC, cc=cC, cclo=lC, cchi=hC, clogY=YC.log(),
        cuD=uD, cphiD=phD, ccD=cD, ccDlo=lD, ccDhi=hD, clogYD=YD.log(),
        crefC=refC, crefD=refD, clogrho=rho, cG=comp_features(Ma, kapa, ma, mb, qmax=qmax),
        cwin=(kapa > 0) & (kapa < qmax) & (qhi > 0),
        cok=okC & okD & (QC > 0) & (QC < kapa) & torch.isfinite(rho),
    )

    ii = torch.arange(mask.shape[1], device=p.device)[None]
    st, si = ((ii < a[:, None]) & mask[tr]).nonzero(as_tuple=True)
    tt = tr[st]
    lop = (ma + md)[st]
    mi, mj = m[tt, si], mb[st]
    fiber = H.emission_exponent(ma[st])
    fixed = torch.zeros_like(lop, dtype=torch.bool)
    Rp = (Ra - pb)[st]
    Qa, Mp = pair_excess91_vec(pa[st], pd[st], ma[st], md[st])
    e = partner_encode91(
        Ra[st], Ma[st], p[tt, si], pb[st], mi, mj, lop, fixed, fiber, scales,
        physical_room=Qa * (Mp + lop) / (2 * Ma[st]), qmax=qmax, broad_clip=broad_clip,
    )
    psa = H.pstar(Qa, ma[st], md[st])
    Ya = 4 * kdot91(kmag[tt], Rp, Mp) * psa / (Mp * LAM)
    ua, pha, ca, ja, la, ha, refa, oka = polar_geometry(Rp, Mp, pa[st], psa, Ya, Ptot[tt], scales)
    rhos = e["rho"] + psa.log() - (2 * Mp).log() - ja
    features = pair_features(
        e["w"], e["Ep"], e["vh"][:, 2], e["Qlo"], e["Qhi"], e["Emax"],
        mj, Ma[st], kapa[st], fixed, 1.0, 0.0, (b[st] - si).to(m),
        QN[tt, si, a[st]], mi > 0, mj > 0, qmax=qmax,
    )
    out.update(
        st=st, si=si, sQ=e["Q"], sQlo=e["Qlo91"], sQhi=e["Qhi91"], sQleft=e["Qleft"], sQright=e["Qright"], sQwidth=e["Qwidth"],
        sQphys=e["Qphys"], sQphyslo=e["Qlo"], sQphyshi=e["Qhi"], syE=e["yE"], st91=e["t"],
        sylo=e["tlo"], syhi=e["thi"], spsi=e["psi"], su=ua, sphi=pha, sc=ca, sclo=la, schi=ha,
        slogY=Ya.log(), sref=refa, slogrho=rhos, sG=features, swin_ok=e["win"],
        snull_low_repair=e["null_low_repair"], ssoft_energy=e["soft"], sdata_ok=e["ok"] & oka & torch.isfinite(rhos),
    )
    return out


def _neutral(geo: dict, mask: Tensor, fields: dict) -> None:
    for key, value in fields.items():
        v = geo[key]
        if isinstance(v, tuple):
            geo[key] = tuple(torch.where(mask, x, value) for x in v)
        else:
            m = mask.reshape(mask.shape + (1,) * (v.ndim - mask.ndim))
            geo[key] = torch.where(m, v, value)


@torch.no_grad()
def sanitise91(geo: dict) -> dict:
    ok = geo["split_ok"]
    _neutral(
        geo, ok,
        dict(
            c=0.0, clo=-1.0, chi=1.0, z=0.0, z91=0.0, zorigin=0.0, zlo=-1.0, zhi=1.0, u=0.0,
            phi=0.0, logY=0.0, xi=0.5, xlo=0.0, xhi=1.0, xleft=0.5, xright=0.5, xwidth=1.0,
            logrho_plain=0.0, ref_phi=0.0, ref_rho=0.0,
        ),
    )
    for k in ("pG", "sG", "cG", "ptphi", "ptrho", "frame"):
        geo[k] = torch.nan_to_num(geo[k], nan=0.0, posinf=0.0, neginf=0.0)
    _neutral(
        geo, geo["pdata_ok"],
        dict(pQ=0.5, pQlo=0.0, pQhi=1.0, pQleft=0.5, pQright=0.5, pQwidth=1.0, pQphys=0.5, pQphyslo=0.0, pQphyshi=1.0,
             pyE=0.5, pt91=0.0, pylo=-1.0, pyhi=1.0, ppsi=0.0, plogrho=0.0),
    )
    _neutral(
        geo, geo["sdata_ok"],
        dict(sQ=0.5, sQlo=0.0, sQhi=1.0, sQleft=0.5, sQright=0.5, sQwidth=1.0, sQphys=0.5, sQphyslo=0.0, sQphyshi=1.0,
             syE=0.5, st91=0.0, sylo=-1.0, syhi=1.0, spsi=0.0, su=0.0, sphi=0.0, sc=0.0, sclo=-1.0, schi=1.0,
             slogY=0.0, sref=0.0, slogrho=0.0),
    )
    _neutral(
        geo, geo["cok"],
        dict(cQ=0.5, cQhi=1.0, cQleft=0.5, cQright=0.5, cQwidth=1.0, cQphys=0.5, cQphyshi=1.0, cc=0.0, cclo=-1.0, cchi=1.0,
             cu=0.0, cphi=0.0, clogY=0.0, ccD=0.0, ccDlo=-1.0, ccDhi=1.0, cuD=0.0, cphiD=0.0, clogYD=0.0,
             crefC=0.0, crefD=0.0, clogrho=0.0),
    )
    return geo


def pair_kmm_matrix(p: Tensor, m: Tensor, mask: Tensor) -> Tensor:
    e, v = p[..., 0], p[..., 1:]
    k = H.kmm(e[..., :, None], v[..., :, None, :], m[..., :, None], e[..., None, :], v[..., None, :, :], m[..., None, :])
    return torch.where(mask[..., :, None] & mask[..., None, :], k, 0.0)


def sum_internal_kmm(kmm_mat: Tensor) -> Tensor:
    return kmm_mat.triu(1).sum(dim=(-1, -2))


def repair_local_recoils(p: Tensor, Ptot: Tensor, free: Tensor, vardep: Tensor, m: Tensor, lo: Tensor,
                         kap: Tensor, above: Tensor, up: Tensor, dep: Tensor, actual_m: Tensor,
                         mat: Tensor, above_stable: Tensor):
    """Recover physical recoil margins including precision91 v9 zero-floor & local-terminal repairs."""
    eps = torch.finfo(p.dtype).eps
    tiny_window = kap.abs() <= 64 * eps * Ptot[:, 0, None].abs()
    needs = vardep & (lo == 0) & (tiny_window | ~((kap > 0) & (above > 0) & (up > 0)))
    tolerance = 2 * p.shape[1] * eps * p.abs().sum(dim=1)
    coherent = ((p.sum(1) - Ptot).abs() <= tolerance).all(-1)
    rows, slots = (needs & coherent[:, None]).nonzero(as_tuple=True)
    dep_mass = actual_m[rows, dep[rows]]
    emit_mass = m[rows, slots]
    local_excess, local_M = H.mass_excess(mat[rows, slots, dep[rows]], emit_mass + dep_mass)
    physical = (dep_mass > 0) & (local_excess > 0) & torch.isfinite(local_M)
    rows, slots = rows[physical], slots[physical]
    dep_mass, local_excess, local_M = dep_mass[physical], local_excess[physical], local_M[physical]
    local_R = p[rows, slots] + p[rows, dep[rows]]
    previous = (
        rows, slots, local_R, local_M, local_excess + dep_mass,
        dep_mass.square(), local_excess * (2 * dep_mass + local_excess),
    )

    f_rows, f_slots = (free & tiny_window & coherent[:, None]).nonzero(as_tuple=True)
    if len(f_rows):
        emit_p = p[f_rows, f_slots]
        later = torch.arange(p.shape[1], device=p.device)[None] > f_slots[:, None]
        rest = torch.where(later[..., None], p[f_rows], 0.0).sum(1)
        floor = lo[f_rows, f_slots]
        local_above = above_stable[f_rows, f_slots]
        rest_mass = (floor.square() + local_above.clamp_min(0)).sqrt()
        e_mass = m[f_rows, f_slots]
        kmm_f = H.kmm(emit_p[:, 0], emit_p[:, 1:], e_mass, rest[:, 0], rest[:, 1:], rest_mass)
        l_exc, l_M = H.mass_excess(kmm_f, e_mass + rest_mass)
        phys_f = (local_above > 0) & (rest_mass > 0) & (l_exc > 0) & torch.isfinite(l_M)
        local_kap = local_above / (rest_mass + floor) + l_exc
        local_up = l_exc * (2 * rest_mass + l_exc)
        local_f = (f_rows, f_slots, emit_p + rest, l_M, local_kap, local_above, local_up)
        previous = tuple(torch.cat((d_i, l_i[phys_f])) for d_i, l_i in zip(previous, local_f))

    # precision91 v5+: night_draws.support(include_zero=True, local_terminal=True)
    invalid = (kap <= 0) | (above <= 0) | (up <= 0)
    eligible = lo >= 0
    use = vardep & eligible & tiny_window & invalid & coherent[:, None]
    b_p, j_p = (vardep & eligible & coherent[:, None]).nonzero(as_tuple=True)
    if len(b_p):
        prefix = Ptot[b_p] - (p.cumsum(1)[b_p, j_p] - p[b_p, j_p])
        invalid_parent = (prefix[:, 0] <= 0) | (mass_of(prefix) <= 0)
        use[b_p, j_p] = invalid[b_p, j_p] | invalid_parent
        use[previous[0], previous[1]] = False
    row, slot = use.nonzero(as_tuple=True)
    if not len(row):
        return previous
    recoil = p[row, dep[row]]
    emitted = p[row, slot]
    fl = lo[row, slot]
    delta = signed_mass_margin(recoil, fl)
    recoil_mass = torch.sqrt(fl.square() + delta.clamp_min(0))
    gap = torch.where(fl == 0, recoil_mass, delta / (recoil_mass + fl))
    kmm_t = H.kmm(emitted[:, 0], emitted[:, 1:], m[row, slot], recoil[:, 0], recoil[:, 1:], recoil_mass)
    excess, mass = H.mass_excess(kmm_t, m[row, slot] + recoil_mass)
    valid = (delta > 0) & (excess > 0) & torch.isfinite(mass)
    shell_error = signed_mass_margin(emitted, m[row, slot]).abs()
    measured_shell = shell_error <= 128 * eps * torch.maximum(emitted[:, 0].square(), m[row, slot].square())
    valid &= measured_shell & (emitted[:, 0] > 0) & (recoil[:, 0] > 0)
    extra = (row, slot, emitted + recoil, mass, gap + excess, delta, excess * (2 * recoil_mass + excess))
    return tuple(torch.cat((old, new[valid])) for old, new in zip(previous, extra))


@torch.no_grad()
def tf_geometry91(p: Tensor, mask: Tensor, fixed: Tensor, lower: Tensor, variable: Tensor, reference: Tensor,
                  kmag: Tensor, W: Tensor | None = None, *, scales: dict[str, float],
                  qmax: float = 10.0, broad_clip: bool = False) -> dict[str, Tensor]:
    pd = p.double()
    B, M = mask.shape
    dev = pd.device
    mask_b = mask.bool()
    n = mask_b.sum(1)
    dep = (n - 1).clamp_min(0)
    row = torch.arange(B, device=dev)
    slot = torch.arange(M, device=dev)
    st = setup(fixed.double(), lower.double(), variable.bool(), reference.double(), mask_b)
    m, lo, A = st["m"], st["lo"], st["an"]
    var_dep = st["variable"][row, dep] & (n > 1)
    act = slot[None] <= (n - 2)[:, None]
    last = slot[None] == (n - 2)[:, None]
    fixedE = last & ~var_dep[:, None]
    zpres = act & ~fixedE
    vardep = last & var_dep[:, None]
    free = zpres & ~vardep
    fiber = suffix_fiber(m, mask_b, var_dep)

    pm = pd.masked_fill(~mask_b[..., None], 0)
    Ptot = torch.zeros_like(pm[:, 0])
    if W is None:
        Ptot = pm.sum(1)
    else:
        Ptot[:, 0] = W.double()
    R = Ptot[:, None] - (pm.cumsum(1) - pm)
    active_R = act & (mass_of(R) > 0)
    neutral = torch.zeros_like(R)
    neutral[..., 0] = 1
    Ru = torch.where(active_R[..., None], R, neutral)
    Mj = mass_of(Ru)
    Rf, Mf = Ru.reshape(-1, 4), Mj.reshape(-1)
    L = inverse_boost_matrix(Rf, Mf).reshape(B, M, 4, 4)
    Bas = frame(Rf, Mf).reshape(B, M, 3, 3)
    own = torch.einsum("bjxy,bjy->bjx", L, pd)
    v = torch.einsum("bjyx,bjy->bjx", Bas, own[..., 1:])
    ps = v.norm(dim=-1)
    kap = Mj - m - lo
    up = 2 * Mj * ps.square() / (own[..., 0] + m).clamp_min(TINY)
    span = kap * (kap + 2 * lo)
    actual_m = torch.where(st["variable"], mass_of(pm), m)
    mat = pair_kmm_matrix(pm, actual_m, mask_b)
    inner = mat.triu(1).sum(-1)
    pair_suffix = inner.flip(1).cumsum(1).flip(1) - inner
    actual_delta = (actual_m - m).flip(1).cumsum(1).flip(1) - (actual_m - m)
    above_stable = actual_delta * (2 * lo + actual_delta) + 2 * pair_suffix
    above = torch.where(up < span / 2, span - up, above_stable)
    up = torch.where(up < span / 2, up, span - above)
    repaired = torch.zeros_like(act)
    rr, ss, local_R, local_M, local_kap, local_above, local_up = repair_local_recoils(
        pm, Ptot, free, vardep, m, lo, kap, above, up, dep, actual_m, mat, above_stable
    )
    if len(rr):
        repaired[rr, ss] = True
        Ru[rr, ss], Mj[rr, ss], kap[rr, ss] = local_R, local_M, local_kap
        above[rr, ss], up[rr, ss], active_R[rr, ss] = local_above, local_up, True
        L[rr, ss] = inverse_boost_matrix(local_R, local_M)
        Bas[rr, ss] = frame(local_R, local_M)
        local_own = torch.einsum("nxy,ny->nx", L[rr, ss], pm[rr, ss])
        v[rr, ss] = torch.einsum("nyx,ny->nx", Bas[rr, ss], local_own[:, 1:])
        _, ps[rr, ss] = two_body(local_M, m[rr, ss], local_up)
    Mnext = torch.where(fixedE, lo, (lo.square() + above.clamp_min(0)).sqrt())
    dir_norm = torch.where(repaired, v.norm(dim=-1), ps)
    u, phi = mercator_from_direction(v / dir_norm.clamp_min(TINY)[..., None])
    Ek = kdot91(kmag.double()[:, None], Ru, Mj) / Mj
    Y = (4 * Ek * ps / LAM).clamp_min(TINY)
    coords, jac, radial_ok = split_coordinates(
        Mj, m, lo, A, kap, above, up, Mnext, u, Y, free, vardep, fiber, scales,
        max_mass=torch.where(repaired, kap + lo, Mj - m),
    )
    logrho = ps.log() - Mj.log() + torch.where(fixedE, -torch.full_like(Mj, 2).log(), Mnext.log()) - jac
    refp, refr = ref_dir(L, Bas, Ptot[:, None].expand(B, M, 4))
    split_ok = active_R & (ps > 0) & torch.isfinite(u) & radial_ok & torch.isfinite(logrho)
    split_ok &= torch.isfinite(refp) & torch.isfinite(refr) & torch.isfinite(coords["c"])
    out = dict(
        n=n, act=act, fixedE=fixedE, zpres=zpres, last=last, var_dep=var_dep, m=m, lo=lo, A=A,
        kap=kap, Mj=Mj, Mnext=Mnext, local_repair91=repaired, u=u, phi=phi, logY=Y.log(), Ek=Ek, ps=ps,
        logrho_plain=logrho, ref_phi=refp, ref_rho=refr, split_ok=split_ok, cst=st, **coords,
    )
    out["frame"] = torch.stack((kap.clamp_min(1e-9).log(), Ek.clamp_min(1e-9).log(), Mj.clamp_min(1e-9).log()), -1)
    out["row_ok"] = (split_ok | ~act).all(1) & (n >= 1)
    pmask = (slot[None, :, None] > slot[None, None, :]) & act[..., None] & mask_b[:, None, :]
    rb, sj, pi_idx = pmask.nonzero(as_tuple=True)
    QQ, _ = H.mass_excess(mat, actual_m[:, :, None] + actual_m[:, None, :])
    invalid = torch.eye(M, dtype=torch.bool, device=dev)[None] | ~mask_b[:, :, None] | ~mask_b[:, None, :]
    cm = QQ.masked_fill(invalid, torch.inf).cummin(2).values
    QN = torch.cat((torch.full_like(cm[..., :1], torch.inf), cm[..., :-1]), 2)
    out.update(pair_index91(pd, rb, sj, pi_idx, Ru, Mj, m, lo, fixedE, kap, above, fiber, QN, scales,
                            qmax=qmax, broad_clip=broad_clip))
    out.update(tail_geometry91(pd, mask_b, n, var_dep, m, Ru, Mj, Ptot, kmag.double(), QN, scales,
                               qmax=qmax, broad_clip=broad_clip))
    out = sanitise91(out)
    # precision91 v4+: terminal_floor(include_zero=True) strict measured variable remnant guard
    dep_l = dep.long()
    fl_dep = lower[row, dep_l].double()
    selected = row[variable[row, dep_l].bool() & (dep_l > 0) & (fl_dep >= 0)]
    if len(selected):
        excess = signed_mass_margin(pd[selected, dep_l[selected]], fl_dep[selected])
        inside = (excess > 0) & (pd[selected, dep_l[selected], 0] > 0)
        outside = selected[~inside]
        out["row_ok"][outside] = False
        out["split_ok"][outside, dep_l[outside] - 1] = False
    return out


# ---------------------------------------------------------------------------
# 4. Partner Decoding & Precision91 Log-Width Grid Scoring / Sampling
# ---------------------------------------------------------------------------
def partner_energy_details91(g: dict[str, Tensor], mi: Tensor, mj: Tensor, fixedE: Tensor, Q: Tensor,
                             Qleft: Tensor | None = None, Qright: Tensor | None = None, *,
                             qmax: float = 10.0, broad_clip: bool = False):
    kmm = 0.5 * Q * (Q + 2 * (mi + mj))
    Qgap = g["Qhi"] - Q if Qright is None else Qright + (g["Qhi"] - qmax).clamp_min(0)
    gap_hi = 0.5 * Qgap * (g["Qhi"] + Q + 2 * (mi + mj))
    gap_lo = None
    if Qleft is not None:
        clipped_lo = comoving_gap(g["Emax"], g["pmax"], g["Ep"], g["w"], mi, mj)
        same_lo = 0.5 * Qleft * (g["Qlo"] + Q + 2 * (mi + mj))
        gap_lo = torch.where(~g["threshold"], same_lo, kmm - clipped_lo)
    return energy_window_details91(
        kmm, g["Ep"], g["w"], mi, mj, g["Emax"], fixedE, gap_hi=gap_hi, gap_lo=gap_lo,
        Tmax=g["Tmax"], soft=g["soft"], pmax=g["pmax"], broad_clip=broad_clip,
    )


def partner_decode91(R: Tensor, M: Tensor, pi: Tensor, mi: Tensor, mj: Tensor, lo: Tensor, fixedE: Tensor,
                     Q: Tensor, yE: Tensor, psi: Tensor, *, yhi=None, Qleft=None, Qright=None,
                     geometry=None, qmax: float = 10.0, broad_clip: bool = False):
    g = partner_geometry91(R, M, pi, mi, mj, lo, fixedE) if geometry is None else geometry
    m = Q + mi + mj
    kmm = 0.5 * Q * (Q + 2 * (mi + mj))
    Elo, Ehi, width, delta = partner_energy_details91(g, mi, mj, fixedE, Q, Qleft, Qright,
                                                      qmax=qmax, broad_clip=broad_clip)
    yhi_t = 1 - yE if yhi is None else yhi
    Tlo = lower_kinetic91(kmm, g["Ep"], g["w"], mi, mj, Elo)
    Tmax = g["Tmax"]
    Thi = torch.where(delta == 0, Tmax, Tlo + width)
    room = torch.where(fixedE, 0.0, yhi_t * width + delta)
    Tfree = torch.where(yE < 0.5, Tlo + yE * width, Thi - yhi_t * width)
    Tsoft = torch.where(room <= 0.5 * Tmax, Tmax - room, Tlo + yE * width)
    T = torch.where(fixedE, Tmax, torch.where(g["soft"], Tsoft, Tfree))
    E = mj + T
    p = (T * (T + 2 * mj)).clamp_min(0).sqrt()
    wp = g["w"] * p
    gap = comoving_gap(E, p, g["Ep"], g["w"], mi, mj)
    om, op = (kmm - gap) / wp, (gap + 2 * wp - kmm) / wp
    c = (op - om) * 0.5
    s = (om * op).clamp_min(0).sqrt()
    n = c[:, None] * g["vh"] + s[:, None] * (psi.cos()[:, None] * g["e1"] + psi.sin()[:, None] * g["e2"])
    v = torch.einsum("nij,nj->ni", g["B"], n)
    pj = torch.einsum("nij,nj->ni", boost_matrix(R, M), torch.cat((E[:, None], p[:, None] * v), -1))
    ok = partner_value_ok(Q, g["Qlo"], g["Qhi"].clamp_max(qmax), m, p, g["w"], fixedE, width)
    ok &= (om >= -1e-9) & (op >= -1e-9) & torch.isfinite(pj).all(-1)
    return dict(
        pj=pj, E=E, p=p, K=kmm + mi * mj, Elo=Elo, Ehi=Ehi, ok=ok,
        cos_alpha=c, above=2 * M * room, m_lo=g["m_lo"], m_hi=g["m_hi"], w=g["w"],
    )


def swap_first91(R: Tensor, M: Tensor, pi: Tensor, mi: Tensor, ma: Tensor, mb: Tensor, md: Tensor,
                 Q: Tensor, yE: Tensor, psi: Tensor, *, yhi=None, Qleft=None, Qright=None,
                 qmax: float = 10.0, broad_clip: bool = False):
    floor = ma + md
    dec = partner_decode91(
        R, M, pi, mi, mb, floor, torch.zeros_like(floor, dtype=torch.bool), Q, yE, psi,
        yhi=yhi, Qleft=Qleft, Qright=Qright, qmax=qmax, broad_clip=broad_clip,
    )
    q = torch.einsum("nxy,ny->nx", inverse_boost_matrix(R, M), dec["pj"])
    Mp = (floor.square() + dec["above"].clamp_min(0)).sqrt()
    Erec = ((M - mb) * (M + mb) + Mp.square()) / (2 * M)
    Rp = torch.einsum("nij,nj->ni", boost_matrix(R, M), torch.cat((Erec[:, None], -q[:, 1:]), -1))
    return dict(
        pb=dec["pj"], Rp=Rp, Mp=Mp, ok=dec["ok"], m_lo=dec["m_lo"], m_hi=dec["m_hi"],
        excess=dec["above"] / (Mp + floor),
    )


def partner_window_check(q_head: C2FHead, geometry: dict[str, Tensor], mi: Tensor, mj: Tensor,
                         fixed: Tensor, fiber: Tensor, scales: dict[str, float], *, qmax: float = 10.0) -> Tensor:
    args = partner_parameters(geometry, mi, mj, fixed, torch.where(fixed, 0.0, fiber), scales, qmax=qmax)
    _, width = H.bounded_window(*args, centered=True)
    logw = tb_log_width(*args)
    tiny = tb_requires_log_width(logw)
    ok = (width > 0) & ~tiny
    if bool(tiny.any()):
        _, ok[tiny] = tb_single_leaf(q_head, args[0][tiny], logw[tiny])
    return (geometry["w"] > 1e-12) & (args[1] > args[0]) & ok
