"""Composite-group role features, excess features, and split_geometry91 / term_fields91."""
from __future__ import annotations

import math  # noqa: F401
from typing import Any

import torch
from torch import Tensor

from ..brc import u_from_tlin
from ..charts import chart91 as H
from ..charts.geom91 import (
    LOG_UNIT_WIDTH,  # noqa: F401
    UNIT_WIDTH,  # noqa: F401
    above_fiber,
    carried_excess,  # noqa: F401
    energy_window_details91,  # noqa: F401
    frame,
    group_xs_distances,
    group_xs_log_width,  # noqa: F401
    group_xs_needs_unit,  # noqa: F401
    kdot91,
    lower_kinetic91,  # noqa: F401
    mass_of,
    mass_window,  # noqa: F401
    mercator_from_direction,
    pair_kmm_matrix,
    polar_geometry,  # noqa: F401
    radial_parameters,  # noqa: F401
    ref_dir,
    rest_fiber,
    rest_view,
    signed_mass_margin,  # noqa: F401
    split_coordinates,
    sum_internal_kmm,
    transverse_basis,  # noqa: F401
    two_body,
    xi_encode_details91,  # noqa: F401
    xi_parameters91,  # noqa: F401
    xi_window_details91,  # noqa: F401
)
from ..charts.geom_base import (
    LAM,
    S_GRID,
    TINY,
    b_scalar,  # noqa: F401
    boost_matrix,
    direction_from_mercator,
    emit,
    inverse_boost_matrix,
    pair_excess,
    u_q_of,
)
from .composite_constants import (
    DELTA,
    K_MT,
    K_OT,
    K_SOT,
    MCAP,
    N_ROLE,  # noqa: F401
    N_X,  # noqa: F401
    REST_FIXED,
    REST_FREE,
    REST_VARDEP,
)
from .masks import (
    poly_bits_to_mask,
    poly_popcount,
    poly_span_gaps,
    poly_sum_m,
    poly_sum_p,
)


# ---------------------------------------------------------------------------
# K91 V2 Composite Split Kinematics (width-polymorphic & explicit qmax)
# ---------------------------------------------------------------------------
def bit_counts(m: Tensor, rows: Tensor, bits: Tensor, M: int) -> tuple[Tensor, Tensor]:
    members = poly_bits_to_mask(bits, M, batch_ndim=1)
    mm = m[rows, :M] > 0
    return (mm & members).sum(1), (~mm & members).sum(1)


def group_mass(p: Tensor, m: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    return H.mass_excess(sum_internal_kmm(pair_kmm_matrix(p, m, mask)), torch.where(mask, m, 0.0).sum(-1))


def role_feats(code: Tensor, Msys: Tensor, MS: Tensor, kap: Tensor, nrest: Tensor, sizeS: Tensor, restdep: Tensor, comp: Tensor) -> Tensor:
    k = torch.nn.functional.one_hot(code.long(), 5).double()
    return torch.cat(
        (
            k,
            torch.stack(
                (
                    torch.log(Msys.clamp_min(1e-9)) / 5,
                    torch.where(MS > 0, torch.log(MS.clamp_min(1e-9)) / 5, torch.zeros_like(MS)),
                    torch.log(kap.clamp_min(1e-9)) / 5,
                    nrest.double() / 6,
                    sizeS.double() / 6,
                    restdep.double(),
                    comp.double(),
                ),
                -1,
            ),
        ),
        -1,
    )


def xfeats(size: Tensor, sx: Tensor, xshi: Tensor, Msys: Tensor, is_sub: Tensor, span: Tensor, ngap: Tensor, *, qmax: float = 10.0) -> Tensor:
    uq = u_q_of(qmax)
    return torch.stack(
        (
            size.double() / 6,
            sx,
            torch.asinh(xshi.clamp_min(0) / S_GRID) / uq,
            torch.log(Msys.clamp_min(1e-9)) / 5,
            is_sub.double(),
            span.double() / 10,
            ngap.double() / 10,
            torch.log(xshi.clamp_min(1e-9)) / 5,
        ),
        -1,
    )


def window(R: Tensor, m_o: Tensor, lo: Tensor, A: Tensor, rest_kind: Tensor, kmag: Tensor, W: Tensor) -> dict[str, Tensor]:
    M = mass_of(R)
    L, Bas, Lb = inverse_boost_matrix(R, M), frame(R, M), boost_matrix(R, M)
    kap = M - m_o - lo
    Ek = kdot91(kmag, R, M) / M
    Ptot = torch.zeros_like(R)
    Ptot[:, 0] = W
    refp, refr = ref_dir(L, Bas, Ptot)
    return dict(M=M, L=L, Bas=Bas, Lb=Lb, kap=kap, Ek=Ek, ref_phi=refp, ref_rho=refr, lo=lo, A=A, m_o=m_o, rest_kind=rest_kind)


def emit_object(wd: dict[str, Tensor], above: Tensor, up: Tensor, u_or_c: Tensor, phi: Tensor, m_rest: Tensor, *, from_c: bool = True):
    fixedE = wd["rest_kind"] == REST_FIXED
    M, m_o = wd["M"], wd["m_o"]
    Mn = torch.where(fixedE, m_rest, (wd["lo"].square() + above.clamp_min(0)).sqrt())
    E, ps = two_body(M, m_o, up.clamp_min(0))
    if from_c:
        Y = (4 * wd["Ek"] * ps / LAM).clamp_min(TINY)
        u = u_from_tlin(u_or_c, Y)
    else:
        u = u_or_c
    nb = direction_from_mercator(u, phi)
    po, rec = emit(wd["Lb"], wd["Bas"], M, m_o, Mn, E, ps, nb)
    return po, rec, Mn, ps, u


def remx_fields(m: Tensor, tb: Tensor, M: Tensor, kap: Tensor, restb: Tensor, MS: Tensor, sizeS: Tensor, Mb: int, *, qmax: float = 10.0):
    xshi = torch.minimum(torch.full_like(kap, DELTA), kap.clamp_min(0))
    f_, l_, gbits = poly_span_gaps(restb, Mb)
    nrest = poly_popcount(restb, Mb, batch_ndim=1)
    sx = poly_sum_m(m, tb, restb, Mb)
    one = torch.ones_like(nrest, dtype=torch.bool)
    xf = xfeats(nrest, sx, xshi, M, one, l_ - f_ + 1, poly_popcount(gbits, Mb, batch_ndim=1), qmax=qmax)
    role = role_feats(torch.full_like(nrest, 4), M, MS, kap, nrest, sizeS, ~one, one)
    return xshi, gbits, xf, role


def split_geometry91(
    R: Tensor,
    q: Tensor,
    m_o: Tensor,
    lo: Tensor,
    A: Tensor,
    rest_kind: Tensor,
    m_rest: Tensor,
    kmag: Tensor,
    W: Tensor,
    *,
    scales: dict[str, float],
    fiber: Tensor | None = None,
    parent_mass: Tensor | None = None,
    stable_above: Tensor | None = None,
    object_rest_excess: Tensor | None = None,
    stable_up: Tensor | None = None,
) -> dict[str, Tensor]:
    Mtrue = mass_of(R) if parent_mass is None else parent_mass
    physical = Mtrue > 0
    neutral = torch.zeros_like(R)
    neutral[:, 0] = 1
    R_safe = torch.where(physical[:, None], R, neutral)
    M = torch.where(physical, Mtrue, 1.0)
    E, v, L, Bas = rest_view(R_safe, M, q)
    boost_ps = v.norm(dim=-1)
    free = rest_kind == REST_FREE
    hp = rest_kind == REST_VARDEP
    zpres = free | hp
    kap = M - m_o - lo
    up = 2 * M * boost_ps.square() / (E + m_o).clamp_min(TINY)
    if object_rest_excess is not None:
        assert stable_above is not None
        stable_next = (lo.square() + stable_above.clamp_min(0)).sqrt()
        next_gap = stable_above / (stable_next + lo).clamp_min(TINY)
        kap = object_rest_excess + torch.where(zpres, next_gap, 0.0)
    span = kap * (kap + 2 * lo)
    if object_rest_excess is not None:
        recoil_mass = torch.where(zpres, stable_next, m_rest)
        ps = H.pstar(object_rest_excess, m_o, recoil_mass)
        up = 2 * M * (ps / (torch.hypot(ps, m_o) + m_o).clamp_min(TINY)) * ps
    elif stable_up is not None:
        up = stable_up
    above = span - up
    if stable_above is not None:
        above = torch.where(up < span / 2, above, stable_above)
        up = torch.where(up < span / 2, up, span - above)
    Mnext = torch.where(zpres, (lo.square() + above.clamp_min(0)).sqrt(), m_rest)
    _, ps_free = two_body(M, m_o, up.clamp_min(0))
    ps = torch.where(zpres, ps_free, H.pstar(kap, m_o, m_rest))
    ps_ratio = torch.where(zpres, ps / M, H.pstar_over_mass(kap, m_o, m_rest))
    u, phi = mercator_from_direction(v / boost_ps.clamp_min(TINY)[:, None])
    kR = kdot91(kmag, R_safe, M)
    Ek = kR / M
    Y = (4 * kR * ps_ratio / LAM).clamp_min(TINY)
    fib = torch.zeros_like(M) if fiber is None else fiber
    coords, jac, rok = split_coordinates(M, m_o, lo, A, kap, above, up, Mnext, u, Y, free, hp, fib, scales)
    rho_raw = ps_ratio.log() + torch.where(zpres, Mnext.log(), -torch.full_like(M, 2).log())
    _, jc, _, _ = H.polar(u, Y, scales["e"])
    base = rho_raw - jc
    rho = rho_raw - jac
    Ptot = torch.zeros_like(R_safe)
    Ptot[:, 0] = W
    refp, refr = ref_dir(L, Bas, Ptot)
    physical = physical & (ps > 0) & torch.isfinite(u) & torch.isfinite(refp) & torch.isfinite(refr)
    ok = physical & rok & torch.isfinite(rho)
    xi_phys = (lo - A) + above / (Mnext + lo).clamp_min(TINY)
    return dict(
        xi_phys=xi_phys, u=u, phi=phi, logY=Y.log(), Ek=Ek, ps=ps, logrho=rho, logrho_base=base,
        ref_phi=refp, ref_rho=refr, kap=kap, Mnext=Mnext, M=Mtrue, ok=ok, zpres=zpres, hp=hp, lo=lo, A=A,
        rem_ok=physical & (above > 0) & (up > 0) & (kap > 0) & torch.isfinite(base), **coords,
    )


def term_fields91(
    rc: dict[str, Tensor],
    tb: Tensor,
    tj: Tensor,
    kind: Tensor,
    sysb: Tensor,
    sysdep: Tensor,
    objb: Tensor,
    restb: Tensor,
    restdep: Tensor,
    depth: Tensor,
    Sb: Tensor,
    Mb: int,
    *,
    scales: dict[str, float],
    qmax: float = 10.0,
) -> dict[str, Any]:
    p, m = rc["p"], rc["m"]
    R = poly_sum_p(p, tb, sysb, Mb) + sysdep.to(p.dtype)[:, None] * rc["pdep"][tb]
    q = poly_sum_p(p, tb, objb, Mb)
    comp = (kind == K_OT) | (kind == K_SOT)
    px, mx = p[tb, :Mb], m[tb, :Mb]
    slots = torch.arange(Mb, device=p.device)[None]
    dep_slot = slots == rc["dep"][tb, None]
    vd = rc["var_dep"][tb]
    actual_m = torch.where(vd[:, None] & dep_slot, mass_of(px), mx)
    obj_mask = poly_bits_to_mask(objb, Mb, batch_ndim=1)
    xs_raw, mo = group_mass(px, actual_m, obj_mask)
    m_o = torch.where(comp, mo, m[tb, tj])
    sys_mask = poly_bits_to_mask(sysb, Mb, batch_ndim=1) | (sysdep[:, None] & dep_slot)
    sys_excess, M = group_mass(px, actual_m, sys_mask)
    rest_mask = poly_bits_to_mask(restb, Mb, batch_ndim=1) | (restdep[:, None] & dep_slot)
    rest_actual_mass = torch.where(rest_mask, actual_m, 0.0).sum(-1)
    rest_kmm = sum_internal_kmm(pair_kmm_matrix(px, actual_m, rest_mask))
    nrest = poly_popcount(restb, Mb, batch_ndim=1)
    srest = poly_sum_m(m, tb, restb, Mb)
    lo = srest + restdep.to(p.dtype) * rc["mdep"][tb]
    A = srest + restdep.to(p.dtype) * rc["adep"][tb]
    stable_above = (rest_actual_mass - lo) * (rest_actual_mass + lo) + 2 * rest_kmm
    single = (nrest == 1) & ~restdep
    deponly = (nrest == 0) & restdep
    rk = torch.where(
        deponly,
        torch.where(vd, REST_VARDEP, REST_FIXED),
        torch.where(single, REST_FIXED, REST_FREE),
    )
    m_rest = torch.where(deponly, rc["mdep"][tb], srest)
    km, k0 = bit_counts(m, tb, restb, Mb)
    km = km + (restdep & (rc["mdep"][tb] > 0))
    k0 = k0 + (restdep & (rc["mdep"][tb] == 0))
    variable = vd & restdep
    fiber = above_fiber(rest_fiber(km, k0, variable, rc["mdep"][tb]).to(m), lo)
    recoil = poly_sum_p(p, tb, restb, Mb) + restdep.to(p.dtype)[:, None] * rc["pdep"][tb]
    recoil_mass = torch.where(rk == REST_FIXED, m_rest, (rest_actual_mass.square() + 2 * rest_kmm).sqrt())
    pair_q, _ = pair_excess(q, recoil, m_o, recoil_mass)
    gm = split_geometry91(
        R, q, m_o, lo, A, rk, m_rest, rc["kmag"][tb], rc["W"][tb],
        scales=scales, fiber=fiber, parent_mass=M, stable_above=stable_above, object_rest_excess=pair_q,
    )
    sx = poly_sum_m(m, tb, objb, Mb)
    _, MS = group_mass(px, actual_m, poly_bits_to_mask(Sb, Mb, batch_ndim=1))
    floor_is_partition = (sys_mask == (rest_mask | obj_mask)).all(1) & ~(rest_mask & obj_mask).any(1)
    floor_delta = torch.where(sys_mask, actual_m - mx, 0.0).sum(-1)
    phys = torch.where(comp & floor_is_partition, sys_excess + floor_delta, gm["M"] - lo - sx)
    cut = torch.minimum(torch.full_like(sx, DELTA), MCAP - sx)
    xshi_raw = torch.minimum(cut, phys)
    axm, ax0 = bit_counts(m, tb, objb, Mb)
    ax = H.fiber_exponent(axm, ax0, object_mass=True).to(m)
    at = torch.where(phys <= cut, rest_fiber(km + 1, k0, variable, rc["mdep"][tb]).to(m), 0.0)
    left, right, xshi, jx = group_xs_distances(xs_raw, torch.zeros_like(sx), xshi_raw, scales["xs0"], scales["xs0"], ax, at)
    xs = torch.where(left <= right, left, xshi - right)
    code = torch.where(
        kind == K_MT, 0, torch.where(kind == K_OT, 1, torch.where(kind == K_SOT, 4, torch.where(depth == 2, 3, 2)))
    )
    sizeS = poly_popcount(Sb, Mb, batch_ndim=1)
    role = role_feats(code, gm["M"], MS, gm["kap"], nrest, sizeS, restdep, comp)
    role_x = role_feats(code, gm["M"], torch.where(kind == K_OT, 0.0, MS), gm["M"] - sx - lo, nrest, sizeS, restdep, comp)
    first_, last_, gbits = poly_span_gaps(objb, Mb)
    gbits = torch.where(comp[:, None] if gbits.ndim == 2 else comp, gbits, 0)
    xf = xfeats(
        poly_popcount(objb, Mb, batch_ndim=1), sx, xshi_raw, gm["M"], kind == K_SOT,
        last_ - first_ + 1, poly_popcount(gbits, Mb, batch_ndim=1), qmax=qmax,
    )
    obj_ok = ~comp | ((m_o > 0) & (xs_raw > 0) & (xs_raw <= xshi_raw) & (xshi > 0) & torch.isfinite(jx))
    return dict(
        gm=gm, comp=comp, m_o=m_o, xs=xs, xshi=xshi, xsleft=left, xsright=right, xlogjac=jx,
        role=role, role_x=role_x, xfeat=xf, gbits=gbits, ok=gm["ok"] & obj_ok, R=R, q=q, rk=rk,
        m_rest=m_rest, lo=lo, A=A, obj_ok=obj_ok,
    )
