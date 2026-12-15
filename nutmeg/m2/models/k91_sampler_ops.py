"""Low-level radial, angular, pair, and excess draw primitives for K91 ancestral sampling."""
from __future__ import annotations

import math  # noqa: F401
from typing import Any

import torch
import torch.nn.functional as F  # noqa: F401

from ..charts import chart91 as H
from ..charts import geom91 as G91
from ..charts.c2f import (
    mass_window,
    regular_grid_sample_xi,
    suffix_mass,  # noqa: F401
    tb_draw_single_leaf,
    tb_invert_fraction,
    tb_log_width,
    tb_requires_log_width,
    tb_single_leaf,
)
from ..charts.distributions import tmol_sample_distances, vm_mix_sample91
from ..charts.geom_base import (
    LAM,
    TINY,
    b_fourier,  # noqa: F401
    b_scalar,  # noqa: F401
    boost_matrix,
    direction_from_mercator,
    emit,
    frame,
    inverse_boost_matrix,  # noqa: F401
    lepton_slot,  # noqa: F401
    mass_of,  # noqa: F401
    mercator_from_direction,
    pair_features,  # noqa: F401
    ref_dir,  # noqa: F401
    step_rec,  # noqa: F401
    step_wl,  # noqa: F401
    stock_lepton_table,  # noqa: F401
    two_body,  # noqa: F401
)
from ..charts.geom_base import setup as chart_setup  # noqa: F401
from ..charts.recoil91 import (
    carried_excess,  # noqa: F401
    emit_terminal_zero_floor,  # noqa: F401
    encode_massive_remnant,  # noqa: F401
    encode_terminal_photon,  # noqa: F401
    group_xs_log_width,
    group_xs_needs_unit,
    partner_sample_bounded,
)
from ..geometry.composite_vocab import (
    DELTA,  # noqa: F401
    MCAP,  # noqa: F401
    NCLS,  # noqa: F401
    NIN,  # noqa: F401
    NSP,  # noqa: F401
    REST_FIXED,  # noqa: F401
    REST_FREE,  # noqa: F401
    REST_VARDEP,  # noqa: F401
    bit_counts,  # noqa: F401
    class_plan,  # noqa: F401
    emit_object,  # noqa: F401
    remx_fields,  # noqa: F401
    role_feats,  # noqa: F401
    spc_table,  # noqa: F401
    split_geometry91,  # noqa: F401
    vocab_tensor,  # noqa: F401
    xfeats,  # noqa: F401
)
from ..geometry.composite_vocab import window as composite_window  # noqa: F401
from ..geometry.masks import (
    mask128_or_reduce,
    poly_any,  # noqa: F401
    poly_bit,  # noqa: F401
    poly_bits_to_mask,  # noqa: F401
    poly_popcount,  # noqa: F401
    poly_range,  # noqa: F401
    poly_span_gaps,  # noqa: F401
    poly_sum_m,  # noqa: F401
    poly_test,  # noqa: F401
    poly_zeros,  # noqa: F401
    uses_mask128,  # noqa: F401
)
from .k91_nll import qfeat, ref_vec
from .trunk90 import (
    canonicalize_enc_chart,  # noqa: F401
    chooser_draw,  # noqa: F401
    chooser_features,  # noqa: F401
    count_encode,  # noqa: F401
    free_mask,  # noqa: F401
    masked_log_softmax,  # noqa: F401
    remaining_counts,  # noqa: F401
    to_standard,  # noqa: F401
)

NS_MAX: int = 24
SEED_C63: int = 250000000


def _bits_equal(a: torch.Tensor, b: torch.Tensor, use128: bool) -> torch.Tensor:
    return (a == b).all(-1) if use128 else (a == b)


def _bits_claimed(act: torch.Tensor, r_bits: torch.Tensor, use128: bool) -> torch.Tensor:
    if use128:
        masked = torch.where(act[..., None], r_bits, torch.zeros_like(r_bits))
        return mask128_or_reduce(masked, dim=1)
    return torch.where(act, r_bits, torch.zeros_like(r_bits)).sum(1)


def _partner_win91(mdl: Any, geometry: dict[str, Any], mi: torch.Tensor, mj: torch.Tensor, fixed: torch.Tensor, fiber: torch.Tensor) -> torch.Tensor:
    args = G91.partner_parameters(geometry, mi, mj, fixed, torch.where(fixed, 0.0, fiber), mdl.chart91_scales)
    _, width = H.bounded_window(*args, centered=True)
    logw = tb_log_width(*args)
    tiny = tb_requires_log_width(logw)
    ok = (width > 0) & ~tiny
    if bool(tiny.any()):
        _, ok[tiny] = tb_single_leaf(mdl.q_head, args[0][tiny], logw[tiny])
    return (geometry["w"] > 1e-12) & (args[1] > args[0]) & ok


def _qc_args91(mdl: Any, kapa: torch.Tensor, ma: torch.Tensor, mb: torch.Tensor):
    sc = mdl.chart91_scales
    exp = torch.where((ma > 0) & (mb > 0), 0.5, 1.0)
    return torch.zeros_like(kapa), kapa, sc["qc0"], sc["qc0_hi"], exp, 0.5


def _composite_win91(mdl: Any, kapa: torch.Tensor, ma: torch.Tensor, mb: torch.Tensor) -> torch.Tensor:
    _, width = H.bounded_window(*_qc_args91(mdl, kapa, ma, mb), centered=True)
    return (kapa > 0) & (kapa < float(mdl.qmax)) & (width > 0)


def _radial_feature91(above, up, kap, lo, a_anchor, a0, u0, af, au):
    w = mass_window(kap.clamp_min(0), lo, a_anchor)
    mn = (lo.square() + above.clamp_min(0)).sqrt()
    z, _, _, _ = H.radial(above, up, w["S"], w["d"], mn, a0, u0, af, au)
    return z


def _radial_draw91(mdl: Any, g, m_tot, m_slot, lo, a_anchor, kap, m_rest, zp, hp, fiber, gen, skip=None):
    span = (kap * (kap + 2.0 * lo)).clamp_min(0.0)
    above = torch.zeros_like(span)
    up = torch.where(zp, 0.0, kap * (kap + 2.0 * m_rest))
    raw = torch.zeros_like(span)
    known = (m_tot > 0) & (kap > 0) & torch.isfinite(m_tot) & torch.isfinite(lo) & torch.isfinite(a_anchor)
    ok = known.clone()
    a0, u0, af, au = G91.radial_parameters(m_tot, m_slot, lo, fiber, mdl.chart91_scales)
    mp = zp & ~hp & known
    if skip is not None:
        mp = mp & ~skip
    ih = (hp & known).nonzero().flatten()
    if len(ih):
        t0 = u0[ih] / (2.0 * m_tot[ih])
        upper, width = G91.xi_window_details91(lo[ih], a_anchor[ih], kap[ih], t0, au[ih], mdl.chart91_scales)
        _, _, _, good, left, right = regular_grid_sample_xi(mdl.xi_head, g[ih], upper - width, upper, generator=gen, width=width)
        front, gap = G91.xi_inverse_distances91(left, right, lo[ih], kap[ih], t0, au[ih], mdl.chart91_scales)
        above[ih] = front * (front + 2.0 * lo[ih])
        up[ih] = gap * ((kap[ih] + lo[ih]) + (lo[ih] + front))
        ok[ih] = good & (above[ih] > 0) & (up[ih] > 0)
        raw[ih] = _radial_feature91(above[ih], up[ih], kap[ih], lo[ih], a_anchor[ih], a0[ih], u0[ih], af[ih], au[ih])
    im = mp.nonzero().flatten()
    if len(im):
        w = mass_window(kap[im].clamp_min(0.0), lo[im], a_anchor[im])
        args = span[im], w["S"], w["d"], a0[im], u0[im], af[im], au[im]
        zl, zh = H.radial_window(*args, centered=True)
        origin = H.radial_origin(*args)
        scale, loc = mdl.scale[0].double(), mdl.loc[0].double()
        weights, mean, logs = mdl._mol_split(mdl.head_z(g[im]), mdl.components)
        valid = torch.isfinite(zl) & torch.isfinite(zh) & (zh > zl) & w["feasible"]
        mean = mean.double() - ((origin - loc) / scale)[:, None]
        mean = torch.where(valid[:, None], mean, 0.0)
        draw = tmol_sample_distances(
            (weights, mean, logs),
            torch.where(valid, zl / scale, -1.0),
            torch.where(valid, zh / scale, 1.0),
            generator=gen,
        )
        zc = draw.value
        ab, um = H.radial_inverse(draw.left * scale, *args, centered=True, upper_distance=draw.right * scale)
        above[im], up[im] = ab, um
        raw[im] = zc * scale + origin
        ok[im] = valid & torch.isfinite(ab) & (ab > 0) & (um > 0)
    return above, up, raw, ok


def _plain_direction91(mdl: Any, g, zs, y_val, ref, refw, pool, gen):
    valid = (
        (y_val > 0)
        & torch.isfinite(y_val)
        & torch.isfinite(zs)
        & torch.isfinite(g).all(-1)
        & torch.isfinite(ref).all(-1)
        & torch.isfinite(refw)
        & torch.isfinite(pool).all(-1)
    )
    ref = torch.where(valid[:, None], ref, 0.0)
    refw = torch.where(valid, refw, 0.0)
    pool = torch.where(valid[:, None], pool, 0.0)
    y_val = torch.where(valid, y_val, 1.0)
    g = torch.where(valid[:, None], g, 0.0)
    zs = torch.where(valid, zs, 0.0)
    plo, phi = H.polar_window(y_val, mdl.chart91_scales["e"])
    p_mol = mdl._mol_split(mdl.head_c(mdl.c_input(g, zs, y_val.log())), mdl.components)
    draw = tmol_sample_distances(p_mol, mdl.std_c(plo), mdl.std_c(phi), generator=gen)
    cs = draw.value
    scale = mdl.scale[1].double()
    u = H.polar_inverse_distances(draw.left * scale, draw.right * scale, y_val, mdl.chart91_scales["e"])
    ph, exhausted = vm_mix_sample91(*mdl.phi_params(g, zs, cs, ref, refw, pool), generator=gen)
    return u, ph, exhausted, valid & torch.isfinite(u) & torch.isfinite(ph)


def _draw_dir91(mdl: Any, h, role: int, log_y, refp, refr, extra, gen):
    ref, refw = ref_vec(refp, refr)
    y_val = log_y.exp()
    valid = (
        (y_val > 0)
        & torch.isfinite(y_val)
        & torch.isfinite(ref).all(-1)
        & torch.isfinite(extra).all(-1)
        & torch.isfinite(h).all(-1)
    )
    h = torch.where(valid[:, None], h, 0.0)
    y_val = torch.where(valid, y_val, 1.0)
    ref = torch.where(valid[:, None], ref, 0.0)
    refw = torch.where(valid, refw, 0.0)
    extra = torch.where(valid[:, None], extra, 0.0)
    lo, hi = H.polar_window(y_val, mdl.chart91_scales["e"])
    cpar, _ = mdl.dir_params(h, role, y_val.log(), refw, extra, ref)
    draw = tmol_sample_distances(cpar, mdl.std_c(lo), mdl.std_c(hi), generator=gen)
    cs = draw.value
    _, ppar = mdl.dir_params(h, role, y_val.log(), refw, extra, ref, cs=cs)
    ph, exhausted = vm_mix_sample91(*ppar, generator=gen)
    scale = mdl.scale[1].double()
    u = H.polar_inverse_distances(draw.left * scale, draw.right * scale, y_val, mdl.chart91_scales["e"])
    return torch.where(valid, u, torch.nan), ph, cs, exhausted


def _draw_pair91(mdl: Any, h, r_vec, m_tot, pi, mi, mj, lo, fixed, fiber, gen, *, kinetic_excess=None):
    sc = mdl.chart91_scales
    fiber = torch.where(fixed, 0.0, fiber)
    g = G91.partner_geometry91(r_vec, m_tot, pi, mi, mj, lo, fixed, kinetic_excess=kinetic_excess)
    args = G91.partner_parameters(g, mi, mj, fixed, fiber, sc)
    q_val, okq, qleft, qright = partner_sample_bounded(mdl.q_head, h, args, gen)
    _, _, d_e, delta = G91.partner_energy_details91(g, mi, mj, fixed, q_val, qleft, qright)
    qf = qfeat(q_val, g["Qlo"], g["Qhi"], qmax=float(mdl.qmax))
    tl, th = H.energy_window(q_val, sc["e_y"])
    draw = tmol_sample_distances(mdl.y_params(h, qf), tl, th, generator=gen)
    t = torch.where(fixed, 0.0, draw.value)
    r0 = sc["D0"] * (2.0 * lo + sc["D0"]) / (2.0 * m_tot)
    y, top = H.energy_inverse_distances(
        t, delta, torch.where(d_e > 0, d_e, 1.0), r0, fiber, sc["e_y"], lower_distance=draw.left, upper_distance=draw.right
    )
    y, top = torch.where(fixed, 0.5, y), torch.where(fixed, 0.5, top)
    psi, exhausted = vm_mix_sample91(*mdl.psi_params(h, qf, t), generator=gen)
    extra = {} if kinetic_excess is None else {"geometry": g}
    dec = G91.partner_decode91(r_vec, m_tot, pi, mi, mj, lo, fixed, q_val, y, psi, yhi=top, Qleft=qleft, Qright=qright, **extra)
    _, jq, _, _ = H.bounded(q_val, *args, distance_lo=qleft, distance_hi=qright)
    _, je, _, _ = H.energy(y, delta, torch.where(d_e > 0, d_e, 1.0), r0, fiber, sc["e_y"], distance_hi=top)
    dec["ok"] = dec["ok"] & torch.isfinite(jq) & (fixed | (torch.isfinite(je) & (dec["above"] > 0)))
    return dec, qf, y, exhausted, okq


def _draw_xs91(mdl: Any, h, top, al, ah, gen):
    scale = mdl.chart91_scales["xs0"]
    narrow = group_xs_needs_unit(top, scale, al, ah) & torch.isfinite(h).all(1)
    if not bool(narrow.any()):
        valid = (top > 0) & torch.isfinite(top) & torch.isfinite(h).all(1)
        args = torch.zeros_like(top), torch.where(valid, top, 1.0), scale, scale, al, ah
        xs, good, left, right = partner_sample_bounded(mdl.xs_head, torch.where(valid[:, None], h, 0.0), args, gen)
        return xs, valid & good & (left > 0) & (right > 0)
    regular = ~narrow
    xs = torch.zeros_like(top)
    valid = torch.zeros_like(narrow)
    if bool(regular.any()):
        reg_ok = (top[regular] > 0) & torch.isfinite(top[regular]) & torch.isfinite(h[regular]).all(1)
        args_r = torch.zeros_like(top[regular]), torch.where(reg_ok, top[regular], 1.0), scale, scale, al[regular], ah[regular]
        xs_r, good_r, l_r, r_r = partner_sample_bounded(mdl.xs_head, torch.where(reg_ok[:, None], h[regular], 0.0), args_r, gen)
        xs[regular] = xs_r
        valid[regular] = reg_ok & good_r & (l_r > 0) & (r_r > 0)
    zero = torch.zeros_like(top[narrow])
    _, width_log = group_xs_log_width(top[narrow], scale, al[narrow], ah[narrow])
    u, v, support = tb_draw_single_leaf(mdl.xs_head, zero, width_log, gen)
    x, room = tb_invert_fraction(u, v, zero, top[narrow], scale, scale, al[narrow], ah[narrow])
    xs[narrow] = x
    valid[narrow] = support & (x > 0) & (room > 0)
    return xs, valid


def _decode_two_body91(r_vec, m_tot, m1, m2, excess, u, phi):
    ps = H.pstar(excess, m1, m2)
    basis, boost = frame(r_vec, m_tot), boost_matrix(r_vec, m_tot)
    n_vec = direction_from_mercator(u, phi)
    e1 = torch.hypot(m1, ps)
    p1, p2 = emit(boost, basis, m_tot, m1, m2, e1, ps, n_vec)
    return p1, p2, ps


def _emission_features91(mdl: Any, nb, ps, e_val, m_next, m_slot, lo, a_anchor, m_tot, ek, kap, zp, hp, fiber, az, em_above, em_up):
    u, phi = mercator_from_direction(nb)
    y_val = 4.0 * ek * ps / LAM
    safe_y = torch.where(y_val > 0, y_val, 1.0)
    up = 2.0 * m_tot * ps.square() / (e_val + m_slot).clamp_min(TINY)
    span = kap * (kap + 2.0 * lo)
    ab = (m_next - lo) * (m_next + lo)
    ab = torch.where(up < span / 2.0, span - up, ab)
    up = torch.where(up < span / 2.0, up, span - ab)
    known = zp & (em_above > 0) & (em_up > 0)
    uncertain = torch.minimum(ab, up) <= (32.0 * torch.finfo(m_tot.dtype).eps) * m_tot.square()
    recover = known & uncertain
    ab = torch.where(recover, em_above, ab)
    up = torch.where(recover, em_up, up)
    span_exact = ab + up
    kap_eff = torch.where(recover, span_exact / ((lo.square() + span_exact).sqrt() + lo), kap)
    geo, jac, ok = G91.split_coordinates(
        m_tot,
        m_slot,
        lo,
        a_anchor,
        kap_eff,
        ab,
        up,
        m_next,
        u,
        safe_y,
        zp & ~hp,
        zp & hp,
        fiber,
        mdl.chart91_scales,
        max_mass=torch.where(recover, kap_eff + lo, m_tot - m_slot),
    )
    valid = ok & torch.isfinite(jac) & torch.isfinite(u) & (y_val > 0) & (ps > 0)
    z = torch.where(zp, mdl.std_z(geo["z"]), torch.full_like(u, az))
    feat = torch.stack((z, mdl.std_c(geo["c"]), zp.to(u), torch.ones_like(u)), dim=-1)
    return torch.where(valid[:, None], feat, 0.0).to(mdl.dt), phi, valid


def _pool_sample(mdl: Any, g, tokens, p, lj, bj, j: int, mask):
    if j == 0:
        return torch.zeros(len(g), 2, device=g.device, dtype=mdl.dt)
    q = torch.einsum("bxy,biy->bix", lj, p[:, :j])
    v = torch.einsum("byx,biy->bix", bj, q[..., 1:])
    w = v.norm(dim=-1)
    feats = torch.stack((torch.log(w.clamp_min(1e-9)), v[..., 2] / w.clamp_min(TINY), torch.log(q[..., 0].clamp_min(1e-9))), dim=-1)
    tphi = torch.atan2(v[..., 1], v[..., 0])
    trho = v[..., :2].norm(dim=-1)
    dirs = torch.stack((torch.cos(tphi), torch.sin(tphi)), dim=-1)
    return mdl.pool(g, tokens[:, :j], feats, dirs, mask[:, :j] & (trho > 1e-9))


