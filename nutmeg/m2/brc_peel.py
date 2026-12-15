"""BRC on-shell truth projection and partner-relative two-body phase-space coordinates.

Promotes ``project_truth`` / ``chart_frame_cm`` (from retired ``_brc/full_event_cm_peel.py``) and
the partner-relative emission kinematics (from retired ``pdc29.py``) into ``nutmeg.m2.brc_peel``.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from nutmeg.data import full_event_cm_phase_space as geometry
from nutmeg.data.ordered_cm_phase_space import (
    boost_from_rest_frame,
    boost_to_rest_frame,
    solve_common_energy_scale,
)

from . import brc
from .brc import mercator_from_direction

TINY = 1e-300


def chart_frame_cm(p4_lab: Tensor, P: Tensor, basis: Tensor) -> Tensor:
    """Lab p4 -> CM p4 with spatial components in the chart basis."""
    p4, P, basis = (geometry.work(t) for t in (p4_lab, P, basis))
    cm = boost_to_rest_frame(p4, P).p4
    return torch.cat((cm[..., :1], torch.einsum("bji,bkj->bki", basis, cm[..., 1:])), -1)


def project_truth(p4_lab: Tensor, masses: Tensor, slot_mask: Tensor, P: Tensor, basis: Tensor) -> dict[str, Tensor]:
    """Project a (float32-provenance) truth row onto the exactly on-shell, exactly closed manifold."""
    cm = chart_frame_cm(p4_lab, P, basis)
    m = geometry.work(masses).to(cm.device)
    slot_mask = slot_mask.to(cm.device).bool()
    masks = geometry.coordinate_masks(slot_mask)
    independent = slot_mask & ~masks["dependent_mask"]
    q = cm[..., 1:].masked_fill(~independent[..., None], 0)
    q = torch.where(masks["dependent_mask"][..., None], -q.sum(1, keepdim=True), q)
    q = q.masked_fill(~slot_mask[..., None], 0)
    P = geometry.work(P)
    W = (P[:, 0].square() - P[:, 1:].square().sum(-1)).clamp_min(0).sqrt()
    solver = solve_common_energy_scale(m.masked_fill(~slot_mask, 0), q.norm(dim=-1), W)
    p3 = solver.scale[:, None, None] * q
    energy = (m.square() + p3.square().sum(-1)).sqrt().masked_fill(~slot_mask, 0)
    one = masks["count"] == 1
    energy = torch.where(one[:, None] & slot_mask, W[:, None], energy)
    return dict(
        p4_cm=torch.cat((energy[..., None], p3), -1),
        scale=solver.scale,
        converged=solver.converged | one,
        raw_cm=cm,
        W=W,
    )


def mdot(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def mass_of(p: Tensor) -> Tensor:
    return mdot(p, p).clamp_min(0).sqrt()


def recoils(p: Tensor, mask: Tensor) -> Tensor:
    """``R_j = sum_{l >= j} p_l`` (chart order) ``[B, M, 4]``."""
    pm = p.masked_fill(~mask[..., None], 0)
    return pm.flip(1).cumsum(1).flip(1)


def setup(fixed: Tensor, lower: Tensor, variable: Tensor, reference: Tensor, mask: Tensor) -> dict[str, Tensor]:
    variable = variable & mask
    m_min, m_anchor = brc.anchor_masses(fixed, lower, variable, reference, mask)
    return dict(
        variable=variable,
        m_min=m_min,
        m_anchor=m_anchor,
        lo=brc.suffix_mass(m_min, mask),
        an=brc.suffix_mass(m_anchor, mask),
        m=torch.where(variable, m_min, fixed).masked_fill(~mask, 0),
    )


def lab_from_cm(p_cm: Tensor, P: Tensor, basis: Tensor) -> Tensor:
    sp = torch.einsum("bij,bkj->bki", basis, p_cm[..., 1:])
    return boost_from_rest_frame(torch.cat((p_cm[..., :1], sp), -1), P).p4


def lab_to_cm(p_lab: Tensor, P: Tensor, basis: Tensor) -> Tensor:
    W = (P[:, 0] ** 2 - P[:, 1:].square().sum(-1)).sqrt()
    L = brc.inverse_boost_matrix(P, W)
    pc = torch.einsum("bij,bkj->bki", L, p_lab)
    sp = torch.einsum("bji,bkj->bki", basis, pc[..., 1:])
    return torch.cat((pc[..., :1], sp), -1)


def rest_view(Rj: Tensor, Mj: Tensor, p: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``p`` in ``R_j``'s rest frame: energy and BRC-basis 3-vector; also boost and basis."""
    L = brc.inverse_boost_matrix(Rj, Mj)
    B = brc.frame(Rj, Mj)
    q = torch.einsum("bij,bj->bi", L, p)
    return q[:, 0], torch.einsum("bji,bj->bi", B, q[:, 1:]), L, B


def transverse_basis(vh: Tensor) -> tuple[Tensor, Tensor]:
    ez = torch.zeros_like(vh)
    ez[:, 2] = 1
    ex = torch.zeros_like(vh)
    ex[:, 0] = 1
    r = ez - (ez * vh).sum(-1, keepdim=True) * vh
    bad = r.norm(dim=-1, keepdim=True) < 1e-9
    r = torch.where(bad, ex - (ex * vh).sum(-1, keepdim=True) * vh, r)
    e1 = r / r.norm(dim=-1, keepdim=True)
    return e1, torch.linalg.cross(vh, e1)


def f_lo(E: Tensor, Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor) -> Tensor:
    p = ((E - mj) * (E + mj)).clamp_min(0).sqrt()
    return (mi * mi * E * E + w * w * mj * mj) / (Ep * E + w * p).clamp_min(TINY)


def g_hi(E: Tensor, Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor) -> Tensor:
    return Ep * E + w * ((E - mj) * (E + mj)).clamp_min(0).sqrt()


def energy_max(Mj: Tensor, mj: Tensor, lo_next: Tensor) -> Tensor:
    return ((Mj - lo_next) * (Mj + lo_next) + mj * mj) / (2 * Mj)


def mass_from_K(K: Tensor, mi: Tensor, mj: Tensor) -> Tensor:
    return ((mi + mj) ** 2 + 2 * (K - mi * mj)).clamp_min(0).sqrt()


def K_from_mass(m: Tensor, mi: Tensor, mj: Tensor) -> Tensor:
    return mi * mj + 0.5 * (m - mi - mj) * (m + mi + mj)


def partner_window(Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor, Emax: Tensor, fixedE: Tensor) -> dict[str, Tensor]:
    pmax = ((Emax - mj) * (Emax + mj)).clamp_min(0).sqrt()
    Kmax = Ep * Emax + w * pmax
    comove = (mi > 0) & (mj * Ep <= Emax * mi) & ~fixedE
    Kmin = torch.where(comove, mi * mj, f_lo(Emax, Ep, w, mi, mj))
    return dict(
        K_lo=Kmin,
        K_hi=Kmax,
        m_lo=mass_from_K(Kmin, mi, mj),
        m_hi=mass_from_K(Kmax, mi, mj),
        Emax=Emax,
        threshold=comove,
    )


def energy_window(K: Tensor, Ep: Tensor, w: Tensor, mi: Tensor, mj: Tensor, Emax: Tensor,
                  fixedE: Tensor) -> tuple[Tensor, Tensor]:
    D = ((K - mi * mj) * (K + mi * mj)).clamp_min(0).sqrt()
    top = Ep * K + w * D
    Elo = torch.maximum((K * K + w * w * mj * mj) / top.clamp_min(TINY), mj)
    Ehi = torch.where(mi > 0, top / (mi * mi).clamp_min(TINY), torch.full_like(top, math.inf))
    Ehi = torch.minimum(Ehi, Emax)
    Elo = torch.where(fixedE, Emax, Elo)
    Ehi = torch.where(fixedE, Emax, Ehi)
    return Elo, Ehi


def partner_geometry(Rj: Tensor, Mj: Tensor, pi: Tensor, mi: Tensor, mj: Tensor, lo_next: Tensor,
                     fixedE: Tensor) -> dict[str, Tensor]:
    Ep, v, L, B = rest_view(Rj, Mj, pi)
    w = v.norm(dim=-1)
    vh = v / w.clamp_min(TINY)[:, None]
    e1, e2 = transverse_basis(vh)
    Emax = energy_max(Mj, mj, lo_next)
    win = partner_window(Ep, w, mi, mj, Emax, fixedE)
    return dict(Ep=Ep, v=v, w=w, vh=vh, e1=e1, e2=e2, L=L, B=B, **win)


def partner_encode(Rj: Tensor, Mj: Tensor, pi: Tensor, pj: Tensor, mi: Tensor, mj: Tensor, lo_next: Tensor,
                   fixedE: Tensor) -> dict[str, Tensor]:
    g = partner_geometry(Rj, Mj, pi, mi, mj, lo_next, fixedE)
    E, pv, _, _ = rest_view(Rj, Mj, pj)
    p = pv.norm(dim=-1)
    n = pv / p.clamp_min(TINY)[:, None]
    K = g["Ep"] * E - (g["v"] * pv).sum(-1)
    m = mass_from_K(K, mi, mj)
    Elo, Ehi = energy_window(K, g["Ep"], g["w"], mi, mj, g["Emax"], fixedE)
    yE = torch.where(fixedE, torch.full_like(E, 0.5), (E - Elo) / (Ehi - Elo).clamp_min(TINY))
    psi = torch.atan2((n * g["e2"]).sum(-1), (n * g["e1"]).sum(-1))
    ok = (g["w"] > 1e-12) & (p > 1e-12) & torch.isfinite(m) & torch.isfinite(yE) & torch.isfinite(psi)
    return dict(
        m=m, yE=yE, psi=psi, K=K, E=E, p=p, Elo=Elo, Ehi=Ehi, ok=ok,
        **{k: g[k] for k in ("m_lo", "m_hi", "w", "Ep", "Emax")},
    )


def partner_decode(Rj: Tensor, Mj: Tensor, pi: Tensor, mi: Tensor, mj: Tensor, lo_next: Tensor, fixedE: Tensor,
                   m: Tensor, yE: Tensor, psi: Tensor) -> dict[str, Tensor]:
    g = partner_geometry(Rj, Mj, pi, mi, mj, lo_next, fixedE)
    K = K_from_mass(m, mi, mj)
    Elo, Ehi = energy_window(K, g["Ep"], g["w"], mi, mj, g["Emax"], fixedE)
    E = torch.where(fixedE, g["Emax"], Elo + yE * (Ehi - Elo))
    p = ((E - mj) * (E + mj)).clamp_min(0).sqrt()
    wp = (g["w"] * p).clamp_min(TINY)
    om = (K - f_lo(E, g["Ep"], g["w"], mi, mj)) / wp
    op = (g_hi(E, g["Ep"], g["w"], mi, mj) - K) / wp
    c = 0.5 * (op - om)
    s = (om * op).clamp_min(0).sqrt()
    n = c[:, None] * g["vh"] + s[:, None] * (torch.cos(psi)[:, None] * g["e1"] + torch.sin(psi)[:, None] * g["e2"])
    n = torch.where(torch.isfinite(n).all(-1, keepdim=True), n, g["vh"])
    q = torch.cat((E[:, None], p[:, None] * torch.einsum("bij,bj->bi", g["B"], n)), -1)
    pj = torch.einsum("bij,bj->bi", brc.boost_matrix(Rj, Mj), q)
    inside = (m >= g["m_lo"] - 1e-12) & (m <= g["m_hi"] + 1e-12) & (Ehi >= Elo - 1e-12) & (om >= -1e-9) & (op >= -1e-9)
    ok = inside & (g["w"] > 1e-12) & (p > 0) & torch.isfinite(pj).all(-1)
    logJ = torch.log(m) + torch.where(fixedE, torch.zeros_like(m), torch.log((Ehi - Elo).clamp_min(TINY))) - torch.log(wp)
    room = torch.where(fixedE, torch.zeros_like(E), (1 - yE) * (Ehi - Elo) + (g["Emax"] - Ehi).clamp_min(0))
    return dict(
        pj=pj, E=E, p=p, K=K, Elo=Elo, Ehi=Ehi, ok=ok, logJ_Ecth=logJ, cos_alpha=c, above=2 * Mj * room,
        **{k: g[k] for k in ("m_lo", "m_hi", "w")},
    )


def split_context(p: Tensor, mask: Tensor, st: dict[str, Tensor], j: Tensor) -> dict[str, Tensor]:
    rows = torch.arange(len(j), device=p.device)
    n = mask.sum(1)
    dep = n - 1
    R = recoils(p, mask)
    Rj = R[rows, j]
    Mj = mass_of(Rj)
    mj = st["m"][rows, j]
    lo_next = st["lo"][rows, j]
    last = j == n - 2
    var_dep = st["variable"][rows, dep]
    fixedE = last & ~var_dep
    an_next = torch.where(last, st["m_anchor"][rows, dep], st["an"][rows, j])
    kappa = ((Mj - mj - lo_next) * (Mj + mj + lo_next)) / (Mj + mj + lo_next)
    return dict(
        Rj=Rj, Mj=Mj, mj=mj, lo_next=lo_next, an_next=an_next, kappa=kappa, last=last, fixedE=fixedE, coded=~fixedE
    )


def plain_step(ctx: dict[str, Tensor], pj: Tensor, above: Tensor | None = None) -> dict[str, Tensor]:
    E, pv, _, _ = rest_view(ctx["Rj"], ctx["Mj"], pj)
    pstar = pv.norm(dim=-1)
    n = pv / pstar.clamp_min(TINY)[:, None]
    u, phi = mercator_from_direction(n)
    w = brc.mass_window(ctx["kappa"], ctx["lo_next"], ctx["an_next"])
    if above is None:
        up = 2 * ctx["Mj"] * pstar.square() / (E + ctx["mj"])
        above = w["span"] - up
    else:
        up = w["span"] - above
    z, ok = brc.above_up_to_coord(above, up, w, ctx["coded"])
    return dict(z=z, u=u, phi=phi, n=n, ok=ok | ~ctx["coded"], above=above, w=w, E=E, pstar=pstar)


def dabove_dz(z: Tensor, w: dict[str, Tensor]) -> Tensor:
    d, S, Wm, tail = w["d"], w["S"], w["Wm"], w["tail"]
    z0 = brc._lg(d, tail & (d > 0)) - brc._lg(Wm, Wm > 0)
    kap = S * (1 / torch.where(tail, d, torch.ones_like(d)) + 1 / torch.where(Wm > 0, Wm, torch.ones_like(Wm)))
    use_tail = tail & (z < z0)
    main = (Wm + d) * torch.sigmoid(z) * torch.sigmoid(-z)
    above_tail = S * torch.exp(
        torch.where(use_tail, (z - z0) / torch.where(kap > 0, kap, torch.ones_like(kap)), torch.zeros_like(z))
    )
    return torch.where(use_tail, above_tail / torch.where(kap > 0, kap, torch.ones_like(kap)), main)


def two_body_pstar(M: Tensor, m1: Tensor, m2: Tensor) -> Tensor:
    return ((M - m1 - m2) * (M + m1 + m2) * (M - m1 + m2) * (M + m1 - m2)).clamp_min(0).sqrt() / (2 * M)
