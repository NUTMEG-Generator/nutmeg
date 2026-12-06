"""Test 18 (2026-10-24): generic sequential two-body peeling chart, ``peel_trans``.

Order. The peeling order is the existing PACKED slot order: independent slots in descending CM-momentum
rank (as packed by ``pack_complete_topology``), the dependent identity LAST. No species enters any rule:
only slot order, slot masses and slot support do.

Splits. Split k = 1..n-1 takes the current system R_{k-1} (R_0 = the CM system, mass W) to packed slot
k-1 (0-based) plus the recoil system R_k. The last recoil R_{n-1} IS the dependent slot.

State. The chart reuses the ordered-CM state keys, so base draws, bridge times, RNG consumption and the
network's I/O channels are those of ``mercator_all_trans``:

  radial[:, k-1], k = 1..n-2    recoil-mass logit z_k = logit((M_Rk - lo_k) / (hi_k - lo_k)),
                                lo_k = sum_{j>k} m_j^min (MINIMUM masses still inside R_k: fixed mass or the
                                variable lower bound), hi_k = M_R(k-1) - m_k (m_k the peeled slot's own mass).
                                Same mask as the ordered radial chain.
  direction[:, k-1], k = 1..n-1 unit vector of slot k-1 in the rest frame of R_{k-1}, in that split's basis;
                                evolved as Mercator (u, phi) with the transverse azimuth output.
      split 1: the initial CM chart basis (z = beam), i.e. EXACTLY the mercator_all_trans coordinates of
               packed slot 0 (forward pole at chart infinity);
      split k >= 2: helicity basis of R_{k-1}: e_z = direction of R_{k-1} in the rest frame of R_{k-2},
               e_y = unit(e_z(previous split) x e_z), e_x = e_y x e_z (first split's previous axis = beam).
               Frames are reached by successive rotation-free boosts from the CM chart axes; encode and
               decode use the identical convention, so phi references agree exactly.
  mass_coordinate               same key, mask, base and modes; in the default mass_mode "window" every variable
                                mass is a bounded logit inside its exact window AT ITS OWN SPLIT: an independent
                                slot k-1 in [m^min, M_R(k-1) - lo_k], the dependent (last recoil) in
                                [m_dep^min, M_R(n-2) - m_(n-2)] (the toy's M_X). Recoil masses therefore never move
                                with a variable mass that is still inside them. mass_mode "simplex" (variant,
                                Test 18 first attempt): the existing kinetic-slack simplex vs W decoded first and
                                windows from actual masses, which couples every recoil window to the remnant
                                excitation.

Dimension: (n-2) masses + 2(n-1) angles = 3n-4 (+ variable masses), as in the ordered chart.

Decode: exact by construction. Every split is a two-body decay inside its window, so every finite
coordinate decodes to a feasible event; the dependent is the closure (W,0) - sum(independent) in the CM, so
four-momentum closure is exact; its mass equals the decoded dependent mass to float64 rounding.
Two-body rows have one split and no recoil mass; one-body rows put the sole slot at rest (mass W, as in
geometry.decode). Threshold rows (W = sum m within 1e-8) have zero-width windows: q = 0 for every split.

Encode: truth is first projected onto the chart's exactly on-shell, exactly closed manifold with the control
chart's own rule (CM 3-momenta, dependent = -sum, common energy scale solving sum E = W; this is what
``geometry.decode`` of the cached ordered-CM targets returns). Both arms therefore train on the identical
event. Boundaries (exact poles, recoil masses on a window edge, zero split momentum) fail closed.
"""
from __future__ import annotations

import torch
from torch import Tensor

from nutmeg.data import full_event_cm_phase_space as geometry
from nutmeg.data.ordered_cm_phase_space import (
    boost_from_rest_frame,
    boost_to_rest_frame,
    solve_common_energy_scale,
)

from .full_event_cm_angular_chart import mercator_from_direction

CHART = "peel_trans"
FACTORIZATIONS = ("joint", "mass_first")
# |e_z(prev) x e_z| below this uses a deterministic fallback reference (least-aligned axis); identical in
# encode and decode. 1e-9 keeps the phi reference error from float64 noise below ~1e-7 rad.
CROSS_FLOOR = 1.0e-9


def _beam_axis(like: Tensor) -> Tensor:
    z = torch.zeros(like.shape[0], 3, device=like.device, dtype=like.dtype)
    z[:, 2] = 1
    return z


def helicity_basis(ez: Tensor, ref: Tensor) -> Tensor:
    """Columns (e_x, e_y, e_z); e_y = unit(ref x e_z), deterministic fallback when ref || e_z."""
    raw = torch.linalg.cross(ref, ez)
    bad = raw.square().sum(-1, keepdim=True) < CROSS_FLOOR ** 2
    axis = torch.nn.functional.one_hot(ez.detach().abs().argmin(-1), 3).to(ez)
    raw = torch.where(bad, torch.linalg.cross(axis, ez), raw)
    ey = raw / raw.square().sum(-1, keepdim=True).sqrt()
    ex = torch.linalg.cross(ey, ez)
    return torch.stack((ex, ey, ez), -1)


def boost_matrix(system: Tensor, mass: Tensor) -> Tensor:
    """Lorentz matrix taking rest-frame coordinates of ``system`` (E, p; invariant mass ``mass``) to the
    frame where it has four-momentum ``system`` (rotation-free). No sqrt or beta^2 cancellation."""
    g = system[:, 0] / mass
    gb = system[:, 1:] / mass[:, None]
    top = torch.cat((g[:, None], gb), -1)[:, None, :]
    eye = torch.eye(3, device=system.device, dtype=system.dtype).expand(len(g), 3, 3)
    bottom = torch.cat((gb[:, :, None], eye + gb[:, :, None] * gb[:, None, :] / (1 + g)[:, None, None]), -1)
    return torch.cat((top, bottom), 1)


def inverse_boost_matrix(system: Tensor, mass: Tensor) -> Tensor:
    """Inverse of ``boost_matrix``: frame coordinates -> rest frame of ``system``."""
    flip = torch.tensor([1.0, -1.0, -1.0, -1.0], device=system.device, dtype=system.dtype)
    return boost_matrix(system * flip, mass)


def _suffix_mass(m: Tensor, slot_mask: Tensor) -> Tensor:
    """lo[:, j] = sum_{i > j, active} m_i."""
    mm = m.masked_fill(~slot_mask, 0)
    total = mm.flip(1).cumsum(1).flip(1)
    return total - mm


def _m2(p: Tensor) -> Tensor:
    return p[..., 0].square() - p[..., 1:].square().sum(-1)


def chart_frame_cm(p4_lab: Tensor, P: Tensor, basis: Tensor) -> Tensor:
    """Lab p4 -> CM p4 with spatial components in the chart basis (as geometry.encode)."""
    p4, P, basis = (geometry.work(t) for t in (p4_lab, P, basis))
    cm = boost_to_rest_frame(p4, P).p4
    return torch.cat((cm[..., :1], torch.einsum("bji,bkj->bki", basis, cm[..., 1:])), -1)


def project_truth(p4_lab: Tensor, masses: Tensor, slot_mask: Tensor, P: Tensor, basis: Tensor) -> dict:
    """Project a (float32-provenance) truth row onto the exactly on-shell, exactly closed manifold.

    CM chart-axis 3-momenta of the independent slots are kept up to one common scale; the dependent takes
    q_dep = -sum q_i; the common scale solves sum_i sqrt(m_i^2 + s^2 |q_i|^2) = W (the control chart's own
    energy-scale rule, so this equals geometry.decode of the cached ordered-CM targets).
    """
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
    # one-body rows: the sole slot at rest with mass W (geometry.decode convention)
    one = masks["count"] == 1
    energy = torch.where(one[:, None] & slot_mask, W[:, None], energy)
    return dict(p4_cm=torch.cat((energy[..., None], p3), -1), scale=solver.scale,
                converged=solver.converged | one, raw_cm=cm, W=W)


MASS_MODES = ("window", "simplex")


def _logit_in(value, lo, width, active):
    """logit((value - lo)/width) on active rows; (coordinate, strictly-inside flag)."""
    frac = (value - lo) / width.clamp_min(1e-300)
    inside = (frac > 0) & (frac < 1) & (width > 0)
    safe = torch.where(active & inside, frac, torch.full_like(frac, 0.5))
    return torch.log(safe) - torch.log1p(-safe), inside


def encode(p4_cm: Tensor, masses: Tensor, slot_mask: Tensor, W: Tensor, *, mass_lower: Tensor | None = None,
           variable: Tensor | None = None, mass_mode: str = "window") -> dict:
    """Peel coordinates of an on-shell, closed CM configuration (chart axes, packed order); float64.

    masses: each slot's actual mass (fixed, or the realized variable mass). mass_mode "window" (the design):
    windows use MINIMUM masses of the slots inside a recoil (fixed mass or variable lower bound), and every
    variable mass is a bounded logit inside its own window at the split where it is created (the dependent's at
    the last split); "simplex": windows use actual masses and the mass coordinates stay the kinetic-slack simplex
    (returned as None here; the caller keeps the cached ones).
    Returns radial [B, M-2] (recoil logits), direction [B, M, 3] (unit vectors in each split's basis; north
    placeholder elsewhere), u/phi, mass_coordinate [B, M] (window mode), recoil_mass [B, M], valid [B].
    """
    if mass_mode not in MASS_MODES:
        raise ValueError("unknown peel mass mode")
    p = geometry.work(p4_cm)
    dev = p.device
    m = geometry.work(masses).to(dev)
    slot_mask = slot_mask.to(dev).bool()
    W = geometry.work(W).to(dev)
    B, M = slot_mask.shape
    variable = torch.zeros_like(slot_mask) if variable is None else variable.to(dev).bool() & slot_mask
    lower = m if mass_lower is None else geometry.work(mass_lower).to(dev)
    m_min = torch.where(variable, lower, m).masked_fill(~slot_mask, 0)
    window = mass_mode == "window"
    masks = geometry.coordinate_masks(slot_mask)
    n = masks["count"]
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    lo = _suffix_mass(m_min if window else m, slot_mask)
    # threshold rows (W = sum m within 1e-8) carry no continuous coordinates (as in geometry.encode)
    threshold = (W - m.masked_fill(~slot_mask, 0).sum(1)).abs() <= geometry.THRESHOLD
    direction_mask = masks["direction_mask"] & ~threshold[:, None]
    radial_mask = masks["radial_mask"] & ~threshold[:, None]
    mass_mask = variable & (n > 1)[:, None] & ~threshold[:, None]
    radial = p.new_zeros(B, max(M - 2, 0))
    mass_coordinate = p.new_zeros(B, M)
    direction = p.new_zeros(B, M, 3)
    direction[..., 2] = 1
    recoil = p.new_zeros(B, M)
    valid = torch.ones(B, device=dev, dtype=torch.bool)
    boundary = torch.zeros(B, device=dev, dtype=torch.bool)
    cur = p.clone()
    basis = torch.eye(3, device=dev, dtype=p.dtype).expand(B, 3, 3).clone()
    ez_prev = _beam_axis(p)
    m_prev = W.clone()
    index = torch.arange(M, device=dev)
    top = int(n.max()) - 1 if B else 0
    for j in range(max(top, 0)):
        act = (j < (n - 1)) & ~threshold
        rad = (j < (n - 2)) & ~threshold
        last = (j == (n - 2)) & ~threshold
        pj = cur[:, j]
        local = torch.einsum("bij,bi->bj", basis, pj[:, 1:])
        norm = local.norm(dim=-1)
        transverse = torch.hypot(local[:, 0], local[:, 1])
        ok_dir = (norm > 1e-12) & (transverse > 0) & torch.isfinite(local).all(-1)
        boundary |= act & ~ok_dir
        unit = local / norm.clamp_min(1e-300)[:, None]
        direction[:, j] = torch.where(act[:, None], unit, direction[:, j])
        inside = (index[None] > j) & slot_mask
        R = cur.masked_fill(~inside[..., None], 0).sum(1)
        MR = _m2(R).clamp_min(0).sqrt()
        recoil[:, j] = torch.where(act, MR, recoil[:, j])
        if window:
            vj = act & variable[:, j]
            c, ok = _logit_in(m[:, j], m_min[:, j], m_prev - m_min[:, j] - lo[:, j], vj)
            boundary |= vj & ~ok
            mass_coordinate[:, j] = torch.where(vj, c, mass_coordinate[:, j])
            vdep = last & variable[rows, dep]
            c, ok = _logit_in(MR, m_min[rows, dep], m_prev - m[:, j] - m_min[rows, dep], vdep)
            boundary |= vdep & ~ok
            mass_coordinate[rows, dep] = torch.where(vdep, c, mass_coordinate[rows, dep])
        if j < M - 2:
            z, ok = _logit_in(MR, lo[:, j], m_prev - m[:, j] - lo[:, j], rad)
            boundary |= rad & ~ok
            radial[:, j] = torch.where(rad, z, radial[:, j])
        # next frame: rest frame of R_k (rotation-free boost); the next helicity axis is -p_j direction
        go = act & (MR > 0)
        inv = inverse_boost_matrix(torch.where(go[:, None], R, torch.tensor([1.0, 0, 0, 0], device=dev,
                                                                               dtype=p.dtype)),
                                   torch.where(go, MR, torch.ones_like(MR)))
        cur = torch.where(act[:, None, None], torch.einsum("bij,bkj->bki", inv, cur), cur)
        ez = -torch.einsum("bij,bj->bi", basis, unit)
        ez = torch.where((act & ok_dir)[:, None], ez, -ez_prev)  # NaN-free placeholder off the active set
        new_basis = helicity_basis(ez, ez_prev)
        basis = torch.where(act[:, None, None], new_basis, basis)
        ez_prev = torch.where(act[:, None], ez, ez_prev)
        m_prev = torch.where(act, MR, m_prev)
    direction = torch.where(direction_mask[..., None], direction, torch.tensor([0.0, 0, 1], device=dev,
                                                                                 dtype=p.dtype))
    u, phi = mercator_from_direction(torch.where(direction_mask[..., None], direction,
                                                 torch.tensor([1.0, 0, 0], device=dev, dtype=p.dtype)))
    valid &= ~boundary & torch.isfinite(radial).all(1) & torch.isfinite(direction).all((1, 2))
    valid &= torch.isfinite(mass_coordinate).all(1)
    return dict(radial=radial.masked_fill(~radial_mask, 0), direction=direction,
                u=u.masked_fill(~direction_mask, 0), phi=phi.masked_fill(~direction_mask, 0),
                mass_coordinate=mass_coordinate.masked_fill(~mass_mask, 0) if window else None,
                recoil_mass=recoil, valid=valid, boundary=boundary, threshold=threshold,
                direction_mask=direction_mask, radial_mask=radial_mask, mass_mask=mass_mask)


def decode(radial: Tensor, direction: Tensor, mass_coordinate: Tensor, fixed_mass: Tensor, mass_lower: Tensor,
           mass_mask: Tensor, slot_mask: Tensor, P: Tensor, basis: Tensor, *, mass_mode: str = "window") -> dict:
    """Exact peel endpoint; same signature and return keys as ``geometry.decode`` (float64, autograd-safe).

    ``direction`` holds each split's unit vector in its own basis (only its direction matters). ``mass_mask``
    marks variable-mass slots (as in geometry.decode). mass_mode "window": every variable mass is a bounded logit
    inside its window at its own split, and recoil windows use minimum masses (see ``encode``); "simplex": masses
    from the kinetic-slack simplex first, windows from actual masses (Test 18 variant).
    """
    if mass_mode not in MASS_MODES:
        raise ValueError("unknown peel mass mode")
    direction, radial, P, basis = (geometry.work(t) for t in (direction, radial, P, basis))
    dev = P.device
    slot_mask, variable = slot_mask.to(dev).bool(), mass_mask.to(dev).bool()
    masks = geometry.coordinate_masks(slot_mask)
    B, M = slot_mask.shape
    if M < 1 or direction.shape != (B, M, 3) or radial.shape != (B, max(M - 2, 0)):
        raise ValueError("peel direction/radial shapes disagree with capacity")
    if bool((variable & ~slot_mask).any()):
        raise ValueError("padding cannot have a variable mass")
    n = masks["count"]
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    one = n == 1
    W2 = P[:, 0].square() - P[:, 1:].square().sum(-1)
    W = W2.clamp_min(0).sqrt()
    frame_ok = torch.isfinite(P).all(1) & (P[:, 0] > 0) & (W2 > 1e-12) & geometry.valid_basis(basis)
    window = mass_mode == "window"
    fixed, lower = geometry.work(fixed_mass).to(dev), geometry.work(mass_lower).to(dev)
    if window:
        m_min = torch.where(variable, lower, fixed).masked_fill(~slot_mask, 0)
        coord = geometry.work(mass_coordinate).to(dev)
        coord_ok = ((~variable) | (n <= 1)[:, None] | torch.isfinite(coord)).all(1)
        coord = torch.where(variable & torch.isfinite(coord), coord, torch.zeros_like(coord))
        m = torch.where(one[:, None] & variable, W[:, None], m_min)
        mass_valid = coord_ok & ((~slot_mask) | (torch.isfinite(m_min) & (m_min >= 0))).all(1)
        mass_valid &= (W - m_min.sum(1)) >= -geometry.THRESHOLD
        mass_valid &= ~one | variable[:, 0] | ((fixed[:, 0] - W).abs() <= geometry.ABS_TOL + geometry.REL_TOL * W)
        lo = _suffix_mass(m_min, slot_mask)
    else:
        mass = geometry.decode_masses(mass_coordinate, fixed_mass, mass_lower, variable, slot_mask, W)
        m = torch.where(one[:, None] & variable, W[:, None], mass["masses"])
        m_min = m
        mass_valid = mass["valid"]
        lo = _suffix_mass(m, slot_mask)
    # threshold rows (W = sum m within 1e-8) have no kinetic freedom: every slot exactly at rest (geometry.decode)
    threshold = (W - m.masked_fill(~slot_mask, 0).sum(1)).abs() <= geometry.THRESHOLD
    norms = direction.norm(dim=-1)
    direction_ok = ((~masks["direction_mask"]) | (torch.isfinite(direction).all(-1) & (norms > 1e-10))).all(1)
    radial_ok = ((~masks["radial_mask"]) | torch.isfinite(radial)).all(1)
    safe_dir = torch.where(masks["direction_mask"][..., None] & (norms[..., None] > 1e-10)
                           & torch.isfinite(direction), direction, torch.tensor([0.0, 0, 1], device=dev,
                                                                                 dtype=direction.dtype))
    unit = safe_dir / safe_dir.square().sum(-1, keepdim=True).sqrt()
    safe_radial = torch.where(masks["radial_mask"] & torch.isfinite(radial), radial, torch.zeros_like(radial))
    out = P.new_zeros(B, M, 4)
    recoil = P.new_zeros(B, M)
    lam = torch.eye(4, device=dev, dtype=P.dtype).expand(B, 4, 4).clone()
    hbasis = torch.eye(3, device=dev, dtype=P.dtype).expand(B, 3, 3).clone()
    ez_prev = _beam_axis(P)
    m_prev = W.clone()
    window_ok = torch.ones(B, device=dev, dtype=torch.bool)
    var_dep = variable[rows, dep] & ~one
    c_dep = coord[rows, dep] if window else None
    top = int(n.max()) - 1 if B else 0
    for j in range(max(top, 0)):
        act = j < (n - 1)
        rad = j < (n - 2)
        last = j == (n - 2)
        if window:
            # the peeled slot's own variable mass, inside [m_min, M_prev - lo_min] (lo_min: minima inside R)
            vj = act & variable[:, j]
            wj = (m_prev - m_min[:, j] - lo[:, j])
            window_ok &= ~vj | (wj >= -geometry.THRESHOLD)
            wj = wj.clamp_min(0).masked_fill(threshold, 0)
            mj = torch.where(vj, m_min[:, j] + wj * torch.sigmoid(coord[:, j]), m[:, j])
            m = torch.where(index_eq(j, M, dev)[None] & vj[:, None], mj[:, None], m)
        else:
            mj = m[:, j]
        width = m_prev - mj - lo[:, j]
        window_ok &= ~act | (width >= -geometry.THRESHOLD)
        width = width.clamp_min(0).masked_fill(threshold, 0)
        z = safe_radial[:, j] if j < M - 2 else torch.zeros_like(width)
        if window:  # the last recoil is the dependent: its variable mass is that split's recoil coordinate
            use_dep = last & var_dep
            z = torch.where(use_dep, c_dep, z)
            rad_or_dep = rad | use_dep
        else:
            rad_or_dep = rad
        s = torch.where(rad_or_dep, torch.sigmoid(z), torch.zeros_like(z))
        s_bar = torch.where(rad_or_dep, torch.sigmoid(-z), torch.ones_like(z))
        MR = lo[:, j] + width * s
        excess = width * s_bar  # = M_prev - m_j - M_R, without cancellation
        if window:
            m = torch.where((torch.arange(M, device=dev)[None] == dep[:, None]) & (last & var_dep)[:, None],
                            MR[:, None], m)
        k2 = excess * (excess + 2 * mj + 2 * MR) * (excess + 2 * MR) * (excess + 2 * mj) / (
            4 * m_prev.square().clamp_min(1e-300))
        positive = k2 > 0
        q = torch.where(positive, torch.where(positive, k2, torch.ones_like(k2)).sqrt(), torch.zeros_like(k2))
        d = torch.einsum("bij,bj->bi", hbasis, unit[:, j])
        Ej = (mj.square() + q.square()).sqrt()
        p_local = torch.cat((Ej[:, None], q[:, None] * d), -1)
        out[:, j] = torch.where(act[:, None], torch.einsum("bij,bj->bi", lam, p_local), out[:, j])
        recoil[:, j] = torch.where(act, MR, recoil[:, j])
        R_local = torch.cat(((m_prev - Ej)[:, None], -q[:, None] * d), -1)
        go = act & (MR > 0)
        L = boost_matrix(torch.where(go[:, None], R_local, torch.tensor([1.0, 0, 0, 0], device=dev,
                                                                           dtype=P.dtype)),
                         torch.where(go, MR, torch.ones_like(MR)))
        lam = torch.where(act[:, None, None], lam @ L, lam)
        ez = -d
        hbasis = torch.where(act[:, None, None], helicity_basis(ez, ez_prev), hbasis)
        ez_prev = torch.where(act[:, None], ez, ez_prev)
        m_prev = torch.where(act, MR, m_prev)
    independent = slot_mask & ~masks["dependent_mask"]
    total = out.masked_fill(~independent[..., None], 0).sum(1)
    Pcm = torch.zeros_like(total)
    Pcm[:, 0] = W
    out = torch.where(masks["dependent_mask"][..., None], (Pcm - total)[:, None], out)
    out = out.masked_fill(~slot_mask[..., None], 0)
    m_dep2 = _m2(out[rows, dep])
    m_dep = m[rows, dep]
    # float64 noise can leave a (near-)massless dependent with m^2 ~ -1e-24; tolerate it at the shell tolerance
    dep_ok = (m_dep2 >= -geometry.ABS_TOL ** 2) & ((m_dep2.clamp_min(0).sqrt() - m_dep).abs()
                                                  <= geometry.ABS_TOL + geometry.REL_TOL * m_dep.abs()) & (out[rows, dep, 0] > 0)
    spatial_lab_axes = torch.einsum("bij,bkj->bki", basis, out[..., 1:])
    lab = boost_from_rest_frame(torch.cat((out[..., :1], spatial_lab_axes), -1), P).p4
    lab = lab.masked_fill(~slot_mask[..., None], 0)
    closure = lab.sum(1) - P
    closed = closure.abs().amax(1) <= geometry.ABS_TOL + geometry.REL_TOL * P.abs().amax(1)
    valid = (frame_ok & mass_valid & direction_ok & radial_ok & window_ok & dep_ok & closed
             & (n > 0) & torch.isfinite(lab).all((1, 2)))
    return dict(
        p4=lab.masked_fill(~valid[:, None, None], 0),
        p4_cm=out,
        masses=m.masked_fill(~slot_mask, 0),
        valid=valid,
        closure=closure,
        threshold=threshold,
        radial_clipped=torch.zeros_like(masks["radial_mask"]),
        mass_valid=mass_valid,
        frame_valid=frame_ok,
        direction_valid=direction_ok,
        window_valid=window_ok,
        dependent_mass_valid=dep_ok,
        recoil_mass=recoil,
        scale=torch.ones_like(W),
    )


def index_eq(j: int, M: int, device) -> Tensor:
    return torch.arange(M, device=device) == j


def targets(target: dict, mass_mode: str = "window") -> dict:
    """Exact float64 peel targets of packed truth slots (fail closed, no clipping); replaces the ordered
    radial and CM direction targets and, in window mode, the mass coordinates. Masks, classes and modes are
    unchanged."""
    proj = project_truth(target["p4"], target["masses"], target["slot_mask"], target["P"], target["basis"])
    if not bool(proj["converged"].all()):
        bad = (~proj["converged"]).nonzero().flatten().tolist()
        raise ValueError(f"truth on-shell projection did not converge in rows {bad[:16]}")
    coded = encode(proj["p4_cm"], target["masses"], target["slot_mask"], proj["W"], mass_lower=target["mass_lower"],
                   variable=target["variable"], mass_mode=mass_mode)
    if not bool(coded["valid"].all()):
        bad = (~coded["valid"]).nonzero().flatten().tolist()
        raise ValueError(f"peel boundary (exact pole, window edge or zero split momentum) in rows {bad[:16]}; "
                         "no clipping")
    like = target["radial"]
    north = torch.zeros_like(coded["direction"])
    north[..., 2] = 1
    dm = target["direction_mask"].to(coded["direction"].device)
    direction = torch.where(dm[..., None], coded["direction"], north)
    out = dict(target, radial=coded["radial"].to(like).masked_fill(~target["radial_mask"], 0),
               direction=direction.to(target["direction"]), peel_chart=True, peel_mass_mode=mass_mode)
    if mass_mode == "window":
        out["mass_coordinate"] = coded["mass_coordinate"].to(target["mass_coordinate"]).masked_fill(
            ~target["mass_mask"], 0)
    return out


# ---------------------------------------------------------------------------------------------------
# Q2/W2 velocity auxiliaries, pulled back through the peel decode by autograd. The covector is taken
# w.r.t. the same native keys as the control (radial, ambient direction, mass_coordinate) and contracted
# with the same velocities (the generator's ambient Mercator pushforward), so the auxiliary is the
# control's, evaluated through this chart. The native-metric leverage includes the peel radial weight.
# ---------------------------------------------------------------------------------------------------

def velocity_geometry(outputs, batch, scales, state=None):
    from .full_event_cm_q2_velocity import KEYS, MASKS, NUCLEON_MASS_GEV

    target = outputs["target"]
    source_state = outputs["state"] if state is None else state
    with torch.enable_grad():
        st = {k: source_state[k].detach().double().requires_grad_(True) for k in KEYS}
        decoded = decode(st["radial"], st["direction"], st["mass_coordinate"], target["fixed_mass"].detach(),
                         target["mass_lower"].detach(), target["variable"], target["slot_mask"],
                         target["P"].detach(), target["basis"].detach(),
                         mass_mode=target.get("peel_mass_mode", "window"))
        if not bool(decoded["valid"].all()):
            raise ValueError("invalid peel Q2 velocity bridge state; no row filtering")
        rows = torch.arange(len(st["direction"]), device=st["direction"].device)
        source = target["source_index"]
        packed_pdg = batch["final_pdg"].gather(1, source.clamp_min(0)).abs()
        projectile = batch["initial_pdg"][rows, batch["projectile_index"]].abs()
        family = ((packed_pdg + 1) // 2 == ((projectile + 1) // 2)[:, None])
        selected = family & (source >= 0) & target["slot_mask"] & ((projectile >= 11) & (projectile <= 16))[:, None]
        eligible = selected.sum(1) == 1
        index = selected.long().argmax(1)
        incoming = batch["initial_p4"][rows, batch["projectile_index"]].detach().double()
        transfer = incoming - decoded["p4"][rows, index]
        q2 = transfer[:, 1:].square().sum(1) - transfer[:, 0].square()
        w2 = NUCLEON_MASS_GEV ** 2 + 2 * NUCLEON_MASS_GEV * transfer[:, 0] - q2
        observables = {"Q2": q2, "W2": w2}
        jacobians = {}
        for i, (name, scale) in enumerate(scales.items()):
            score = torch.asinh(observables[name] / scale)
            if not bool(torch.isfinite(score).all()):
                raise ValueError(f"nonfinite {name} peel velocity observable")
            grads = torch.autograd.grad(score.masked_fill(~eligible, 0).sum(), tuple(st.values()),
                                        retain_graph=i + 1 < len(scales))
            jac = {}
            for key, grad in zip(KEYS, grads):
                mask = target[MASKS[key]]
                if key == "direction":
                    mask = mask[..., None]
                if not bool(torch.isfinite(grad).all()):
                    bad = (~torch.isfinite(grad)).flatten(1).any(1).nonzero().flatten().tolist()
                    raise ValueError(f"nonfinite {name} peel velocity Jacobian {key}, rows {bad[:16]}")
                jac[key] = grad.detach().masked_fill(~mask, 0)
            jacobians[name] = jac
    return jacobians, dict(eligible=eligible, current_Q2=q2.detach(), current_W2=w2.detach(),
                           selected_index=index, current_p4=decoded["p4"].detach())


def _restrict(jacobian, keep):
    """keep: dict key -> bool mask of coordinates retained (others zeroed)."""
    out = {}
    for key, value in jacobian.items():
        mask = keep[key]
        out[key] = value.masked_fill(~(mask[..., None] if key == "direction" else mask), 0)
    return out


def _scaled_coefficients(coefficients, radial_weight, mass_weight):
    scaled = dict(coefficients or {})
    scaled["radial"] = float(scaled.get("radial", 1.0)) * float(radial_weight)
    scaled["mass"] = float(scaled.get("mass", 1.0)) * float(mass_weight)
    return scaled


def velocity_risk(outputs, jacobian, data, *, normalization, coefficients, epsilon, mercator_weight,
                  radial_weight, mass_weight=1.0):
    from .full_event_cm_q2_velocity import (contract_velocity, mercator_direction_scale,
                                                               native_metric_leverage)

    prediction = contract_velocity(jacobian, outputs["prediction"])
    truth = contract_velocity(jacobian, {k: outputs["velocity_target"][k].detach() for k in jacobian})
    error = (prediction - truth).square().masked_fill(~data["eligible"], 0)
    diagnostics = dict(data, predicted_velocity=prediction, target_velocity=truth)
    if normalization == "native_metric":
        scaled = _scaled_coefficients(coefficients, radial_weight, mass_weight)
        leverage = native_metric_leverage(jacobian, outputs["target"], scaled,
                                          mercator_direction_scale(outputs, mercator_weight))
        diagnostics.update(raw_error=error.detach(), metric_leverage=leverage,
                           relative_increment=leverage / (leverage + epsilon))
        error = error / (leverage + epsilon)
    elif normalization != "raw":
        raise ValueError("unknown Q2 velocity normalization")
    if not bool(torch.isfinite(error).all()):
        raise ValueError("nonfinite peel velocity loss")
    return error, diagnostics


def staged_velocity_risk(outputs, jac_stage0, jac_stage1, data, *, normalization, coefficients, epsilon,
                         mercator_weight, radial_weight, mass_weight=1.0):
    """mass_first analog of the joint auxiliary: the joint risk (J.e)^2 / (J D^-1 J^T) with the stage
    cross term dropped, [(J0.e0)^2 + (J1.e1)^2] / (J0 D^-1 J0^T + J1 D^-1 J1^T), so that each stage's field
    has an unbiased objective. J0 (recoil masses, slot masses, split-1 angles) is the covector at the bridge
    state; J1 (helicity angles) at the conditional state the stage-1 field sees (stage-0 coordinates at their
    endpoints, as in sampling phase 1). When the lepton is peeled first, J1 = 0 and this equals the joint form.
    """
    from .full_event_cm_q2_velocity import (contract_velocity, mercator_direction_scale,
                                                               native_metric_leverage)

    stage1 = outputs["stage1_direction_mask"]
    target = outputs["target"]
    keep0 = dict(radial=target["radial_mask"], mass_coordinate=target["mass_mask"],
                 direction=target["direction_mask"] & ~stage1)
    keep1 = dict(radial=torch.zeros_like(target["radial_mask"]), mass_coordinate=torch.zeros_like(target["mass_mask"]),
                 direction=stage1)
    j0, j1 = _restrict(jac_stage0, keep0), _restrict(jac_stage1, keep1)
    raw = 0
    for jac in (j0, j1):
        prediction = contract_velocity(jac, outputs["prediction"])
        truth = contract_velocity(jac, {k: outputs["velocity_target"][k].detach() for k in jac})
        raw = raw + (prediction - truth).square().masked_fill(~data["eligible"], 0)
    diagnostics = dict(data)
    error = raw
    if normalization == "native_metric":
        scaled = _scaled_coefficients(coefficients, radial_weight, mass_weight)
        scale = mercator_direction_scale(outputs, mercator_weight)
        leverage = (native_metric_leverage(j0, target, scaled, scale)
                    + native_metric_leverage(j1, target, scaled, scale))
        diagnostics.update(raw_error=raw.detach(), metric_leverage=leverage,
                           relative_increment=leverage / (leverage + epsilon))
        error = raw / (leverage + epsilon)
    elif normalization != "raw":
        raise ValueError("unknown Q2 velocity normalization")
    if not bool(torch.isfinite(error).all()):
        raise ValueError("nonfinite staged peel velocity loss")
    return error, diagnostics
