"""Opt-in full-event CM chart. Coordinate roles are not output momentum ranks.

Four-vectors are (E, px, py, pz), in GeV. The last *packed* slot is dependent;
only independent slots have descending radii. All arithmetic here is float64
(on CPU for MPS), with autograd preserved by the device/dtype conversions.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .ordered_cm_phase_space import (
    boost_from_rest_frame,
    boost_to_rest_frame,
    solve_common_energy_scale,
)

CONTRACT_VERSION = "full_event_cm_v1"
THRESHOLD = 1.0e-8
ABS_TOL = REL_TOL = 2.0e-6


def work(value: Tensor) -> Tensor:
    return value.to(
        device="cpu" if value.device.type == "mps" else value.device, dtype=torch.float64
    )


def gather_slots(value: Tensor, order: Tensor) -> Tensor:
    index = order
    for _ in range(value.ndim - 2):
        index = index.unsqueeze(-1)
    return value.gather(1, index.expand(*order.shape, *value.shape[2:]))


def valid_basis(basis: Tensor) -> Tensor:
    if basis.ndim != 3 or basis.shape[1:] != (3, 3):
        raise ValueError("CM basis must have shape [B,3,3]")
    identity = torch.eye(3, device=basis.device, dtype=basis.dtype)
    gram = basis.transpose(1, 2) @ basis
    return (
        torch.isfinite(basis).all((1, 2))
        & ((gram - identity).abs().amax((1, 2)) < 1e-6)
        & ((torch.linalg.det(basis) - 1).abs() < 1e-6)
    )


def coordinate_masks(mask: Tensor) -> dict[str, Tensor]:
    if mask.ndim != 2 or mask.dtype != torch.bool:
        raise ValueError("slot_mask must be a [B,M] boolean prefix")
    n = mask.sum(1)
    index = torch.arange(mask.shape[1], device=mask.device)[None]
    if not torch.equal(mask, index < n[:, None]):
        raise ValueError("slot_mask must be a contiguous prefix")
    return {
        "direction_mask": index < (n - 1).clamp_min(0)[:, None],
        "radial_mask": index[:, : max(mask.shape[1] - 2, 0)] < (n - 2).clamp_min(0)[:, None],
        "dependent_mask": mask & (index == (n - 1)[:, None]),
        "count": n,
    }


def initial_frame(
    initial_p4: Tensor, initial_mask: Tensor, projectile_index: Tensor
) -> dict[str, Tensor]:
    p = work(initial_p4)
    active = initial_mask.to(p.device).bool()
    if p.shape != (*active.shape, 4):
        raise ValueError("initial p4/mask shape mismatch")
    index = projectile_index.to(p.device).long()
    if index.shape != (p.shape[0],) or bool(((index < 0) | (index >= p.shape[1])).any()):
        raise ValueError("explicit projectile_index required for each event")
    if not bool(active.gather(1, index[:, None]).all()):
        raise ValueError("projectile must be active")
    P = p.masked_fill(~active[..., None], 0).sum(1)
    beam = p[torch.arange(p.shape[0], device=p.device), index]
    cm = boost_to_rest_frame(beam, P)
    v = cm.p4[:, 1:]
    norm = v.norm(dim=-1, keepdim=True)
    north = torch.zeros_like(v)
    north[:, 2] = 1
    z = torch.where(norm > 1e-10, v / norm.clamp_min(1e-10), north)
    axis = torch.nn.functional.one_hot(z.abs().argmin(-1), 3).to(z)
    x = axis - (axis * z).sum(-1, keepdim=True) * z
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-10)
    basis = torch.stack((x, torch.linalg.cross(z, x), z), -1)
    valid = cm.frame_valid & ((~active) | torch.isfinite(p).all(-1)).all(1)
    valid &= ((~active) | (p[..., 0] > 0)).all(1)
    return dict(
        P=P,
        W=cm.frame_invariant_mass_GeV,
        basis=basis,
        valid=valid,
        axis_fallback=norm[:, 0] <= 1e-10,
    )


def decode_masses(
    u: Tensor, fixed: Tensor, lower: Tensor, variable: Tensor, mask: Tensor, W: Tensor
) -> dict[str, Tensor]:
    """J log ratios against one kinetic-slack category; no softmax gauge."""
    if not (u.shape == fixed.shape == lower.shape == variable.shape == mask.shape):
        raise ValueError("mass tensors must have identical [B,M] shapes")
    if bool((variable & ~mask).any()):
        raise ValueError("padding cannot have a variable mass")
    u, fixed, lower, W = (work(t) for t in (u, fixed, lower, W))
    mask, variable = mask.to(u.device), variable.to(u.device)
    base = torch.where(variable, lower, fixed).masked_fill(~mask, 0)
    T = W - base.sum(1)
    logits = u.masked_fill(~variable, -torch.inf)
    alpha = torch.softmax(torch.cat((logits, torch.zeros_like(W[:, None])), 1), 1)
    masses = base + T[:, None].clamp_min(0) * alpha[:, :-1]
    finite = ((~mask) | (torch.isfinite(base) & (base >= 0))).all(1)
    finite &= ((~variable) | torch.isfinite(u)).all(1) & torch.isfinite(W)
    valid = finite & (T >= -THRESHOLD) & (W > 0)
    return dict(masses=masses, slack=T * alpha[:, -1], valid=valid, budget=T)


def encode_masses(
    masses: Tensor, fixed: Tensor, lower: Tensor, variable: Tensor, mask: Tensor, W: Tensor
) -> dict[str, Tensor]:
    masses, fixed, lower, W = (work(t) for t in (masses, fixed, lower, W))
    mask, variable = mask.to(masses.device), variable.to(masses.device)
    slack = W - masses.masked_fill(~mask, 0).sum(1)
    increment = masses - lower
    valid = ((~mask) | (torch.isfinite(masses) & (masses >= 0))).all(1)
    valid &= ((~variable) | (increment > 0)).all(1)
    valid &= (~variable.any(1)) | (slack > 0)
    valid &= ((~mask) | variable | ((masses - fixed).abs() <= ABS_TOL + REL_TOL * fixed.abs())).all(
        1
    )
    u = torch.log(
        increment.clamp_min(torch.finfo(masses.dtype).tiny)
        / slack[:, None].clamp_min(torch.finfo(masses.dtype).tiny)
    )
    return dict(coordinate=u.masked_fill(~variable, 0), valid=valid, slack=slack)


def canonical_order(
    p4_cm: Tensor,
    mask: Tensor,
    reference_mass: Tensor,
    identity_key: Tensor,
    *,
    generator: torch.Generator | None = None,
    randomize_identical: bool = False,
) -> Tensor:
    """Pick maximal identity key, then rank independent slots. Source order is
    diagnostic-only tie breaking unless identical representatives are randomized.
    identity_key must encode the full identity/semantic role, never momentum.
    """
    p, ref = work(p4_cm), work(reference_mass)
    mask, key = mask.to(p.device), identity_key.to(p.device)
    if p.shape[:2] != mask.shape or ref.shape != mask.shape or key.shape != mask.shape:
        raise ValueError("canonical-order shape mismatch")
    if bool((mask & (~torch.isfinite(ref) | (ref < 0))).any()):
        raise ValueError("active reference masses must be finite and nonnegative")
    magnitude = p[..., 1:].norm(dim=-1)
    realized_mass = (p[..., 0].square() - p[..., 1:].square().sum(-1)).clamp_min(0).sqrt()
    orders = []
    for b in range(p.shape[0]):
        active = mask[b].nonzero().flatten().tolist()
        if not active:
            orders.append(torch.arange(p.shape[1], device=p.device))
            continue
        best = max((float(ref[b, i]), int(key[b, i])) for i in active)
        candidates = [i for i in active if (float(ref[b, i]), int(key[b, i])) == best]
        choice = (
            int(torch.randint(len(candidates), (), generator=generator, device=p.device))
            if randomize_identical
            else 0
        )
        dep = candidates[choice]
        independent = sorted(
            (i for i in active if i != dep),
            key=lambda i: (-float(magnitude[b, i]), -float(realized_mass[b, i]), int(key[b, i]), i),
        )
        padding = (~mask[b]).nonzero().flatten().tolist()
        orders.append(torch.tensor(independent + [dep] + padding, device=p.device))
    return torch.stack(orders)


def output_order(p4_cm: Tensor, masses: Tensor, mask: Tensor, identity_key: Tensor) -> Tensor:
    """Physical full-CM export order, not the coordinate packing order."""
    magnitude = p4_cm[..., 1:].norm(dim=-1)
    rows = []
    for b in range(mask.shape[0]):
        active = mask[b].nonzero().flatten().tolist()
        # N=2 equality is structural, not decided by boost/storage roundoff.
        rows.append(
            torch.tensor(
                sorted(
                    active,
                    key=lambda i: (
                        -float(magnitude[b, i]) if len(active) != 2 else 0,
                        -float(masses[b, i]),
                        int(identity_key[b, i]),
                        i,
                    ),
                )
                + (~mask[b]).nonzero().flatten().tolist(),
                device=mask.device,
            )
        )
    return torch.stack(rows)


def decode(
    radial: Tensor,
    direction: Tensor,
    mass_coordinate: Tensor,
    fixed_mass: Tensor,
    mass_lower: Tensor,
    mass_mask: Tensor,
    slot_mask: Tensor,
    P: Tensor,
    basis: Tensor,
) -> dict[str, Tensor]:
    """Exact generic endpoint; includes analytic N=2 and deterministic N=1."""
    direction, radial, P, basis = (work(t) for t in (direction, radial, P, basis))
    slot_mask, mass_mask = slot_mask.to(P.device), mass_mask.to(P.device)
    masks = coordinate_masks(slot_mask)
    B, M = slot_mask.shape
    if M < 1 or direction.shape != (B, M, 3) or radial.shape != (B, max(M - 2, 0)):
        raise ValueError("full-event direction/radial shapes disagree with capacity")
    W2 = P[:, 0].square() - P[:, 1:].square().sum(-1)
    W = W2.clamp_min(0).sqrt()
    frame_ok = torch.isfinite(P).all(1) & (P[:, 0] > 0) & (W2 > 1e-12)
    frame_ok &= valid_basis(basis)
    mass = decode_masses(mass_coordinate, fixed_mass, mass_lower, mass_mask, slot_mask, W)
    m = mass["masses"]
    one = masks["count"] == 1
    # A sole variable mass is forced to W; no extra degree of freedom.
    forced = one[:, None] & mass_mask
    m = torch.where(forced, W[:, None], m)
    norms = direction.norm(dim=-1)
    direction_ok = (
        (~masks["direction_mask"]) | (torch.isfinite(direction).all(-1) & (norms > 1e-10))
    ).all(1)
    unit = direction / norms.clamp_min(1e-10)[..., None]
    ratios = torch.sigmoid(radial)
    clipped = ((ratios < 1e-7) | (ratios > 1 - 1e-7)) & masks["radial_mask"]
    ratios = ratios.clamp(1e-7, 1 - 1e-7).masked_fill(~masks["radial_mask"], 1)
    radii = torch.cat((torch.ones(B, 1, device=P.device, dtype=P.dtype), ratios.cumprod(1)), 1)
    radii = torch.nn.functional.pad(radii, (0, M - radii.shape[1]))
    q = (radii[..., None] * unit).masked_fill(~masks["direction_mask"][..., None], 0)
    q = torch.where(masks["dependent_mask"][..., None], -q.sum(1, keepdim=True), q)
    shape = q.norm(dim=-1)
    finite = ((~masks["radial_mask"]) | torch.isfinite(radial)).all(1)
    valid = frame_ok & mass["valid"] & finite & direction_ok & (masks["count"] > 0)
    solver = solve_common_energy_scale(m, shape, W, validity_mask=valid)
    scale = solver.scale
    two = masks["count"] == 2
    if M >= 2:
        m1, m2 = m[:, 0], m[:, 1]
        k2 = ((W - m1 - m2) * (W + m1 + m2) * (W - m1 + m2) * (W + m1 - m2)) / (
            4 * W.square().clamp_min(1e-24)
        )
        # The analytic branch applies only to two-body rows. An unused zero or
        # negative radicand otherwise creates 0 * inf in autograd, although its
        # forward value is discarded. This preserves every selected p4 value.
        analytic_k2 = torch.where(two & valid, k2.clamp_min(0), torch.ones_like(k2))
        scale = torch.where(two & valid, analytic_k2.sqrt(), scale)
    p3 = scale[:, None, None] * q
    energy2 = (m.square() + p3.square().sum(-1)).masked_fill(~slot_mask, 1)
    energy = energy2.sqrt().masked_fill(~slot_mask, 0)
    cm = torch.cat((energy[..., None], p3), -1)
    spatial_lab_axes = torch.einsum("bij,bkj->bki", basis, p3)
    lab = boost_from_rest_frame(torch.cat((energy[..., None], spatial_lab_axes), -1), P).p4
    closure = lab.sum(1) - P
    closed = closure.abs().amax(1) <= ABS_TOL + REL_TOL * P.abs().amax(1)
    valid &= solver.converged & closed & torch.isfinite(lab).all((1, 2))
    return dict(
        p4=lab.masked_fill(~valid[:, None, None], 0),
        p4_cm=cm,
        masses=m,
        valid=valid,
        closure=closure,
        threshold=solver.threshold,
        radial_clipped=clipped,
        mass_valid=mass["valid"],
        frame_valid=frame_ok,
        direction_valid=direction_ok,
        scale=scale,
    )


def encode(
    p4: Tensor,
    fixed_mass: Tensor,
    mass_lower: Tensor,
    mass_mask: Tensor,
    slot_mask: Tensor,
    P: Tensor,
    basis: Tensor,
) -> dict[str, Tensor]:
    """Encode already packed identities; return explicit unsupported-boundary bits."""
    p4, fixed_mass, P, basis = (work(t) for t in (p4, fixed_mass, P, basis))
    slot_mask, mass_mask = slot_mask.to(P.device), mass_mask.to(P.device)
    masks = coordinate_masks(slot_mask)
    cm_result = boost_to_rest_frame(p4, P)
    p3 = torch.einsum("bji,bkj->bki", basis, cm_result.p4[..., 1:])
    magnitude = p3.norm(dim=-1)
    invariant = p4[..., 0].square() - p4[..., 1:].square().sum(-1)
    mass = torch.where(mass_mask, invariant.clamp_min(0).sqrt(), fixed_mass)
    expected_energy = (mass.square() + p4[..., 1:].square().sum(-1)).sqrt()
    shell = (
        (~slot_mask)
        | ((expected_energy - p4[..., 0]).abs() <= ABS_TOL + REL_TOL * p4[..., 0].abs())
    ).all(1)
    W = cm_result.frame_invariant_mass_GeV
    threshold = (W - mass.masked_fill(~slot_mask, 0).sum(1)).abs() <= THRESHOLD
    one = masks["count"] == 1
    mm = mass_mask & ~one[:, None] & ~threshold[:, None]
    mass_targets = encode_masses(mass, fixed_mass, mass_lower, mm, slot_mask, W)
    # Forced one-body masses have no learnable scalar but must obey their support.
    mass_valid = torch.where(
        one,
        (
            (~slot_mask)
            | torch.where(
                mass_mask,
                mass >= mass_lower.to(mass),
                (mass - fixed_mass).abs() <= ABS_TOL + REL_TOL * fixed_mass.abs(),
            )
        ).all(1),
        mass_targets["valid"],
    )
    direction = p3 / magnitude.clamp_min(1e-10)[..., None]
    north = torch.zeros_like(direction)
    north[..., 2] = 1
    dm = masks["direction_mask"] & ~threshold[:, None]
    direction = torch.where(dm[..., None], direction, north)
    width = masks["radial_mask"].shape[1]
    ratio = magnitude[:, 1 : width + 1] / magnitude[:, :width].clamp_min(1e-30)
    rm = masks["radial_mask"] & ~threshold[:, None]
    boundary = (rm & ((ratio <= 0) | (ratio >= 1))).any(1)
    boundary |= (dm & (magnitude <= 1e-10)).any(1)
    clipped = rm & ((ratio < 1e-7) | (ratio > 1 - 1e-7))
    radial = torch.logit(ratio.clamp(1e-7, 1 - 1e-7)).masked_fill(~rm, 0)
    closed = (p4.masked_fill(~slot_mask[..., None], 0).sum(1) - P).abs().amax(
        1
    ) <= ABS_TOL + REL_TOL * P.abs().amax(1)
    valid = (
        cm_result.frame_valid
        & valid_basis(basis)
        & shell
        & closed
        & mass_valid
        & ~boundary
        & (masks["count"] > 0)
    )
    valid &= ((~slot_mask) | (torch.isfinite(p4).all(-1) & (p4[..., 0] >= 0))).all(1)
    valid &= ((~mass_mask) | (invariant > 0)).all(1)
    return dict(
        radial=radial,
        direction=direction,
        mass_coordinate=mass_targets["coordinate"],
        masses=mass,
        radial_mask=rm,
        direction_mask=dm,
        mass_mask=mm,
        valid=valid,
        unsupported_boundary=boundary,
        radial_clipped=clipped,
        threshold=threshold,
        shell_valid=shell,
        closure_valid=closed,
    )
