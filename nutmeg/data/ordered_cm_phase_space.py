from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from .remnant import default_nuclear_masses

__all__ = [
    "EnergyScaleSolution",
    "LorentzBoostResult",
    "QAlignedCMFrame",
    "OrderedCMPhaseSpaceDiagnostics",
    "OrderedCMPhaseSpaceResult",
    "RemnantComposition",
    "RemnantMassLookup",
    "VisibleCMOrdering",
    "boost_from_rest_frame",
    "boost_to_rest_frame",
    "build_q_aligned_cm_frame",
    "cartesian_to_q_aligned",
    "construct_ordered_cm_phase_space",
    "construct_independent_bounded_cm_phase_space",
    "derive_remnant_composition",
    "lookup_remnant_ground_mass",
    "independent_slot_momentum_bounds",
    "rotationless_lorentz_boost",
    "q_aligned_to_cartesian",
    "solve_common_energy_scale",
    "stable_visible_cm_order",
    "stable_visible_lab_order",
]


@dataclass(frozen=True)
class RemnantComposition:
    """Integer remnant quantum numbers obtained by additive conservation."""

    A: Tensor
    Z: Tensor
    N: Tensor
    valid_integer: Tensor
    valid_az: Tensor
    present: Tensor


@dataclass(frozen=True)
class RemnantMassLookup:
    """Tensorized nuclear-mass lookup with explicit validity provenance."""

    ground_mass_GeV: Tensor
    valid_az: Tensor
    present: Tensor
    known_mass: Tensor
    approximated: Tensor
    valid_mass: Tensor


@dataclass(frozen=True)
class EnergyScaleSolution:
    """Solution of the one-dimensional on-shell energy constraint."""

    scale: Tensor
    energy_residual_GeV: Tensor
    feasible: Tensor
    threshold: Tensor
    converged: Tensor


@dataclass(frozen=True)
class LorentzBoostResult:
    """Rotationless Lorentz boost result and per-event frame diagnostics."""

    p4: Tensor
    frame_valid: Tensor
    frame_invariant_mass_GeV: Tensor
    frame_beta: Tensor


@dataclass(frozen=True)
class QAlignedCMFrame:
    """Right-handed event frame in the hadronic CM.

    ``basis[..., :, 0:3]`` contains the x, y, and z axes expressed in the
    original lab Cartesian basis.  The z axis follows ``q*`` and x lies in the
    incoming-projectile/q scattering plane.  Invalid rows carry an identity
    basis and an explicit false validity bit.
    """

    basis: Tensor
    valid: Tensor
    q_magnitude_GeV: Tensor
    transverse_projectile_magnitude_GeV: Tensor


@dataclass(frozen=True)
class VisibleCMOrdering:
    """Stable visible-only order measured in the supplied system rest frame."""

    order: Tensor
    p4_cm: Tensor
    momentum_magnitude_GeV: Tensor
    momentum_fraction: Tensor
    sorted_p4_cm: Tensor
    sorted_mask: Tensor
    sorted_momentum_magnitude_GeV: Tensor
    sorted_momentum_fraction: Tensor
    adjacent_tie: Tensor
    frame_valid: Tensor


@dataclass(frozen=True)
class OrderedCMPhaseSpaceDiagnostics:
    """Per-event diagnostics for the ordered dependent-remnant chart."""

    feasible: Tensor
    exact_closure: Tensor
    prefix_mask_valid: Tensor
    finite_inputs: Tensor
    masses_valid: Tensor
    remnant_valid: Tensor
    mass_budget_valid: Tensor
    direction_input_valid: Tensor
    rank_preserved: Tensor
    threshold: Tensor
    remnant_only: Tensor
    excitation_forced: Tensor
    solver_converged: Tensor
    energy_residual_GeV: Tensor
    momentum_residual_GeV: Tensor
    mass_shell_residual_GeV2: Tensor


@dataclass(frozen=True)
class OrderedCMPhaseSpaceResult:
    """Exact CM phase space with the dedicated remnant in the final slot.

    The visible slot order is never changed. ``all_p4_cm[..., :-1, :]`` is the
    visible topology-by-rank and ``all_p4_cm[..., -1, :]`` is always the
    remnant, so the latter cannot participate in the visible ordering.
    """

    visible_p4_cm: Tensor
    remnant_p4_cm: Tensor
    all_p4_cm: Tensor
    all_mask: Tensor
    visible_shape_radii: Tensor
    radial_ratios: Tensor
    unit_directions: Tensor
    remnant_shape_vector: Tensor
    remnant_ground_mass_GeV: Tensor
    remnant_excitation_GeV: Tensor
    remnant_mass_GeV: Tensor
    remnant_atom_mask: Tensor
    common_scale_GeV: Tensor
    diagnostics: OrderedCMPhaseSpaceDiagnostics


def derive_remnant_composition(
    initial_baryon_number: Tensor,
    initial_charge_e: Tensor,
    visible_baryon_number: Tensor,
    visible_charge_e: Tensor,
    visible_mask: Tensor,
    *,
    continuation_baryon_number: Tensor | None = None,
    continuation_charge_e: Tensor | None = None,
    integer_tolerance: float = 1.0e-5,
) -> RemnantComposition:
    """Derive ``(A, Z)`` from initial, continuation, and visible topology.

    Inputs may carry signed additive quantum numbers, so antinuclei and charged
    continuation leptons are handled by the same conservation equation.  The
    visible tensors have shape ``[..., K]`` and all event-level inputs
    broadcast to ``[...]``.
    """

    mask = torch.as_tensor(visible_mask, dtype=torch.bool)
    visible_baryon = torch.as_tensor(visible_baryon_number, device=mask.device)
    visible_charge = torch.as_tensor(visible_charge_e, device=mask.device)
    if visible_baryon.shape != mask.shape or visible_charge.shape != mask.shape:
        raise ValueError("visible quantum numbers and visible_mask must have identical shapes")

    dtype = torch.promote_types(visible_baryon.dtype, visible_charge.dtype)
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()
    visible_baryon = visible_baryon.to(dtype=dtype)
    visible_charge = visible_charge.to(dtype=dtype)
    event_shape = mask.shape[:-1]

    initial_baryon = _event_tensor(
        initial_baryon_number,
        event_shape,
        device=mask.device,
        dtype=dtype,
        name="initial_baryon_number",
    )
    initial_charge = _event_tensor(
        initial_charge_e, event_shape, device=mask.device, dtype=dtype, name="initial_charge_e"
    )
    continuation_baryon = _optional_event_tensor(
        continuation_baryon_number, event_shape, initial_baryon
    )
    continuation_charge = _optional_event_tensor(continuation_charge_e, event_shape, initial_charge)

    mask_f = mask.to(dtype=dtype)
    raw_A = initial_baryon - continuation_baryon - (visible_baryon * mask_f).sum(dim=-1)
    raw_Z = initial_charge - continuation_charge - (visible_charge * mask_f).sum(dim=-1)
    rounded_A = torch.round(raw_A)
    rounded_Z = torch.round(raw_Z)
    finite = torch.isfinite(raw_A) & torch.isfinite(raw_Z)
    valid_integer = (
        finite
        & ((raw_A - rounded_A).abs() <= float(integer_tolerance))
        & ((raw_Z - rounded_Z).abs() <= float(integer_tolerance))
    )
    A = rounded_A.to(dtype=torch.long)
    Z = rounded_Z.to(dtype=torch.long)
    valid_az = valid_integer & (A >= 0) & (Z >= 0) & (Z <= A)
    present = valid_az & (A > 0)
    return RemnantComposition(
        A=A, Z=Z, N=A - Z, valid_integer=valid_integer, valid_az=valid_az, present=present
    )


@lru_cache(maxsize=1)
def _nuclear_mass_table_cpu() -> tuple[Tensor, Tensor]:
    masses = default_nuclear_masses()
    max_A = max(512, *(int(A) for A, _Z in masses))
    max_Z = max(512, *(int(Z) for _A, Z in masses))
    table = torch.zeros(max_A + 1, max_Z + 1, dtype=torch.float64)
    known = torch.zeros(max_A + 1, max_Z + 1, dtype=torch.bool)
    for (A, Z), mass in masses.items():
        if 0 <= int(A) <= max_A and 0 <= int(Z) <= max_Z:
            table[int(A), int(Z)] = float(mass)
            known[int(A), int(Z)] = True
    return table, known


@torch.compiler.disable
def lookup_remnant_ground_mass(
    A: Tensor,
    Z: Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    allow_approximation: bool = False,
    approximation_mass_per_nucleon_GeV: float = 0.9315,
) -> RemnantMassLookup:
    """Look up AME2020 ground masses without hiding invalid or missing nuclei.

    The cached AME table is constructed from a packaged text resource on CPU.
    Keep that Python/file-I/O boundary outside Dynamo: tracing it creates a
    large CPU constant-construction kernel and has triggered a GCC internal
    compiler error on Perlmutter. The returned tensors remain ordinary inputs
    to the surrounding compiled physics graph.
    """

    A = torch.as_tensor(A)
    Z = torch.as_tensor(Z, device=A.device)
    if A.shape != Z.shape:
        raise ValueError("remnant A and Z must have identical shapes")
    if dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
        raise ValueError("nuclear masses require a floating-point dtype")
    A = A.to(dtype=torch.long)
    Z = Z.to(dtype=torch.long)
    valid_az = (A >= 0) & (Z >= 0) & (Z <= A)
    present = valid_az & (A > 0)

    table_cpu, known_cpu = _nuclear_mass_table_cpu()
    table = table_cpu.to(device=A.device, dtype=dtype)
    known_table = known_cpu.to(device=A.device)
    in_range = (A >= 0) & (Z >= 0) & (A < table.shape[0]) & (Z < table.shape[1])
    safe_A = A.clamp(0, table.shape[0] - 1)
    safe_Z = Z.clamp(0, table.shape[1] - 1)
    known_mass = in_range & known_table[safe_A, safe_Z] & present
    exact_mass = table[safe_A, safe_Z]
    fallback_mass = float(approximation_mass_per_nucleon_GeV) * A.to(dtype=dtype).clamp_min(0)
    approximated = present & ~known_mass & bool(allow_approximation)
    valid_mass = known_mass | approximated
    ground_mass = torch.where(known_mass, exact_mass, fallback_mass)
    ground_mass = ground_mass.masked_fill(~valid_mass, 0.0)
    return RemnantMassLookup(
        ground_mass_GeV=ground_mass,
        valid_az=valid_az,
        present=present,
        known_mass=known_mass,
        approximated=approximated,
        valid_mass=valid_mass,
    )


def rotationless_lorentz_boost(
    p4: Tensor,
    frame_p4: Tensor,
    *,
    to_rest: bool,
    frame_valid_mask: Tensor | None = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResult:
    """Apply a stable canonical boost to or from ``frame_p4``'s rest frame.

    ``p4`` may have shape ``[..., 4]`` or ``[..., K, 4]`` (and may contain
    further item axes) while ``frame_p4`` has event shape ``[..., 4]``.
    The boost is rotationless, so CM directions remain expressed in the lab
    Cartesian basis. Invalid/non-timelike frames return zero four-vectors and
    an explicit false ``frame_valid`` mask.
    """

    value = torch.as_tensor(p4)
    frame = torch.as_tensor(frame_p4, device=value.device, dtype=value.dtype)
    if value.ndim < 1 or value.shape[-1] != 4:
        raise ValueError("p4 must have final dimension 4")
    if frame.ndim < 1 or frame.shape[-1] != 4:
        raise ValueError("frame_p4 must have final dimension 4")
    if not value.dtype.is_floating_point:
        raise ValueError("Lorentz boost inputs must be floating point")
    event_shape = frame.shape[:-1]
    if value.ndim < frame.ndim or value.shape[: len(event_shape)] != event_shape:
        raise ValueError(
            "p4 leading event dimensions must match frame_p4; item axes follow the event axes"
        )
    item_ndim = value.ndim - frame.ndim

    frame_energy = frame[..., 0]
    frame_momentum = frame[..., 1:]
    frame_p2 = frame_momentum.square().sum(dim=-1)
    frame_m2 = frame_energy.square() - frame_p2
    finite_frame = torch.isfinite(frame).all(dim=-1)
    valid = finite_frame & (frame_energy > 0.0) & (frame_m2 > float(timelike_tolerance_GeV2))
    if frame_valid_mask is not None:
        valid &= _event_bool_tensor(
            frame_valid_mask,
            event_shape,
            device=value.device,
            name="frame_valid_mask",
        )

    safe_energy = torch.where(valid, frame_energy, torch.ones_like(frame_energy))
    safe_momentum = torch.where(
        valid.unsqueeze(-1), frame_momentum, torch.zeros_like(frame_momentum)
    )
    beta = safe_momentum / safe_energy.unsqueeze(-1)
    beta2 = beta.square().sum(dim=-1).clamp(0.0, 1.0 - torch.finfo(value.dtype).eps)
    gamma = torch.rsqrt((1.0 - beta2).clamp_min(torch.finfo(value.dtype).eps))
    # (gamma - 1) / beta^2 = gamma^2 / (gamma + 1), including beta=0.
    boost_coefficient = gamma.square() / (gamma + 1.0)

    expand_shape_scalar = (*event_shape, *((1,) * item_ndim))
    expand_shape_vector = (*expand_shape_scalar, 3)
    beta_expanded = beta.reshape(expand_shape_vector)
    gamma_expanded = gamma.reshape(expand_shape_scalar)
    coefficient_expanded = boost_coefficient.reshape(expand_shape_scalar)
    energy = value[..., 0]
    momentum = value[..., 1:]
    beta_dot_p = (beta_expanded * momentum).sum(dim=-1)
    sign = -1.0 if bool(to_rest) else 1.0
    boosted_energy = gamma_expanded * (energy + sign * beta_dot_p)
    boosted_momentum = (
        momentum
        + (coefficient_expanded * beta_dot_p + sign * gamma_expanded * energy).unsqueeze(-1)
        * beta_expanded
    )
    boosted = torch.cat((boosted_energy.unsqueeze(-1), boosted_momentum), dim=-1)
    valid_expanded = valid.reshape(expand_shape_scalar)
    boosted = boosted.masked_fill(~valid_expanded.unsqueeze(-1), 0.0)
    return LorentzBoostResult(
        p4=boosted,
        frame_valid=valid,
        frame_invariant_mass_GeV=torch.sqrt(frame_m2.clamp_min(0.0)).masked_fill(~valid, 0.0),
        frame_beta=beta.masked_fill(~valid.unsqueeze(-1), 0.0),
    )


def boost_to_rest_frame(
    p4: Tensor,
    frame_p4: Tensor,
    *,
    frame_valid_mask: Tensor | None = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResult:
    """Rotationless boost from lab coordinates into ``frame_p4``'s rest frame."""

    return rotationless_lorentz_boost(
        p4,
        frame_p4,
        to_rest=True,
        frame_valid_mask=frame_valid_mask,
        timelike_tolerance_GeV2=timelike_tolerance_GeV2,
    )


def boost_from_rest_frame(
    p4_cm: Tensor,
    frame_p4: Tensor,
    *,
    frame_valid_mask: Tensor | None = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResult:
    """Inverse rotationless boost from the rest frame back to the lab."""

    return rotationless_lorentz_boost(
        p4_cm,
        frame_p4,
        to_rest=False,
        frame_valid_mask=frame_valid_mask,
        timelike_tolerance_GeV2=timelike_tolerance_GeV2,
    )


def _least_aligned_axis(unit: Tensor) -> Tensor:
    axis_id = unit.abs().argmin(dim=-1)
    return torch.nn.functional.one_hot(axis_id, num_classes=3).to(dtype=unit.dtype)


def build_q_aligned_cm_frame(
    projectile_p4_lab: Tensor,
    lepton_p4_lab: Tensor,
    P_X_lab: Tensor,
    *,
    frame_valid_mask: Tensor | None = None,
    direction_epsilon_GeV: float = 1.0e-10,
) -> QAlignedCMFrame:
    """Construct a deterministic q-aligned orthonormal basis in the P_X CM.

    The canonical Lorentz boost is rotationless, so the returned axes are
    expressed in the same Cartesian basis as both lab and CM vectors.  The
    incoming projectile fixes the transverse x-axis.  At the measure-zero
    collinear boundary a deterministic least-aligned Cartesian axis fixes the
    otherwise arbitrary azimuth without making the frame invalid.
    """

    projectile = torch.as_tensor(projectile_p4_lab)
    lepton = torch.as_tensor(lepton_p4_lab, device=projectile.device, dtype=projectile.dtype)
    frame = torch.as_tensor(P_X_lab, device=projectile.device, dtype=projectile.dtype)
    if projectile.shape != lepton.shape or projectile.shape != frame.shape:
        raise ValueError("projectile_p4_lab, lepton_p4_lab, and P_X_lab must match")
    if projectile.ndim < 2 or projectile.shape[-1] != 4:
        raise ValueError("q-aligned frame inputs must have shape [..., 4]")

    q_p4 = projectile - lepton
    pair = torch.stack((q_p4, projectile), dim=-2)
    boosted = boost_to_rest_frame(pair, frame, frame_valid_mask=frame_valid_mask)
    q_star = boosted.p4[..., 0, 1:4]
    projectile_star = boosted.p4[..., 1, 1:4]
    eps = float(direction_epsilon_GeV)
    q_norm = torch.linalg.vector_norm(q_star, dim=-1)
    q_finite = torch.isfinite(q_star).all(dim=-1)
    z = q_star / q_norm.unsqueeze(-1).clamp_min(eps)

    transverse = projectile_star - (projectile_star * z).sum(dim=-1, keepdim=True) * z
    transverse_norm = torch.linalg.vector_norm(transverse, dim=-1)
    fallback_axis = _least_aligned_axis(z)
    fallback_transverse = fallback_axis - (
        fallback_axis * z
    ).sum(dim=-1, keepdim=True) * z
    use_projectile = torch.isfinite(transverse).all(dim=-1) & (transverse_norm > eps)
    x_seed = torch.where(use_projectile.unsqueeze(-1), transverse, fallback_transverse)
    x = x_seed / torch.linalg.vector_norm(x_seed, dim=-1, keepdim=True).clamp_min(eps)
    y_seed = torch.linalg.cross(z, x, dim=-1)
    y = y_seed / torch.linalg.vector_norm(y_seed, dim=-1, keepdim=True).clamp_min(eps)
    # Re-orthogonalize x so numerical drift cannot spoil inverse rotations.
    x = torch.linalg.cross(y, z, dim=-1)
    basis = torch.stack((x, y, z), dim=-1)

    finite_basis = torch.isfinite(basis).all(dim=(-2, -1))
    valid = boosted.frame_valid & q_finite & (q_norm > eps) & finite_basis
    identity = torch.eye(3, dtype=basis.dtype, device=basis.device).expand_as(basis)
    basis = torch.where(valid.unsqueeze(-1).unsqueeze(-1), basis, identity)
    return QAlignedCMFrame(
        basis=basis,
        valid=valid,
        q_magnitude_GeV=torch.nan_to_num(q_norm),
        transverse_projectile_magnitude_GeV=torch.nan_to_num(transverse_norm),
    )


def cartesian_to_q_aligned(vector: Tensor, basis: Tensor) -> Tensor:
    """Rotate Cartesian vectors into coordinates of a q-aligned basis."""

    value = torch.as_tensor(vector)
    frame = torch.as_tensor(basis, device=value.device, dtype=value.dtype)
    if value.ndim < 2 or value.shape[-1] != 3:
        raise ValueError("vector must have shape [B,...,3]")
    if frame.shape != (value.shape[0], 3, 3):
        raise ValueError("basis must have shape [B,3,3]")
    return torch.einsum("b...i,bij->b...j", value, frame)


def q_aligned_to_cartesian(vector: Tensor, basis: Tensor) -> Tensor:
    """Rotate q-aligned vector coordinates back to Cartesian components."""

    value = torch.as_tensor(vector)
    frame = torch.as_tensor(basis, device=value.device, dtype=value.dtype)
    if value.ndim < 2 or value.shape[-1] != 3:
        raise ValueError("vector must have shape [B,...,3]")
    if frame.shape != (value.shape[0], 3, 3):
        raise ValueError("basis must have shape [B,3,3]")
    return torch.einsum("b...j,bij->b...i", value, frame)


def stable_visible_cm_order(
    visible_p4_lab: Tensor,
    visible_mask: Tensor,
    P_X_lab: Tensor,
    *,
    tie_absolute_tolerance_GeV: float = 1.0e-8,
    tie_relative_tolerance: float = 1.0e-6,
    frame_valid_mask: Tensor | None = None,
) -> VisibleCMOrdering:
    """Return stable descending visible ``|p*|`` order in the ``P_X`` CM.

    Only the passed visible slots are sorted; no remnant argument exists, which
    makes accidental remnant participation impossible. Ties preserve the input
    order through PyTorch's stable argsort and are also reported explicitly.
    """

    visible_p4 = torch.as_tensor(visible_p4_lab)
    mask = torch.as_tensor(visible_mask, device=visible_p4.device, dtype=torch.bool)
    if visible_p4.ndim < 2 or visible_p4.shape[-1] != 4:
        raise ValueError("visible_p4_lab must have shape [..., K, 4]")
    if mask.shape != visible_p4.shape[:-1]:
        raise ValueError("visible_mask must have shape [..., K]")
    frame = torch.as_tensor(P_X_lab, device=visible_p4.device, dtype=visible_p4.dtype)
    if frame.shape != (*visible_p4.shape[:-2], 4):
        raise ValueError("P_X_lab must have shape [..., 4] matching visible event dimensions")

    boost = boost_to_rest_frame(
        visible_p4,
        frame,
        frame_valid_mask=frame_valid_mask,
    )
    momentum = torch.linalg.vector_norm(boost.p4[..., 1:], dim=-1)
    active = mask & boost.frame_valid.unsqueeze(-1)
    sort_key = torch.where(active, -momentum, torch.full_like(momentum, float("inf")))
    order = torch.argsort(sort_key, dim=-1, stable=True)
    gather_p4 = order.unsqueeze(-1).expand(*order.shape, 4)
    sorted_p4 = boost.p4.gather(dim=-2, index=gather_p4)
    sorted_mask = mask.gather(dim=-1, index=order)
    sorted_momentum = momentum.gather(dim=-1, index=order).masked_fill(~sorted_mask, 0.0)
    momentum_sum = (momentum * active.to(dtype=momentum.dtype)).sum(dim=-1, keepdim=True)
    fraction = torch.where(
        momentum_sum > 0.0,
        momentum / momentum_sum.clamp_min(torch.finfo(momentum.dtype).tiny),
        torch.zeros_like(momentum),
    ).masked_fill(~active, 0.0)
    sorted_fraction = fraction.gather(dim=-1, index=order).masked_fill(~sorted_mask, 0.0)
    if int(visible_p4.shape[-2]) > 1:
        adjacent_active = sorted_mask[..., :-1] & sorted_mask[..., 1:]
        tie_scale = torch.maximum(sorted_momentum[..., :-1].abs(), sorted_momentum[..., 1:].abs())
        adjacent_tie = adjacent_active & (
            (sorted_momentum[..., :-1] - sorted_momentum[..., 1:]).abs()
            <= float(tie_absolute_tolerance_GeV) + float(tie_relative_tolerance) * tie_scale
        )
    else:
        adjacent_tie = torch.zeros(
            (*visible_p4.shape[:-2], 0), dtype=torch.bool, device=visible_p4.device
        )
    return VisibleCMOrdering(
        order=order,
        p4_cm=boost.p4,
        momentum_magnitude_GeV=momentum.masked_fill(~active, 0.0),
        momentum_fraction=fraction,
        sorted_p4_cm=sorted_p4,
        sorted_mask=sorted_mask,
        sorted_momentum_magnitude_GeV=sorted_momentum,
        sorted_momentum_fraction=sorted_fraction,
        adjacent_tie=adjacent_tie,
        frame_valid=boost.frame_valid,
    )


def stable_visible_lab_order(
    visible_p4_lab: Tensor,
    visible_mask: Tensor,
    P_X_lab: Tensor,
    *,
    tie_absolute_tolerance_GeV: float = 1.0e-8,
    tie_relative_tolerance: float = 1.0e-6,
    frame_valid_mask: Tensor | None = None,
) -> VisibleCMOrdering:
    """Return stable descending lab-``|p|`` order with CM four-vectors.

    This is an explicit diagnostic compatibility chart for the historical
    momentum-ranked sequence.  The visible slots are ranked in the lab, while
    their returned four-vectors and momentum magnitudes are evaluated in the
    supplied ``P_X`` rest frame.  The remnant is never an input slot.
    """

    visible_p4 = torch.as_tensor(visible_p4_lab)
    mask = torch.as_tensor(visible_mask, device=visible_p4.device, dtype=torch.bool)
    if visible_p4.ndim < 2 or visible_p4.shape[-1] != 4:
        raise ValueError("visible_p4_lab must have shape [..., K, 4]")
    if mask.shape != visible_p4.shape[:-1]:
        raise ValueError("visible_mask must have shape [..., K]")
    frame = torch.as_tensor(P_X_lab, device=visible_p4.device, dtype=visible_p4.dtype)
    if frame.shape != (*visible_p4.shape[:-2], 4):
        raise ValueError("P_X_lab must have shape [..., 4] matching visible event dimensions")

    boost = boost_to_rest_frame(
        visible_p4,
        frame,
        frame_valid_mask=frame_valid_mask,
    )
    lab_momentum = torch.linalg.vector_norm(visible_p4[..., 1:], dim=-1)
    cm_momentum = torch.linalg.vector_norm(boost.p4[..., 1:], dim=-1)
    active = mask & boost.frame_valid.unsqueeze(-1)
    sort_key = torch.where(active, -lab_momentum, torch.full_like(lab_momentum, float("inf")))
    order = torch.argsort(sort_key, dim=-1, stable=True)
    gather_p4 = order.unsqueeze(-1).expand(*order.shape, 4)
    sorted_p4 = boost.p4.gather(dim=-2, index=gather_p4)
    sorted_mask = mask.gather(dim=-1, index=order)
    sorted_cm_momentum = cm_momentum.gather(dim=-1, index=order).masked_fill(
        ~sorted_mask, 0.0
    )
    cm_sum = (cm_momentum * active.to(dtype=cm_momentum.dtype)).sum(dim=-1, keepdim=True)
    cm_fraction = torch.where(
        cm_sum > 0.0,
        cm_momentum / cm_sum.clamp_min(torch.finfo(cm_momentum.dtype).tiny),
        torch.zeros_like(cm_momentum),
    ).masked_fill(~active, 0.0)
    sorted_fraction = cm_fraction.gather(dim=-1, index=order).masked_fill(~sorted_mask, 0.0)
    sorted_lab_momentum = lab_momentum.gather(dim=-1, index=order).masked_fill(
        ~sorted_mask, 0.0
    )
    if int(visible_p4.shape[-2]) > 1:
        adjacent_active = sorted_mask[..., :-1] & sorted_mask[..., 1:]
        tie_scale = torch.maximum(
            sorted_lab_momentum[..., :-1].abs(), sorted_lab_momentum[..., 1:].abs()
        )
        adjacent_tie = adjacent_active & (
            (sorted_lab_momentum[..., :-1] - sorted_lab_momentum[..., 1:]).abs()
            <= float(tie_absolute_tolerance_GeV) + float(tie_relative_tolerance) * tie_scale
        )
    else:
        adjacent_tie = torch.zeros(
            (*visible_p4.shape[:-2], 0), dtype=torch.bool, device=visible_p4.device
        )
    return VisibleCMOrdering(
        order=order,
        p4_cm=boost.p4,
        momentum_magnitude_GeV=cm_momentum.masked_fill(~active, 0.0),
        momentum_fraction=cm_fraction,
        sorted_p4_cm=sorted_p4,
        sorted_mask=sorted_mask,
        sorted_momentum_magnitude_GeV=sorted_cm_momentum,
        sorted_momentum_fraction=sorted_fraction,
        adjacent_tie=adjacent_tie,
        frame_valid=boost.frame_valid,
    )


class _ImplicitCommonEnergyScale(torch.autograd.Function):
    """Robust bisection forward with the exact implicit-function backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        masses: Tensor,
        shape_magnitudes: Tensor,
        M_X: Tensor,
        solve_mask: Tensor,
        iterations: int,
    ) -> Tensor:
        work_dtype = torch.float64
        masses_work = masses.to(dtype=work_dtype)
        shapes_work = shape_magnitudes.to(dtype=work_dtype)
        mx_work = M_X.to(dtype=work_dtype)
        active = solve_mask.bool()
        shape_sum = shapes_work.sum(dim=-1)
        lower = torch.zeros_like(mx_work)
        # Since sqrt(m_i^2 + lambda^2 s_i^2) >= lambda s_i,
        # M_X / sum_i(s_i) is a guaranteed upper bracket.
        upper = mx_work.clamp_min(0.0) / shape_sum.clamp_min(torch.finfo(work_dtype).tiny)
        upper = torch.where(active, upper, torch.zeros_like(upper))
        for _ in range(int(iterations)):
            midpoint = 0.5 * (lower + upper)
            energy = torch.sqrt(
                masses_work.square() + midpoint.unsqueeze(-1).square() * shapes_work.square()
            ).sum(dim=-1)
            below = energy < mx_work
            lower = torch.where(active & below, midpoint, lower)
            upper = torch.where(active & ~below, midpoint, upper)
        scale = torch.where(active, 0.5 * (lower + upper), torch.zeros_like(mx_work))
        scale_out = scale.to(dtype=M_X.dtype)
        ctx.save_for_backward(masses, shape_magnitudes, scale_out, active)
        return scale_out

    @staticmethod
    def backward(ctx, grad_output: Tensor):  # type: ignore[override]
        masses, shape_magnitudes, scale, active = ctx.saved_tensors
        scale_column = scale.unsqueeze(-1)
        energies = torch.sqrt(
            masses.square() + scale_column.square() * shape_magnitudes.square()
        ).clamp_min(torch.finfo(masses.dtype).tiny)
        derivative = scale * (shape_magnitudes.square() / energies).sum(dim=-1)
        safe_derivative = derivative.clamp_min(torch.finfo(derivative.dtype).eps)
        common = torch.where(active, grad_output / safe_derivative, torch.zeros_like(grad_output))
        grad_masses = -common.unsqueeze(-1) * masses / energies
        grad_shapes = -common.unsqueeze(-1) * scale_column.square() * shape_magnitudes / energies
        grad_mx = common
        return grad_masses, grad_shapes, grad_mx, None, None


def solve_common_energy_scale(
    masses_GeV: Tensor,
    shape_magnitudes: Tensor,
    M_X_GeV: Tensor,
    *,
    validity_mask: Tensor | None = None,
    iterations: int = 80,
    absolute_tolerance_GeV: float = 2.0e-6,
    relative_tolerance: float = 2.0e-6,
    threshold_tolerance_GeV: float = 1.0e-8,
    shape_epsilon: float = 1.0e-12,
) -> EnergyScaleSolution:
    """Solve ``sum_i sqrt(m_i^2 + lambda^2 |q_i|^2) = M_X``.

    The positive solution is unique whenever the event is above threshold and
    at least one shape magnitude is nonzero.  The forward pass uses a guaranteed
    bracket and bisection; the backward pass uses the implicit derivative of
    the energy equation rather than differentiating through bisection choices.
    """

    masses = torch.as_tensor(masses_GeV)
    shapes = torch.as_tensor(shape_magnitudes, device=masses.device, dtype=masses.dtype)
    if masses.shape != shapes.shape or masses.ndim < 1:
        raise ValueError("masses and shape magnitudes must have identical shape [..., N]")
    if not masses.dtype.is_floating_point:
        raise ValueError("energy-scale inputs must be floating point")
    event_shape = masses.shape[:-1]
    mx = _event_tensor(
        M_X_GeV, event_shape, device=masses.device, dtype=masses.dtype, name="M_X_GeV"
    )
    if validity_mask is None:
        requested = torch.ones(event_shape, dtype=torch.bool, device=masses.device)
    else:
        requested = _event_bool_tensor(
            validity_mask, event_shape, device=masses.device, name="validity_mask"
        )

    finite = (
        torch.isfinite(masses).all(dim=-1) & torch.isfinite(shapes).all(dim=-1) & torch.isfinite(mx)
    )
    nonnegative = (masses >= 0.0).all(dim=-1) & (shapes >= 0.0).all(dim=-1) & (mx >= 0.0)
    rest_mass = masses.sum(dim=-1)
    excess = mx - rest_mass
    budget_valid = excess >= -float(threshold_tolerance_GeV)
    threshold = (
        requested
        & finite
        & nonnegative
        & budget_valid
        & (excess.abs() <= float(threshold_tolerance_GeV))
    )
    has_shape = shapes.sum(dim=-1) > float(shape_epsilon)
    solve_mask = (
        requested & finite & nonnegative & (excess > float(threshold_tolerance_GeV)) & has_shape
    )
    feasible = threshold | solve_mask

    safe_masses = torch.nan_to_num(masses, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    safe_shapes = torch.nan_to_num(shapes, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    safe_mx = torch.nan_to_num(mx, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    scale = _ImplicitCommonEnergyScale.apply(
        safe_masses, safe_shapes, safe_mx, solve_mask, int(iterations)
    )
    energy = torch.sqrt(
        safe_masses.square() + scale.unsqueeze(-1).square() * safe_shapes.square()
    ).sum(dim=-1)
    residual = energy - safe_mx
    tolerance = float(absolute_tolerance_GeV) + float(relative_tolerance) * safe_mx.abs()
    converged = feasible & (residual.abs() <= tolerance)
    return EnergyScaleSolution(
        scale=scale,
        energy_residual_GeV=residual,
        feasible=feasible,
        threshold=threshold,
        converged=converged,
    )


def independent_slot_momentum_bounds(
    masses_GeV: Tensor,
    active_mask: Tensor,
    M_X_GeV: Tensor,
    *,
    threshold_tolerance_GeV: float = 1.0e-8,
) -> tuple[Tensor, Tensor]:
    """Return the exact per-slot two-body CM momentum upper bounds.

    Slot ``i`` is treated as one body and all other active slots as a system
    at its minimum invariant mass.  This is the largest momentum compatible
    with that slot's on-shell mass and the event mass budget.  Applying the
    bounds independently does *not* enforce a jointly feasible N-body point.
    """

    masses = torch.as_tensor(masses_GeV)
    mask = torch.as_tensor(active_mask, device=masses.device, dtype=torch.bool)
    if masses.shape != mask.shape or masses.ndim < 1:
        raise ValueError("masses_GeV and active_mask must have identical [...,N] shapes")
    if not masses.dtype.is_floating_point:
        raise ValueError("masses_GeV must be floating point")
    event_shape = masses.shape[:-1]
    mx = _event_tensor(
        M_X_GeV, event_shape, device=masses.device, dtype=masses.dtype, name="M_X_GeV"
    )
    safe_mass = torch.nan_to_num(masses, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    safe_mass = safe_mass.masked_fill(~mask, 0.0)
    safe_mx = torch.nan_to_num(mx, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    total_rest = safe_mass.sum(dim=-1)
    rest_mass = total_rest.unsqueeze(-1) - safe_mass
    s = safe_mx.square().unsqueeze(-1)
    plus = (safe_mass + rest_mass).square()
    minus = (safe_mass - rest_mass).square()
    kallen = (s - plus) * (s - minus)
    denominator = 2.0 * safe_mx.unsqueeze(-1).clamp_min(float(threshold_tolerance_GeV))
    upper = torch.sqrt(kallen.clamp_min(0.0)) / denominator
    budget_valid = (
        torch.isfinite(mx)
        & torch.isfinite(masses).all(dim=-1)
        & ((~mask) | (masses >= 0.0)).all(dim=-1)
        & (mx >= total_rest - float(threshold_tolerance_GeV))
    )
    upper = upper.masked_fill(~mask, 0.0)
    upper = upper.masked_fill(~budget_valid.unsqueeze(-1), 0.0)
    return upper, budget_valid


def construct_independent_bounded_cm_phase_space(
    radial_logits: Tensor,
    directions: Tensor,
    visible_masses_GeV: Tensor,
    visible_mask: Tensor,
    M_X_GeV: Tensor,
    remnant_ground_mass_GeV: Tensor,
    *,
    remnant_valid_mask: Tensor | None = None,
    radial_epsilon: float = 1.0e-7,
    direction_epsilon: float = 1.0e-10,
    threshold_tolerance_GeV: float = 1.0e-8,
    closure_absolute_tolerance_GeV: float = 2.0e-6,
    closure_relative_tolerance: float = 2.0e-6,
) -> OrderedCMPhaseSpaceResult:
    """Build independently bounded on-shell slots without N-body closure.

    The last slot is always the remnant.  Radius logits map through a sigmoid
    to each slot's direction-independent two-body upper bound.  No centering,
    common energy rescaling, post-hoc sorting, or conservation penalty is
    applied; closure is reported only as a diagnostic.
    """

    direction = torch.as_tensor(directions)
    if direction.ndim < 2 or direction.shape[-1] != 3:
        raise ValueError("directions must have shape [...,K+1,3]")
    if not direction.dtype.is_floating_point:
        raise ValueError("directions must be floating point")
    event_shape = direction.shape[:-2]
    all_slots = int(direction.shape[-2])
    if all_slots < 1:
        raise ValueError("independent bounded phase space requires a remnant slot")
    K = all_slots - 1
    device, dtype = direction.device, direction.dtype
    visible_mass = torch.as_tensor(visible_masses_GeV, device=device, dtype=dtype)
    mask = torch.as_tensor(visible_mask, device=device, dtype=torch.bool)
    if visible_mass.shape != (*event_shape, K) or mask.shape != (*event_shape, K):
        raise ValueError("visible masses and mask must have shape [...,K]")
    logits = torch.as_tensor(radial_logits, device=device, dtype=dtype)
    if logits.shape != (*event_shape, all_slots):
        raise ValueError("radial_logits must have shape [...,K+1]")
    mx = _event_tensor(M_X_GeV, event_shape, device=device, dtype=dtype, name="M_X_GeV")
    ground = _event_tensor(
        remnant_ground_mass_GeV,
        event_shape,
        device=device,
        dtype=dtype,
        name="remnant_ground_mass_GeV",
    )
    if remnant_valid_mask is None:
        remnant_valid = torch.ones(event_shape, dtype=torch.bool, device=device)
    else:
        remnant_valid = _event_bool_tensor(
            remnant_valid_mask, event_shape, device=device, name="remnant_valid_mask"
        )
    all_mask = torch.cat((mask, remnant_valid.unsqueeze(-1)), dim=-1)
    all_masses = torch.cat(
        (
            torch.nan_to_num(visible_mass, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0),
            torch.nan_to_num(ground, nan=0.0, posinf=0.0, neginf=0.0)
            .clamp_min(0.0)
            .unsqueeze(-1),
        ),
        dim=-1,
    ).masked_fill(~all_mask, 0.0)
    pmax, mass_budget_valid = independent_slot_momentum_bounds(
        all_masses,
        all_mask,
        mx,
        threshold_tolerance_GeV=threshold_tolerance_GeV,
    )
    safe_direction = torch.nan_to_num(direction, nan=0.0, posinf=0.0, neginf=0.0)
    direction_norm = torch.linalg.vector_norm(safe_direction, dim=-1, keepdim=True)
    north = torch.zeros_like(safe_direction)
    north[..., 2] = 1.0
    unit = torch.where(
        direction_norm > float(direction_epsilon),
        safe_direction / direction_norm.clamp_min(float(direction_epsilon)),
        north,
    )
    fraction = torch.sigmoid(torch.nan_to_num(logits)).clamp(
        float(radial_epsilon), 1.0 - float(radial_epsilon)
    )
    radii = (pmax * fraction).masked_fill(~all_mask, 0.0)
    p3 = radii.unsqueeze(-1) * unit
    energy = torch.sqrt(all_masses.square() + radii.square())
    all_p4 = torch.cat((energy.unsqueeze(-1), p3), dim=-1).masked_fill(
        ~all_mask.unsqueeze(-1), 0.0
    )
    energy_residual = all_p4[..., 0].sum(dim=-1) - mx
    momentum_residual_vector = all_p4[..., 1:4].sum(dim=-2)
    momentum_residual = torch.linalg.vector_norm(momentum_residual_vector, dim=-1)
    tolerance = float(closure_absolute_tolerance_GeV) + float(closure_relative_tolerance) * mx.abs()
    exact_closure = (
        mass_budget_valid
        & remnant_valid
        & (energy_residual.abs() <= tolerance)
        & (momentum_residual <= tolerance)
    )
    shell = all_p4[..., 0].square() - all_p4[..., 1:4].square().sum(dim=-1) - all_masses.square()
    mass_shell_residual = shell.abs().masked_fill(~all_mask, 0.0).amax(dim=-1)
    multiplicity = mask.sum(dim=-1)
    slot_index = torch.arange(K, device=device)
    prefix_mask_valid = (mask == (slot_index < multiplicity.unsqueeze(-1))).all(dim=-1)
    direction_valid = ((~all_mask) | (direction_norm.squeeze(-1) > direction_epsilon)).all(dim=-1)
    finite_inputs = (
        torch.isfinite(direction).all(dim=(-1, -2))
        & torch.isfinite(logits).all(dim=-1)
        & torch.isfinite(mx)
        & torch.isfinite(all_masses).all(dim=-1)
    )
    masses_valid = ((~all_mask) | (all_masses >= 0.0)).all(dim=-1) & (mx >= 0.0)
    if K > 1:
        adjacent = mask[..., 1:] & mask[..., :-1]
        rank_preserved = (
            (~adjacent) | (radii[..., 1:K] <= radii[..., : K - 1] + 2.0e-6)
        ).all(dim=-1)
        ratios = torch.where(
            adjacent,
            radii[..., 1:K] / radii[..., : K - 1].clamp_min(direction_epsilon),
            torch.ones_like(radii[..., 1:K]),
        )
    else:
        rank_preserved = torch.ones(event_shape, dtype=torch.bool, device=device)
        ratios = radii.new_zeros((*event_shape, 0))
    feasible = (
        finite_inputs
        & masses_valid
        & prefix_mask_valid
        & remnant_valid
        & mass_budget_valid
        & direction_valid
    )
    threshold = mass_budget_valid & (
        (mx - all_masses.sum(dim=-1)).abs() <= float(threshold_tolerance_GeV)
    )
    remnant_only = multiplicity == 0
    diagnostics = OrderedCMPhaseSpaceDiagnostics(
        feasible=feasible,
        exact_closure=exact_closure,
        prefix_mask_valid=prefix_mask_valid,
        finite_inputs=finite_inputs,
        masses_valid=masses_valid,
        remnant_valid=remnant_valid,
        mass_budget_valid=mass_budget_valid,
        direction_input_valid=direction_valid,
        rank_preserved=rank_preserved,
        threshold=threshold,
        remnant_only=remnant_only,
        excitation_forced=torch.ones_like(feasible),
        solver_converged=torch.ones_like(feasible),
        energy_residual_GeV=energy_residual,
        momentum_residual_GeV=momentum_residual,
        mass_shell_residual_GeV2=mass_shell_residual,
    )
    return OrderedCMPhaseSpaceResult(
        visible_p4_cm=all_p4[..., :K, :],
        remnant_p4_cm=all_p4[..., K, :],
        all_p4_cm=all_p4,
        all_mask=all_mask,
        visible_shape_radii=radii[..., :K],
        radial_ratios=ratios,
        unit_directions=unit[..., :K, :],
        remnant_shape_vector=p3[..., K, :],
        remnant_ground_mass_GeV=ground,
        remnant_excitation_GeV=torch.zeros_like(ground),
        remnant_mass_GeV=ground,
        remnant_atom_mask=torch.ones_like(ground, dtype=torch.bool),
        common_scale_GeV=torch.ones_like(mx),
        diagnostics=diagnostics,
    )


def construct_ordered_cm_phase_space(
    radial_ratio_logits: Tensor,
    directions: Tensor,
    visible_masses_GeV: Tensor,
    visible_mask: Tensor,
    M_X_GeV: Tensor,
    remnant_ground_mass_GeV: Tensor,
    remnant_excitation_coordinate: Tensor | None = None,
    *,
    remnant_atom_mask: Tensor | None = None,
    remnant_valid_mask: Tensor | None = None,
    remnant_present_mask: Tensor | None = None,
    remnant_excitation_mode: str = "learned_fraction",
    radial_parameterization: str = "descending_logit_ratio",
    radial_ratio_epsilon: float = 1.0e-7,
    direction_epsilon: float = 1.0e-10,
    threshold_tolerance_GeV: float = 1.0e-8,
    closure_absolute_tolerance_GeV: float = 2.0e-6,
    closure_relative_tolerance: float = 2.0e-6,
    solver_iterations: int = 80,
) -> OrderedCMPhaseSpaceResult:
    """Map ordered product-manifold coordinates to exact CM four-momenta.

    For ``K`` visible slots, the learned-excitation chart is
    ``R^(K-1) x (S2)^K x R_exc``. The ``ground_state_projection``
    policy removes the excitation coordinate for nonempty visible states and
    uses the configured ground-state remnant mass exactly.
    The first raw radius is fixed to one. In the production
    ``descending_logit_ratio`` chart subsequent radii are cumulative sigmoid
    ratios and therefore descending. The diagnostic
    ``unconstrained_log_ratio`` chart instead exponentiates signed adjacent
    log-ratios, allowing a historical lab-ranked sequence whose CM radii need
    not descend. The remnant raw vector is dependent,
    ``q_R = -sum_i q_i``. A single positive scale then enforces total energy
    while preserving every visible radial ratio. ``closure_mass_fraction``
    interprets the scalar coordinate as the closure-derived remnant invariant
    mass divided by its event-wise kinematic ceiling. This restores the one
    variable-mass degree of freedom without introducing a struck-nucleon input
    or imposing the nuclear ground mass as a kinematic lower bound.

    A valid physical ``A_R=0`` row selects the visible-only sibling chart.
    The final active visible CM vector becomes dependent,
    ``q_K = -sum_{i<K} q_i``; its direction and the adjacent ratio leading to
    it are therefore not learned coordinates.  The returned remnant slot is a
    masked zero placeholder, never a manufactured massless particle.  This
    gives ``(K-2) + 2(K-1) = 3K-4`` continuous degrees of freedom, matching
    exact visible-only ``K``-body phase space.

    A prefix ``visible_mask`` is part of the rank contract. Invalid rows are
    diagnosed and their returned four-momenta are zero, allowing a sampler to
    reject/resample without ever silently reassigning topology ranks.
    """

    direction = torch.as_tensor(directions)
    if direction.ndim < 2 or direction.shape[-1] != 3:
        raise ValueError("directions must have shape [..., K, 3]")
    if not direction.dtype.is_floating_point:
        raise ValueError("directions must be floating point")
    device = direction.device
    dtype = direction.dtype
    event_shape = direction.shape[:-2]
    K = int(direction.shape[-2])

    visible_mass = torch.as_tensor(visible_masses_GeV, device=device, dtype=dtype)
    mask = torch.as_tensor(visible_mask, device=device, dtype=torch.bool)
    expected_visible_shape = (*event_shape, K)
    if visible_mass.shape != expected_visible_shape or mask.shape != expected_visible_shape:
        raise ValueError("visible masses and mask must have shape [..., K]")
    ratios_logits = torch.as_tensor(radial_ratio_logits, device=device, dtype=dtype)
    radial_mode = str(radial_parameterization or "descending_logit_ratio").strip().lower()
    if radial_mode not in {"descending_logit_ratio", "unconstrained_log_ratio"}:
        raise ValueError(
            "radial_parameterization must be 'descending_logit_ratio' or "
            "'unconstrained_log_ratio'"
        )
    excitation_mode = str(
        remnant_excitation_mode or "learned_fraction"
    ).strip().lower()
    if excitation_mode not in {
        "learned_fraction",
        "ground_state_projection",
        "closure_mass_fraction",
    }:
        raise ValueError(
            "remnant_excitation_mode must be 'learned_fraction', "
            "'ground_state_projection', or 'closure_mass_fraction'"
        )
    expected_ratio_shape = (*event_shape, max(K - 1, 0))
    if ratios_logits.shape != expected_ratio_shape:
        raise ValueError(
            f"radial_ratio_logits must have shape {expected_ratio_shape}, got {tuple(ratios_logits.shape)}"
        )
    mx = _event_tensor(M_X_GeV, event_shape, device=device, dtype=dtype, name="M_X_GeV")
    ground_mass = _event_tensor(
        remnant_ground_mass_GeV,
        event_shape,
        device=device,
        dtype=dtype,
        name="remnant_ground_mass_GeV",
    )
    if remnant_excitation_coordinate is None:
        excitation_coordinate = torch.zeros(event_shape, dtype=dtype, device=device)
    else:
        excitation_coordinate = _event_tensor(
            remnant_excitation_coordinate,
            event_shape,
            device=device,
            dtype=dtype,
            name="remnant_excitation_coordinate",
        )
    if remnant_valid_mask is None:
        remnant_valid = torch.ones(event_shape, dtype=torch.bool, device=device)
    else:
        remnant_valid = _event_bool_tensor(
            remnant_valid_mask, event_shape, device=device, name="remnant_valid_mask"
        )
    if remnant_present_mask is None:
        # Historical callers model the dependent-remnant chart only.
        remnant_present = remnant_valid.clone()
    else:
        remnant_present = _event_bool_tensor(
            remnant_present_mask,
            event_shape,
            device=device,
            name="remnant_present_mask",
        )
        if not torch.compiler.is_compiling() and bool(
            (remnant_present & ~remnant_valid).any().item()
        ):
            raise ValueError("remnant_present_mask requires remnant_valid_mask")
    no_remnant = remnant_valid & ~remnant_present
    if remnant_atom_mask is None:
        remnant_atom = torch.zeros(event_shape, dtype=torch.bool, device=device)
    else:
        remnant_atom = _event_bool_tensor(
            remnant_atom_mask, event_shape, device=device, name="remnant_atom_mask"
        )
    if excitation_mode != "closure_mass_fraction" and remnant_atom_mask is not None:
        raise ValueError("remnant_atom_mask is supported only for closure_mass_fraction")

    multiplicity = mask.sum(dim=-1)
    slot_index = torch.arange(K, device=device)
    prefix_mask = slot_index < multiplicity.unsqueeze(-1)
    prefix_mask_valid = (mask == prefix_mask).all(dim=-1)
    coordinate_multiplicity = torch.where(
        no_remnant,
        (multiplicity - 1).clamp_min(0),
        multiplicity,
    )
    coordinate_mask = slot_index < coordinate_multiplicity.unsqueeze(-1)
    if K > 1:
        ratio_index = torch.arange(K - 1, device=device)
        ratio_active = ratio_index < (coordinate_multiplicity - 1).clamp_min(0).unsqueeze(-1)
    else:
        ratio_active = torch.zeros(expected_ratio_shape, dtype=torch.bool, device=device)

    finite_direction = torch.isfinite(direction).all(dim=-1)
    finite_mass = torch.isfinite(visible_mass)
    finite_ratios = torch.isfinite(ratios_logits)
    finite_inputs = (
        ((~coordinate_mask) | finite_direction).all(dim=-1)
        & ((~mask) | finite_mass).all(dim=-1)
        & ((~ratio_active) | finite_ratios).all(dim=-1)
        & torch.isfinite(mx)
        & torch.isfinite(ground_mass)
        & torch.isfinite(excitation_coordinate)
    )
    masses_valid = (
        ((~mask) | (visible_mass >= 0.0)).all(dim=-1) & (ground_mass >= 0.0) & (mx >= 0.0)
    )

    safe_direction = torch.nan_to_num(direction, nan=0.0, posinf=0.0, neginf=0.0)
    direction_norm = torch.linalg.vector_norm(safe_direction, dim=-1, keepdim=True)
    fallback = torch.zeros_like(safe_direction)
    fallback[..., 2] = 1.0
    unit_direction = torch.where(
        direction_norm > float(direction_epsilon),
        safe_direction / direction_norm.clamp_min(float(direction_epsilon)),
        fallback,
    )
    direction_input_valid = (
        (~coordinate_mask) | (direction_norm.squeeze(-1) > float(direction_epsilon))
    ).all(dim=-1)
    unit_direction = unit_direction.masked_fill(~coordinate_mask.unsqueeze(-1), 0.0)

    safe_ratio_logits = torch.nan_to_num(ratios_logits, nan=0.0, posinf=0.0, neginf=0.0)
    if radial_mode == "descending_logit_ratio":
        ratios = torch.sigmoid(safe_ratio_logits)
        ratios = ratios.clamp(float(radial_ratio_epsilon), 1.0 - float(radial_ratio_epsilon))
    else:
        # The common energy scale removes the global radius gauge, so clipping
        # only protects finite arithmetic and does not set a physical scale.
        log_limit = -torch.log(
            torch.as_tensor(float(radial_ratio_epsilon), device=device, dtype=dtype)
        )
        ratios = torch.exp(safe_ratio_logits.clamp(-log_limit, log_limit))
    ratios = ratios.masked_fill(~ratio_active, 1.0)
    if K == 0:
        radii = direction.new_zeros((*event_shape, 0))
    elif K == 1:
        radii = direction.new_ones((*event_shape, 1))
    else:
        radii = torch.cat(
            (
                torch.ones((*event_shape, 1), dtype=dtype, device=device),
                torch.cumprod(ratios, dim=-1),
            ),
            dim=-1,
        )
    radii = radii.masked_fill(~coordinate_mask, 0.0)
    independent_visible_shape = radii.unsqueeze(-1) * unit_direction
    dependent_visible_shape = -independent_visible_shape.sum(dim=-2)
    dependent_visible_index = (multiplicity - 1).clamp_min(0)
    slot_view = slot_index.reshape(*((1,) * len(event_shape)), K)
    dependent_visible_slot = (
        slot_view == dependent_visible_index.unsqueeze(-1)
    ) & no_remnant.unsqueeze(-1) & mask
    visible_shape = torch.where(
        dependent_visible_slot.unsqueeze(-1),
        dependent_visible_shape.unsqueeze(-2),
        independent_visible_shape,
    )
    remnant_shape = torch.where(
        remnant_present.unsqueeze(-1),
        -visible_shape.sum(dim=-2),
        torch.zeros_like(dependent_visible_shape),
    )

    safe_visible_mass = torch.nan_to_num(visible_mass, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(
        0.0
    )
    safe_visible_mass = safe_visible_mass.masked_fill(~mask, 0.0)
    safe_ground_mass = torch.nan_to_num(ground_mass, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    safe_mx = torch.nan_to_num(mx, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    mass_ceiling = safe_mx - safe_visible_mass.sum(dim=-1)
    ground_budget = mass_ceiling - safe_ground_mass
    mass_budget_valid = (
        mass_ceiling >= -float(threshold_tolerance_GeV)
        if excitation_mode == "closure_mass_fraction"
        else ground_budget >= -float(threshold_tolerance_GeV)
    )
    available = ground_budget.clamp_min(0.0)
    remnant_only = remnant_present & (multiplicity == 0)
    excitation_forced = remnant_only
    atom_selected = torch.zeros_like(remnant_only)
    if excitation_mode == "closure_mass_fraction":
        mass_fraction = torch.sigmoid(
            torch.nan_to_num(excitation_coordinate, nan=0.0, posinf=0.0, neginf=0.0)
        ).clamp(float(radial_ratio_epsilon), 1.0 - float(radial_ratio_epsilon))
        continuum_remnant_mass = mass_ceiling.clamp_min(0.0) * mass_fraction
        atom_eligible = safe_ground_mass <= (
            mass_ceiling + float(threshold_tolerance_GeV)
        )
        atom_selected = remnant_atom & atom_eligible & ~remnant_only & remnant_present
        generated_remnant_mass = torch.where(
            atom_selected,
            safe_ground_mass,
            continuum_remnant_mass,
        )
        remnant_mass = torch.where(remnant_only, safe_mx, generated_remnant_mass)
        remnant_mass = remnant_mass.masked_fill(no_remnant, 0.0)
        # Retain the historical result field for checkpoint/API compatibility.
        # In this mode it is a signed mass defect, not a nonnegative physical
        # excitation above the AME ground state.
        excitation = remnant_mass - safe_ground_mass
    else:
        if excitation_mode == "ground_state_projection":
            excitation_fraction = torch.zeros_like(available)
        else:
            excitation_fraction = torch.sigmoid(
                torch.nan_to_num(excitation_coordinate, nan=0.0, posinf=0.0, neginf=0.0)
            ).clamp(0.0, 1.0 - float(radial_ratio_epsilon))
        at_ground_threshold = (~remnant_only) & (
            available <= float(threshold_tolerance_GeV)
        )
        generated_excitation = available * excitation_fraction
        excitation = torch.where(
            remnant_only,
            available,
            torch.where(at_ground_threshold, torch.zeros_like(available), generated_excitation),
        )
        remnant_mass = safe_ground_mass + excitation
        remnant_mass = remnant_mass.masked_fill(no_remnant, 0.0)
        excitation = excitation.masked_fill(no_remnant, 0.0)

    all_masses = torch.cat((safe_visible_mass, remnant_mass.unsqueeze(-1)), dim=-1)
    # In the visible-only chart the final active visible vector is dependent,
    # so its magnitude is generally not the zeroed placeholder in ``radii``.
    # The common-energy solve must use the magnitude of the actual shape vector
    # for every visible slot.
    visible_shape_magnitudes = torch.linalg.vector_norm(visible_shape, dim=-1)
    remnant_shape_magnitude = torch.linalg.vector_norm(remnant_shape, dim=-1)
    all_shape_magnitudes = torch.cat(
        (visible_shape_magnitudes, remnant_shape_magnitude.unsqueeze(-1)), dim=-1
    )
    kinetic_budget = safe_mx - all_masses.sum(dim=-1)
    direction_valid_for_kinematics = (
        kinetic_budget <= float(threshold_tolerance_GeV)
    ) | direction_input_valid
    base_valid = (
        prefix_mask_valid
        & finite_inputs
        & masses_valid
        & remnant_valid
        & mass_budget_valid
        & direction_valid_for_kinematics
    )
    closure_tolerance = (
        float(closure_absolute_tolerance_GeV)
        + float(closure_relative_tolerance) * safe_mx.abs()
    )
    # A visible-only one-body state has no continuous momentum coordinate.
    # Stored float32 kinematics can put M_X a sub-microelectronvolt away from
    # the registered particle mass while remaining inside the declared exact
    # closure tolerance.  Snap only this coordinate-free solve to threshold;
    # the residual below is still evaluated against the original M_X and must
    # pass the same closure tolerance.
    one_body_visible_only = no_remnant & (multiplicity == 1)
    rest_mass_sum = all_masses.sum(dim=-1)
    one_body_threshold = one_body_visible_only & (
        (safe_mx - rest_mass_sum).abs() <= closure_tolerance
    )
    solver_mx = torch.where(one_body_threshold, rest_mass_sum, safe_mx)
    scale_solution = solve_common_energy_scale(
        all_masses,
        all_shape_magnitudes,
        solver_mx,
        validity_mask=base_valid,
        iterations=int(solver_iterations),
        absolute_tolerance_GeV=float(closure_absolute_tolerance_GeV),
        relative_tolerance=float(closure_relative_tolerance),
        threshold_tolerance_GeV=float(threshold_tolerance_GeV),
    )
    common_scale = scale_solution.scale
    visible_p3_raw = common_scale.unsqueeze(-1).unsqueeze(-1) * visible_shape
    # Recompute the dependent slot after scaling. This is numerically tighter
    # than separately multiplying q_R and makes the zero-sum contract explicit.
    remnant_p3_raw = -visible_p3_raw.sum(dim=-2)
    # A direct sqrt(m^2 + |p|^2) has an undefined 0/0 backward for padded
    # massless slots even though those energies are masked immediately after.
    # The vector norm has the same exact forward value and a defined zero
    # subgradient at the padded origin.
    visible_energy_raw = torch.linalg.vector_norm(
        torch.cat((safe_visible_mass.unsqueeze(-1), visible_p3_raw), dim=-1),
        dim=-1,
    ).masked_fill(~mask, 0.0)
    remnant_energy_raw = torch.linalg.vector_norm(
        torch.cat((remnant_mass.unsqueeze(-1), remnant_p3_raw), dim=-1),
        dim=-1,
    )
    energy_residual = visible_energy_raw.sum(dim=-1) + remnant_energy_raw - safe_mx
    momentum_residual = torch.linalg.vector_norm(
        visible_p3_raw.sum(dim=-2) + remnant_p3_raw, dim=-1
    )
    visible_shell = (
        visible_energy_raw.square()
        - torch.linalg.vector_norm(visible_p3_raw, dim=-1).square()
        - safe_visible_mass.square()
    ).masked_fill(~mask, 0.0)
    remnant_shell = (
        remnant_energy_raw.square()
        - torch.linalg.vector_norm(remnant_p3_raw, dim=-1).square()
        - remnant_mass.square()
    )
    if K == 0:
        visible_shell_residual = torch.zeros_like(remnant_shell)
    else:
        visible_shell_residual = visible_shell.abs().amax(dim=-1)
    mass_shell_residual = torch.maximum(visible_shell_residual, remnant_shell.abs())

    if K > 1:
        adjacent_active = mask[..., 1:]
        p_magnitude = torch.linalg.vector_norm(visible_p3_raw, dim=-1)
        rank_preserved = (
            (~adjacent_active)
            | (
                p_magnitude[..., :-1] + float(closure_absolute_tolerance_GeV)
                >= p_magnitude[..., 1:]
            )
        ).all(dim=-1) & prefix_mask_valid
    else:
        rank_preserved = prefix_mask_valid

    tolerance = closure_tolerance
    solver_converged = scale_solution.converged & (energy_residual.abs() <= tolerance)
    rank_contract_required = radial_mode == "descending_logit_ratio"
    rank_contract_valid = (
        rank_preserved if rank_contract_required else torch.ones_like(rank_preserved)
    )
    exact_closure = (
        scale_solution.feasible
        & solver_converged
        & rank_contract_valid
        & (momentum_residual <= float(closure_absolute_tolerance_GeV))
        & (
            mass_shell_residual
            <= float(closure_absolute_tolerance_GeV) ** 2
            + 16.0
            * torch.finfo(dtype).eps
            * torch.maximum(
                safe_mx.square(),
                torch.ones_like(safe_mx),
            )
        )
    )
    output_valid_f = exact_closure.to(dtype=dtype)
    visible_p3 = visible_p3_raw * output_valid_f.unsqueeze(-1).unsqueeze(-1)
    remnant_p3 = remnant_p3_raw * output_valid_f.unsqueeze(-1)
    visible_energy = visible_energy_raw * output_valid_f.unsqueeze(-1)
    remnant_energy = remnant_energy_raw * output_valid_f
    visible_p4 = torch.cat((visible_energy.unsqueeze(-1), visible_p3), dim=-1)
    remnant_p4 = torch.cat((remnant_energy.unsqueeze(-1), remnant_p3), dim=-1)
    all_p4 = torch.cat((visible_p4, remnant_p4.unsqueeze(-2)), dim=-2)
    all_mask = torch.cat(
        (
            mask & exact_closure.unsqueeze(-1),
            remnant_present.unsqueeze(-1) & exact_closure.unsqueeze(-1),
        ),
        dim=-1,
    )

    diagnostics = OrderedCMPhaseSpaceDiagnostics(
        feasible=scale_solution.feasible,
        exact_closure=exact_closure,
        prefix_mask_valid=prefix_mask_valid,
        finite_inputs=finite_inputs,
        masses_valid=masses_valid,
        remnant_valid=remnant_valid,
        mass_budget_valid=mass_budget_valid,
        direction_input_valid=direction_input_valid,
        rank_preserved=rank_preserved,
        threshold=scale_solution.threshold,
        remnant_only=remnant_only,
        excitation_forced=excitation_forced,
        solver_converged=solver_converged,
        energy_residual_GeV=energy_residual,
        momentum_residual_GeV=momentum_residual,
        mass_shell_residual_GeV2=mass_shell_residual,
    )
    return OrderedCMPhaseSpaceResult(
        visible_p4_cm=visible_p4,
        remnant_p4_cm=remnant_p4,
        all_p4_cm=all_p4,
        all_mask=all_mask,
        visible_shape_radii=visible_shape_magnitudes,
        radial_ratios=ratios,
        unit_directions=unit_direction,
        remnant_shape_vector=remnant_shape,
        remnant_ground_mass_GeV=safe_ground_mass,
        remnant_excitation_GeV=excitation,
        remnant_mass_GeV=remnant_mass,
        remnant_atom_mask=atom_selected,
        common_scale_GeV=common_scale,
        diagnostics=diagnostics,
    )


def _event_tensor(
    value: Tensor,
    shape: torch.Size | tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    try:
        return torch.broadcast_to(tensor, tuple(shape))
    except RuntimeError as exc:
        raise ValueError(f"{name} must broadcast to event shape {tuple(shape)}") from exc


def _event_bool_tensor(
    value: Tensor,
    shape: torch.Size | tuple[int, ...],
    *,
    device: torch.device,
    name: str,
) -> Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=torch.bool)
    try:
        return torch.broadcast_to(tensor, tuple(shape))
    except RuntimeError as exc:
        raise ValueError(f"{name} must broadcast to event shape {tuple(shape)}") from exc


def _optional_event_tensor(
    value: Tensor | None,
    shape: torch.Size | tuple[int, ...],
    reference: Tensor,
) -> Tensor:
    if value is None:
        return torch.zeros(tuple(shape), dtype=reference.dtype, device=reference.device)
    return _event_tensor(
        value,
        shape,
        device=reference.device,
        dtype=reference.dtype,
        name="continuation quantum number",
    )
