"""Canonical rotationless Lorentz boosts (NumPy & PyTorch) and implicit on-shell energy-scale solver."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch
    from torch import Tensor


@dataclass(frozen=True)
class LorentzBoostResultNumpy:
    """Rotationless NumPy Lorentz boost result and per-event frame diagnostics."""

    p4: np.ndarray
    frame_valid: np.ndarray
    frame_invariant_mass_GeV: np.ndarray
    frame_beta: np.ndarray


@dataclass(frozen=True)
class LorentzBoostResult:
    """Rotationless PyTorch Lorentz boost result and per-event frame diagnostics."""

    p4: "Tensor"
    frame_valid: "Tensor"
    frame_invariant_mass_GeV: "Tensor"
    frame_beta: "Tensor"


@dataclass(frozen=True)
class EnergyScaleSolution:
    """Solution of the one-dimensional on-shell energy constraint."""

    scale: "Tensor"
    energy_residual_GeV: "Tensor"
    feasible: "Tensor"
    threshold: "Tensor"
    converged: "Tensor"


def rotationless_lorentz_boost_numpy(
    p4: Any,
    frame_p4: Any,
    *,
    to_rest: bool,
    frame_valid_mask: Any | None = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResultNumpy:
    """Apply a stable canonical NumPy boost to or from ``frame_p4``'s rest frame."""
    value = np.asarray(p4, dtype=np.float64)
    frame = np.asarray(frame_p4, dtype=np.float64)
    if value.ndim < 1 or value.shape[-1] != 4:
        raise ValueError("p4 must have final dimension 4")
    if frame.ndim < 1 or frame.shape[-1] != 4:
        raise ValueError("frame_p4 must have final dimension 4")
    event_shape = frame.shape[:-1]
    if value.ndim < frame.ndim or value.shape[: len(event_shape)] != event_shape:
        raise ValueError("p4 leading event dimensions must match frame_p4")
    item_ndim = value.ndim - frame.ndim

    frame_energy = frame[..., 0]
    frame_momentum = frame[..., 1:]
    frame_p2 = np.square(frame_momentum).sum(axis=-1)
    frame_m2 = np.square(frame_energy) - frame_p2
    valid = np.isfinite(frame).all(axis=-1) & (frame_energy > 0.0) & (frame_m2 > float(timelike_tolerance_GeV2))
    if frame_valid_mask is not None:
        valid = valid & np.broadcast_to(np.asarray(frame_valid_mask, dtype=bool), event_shape)

    eps = float(np.finfo(np.float64).eps)
    safe_energy = np.where(valid, frame_energy, 1.0)
    safe_momentum = np.where(valid[..., None], frame_momentum, 0.0)
    beta = safe_momentum / safe_energy[..., None]
    beta2 = np.clip(np.square(beta).sum(axis=-1), 0.0, 1.0 - eps)
    gamma = 1.0 / np.sqrt(np.maximum(1.0 - beta2, eps))
    boost_coeff = np.square(gamma) / (gamma + 1.0)

    expand_scalar = (*event_shape, *((1,) * item_ndim))
    expand_vec = (*expand_scalar, 3)
    beta_exp = beta.reshape(expand_vec)
    gamma_exp = gamma.reshape(expand_scalar)
    coeff_exp = boost_coeff.reshape(expand_scalar)

    energy = value[..., 0]
    momentum = value[..., 1:]
    beta_dot_p = (beta_exp * momentum).sum(axis=-1)
    sign = -1.0 if bool(to_rest) else 1.0
    boosted_energy = gamma_exp * (energy + sign * beta_dot_p)
    boosted_momentum = momentum + (coeff_exp * beta_dot_p + sign * gamma_exp * energy)[..., None] * beta_exp
    boosted = np.concatenate((boosted_energy[..., None], boosted_momentum), axis=-1)
    valid_exp = valid.reshape(expand_scalar)
    boosted = np.where(valid_exp[..., None], boosted, 0.0)
    return LorentzBoostResultNumpy(
        p4=boosted,
        frame_valid=valid,
        frame_invariant_mass_GeV=np.where(valid, np.sqrt(np.maximum(frame_m2, 0.0)), 0.0),
        frame_beta=np.where(valid[..., None], beta, 0.0),
    )


def boost_to_rest_frame_numpy(
    p4: Any,
    frame_p4: Any,
    *,
    frame_valid_mask: Any | None = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResultNumpy:
    return rotationless_lorentz_boost_numpy(
        p4,
        frame_p4,
        to_rest=True,
        frame_valid_mask=frame_valid_mask,
        timelike_tolerance_GeV2=timelike_tolerance_GeV2,
    )


def boost_from_rest_frame_numpy(
    p4_cm: Any,
    frame_p4: Any,
    *,
    frame_valid_mask: Any | None = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResultNumpy:
    return rotationless_lorentz_boost_numpy(
        p4_cm,
        frame_p4,
        to_rest=False,
        frame_valid_mask=frame_valid_mask,
        timelike_tolerance_GeV2=timelike_tolerance_GeV2,
    )


def _event_tensor(
    value: Any,
    event_shape: tuple[int, ...],
    *,
    device: "torch.device",
    dtype: "torch.dtype",
    name: str,
) -> "Tensor":
    import torch

    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    try:
        return tensor.expand(event_shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} with shape {tuple(tensor.shape)} cannot broadcast to {event_shape}") from exc


def _event_bool_tensor(
    value: Any,
    event_shape: tuple[int, ...],
    *,
    device: "torch.device",
    name: str,
) -> "Tensor":
    import torch

    tensor = torch.as_tensor(value, device=device, dtype=torch.bool)
    try:
        return tensor.expand(event_shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} with shape {tuple(tensor.shape)} cannot broadcast to {event_shape}") from exc


def rotationless_lorentz_boost(
    p4: "Tensor",
    frame_p4: "Tensor",
    *,
    to_rest: bool,
    frame_valid_mask: "Tensor | None" = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResult:
    """Apply a stable canonical PyTorch boost to or from ``frame_p4``'s rest frame."""
    import torch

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
    p4: "Tensor",
    frame_p4: "Tensor",
    *,
    frame_valid_mask: "Tensor | None" = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResult:
    """Rotationless PyTorch boost from lab coordinates into ``frame_p4``'s rest frame."""
    return rotationless_lorentz_boost(
        p4,
        frame_p4,
        to_rest=True,
        frame_valid_mask=frame_valid_mask,
        timelike_tolerance_GeV2=timelike_tolerance_GeV2,
    )


def boost_from_rest_frame(
    p4_cm: "Tensor",
    frame_p4: "Tensor",
    *,
    frame_valid_mask: "Tensor | None" = None,
    timelike_tolerance_GeV2: float = 1.0e-12,
) -> LorentzBoostResult:
    """Inverse rotationless PyTorch boost from the rest frame back to the lab."""
    return rotationless_lorentz_boost(
        p4_cm,
        frame_p4,
        to_rest=False,
        frame_valid_mask=frame_valid_mask,
        timelike_tolerance_GeV2=timelike_tolerance_GeV2,
    )


def _get_implicit_energy_scale_fn():
    import torch

    class _ImplicitCommonEnergyScale(torch.autograd.Function):
        """Robust bisection forward with exact implicit-function backward."""

        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            masses: "Tensor",
            shape_magnitudes: "Tensor",
            M_X: "Tensor",
            solve_mask: "Tensor",
            iterations: int,
        ) -> "Tensor":
            work_dtype = torch.float64
            masses_work = masses.to(dtype=work_dtype)
            shapes_work = shape_magnitudes.to(dtype=work_dtype)
            mx_work = M_X.to(dtype=work_dtype)
            active = solve_mask.bool()
            shape_sum = shapes_work.sum(dim=-1)
            lower = torch.zeros_like(mx_work)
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
        def backward(ctx, grad_output: "Tensor"):  # type: ignore[override]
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

    return _ImplicitCommonEnergyScale


def solve_common_energy_scale(
    masses_GeV: "Tensor",
    shape_magnitudes: "Tensor",
    M_X_GeV: "Tensor",
    *,
    validity_mask: "Tensor | None" = None,
    iterations: int = 80,
    absolute_tolerance_GeV: float = 2.0e-6,
    relative_tolerance: float = 2.0e-6,
    threshold_tolerance_GeV: float = 1.0e-8,
    shape_epsilon: float = 1.0e-12,
) -> EnergyScaleSolution:
    """Solve ``sum_i sqrt(m_i^2 + lambda^2 |q_i|^2) = M_X`` with implicit autograd."""
    import torch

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
    solver = _get_implicit_energy_scale_fn()
    scale = solver.apply(safe_masses, safe_shapes, safe_mx, solve_mask, int(iterations))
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


__all__ = [
    "EnergyScaleSolution",
    "LorentzBoostResult",
    "LorentzBoostResultNumpy",
    "boost_from_rest_frame",
    "boost_from_rest_frame_numpy",
    "boost_to_rest_frame",
    "boost_to_rest_frame_numpy",
    "rotationless_lorentz_boost",
    "rotationless_lorentz_boost_numpy",
    "solve_common_energy_scale",
]
