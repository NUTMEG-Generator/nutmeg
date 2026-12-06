"""State-only pullback metric for the signed leptonic Q2 flow velocity."""
from __future__ import annotations

import torch

from nutmeg.data import full_event_cm_phase_space as geometry


KEYS = ("radial", "direction", "mass_coordinate")
MASKS = dict(radial="radial_mask", direction="direction_mask", mass_coordinate="mass_mask")
# Same stationary-nucleon reconstruction as physics_validation.py.
NUCLEON_MASS_GEV = 0.9382720813


def q2_velocity_geometry(outputs, batch, scale_GeV2):
    jacobians, data = leptonic_velocity_geometry(outputs, batch, {"Q2": scale_GeV2})
    return jacobians["Q2"], data


def leptonic_velocity_geometry(outputs, batch, scales):
    """Differentiate only the current physical state, never the target endpoint.

    The returned covector is detached: geometry, initial p4, identities and mass
    modes are conditioning, not trainable quantities. The model receives no new
    inputs. enable_grad also supports the public trainer's no_grad validation.
    """
    target = outputs["target"]
    with torch.enable_grad():
        state = {k: outputs["state"][k].detach().double().requires_grad_(True) for k in KEYS}
        decoded = geometry.decode(
            state["radial"], state["direction"], state["mass_coordinate"],
            target["fixed_mass"].detach(), target["mass_lower"].detach(),
            target["variable"], target["slot_mask"], target["P"].detach(), target["basis"].detach(),
        )
        if not bool(decoded["valid"].all()):
            raise ValueError("invalid Q2 velocity bridge state; no row filtering")
        rows = torch.arange(len(state["direction"]), device=state["direction"].device)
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
        w2 = NUCLEON_MASS_GEV**2 + 2 * NUCLEON_MASS_GEV * transfer[:, 0] - q2
        observables = {"Q2": q2, "W2": w2}
        jacobians = {}
        for i, (name, scale) in enumerate(scales.items()):
            score = torch.asinh(observables[name] / scale)
            if not bool(torch.isfinite(score).all()):
                raise ValueError(f"nonfinite {name} velocity observable")
            gradients = torch.autograd.grad(
                score.masked_fill(~eligible, 0).sum(), tuple(state.values()),
                retain_graph=i + 1 < len(scales),
            )
            jacobian = {}
            for key, grad in zip(KEYS, gradients):
                mask = target[MASKS[key]]
                if key == "direction":
                    mask = mask[..., None]
                # Inspect before masking: never conceal undefined derivatives.
                if not bool(torch.isfinite(grad).all()):
                    bad = (~torch.isfinite(grad)).flatten(1).any(1).nonzero().flatten().tolist()
                    raise ValueError(f"nonfinite {name} velocity Jacobian {key}, batch rows {bad[:16]}")
                jacobian[key] = grad.detach().masked_fill(~mask, 0)
            jacobians[name] = jacobian
    return jacobians, dict(eligible=eligible, current_Q2=q2.detach(),
                         current_W2=w2.detach(), selected_index=index,
                         current_p4=decoded["p4"].detach())


def contract_velocity(jacobian, velocity):
    """Sum every independent coordinate contribution BEFORE squaring."""
    return sum((jacobian[k] * velocity[k].double()).flatten(1).sum(1) for k in KEYS)


def native_metric_leverage(jacobian, target, coefficients, direction_scale=None):
    """Return J D^-1 J^T for the native masked continuous event loss.

    Native radial/mass risks average over their active scalar coordinates;
    direction risk averages squared 3-vector norms over 2*N active intrinsic
    dimensions. Configured component coefficients belong to D as well. The
    decoder normalizes directions, so its angular covector is tangent already.
    This denominator depends only on the current state and conditioning.
    """
    leverage = 0
    for key, component, dimension in (
        ("radial", "radial", 1), ("direction", "direction", 2),
        ("mass_coordinate", "mass", 1),
    ):
        count = target[MASKS[key]].sum(1).clamp_min(1).to(jacobian[key])
        squared = jacobian[key].square()
        if key == "direction":
            squared = squared.sum(-1)
            if direction_scale is not None:
                # Mercator slots are trained with metric scale * |ambient error|^2 / 2.
                squared = squared / direction_scale.to(squared)
        leverage = leverage + squared.flatten(1).sum(1) * (
            dimension * count / float(coefficients.get(component, 1.0))
        )
    if not bool(torch.isfinite(leverage).all()):
        raise ValueError("nonfinite Q2 native-metric leverage")
    return leverage.detach()


def leptonic_q2_velocity(outputs, batch, scale_GeV2, *, normalization="raw",
                         coefficients=None, epsilon=1e-12, mercator_weight=None):
    jacobian, data = q2_velocity_geometry(outputs, batch, scale_GeV2)
    return velocity_risk(outputs, jacobian, data, normalization=normalization,
                         coefficients=coefficients, epsilon=epsilon, mercator_weight=mercator_weight)


def mercator_direction_scale(outputs, weight):
    """Per-slot trained metric relative to native: w / sin^2(theta) on Mercator slots, else 1."""
    if "mercator_mask" not in outputs:
        return None
    if weight is None:
        raise ValueError("Mercator chart requires its loss weight in the velocity metric")
    sine2 = torch.cosh(outputs["state"]["mercator_u"].detach().double()).reciprocal().square()
    return torch.where(outputs["mercator_mask"], float(weight) / sine2, torch.ones_like(sine2))


def velocity_risk(outputs, jacobian, data, *, normalization="native_metric",
                  coefficients=None, epsilon=1e-12, mercator_weight=None):
    prediction = contract_velocity(jacobian, outputs["prediction"])
    target = contract_velocity(jacobian, {k: outputs["velocity_target"][k].detach() for k in KEYS})
    error = (prediction - target).square().masked_fill(~data["eligible"], 0)
    if not bool(torch.isfinite(error).all()):
        raise ValueError("nonfinite Q2 velocity loss")
    diagnostics = dict(data, predicted_velocity=prediction, target_velocity=target, jacobian=jacobian)
    if normalization == "native_metric":
        leverage = native_metric_leverage(jacobian, outputs["target"], coefficients or {},
                                          mercator_direction_scale(outputs, mercator_weight))
        diagnostics.update(raw_error=error.detach(), metric_leverage=leverage,
                           relative_increment=leverage / (leverage + epsilon))
        error = error / (leverage + epsilon)
        if not bool(torch.isfinite(error).all()):
            raise ValueError("nonfinite normalized Q2 velocity loss")
    elif normalization != "raw":
        raise ValueError("unknown Q2 velocity normalization")
    return error, diagnostics
