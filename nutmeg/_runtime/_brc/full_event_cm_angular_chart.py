"""Isolated lepton chart experiment; the physical ODE remains on S2.

No polar cutoff or observable-dependent scale is introduced. True active poles
are rejected, while longitudinal rounding alone does not erase transverse data.
"""
from __future__ import annotations

import torch
from torch import Tensor

CHARTS = {"native", "logpolar_input", "logpolar_v1", "mercator_lepton", "mercator_all", "mercator_all_trans",
          "peel_trans", "peel_abs_trans", "brc_trans"}
MERCATOR_CHARTS = {"mercator_lepton", "mercator_all", "mercator_all_trans", "peel_trans", "peel_abs_trans", "brc_trans"}
# Test 18: transverse-vector azimuth output charts; peel_trans replaces the ordered radial chain and CM
# directions by sequential two-body peeling (recoil masses + split angles, full_event_cm_peel.py).
TRANSVERSE_CHARTS = {"mercator_all_trans", "peel_trans", "peel_abs_trans", "brc_trans"}
GENERIC_CHARTS = {"peel_trans", "peel_abs_trans", "brc_trans"}  # Test 23: brc_trans (generic)  # no PDG scope; the control keeps its V10 contract
# Test 18b: peel_abs_trans keeps the control's absolute CM directions and replaces only the magnitudes
# (chained recoil masses, full_event_cm_peel_abs.py).


def validate_selected_directions(direction: Tensor, selected: Tensor) -> None:
    if selected.dtype != torch.bool or selected.shape != direction.shape[:-1]:
        raise ValueError("invalid lepton chart mask")
    # Called outside CUDA graph capture; the offloaded runtime also validates
    # every evolving CPU state before graph replay, not merely the warmup state.
    valid = torch.isfinite(direction).all(-1)
    transverse = torch.hypot(direction[..., 0], direction[..., 1])
    valid &= transverse > 0
    if not bool((~selected | valid).all()):
        raise ValueError("lepton angular chart encountered a nonfinite direction or exact active pole")


def chart_geometry(direction: Tensor):
    """Return (z, cosphi, sinphi), sin(theta), and physical tangent basis.

    Inactive directions must be replaced by an equatorial placeholder first.
    hypot and log(rho)-log(norm+abs(nz)) retain FP32 transverse resolution when
    nz rounds to +1 or -1. No subtraction of nearly equal longitudinal values.
    """
    transverse = torch.hypot(direction[..., 0], direction[..., 1])
    radius = torch.hypot(transverse, direction[..., 2])
    sine = transverse / radius
    cosine = direction[..., 2] / radius
    cphi, sphi = direction[..., 0] / transverse, direction[..., 1] / transverse
    loghalf = torch.log(transverse) - torch.log(radius + direction[..., 2].abs())
    z = torch.where(direction[..., 2] >= 0, 2 * loghalf, -2 * loghalf)
    features = torch.stack((z, cphi, sphi), -1)
    e_theta = torch.stack((cosine*cphi, cosine*sphi, -sine), -1)
    e_phi = torch.stack((-sphi, cphi, torch.zeros_like(cphi)), -1)
    return features, sine, e_theta, e_phi


def chart_inverse(features: Tensor) -> Tensor:
    z = features[..., 0]
    phase = features[..., 1:]
    phase = phase / torch.linalg.vector_norm(phase, dim=-1, keepdim=True)
    sine = torch.cosh(z / 2).reciprocal()
    cosine = -torch.tanh(z / 2)
    return torch.cat((sine[..., None] * phase, cosine[..., None]), -1)


def chart_to_physical(direction: Tensor, velocity: Tensor) -> Tensor:
    features, sine, e_theta, e_phi = chart_geometry(direction)
    angular = features[..., 1] * velocity[..., 2] - features[..., 2] * velocity[..., 1]
    return (0.5*sine*velocity[..., 0])[..., None]*e_theta + (sine*angular)[..., None]*e_phi


def physical_to_chart(direction: Tensor, velocity: Tensor) -> Tensor:
    features, sine, e_theta, e_phi = chart_geometry(direction)
    theta = (velocity*e_theta).sum(-1)
    phi = (velocity*e_phi).sum(-1)/sine
    return torch.stack((2*theta/sine, -features[..., 2]*phi, features[..., 1]*phi), -1)


def sanitize_unselected(direction: Tensor, selected: Tensor) -> Tensor:
    equator = torch.zeros_like(direction)
    equator[..., 0] = 1
    return torch.where(selected[..., None], direction, equator)


# ---------------------------------------------------------------------------
# Mercator chart (2026-10-23 test 3).  u = log tan(theta/2), phi in R.
# The sphere metric is sin^2(theta) (du^2 + dphi^2): conformal, with both beam
# poles at u = -inf / +inf, so a density zero or crater at a pole is a tail of
# the chart, never an interior point of the base support.  The base is the SAME
# uniform-S2 draw mapped through this chart (u0 is logistic with scale 1/2), the
# path is linear in u and the shortest arc in phi.  No clipping: exact active
# poles are unsupported and fail closed.
# ---------------------------------------------------------------------------

def mercator_from_direction(direction: Tensor):
    """Return (u, phi); FP-stable when nz rounds to +-1 (uses transverse norm)."""
    transverse = torch.hypot(direction[..., 0], direction[..., 1])
    radius = torch.hypot(transverse, direction[..., 2])
    loghalf = torch.log(transverse) - torch.log(radius + direction[..., 2].abs())
    u = torch.where(direction[..., 2] >= 0, loghalf, -loghalf)
    return u, torch.atan2(direction[..., 1], direction[..., 0])


def direction_from_mercator(u: Tensor, phi: Tensor) -> Tensor:
    sine = torch.cosh(u).reciprocal()
    return torch.stack((sine * torch.cos(phi), sine * torch.sin(phi), -torch.tanh(u)), -1)


def mercator_pushforward(u: Tensor, phi: Tensor, du: Tensor, dphi: Tensor) -> Tensor:
    """Ambient tangent velocity of (du, dphi) at (u, phi): sin(theta)(du e_theta + dphi e_phi)."""
    sine = torch.cosh(u).reciprocal()
    cosine = -torch.tanh(u)
    c, s = torch.cos(phi), torch.sin(phi)
    e_theta = torch.stack((cosine * c, cosine * s, -sine), -1)
    e_phi = torch.stack((-s, c, torch.zeros_like(c)), -1)
    return sine[..., None] * (du[..., None] * e_theta + dphi[..., None] * e_phi)


def wrap_angle(angle: Tensor) -> Tensor:
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


def mercator_features(u: Tensor, phi: Tensor) -> Tensor:
    """Network inputs (2u, cos phi, sin phi) == the logpolar_input features (z, cos, sin)."""
    return torch.stack((2 * u, torch.cos(phi), torch.sin(phi)), -1)
