"""Kinematic primitives for mockexp delegated to :mod:`nutmeg.physics.kinematics`."""
from __future__ import annotations

import numpy as np

from nutmeg.physics.constants import DEFAULT_NUCLEON_MASS_GEV
from nutmeg.physics.kinematics import (
    compute_tki,
    cos_theta,
    invariant_mass,
    kinetic_energy,
    omega,
    p_mag,
    pt,
    q3,
    q_vector,
    theta,
)
from nutmeg.physics.kinematics import (
    q2_leptonic as _q2_leptonic,
)
from nutmeg.physics.kinematics import (
    w_leptonic as _w_leptonic,
)
from nutmeg.physics.kinematics import (
    x_bjorken as _x_bjorken,
)


def q2_leptonic(initial_lepton_p4, final_lepton_p4) -> np.ndarray:
    return _q2_leptonic(initial_lepton_p4, final_lepton_p4, clamp_nonnegative=True)


def w_leptonic(
    initial_lepton_p4,
    final_lepton_p4,
    target_mass=None,
    nucleon_mass: float = DEFAULT_NUCLEON_MASS_GEV,
) -> np.ndarray:
    mass = float(nucleon_mass if target_mass is None else target_mass)
    return _w_leptonic(
        initial_lepton_p4,
        final_lepton_p4,
        nucleon_mass=mass,
        clamp_q2_nonnegative=True,
    )


def x_bjorken(q2, omega_value, nucleon_mass: float = DEFAULT_NUCLEON_MASS_GEV) -> np.ndarray:
    return _x_bjorken(q2, omega_value, nucleon_mass=nucleon_mass)


def transverse_vector(p4_or_p3) -> np.ndarray:
    arr = np.asarray(p4_or_p3, dtype=np.float64)
    if arr.shape[-1] == 4:
        return arr[..., 1:3]
    return arr[..., 0:2]


def delta_pt(lepton_p4, proton_p4) -> np.ndarray:
    return compute_tki(lepton_p4, proton_p4, units="rad", min_transverse_norm=0.0)["delta_pt"]


def delta_phi_t(lepton_p4, proton_p4) -> np.ndarray:
    return compute_tki(lepton_p4, proton_p4, units="rad", min_transverse_norm=0.0)["delta_phi_t"]


def delta_alpha_t(lepton_p4, proton_p4) -> np.ndarray:
    return compute_tki(lepton_p4, proton_p4, units="rad", min_transverse_norm=0.0)["delta_alpha_t"]


def pn_proxy_tki(lepton_p4, proton_p4, initial_energy=None, binding_energy=0.0) -> np.ndarray:
    del initial_energy, binding_energy
    return delta_pt(lepton_p4, proton_p4)


__all__ = [
    "cos_theta",
    "delta_alpha_t",
    "delta_phi_t",
    "delta_pt",
    "invariant_mass",
    "kinetic_energy",
    "omega",
    "p_mag",
    "pn_proxy_tki",
    "pt",
    "q2_leptonic",
    "q3",
    "q_vector",
    "theta",
    "transverse_vector",
    "w_leptonic",
    "x_bjorken",
]
