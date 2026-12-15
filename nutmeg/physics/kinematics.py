"""Unified vectorized 4-vector, leptonic, and TKI/STV kinematic calculations."""
from __future__ import annotations

from typing import Any, Literal

import numpy as np

from .constants import DEFAULT_NUCLEON_MASS_GEV


def _as_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def safe_divide(num: Any, den: Any) -> np.ndarray:
    num_a = _as_array(num)
    den_a = _as_array(den)
    out = np.full(np.broadcast_shapes(num_a.shape, den_a.shape), np.nan, dtype=np.float64)
    np.divide(num_a, den_a, out=out, where=den_a != 0.0)
    return out


def p_mag(px: Any, py: Any = None, pz: Any = None) -> np.ndarray:
    if py is None and pz is None:
        vec = _as_array(px)
        return np.sqrt(np.sum(np.square(vec), axis=-1))
    return np.sqrt(np.square(_as_array(px)) + np.square(_as_array(py)) + np.square(_as_array(pz)))


def pt(px: Any, py: Any = None) -> np.ndarray:
    if py is None:
        vec = _as_array(px)
        return np.sqrt(np.sum(np.square(vec[..., :2]), axis=-1))
    return np.sqrt(np.square(_as_array(px)) + np.square(_as_array(py)))


def invariant_mass(p4: Any) -> np.ndarray:
    arr = _as_array(p4)
    energy = arr[..., 0]
    mom2 = np.sum(np.square(arr[..., 1:4]), axis=-1)
    m2 = np.maximum(np.square(energy) - mom2, 0.0)
    return np.sqrt(m2)


def cos_theta(px: Any, py: Any = None, pz: Any = None, axis: Any = (0.0, 0.0, 1.0)) -> np.ndarray:
    if py is None and pz is None:
        vec = _as_array(px)
    else:
        vec = np.stack((_as_array(px), _as_array(py), _as_array(pz)), axis=-1)
    axis_array = _as_array(axis)
    if axis_array.ndim == 1:
        axis_norm = float(np.linalg.norm(axis_array))
        if axis_norm <= 0.0:
            raise ValueError("beam axis must be nonzero")
        unit_axis = axis_array / axis_norm
        denom = np.linalg.norm(vec, axis=-1)
        out = np.full(denom.shape, np.nan, dtype=np.float64)
        valid = denom > 0.0
        out[valid] = np.sum(vec[valid] * unit_axis, axis=-1) / denom[valid]
        return np.clip(out, -1.0, 1.0)
    p = p_mag(vec)
    a = p_mag(axis_array)
    dot = np.sum(vec * axis_array, axis=-1)
    return np.clip(safe_divide(dot, p * a), -1.0, 1.0)


def theta(px: Any, py: Any = None, pz: Any = None, axis: Any = (0.0, 0.0, 1.0)) -> np.ndarray:
    return np.arccos(cos_theta(px, py, pz, axis=axis))


def angle_deg(vec: Any, axis: Any = (0.0, 0.0, 1.0)) -> np.ndarray:
    return np.degrees(theta(vec, axis=axis))


def opening_angle_rad(a: Any, b: Any) -> np.ndarray:
    a_arr = _as_array(a)
    b_arr = _as_array(b)
    cos_val = np.clip(safe_divide(np.sum(a_arr * b_arr, axis=-1), p_mag(a_arr) * p_mag(b_arr)), -1.0, 1.0)
    return np.arccos(cos_val)


def opening_angle_deg(a: Any, b: Any) -> np.ndarray:
    return np.degrees(opening_angle_rad(a, b))


def phi_deg(vec: Any) -> np.ndarray:
    arr = _as_array(vec)
    return np.degrees(np.arctan2(arr[..., 1], arr[..., 0]))


def kinetic_energy(energy: Any, mass: Any) -> np.ndarray:
    return _as_array(energy) - _as_array(mass)


def transverse_vector(p4_or_p3: Any) -> np.ndarray:
    arr = _as_array(p4_or_p3)
    if arr.shape[-1] == 4:
        return arr[..., 1:3]
    return arr[..., 0:2]


def transverse_to_axis(vec: Any, axis: Any) -> np.ndarray:
    vec_arr = _as_array(vec)
    axis_arr = _as_array(axis)
    if axis_arr.ndim == 1:
        axis_norm = float(np.linalg.norm(axis_arr))
        if axis_norm <= 0.0:
            return np.zeros_like(vec_arr)
        unit = axis_arr / axis_norm
        longitudinal = np.sum(vec_arr * unit, axis=-1, keepdims=True) * unit
        return vec_arr - longitudinal
    axis_norm = p_mag(axis_arr)
    unit = safe_divide(axis_arr, axis_norm[..., None])
    unit[~np.isfinite(unit)] = 0.0
    longitudinal = np.sum(vec_arr * unit, axis=-1, keepdims=True) * unit
    return vec_arr - longitudinal


def q_vector(initial_lepton_p4: Any, final_lepton_p4: Any) -> np.ndarray:
    return _as_array(initial_lepton_p4) - _as_array(final_lepton_p4)


def omega(initial_lepton_p4: Any, final_lepton_p4: Any) -> np.ndarray:
    return q_vector(initial_lepton_p4, final_lepton_p4)[..., 0]


def q3(initial_lepton_p4: Any, final_lepton_p4: Any) -> np.ndarray:
    return p_mag(q_vector(initial_lepton_p4, final_lepton_p4)[..., 1:4])


def q2_leptonic(
    initial_lepton_p4: Any,
    final_lepton_p4: Any,
    *,
    clamp_nonnegative: bool = True,
) -> np.ndarray:
    q = q_vector(initial_lepton_p4, final_lepton_p4)
    q0 = q[..., 0]
    q_vec = q[..., 1:4]
    raw_q2 = np.sum(np.square(q_vec), axis=-1) - np.square(q0)
    if clamp_nonnegative:
        return np.maximum(raw_q2, 0.0)
    return raw_q2


def w_leptonic(
    initial_lepton_p4: Any,
    final_lepton_p4: Any,
    target_mass: float | None = None,
    nucleon_mass: float = DEFAULT_NUCLEON_MASS_GEV,
    *,
    clamp_q2: bool = True,
) -> np.ndarray:
    mass = float(nucleon_mass if target_mass is None else target_mass)
    om = omega(initial_lepton_p4, final_lepton_p4)
    q2 = q2_leptonic(initial_lepton_p4, final_lepton_p4, clamp_nonnegative=clamp_q2)
    w2 = np.square(mass) + 2.0 * mass * om - q2
    out = np.full(np.asarray(w2).shape, np.nan, dtype=np.float64)
    valid = w2 >= 0.0
    out[valid] = np.sqrt(w2[valid])
    return out


def x_bjorken(
    q2: Any,
    omega_value: Any,
    nucleon_mass: float = DEFAULT_NUCLEON_MASS_GEV,
    *,
    require_positive_omega: bool = True,
) -> np.ndarray:
    q2_arr = _as_array(q2)
    om = _as_array(omega_value)
    denom = 2.0 * float(nucleon_mass) * om
    if not require_positive_omega:
        return safe_divide(q2_arr, denom)
    out = np.full(np.broadcast_shapes(q2_arr.shape, om.shape), np.nan, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = q2_arr[valid] / denom[valid]
    return out


def inelasticity_y(omega_value: Any, beam_energy: Any, *, min_beam_energy: float = 0.0) -> np.ndarray:
    om = _as_array(omega_value)
    e_beam = _as_array(beam_energy)
    if min_beam_energy <= 0.0:
        return safe_divide(om, e_beam)
    out = np.full(np.broadcast_shapes(om.shape, e_beam.shape), np.nan, dtype=np.float64)
    valid = e_beam > float(min_beam_energy)
    out[valid] = om[valid] / e_beam[valid]
    return out


def compute_tki(
    lepton_p4_or_p3: Any,
    proton_p4_or_p3: Any,
    *,
    beam_axis: Any | None = None,
    units: Literal["rad", "deg"] = "deg",
    min_transverse_norm: float = 1.0e-12,
    valid_mask: Any | None = None,
) -> dict[str, np.ndarray]:
    """Unified Transverse Kinematic Imbalance (TKI / STV) calculator.

    When ``beam_axis`` is ``None``, transverse components use the lab ``(px, py)``
    plane (beam along ``+z``). Otherwise 3-momenta are projected orthogonal to
    ``beam_axis`` per event.
    """
    lep = _as_array(lepton_p4_or_p3)
    prot = _as_array(proton_p4_or_p3)
    lep_p3 = lep[..., 1:4] if lep.shape[-1] == 4 else lep
    prot_p3 = prot[..., 1:4] if prot.shape[-1] == 4 else prot

    if beam_axis is None:
        lep_t = lep_p3[..., :2]
        prot_t = prot_p3[..., :2]
        lep_norm = pt(lep_t)
        prot_norm = pt(prot_t)
        dpt_vec = lep_t + prot_t
        dpt_norm = pt(dpt_vec)
    else:
        lep_t = transverse_to_axis(lep_p3, beam_axis)
        prot_t = transverse_to_axis(prot_p3, beam_axis)
        lep_norm = p_mag(lep_t)
        prot_norm = p_mag(prot_t)
        dpt_vec = lep_t + prot_t
        dpt_norm = p_mag(dpt_vec)

    floor = float(min_transverse_norm)
    base_valid = np.isfinite(dpt_norm)
    if valid_mask is not None:
        base_valid = base_valid & np.asarray(valid_mask, dtype=bool)

    dpt = np.where(base_valid, dpt_norm, np.nan)

    phi_valid = base_valid & (lep_norm > floor) & (prot_norm > floor)
    dphi = np.full(dpt_norm.shape, np.nan, dtype=np.float64)
    if np.any(phi_valid):
        num_phi = -np.sum(lep_t[phi_valid] * prot_t[phi_valid], axis=-1)
        den_phi = lep_norm[phi_valid] * prot_norm[phi_valid]
        ang_phi = np.arccos(np.clip(num_phi / den_phi, -1.0, 1.0))
        dphi[phi_valid] = np.degrees(ang_phi) if units == "deg" else ang_phi

    alpha_valid = base_valid & (lep_norm > floor) & (dpt_norm > floor)
    dalpha = np.full(dpt_norm.shape, np.nan, dtype=np.float64)
    if np.any(alpha_valid):
        num_a = -np.sum(lep_t[alpha_valid] * dpt_vec[alpha_valid], axis=-1)
        den_a = lep_norm[alpha_valid] * dpt_norm[alpha_valid]
        ang_a = np.arccos(np.clip(num_a / den_a, -1.0, 1.0))
        dalpha[alpha_valid] = np.degrees(ang_a) if units == "deg" else ang_a

    return {
        "delta_pT": dpt,
        "delta_phi_T": dphi,
        "delta_alpha_T": dalpha,
    }


def delta_pt(lepton_p4: Any, proton_p4: Any, *, beam_axis: Any | None = None) -> np.ndarray:
    return compute_tki(lepton_p4, proton_p4, beam_axis=beam_axis, units="rad", min_transverse_norm=0.0)["delta_pT"]


def delta_phi_t(lepton_p4: Any, proton_p4: Any, *, beam_axis: Any | None = None, units: Literal["rad", "deg"] = "rad") -> np.ndarray:
    return compute_tki(lepton_p4, proton_p4, beam_axis=beam_axis, units=units, min_transverse_norm=0.0)["delta_phi_T"]


def delta_alpha_t(lepton_p4: Any, proton_p4: Any, *, beam_axis: Any | None = None, units: Literal["rad", "deg"] = "rad") -> np.ndarray:
    return compute_tki(lepton_p4, proton_p4, beam_axis=beam_axis, units=units, min_transverse_norm=0.0)["delta_alpha_T"]


def pn_proxy_tki(lepton_p4: Any, proton_p4: Any, initial_energy: Any = None, binding_energy: float = 0.0) -> np.ndarray:
    del initial_energy, binding_energy
    return delta_pt(lepton_p4, proton_p4)


__all__ = [
    "angle_deg",
    "compute_tki",
    "cos_theta",
    "delta_alpha_t",
    "delta_phi_t",
    "delta_pt",
    "inelasticity_y",
    "invariant_mass",
    "kinetic_energy",
    "omega",
    "opening_angle_deg",
    "opening_angle_rad",
    "p_mag",
    "phi_deg",
    "pn_proxy_tki",
    "pt",
    "q2_leptonic",
    "q3",
    "q_vector",
    "safe_divide",
    "theta",
    "transverse_to_axis",
    "transverse_vector",
    "w_leptonic",
    "x_bjorken",
]
