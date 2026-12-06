from __future__ import annotations

import numpy as np


def _as_array(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def p_mag(px, py=None, pz=None) -> np.ndarray:
    if py is None and pz is None:
        vec = _as_array(px)
        return np.sqrt(np.sum(np.square(vec), axis=-1))
    return np.sqrt(np.square(_as_array(px)) + np.square(_as_array(py)) + np.square(_as_array(pz)))


def pt(px, py=None) -> np.ndarray:
    if py is None:
        vec = _as_array(px)
        return np.sqrt(np.sum(np.square(vec[..., :2]), axis=-1))
    return np.sqrt(np.square(_as_array(px)) + np.square(_as_array(py)))


def cos_theta(px, py=None, pz=None, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    if py is None and pz is None:
        vec = _as_array(px)
    else:
        vec = np.stack((_as_array(px), _as_array(py), _as_array(pz)), axis=-1)
    axis_array = _as_array(axis)
    axis_norm = float(np.linalg.norm(axis_array))
    if axis_norm <= 0.0:
        raise ValueError("beam axis must be nonzero")
    axis_array = axis_array / axis_norm
    denom = np.linalg.norm(vec, axis=-1)
    out = np.full(denom.shape, np.nan, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = np.sum(vec[valid] * axis_array, axis=-1) / denom[valid]
    return np.clip(out, -1.0, 1.0)


def theta(px, py=None, pz=None, axis=(0.0, 0.0, 1.0)) -> np.ndarray:
    return np.arccos(cos_theta(px, py, pz, axis=axis))


def kinetic_energy(energy, mass) -> np.ndarray:
    return _as_array(energy) - _as_array(mass)


def q_vector(initial_lepton_p4, final_lepton_p4) -> np.ndarray:
    return _as_array(initial_lepton_p4) - _as_array(final_lepton_p4)


def q2_leptonic(initial_lepton_p4, final_lepton_p4) -> np.ndarray:
    q = q_vector(initial_lepton_p4, final_lepton_p4)
    q0 = q[..., 0]
    q3 = q[..., 1:4]
    return np.maximum(np.sum(np.square(q3), axis=-1) - np.square(q0), 0.0)


def omega(initial_lepton_p4, final_lepton_p4) -> np.ndarray:
    return q_vector(initial_lepton_p4, final_lepton_p4)[..., 0]


def q3(initial_lepton_p4, final_lepton_p4) -> np.ndarray:
    return p_mag(q_vector(initial_lepton_p4, final_lepton_p4)[..., 1:4])


def w_leptonic(initial_lepton_p4, final_lepton_p4, target_mass=None, nucleon_mass=0.939) -> np.ndarray:
    mass = float(nucleon_mass if target_mass is None else target_mass)
    om = omega(initial_lepton_p4, final_lepton_p4)
    q2 = q2_leptonic(initial_lepton_p4, final_lepton_p4)
    w2 = np.square(mass) + 2.0 * mass * om - q2
    out = np.full(np.asarray(w2).shape, np.nan, dtype=np.float64)
    valid = w2 >= 0.0
    out[valid] = np.sqrt(w2[valid])
    return out


def x_bjorken(q2, omega_value, nucleon_mass=0.939) -> np.ndarray:
    q2 = _as_array(q2)
    om = _as_array(omega_value)
    denom = 2.0 * float(nucleon_mass) * om
    out = np.full(q2.shape, np.nan, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = q2[valid] / denom[valid]
    return out


def transverse_vector(p4_or_p3) -> np.ndarray:
    arr = _as_array(p4_or_p3)
    if arr.shape[-1] == 4:
        return arr[..., 1:3]
    return arr[..., 0:2]


def delta_pt(lepton_p4, proton_p4) -> np.ndarray:
    return pt(transverse_vector(lepton_p4) + transverse_vector(proton_p4))


def _safe_acos_ratio(num: np.ndarray, denom: np.ndarray) -> np.ndarray:
    out = np.full(np.asarray(denom).shape, np.nan, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = np.arccos(np.clip(num[valid] / denom[valid], -1.0, 1.0))
    return out


def delta_phi_t(lepton_p4, proton_p4) -> np.ndarray:
    lep_t = transverse_vector(lepton_p4)
    prot_t = transverse_vector(proton_p4)
    num = -np.sum(lep_t * prot_t, axis=-1)
    denom = pt(lep_t) * pt(prot_t)
    return _safe_acos_ratio(num, denom)


def delta_alpha_t(lepton_p4, proton_p4) -> np.ndarray:
    lep_t = transverse_vector(lepton_p4)
    dpt = lep_t + transverse_vector(proton_p4)
    num = -np.sum(lep_t * dpt, axis=-1)
    denom = pt(lep_t) * pt(dpt)
    return _safe_acos_ratio(num, denom)


def pn_proxy_tki(lepton_p4, proton_p4, initial_energy=None, binding_energy=0.0) -> np.ndarray:
    # v0 proxy: the transverse imbalance magnitude. The full MINERvA-style pN
    # reconstruction can be added without changing the artifact schema.
    del initial_energy, binding_energy
    return delta_pt(lepton_p4, proton_p4)


def invariant_mass(p4) -> np.ndarray:
    arr = _as_array(p4)
    energy = arr[..., 0]
    mom2 = np.sum(np.square(arr[..., 1:4]), axis=-1)
    m2 = np.maximum(np.square(energy) - mom2, 0.0)
    return np.sqrt(m2)
