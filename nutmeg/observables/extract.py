"""Unified observable extraction for padded [N, K, 4] arrays and CSR EventData tables."""
from __future__ import annotations

from typing import Any

import numpy as np

from nutmeg.physics.constants import (
    CLOSURE_Q99_TOLERANCE_GEV,
    DEFAULT_NUCLEON_MASS_GEV,
    PROCESS_METADATA_KEYS,
    PROTON_MASS_GEV,
)
from nutmeg.physics.kinematics import (
    angle_deg,
    compute_tki,
    cos_theta,
    delta_alpha_t,
    delta_phi_t,
    delta_pt,
    inelasticity_y,
    kinetic_energy,
    p_mag,
    phi_deg,
    q2_leptonic,
    q3,
    safe_divide,
    theta,
    w_leptonic,
    x_bjorken,
)
from nutmeg.physics.nuclear import target_AZ_from_pdg
from nutmeg.physics.pdg import (
    BEAM_LEPTON_ABS_PDGS,
    CHARGED_LEPTON_PDGS,
    KAON_PDGS,
    LEPTON_PDGS,
    NEUTRINO_PDGS,
    NEUTRON_PDG,
    OTHER_PDG,
    PHOTON_PDG,
    PION_PDGS,
    PROTON_PDG,
    continuation_pdgs_for_beam,
    particle_mass_gev,
)
from nutmeg.physics.registry import (
    masses_for_pdgs_numpy,
    p4_from_pdg_p3_numpy,
    quantum_ledger_for_pdgs_numpy,
)

from . import fine_structure as _fine_structure
from .registry import canonical_observable_name
from .selections import EventSummary, Thresholds

MOCKEXP_NOMINAL_THRESHOLDS = Thresholds()


def projectile_energy_from_initial_arrays(
    initial_pdg: np.ndarray, initial_p4: np.ndarray, initial_mask: np.ndarray
) -> np.ndarray:
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_p4 = np.asarray(initial_p4, dtype=np.float32)
    initial_mask = np.asarray(initial_mask, dtype=np.bool_)
    beam_mask = initial_mask & np.isin(np.abs(initial_pdg), list(BEAM_LEPTON_ABS_PDGS))
    has_beam = beam_mask.any(axis=1)
    first_active = np.argmax(initial_mask, axis=1)
    beam_idx = np.argmax(beam_mask, axis=1)
    idx = np.where(has_beam, beam_idx, first_active)
    return initial_p4[np.arange(initial_p4.shape[0]), idx, 0]


def _as_bool_float(value: np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _beam_indices(initial_pdg: np.ndarray, initial_p4: np.ndarray, initial_mask: np.ndarray) -> np.ndarray:
    beam_mask = np.isin(initial_pdg, list(LEPTON_PDGS)) & initial_mask
    masked_energy = np.where(beam_mask, initial_p4[..., 0], -np.inf)
    idx = np.argmax(masked_energy, axis=1)
    missing = ~np.isfinite(masked_energy[np.arange(initial_pdg.shape[0]), idx])
    if np.any(missing):
        fallback = np.where(initial_mask, initial_p4[..., 0], -np.inf)
        idx[missing] = np.argmax(fallback[missing], axis=1)
    return idx


def _target_indices(initial_pdg: np.ndarray, initial_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    active = np.asarray(initial_mask, dtype=bool)
    beam = np.isin(initial_pdg, list(LEPTON_PDGS)) & active
    candidates = active & ~beam
    valid = candidates.any(axis=1)
    indices = np.argmax(candidates, axis=1).astype(np.int64, copy=False)
    indices = np.where(valid, indices, -1)
    return indices, valid


def _target_metadata_from_initial(initial_pdg: np.ndarray, initial_mask: np.ndarray) -> dict[str, np.ndarray]:
    indices, valid = _target_indices(initial_pdg, initial_mask)
    rows = np.arange(initial_pdg.shape[0])
    safe_indices = np.where(valid, indices, 0)
    pdg = np.where(valid, initial_pdg[rows, safe_indices], 0).astype(np.int64, copy=False)
    target_A = np.full(pdg.shape, np.nan, dtype=np.float64)
    target_Z = np.full(pdg.shape, np.nan, dtype=np.float64)
    for code in np.unique(pdg):
        az = target_AZ_from_pdg(int(code))
        if az is None:
            continue
        mask = pdg == code
        target_A[mask] = float(az[0])
        target_Z[mask] = float(az[1])
    target_N = target_A - target_Z
    return {
        "target_pdg": pdg.astype(np.float64),
        "target_A": target_A,
        "target_Z": target_Z,
        "target_N": target_N,
        "target_A_over_Z": safe_divide(target_A, target_Z),
        "target_N_over_A": safe_divide(target_N, target_A),
        "target_neutron_excess": safe_divide(target_N - target_Z, target_A),
    }


def _select_outgoing_continuation(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    charged_pdg: np.ndarray,
    neutral_pdg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = final_pdg.shape[0]
    if final_pdg.shape[1] == 0:
        return (
            np.full((n, 4), np.nan, dtype=np.float64),
            np.ones(n, dtype=bool),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=int),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
        )
    candidate = final_mask & np.isin(final_pdg, list(LEPTON_PDGS))
    count = candidate.sum(axis=1)
    p = p_mag(final_p4[..., 1:4])
    # Prefer expected beam continuation flavors when multiple leptons exist (e.g. secondary decay e/nu)
    expected = candidate & (
        ((charged_pdg[:, None] != 0) & (final_pdg == charged_pdg[:, None]))
        | ((neutral_pdg[:, None] != 0) & (final_pdg == neutral_pdg[:, None]))
    )
    use_expected = expected.any(axis=1)[:, None]
    pool = np.where(use_expected, expected, candidate)
    score = np.where(pool, p, -np.inf)
    idx = np.argmax(score, axis=1)
    selected = final_p4[np.arange(n), idx].astype(np.float64)
    selected_pdg = final_pdg[np.arange(n), idx].astype(np.int64)
    selected[count == 0] = np.nan
    selected_pdg[count == 0] = 0
    selected_charged = (charged_pdg != 0) & (selected_pdg == charged_pdg)
    selected_neutral = (neutral_pdg != 0) & (selected_pdg == neutral_pdg)
    return selected, count == 0, count > 1, selected_pdg, selected_charged, selected_neutral


def _mockexp_nominal_cc0pi1p_mask(
    beam_pdg: np.ndarray,
    continuation_cc_like: np.ndarray,
    continuation_p: np.ndarray,
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
) -> np.ndarray:
    momentum = p_mag(final_p4[..., 1:4])
    proton_count = (
        final_mask
        & (final_pdg == PROTON_PDG)
        & (momentum >= MOCKEXP_NOMINAL_THRESHOLDS.proton_momentum_min)
    ).sum(axis=1)
    pion_count = (
        final_mask
        & np.isin(final_pdg, list(PION_PDGS))
        & (momentum >= MOCKEXP_NOMINAL_THRESHOLDS.pion_momentum_min)
    ).sum(axis=1)
    beam = np.asarray(beam_pdg, dtype=np.int64)
    neutrino_beam = np.isin(beam, list(NEUTRINO_PDGS)) & np.asarray(continuation_cc_like, dtype=bool)
    charged_lepton_beam = np.isin(beam, list(CHARGED_LEPTON_PDGS))
    return (
        (neutrino_beam | charged_lepton_beam)
        & (np.asarray(continuation_p, dtype=np.float64) >= MOCKEXP_NOMINAL_THRESHOLDS.lepton_momentum_min)
        & (proton_count == 1)
        & (pion_count == 0)
    )


def _leading_p4(
    final_pdg: np.ndarray, final_p4: np.ndarray, final_mask: np.ndarray, pdgs: set[int] | frozenset[int]
) -> tuple[np.ndarray, np.ndarray]:
    n = final_pdg.shape[0]
    out = np.full((n, 4), np.nan, dtype=np.float64)
    if final_pdg.shape[1] == 0:
        return out, np.zeros(n, dtype=bool)
    mask = final_mask & np.isin(final_pdg, list(pdgs))
    p = p_mag(final_p4[..., 1:4])
    score = np.where(mask, p, -np.inf)
    idx = np.argmax(score, axis=1)
    found = np.isfinite(score[np.arange(n), idx])
    out[found] = final_p4[np.arange(n), idx][found].astype(np.float64)
    return out, found


def _ranked_particle_p4(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    pdgs: set[int] | frozenset[int],
    *,
    rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    if rank < 1:
        raise ValueError("rank must be >= 1")
    n = final_pdg.shape[0]
    if final_pdg.shape[1] == 0:
        return np.full((n, 4), np.nan, dtype=np.float64), np.zeros(n, dtype=bool)
    mask = final_mask & np.isin(final_pdg, list(pdgs))
    p = p_mag(final_p4[..., 1:4])
    score = np.where(mask, p, -np.inf)
    if rank > score.shape[1]:
        return np.full((n, 4), np.nan, dtype=np.float64), np.zeros(n, dtype=bool)
    order = np.argsort(-score, axis=1)
    ranked_idx = order[:, rank - 1]
    ranked_score = score[np.arange(n), ranked_idx]
    found = np.isfinite(ranked_score)
    out = np.full((n, 4), np.nan, dtype=np.float64)
    if np.any(found):
        out[found] = final_p4[np.arange(n), ranked_idx][found].astype(np.float64)
    return out, found


def _ranked_particle(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    pdgs: set[int] | frozenset[int],
    beam_axis: np.ndarray,
    *,
    rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ranked_p4, found = _ranked_particle_p4(final_pdg, final_p4, final_mask, pdgs, rank=rank)
    n = final_pdg.shape[0]
    out_p = np.full(n, np.nan, dtype=np.float64)
    out_theta = np.full(n, np.nan, dtype=np.float64)
    if np.any(found):
        vec = ranked_p4[:, 1:4]
        out_p[found] = p_mag(vec)[found]
        out_theta[found] = angle_deg(vec, beam_axis)[found]
    return out_p, out_theta, ranked_p4, found


def _spectra(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    pdgs: set[int] | frozenset[int],
    beam_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mask = final_mask & np.isin(final_pdg, list(pdgs))
    if not np.any(mask):
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    vec = final_p4[..., 1:4][mask].astype(np.float64)
    axis = np.broadcast_to(beam_axis[:, None, :], final_p4[..., 1:4].shape)[mask].astype(np.float64)
    return p_mag(vec), angle_deg(vec, axis)


def _top_hadron_momentum_fractions(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    *,
    max_rank: int = 3,
) -> dict[str, np.ndarray]:
    non_hadron = set(LEPTON_PDGS) | {PHOTON_PDG, 0}
    mask = final_mask & (~np.isin(final_pdg, list(non_hadron))) & (np.abs(final_pdg) < 1_000_000_000)
    p = np.where(mask, p_mag(final_p4[..., 1:4]), 0.0)
    ordered = np.sort(p, axis=1)[:, ::-1]
    total = p.sum(axis=1)
    out: dict[str, np.ndarray] = {}
    for rank in range(1, max_rank + 1):
        top_sum = ordered[:, :rank].sum(axis=1)
        out[f"top{rank}_hadron_momentum_fraction"] = np.divide(
            top_sum,
            total,
            out=np.full_like(total, np.nan, dtype=np.float64),
            where=total > 0.0,
        )
    out["leading_hadron_momentum_fraction"] = out.pop("top1_hadron_momentum_fraction")
    return out


def observables_from_arrays(
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    final_pdg: np.ndarray,
    final_p4: np.ndarray | None = None,
    final_p3: np.ndarray | None = None,
    final_mask: np.ndarray | None = None,
    initial_mask: np.ndarray | None = None,
    remnant_present: np.ndarray | None = None,
    remnant_A: np.ndarray | None = None,
    remnant_Z: np.ndarray | None = None,
    remnant_N: np.ndarray | None = None,
    remnant_ground_mass: np.ndarray | None = None,
    remnant_p3: np.ndarray | None = None,
    remnant_p4: np.ndarray | None = None,
    remnant_excitation: np.ndarray | None = None,
    remnant_atom_mask: np.ndarray | None = None,
    remnant_atom_probability: np.ndarray | None = None,
    remnant_atom_eligible: np.ndarray | None = None,
    p4_residual: np.ndarray | None = None,
    remnant_valid_AZ: np.ndarray | None = None,
    remnant_valid_closure: np.ndarray | None = None,
    remnant_mass_approximated: np.ndarray | None = None,
    metadata: dict[str, np.ndarray] | None = None,
    fine_structure: bool = False,
    *,
    nucleon_mass_GeV: float = DEFAULT_NUCLEON_MASS_GEV,
    clamp_q2: bool = False,
) -> dict[str, np.ndarray]:
    """Compute full kinematic, topology, TKI, remnant, and conservation observables from padded event arrays."""
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_p4 = np.asarray(initial_p4, dtype=np.float64)
    final_pdg = np.asarray(final_pdg, dtype=np.int64)
    n = int(initial_pdg.shape[0])
    initial_mask = (
        np.ones(initial_pdg.shape, dtype=bool) if initial_mask is None else np.asarray(initial_mask, dtype=bool)
    )
    final_mask = (final_pdg != 0) if final_mask is None else np.asarray(final_mask, dtype=bool)
    if final_p4 is None:
        if final_p3 is None:
            final_p3 = np.zeros((*final_pdg.shape, 3), dtype=np.float32)
        final_p4 = p4_from_pdg_p3_numpy(final_pdg, np.asarray(final_p3, dtype=np.float64), dtype=np.float64)
    final_p4 = np.asarray(final_p4, dtype=np.float64)

    beam_idx = _beam_indices(initial_pdg, initial_p4, initial_mask)
    beam_pdg = initial_pdg[np.arange(n), beam_idx]
    beam_p4 = initial_p4[np.arange(n), beam_idx]
    initial_sum_p4 = (initial_p4 * initial_mask[..., None]).sum(axis=1)
    target_metadata = _target_metadata_from_initial(initial_pdg, initial_mask)
    beam_axis = beam_p4[:, 1:4].copy()
    beam_axis[p_mag(beam_axis) <= 1.0e-12] = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)

    charged_continuation_pdg, neutral_continuation_pdg = continuation_pdgs_for_beam(beam_pdg)
    (
        continuation_p4,
        missing_continuation,
        extra_continuation,
        observed_continuation_pdg,
        continuation_cc_like,
        continuation_nc_like,
    ) = _select_outgoing_continuation(
        final_pdg,
        final_p4,
        final_mask,
        charged_continuation_pdg,
        neutral_continuation_pdg,
    )
    continuation_vec = continuation_p4[:, 1:4]
    lepton_p = p_mag(continuation_vec)
    lepton_pt = p_mag(continuation_vec[:, :2])
    lepton_theta = angle_deg(continuation_vec, beam_axis)
    lepton_costheta = np.cos(np.radians(lepton_theta))
    lepton_phi = phi_deg(continuation_vec)

    q4 = beam_p4 - continuation_p4
    omega_val = q4[:, 0]
    q_mag = p_mag(q4[:, 1:4])
    Q2 = q2_leptonic(beam_p4, continuation_p4, clamp_nonnegative=clamp_q2)
    W_leptonic = w_leptonic(beam_p4, continuation_p4, nucleon_mass=nucleon_mass_GeV, clamp_q2=clamp_q2)
    x = x_bjorken(Q2, omega_val, nucleon_mass=nucleon_mass_GeV, require_positive_omega=False)
    y = inelasticity_y(omega_val, beam_p4[:, 0])

    multiplicity = final_mask.sum(axis=1).astype(np.float64)
    n_p = (final_mask & (final_pdg == PROTON_PDG)).sum(axis=1).astype(np.float64)
    n_n = (final_mask & (final_pdg == NEUTRON_PDG)).sum(axis=1).astype(np.float64)
    n_pi = (final_mask & np.isin(final_pdg, list(PION_PDGS))).sum(axis=1).astype(np.float64)
    n_gamma = (final_mask & (final_pdg == PHOTON_PDG)).sum(axis=1).astype(np.float64)
    n_k = (final_mask & np.isin(final_pdg, list(KAON_PDGS))).sum(axis=1).astype(np.float64)
    n_other = (final_mask & (final_pdg == OTHER_PDG)).sum(axis=1).astype(np.float64)
    lepton_like = final_mask & np.isin(final_pdg, list(LEPTON_PDGS))
    hadron_mask = final_mask & ~lepton_like
    h_visible_E = np.where(hadron_mask, final_p4[..., 0], 0.0).sum(axis=1)
    sum_visible_p3 = np.where(hadron_mask[..., None], final_p4[..., 1:4], 0.0).sum(axis=1)
    sum_visible_p = p_mag(sum_visible_p3)
    sum_visible_pt = p_mag(sum_visible_p3[:, :2])
    sum_visible_theta = angle_deg(sum_visible_p3, beam_axis)

    leading_proton_p4, has_leading_proton = _leading_p4(final_pdg, final_p4, final_mask, {PROTON_PDG})
    leading_proton_kinetic_E = leading_proton_p4[:, 0] - PROTON_MASS_GEV
    missing_momentum_vec = leading_proton_p4[:, 1:4] - q4[:, 1:4]
    proton_observable_mask = has_leading_proton & np.isfinite(missing_momentum_vec).all(axis=1)
    missing_energy = np.where(proton_observable_mask, omega_val - leading_proton_kinetic_E, np.nan)
    missing_momentum = np.where(proton_observable_mask, p_mag(missing_momentum_vec), np.nan)

    tki = compute_tki(
        continuation_vec,
        leading_proton_p4[:, 1:4],
        beam_axis=beam_axis,
        units="deg",
        min_transverse_norm=1.0e-12,
        valid_mask=proton_observable_mask,
    )
    delta_pT = tki["delta_pT"]
    delta_phi_T = tki["delta_phi_T"]
    delta_alpha_T = tki["delta_alpha_T"]

    cc0pi1p_mask = _mockexp_nominal_cc0pi1p_mask(
        beam_pdg, continuation_cc_like, lepton_p, final_pdg, final_p4, final_mask
    )

    remnant_present = np.zeros(n, dtype=bool) if remnant_present is None else np.asarray(remnant_present, dtype=bool)
    remnant_A = np.zeros(n, dtype=np.float64) if remnant_A is None else np.asarray(remnant_A, dtype=np.float64)
    remnant_Z = np.zeros(n, dtype=np.float64) if remnant_Z is None else np.asarray(remnant_Z, dtype=np.float64)
    remnant_N = np.zeros(n, dtype=np.float64) if remnant_N is None else np.asarray(remnant_N, dtype=np.float64)
    remnant_ground_mass = (
        np.zeros(n, dtype=np.float64) if remnant_ground_mass is None else np.asarray(remnant_ground_mass, dtype=np.float64)
    )
    remnant_excitation = (
        np.zeros(n, dtype=np.float64) if remnant_excitation is None else np.asarray(remnant_excitation, dtype=np.float64)
    )
    remnant_p3 = np.zeros((n, 3), dtype=np.float64) if remnant_p3 is None else np.asarray(remnant_p3, dtype=np.float64)
    remnant_valid_AZ = remnant_present if remnant_valid_AZ is None else np.asarray(remnant_valid_AZ, dtype=bool)
    remnant_valid_closure = np.ones(n, dtype=bool) if remnant_valid_closure is None else np.asarray(remnant_valid_closure, dtype=bool)
    remnant_mass_approximated = (
        np.zeros(n, dtype=bool) if remnant_mass_approximated is None else np.asarray(remnant_mass_approximated, dtype=bool)
    )

    final_sum_p4 = np.where(final_mask[..., None], final_p4, 0.0).sum(axis=1)
    if remnant_p4 is None:
        remnant_energy = initial_sum_p4[:, 0] - final_sum_p4[:, 0]
        remnant_p4 = np.concatenate((remnant_energy[:, None], remnant_p3), axis=1)
    else:
        remnant_p4 = np.asarray(remnant_p4, dtype=np.float64)
        remnant_p3 = remnant_p4[:, 1:4]
    remnant_p4 = np.where(remnant_present[:, None], remnant_p4, 0.0)
    remnant_m2 = np.square(remnant_p4[:, 0]) - np.square(remnant_p4[:, 1:4]).sum(axis=1)
    remnant_missing_mass = np.sqrt(np.maximum(remnant_m2, 0.0))
    remnant_missing_mass_minus_ground = remnant_missing_mass - remnant_ground_mass
    closure = initial_sum_p4 - final_sum_p4 - remnant_p4
    p4_residual = closure if p4_residual is None else np.asarray(p4_residual, dtype=np.float64)
    p4_residual_norm = np.sqrt(np.square(p4_residual[:, 0]) + np.square(p4_residual[:, 1:4]).sum(axis=1))
    closure_norm = np.sqrt(np.square(closure[:, 0]) + np.square(closure[:, 1:4]).sum(axis=1))
    invalid_remnant_closure = np.where(
        remnant_present,
        ~remnant_valid_closure,
        closure_norm > CLOSURE_Q99_TOLERANCE_GEV,
    )

    # Full 545-species ParticleRegistry v2 + nuclear ion quantum ledger (0 false NaNs on v2 hadrons!)
    init_q, init_b, init_le, init_lm, init_lt, init_known = quantum_ledger_for_pdgs_numpy(initial_pdg)
    fin_q, fin_b, fin_le, fin_lm, fin_lt, fin_known = quantum_ledger_for_pdgs_numpy(final_pdg)
    init_q_sum = (init_q * initial_mask).sum(axis=1)
    init_b_sum = (init_b * initial_mask).sum(axis=1)
    init_le_sum = (init_le * initial_mask).sum(axis=1)
    init_lm_sum = (init_lm * initial_mask).sum(axis=1)
    init_lt_sum = (init_lt * initial_mask).sum(axis=1)
    fin_q_sum = (fin_q * final_mask).sum(axis=1)
    fin_b_sum = (fin_b * final_mask).sum(axis=1)
    fin_le_sum = (fin_le * final_mask).sum(axis=1)
    fin_lm_sum = (fin_lm * final_mask).sum(axis=1)
    fin_lt_sum = (fin_lt * final_mask).sum(axis=1)
    remnant_charge = np.where(remnant_present, remnant_Z, 0.0)
    remnant_baryon = np.where(remnant_present, remnant_A, 0.0)
    unknown_charge_baryon = ((~init_known) & initial_mask).any(axis=1) | ((~fin_known) & final_mask).any(axis=1)
    charge_residual = np.where(unknown_charge_baryon, np.nan, init_q_sum - fin_q_sum - remnant_charge)
    baryon_residual = np.where(unknown_charge_baryon, np.nan, init_b_sum - fin_b_sum - remnant_baryon)

    out: dict[str, np.ndarray] = {
        "lepton_p": lepton_p,
        "lepton_theta_deg": lepton_theta,
        "lepton_costheta": lepton_costheta,
        "lepton_phi_deg": lepton_phi,
        "lepton_pt": lepton_pt,
        "lepton_pz": continuation_vec[:, 2],
        "omega": omega_val,
        "q": q_mag,
        "Q2": Q2,
        "W_leptonic": W_leptonic,
        "x": x,
        "y": y,
        "projectile_pdg": beam_pdg.astype(np.float64),
        "projectile_energy_GeV": beam_p4[:, 0],
        "multiplicity": multiplicity,
        "n_p": n_p,
        "n_n": n_n,
        "n_pi": n_pi,
        "n_gamma": n_gamma,
        "n_k": n_k,
        "n_other": n_other,
        "h_visible_E": h_visible_E,
        "sum_visible_p": sum_visible_p,
        "sum_visible_pt": sum_visible_pt,
        "sum_visible_pz": sum_visible_p3[:, 2],
        "sum_visible_theta_deg": sum_visible_theta,
        "missing_energy": missing_energy,
        "missing_momentum": missing_momentum,
        "delta_pT": delta_pT,
        "delta_phi_T_deg": delta_phi_T,
        "delta_alpha_T_deg": delta_alpha_T,
        "cc0pi1p_delta_pT": np.where(cc0pi1p_mask, delta_pT, np.nan),
        "cc0pi1p_delta_phi_T_deg": np.where(cc0pi1p_mask, delta_phi_T, np.nan),
        "cc0pi1p_delta_alpha_T_deg": np.where(cc0pi1p_mask, delta_alpha_T, np.nan),
        "topology_0pi": _as_bool_float(n_pi == 0),
        "topology_1pi": _as_bool_float(n_pi == 1),
        "topology_multi_pi": _as_bool_float(n_pi >= 2),
        "topology_Np": _as_bool_float(n_p >= 1),
        "topology_1p0pi": _as_bool_float((n_p == 1) & (n_pi == 0)),
        "topology_multip0pi": _as_bool_float((n_p >= 2) & (n_pi == 0)),
        "topology_qe_like": _as_bool_float((n_pi == 0) & (n_p + n_n + n_gamma <= 2) & ~missing_continuation),
        "topology_photon_rich": _as_bool_float(n_gamma >= 2),
        "topology_neutron_rich": _as_bool_float(n_n > n_p),
        "topology_other": _as_bool_float(n_other > 0),
        "charged_continuation_pdg": charged_continuation_pdg.astype(np.float64),
        "neutral_continuation_pdg": neutral_continuation_pdg.astype(np.float64),
        "observed_continuation_pdg": observed_continuation_pdg.astype(np.float64),
        "inferred_continuation_pdg": observed_continuation_pdg.astype(np.float64),
        "valid_continuation": _as_bool_float(~missing_continuation),
        "missing_continuation": _as_bool_float(missing_continuation),
        "extra_continuation": _as_bool_float(extra_continuation),
        "continuation_cc_like": _as_bool_float(continuation_cc_like),
        "continuation_nc_like": _as_bool_float(continuation_nc_like),
        "negative_omega": _as_bool_float(omega_val < 0.0),
        "negative_y": _as_bool_float(y < 0.0),
        "empty_event": _as_bool_float(multiplicity == 0),
        "near_empty_event": _as_bool_float(multiplicity <= 1),
        "remnant_present": _as_bool_float(remnant_present),
        "remnant_A": np.where(remnant_present, remnant_A, np.nan),
        "remnant_Z": np.where(remnant_present, remnant_Z, np.nan),
        "remnant_N": np.where(remnant_present, remnant_N, np.nan),
        "remnant_px": np.where(remnant_present, remnant_p4[:, 1], np.nan),
        "remnant_py": np.where(remnant_present, remnant_p4[:, 2], np.nan),
        "remnant_pz": np.where(remnant_present, remnant_p4[:, 3], np.nan),
        "remnant_pt": np.where(remnant_present, p_mag(remnant_p4[:, 1:3]), np.nan),
        "remnant_E": np.where(remnant_present, remnant_p4[:, 0], np.nan),
        "remnant_mass": np.where(remnant_present, np.sqrt(np.maximum(remnant_m2, 0.0)), np.nan),
        "remnant_p": np.where(remnant_present, p_mag(remnant_p3), np.nan),
        "remnant_theta_deg": np.where(remnant_present, angle_deg(remnant_p3, beam_axis), np.nan),
        "remnant_excitation": np.where(remnant_present, remnant_excitation, np.nan),
        "remnant_missing_mass": np.where(remnant_present, remnant_missing_mass, np.nan),
        "remnant_missing_mass_minus_ground": np.where(remnant_present, remnant_missing_mass_minus_ground, np.nan),
        "invalid_remnant_AZ": _as_bool_float(~remnant_valid_AZ),
        "invalid_remnant_closure": _as_bool_float(invalid_remnant_closure),
        "remnant_mass_approximated": _as_bool_float(remnant_mass_approximated),
        "closure_E": closure[:, 0],
        "closure_px": closure[:, 1],
        "closure_py": closure[:, 2],
        "closure_pz": closure[:, 3],
        "closure_norm": closure_norm,
        "p4_residual_E": p4_residual[:, 0],
        "p4_residual_px": p4_residual[:, 1],
        "p4_residual_py": p4_residual[:, 2],
        "p4_residual_pz": p4_residual[:, 3],
        "p4_residual_norm": p4_residual_norm,
        "charge_residual": charge_residual,
        "baryon_residual": baryon_residual,
        "lepton_e_residual": init_le_sum - fin_le_sum,
        "lepton_mu_residual": init_lm_sum - fin_lm_sum,
        "lepton_tau_residual": init_lt_sum - fin_lt_sum,
        "has_nonfinite": _as_bool_float(
            ~np.isfinite(final_p4).all(axis=(1, 2)) | ~np.isfinite(remnant_p4).all(axis=1)
        ),
        "has_negative_energy": _as_bool_float(
            (np.where(final_mask, final_p4[..., 0], 0.0) < 0.0).any(axis=1) | (remnant_p4[:, 0] < 0.0)
        ),
        **target_metadata,
    }

    if remnant_atom_mask is not None:
        atom_mask = np.asarray(remnant_atom_mask, dtype=bool).reshape(-1)
        if atom_mask.size == n:
            out["remnant_atom_mask"] = _as_bool_float(atom_mask & remnant_present)
    if remnant_atom_probability is not None:
        atom_probability = np.asarray(remnant_atom_probability, dtype=np.float64).reshape(-1)
        if atom_probability.size == n:
            out["remnant_atom_probability"] = np.where(remnant_present, atom_probability, np.nan)
    if remnant_atom_eligible is not None:
        atom_eligible = np.asarray(remnant_atom_eligible, dtype=bool).reshape(-1)
        if atom_eligible.size == n:
            out["remnant_atom_eligible"] = _as_bool_float(atom_eligible & remnant_present)

    for prefix, pdgs in (
        ("p", {PROTON_PDG}),
        ("n", {NEUTRON_PDG}),
        ("pi", PION_PDGS),
        ("pi_plus", {211}),
        ("pi_minus", {-211}),
        ("pi0", {111}),
        ("gamma", {PHOTON_PDG}),
        ("k", KAON_PDGS),
    ):
        lead_p, lead_theta, lead_p4, lead_found = _ranked_particle(
            final_pdg, final_p4, final_mask, pdgs, beam_axis, rank=1
        )
        all_p, all_theta = _spectra(final_pdg, final_p4, final_mask, pdgs, beam_axis)
        out[f"leading_{prefix}_p"] = lead_p
        out[f"leading_{prefix}_theta_deg"] = lead_theta
        out[f"leading_{prefix}_px"] = np.where(lead_found, lead_p4[:, 1], np.nan)
        out[f"leading_{prefix}_py"] = np.where(lead_found, lead_p4[:, 2], np.nan)
        out[f"leading_{prefix}_pz"] = np.where(lead_found, lead_p4[:, 3], np.nan)
        out[f"p_{prefix}_all"] = all_p
        out[f"theta_{prefix}_all"] = all_theta
        sub_p, sub_theta, sub_p4, sub_found = _ranked_particle(
            final_pdg, final_p4, final_mask, pdgs, beam_axis, rank=2
        )
        out[f"subleading_{prefix}_p"] = sub_p
        out[f"subleading_{prefix}_theta_deg"] = sub_theta
        out[f"subleading_{prefix}_px"] = np.where(sub_found, sub_p4[:, 1], np.nan)
        out[f"subleading_{prefix}_py"] = np.where(sub_found, sub_p4[:, 2], np.nan)
        out[f"subleading_{prefix}_pz"] = np.where(sub_found, sub_p4[:, 3], np.nan)

    out.update(_top_hadron_momentum_fractions(final_pdg, final_p4, final_mask))

    if metadata:
        for key in ("Q2", "W", "x", "y"):
            if key in metadata:
                values = np.asarray(metadata[key], dtype=np.float64).reshape(n)
                out[f"metadata_{key}"] = values
                observable_key = "W_leptonic" if key == "W" else key
                out[f"metadata_delta_{observable_key}"] = out[observable_key] - values
        for key in PROCESS_METADATA_KEYS:
            if key in metadata:
                out[f"truth_process_{key}"] = _as_bool_float(np.asarray(metadata[key], dtype=bool).reshape(n))
    if fine_structure:
        out.update(_fine_structure.event_columns(final_pdg, final_p4, final_mask))
    return out


def initial_lepton_p4(data: Any) -> np.ndarray:
    n = int(data.n_events)
    energy = np.asarray(
        data.events.get("projectile_E", data.events.get("projectile_energy")), dtype=np.float64
    )
    px = np.asarray(data.events.get("projectile_px", np.zeros(n)), dtype=np.float64)
    py = np.asarray(data.events.get("projectile_py", np.zeros(n)), dtype=np.float64)
    pz = np.asarray(data.events.get("projectile_pz", energy), dtype=np.float64)
    return np.stack((energy, px, py, pz), axis=-1)


def _missing_proxy(
    data: Any,
    summary: EventSummary,
    init: np.ndarray,
    *,
    kind: str,
    nucleon_mass_GeV: float = DEFAULT_NUCLEON_MASS_GEV,
) -> np.ndarray:
    n = int(data.n_events)
    target_mass = np.asarray(data.events.get("target_A", np.zeros(n)), dtype=np.float64) * float(nucleon_mass_GeV)
    missing_energy = init[:, 0] + target_mass - summary.e_visible
    if kind == "missing_energy_proxy":
        return missing_energy
    transverse = summary.missing_pt
    m2 = np.maximum(np.square(missing_energy) - np.square(transverse), 0.0)
    return np.maximum(np.sqrt(m2) - target_mass, 0.0)


def compute_event_observable(
    data: Any,
    summary: EventSummary,
    name: str,
    *,
    nucleon_mass_GeV: float = DEFAULT_NUCLEON_MASS_GEV,
) -> np.ndarray:
    """Compute a named observable on ``(EventData, EventSummary)`` using unified physics constants."""
    name = canonical_observable_name(str(name))
    n = int(data.n_events)
    init = initial_lepton_p4(data)
    lep = summary.lepton_p4
    proton = summary.leading_proton_p4
    hadron = summary.leading_hadron_p4
    pion = summary.leading_pion_p4
    out = np.full(n, np.nan, dtype=np.float64)

    if name == "lepton_momentum":
        out = p_mag(lep[:, 1:4])
    elif name == "lepton_cos_theta":
        out = cos_theta(lep[:, 1:4])
    elif name == "lepton_theta":
        out = theta(lep[:, 1:4])
    elif name == "lepton_theta_deg":
        out = np.degrees(theta(lep[:, 1:4]))
    elif name == "lepton_energy":
        out = lep[:, 0]
    elif name == "projectile_energy":
        out = init[:, 0]
    elif name == "lepton_kinetic_energy":
        masses = masses_for_pdgs_numpy(summary.lepton_pdg)
        out = kinetic_energy(lep[:, 0], masses)
    elif name == "q2_leptonic":
        out = q2_leptonic(init, lep, clamp_nonnegative=True)
    elif name == "omega":
        out = init[:, 0] - lep[:, 0]
    elif name == "q3":
        out = q3(init, lep)
    elif name == "w_leptonic":
        out = w_leptonic(init, lep, nucleon_mass=nucleon_mass_GeV, clamp_q2=True)
    elif name == "x_bjorken":
        out = x_bjorken(
            q2_leptonic(init, lep, clamp_nonnegative=True),
            init[:, 0] - lep[:, 0],
            nucleon_mass=nucleon_mass_GeV,
        )
    elif name == "y":
        out = (init[:, 0] - lep[:, 0]) / np.clip(init[:, 0], 1.0e-12, None)
    elif name == "leading_proton_momentum":
        out = p_mag(proton[:, 1:4])
    elif name == "leading_proton_cos_theta":
        out = cos_theta(proton[:, 1:4])
    elif name == "leading_p_theta_deg":
        out = np.degrees(theta(proton[:, 1:4]))
    elif name == "leading_proton_kinetic_energy":
        out = kinetic_energy(proton[:, 0], particle_mass_gev(PROTON_PDG))
    elif name == "leading_pion_momentum":
        out = p_mag(pion[:, 1:4])
    elif name == "leading_pion_cos_theta":
        out = cos_theta(pion[:, 1:4])
    elif name == "leading_pion_kinetic_energy":
        masses = masses_for_pdgs_numpy(summary.leading_pion_pdg)
        out = kinetic_energy(pion[:, 0], masses)
    elif name == "delta_pt":
        out = delta_pt(lep, proton)
    elif name == "delta_phi_t":
        out = delta_phi_t(lep, proton, units="rad")
    elif name == "delta_alpha_t":
        out = delta_alpha_t(lep, proton, units="rad")
    elif name == "delta_phi_t_deg":
        out = delta_phi_t(lep, proton, units="deg")
    elif name == "delta_alpha_t_deg":
        out = delta_alpha_t(lep, proton, units="deg")
    elif name == "fake_alpha_t":
        out = delta_alpha_t(lep, hadron, units="rad")
    elif name == "e_available":
        out = summary.e_available
    elif name == "e_visible":
        out = summary.e_visible
    elif name == "hadronic_pt":
        out = summary.hadronic_pt
    elif name == "missing_pt":
        out = summary.missing_pt
    elif name == "hadronic_invariant_mass_visible":
        out = summary.hadronic_invariant_mass_visible
    elif name == "photon_energy_sum":
        out = summary.photon_energy_sum
    elif name == "remnant_momentum":
        remnant = np.asarray(data.events.get("remnant_p3", np.full((n, 3), np.nan)), dtype=np.float64)
        out = p_mag(remnant)
    elif name == "remnant_excitation":
        out = np.asarray(data.events.get("remnant_excitation", np.full(n, np.nan)), dtype=np.float64)
    elif name in {"missing_mass_proxy", "missing_energy_proxy"}:
        out = _missing_proxy(data, summary, init, kind=name, nucleon_mass_GeV=nucleon_mass_GeV)
    elif name == "n_protons":
        out = summary.counts["N_p_above_threshold"].astype(np.float64)
    elif name == "n_neutrons":
        out = summary.counts["N_n_above_threshold"].astype(np.float64)
    elif name == "n_pions_total":
        out = summary.counts["N_pi_total_above_threshold"].astype(np.float64)
    elif name == "n_pions_charged":
        out = summary.counts["N_pi_charged_above_threshold"].astype(np.float64)
    elif name == "n_pi0":
        out = summary.counts["N_pi0_above_threshold"].astype(np.float64)
    elif name == "n_gamma":
        out = summary.counts["N_gamma_above_threshold"].astype(np.float64)
    elif name == "n_other":
        out = summary.counts["N_kaon"].astype(np.float64)
    elif name == "multiplicity":
        out = (
            summary.counts["N_p_above_threshold"]
            + summary.counts["N_n_above_threshold"]
            + summary.counts["N_pi_total_above_threshold"]
            + summary.counts["N_gamma_above_threshold"]
        ).astype(np.float64)
    elif name == "topology_category":
        pion_count = summary.counts["N_pi_total_above_threshold"]
        out = np.where(pion_count == 0, 0.0, np.where(pion_count == 1, 1.0, 2.0))
    else:
        raise ValueError(f"unknown observable name: {name}")

    invalid_lepton = {
        "lepton_momentum",
        "lepton_cos_theta",
        "lepton_theta",
        "lepton_theta_deg",
        "lepton_energy",
        "lepton_kinetic_energy",
        "q2_leptonic",
        "omega",
        "q3",
        "w_leptonic",
        "x_bjorken",
        "y",
    }
    if name in invalid_lepton:
        out = np.where(summary.lepton_valid, out, np.nan)
    if name.startswith("leading_proton") or name in {
        "leading_p_theta_deg",
        "delta_pt",
        "delta_phi_t",
        "delta_alpha_t",
        "delta_phi_t_deg",
        "delta_alpha_t_deg",
    }:
        out = np.where(summary.leading_proton_valid, out, np.nan)
    if name == "fake_alpha_t":
        out = np.where(summary.lepton_valid & summary.leading_hadron_valid, out, np.nan)
    if name.startswith("leading_pion"):
        out = np.where(summary.leading_pion_valid, out, np.nan)
    return np.asarray(out, dtype=np.float64)


__all__ = [
    "MOCKEXP_NOMINAL_THRESHOLDS",
    "compute_event_observable",
    "initial_lepton_p4",
    "observables_from_arrays",
    "projectile_energy_from_initial_arrays",
]
