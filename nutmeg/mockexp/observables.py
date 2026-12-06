from __future__ import annotations

import numpy as np

from .event_table import EventData
from .kinematics import (
    cos_theta,
    delta_alpha_t,
    delta_phi_t,
    delta_pt,
    kinetic_energy,
    p_mag,
    q2_leptonic,
    q3,
    theta,
    w_leptonic,
    x_bjorken,
)
from .observable_registry import canonical_observable_name
from .pdg import particle_mass_gev
from .selections import EventSummary


def initial_lepton_p4(data: EventData) -> np.ndarray:
    n = data.n_events
    energy = np.asarray(
        data.events.get("projectile_E", data.events.get("projectile_energy")), dtype=np.float64
    )
    px = np.asarray(data.events.get("projectile_px", np.zeros(n)), dtype=np.float64)
    py = np.asarray(data.events.get("projectile_py", np.zeros(n)), dtype=np.float64)
    pz = np.asarray(data.events.get("projectile_pz", energy), dtype=np.float64)
    return np.stack((energy, px, py, pz), axis=-1)


def compute_observable(data: EventData, summary: EventSummary, name: str) -> np.ndarray:
    name = canonical_observable_name(str(name))
    n = data.n_events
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
        masses = np.asarray(
            [particle_mass_gev(int(pdg)) for pdg in summary.lepton_pdg], dtype=np.float64
        )
        out = kinetic_energy(lep[:, 0], masses)
    elif name == "q2_leptonic":
        out = q2_leptonic(init, lep)
    elif name == "omega":
        out = init[:, 0] - lep[:, 0]
    elif name == "q3":
        out = q3(init, lep)
    elif name == "w_leptonic":
        out = w_leptonic(init, lep)
    elif name == "x_bjorken":
        out = x_bjorken(q2_leptonic(init, lep), init[:, 0] - lep[:, 0])
    elif name == "y":
        out = (init[:, 0] - lep[:, 0]) / np.clip(init[:, 0], 1.0e-12, None)
    elif name == "leading_proton_momentum":
        out = p_mag(proton[:, 1:4])
    elif name == "leading_proton_cos_theta":
        out = cos_theta(proton[:, 1:4])
    elif name == "leading_p_theta_deg":
        out = np.degrees(theta(proton[:, 1:4]))
    elif name == "leading_proton_kinetic_energy":
        out = kinetic_energy(proton[:, 0], particle_mass_gev(2212))
    elif name == "leading_pion_momentum":
        out = p_mag(pion[:, 1:4])
    elif name == "leading_pion_cos_theta":
        out = cos_theta(pion[:, 1:4])
    elif name == "leading_pion_kinetic_energy":
        masses = np.asarray(
            [particle_mass_gev(int(pdg)) for pdg in summary.leading_pion_pdg], dtype=np.float64
        )
        out = kinetic_energy(pion[:, 0], masses)
    elif name == "delta_pt":
        out = delta_pt(lep, proton)
    elif name == "delta_phi_t":
        out = delta_phi_t(lep, proton)
    elif name == "delta_alpha_t":
        out = delta_alpha_t(lep, proton)
    elif name == "fake_alpha_t":
        out = delta_alpha_t(lep, hadron)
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
        remnant = np.asarray(
            data.events.get("remnant_p3", np.full((n, 3), np.nan)), dtype=np.float64
        )
        out = p_mag(remnant)
    elif name == "remnant_excitation":
        out = np.asarray(
            data.events.get("remnant_excitation", np.full(n, np.nan)), dtype=np.float64
        )
    elif name in {"missing_mass_proxy", "missing_energy_proxy"}:
        out = _missing_proxy(data, summary, init, kind=name)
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
    }:
        out = np.where(summary.leading_proton_valid, out, np.nan)
    if name == "fake_alpha_t":
        out = np.where(summary.lepton_valid & summary.leading_hadron_valid, out, np.nan)
    if name.startswith("leading_pion"):
        out = np.where(summary.leading_pion_valid, out, np.nan)
    return np.asarray(out, dtype=np.float64)


def observable_unit(name: str) -> str | None:
    if name in {
        "lepton_momentum",
        "muon_momentum",
        "lepton_p",
        "lepton_energy",
        "projectile_energy",
        "incoming_lepton_energy",
        "beam_energy",
        "lepton_kinetic_energy",
        "omega",
        "q3",
        "q",
        "w_leptonic",
        "leading_proton_momentum",
        "leading_proton_kinetic_energy",
        "leading_pion_momentum",
        "leading_pion_kinetic_energy",
        "delta_pt",
        "pn_proxy",
        "e_available",
        "e_visible",
        "hadronic_pt",
        "missing_pt",
        "missing_momentum",
        "hadronic_invariant_mass_visible",
        "scalar_sum_hadron_momentum",
        "photon_energy_sum",
        "h_visible_E",
        "remnant_momentum",
        "remnant_excitation",
        "missing_mass_proxy",
        "missing_energy_proxy",
        "missing_energy",
        "electron_scattered_energy",
        "electron_omega",
        "electron_q3",
        "electron_w",
    }:
        return "GeV"
    if name in {"q2_leptonic", "electron_q2", "Q2"}:
        return "GeV2"
    if name in {
        "lepton_theta",
        "delta_phi_t",
        "delta_alpha_t",
        "fake_alpha_t",
        "electron_scattered_angle",
    }:
        return "rad"
    if name in {"lepton_theta_deg", "leading_p_theta_deg"}:
        return "deg"
    return None


def _missing_proxy(
    data: EventData, summary: EventSummary, init: np.ndarray, *, kind: str
) -> np.ndarray:
    # Truth-level visible proxy: initial lepton + target mass minus lepton and
    # visible energy. This is intentionally approximate for v0 mock experiments.
    n = data.n_events
    target_mass = np.asarray(data.events.get("target_A", np.zeros(n)), dtype=np.float64) * 0.939
    missing_energy = init[:, 0] + target_mass - summary.e_visible
    if kind == "missing_energy_proxy":
        return missing_energy
    transverse = summary.missing_pt
    m2 = np.maximum(np.square(missing_energy) - np.square(transverse), 0.0)
    return np.maximum(np.sqrt(m2) - target_mass, 0.0)
