from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import pdg
from .event_table import EventData
from .kinematics import invariant_mass, p_mag, pt
from .schema import CutSpec, SelectionSpec, Thresholds


@dataclass
class EventSummary:
    thresholds: Thresholds
    lepton_valid: np.ndarray
    lepton_pdg: np.ndarray
    lepton_p4: np.ndarray
    leading_proton_valid: np.ndarray
    leading_proton_p4: np.ndarray
    leading_hadron_valid: np.ndarray
    leading_hadron_p4: np.ndarray
    leading_hadron_pdg: np.ndarray
    leading_pion_valid: np.ndarray
    leading_pion_p4: np.ndarray
    leading_pion_pdg: np.ndarray
    counts: dict[str, np.ndarray]
    e_available: np.ndarray
    e_visible: np.ndarray
    hadronic_pt: np.ndarray
    missing_pt: np.ndarray
    photon_energy_sum: np.ndarray
    hadronic_invariant_mass_visible: np.ndarray


def compute_event_summary(
    data: EventData,
    thresholds: Thresholds | None = None,
    *,
    allow_any_charged_lepton_anchor: bool = False,
) -> EventSummary:
    thresholds = thresholds or Thresholds()
    n = data.n_events
    lepton_valid = np.zeros(n, dtype=np.bool_)
    lepton_pdg = np.zeros(n, dtype=np.int64)
    lepton_p4 = np.full((n, 4), np.nan, dtype=np.float64)
    leading_proton_valid = np.zeros(n, dtype=np.bool_)
    leading_proton_p4 = np.full((n, 4), np.nan, dtype=np.float64)
    leading_hadron_valid = np.zeros(n, dtype=np.bool_)
    leading_hadron_p4 = np.full((n, 4), np.nan, dtype=np.float64)
    leading_hadron_pdg = np.zeros(n, dtype=np.int64)
    leading_pion_valid = np.zeros(n, dtype=np.bool_)
    leading_pion_p4 = np.full((n, 4), np.nan, dtype=np.float64)
    leading_pion_pdg = np.zeros(n, dtype=np.int64)
    count_keys = [
        "N_p_above_threshold",
        "N_n_above_threshold",
        "N_pi_plus_above_threshold",
        "N_pi_minus_above_threshold",
        "N_pi0_above_threshold",
        "N_pi_charged_above_threshold",
        "N_pi_total_above_threshold",
        "N_gamma_above_threshold",
        "N_charged_lepton",
        "N_muon",
        "N_electron",
        "N_kaon",
    ]
    counts = {key: np.zeros(n, dtype=np.int64) for key in count_keys}
    e_available = np.zeros(n, dtype=np.float64)
    e_visible = np.zeros(n, dtype=np.float64)
    hadronic_pt = np.zeros(n, dtype=np.float64)
    missing_pt = np.zeros(n, dtype=np.float64)
    photon_energy_sum = np.zeros(n, dtype=np.float64)
    hadronic_invariant_mass_visible = np.full(n, np.nan, dtype=np.float64)

    event_index = np.asarray(data.particles.get("event_index", []), dtype=np.int64)
    particle_pdgs = np.asarray(data.particles.get("pdg", []), dtype=np.int64)
    p4 = np.stack(
        (
            np.asarray(data.particles.get("E", []), dtype=np.float64),
            np.asarray(data.particles.get("px", []), dtype=np.float64),
            np.asarray(data.particles.get("py", []), dtype=np.float64),
            np.asarray(data.particles.get("pz", []), dtype=np.float64),
        ),
        axis=-1,
    ) if particle_pdgs.size else np.empty((0, 4), dtype=np.float64)
    momentum = p_mag(p4[:, 1:4]) if p4.size else np.empty(0, dtype=np.float64)
    projectile_pdg = np.asarray(data.events.get("projectile_pdg", np.zeros(n)), dtype=np.int64)
    if event_index.size:
        order = np.argsort(event_index, kind="stable")
        sorted_event_index = event_index[order]
        event_ids = np.arange(n, dtype=np.int64)
        starts = np.searchsorted(sorted_event_index, event_ids, side="left")
        ends = np.searchsorted(sorted_event_index, event_ids, side="right")
    else:
        order = np.empty(0, dtype=np.int64)
        starts = np.zeros(n, dtype=np.int64)
        ends = np.zeros(n, dtype=np.int64)

    for i in range(n):
        rows = order[starts[i] : ends[i]]
        if rows.size == 0:
            continue
        row_pdgs = particle_pdgs[rows]
        row_p4 = p4[rows]
        row_p = momentum[rows]
        desired_lepton = pdg.charged_lepton_for_projectile(int(projectile_pdg[i]))
        lepton_rows = [
            local
            for local, value in enumerate(row_pdgs.tolist())
            if pdg.is_charged_lepton(int(value)) and (desired_lepton is None or int(value) == desired_lepton)
        ]
        if not lepton_rows and allow_any_charged_lepton_anchor:
            lepton_rows = [local for local, value in enumerate(row_pdgs.tolist()) if pdg.is_charged_lepton(int(value))]
        if lepton_rows:
            local = int(max(lepton_rows, key=lambda idx: row_p[idx]))
            if row_p[local] >= thresholds.lepton_momentum_min:
                lepton_valid[i] = True
                lepton_pdg[i] = int(row_pdgs[local])
                lepton_p4[i] = row_p4[local]

        visible_hadron_p4 = []
        for local, value in enumerate(row_pdgs.tolist()):
            value = int(value)
            p_value = float(row_p[local])
            if pdg.is_charged_lepton(value):
                counts["N_charged_lepton"][i] += 1
                if pdg.is_muon_or_antimuon(value):
                    counts["N_muon"][i] += 1
                if pdg.is_electron_or_positron(value):
                    counts["N_electron"][i] += 1
                continue
            if pdg.is_proton(value) and p_value >= thresholds.proton_momentum_min:
                if not leading_hadron_valid[i] or p_value > p_mag(leading_hadron_p4[i, 1:4]):
                    leading_hadron_valid[i] = True
                    leading_hadron_p4[i] = row_p4[local]
                    leading_hadron_pdg[i] = value
                counts["N_p_above_threshold"][i] += 1
                kinetic = max(float(row_p4[local, 0]) - pdg.particle_mass_gev(value), 0.0)
                e_available[i] += kinetic
                visible_hadron_p4.append(row_p4[local])
                if not leading_proton_valid[i] or p_value > p_mag(leading_proton_p4[i, 1:4]):
                    leading_proton_valid[i] = True
                    leading_proton_p4[i] = row_p4[local]
            elif pdg.is_neutron(value) and p_value >= thresholds.neutron_momentum_min:
                if not leading_hadron_valid[i] or p_value > p_mag(leading_hadron_p4[i, 1:4]):
                    leading_hadron_valid[i] = True
                    leading_hadron_p4[i] = row_p4[local]
                    leading_hadron_pdg[i] = value
                counts["N_n_above_threshold"][i] += 1
            elif pdg.is_charged_pion(value) and p_value >= thresholds.pion_momentum_min:
                if not leading_hadron_valid[i] or p_value > p_mag(leading_hadron_p4[i, 1:4]):
                    leading_hadron_valid[i] = True
                    leading_hadron_p4[i] = row_p4[local]
                    leading_hadron_pdg[i] = value
                if value == 211:
                    counts["N_pi_plus_above_threshold"][i] += 1
                elif value == -211:
                    counts["N_pi_minus_above_threshold"][i] += 1
                counts["N_pi_charged_above_threshold"][i] += 1
                counts["N_pi_total_above_threshold"][i] += 1
                kinetic = max(float(row_p4[local, 0]) - pdg.particle_mass_gev(value), 0.0)
                e_available[i] += kinetic
                visible_hadron_p4.append(row_p4[local])
                if not leading_pion_valid[i] or p_value > p_mag(leading_pion_p4[i, 1:4]):
                    leading_pion_valid[i] = True
                    leading_pion_p4[i] = row_p4[local]
                    leading_pion_pdg[i] = value
            elif pdg.is_pi0(value) and p_value >= thresholds.pion_momentum_min:
                if not leading_hadron_valid[i] or p_value > p_mag(leading_hadron_p4[i, 1:4]):
                    leading_hadron_valid[i] = True
                    leading_hadron_p4[i] = row_p4[local]
                    leading_hadron_pdg[i] = value
                counts["N_pi0_above_threshold"][i] += 1
                counts["N_pi_total_above_threshold"][i] += 1
                e_available[i] += float(row_p4[local, 0])
                visible_hadron_p4.append(row_p4[local])
                if not leading_pion_valid[i] or p_value > p_mag(leading_pion_p4[i, 1:4]):
                    leading_pion_valid[i] = True
                    leading_pion_p4[i] = row_p4[local]
                    leading_pion_pdg[i] = value
            elif pdg.is_photon(value) and float(row_p4[local, 0]) >= thresholds.photon_energy_min:
                counts["N_gamma_above_threshold"][i] += 1
                photon_energy_sum[i] += float(row_p4[local, 0])
                e_available[i] += float(row_p4[local, 0])
                visible_hadron_p4.append(row_p4[local])
            elif pdg.is_kaon(value):
                if p_value > 0.0 and (
                    not leading_hadron_valid[i] or p_value > p_mag(leading_hadron_p4[i, 1:4])
                ):
                    leading_hadron_valid[i] = True
                    leading_hadron_p4[i] = row_p4[local]
                    leading_hadron_pdg[i] = value
                counts["N_kaon"][i] += 1

        visible = np.asarray(visible_hadron_p4, dtype=np.float64)
        if visible.size:
            vec_sum = np.sum(visible[:, 1:4], axis=0)
            hadronic_pt[i] = float(pt(vec_sum[:2]))
            missing_pt[i] = float(pt(-vec_sum[:2]))
            e_visible[i] = e_available[i] + (float(lepton_p4[i, 0]) if lepton_valid[i] else 0.0)
            hadronic_invariant_mass_visible[i] = float(invariant_mass(np.sum(visible, axis=0)))
        else:
            e_visible[i] = float(lepton_p4[i, 0]) if lepton_valid[i] else 0.0
            missing_pt[i] = 0.0

    return EventSummary(
        thresholds=thresholds,
        lepton_valid=lepton_valid,
        lepton_pdg=lepton_pdg,
        lepton_p4=lepton_p4,
        leading_proton_valid=leading_proton_valid,
        leading_proton_p4=leading_proton_p4,
        leading_hadron_valid=leading_hadron_valid,
        leading_hadron_p4=leading_hadron_p4,
        leading_hadron_pdg=leading_hadron_pdg,
        leading_pion_valid=leading_pion_valid,
        leading_pion_p4=leading_pion_p4,
        leading_pion_pdg=leading_pion_pdg,
        counts=counts,
        e_available=e_available,
        e_visible=e_visible,
        hadronic_pt=hadronic_pt,
        missing_pt=missing_pt,
        photon_energy_sum=photon_energy_sum,
        hadronic_invariant_mass_visible=hadronic_invariant_mass_visible,
    )


def build_selection_mask(data: EventData, summary: EventSummary, spec: SelectionSpec) -> np.ndarray:
    mask = signal_mask(data, summary, spec.signal)
    for cut in spec.fiducial_cuts:
        mask &= apply_cut(data, summary, cut)
    return mask


def signal_mask(data: EventData, summary: EventSummary, signal: str) -> np.ndarray:
    signal = str(signal)
    projectile = np.asarray(data.events.get("projectile_pdg", np.zeros(data.n_events)), dtype=np.int64)
    neutrino_projectile = np.isin(np.abs(projectile), [12, 14, 16])
    electron_projectile = np.abs(projectile) == 11
    inclusive_cc = neutrino_projectile & summary.lepton_valid
    pion_total = summary.counts["N_pi_total_above_threshold"]
    p_count = summary.counts["N_p_above_threshold"]
    pi_plus = summary.counts["N_pi_plus_above_threshold"]
    pi0 = summary.counts["N_pi0_above_threshold"]
    pi_charged = summary.counts["N_pi_charged_above_threshold"]
    gamma = summary.counts["N_gamma_above_threshold"]
    neutron = summary.counts["N_n_above_threshold"]

    masks = {
        "inclusive_cc": inclusive_cc,
        "inclusive_e_scattering": electron_projectile & summary.lepton_valid,
        "cc0pi": inclusive_cc & (pion_total == 0),
        "cc0pi0p": inclusive_cc & (pion_total == 0) & (p_count == 0),
        "cc0pi1p": inclusive_cc & (pion_total == 0) & (p_count == 1),
        "cc0piNp": inclusive_cc & (pion_total == 0) & (p_count >= 1),
        "ccNp": inclusive_cc & (p_count >= 1),
        "cc0piMultip": inclusive_cc & (pion_total == 0) & (p_count >= 2),
        "cc1pi": inclusive_cc & (pion_total == 1),
        "cc1piNp": inclusive_cc & (pion_total == 1) & (p_count >= 1),
        "cc1pip": inclusive_cc & (pi_plus == 1) & (pi0 == 0) & (pi_charged == 1),
        "cc1pi0": inclusive_cc & (pi0 == 1) & (pi_charged == 0),
        "cc_ge2pi": inclusive_cc & (pion_total >= 2),
        "ncpi0_like": (~summary.lepton_valid) & (pi0 >= 1),
        "photon_rich": (gamma >= 2) | (pi0 >= 1),
        "neutron_rich": neutron >= 1,
        "qe_like_proxy": inclusive_cc & (pion_total == 0) & ((p_count == 0) | (p_count == 1)),
        "all": np.ones(data.n_events, dtype=np.bool_),
    }
    if signal not in masks:
        raise ValueError(f"unknown signal category: {signal}")
    return np.asarray(masks[signal], dtype=np.bool_)


def apply_cut(data: EventData, summary: EventSummary, cut: CutSpec) -> np.ndarray:
    from .observables import compute_observable

    values = compute_observable(data, summary, cut.variable)
    op = cut.op
    compare = cut.value
    if op == ">":
        return values > compare
    if op == ">=":
        return values >= compare
    if op == "<":
        return values < compare
    if op == "<=":
        return values <= compare
    if op in {"==", "="}:
        return values == compare
    if op == "!=":
        return values != compare
    if op == "in":
        return np.isin(values, list(compare if isinstance(compare, (list, tuple)) else [compare]))
    raise ValueError(f"unknown cut operator: {op}")


def filter_sample_projectile_target_flux(data: EventData, spec: Any) -> np.ndarray:
    mask = np.ones(data.n_events, dtype=np.bool_)
    if getattr(spec, "truth_sample_id", None):
        mask &= np.asarray(data.events.get("sample_id"), dtype=object) == spec.truth_sample_id
    projectile = dict(getattr(spec, "projectile", {}) or {})
    if projectile.get("pdg") is not None:
        mask &= np.asarray(data.events.get("projectile_pdg"), dtype=np.int64) == int(projectile["pdg"])
    target = dict(getattr(spec, "target", {}) or {})
    if target.get("label") is not None:
        mask &= np.asarray(data.events.get("target_label"), dtype=object) == str(target["label"])
    if target.get("A") is not None:
        mask &= np.asarray(data.events.get("target_A"), dtype=np.int64) == int(target["A"])
    if target.get("Z") is not None:
        mask &= np.asarray(data.events.get("target_Z"), dtype=np.int64) == int(target["Z"])
    beam = dict(getattr(spec, "beam", {}) or {})
    if beam.get("flux_id") is not None:
        mask &= np.asarray(data.events.get("flux_id"), dtype=object) == str(beam["flux_id"])
    return mask
