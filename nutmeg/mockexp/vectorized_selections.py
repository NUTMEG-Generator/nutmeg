"""Vectorized parity implementation of mockexp event summaries.

This path exists for repeated detector-response evaluations over large event
tables.  It must remain numerically identical to ``compute_event_summary``;
the scalar implementation remains the readable reference contract.
"""

from __future__ import annotations

import numpy as np

from . import pdg
from .event_table import EventData
from .kinematics import invariant_mass, p_mag, pt
from .schema import Thresholds
from .selections import EventSummary


def _grouped_leading_rows(
    event_index: np.ndarray,
    momentum: np.ndarray,
    mask: np.ndarray,
    n_events: int,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = np.flatnonzero(mask)
    row = np.full(n_events, -1, dtype=np.int64)
    valid = np.zeros(n_events, dtype=np.bool_)
    if not candidates.size:
        return row, valid
    order = np.lexsort((-momentum[candidates], event_index[candidates]))
    ranked = candidates[order]
    ranked_events = event_index[ranked]
    first = np.r_[True, ranked_events[1:] != ranked_events[:-1]]
    chosen = ranked[first]
    chosen_events = event_index[chosen]
    row[chosen_events] = chosen
    valid[chosen_events] = True
    return row, valid


def _count(event_index: np.ndarray, mask: np.ndarray, n_events: int) -> np.ndarray:
    return np.bincount(event_index[mask], minlength=n_events).astype(np.int64, copy=False)


def _sum(event_index: np.ndarray, values: np.ndarray, mask: np.ndarray, n_events: int) -> np.ndarray:
    return np.bincount(
        event_index[mask], weights=values[mask], minlength=n_events
    ).astype(np.float64, copy=False)


def compute_event_summary_vectorized(
    data: EventData,
    thresholds: Thresholds | None = None,
    *,
    allow_any_charged_lepton_anchor: bool = False,
) -> EventSummary:
    thresholds = thresholds or Thresholds()
    n = data.n_events
    event_index = np.asarray(data.particles.get("event_index", []), dtype=np.int64)
    particle_pdgs = np.asarray(data.particles.get("pdg", []), dtype=np.int64)
    if particle_pdgs.size:
        p4 = np.stack(
            [
                np.asarray(data.particles[key], dtype=np.float64)
                for key in ("E", "px", "py", "pz")
            ],
            axis=-1,
        )
        momentum = p_mag(p4[:, 1:4])
    else:
        p4 = np.empty((0, 4), dtype=np.float64)
        momentum = np.empty(0, dtype=np.float64)

    abs_pdg = np.abs(particle_pdgs)
    charged_lepton = np.isin(abs_pdg, (11, 13, 15))
    projectile = np.asarray(data.events.get("projectile_pdg", np.zeros(n)), dtype=np.int64)
    desired = np.zeros(n, dtype=np.int64)
    for value in np.unique(projectile):
        mapped = pdg.charged_lepton_for_projectile(int(value))
        if mapped is not None:
            desired[projectile == value] = int(mapped)
    # The scalar reference treats an unmapped projectile (for example a tau
    # neutrino) as accepting any charged-lepton anchor.  Preserve that exact
    # historical behavior rather than comparing the PDG against the zero
    # sentinel used in ``desired``.
    desired_for_particle = desired[event_index]
    desired_mask = charged_lepton & (
        (desired_for_particle == 0) | (particle_pdgs == desired_for_particle)
    )
    lepton_row, desired_present = _grouped_leading_rows(
        event_index,
        momentum,
        desired_mask,
        n,
    )
    desired_momentum = np.full(n, -np.inf, dtype=np.float64)
    desired_momentum[desired_present] = momentum[lepton_row[desired_present]]
    lepton_valid = desired_present & (desired_momentum >= thresholds.lepton_momentum_min)
    if allow_any_charged_lepton_anchor:
        missing_event = ~desired_present
        fallback_mask = charged_lepton & missing_event[event_index]
        fallback_row, fallback_present = _grouped_leading_rows(
            event_index,
            momentum,
            fallback_mask,
            n,
        )
        fallback_momentum = np.full(n, -np.inf, dtype=np.float64)
        fallback_momentum[fallback_present] = momentum[fallback_row[fallback_present]]
        fallback_valid = fallback_present & (
            fallback_momentum >= thresholds.lepton_momentum_min
        )
        use = missing_event & fallback_valid
        lepton_row[use] = fallback_row[use]
        lepton_valid |= fallback_valid

    # These predicates intentionally mirror mockexp.pdg's historical scalar
    # contract, which classifies nucleons and pi0 by absolute PDG.  This also
    # covers the rare negative-PDG rows present in the accepted calibration
    # shard and is required for exact parity with stored mockexp targets.
    proton = abs_pdg == 2212
    neutron = abs_pdg == 2112
    charged_pion = np.isin(particle_pdgs, (-211, 211))
    neutral_pion = abs_pdg == 111
    pion = charged_pion | neutral_pion
    photon = particle_pdgs == 22
    kaon = np.isin(abs_pdg, (130, 310, 311, 321))
    proton_visible = proton & (momentum >= thresholds.proton_momentum_min)
    neutron_visible = neutron & (momentum >= thresholds.neutron_momentum_min)
    pion_visible = pion & (momentum >= thresholds.pion_momentum_min)
    photon_visible = photon & (p4[:, 0] >= thresholds.photon_energy_min)
    hadron_candidate = proton_visible | neutron_visible | pion_visible | (kaon & (momentum > 0))

    leading_proton_row, leading_proton_valid = _grouped_leading_rows(
        event_index, momentum, proton_visible, n
    )
    leading_pion_row, leading_pion_valid = _grouped_leading_rows(
        event_index, momentum, pion_visible, n
    )
    leading_hadron_row, leading_hadron_valid = _grouped_leading_rows(
        event_index, momentum, hadron_candidate, n
    )

    def selected_p4(rows: np.ndarray, valid: np.ndarray) -> np.ndarray:
        output = np.full((n, 4), np.nan, dtype=np.float64)
        output[valid] = p4[rows[valid]]
        return output

    lepton_p4 = selected_p4(lepton_row, lepton_valid)
    leading_proton_p4 = selected_p4(leading_proton_row, leading_proton_valid)
    leading_pion_p4 = selected_p4(leading_pion_row, leading_pion_valid)
    leading_hadron_p4 = selected_p4(leading_hadron_row, leading_hadron_valid)
    lepton_pdg = np.zeros(n, dtype=np.int64)
    lepton_pdg[lepton_valid] = particle_pdgs[lepton_row[lepton_valid]]
    leading_pion_pdg = np.zeros(n, dtype=np.int64)
    leading_pion_pdg[leading_pion_valid] = particle_pdgs[leading_pion_row[leading_pion_valid]]
    leading_hadron_pdg = np.zeros(n, dtype=np.int64)
    leading_hadron_pdg[leading_hadron_valid] = particle_pdgs[
        leading_hadron_row[leading_hadron_valid]
    ]

    counts = {
        "N_p_above_threshold": _count(event_index, proton_visible, n),
        "N_n_above_threshold": _count(event_index, neutron_visible, n),
        "N_pi_plus_above_threshold": _count(
            event_index, (particle_pdgs == 211) & pion_visible, n
        ),
        "N_pi_minus_above_threshold": _count(
            event_index, (particle_pdgs == -211) & pion_visible, n
        ),
        "N_pi0_above_threshold": _count(event_index, neutral_pion & pion_visible, n),
        "N_pi_charged_above_threshold": _count(event_index, charged_pion & pion_visible, n),
        "N_pi_total_above_threshold": _count(event_index, pion_visible, n),
        "N_gamma_above_threshold": _count(event_index, photon_visible, n),
        "N_charged_lepton": _count(event_index, charged_lepton, n),
        "N_muon": _count(event_index, abs_pdg == 13, n),
        "N_electron": _count(event_index, abs_pdg == 11, n),
        "N_kaon": _count(event_index, kaon, n),
    }

    masses = np.zeros(particle_pdgs.size, dtype=np.float64)
    for value in np.unique(particle_pdgs):
        masses[particle_pdgs == value] = pdg.particle_mass_gev(int(value))
    proton_kinetic = np.maximum(p4[:, 0] - masses, 0.0)
    charged_pion_kinetic = np.maximum(p4[:, 0] - masses, 0.0)
    e_available = (
        _sum(event_index, proton_kinetic, proton_visible, n)
        + _sum(event_index, charged_pion_kinetic, charged_pion & pion_visible, n)
        + _sum(event_index, p4[:, 0], neutral_pion & pion_visible, n)
        + _sum(event_index, p4[:, 0], photon_visible, n)
    )
    photon_energy_sum = _sum(event_index, p4[:, 0], photon_visible, n)
    visible = proton_visible | (charged_pion & pion_visible) | (neutral_pion & pion_visible) | photon_visible
    visible_sum = np.stack(
        [_sum(event_index, p4[:, column], visible, n) for column in range(4)], axis=-1
    )
    hadronic_pt = pt(visible_sum[:, 1:3])
    missing_pt = hadronic_pt.copy()
    e_visible = e_available + np.where(lepton_valid, lepton_p4[:, 0], 0.0)
    hadronic_mass = invariant_mass(visible_sum)
    hadronic_mass = np.where(_count(event_index, visible, n) > 0, hadronic_mass, np.nan)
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
        hadronic_invariant_mass_visible=hadronic_mass,
    )
