"""Unified vectorized particle selection and event-summary engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from nutmeg.physics.kinematics import invariant_mass, p_mag, pt
from nutmeg.physics.nuclear import target_label_from_AZ
from nutmeg.physics.pdg import (
    CHARGED_LEPTON_PDGS,
    KAON_PDGS,
    NEUTRINO_PDGS,
    NEUTRON_PDG,
    PHOTON_PDG,
    PI0_PDG,
    PI_MINUS_PDG,
    PI_PLUS_PDG,
    PROTON_PDG,
    charged_lepton_for_projectile,
)
from nutmeg.physics.registry import masses_for_pdgs_numpy


@dataclass(frozen=True)
class Thresholds:
    proton_momentum_min: float = 0.45
    pion_momentum_min: float = 0.15
    photon_energy_min: float = 0.03
    lepton_momentum_min: float = 0.2
    neutron_momentum_min: float = 0.0

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None = None) -> "Thresholds":
        payload = payload or {}
        values = asdict(cls())
        values.update({key: value for key, value in payload.items() if key in values})
        return cls(**values)

    def to_dict(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class CutSpec:
    variable: str
    op: str
    value: float | int | str | Sequence[float | int | str]
    unit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {"variable": self.variable, "op": self.op, "value": self.value}
        if self.unit is not None:
            out["unit"] = self.unit
        return out


@dataclass(frozen=True)
class SelectionSpec:
    signal: str
    fiducial_cuts: Sequence[CutSpec] = field(default_factory=tuple)
    thresholds: Thresholds = field(default_factory=Thresholds)
    allow_any_charged_lepton_anchor: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "fiducial_cuts": [cut.to_dict() for cut in self.fiducial_cuts],
            "thresholds": self.thresholds.to_dict(),
            "allow_any_charged_lepton_anchor": bool(self.allow_any_charged_lepton_anchor),
        }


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
    data: Any,
    thresholds: Thresholds | None = None,
    *,
    allow_any_charged_lepton_anchor: bool = False,
) -> EventSummary:
    """Vectorized event summary over CSR/flattened EventData using signed PDG rules."""
    thresholds = thresholds or Thresholds()
    n = int(data.n_events)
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

    charged_lepton = np.isin(particle_pdgs, tuple(CHARGED_LEPTON_PDGS))
    projectile = np.asarray(data.events.get("projectile_pdg", np.zeros(n)), dtype=np.int64)
    desired = np.zeros(n, dtype=np.int64)
    for value in np.unique(projectile):
        mapped = charged_lepton_for_projectile(int(value))
        if mapped is not None:
            desired[projectile == value] = int(mapped)

    desired_for_particle = desired[event_index] if event_index.size else np.empty(0, dtype=np.int64)
    desired_mask = charged_lepton & (desired_for_particle != 0) & (particle_pdgs == desired_for_particle)
    lepton_row, desired_present = _grouped_leading_rows(event_index, momentum, desired_mask, n)
    desired_momentum = np.full(n, -np.inf, dtype=np.float64)
    desired_momentum[desired_present] = momentum[lepton_row[desired_present]]
    lepton_valid = desired_present & (desired_momentum >= thresholds.lepton_momentum_min)

    if allow_any_charged_lepton_anchor:
        missing_event = ~desired_present
        fallback_mask = charged_lepton & (
            missing_event[event_index] if event_index.size else np.zeros(0, dtype=bool)
        )
        fallback_row, fallback_present = _grouped_leading_rows(event_index, momentum, fallback_mask, n)
        fallback_momentum = np.full(n, -np.inf, dtype=np.float64)
        fallback_momentum[fallback_present] = momentum[fallback_row[fallback_present]]
        fallback_valid = fallback_present & (fallback_momentum >= thresholds.lepton_momentum_min)
        use = missing_event & fallback_valid
        lepton_row[use] = fallback_row[use]
        lepton_valid |= fallback_valid

    # Strictly signed nucleon predicates: antiprotons (-2212) and antineutrons (-2112)
    # are NOT classified as protons or neutrons.
    proton = particle_pdgs == PROTON_PDG
    neutron = particle_pdgs == NEUTRON_PDG
    charged_pion = (particle_pdgs == PI_PLUS_PDG) | (particle_pdgs == PI_MINUS_PDG)
    neutral_pion = particle_pdgs == PI0_PDG
    pion = charged_pion | neutral_pion
    photon = particle_pdgs == PHOTON_PDG
    kaon = np.isin(particle_pdgs, tuple(KAON_PDGS))

    proton_visible = proton & (momentum >= thresholds.proton_momentum_min)
    neutron_visible = neutron & (momentum >= thresholds.neutron_momentum_min)
    pion_visible = pion & (momentum >= thresholds.pion_momentum_min)
    photon_visible = photon & ((p4[:, 0] if p4.size else np.empty(0)) >= thresholds.photon_energy_min)
    hadron_candidate = proton_visible | neutron_visible | pion_visible | (kaon & (momentum > 0.0))

    leading_proton_row, leading_proton_valid = _grouped_leading_rows(event_index, momentum, proton_visible, n)
    leading_pion_row, leading_pion_valid = _grouped_leading_rows(event_index, momentum, pion_visible, n)
    leading_hadron_row, leading_hadron_valid = _grouped_leading_rows(event_index, momentum, hadron_candidate, n)

    def selected_p4(rows: np.ndarray, valid: np.ndarray) -> np.ndarray:
        output = np.full((n, 4), np.nan, dtype=np.float64)
        if p4.size:
            output[valid] = p4[rows[valid]]
        return output

    lepton_p4 = selected_p4(lepton_row, lepton_valid)
    leading_proton_p4 = selected_p4(leading_proton_row, leading_proton_valid)
    leading_pion_p4 = selected_p4(leading_pion_row, leading_pion_valid)
    leading_hadron_p4 = selected_p4(leading_hadron_row, leading_hadron_valid)
    lepton_pdg = np.zeros(n, dtype=np.int64)
    leading_pion_pdg = np.zeros(n, dtype=np.int64)
    leading_hadron_pdg = np.zeros(n, dtype=np.int64)
    if particle_pdgs.size:
        lepton_pdg[lepton_valid] = particle_pdgs[lepton_row[lepton_valid]]
        leading_pion_pdg[leading_pion_valid] = particle_pdgs[leading_pion_row[leading_pion_valid]]
        leading_hadron_pdg[leading_hadron_valid] = particle_pdgs[leading_hadron_row[leading_hadron_valid]]

    abs_pdg = np.abs(particle_pdgs)
    counts = {
        "N_p_above_threshold": _count(event_index, proton_visible, n),
        "N_n_above_threshold": _count(event_index, neutron_visible, n),
        "N_pi_plus_above_threshold": _count(event_index, (particle_pdgs == PI_PLUS_PDG) & pion_visible, n),
        "N_pi_minus_above_threshold": _count(event_index, (particle_pdgs == PI_MINUS_PDG) & pion_visible, n),
        "N_pi0_above_threshold": _count(event_index, neutral_pion & pion_visible, n),
        "N_pi_charged_above_threshold": _count(event_index, charged_pion & pion_visible, n),
        "N_pi_total_above_threshold": _count(event_index, pion_visible, n),
        "N_gamma_above_threshold": _count(event_index, photon_visible, n),
        "N_charged_lepton": _count(event_index, charged_lepton, n),
        "N_muon": _count(event_index, abs_pdg == 13, n),
        "N_electron": _count(event_index, abs_pdg == 11, n),
        "N_kaon": _count(event_index, kaon, n),
    }

    if particle_pdgs.size:
        masses = masses_for_pdgs_numpy(particle_pdgs)
        kinetic = np.maximum(p4[:, 0] - masses, 0.0)
        e_available = (
            _sum(event_index, kinetic, proton_visible, n)
            + _sum(event_index, kinetic, charged_pion & pion_visible, n)
            + _sum(event_index, p4[:, 0], neutral_pion & pion_visible, n)
            + _sum(event_index, p4[:, 0], photon_visible, n)
        )
        photon_energy_sum = _sum(event_index, p4[:, 0], photon_visible, n)
        visible = proton_visible | (charged_pion & pion_visible) | (neutral_pion & pion_visible) | photon_visible
        visible_sum = np.stack([_sum(event_index, p4[:, col], visible, n) for col in range(4)], axis=-1)
        hadronic_pt = pt(visible_sum[:, 1:3])
        missing_pt = hadronic_pt.copy()
        hadronic_mass = np.where(_count(event_index, visible, n) > 0, invariant_mass(visible_sum), np.nan)
    else:
        e_available = np.zeros(n, dtype=np.float64)
        photon_energy_sum = np.zeros(n, dtype=np.float64)
        hadronic_pt = np.zeros(n, dtype=np.float64)
        missing_pt = np.zeros(n, dtype=np.float64)
        hadronic_mass = np.full(n, np.nan, dtype=np.float64)

    e_visible = e_available + np.where(lepton_valid, lepton_p4[:, 0], 0.0)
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


def compute_event_summary(
    data: Any,
    thresholds: Thresholds | None = None,
    *,
    allow_any_charged_lepton_anchor: bool = False,
) -> EventSummary:
    """Default event-summary entrypoint (delegates to the fast vectorized engine)."""
    return compute_event_summary_vectorized(
        data,
        thresholds=thresholds,
        allow_any_charged_lepton_anchor=allow_any_charged_lepton_anchor,
    )


def signal_mask(data: Any, summary: EventSummary, signal: str) -> np.ndarray:
    signal = str(signal)
    projectile = np.asarray(data.events.get("projectile_pdg", np.zeros(data.n_events)), dtype=np.int64)
    neutrino_projectile = np.isin(projectile, tuple(NEUTRINO_PDGS))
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


def apply_cut(data: Any, summary: EventSummary, cut: CutSpec) -> np.ndarray:
    from .extract import compute_event_observable

    values = compute_event_observable(data, summary, cut.variable)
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


def build_selection_mask(data: Any, summary: EventSummary, spec: SelectionSpec) -> np.ndarray:
    mask = signal_mask(data, summary, spec.signal)
    for cut in spec.fiducial_cuts:
        mask &= apply_cut(data, summary, cut)
    return mask


def _match_source_field(
    data: Any,
    column_key: str,
    source_meta_key: str,
    expected: str,
    default_if_none: str = "",
) -> np.ndarray:
    n = int(data.n_events)
    if column_key in data.events:
        return np.asarray(data.events[column_key]) == expected
    source_index = data.events.get("source_index")
    sources = getattr(data, "source_metadata", None) or []
    if source_index is not None and sources:
        matching_ids = [
            idx
            for idx, src in enumerate(sources)
            if str(src.get(source_meta_key) or default_if_none) == expected
        ]
        if not matching_ids:
            return np.zeros(n, dtype=np.bool_)
        if len(matching_ids) == len(sources):
            return np.ones(n, dtype=np.bool_)
        return np.isin(np.asarray(source_index, dtype=np.int32), matching_ids)
    if len(sources) == 1:
        val = str(sources[0].get(source_meta_key) or default_if_none)
        return np.ones(n, dtype=np.bool_) if val == expected else np.zeros(n, dtype=np.bool_)
    return np.zeros(n, dtype=np.bool_)


def _match_target_label(data: Any, expected_label: str) -> np.ndarray:
    if "target_label" in data.events:
        return np.asarray(data.events["target_label"]) == expected_label
    sources = getattr(data, "source_metadata", None) or []
    source_index = data.events.get("source_index")
    # Check if InputSampleSpec overrode target_label at shard level
    if len(sources) == 1 and sources[0].get("target_label_override"):
        return (
            np.ones(data.n_events, dtype=np.bool_)
            if str(sources[0]["target_label_override"]) == expected_label
            else np.zeros(data.n_events, dtype=np.bool_)
        )
    target_A = np.asarray(data.events.get("target_A", np.zeros(data.n_events)), dtype=np.int64)
    target_Z = np.asarray(data.events.get("target_Z", np.zeros(data.n_events)), dtype=np.int64)
    target_pdg = np.asarray(data.events.get("target_pdg", np.zeros(data.n_events)), dtype=np.int64)
    mask = np.zeros(data.n_events, dtype=np.bool_)
    pairs = np.stack((target_A, target_Z, target_pdg), axis=-1)
    for a_val, z_val, pdg_val in np.unique(pairs, axis=0):
        lbl = target_label_from_AZ(int(a_val), int(z_val)) if int(a_val) > 0 else str(int(pdg_val))
        if lbl == expected_label:
            mask |= (target_A == a_val) & (target_Z == z_val) & (target_pdg == pdg_val)
    if source_index is not None and sources:
        for idx, src in enumerate(sources):
            override = src.get("target_label_override")
            if override is not None:
                in_src = np.asarray(source_index, dtype=np.int32) == idx
                mask = np.where(in_src, str(override) == expected_label, mask)
    return mask


def filter_sample_projectile_target_flux(data: Any, spec: Any) -> np.ndarray:
    mask = np.ones(data.n_events, dtype=np.bool_)
    if getattr(spec, "truth_sample_id", None):
        mask &= _match_source_field(data, "sample_id", "sample_id", str(spec.truth_sample_id))
    projectile = dict(getattr(spec, "projectile", {}) or {})
    if projectile.get("pdg") is not None:
        mask &= np.asarray(data.events.get("projectile_pdg"), dtype=np.int64) == int(projectile["pdg"])
    target = dict(getattr(spec, "target", {}) or {})
    if target.get("label") is not None:
        mask &= _match_target_label(data, str(target["label"]))
    if target.get("A") is not None:
        mask &= np.asarray(data.events.get("target_A"), dtype=np.int64) == int(target["A"])
    if target.get("Z") is not None:
        mask &= np.asarray(data.events.get("target_Z"), dtype=np.int64) == int(target["Z"])
    beam = dict(getattr(spec, "beam", {}) or {})
    if beam.get("flux_id") is not None:
        mask &= _match_source_field(
            data, "flux_id", "flux_id", str(beam["flux_id"]), default_if_none="unspecified_flux"
        )
    return mask


__all__ = [
    "CutSpec",
    "EventSummary",
    "SelectionSpec",
    "Thresholds",
    "apply_cut",
    "build_selection_mask",
    "compute_event_summary",
    "compute_event_summary_vectorized",
    "filter_sample_projectile_target_flux",
    "signal_mask",
]
