"""Semantic registry for event-level mock-experiment observables.

The registry does not duplicate the numerical implementations in
``observables.compute_observable``.  It gives every public observable name a
stable canonical identity and records the event-level quantities on which that
identity depends.  Exact aliases are canonicalized before evaluation, so two
measurements that claim the same observable cannot drift through separate code
paths.

Measurement-level relationships (aliases, marginals, and coarsenings) still
have to be proven from compiled event-to-bin maps: matching names alone are not
enough when selections, thresholds, bin edges, or flow policies differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

OBSERVABLE_REGISTRY_FORMAT = "mockexp_observable_registry_v1"


@dataclass(frozen=True)
class ObservableDefinition:
    name: str
    canonical_name: str
    dependencies: tuple[str, ...]
    validity: tuple[str, ...] = ()
    exact_alias_of: str | None = None
    version: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "canonical_name": self.canonical_name,
            "dependencies": list(self.dependencies),
            "validity": list(self.validity),
            "exact_alias_of": self.exact_alias_of,
            "version": int(self.version),
        }


def _definition(
    name: str,
    dependencies: Iterable[str],
    *,
    validity: Iterable[str] = (),
) -> ObservableDefinition:
    return ObservableDefinition(
        name=name,
        canonical_name=name,
        dependencies=tuple(dependencies),
        validity=tuple(validity),
    )


_CANONICAL = (
    _definition("lepton_momentum", ("summary.lepton_p4",), validity=("summary.lepton_valid",)),
    _definition("lepton_cos_theta", ("summary.lepton_p4",), validity=("summary.lepton_valid",)),
    _definition("lepton_theta", ("summary.lepton_p4",), validity=("summary.lepton_valid",)),
    _definition("lepton_theta_deg", ("summary.lepton_p4",), validity=("summary.lepton_valid",)),
    _definition("lepton_energy", ("summary.lepton_p4",), validity=("summary.lepton_valid",)),
    _definition("projectile_energy", ("events.projectile_p4",)),
    _definition(
        "lepton_kinetic_energy",
        ("summary.lepton_p4", "summary.lepton_pdg"),
        validity=("summary.lepton_valid",),
    ),
    _definition(
        "q2_leptonic",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
    ),
    _definition(
        "omega",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
    ),
    _definition(
        "q3",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
    ),
    _definition(
        "w_leptonic",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
    ),
    _definition(
        "x_bjorken",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
    ),
    _definition(
        "y",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
    ),
    _definition(
        "leading_proton_momentum",
        ("summary.leading_proton_p4",),
        validity=("summary.leading_proton_valid",),
    ),
    _definition(
        "leading_proton_cos_theta",
        ("summary.leading_proton_p4",),
        validity=("summary.leading_proton_valid",),
    ),
    _definition(
        "leading_p_theta_deg",
        ("summary.leading_proton_p4",),
        validity=("summary.leading_proton_valid",),
    ),
    _definition(
        "leading_proton_kinetic_energy",
        ("summary.leading_proton_p4",),
        validity=("summary.leading_proton_valid",),
    ),
    _definition(
        "leading_pion_momentum",
        ("summary.leading_pion_p4",),
        validity=("summary.leading_pion_valid",),
    ),
    _definition(
        "leading_pion_cos_theta",
        ("summary.leading_pion_p4",),
        validity=("summary.leading_pion_valid",),
    ),
    _definition(
        "leading_pion_kinetic_energy",
        ("summary.leading_pion_p4", "summary.leading_pion_pdg"),
        validity=("summary.leading_pion_valid",),
    ),
    _definition(
        "delta_pt",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
    ),
    _definition(
        "delta_phi_t",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
    ),
    _definition(
        "delta_alpha_t",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
    ),
    _definition(
        "fake_alpha_t",
        ("summary.lepton_p4", "summary.leading_hadron_p4"),
        validity=("summary.lepton_valid", "summary.leading_hadron_valid"),
    ),
    _definition("e_available", ("summary.e_available",)),
    _definition("e_visible", ("summary.e_visible",)),
    _definition("hadronic_pt", ("summary.hadronic_pt",)),
    _definition("missing_pt", ("summary.missing_pt",)),
    _definition(
        "hadronic_invariant_mass_visible",
        ("summary.hadronic_invariant_mass_visible",),
    ),
    _definition("photon_energy_sum", ("summary.photon_energy_sum",)),
    _definition("remnant_momentum", ("events.remnant_p3",)),
    _definition("remnant_excitation", ("events.remnant_excitation",)),
    _definition(
        "missing_mass_proxy",
        ("events.projectile_p4", "events.target_A", "summary.e_visible", "summary.missing_pt"),
    ),
    _definition(
        "missing_energy_proxy",
        ("events.projectile_p4", "events.target_A", "summary.e_visible"),
    ),
    _definition("n_protons", ("summary.counts.N_p_above_threshold",)),
    _definition("n_neutrons", ("summary.counts.N_n_above_threshold",)),
    _definition("n_pions_total", ("summary.counts.N_pi_total_above_threshold",)),
    _definition("n_pions_charged", ("summary.counts.N_pi_charged_above_threshold",)),
    _definition("n_pi0", ("summary.counts.N_pi0_above_threshold",)),
    _definition("n_gamma", ("summary.counts.N_gamma_above_threshold",)),
    _definition("n_other", ("summary.counts.N_kaon",)),
    _definition(
        "multiplicity",
        (
            "summary.counts.N_p_above_threshold",
            "summary.counts.N_n_above_threshold",
            "summary.counts.N_pi_total_above_threshold",
            "summary.counts.N_gamma_above_threshold",
        ),
    ),
    _definition("topology_category", ("summary.counts.N_pi_total_above_threshold",)),
)


_ALIASES = {
    "muon_momentum": "lepton_momentum",
    "lepton_p": "lepton_momentum",
    "incoming_lepton_energy": "projectile_energy",
    "beam_energy": "projectile_energy",
    "Q2": "q2_leptonic",
    "electron_q2": "q2_leptonic",
    "electron_omega": "omega",
    "electron_q3": "q3",
    "q": "q3",
    "electron_w": "w_leptonic",
    "x": "x_bjorken",
    "electron_scattered_energy": "lepton_energy",
    "electron_scattered_angle": "lepton_theta",
    # The v0 pN proxy is deliberately the transverse-imbalance magnitude.
    "pn_proxy": "delta_pt",
    "h_visible_E": "e_available",
    "missing_momentum": "missing_pt",
    "scalar_sum_hadron_momentum": "hadronic_pt",
    "missing_energy": "missing_energy_proxy",
}


OBSERVABLE_REGISTRY: dict[str, ObservableDefinition] = {
    definition.name: definition for definition in _CANONICAL
}
for _alias, _canonical_name in _ALIASES.items():
    _canonical_definition = OBSERVABLE_REGISTRY[_canonical_name]
    OBSERVABLE_REGISTRY[_alias] = ObservableDefinition(
        name=_alias,
        canonical_name=_canonical_name,
        dependencies=_canonical_definition.dependencies,
        validity=_canonical_definition.validity,
        exact_alias_of=_canonical_name,
        version=_canonical_definition.version,
    )


def get_observable_definition(name: str) -> ObservableDefinition:
    try:
        return OBSERVABLE_REGISTRY[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown observable name: {name}") from exc


def canonical_observable_name(name: str) -> str:
    return get_observable_definition(name).canonical_name


def observable_registry_payload() -> dict[str, object]:
    return {
        "format": OBSERVABLE_REGISTRY_FORMAT,
        "observables": [
            OBSERVABLE_REGISTRY[name].to_dict() for name in sorted(OBSERVABLE_REGISTRY)
        ],
    }
