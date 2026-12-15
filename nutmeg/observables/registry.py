"""Canonical observable registry, units, aliases, and explicit physics conventions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Literal

from nutmeg.physics.constants import DEFAULT_NUCLEON_MASS_GEV

OBSERVABLE_REGISTRY_FORMAT = "nutmeg_observable_registry_v1"


@dataclass(frozen=True)
class PhysicsConvention:
    """Explicit physics convention parameters for kinematics and TKI extraction."""

    nucleon_mass_GeV: float = DEFAULT_NUCLEON_MASS_GEV
    clamp_q2: bool = True
    tki_units: Literal["rad", "deg"] = "deg"
    tki_min_transverse_norm: float = 1.0e-12
    lepton_ranking: Literal["momentum", "energy"] = "momentum"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DEFAULT_PHYSICS_CONVENTION = PhysicsConvention()


@dataclass(frozen=True)
class ObservableDefinition:
    name: str
    canonical_name: str
    dependencies: tuple[str, ...]
    validity: tuple[str, ...] = ()
    unit: str | None = None
    exact_alias_of: str | None = None
    version: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "canonical_name": self.canonical_name,
            "dependencies": list(self.dependencies),
            "validity": list(self.validity),
            "unit": self.unit,
            "exact_alias_of": self.exact_alias_of,
            "version": int(self.version),
        }


def _definition(
    name: str,
    dependencies: Iterable[str],
    *,
    validity: Iterable[str] = (),
    unit: str | None = None,
) -> ObservableDefinition:
    return ObservableDefinition(
        name=name,
        canonical_name=name,
        dependencies=tuple(dependencies),
        validity=tuple(validity),
        unit=unit,
    )


_CANONICAL: tuple[ObservableDefinition, ...] = (
    _definition("lepton_momentum", ("summary.lepton_p4",), validity=("summary.lepton_valid",), unit="GeV"),
    _definition("lepton_cos_theta", ("summary.lepton_p4",), validity=("summary.lepton_valid",)),
    _definition("lepton_theta", ("summary.lepton_p4",), validity=("summary.lepton_valid",), unit="rad"),
    _definition("lepton_theta_deg", ("summary.lepton_p4",), validity=("summary.lepton_valid",), unit="deg"),
    _definition("lepton_energy", ("summary.lepton_p4",), validity=("summary.lepton_valid",), unit="GeV"),
    _definition("projectile_energy", ("events.projectile_p4",), unit="GeV"),
    _definition(
        "lepton_kinetic_energy",
        ("summary.lepton_p4", "summary.lepton_pdg"),
        validity=("summary.lepton_valid",),
        unit="GeV",
    ),
    _definition(
        "q2_leptonic",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
        unit="GeV2",
    ),
    _definition(
        "omega",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
        unit="GeV",
    ),
    _definition(
        "q3",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
        unit="GeV",
    ),
    _definition(
        "w_leptonic",
        ("events.projectile_p4", "summary.lepton_p4"),
        validity=("summary.lepton_valid",),
        unit="GeV",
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
        unit="GeV",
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
        unit="deg",
    ),
    _definition(
        "leading_proton_kinetic_energy",
        ("summary.leading_proton_p4",),
        validity=("summary.leading_proton_valid",),
        unit="GeV",
    ),
    _definition(
        "leading_pion_momentum",
        ("summary.leading_pion_p4",),
        validity=("summary.leading_pion_valid",),
        unit="GeV",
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
        unit="GeV",
    ),
    _definition(
        "delta_pt",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
        unit="GeV",
    ),
    _definition(
        "delta_phi_t",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
        unit="rad",
    ),
    _definition(
        "delta_alpha_t",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
        unit="rad",
    ),
    _definition(
        "delta_phi_t_deg",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
        unit="deg",
    ),
    _definition(
        "delta_alpha_t_deg",
        ("summary.lepton_p4", "summary.leading_proton_p4"),
        validity=("summary.leading_proton_valid",),
        unit="deg",
    ),
    _definition(
        "fake_alpha_t",
        ("summary.lepton_p4", "summary.leading_hadron_p4"),
        validity=("summary.lepton_valid", "summary.leading_hadron_valid"),
        unit="rad",
    ),
    _definition("e_available", ("summary.e_available",), unit="GeV"),
    _definition("e_visible", ("summary.e_visible",), unit="GeV"),
    _definition("hadronic_pt", ("summary.hadronic_pt",), unit="GeV"),
    _definition("missing_pt", ("summary.missing_pt",), unit="GeV"),
    _definition("hadronic_invariant_mass_visible", ("summary.hadronic_invariant_mass_visible",), unit="GeV"),
    _definition("photon_energy_sum", ("summary.photon_energy_sum",), unit="GeV"),
    _definition("remnant_momentum", ("events.remnant_p3",), unit="GeV"),
    _definition("remnant_excitation", ("events.remnant_excitation",), unit="GeV"),
    _definition(
        "missing_mass_proxy",
        ("events.projectile_p4", "events.target_A", "summary.e_visible", "summary.missing_pt"),
        unit="GeV",
    ),
    _definition(
        "missing_energy_proxy",
        ("events.projectile_p4", "events.target_A", "summary.e_visible"),
        unit="GeV",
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

_ALIASES: dict[str, str] = {
    "muon_momentum": "lepton_momentum",
    "lepton_p": "lepton_momentum",
    "incoming_lepton_energy": "projectile_energy",
    "beam_energy": "projectile_energy",
    "projectile_energy_GeV": "projectile_energy",
    "Q2": "q2_leptonic",
    "electron_q2": "q2_leptonic",
    "electron_omega": "omega",
    "electron_q3": "q3",
    "q": "q3",
    "W_leptonic": "w_leptonic",
    "electron_w": "w_leptonic",
    "x": "x_bjorken",
    "electron_scattered_energy": "lepton_energy",
    "electron_scattered_angle": "lepton_theta",
    "pn_proxy": "delta_pt",
    "delta_pT": "delta_pt",
    "delta_phi_T_deg": "delta_phi_t_deg",
    "delta_alpha_T_deg": "delta_alpha_t_deg",
    "h_visible_E": "e_available",
    "missing_momentum": "missing_pt",
    "scalar_sum_hadron_momentum": "hadronic_pt",
    "missing_energy": "missing_energy_proxy",
}

OBSERVABLE_REGISTRY: dict[str, ObservableDefinition] = {
    definition.name: definition for definition in _CANONICAL
}
for _alias, _canonical_name in _ALIASES.items():
    _canonical_def = OBSERVABLE_REGISTRY[_canonical_name]
    OBSERVABLE_REGISTRY[_alias] = ObservableDefinition(
        name=_alias,
        canonical_name=_canonical_name,
        dependencies=_canonical_def.dependencies,
        validity=_canonical_def.validity,
        unit=_canonical_def.unit,
        exact_alias_of=_canonical_name,
        version=_canonical_def.version,
    )


def get_observable_definition(name: str) -> ObservableDefinition:
    try:
        return OBSERVABLE_REGISTRY[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown observable name: {name}") from exc


def canonical_observable_name(name: str) -> str:
    return get_observable_definition(name).canonical_name


def observable_unit(name: str) -> str | None:
    if str(name) in OBSERVABLE_REGISTRY:
        return OBSERVABLE_REGISTRY[str(name)].unit
    return None


def observable_registry_payload() -> dict[str, object]:
    return {
        "format": OBSERVABLE_REGISTRY_FORMAT,
        "observables": [
            OBSERVABLE_REGISTRY[name].to_dict() for name in sorted(OBSERVABLE_REGISTRY)
        ],
    }


__all__ = [
    "DEFAULT_PHYSICS_CONVENTION",
    "OBSERVABLE_REGISTRY",
    "OBSERVABLE_REGISTRY_FORMAT",
    "ObservableDefinition",
    "PhysicsConvention",
    "canonical_observable_name",
    "get_observable_definition",
    "observable_registry_payload",
    "observable_unit",
]
