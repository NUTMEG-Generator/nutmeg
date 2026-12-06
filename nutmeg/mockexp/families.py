from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from .schema import MeasurementSpec

LEPTONIC_OBSERVABLES = {
    "lepton_momentum",
    "muon_momentum",
    "lepton_p",
    "lepton_cos_theta",
    "lepton_theta",
    "lepton_theta_deg",
    "lepton_energy",
    "lepton_kinetic_energy",
    "q2_leptonic",
    "Q2",
    "omega",
    "q3",
    "q",
    "w_leptonic",
    "x_bjorken",
    "x",
    "y",
    "electron_scattered_energy",
    "electron_scattered_angle",
    "electron_omega",
    "electron_q2",
    "electron_q3",
    "electron_w",
}
TOPOLOGY_OBSERVABLES = {
    "n_protons",
    "n_neutrons",
    "n_pions_total",
    "n_pions_charged",
    "n_pi0",
    "n_gamma",
    "n_other",
    "multiplicity",
    "topology_category",
}
LEADING_HADRON_OBSERVABLES = {
    "leading_proton_momentum",
    "leading_proton_cos_theta",
    "leading_p_theta_deg",
    "leading_pion_momentum",
    "leading_pion_cos_theta",
    "leading_pion_kinetic_energy",
}
TKI_OBSERVABLES = {"delta_pt", "delta_phi_t", "delta_alpha_t", "fake_alpha_t", "pn_proxy"}
VISIBLE_ENERGY_OBSERVABLES = {
    "e_available",
    "h_visible_E",
    "e_visible",
    "hadronic_pt",
    "scalar_sum_hadron_momentum",
    "photon_energy_sum",
    "hadronic_invariant_mass_visible",
}
REMNANT_MISSING_OBSERVABLES = {
    "remnant_momentum",
    "remnant_excitation",
    "missing_mass_proxy",
    "missing_energy_proxy",
    "missing_energy",
    "missing_momentum",
    "missing_pt",
}
BEAM_ENERGY_OBSERVABLES = {
    "projectile_energy",
    "incoming_lepton_energy",
    "beam_energy",
}


def normalize_family_name(name: str) -> str:
    value = str(name).strip()
    if value.startswith("observable_family:"):
        return value
    if value.startswith("tag:") or value.startswith("normalization:"):
        return value
    return f"observable_family:{value}"


def measurement_families_from_parts(
    observable_names: Iterable[str],
    tags: Iterable[str] = (),
    *,
    normalization_kind: str | None = None,
) -> list[str]:
    names = {str(name) for name in observable_names}
    families: set[str] = set()
    if names & LEPTONIC_OBSERVABLES:
        families.add("observable_family:leptonic_kinematics")
    if names & TOPOLOGY_OBSERVABLES:
        families.add("observable_family:topology_counts")
    if names & LEADING_HADRON_OBSERVABLES:
        families.add("observable_family:leading_hadron_kinematics")
    if names & TKI_OBSERVABLES:
        families.add("observable_family:recoil_tki")
    if names & VISIBLE_ENERGY_OBSERVABLES:
        families.add("observable_family:visible_energy")
    if names & REMNANT_MISSING_OBSERVABLES:
        families.add("observable_family:remnant_missing")
    if names & BEAM_ENERGY_OBSERVABLES:
        families.add("observable_family:beam_energy")
    if not names:
        families.add("observable_family:rate_anchor")
    elif not families:
        families.add("observable_family:other")
    for tag in tags:
        value = str(tag).strip()
        if value:
            families.add(f"tag:{value}")
    if normalization_kind:
        families.add(f"normalization:{normalization_kind}")
    return sorted(families)


def measurement_families(spec: MeasurementSpec) -> list[str]:
    return measurement_families_from_parts(
        [observable.name for observable in spec.observables],
        spec.tags,
        normalization_kind=spec.normalization.kind,
    )


def measurement_metadata_families(metadata: Mapping[str, object]) -> list[str]:
    observables = metadata.get("observables") or []
    names: list[str] = []
    if isinstance(observables, Sequence) and not isinstance(observables, (str, bytes)):
        for item in observables:
            if isinstance(item, Mapping):
                name = item.get("name")
                if name is not None:
                    names.append(str(name))
            elif item is not None:
                names.append(str(item))
    tags = metadata.get("tags") or []
    if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
        tags = []
    normalization = metadata.get("normalization") or {}
    normalization_kind = None
    if isinstance(normalization, Mapping):
        raw_kind = normalization.get("kind")
        if raw_kind is not None:
            normalization_kind = str(raw_kind)
    return measurement_families_from_parts(names, [str(tag) for tag in tags], normalization_kind=normalization_kind)
