from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

from .observables import observable_unit
from .schema import (
    CutSpec,
    MeasurementSpec,
    NormalizationSpec,
    ObservableSpec,
    SelectionSpec,
    SplitName,
    Thresholds,
    UncertaintySpec,
)


def _linear_bins(start: float, stop: float, n_bins: int) -> list[float]:
    return [float(start + (stop - start) * i / n_bins) for i in range(n_bins + 1)]


DEFAULT_BINS = {
    "projectile_energy": _linear_bins(0.5, 9.0, 256),
    "incoming_lepton_energy": _linear_bins(0.5, 9.0, 256),
    "beam_energy": _linear_bins(0.5, 9.0, 256),
    "lepton_momentum": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0],
    "lepton_p": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0],
    "lepton_cos_theta": [-1.0, -0.5, 0.0, 0.3, 0.6, 0.75, 0.85, 0.93, 1.0],
    "lepton_theta": [0.0, 0.35, 0.7, 1.05, 1.4, 1.75, 2.1, 2.6, 3.14159265],
    "lepton_theta_deg": [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 70.0, 100.0, 180.0],
    "q2_leptonic": [0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 4.0],
    "Q2": [0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 4.0],
    "omega": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5],
    "q3": [0.0, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2.2, 3.0, 5.0],
    "q": [0.0, 0.2, 0.4, 0.6, 0.9, 1.2, 1.6, 2.2, 3.0, 5.0],
    "x": [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5],
    "y": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9, 1.1],
    "w_leptonic": [0.8, 1.0, 1.1, 1.2, 1.35, 1.6, 2.0, 3.0],
    "leading_proton_momentum": [0.0, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.8, 2.5],
    "leading_proton_cos_theta": [-1.0, -0.3, 0.0, 0.3, 0.6, 0.8, 0.95, 1.0],
    "leading_p_theta_deg": [0.0, 10.0, 20.0, 35.0, 50.0, 70.0, 100.0, 140.0, 180.0],
    "leading_pion_momentum": [0.0, 0.15, 0.25, 0.4, 0.6, 0.8, 1.2, 2.0],
    "leading_pion_cos_theta": [-1.0, -0.3, 0.0, 0.3, 0.6, 0.8, 0.95, 1.0],
    "delta_pt": [0.0, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 0.9, 1.5],
    "delta_phi_t": [0.0, 0.35, 0.7, 1.05, 1.4, 1.75, 2.1, 2.5, 3.14159265],
    "delta_alpha_t": [0.0, 0.35, 0.7, 1.05, 1.4, 1.75, 2.1, 2.5, 3.14159265],
    "fake_alpha_t": [0.0, 0.35, 0.7, 1.05, 1.4, 1.75, 2.1, 2.5, 3.14159265],
    "pn_proxy": [0.0, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 0.9, 1.5],
    "e_available": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5],
    "h_visible_E": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5],
    "e_visible": [0.0, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0],
    "missing_pt": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0],
    "missing_momentum": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0],
    "missing_mass_proxy": [0.0, 0.2, 0.5, 0.8, 1.0, 1.3, 1.8, 2.5, 4.0],
    "missing_energy": [0.0, 5.0, 15.0, 25.0, 35.0, 38.0, 42.0, 50.0],
    "photon_energy_sum": [0.0, 0.03, 0.06, 0.1, 0.2, 0.4, 0.8, 1.5],
    "n_protons": [-0.5, 0.5, 1.5, 2.5, 3.5, 6.5],
    "n_neutrons": [-0.5, 0.5, 1.5, 2.5, 3.5, 6.5],
    "n_pions_total": [-0.5, 0.5, 1.5, 2.5, 3.5, 6.5],
    "n_pions_charged": [-0.5, 0.5, 1.5, 2.5, 3.5, 6.5],
    "n_pi0": [-0.5, 0.5, 1.5, 2.5, 3.5],
    "n_gamma": [-0.5, 0.5, 1.5, 2.5, 3.5, 6.5],
    "n_other": [-0.5, 0.5, 1.5, 2.5, 3.5],
    "multiplicity": [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 9.5],
    "topology_category": [-0.5, 0.5, 1.5, 2.5],
    "electron_scattered_energy": [0.0, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0],
    "electron_scattered_angle": [0.0, 0.15, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5, 3.14159265],
    "electron_omega": [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5],
    "electron_q2": [0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.5, 4.0],
}


def observable(name: str, bins: Sequence[float] | None = None) -> ObservableSpec:
    return ObservableSpec(
        name=name,
        bins=list(DEFAULT_BINS[name] if bins is None else bins),
        unit=observable_unit(name),
        label=name,
    )


def measurement(
    suite_id: str,
    suffix: str,
    split: SplitName,
    signal: str,
    observable_names: Sequence[str],
    *,
    normalization: str = "shape",
    count_measure: str | None = None,
    thresholds: Thresholds | None = None,
    cuts: Sequence[CutSpec] = (),
    uncertainty: UncertaintySpec | None = None,
) -> MeasurementSpec:
    suite_prefix = suite_id.replace("mockexp-", "mockexp").replace("-", "_")
    resolved_count_measure = (
        "event_weight" if normalization == "count" and count_measure is None else (count_measure or "entry")
    )
    norm = NormalizationSpec(
        kind=normalization,  # type: ignore[arg-type]
        count_measure=resolved_count_measure,  # type: ignore[arg-type]
    )
    return MeasurementSpec(
        measurement_id=f"{suite_prefix}_{suffix}",
        suite_id=suite_id,
        split=split,
        support=SelectionSpec(
            signal=signal,
            fiducial_cuts=tuple(cuts),
            thresholds=thresholds or Thresholds(),
        ),
        observables=tuple(observable(name) for name in observable_names),
        normalization=norm,
        uncertainty=uncertainty or UncertaintySpec(),
    )


def total_rate_measurement(
    suite_id: str,
    suffix: str,
    split: SplitName,
    signal: str,
    *,
    uncertainty: UncertaintySpec | None = None,
) -> MeasurementSpec:
    spec = measurement(
        suite_id,
        suffix,
        split,
        signal,
        (),
        normalization="absolute",
        uncertainty=uncertainty,
    )
    return replace(
        spec,
        normalization=NormalizationSpec(kind="absolute", units="arbitrary_weighted_events"),
    )


def build_mockexp_0(uncertainty: UncertaintySpec | None = None) -> list[MeasurementSpec]:
    suite = "mockexp-0-smoke"
    return [
        measurement(
            suite,
            "inclusive_lepton_p_1d",
            "train",
            "inclusive_cc",
            ["lepton_momentum"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "inclusive_lepton_angle_1d",
            "train",
            "inclusive_cc",
            ["lepton_cos_theta"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "topology_pion_count_1d",
            "train",
            "inclusive_cc",
            ["n_pions_total"],
            normalization="count",
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "cc0pi_proton_count_1d",
            "validation",
            "cc0pi",
            ["n_protons"],
            normalization="count",
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "cc1pi_pion_p_1d",
            "holdout",
            "cc1pi",
            ["leading_pion_momentum"],
            uncertainty=uncertainty,
        ),
    ]


def build_mockexp_1(uncertainty: UncertaintySpec | None = None) -> list[MeasurementSpec]:
    suite = "mockexp-1-shape-only"
    rows = [
        (
            "inclusive_cc_muon_p_costheta",
            "train",
            "inclusive_cc",
            ["lepton_momentum", "lepton_cos_theta"],
        ),
        ("inclusive_cc_q2", "train", "inclusive_cc", ["q2_leptonic"]),
        ("inclusive_cc_omega", "train", "inclusive_cc", ["omega"]),
        ("cc0pi_muon_p_costheta", "train", "cc0pi", ["lepton_momentum", "lepton_cos_theta"]),
        ("cc0pi_q2", "train", "cc0pi", ["q2_leptonic"]),
        ("cc0pi_proton_count", "train", "cc0pi", ["n_protons"]),
        ("cc0pi1p_leading_proton_p", "train", "cc0pi1p", ["leading_proton_momentum"]),
        ("cc0pi1p_delta_pt", "train", "cc0pi1p", ["delta_pt"]),
        ("cc0pi1p_delta_alpha_t", "train", "cc0pi1p", ["delta_alpha_t"]),
        ("cc1pi_muon_p_costheta", "train", "cc1pi", ["lepton_momentum", "lepton_cos_theta"]),
        ("cc1pi_pion_p", "train", "cc1pi", ["leading_pion_momentum"]),
        ("cc1pi_pion_costheta", "train", "cc1pi", ["leading_pion_cos_theta"]),
        ("cc1pi_w", "train", "cc1pi", ["w_leptonic"]),
        ("topology_pion_count", "train", "inclusive_cc", ["n_pions_total"]),
        ("topology_proton_count", "train", "inclusive_cc", ["n_protons"]),
        ("inclusive_eavail", "train", "inclusive_cc", ["e_available"]),
        ("inclusive_cc_w", "validation", "inclusive_cc", ["w_leptonic"]),
        ("cc0pi_lepton_q2_omega", "validation", "cc0pi", ["q2_leptonic", "omega"]),
        (
            "cc0pi1p_proton_p_costheta",
            "validation",
            "cc0pi1p",
            ["leading_proton_momentum", "leading_proton_cos_theta"],
        ),
        ("cc1pi_q2", "validation", "cc1pi", ["q2_leptonic"]),
        (
            "cc1pi_pion_p_costheta",
            "validation",
            "cc1pi",
            ["leading_pion_momentum", "leading_pion_cos_theta"],
        ),
        ("inclusive_missing_pt", "validation", "inclusive_cc", ["missing_pt"]),
        ("cc0pi1p_pn_proxy", "holdout", "cc0pi1p", ["pn_proxy"]),
        ("cc0pi_evisible", "holdout", "cc0pi", ["e_visible"]),
        ("cc1pi_muon_p_pion_p", "holdout", "cc1pi", ["lepton_momentum", "leading_pion_momentum"]),
        ("cc1pi_delta_pt_if_proton", "holdout", "cc1piNp", ["delta_pt"]),
        ("photon_rich_rate_shape", "holdout", "photon_rich", ["photon_energy_sum"]),
        ("remnant_or_missing_mass_proxy", "holdout", "inclusive_cc", ["missing_mass_proxy"]),
    ]
    return [
        measurement(suite, suffix, split, signal, observables, uncertainty=uncertainty)
        for suffix, split, signal, observables in rows
    ]


def build_mockexp_2(uncertainty: UncertaintySpec | None = None) -> list[MeasurementSpec]:
    suite = "mockexp-2-shape-plus-rate-anchors"
    specs = [
        replace(
            spec,
            suite_id=suite,
            measurement_id=spec.measurement_id.replace(
                "mockexp1_shape_only", "mockexp2_shape_plus_rate_anchors"
            ),
        )
        for spec in build_mockexp_1(uncertainty)
    ]
    specs.extend(
        [
            total_rate_measurement(
                suite, "inclusive_cc_total_rate", "train", "inclusive_cc", uncertainty=uncertainty
            ),
            total_rate_measurement(
                suite, "cc0pi_total_rate", "train", "cc0pi", uncertainty=uncertainty
            ),
            total_rate_measurement(
                suite, "cc1pi_total_rate", "train", "cc1pi", uncertainty=uncertainty
            ),
            total_rate_measurement(
                suite, "cc_ge2pi_total_rate", "train", "cc_ge2pi", uncertainty=uncertainty
            ),
            measurement(
                suite,
                "topology_category_rates",
                "train",
                "inclusive_cc",
                ["topology_category"],
                normalization="absolute",
                uncertainty=uncertainty,
            ),
            measurement(
                suite,
                "inclusive_cc_q2_abs",
                "train",
                "inclusive_cc",
                ["q2_leptonic"],
                normalization="absolute",
                uncertainty=uncertainty,
            ),
            measurement(
                suite,
                "cc0pi_q2_abs",
                "train",
                "cc0pi",
                ["q2_leptonic"],
                normalization="absolute",
                uncertainty=uncertainty,
            ),
            measurement(
                suite,
                "cc1pi_w_abs",
                "train",
                "cc1pi",
                ["w_leptonic"],
                normalization="absolute",
                uncertainty=uncertainty,
            ),
        ]
    )
    return specs


def build_mockexp_3(uncertainty: UncertaintySpec | None = None) -> list[MeasurementSpec]:
    suite = "mockexp-3-multi-support"
    low_p = Thresholds(proton_momentum_min=0.30)
    nominal = Thresholds(proton_momentum_min=0.45)
    high_p = Thresholds(proton_momentum_min=0.60)
    low_pi = Thresholds(pion_momentum_min=0.10)
    high_pi = Thresholds(pion_momentum_min=0.25)
    forward = (CutSpec("lepton_cos_theta", ">=", 0.6),)
    full = (CutSpec("lepton_cos_theta", ">=", -1.0),)
    return [
        measurement(
            suite,
            "cc0pi_proton_count_pthresh_low",
            "train",
            "cc0pi",
            ["n_protons"],
            thresholds=low_p,
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "cc0pi_proton_count_pthresh_nominal",
            "train",
            "cc0pi",
            ["n_protons"],
            thresholds=nominal,
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "cc0pi_proton_count_pthresh_high",
            "validation",
            "cc0pi",
            ["n_protons"],
            thresholds=high_p,
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "cc1pi_pion_p_pithresh_low",
            "train",
            "cc1pi",
            ["leading_pion_momentum"],
            thresholds=low_pi,
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "cc1pi_pion_p_pithresh_high",
            "validation",
            "cc1pi",
            ["leading_pion_momentum"],
            thresholds=high_pi,
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "inclusive_lepton_full_angle",
            "train",
            "inclusive_cc",
            ["lepton_momentum", "lepton_cos_theta"],
            cuts=full,
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "inclusive_lepton_forward",
            "holdout",
            "inclusive_cc",
            ["lepton_momentum", "lepton_cos_theta"],
            cuts=forward,
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "electron_inclusive_eprime_theta",
            "validation",
            "inclusive_e_scattering",
            ["electron_scattered_energy", "electron_scattered_angle"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "electron_q2_omega",
            "holdout",
            "inclusive_e_scattering",
            ["electron_q2", "electron_omega"],
            uncertainty=uncertainty,
        ),
    ]


def build_qe_swap_focus(uncertainty: UncertaintySpec | None = None) -> list[MeasurementSpec]:
    suite = "mockexp-qe-swap-focus"
    suffixes = [
        (
            "inclusive_cc_muon_p_costheta",
            "train",
            "inclusive_cc",
            ["lepton_momentum", "lepton_cos_theta"],
        ),
        ("inclusive_cc_q2", "train", "inclusive_cc", ["q2_leptonic"]),
        ("inclusive_cc_omega", "train", "inclusive_cc", ["omega"]),
        ("cc0pi_muon_p_costheta", "train", "cc0pi", ["lepton_momentum", "lepton_cos_theta"]),
        ("cc0pi_q2", "train", "cc0pi", ["q2_leptonic"]),
        ("cc0pi_proton_count", "train", "cc0pi", ["n_protons"]),
        ("cc0pi1p_leading_proton_p", "train", "cc0pi1p", ["leading_proton_momentum"]),
        ("cc0pi1p_delta_pt", "train", "cc0pi1p", ["delta_pt"]),
        ("cc0pi1p_delta_alpha_t", "train", "cc0pi1p", ["delta_alpha_t"]),
        (
            "cc0pi1p_leading_proton_p_costheta",
            "validation",
            "cc0pi1p",
            ["leading_proton_momentum", "leading_proton_cos_theta"],
        ),
        ("cc0pi1p_pn_proxy", "holdout", "cc0pi1p", ["pn_proxy"]),
        ("cc0pi_eavailable", "holdout", "cc0pi", ["e_available"]),
        ("missing_pt", "holdout", "inclusive_cc", ["missing_pt"]),
    ]
    return [
        measurement(suite, suffix, split, signal, obs, uncertainty=uncertainty)
        for suffix, split, signal, obs in suffixes
    ]


def build_resonance_off_focus(uncertainty: UncertaintySpec | None = None) -> list[MeasurementSpec]:
    suite = "mockexp-resonance-off-focus"
    suffixes = [
        (
            "inclusive_cc_muon_p_costheta",
            "train",
            "inclusive_cc",
            ["lepton_momentum", "lepton_cos_theta"],
        ),
        ("topology_pion_count", "train", "inclusive_cc", ["n_pions_total"]),
        ("cc1pi_muon_p_costheta", "train", "cc1pi", ["lepton_momentum", "lepton_cos_theta"]),
        ("cc1pi_pion_p", "train", "cc1pi", ["leading_pion_momentum"]),
        ("cc1pi_pion_costheta", "train", "cc1pi", ["leading_pion_cos_theta"]),
        ("cc1pi_w", "train", "cc1pi", ["w_leptonic"]),
        ("cc1pi_q2", "train", "cc1pi", ["q2_leptonic"]),
        ("cc0pi_muon_p_costheta", "train", "cc0pi", ["lepton_momentum", "lepton_cos_theta"]),
        ("inclusive_eavailable", "train", "inclusive_cc", ["e_available"]),
        ("photon_rich_energy_sum", "train", "photon_rich", ["photon_energy_sum"]),
        ("cc1pi_muon_p_pion_p", "holdout", "cc1pi", ["lepton_momentum", "leading_pion_momentum"]),
        (
            "cc1pi_pion_p_costheta",
            "holdout",
            "cc1pi",
            ["leading_pion_momentum", "leading_pion_cos_theta"],
        ),
        ("cc1pi_with_proton_delta_pt", "holdout", "cc1piNp", ["delta_pt"]),
        ("neutron_rich_side_effect", "holdout", "neutron_rich", ["n_neutrons"]),
    ]
    specs = [
        measurement(suite, suffix, split, signal, obs, uncertainty=uncertainty)
        for suffix, split, signal, obs in suffixes
    ]
    specs.append(
        total_rate_measurement(suite, "cc1pi_total_rate", "train", "cc1pi", uncertainty=uncertainty)
    )
    return specs


def build_compact_score_focus(uncertainty: UncertaintySpec | None = None) -> list[MeasurementSpec]:
    suite = "mockexp-compact-score-focus"
    specs = [
        total_rate_measurement(
            suite, "cc0pi1p_total_rate", "train", "cc0pi1p", uncertainty=uncertainty
        ),
        total_rate_measurement(
            suite, "cc0pi_total_rate", "train", "cc0pi", uncertainty=uncertainty
        ),
        total_rate_measurement(
            suite, "cc1pi_total_rate", "train", "cc1pi", uncertainty=uncertainty
        ),
        total_rate_measurement(
            suite, "cc_ge2pi_total_rate", "train", "cc_ge2pi", uncertainty=uncertainty
        ),
        total_rate_measurement(
            suite, "photon_rich_total_rate", "train", "photon_rich", uncertainty=uncertainty
        ),
        total_rate_measurement(
            suite, "neutron_rich_total_rate", "train", "neutron_rich", uncertainty=uncertainty
        ),
        total_rate_measurement(
            suite, "qe_like_proxy_total_rate", "train", "qe_like_proxy", uncertainty=uncertainty
        ),
        measurement(
            suite,
            "topology_pion_count_abs",
            "train",
            "inclusive_cc",
            ["n_pions_total"],
            normalization="absolute",
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "topology_visible_multiplicity_abs",
            "train",
            "inclusive_cc",
            ["multiplicity"],
            normalization="absolute",
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "onep0pi_lepton_p_theta",
            "train",
            "cc0pi1p",
            ["lepton_p", "lepton_theta_deg"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite, "onep0pi_q2_q", "train", "cc0pi1p", ["Q2", "q"], uncertainty=uncertainty
        ),
        measurement(
            suite, "onep0pi_omega_x", "train", "cc0pi1p", ["omega", "x"], uncertainty=uncertainty
        ),
        measurement(suite, "onep0pi_y", "train", "cc0pi1p", ["y"], uncertainty=uncertainty),
        measurement(
            suite,
            "onep0pi_leading_proton_p_theta",
            "train",
            "cc0pi1p",
            ["leading_proton_momentum", "leading_p_theta_deg"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "onep0pi_delta_pt_alpha",
            "train",
            "cc0pi1p",
            ["delta_pt", "delta_alpha_t"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite, "onep0pi_h_visible", "train", "cc0pi1p", ["h_visible_E"], uncertainty=uncertainty
        ),
        measurement(
            suite,
            "onep0pi_missing_energy_momentum",
            "validation",
            "cc0pi1p",
            ["missing_energy", "missing_momentum"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "onep0pi_nucleon_counts",
            "validation",
            "cc0pi1p",
            ["n_protons", "n_neutrons"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "onep0pi_photon_count",
            "holdout",
            "cc0pi1p",
            ["n_gamma"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "cc0piNp_lepton_p_q2",
            "holdout",
            "cc0piNp",
            ["lepton_p", "Q2"],
            uncertainty=uncertainty,
        ),
    ]
    return specs


def build_energy_profile_highres(
    uncertainty: UncertaintySpec | None = None,
) -> list[MeasurementSpec]:
    suite = "mockexp-energy-profile-highres"
    return [
        measurement(
            suite,
            "all_projectile_energy_256",
            "train",
            "all",
            ["projectile_energy"],
            uncertainty=uncertainty,
        )
    ]


def build_global_tki_diagnostic(
    uncertainty: UncertaintySpec | None = None,
) -> list[MeasurementSpec]:
    suite = "mockexp-global-tki-diagnostic"
    return [
        measurement(
            suite,
            "delta_alpha_t",
            "train",
            "all",
            ["delta_alpha_t"],
            uncertainty=uncertainty,
        )
    ]


def build_global_tki_dual_diagnostic(
    uncertainty: UncertaintySpec | None = None,
) -> list[MeasurementSpec]:
    suite = "mockexp-global-tki-dual-diagnostic"
    return [
        measurement(
            suite,
            "delta_pt",
            "train",
            "all",
            ["delta_pt"],
            uncertainty=uncertainty,
        ),
        measurement(
            suite,
            "delta_alpha_t",
            "train",
            "all",
            ["delta_alpha_t"],
            uncertainty=uncertainty,
        ),
    ]


def build_fake_alpha_t_diagnostic(
    uncertainty: UncertaintySpec | None = None,
) -> list[MeasurementSpec]:
    suite = "mockexp-fake-alpha-t-diagnostic"
    return [
        measurement(
            suite,
            "fake_alpha_t",
            "train",
            "all",
            ["fake_alpha_t"],
            uncertainty=uncertainty,
        )
    ]


SUITE_REGISTRY: dict[str, Callable[[UncertaintySpec | None], list[MeasurementSpec]]] = {
    "mockexp-0-smoke": build_mockexp_0,
    "mockexp-1-shape-only": build_mockexp_1,
    "mockexp-2-shape-plus-rate-anchors": build_mockexp_2,
    "mockexp-3-multi-support": build_mockexp_3,
    "mockexp-4-compact-score-focus": build_compact_score_focus,
    "mockexp-compact-score-focus": build_compact_score_focus,
    "mockexp-energy-profile-highres": build_energy_profile_highres,
    "mockexp-fake-alpha-t-diagnostic": build_fake_alpha_t_diagnostic,
    "mockexp-global-tki-diagnostic": build_global_tki_diagnostic,
    "mockexp-global-tki-dual-diagnostic": build_global_tki_dual_diagnostic,
    "mockexp-qe-swap-focus": build_qe_swap_focus,
    "mockexp-resonance-off-focus": build_resonance_off_focus,
}


def build_suites(
    suite_ids: Sequence[str], uncertainty: UncertaintySpec | None = None
) -> list[MeasurementSpec]:
    specs: list[MeasurementSpec] = []
    for suite_id in suite_ids:
        if suite_id not in SUITE_REGISTRY:
            raise ValueError(f"unknown mock experiment suite: {suite_id}")
        specs.extend(SUITE_REGISTRY[suite_id](uncertainty))
    return specs
