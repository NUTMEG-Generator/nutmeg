"""Declarative experimental data-release registry & plugin discovery for NUTMEG.

Registers all eight published neutrino cross-section releases uniformly via
:class:`ExperimentalReleasePlugin` with lazy module loading (zero ``uproot``,
``scipy``, or ``torch`` cost on ``import nutmeg.experiments``) and zero ``if/elif``
dispatch chains:

  - ``t2k_nd280_cc0pi_stv``   : T2K ND280 numu CC0pi + >=1p STV on CH (PRD 98, 032003) [bundled]
  - ``t2k_nd280_cc1pi``       : T2K ND280 numu CC1pi+ Adler on CH (PRD 101, 012007) [bundled]
  - ``minerva_le_cc0pi_stv``  : MINERvA LE numu CC0pi + >=1p STV on CH (PRD 101, 092001) [bundled]
  - ``minerva_le_cc1pi``      : MINERvA LE numu CC1pi+/- theta_pi on CH (2017 update) [bundled]
  - ``minerva_le_ccinc``      : MINERvA LE numu CCinc (q_3, E_avail) on CH (PRL 116, 071802) [bundled]
  - ``microboone_cc0pi_np``   : MicroBooNE numu CC0pi Np 183-bin on 40Ar (arXiv:2609.40237)
  - ``microboone_cc_incl``    : MicroBooNE Wire-Cell CC-inclusive 0p/Np 704-bin on 40Ar (PRD 110, 013006)
  - ``microboone_gki_cc1p0pi``: MicroBooNE CC1p0pi GKI on 40Ar (PRD 109, 092007, arXiv:2310.06082)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from nutmeg.experiments.schema import (
    AR40_STOICHIOMETRY,
    C12_NUCLEONS_PER_UNIT,
    C12_PER_NUCLEON_FROM_C12,
    CH_NUCLEONS_PER_UNIT,
    CH_PER_NUCLEON_FROM_C12,
    CH_STOICHIOMETRY,
    H2O_STOICHIOMETRY,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
    CustomExperimentalRelease,
    ExperimentalReleaseInfo,
    ExperimentalReleasePlugin,
    ExperimentalReleaseSpec,
    LoadedExperimentalRelease,
    LoadedRelease,
    ReleasePrediction,
    combine_ch_per_nucleon,
    combine_ch_predictions_and_cov,
    combine_compound_target_per_nucleon,
    load_published_generator_chi2,
    resolve_experimental_data_root,
    resolve_release_subdir,
)

_NON_REDUNDANT_2402_1D: tuple[str, ...] = (
    "0pNp_Emuon",
    "0pNp_CosThetaMu",
    "Kp",
    "CosThetaP",
    "Pmult",
)

_GKI_OBSERVABLES: tuple[str, ...] = (
    "DeltaPn",
    "DeltaAlpha3Dq",
    "DeltaPhi3D",
    "DeltaPnPar",
    "DeltaPnPerp",
    "DeltaPnPerpx",
    "DeltaPnPerpy",
    "SerialDeltaPn_DeltaAlpha3Dq",
    "SerialDeltaAlpha3Dq_DeltaPn",
)

RELEASE_PLUGINS: Dict[str, ExperimentalReleasePlugin] = {}
_RELEASE_ALIASES: Dict[str, str] = {}


def register_release_plugin(plugin: ExperimentalReleasePlugin) -> ExperimentalReleasePlugin:
    """Register an :class:`ExperimentalReleasePlugin` in the declarative release table."""
    RELEASE_PLUGINS[plugin.info.name] = plugin
    _RELEASE_ALIASES[plugin.info.name] = plugin.info.name
    for alias in plugin.aliases:
        _RELEASE_ALIASES[alias] = plugin.info.name
    return plugin


def _register_builtin_plugins() -> None:
    entries = (
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="t2k_nd280_cc0pi_stv",
                experiment="T2K ND280",
                beamline="t2k_nd280_fhc",
                channel="nu14_C12",
                channels=("nu14_C12",),
                target_label="Hydrocarbon (CH)",
                target_stoichiometry=CH_STOICHIOMETRY,
                citation="T2K Collaboration, Phys. Rev. D 98, 032003 (2018), arXiv:1802.05078",
                default_subdir="t2k_nd280_cc0pi_stv_2018",
                observables=("dpt", "dat", "dphit"),
                default_observables=("dpt",),
                units="10^-38 cm^2 / nucleon / unit",
                energy_window_gev=(0.2, 9.0),
                bundled_offline=True,
                notes="Bundled in full (unregularized & regularized covariances + T2K 2016 +250 kA flux).",
            ),
            loader_module="nutmeg.experiments.t2k.cc0pi_stv",
            aliases=("t2k_nd280_stv_2018",),
        ),
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="minerva_le_cc0pi_stv",
                experiment="MINERvA LE",
                beamline="numi_le_fhc",
                channel="nu14_C12",
                channels=("nu14_C12",),
                target_label="Hydrocarbon (CH)",
                target_stoichiometry=CH_STOICHIOMETRY,
                citation="MINERvA Collaboration, PRL 121, 022504 (2018) / PRD 101, 092001 (2020)",
                default_subdir="minerva_le_cc0pi_ch",
                observables=("dpt", "dalphat", "dphit", "pn", "dpTx", "dpTy"),
                default_observables=("dpt",),
                units="10^-38 cm^2 / nucleon / unit",
                energy_window_gev=(0.2, 9.0),
                bundled_offline=True,
                notes="Bundled in full (updated PRD 101 & PRL 121 releases + NuMI LE FHC flux).",
            ),
            loader_module="nutmeg.experiments.minerva.cc0pi_stv",
            aliases=("minerva_le_cc0pi_ch", "minerva_le_stv_ch"),
        ),
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="microboone_cc0pi_np",
                experiment="MicroBooNE (CC0pi Np)",
                beamline="bnb_fhc",
                channel="nu14_Ar40",
                channels=("nu14_Ar40",),
                target_label="Liquid Argon (Ar40)",
                target_stoichiometry=AR40_STOICHIOMETRY,
                citation="MicroBooNE Collaboration, arXiv:2609.40237 (2026)",
                default_subdir="microboone_2609_40237",
                observables=(
                    "B1:(p_p1,N_p)",
                    "B2:(cos_theta_mup1,N_p)",
                    "B3:(E_avail,N_p)",
                    "B4:(N_p,p_p1)",
                    "B5..B11:(subleading protons)",
                ),
                units="10^-38 cm^2 / Ar40",
                energy_window_gev=(0.11, 9.0),
                bundled_offline=False,
                notes="Operator & BNB flux supported; place DataRelease.root under NUTMEG_DATA_DIR/microboone_2609_40237/.",
            ),
            loader_module="nutmeg.experiments.microboone.cc0pi_np_2609",
            aliases=("microboone_2609_40237",),
        ),
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="microboone_cc_incl",
                experiment="MicroBooNE (CC-inclusive 0p/Np)",
                beamline="bnb_fhc",
                channel="nu14_Ar40",
                channels=("nu14_Ar40",),
                target_label="Liquid Argon (Ar40)",
                target_stoichiometry=AR40_STOICHIOMETRY,
                citation="MicroBooNE Collaboration, Phys. Rev. D 110, 013006 (2024), arXiv:2402.19216",
                default_subdir="microboone_2402_19216",
                observables=_NON_REDUNDANT_2402_1D,
                default_observables=_NON_REDUNDANT_2402_1D,
                units="10^-36 cm^2 / Ar40",
                energy_window_gev=(0.11, 9.0),
                bundled_offline=False,
                notes="14-block / 704-bin Wire-Cell evaluator; place cov.txt and Ac.txt in NUTMEG_DATA_DIR/microboone_2402_19216/.",
            ),
            loader_module="nutmeg.experiments.microboone.ccinc_2402",
            aliases=("microboone_2402_19216",),
        ),
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="microboone_gki_cc1p0pi",
                experiment="MicroBooNE (CC1p0pi GKI)",
                beamline="bnb_fhc",
                channel="nu14_Ar40",
                channels=("nu14_Ar40",),
                target_label="Liquid Argon (Ar40)",
                target_stoichiometry=AR40_STOICHIOMETRY,
                citation="MicroBooNE Collaboration, Phys. Rev. D 109, 092007 (2024), arXiv:2310.06082",
                default_subdir="phase_b_global_tension/microboone_gki_2310",
                observables=_GKI_OBSERVABLES,
                default_observables=("DeltaPn", "DeltaAlpha3Dq", "DeltaPnPar", "DeltaPhi3D"),
                units="10^-38 cm^2 / Ar40 / unit",
                energy_window_gev=(0.11, 9.0),
                bundled_offline=False,
                notes="9 GKI 1D & 2D observables with Wiener-SVD A_C matrices; place DataRelease.root under NUTMEG_DATA_DIR.",
            ),
            loader_module="nutmeg.experiments.microboone.gki_2310",
            aliases=("microboone_gki_2310",),
        ),
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="t2k_nd280_cc1pi",
                experiment="T2K ND280 (CC1pi+)",
                beamline="t2k_nd280_fhc",
                channel="nu14_C12",
                channels=("nu14_C12", "nu14_p"),
                target_label="Hydrocarbon (CH)",
                target_stoichiometry=CH_STOICHIOMETRY,
                citation="T2K Collaboration, Phys. Rev. D 101, 012007 (2020), arXiv:1909.03936",
                default_subdir="phase_b_global_tension/t2k_nd280_cc1pi_1909",
                observables=("theta_adler", "phi_adler", "MomentumPion", "Thetapion", "Thetapimu", "Q2"),
                default_observables=("theta_adler",),
                units="10^-38 cm^2 / nucleon / unit",
                energy_window_gev=(0.2, 9.0),
                bundled_offline=True,
                notes="Bundled in full (Adler angles, pion kinematics & Q^2_rec on CH = C12 + H1).",
            ),
            loader_module="nutmeg.experiments.t2k.cc1pi",
            aliases=("t2k_nd280_cc1pi_1909",),
        ),
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="minerva_le_cc1pi",
                experiment="MINERvA LE (CC1pi+/-)",
                beamline="numi_le_fhc",
                channel="nu14_C12",
                channels=("nu14_C12", "nu14_p"),
                target_label="Hydrocarbon (CH)",
                target_stoichiometry=CH_STOICHIOMETRY,
                citation="MINERvA Collaboration, PRD 92, 092008 (2015) / PRD 94, 052005 (2016) (2017 update)",
                default_subdir="phase_b_global_tension/minerva_cc1pi_2017update",
                observables=("theta_pi",),
                default_observables=("theta_pi",),
                units="10^-38 cm^2 / deg / nucleon",
                energy_window_gev=(0.2, 9.0),
                bundled_offline=True,
                notes="Bundled in full (2017 updated theta_pi release, W_exp < 1.4 GeV + NuMI LE FHC flux).",
            ),
            loader_module="nutmeg.experiments.minerva.cc1pi",
            aliases=("minerva_cc1pi_2017update",),
        ),
        ExperimentalReleasePlugin(
            info=ExperimentalReleaseInfo(
                name="minerva_le_ccinc",
                experiment="MINERvA LE (CCinc q3-Eavail)",
                beamline="numi_le_fhc",
                channel="nu14_C12",
                channels=("nu14_C12", "nu14_p"),
                target_label="Hydrocarbon (CH)",
                target_stoichiometry=CH_STOICHIOMETRY,
                citation="MINERvA Collaboration, PRL 116, 071802 (2016) / PRL 121, 209902 (2018)",
                default_subdir="phase_b_global_tension/minerva_ccinc_q3_eavail_1511",
                observables=("q3_eavail",),
                default_observables=("q3_eavail",),
                units="10^-38 cm^2 / GeV^2 / nucleon",
                energy_window_gev=(2.0, 6.0),
                bundled_offline=True,
                notes="Bundled in full (67 active 2D q_3 x E_avail bins + 2 < E_nu < 6 GeV NuMI LE flux).",
            ),
            loader_module="nutmeg.experiments.minerva.ccinc",
            aliases=("minerva_ccinc_q3_eavail_1511",),
        ),
    )
    for plugin in entries:
        register_release_plugin(plugin)


_register_builtin_plugins()

BUILTIN_RELEASES: Dict[str, ExperimentalReleaseInfo] = {
    name: plugin.info for name, plugin in RELEASE_PLUGINS.items()
}


def list_builtin_releases() -> list[ExperimentalReleaseInfo]:
    """Return metadata for all built-in published experimental releases."""
    return [plugin.info for plugin in RELEASE_PLUGINS.values()]


def get_release_plugin(name: str) -> ExperimentalReleasePlugin:
    """Look up a registered :class:`ExperimentalReleasePlugin` by canonical name or alias."""
    canonical = _RELEASE_ALIASES.get(name)
    if canonical is None:
        known = ", ".join(sorted(RELEASE_PLUGINS))
        raise KeyError(f"Unknown built-in release {name!r}. Known releases: {known}")
    return RELEASE_PLUGINS[canonical]


def describe_release(name: str) -> ExperimentalReleaseInfo:
    """Return :class:`ExperimentalReleaseInfo` metadata for ``name`` (canonical or alias)."""
    return get_release_plugin(name).info


def load_experimental_release(
    release: str | CustomExperimentalRelease,
    *,
    data_root: str | Path | None = None,
    observables: Sequence[str] | None = None,
    e_min_support: float = MODEL_E_MIN_GEV,
    e_max_support: float = MODEL_E_MAX_GEV,
    **kwargs: Any,
) -> LoadedExperimentalRelease:
    """Load any registered built-in release uniformly or wrap a :class:`CustomExperimentalRelease`."""
    if isinstance(release, CustomExperimentalRelease):

        def _predict_custom(
            events: Mapping[str, np.ndarray],
            _mean_sigma_tot_1e38: float,
            weights: Optional[np.ndarray],
            _extra: Optional[Mapping[str, Any]],
        ) -> ReleasePrediction:
            pred = np.asarray(release.observable_fn(events, weights), dtype=np.float64).reshape(-1)
            if release.smearing_matrix is not None:
                pred = release.smearing_matrix @ pred
            n_ev = int(np.asarray(events["final_pdg"]).shape[0]) if "final_pdg" in events else 0
            return ReleasePrediction(pred=pred, n_events=n_ev)

        return LoadedExperimentalRelease(
            name=release.name,
            experiment=release.name,
            beamline=release.beamline,
            channel=release.channel,
            citation=release.citation or "User-supplied experimental release",
            units=release.units,
            observable_names=release.bin_labels or (release.name,),
            data=release.data.copy(),
            covariance=release.covariance.copy(),
            flux_e_lo=release.flux_e_lo.copy(),
            flux_e_hi=release.flux_e_hi.copy(),
            flux_weights=release.flux_weights.copy(),
            backend=release,
            kind="custom",
            _predict_fn=_predict_custom,
        )

    plugin = get_release_plugin(release)
    return plugin.load(
        data_root=data_root,
        observables=observables,
        e_min_support=e_min_support,
        e_max_support=e_max_support,
        **kwargs,
    )


__all__ = [
    "AR40_STOICHIOMETRY",
    "BUILTIN_RELEASES",
    "C12_NUCLEONS_PER_UNIT",
    "C12_PER_NUCLEON_FROM_C12",
    "CH_NUCLEONS_PER_UNIT",
    "CH_PER_NUCLEON_FROM_C12",
    "CH_STOICHIOMETRY",
    "CustomExperimentalRelease",
    "ExperimentalReleaseInfo",
    "ExperimentalReleasePlugin",
    "ExperimentalReleaseSpec",
    "H2O_STOICHIOMETRY",
    "LoadedExperimentalRelease",
    "LoadedRelease",
    "MODEL_E_MAX_GEV",
    "MODEL_E_MIN_GEV",
    "RELEASE_PLUGINS",
    "ReleasePrediction",
    "combine_ch_per_nucleon",
    "combine_ch_predictions_and_cov",
    "combine_compound_target_per_nucleon",
    "describe_release",
    "get_release_plugin",
    "list_builtin_releases",
    "load_experimental_release",
    "load_published_generator_chi2",
    "register_release_plugin",
    "resolve_experimental_data_root",
    "resolve_release_subdir",
]
