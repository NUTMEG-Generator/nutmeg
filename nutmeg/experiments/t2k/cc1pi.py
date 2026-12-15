"""T2K ND280 numu CC1pi+ Adler-frame evaluator on CH.

Reference:
    T2K Collaboration, Phys. Rev. D 101, 012007 (2020), arXiv:1909.03936.

Supports both filesystem ROOT releases (when ``data_dir`` exists and ``uproot`` is
available) and offline bundled ``nutmeg.experiments.data/t2k_nd280_cc1pi.npz`` tables.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from nutmeg.experiments.kinematics import (
    MUON_PDG,
    PI_PLUS_PDG,
    T2K_CC1PI_EBIND_GEV,
    active_non_remnant_slots,
    bin_1d_strict,
    compute_t2k_adler_angles,
    indicator_from_bin_ids,
    is_lepton_pdg_array,
    is_meson_pdg_array,
)
from nutmeg.experiments.observables import ExternalObservableData
from nutmeg.experiments.schema import (
    CH_PER_NUCLEON_FROM_C12,
    CH_STOICHIOMETRY,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
    ExperimentalReleaseInfo,
    LoadedExperimentalRelease,
    ReleasePrediction,
    block_diag_covs,
    combine_ch_predictions_and_cov,
    load_bundled_npz,
    resolve_release_subdir,
)
from nutmeg.uq.linalg import compute_shared_event_kish_cov
from nutmeg.uq.rate_flux import BinnedFluxSpectrum

T2K_CC1PI_OBSERVABLES: Tuple[str, ...] = (
    "theta_adler",
    "phi_adler",
    "MomentumPion",
    "Thetapion",
    "Thetapimu",
    "Q2",
)

_OBS_SPECS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    (
        "theta_adler",
        "theta_adler.root",
        "Theta_Adler",
        "Theta_AdlerCov",
        r"$\cos\theta_{\mathrm{Adler}}$",
        "1e-38 cm^2 / nucleon",
    ),
    (
        "phi_adler",
        "phi_adler.root",
        "Phi_Adler",
        "Phi_AdlerCov",
        r"$\phi_{\mathrm{Adler}}$ [rad]",
        "1e-38 cm^2 / rad / nucleon",
    ),
    (
        "MomentumPion",
        "MomentumPion.root",
        "Momentum_pion",
        "Momentum_pionCov",
        r"$p_\pi$ [GeV/$c$]",
        "1e-38 cm^2 / (GeV/c) / nucleon",
    ),
    (
        "Thetapion",
        "Thetapion.root",
        "Theta_pion",
        "Theta_pionCov",
        r"$\theta_\pi$ [rad]",
        "1e-38 cm^2 / rad / nucleon",
    ),
    (
        "Thetapimu",
        "Thetapimu.root",
        "Theta (pi,mu) (rads)",
        "Theta (pi,mu) (rads)Cov",
        r"$\theta_{\pi\mu}$ [rad]",
        "1e-38 cm^2 / rad / nucleon",
    ),
    (
        "Q2",
        "Q2.root",
        "Q2",
        "Q2Cov",
        r"$Q^2_{\mathrm{rec}}$ [GeV$^2$]",
        "1e-38 cm^2 / GeV^2 / nucleon",
    ),
)


def select_t2k_nd280_cc1pi_1909(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Select exact T2K ND280 CC1pi+ topology (PRD 101, 012007 / NUISANCE ``isCC1pip_T2K_arxiv1909_03936``)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    active = active_non_remnant_slots(pdg, slot_mask)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)

    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & is_lepton_pdg_array(pdg)
    is_pip = active & (pdg == PI_PLUS_PDG)
    is_meson = active & is_meson_pdg_array(pdg)

    cc1pip_base = (
        (np.sum(is_mu_minus, axis=1) == 1)
        & (np.sum(is_any_lepton, axis=1) == 1)
        & (np.sum(is_pip, axis=1) == 1)
        & (np.sum(is_meson, axis=1) == 1)
    )

    row_idx = np.arange(n_ev, dtype=np.int64)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    pi_slot = np.argmax(np.where(is_pip, pmag, -1.0), axis=1)
    p4_mu = np.where(cc1pip_base[:, None], p4[row_idx, mu_slot], 0.0)
    p4_pi = np.where(cc1pip_base[:, None], p4[row_idx, pi_slot], 0.0)

    kin = compute_t2k_adler_angles(p4_mu, p4_pi, beam_dir=beam_dir, e_bind_gev=T2K_CC1PI_EBIND_GEV)
    mu_hi = cc1pip_base & (kin["p_mu"] > 0.2) & (kin["cos_theta_mu"] > 0.2)
    mask_full_hadronic = mu_hi & (kin["p_pi"] > 0.2) & (kin["cos_theta_pi"] > 0.2) & kin["valid_adler"]
    mask_thetapion = mu_hi & (kin["p_pi"] > 0.2) & (kin["cos_theta_pi"] > 0.0)
    mask_momentumpion = mu_hi & (kin["cos_theta_pi"] > 0.2)

    return {
        "cc1pip_base": cc1pip_base,
        "mask_full_hadronic": mask_full_hadronic,
        "mask_thetapion": mask_thetapion,
        "mask_momentumpion": mask_momentumpion,
        "p4_mu": p4_mu,
        "p4_pi": p4_pi,
        "kinematics": kin,
    }


class T2KND280CC1PiEvaluator:
    """Evaluator for T2K ND280 ``nu_mu CC1pi+`` on CH (PRD 101, 012007 / arXiv:1909.03936)."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        self.data_dir = None if data_dir is None else Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)
        self.observables: Dict[str, ExternalObservableData] = {}

        use_fs = (
            self.data_dir is not None
            and self.data_dir.is_dir()
            and (self.data_dir / "flux.root").is_file()
        )
        if use_fs:
            try:
                import uproot  # noqa: F401
            except Exception:
                use_fs = False

        if use_fs:
            assert self.data_dir is not None
            self._init_from_root(
                self.data_dir,
                e_min_support=e_min_support,
                e_max_support=e_max_support,
            )
        else:
            self._init_from_bundled(
                e_min_support=e_min_support,
                e_max_support=e_max_support,
            )

    def _init_from_root(
        self,
        d: Path,
        *,
        e_min_support: float,
        e_max_support: float,
    ) -> None:
        import uproot

        flux_root = d / "flux.root"
        with uproot.open(flux_root) as rf:
            h = rf["enu_nd280_numu"]
            vals_50mev = np.asarray(h.values(flow=False), dtype=np.float64)
            edges_f = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
        e_lo_f, e_hi_f = edges_f[:-1], edges_f[1:]
        phi_bin_f = vals_50mev * ((e_hi_f - e_lo_f) / 0.05)
        self.flux = BinnedFluxSpectrum.from_binned_flux(
            name="t2k_nd280_cc1pi_fhc_numu",
            beamline="t2k_nd280_fhc",
            e_lo_full=e_lo_f,
            e_hi_full=e_hi_f,
            phi_bin_full=phi_bin_f,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=None,
            source_file=str(flux_root),
        )
        for name, fname, hkey, ckey, label, unit in _OBS_SPECS:
            fpath = d / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"T2K CC1pi+ file not found: {fpath}")
            with uproot.open(fpath) as rf:
                h = rf[hkey]
                vals_1e38 = np.asarray(h.values(flow=False), dtype=np.float64)
                errs_1e38 = np.asarray(h.errors(flow=False), dtype=np.float64)
                edges = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
                cov_1e38 = np.asarray(rf[ckey].values(flow=False), dtype=np.float64)
            self.observables[name] = ExternalObservableData.from_arrays(
                experiment="t2k_nd280_cc1pi_1909",
                name=name,
                label=label,
                unit=unit,
                edges=edges,
                y_data_1e38=vals_1e38,
                err_tot_1e38=errs_1e38,
                cov_tot_1e38=cov_1e38,
                corr_eig_tol=self.corr_eig_tol,
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="prd101_012007",
                source_file=str(fpath),
            )

    def _init_from_bundled(
        self,
        *,
        e_min_support: float,
        e_max_support: float,
    ) -> None:
        z = load_bundled_npz("t2k_nd280_cc1pi.npz")
        src = "bundled://nutmeg.experiments.data/t2k_nd280_cc1pi.npz"
        self.flux = BinnedFluxSpectrum.from_binned_flux(
            name="t2k_nd280_cc1pi_fhc_numu",
            beamline="t2k_nd280_fhc",
            e_lo_full=z["flux_e_lo_full"],
            e_hi_full=z["flux_e_hi_full"],
            phi_bin_full=z["flux_phi_bin_full"],
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=None,
            source_file=src,
        )
        for name, _fname, _hkey, _ckey, label, unit in _OBS_SPECS:
            self.observables[name] = ExternalObservableData.from_arrays(
                experiment="t2k_nd280_cc1pi_1909",
                name=name,
                label=label,
                unit=unit,
                edges=z[f"{name}__edges"],
                y_data_1e38=z[f"{name}__y_data_1e38"],
                err_tot_1e38=z[f"{name}__err_tot_1e38"],
                cov_tot_1e38=z[f"{name}__cov_tot_1e38"],
                corr_eig_tol=self.corr_eig_tol,
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="prd101_012007",
                source_file=src,
            )

    @classmethod
    def load(cls, data_dir: str | Path | None = None, **kwargs: Any) -> "T2KND280CC1PiEvaluator":
        return cls(data_dir, **kwargs)

    @classmethod
    def from_bundled(cls, **kwargs: Any) -> "T2KND280CC1PiEvaluator":
        return cls(None, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return T2K_CC1PI_OBSERVABLES

    def observable(self, name: str) -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Sequence[str] = ("theta_adler",),
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        sel = select_t2k_nd280_cc1pi_1909(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        kin = sel["kinematics"]
        var_and_mask = {
            "theta_adler": (kin["cos_theta_adler"], sel["mask_full_hadronic"]),
            "phi_adler": (kin["phi_adler"], sel["mask_full_hadronic"]),
            "Q2": (kin["q2_rec"], sel["mask_full_hadronic"]),
            "Thetapimu": (kin["theta_pimu_rad"], sel["mask_full_hadronic"]),
            "Thetapion": (kin["theta_pi_rad"], sel["mask_thetapion"]),
            "MomentumPion": (kin["p_pi"], sel["mask_momentumpion"]),
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            vals, mask_o = var_and_mask[oname]
            b_ids = bin_1d_strict(vals, obs.edges, mask_o)
            ind = indicator_from_bin_ids(b_ids, obs.n_bins)
            entry: Dict[str, Any] = {
                "indicator": ind,
                "bin_ids": b_ids,
                "n_signal": int(np.sum(mask_o)),
                "n_in_range": int(np.sum(b_ids >= 0)),
            }
            if compute_kish_cov:
                r_inc, cov_r, ess = compute_shared_event_kish_cov(ind, weights=weights)
                entry["r_inc"] = r_inc
                entry["cov_r_inc"] = cov_r
                entry["ess"] = ess
            else:
                if weights is None:
                    entry["r_inc"] = np.mean(ind, axis=0) if ind.shape[0] > 0 else np.zeros(obs.n_bins)
                else:
                    w = np.asarray(weights, dtype=np.float64)
                    entry["r_inc"] = (w @ ind) / max(float(np.sum(w)), 1e-30)
            out_obs[oname] = entry
        return {
            "n_events": int(sel["cc1pip_base"].size),
            "n_signal_full_hadronic": int(np.sum(sel["mask_full_hadronic"])),
            "observables": out_obs,
        }

    def evaluate_events(
        self,
        final_pdg_c12: np.ndarray,
        final_p4_c12: np.ndarray,
        slot_mask_c12: Optional[np.ndarray] = None,
        *,
        final_pdg_p: Optional[np.ndarray] = None,
        final_p4_p: Optional[np.ndarray] = None,
        slot_mask_p: Optional[np.ndarray] = None,
        mean_sigma_tot_c12_1e38: float,
        mean_sigma_tot_p_1e38: Optional[float] = None,
        observable_names: Sequence[str] = ("theta_adler",),
        weights_c12: Optional[np.ndarray] = None,
        weights_p: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        allow_c12_only: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate ``nu14_C12`` + ``nu14_p`` CH events against T2K CC1pi+ observables."""
        inds_c12 = self.event_inclusive_bin_indicators(
            final_pdg_c12,
            final_p4_c12,
            slot_mask_c12,
            observable_names=observable_names,
            weights=weights_c12,
            beam_dir=beam_dir,
            compute_kish_cov=True,
        )
        inds_p = None
        if final_pdg_p is not None and final_p4_p is not None:
            inds_p = self.event_inclusive_bin_indicators(
                final_pdg_p,
                final_p4_p,
                slot_mask_p,
                observable_names=observable_names,
                weights=weights_p,
                beam_dir=beam_dir,
                compute_kish_cov=True,
            )

        results: Dict[str, Any] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            ie_c12 = inds_c12["observables"][oname]
            ie_p = None if inds_p is None else inds_p["observables"][oname]
            y_pred, c_bank = combine_ch_predictions_and_cov(
                widths=obs.widths,
                r_inc_c12=ie_c12["r_inc"],
                cov_r_c12=ie_c12["cov_r_inc"],
                sigma_tot_c12_1e38=mean_sigma_tot_c12_1e38,
                r_inc_p=None if ie_p is None else ie_p["r_inc"],
                cov_r_p=None if ie_p is None else ie_p["cov_r_inc"],
                sigma_tot_p_1e38=mean_sigma_tot_p_1e38,
                allow_c12_only=allow_c12_only,
                caller_name="T2KND280CC1PiEvaluator",
                per_nucleon_scale=self.per_nucleon_scale,
            )
            sc = obs.score_prediction(y_pred)
            sc["cov"] = obs.cov_tot_1e38
            sc["y_data"] = obs.y_data_1e38
            sc["y_pred"] = y_pred
            sc["c_bank_1e38"] = c_bank
            c_q = obs.q_proj.T @ c_bank @ obs.q_proj
            sc["c_bank_proj"] = 0.5 * (c_q + c_q.T)
            sc["r_inc_c12"] = ie_c12["r_inc"]
            sc["r_inc_p"] = None if ie_p is None else ie_p["r_inc"]
            sc["n_signal_c12"] = ie_c12["n_signal"]
            sc["n_signal_p"] = 0 if ie_p is None else ie_p["n_signal"]
            results[oname] = sc

        out: Dict[str, Any] = {
            "experiment": "t2k_nd280_cc1pi_1909",
            "n_events_c12": inds_c12["n_events"],
            "n_events_p": 0 if inds_p is None else inds_p["n_events"],
            "mean_sigma_tot_c12_1e38": float(mean_sigma_tot_c12_1e38),
            "mean_sigma_tot_p_1e38": None if mean_sigma_tot_p_1e38 is None else float(mean_sigma_tot_p_1e38),
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "obs": results,
            "observables": results,
        }
        for oname, sc in results.items():
            out[oname] = sc
        return out

    def to_experiment_block_spec(
        self,
        observable_name: str = "theta_adler",
        *,
        beamline: str = "t2k_nd280_fhc",
        channel: str = "nu14_CH",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> Any:
        return self.observables[observable_name].to_experiment_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
        )


def load_release_plugin(
    info: ExperimentalReleaseInfo,
    *,
    data_root: str | Path | None = None,
    observables: Sequence[str] | None = None,
    e_min_support: float = MODEL_E_MIN_GEV,
    e_max_support: float = MODEL_E_MAX_GEV,
) -> LoadedExperimentalRelease:
    rel_dir = resolve_release_subdir(info.default_subdir, data_root=data_root)
    ev = T2KND280CC1PiEvaluator.load(
        rel_dir,
        e_min_support=e_min_support,
        e_max_support=e_max_support,
    )
    chosen = tuple(observables) if observables else info.default_observables
    data = np.concatenate([ev.observables[k].y_data_1e38 for k in chosen])
    cov = block_diag_covs([ev.observables[k].cov_tot_1e38 for k in chosen])

    def _predict(
        events: Mapping[str, np.ndarray],
        mean_sigma_tot_1e38: float,
        weights: Optional[np.ndarray],
        extra: Optional[Mapping[str, Any]],
    ) -> ReleasePrediction:
        ex = dict(extra or {})
        p_ev = ex.get("nu14_p")
        res = ev.evaluate_events(
            np.asarray(events["final_pdg"], dtype=np.int64),
            np.asarray(events["final_p4"], dtype=np.float64),
            np.asarray(events["final_mask"], dtype=bool) if "final_mask" in events else None,
            final_pdg_p=None if p_ev is None else np.asarray(p_ev["final_pdg"], dtype=np.int64),
            final_p4_p=None if p_ev is None else np.asarray(p_ev["final_p4"], dtype=np.float64),
            slot_mask_p=(
                None
                if p_ev is None or "final_mask" not in p_ev
                else np.asarray(p_ev["final_mask"], dtype=bool)
            ),
            mean_sigma_tot_c12_1e38=float(mean_sigma_tot_1e38),
            mean_sigma_tot_p_1e38=ex.get("mean_sigma_tot_p_1e38"),
            observable_names=chosen,
            weights_c12=weights,
            weights_p=ex.get("weights_p"),
            allow_c12_only=bool(ex.get("allow_c12_only", p_ev is None)),
        )
        obs_res = res["observables"]
        pred = np.concatenate([np.asarray(obs_res[k]["y_pred_1e38"], dtype=np.float64) for k in chosen])
        cov_mc = block_diag_covs([np.asarray(obs_res[k]["c_bank_1e38"], dtype=np.float64) for k in chosen])
        return ReleasePrediction(
            pred=pred,
            cov_mc=cov_mc,
            n_events=int(res["n_events_c12"]),
            n_signal=int(obs_res[chosen[0]]["n_signal_c12"]) if chosen else 0,
            per_observable=obs_res,
        )

    def _block_spec(**kw: Any) -> Any:
        obs_name = kw.pop("observable_name", chosen[0])
        return ev.to_experiment_block_spec(obs_name, **kw)

    return LoadedExperimentalRelease(
        name=info.name,
        experiment=info.experiment,
        beamline=info.beamline,
        channel=info.channel,
        channels=info.channels,
        target_stoichiometry=CH_STOICHIOMETRY,
        citation=info.citation,
        units=info.units,
        observable_names=chosen,
        data=data,
        covariance=cov,
        flux_e_lo=ev.flux.e_lo.copy(),
        flux_e_hi=ev.flux.e_hi.copy(),
        flux_weights=ev.flux.phi_bin.copy(),
        backend=ev,
        kind="t2k",
        _predict_fn=_predict,
        _block_spec_fn=_block_spec,
    )
