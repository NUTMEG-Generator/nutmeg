"""MINERvA LE numu CC1pi+/- theta_pi evaluator on CH (2017 Updated Data Release).

References:
    MINERvA Collaboration, Phys. Rev. D 92, 092008 (2015) & Phys. Rev. D 94, 052005 (2016)
    (2017 updated release ``Updated_1pi_data.pdf``; NuSTEC Phys. Rev. D 105, 092004).

Supports both filesystem JSON+TXT releases and offline bundled
``nutmeg.experiments.data/minerva_le_cc1pi.npz`` tables.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from nutmeg.experiments.kinematics import (
    MUON_PDG,
    PI_MINUS_PDG,
    PI_PLUS_PDG,
    active_non_remnant_slots,
    bin_1d_strict,
    compute_minerva_w_exp,
    indicator_from_bin_ids,
    is_lepton_pdg_array,
    resolve_beam_unit,
)
from nutmeg.experiments.minerva.cc0pi_stv import load_minerva_le_2016_flux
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


def select_minerva_cc1pi_2017(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    e_nu_gev: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
    e_nu_min_gev: float = 1.5,
    e_nu_max_gev: float = 10.0,
    w_exp_max_gev: float = 1.4,
) -> Dict[str, Any]:
    """Select exact MINERvA 2017 CC1pi+/- signal (NUISANCE ``isCC1pip_MINERvA_2017``)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    if e_nu.shape != (n_ev,):
        raise ValueError(f"e_nu_gev shape {e_nu.shape} != ({n_ev},)")

    active = active_non_remnant_slots(pdg, slot_mask)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)

    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & is_lepton_pdg_array(pdg)
    is_cpi = active & ((pdg == PI_PLUS_PDG) | (pdg == PI_MINUS_PDG))

    topo_ok = (
        (e_nu > float(e_nu_min_gev))
        & (e_nu < float(e_nu_max_gev))
        & (np.sum(is_mu_minus, axis=1) == 1)
        & (np.sum(is_any_lepton, axis=1) == 1)
        & (np.sum(is_cpi, axis=1) == 1)
    )

    row_idx = np.arange(n_ev, dtype=np.int64)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    pi_slot = np.argmax(np.where(is_cpi, pmag, -1.0), axis=1)
    p4_mu = np.where(topo_ok[:, None], p4[row_idx, mu_slot], 0.0)
    p4_pi = np.where(topo_ok[:, None], p4[row_idx, pi_slot], 0.0)

    w_exp = compute_minerva_w_exp(e_nu, p4_mu, beam_dir=beam_dir)
    sig = topo_ok & np.isfinite(w_exp) & (w_exp < float(w_exp_max_gev))

    u_nu = resolve_beam_unit(n_ev, beam_dir)
    v_pi = p4_pi[:, 1:4]
    p_pi_mag = np.linalg.norm(v_pi, axis=1)
    cos_th_pi = np.clip(np.einsum("ij,ij->i", v_pi, u_nu) / np.maximum(p_pi_mag, 1e-30), -1.0, 1.0)
    theta_pi_deg = np.degrees(np.arccos(cos_th_pi))

    return {
        "signal_mask": sig,
        "w_exp": w_exp,
        "theta_pi_deg": theta_pi_deg,
        "p4_mu": p4_mu,
        "p4_pi": p4_pi,
    }


class MINERvACC1Pi2017Evaluator:
    """Evaluator for MINERvA LE ``nu_mu CC1pi+/-`` ``theta_pi`` on CH (2017 Updated Data Release)."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        flux_subdivide_gev: Optional[float] = 0.1,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        self.data_dir = None if data_dir is None else Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)

        use_fs = (
            self.data_dir is not None
            and self.data_dir.is_dir()
            and (self.data_dir / "theta_pi_2017.json").is_file()
            and (self.data_dir / "numuFHC_PRD94_092005.txt").is_file()
        )
        if use_fs:
            assert self.data_dir is not None
            self.flux = load_minerva_le_2016_flux(
                self.data_dir,
                e_min_support=e_min_support,
                e_max_support=e_max_support,
                subdivide_gev=flux_subdivide_gev,
            )
            json_path = self.data_dir / "theta_pi_2017.json"
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            edges = np.asarray(payload["edges_deg"], dtype=np.float64)
            vals_1e38 = np.asarray(payload["y_data_1e38"], dtype=np.float64)
            errs_1e38 = np.asarray(payload["err_tot_1e38"], dtype=np.float64)
            cov_1e38 = np.asarray(payload["cov_tot_1e38"], dtype=np.float64)
            src = str(json_path)
        else:
            z = load_bundled_npz("minerva_le_cc1pi.npz")
            src = "bundled://nutmeg.experiments.data/minerva_le_cc1pi.npz"
            self.flux = BinnedFluxSpectrum.from_binned_flux(
                name="minerva_le_2016_fhc_numu",
                beamline="numi_le_fhc",
                e_lo_full=z["flux_e_lo_full"],
                e_hi_full=z["flux_e_hi_full"],
                phi_bin_full=z["flux_phi_bin_full"],
                e_min_support=e_min_support,
                e_max_support=e_max_support,
                subdivide_gev=flux_subdivide_gev,
                source_file=src,
            )
            edges = z["theta_pi__edges"]
            vals_1e38 = z["theta_pi__y_data_1e38"]
            errs_1e38 = z["theta_pi__err_tot_1e38"]
            cov_1e38 = z["theta_pi__cov_tot_1e38"]

        self.observables: Dict[str, ExternalObservableData] = {
            "theta_pi": ExternalObservableData.from_arrays(
                experiment="minerva_cc1pi_2017update",
                name="theta_pi",
                label=r"$\theta_\pi$ [deg]",
                unit="1e-38 cm^2 / deg / nucleon",
                edges=edges,
                y_data_1e38=vals_1e38,
                err_tot_1e38=errs_1e38,
                cov_tot_1e38=cov_1e38,
                corr_eig_tol=self.corr_eig_tol,
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="updated_20170311",
                source_file=src,
            )
        }

    @classmethod
    def load(cls, data_dir: str | Path | None = None, **kwargs: Any) -> "MINERvACC1Pi2017Evaluator":
        return cls(data_dir, **kwargs)

    @classmethod
    def from_bundled(cls, **kwargs: Any) -> "MINERvACC1Pi2017Evaluator":
        return cls(None, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return ("theta_pi",)

    def observable(self, name: str = "theta_pi") -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        e_nu_gev: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        sel = select_minerva_cc1pi_2017(final_pdg, final_p4, e_nu_gev, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        obs = self.observables["theta_pi"]
        b_ids = bin_1d_strict(sel["theta_pi_deg"], obs.edges, sig)
        ind = indicator_from_bin_ids(b_ids, obs.n_bins)
        entry: Dict[str, Any] = {
            "indicator": ind,
            "bin_ids": b_ids,
            "n_signal": int(np.sum(sig)),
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
        return {"n_events": int(sig.size), "observables": {"theta_pi": entry}}

    def evaluate_events(
        self,
        final_pdg_c12: np.ndarray,
        final_p4_c12: np.ndarray,
        slot_mask_c12: Optional[np.ndarray] = None,
        *,
        e_nu_c12: np.ndarray,
        final_pdg_p: Optional[np.ndarray] = None,
        final_p4_p: Optional[np.ndarray] = None,
        slot_mask_p: Optional[np.ndarray] = None,
        e_nu_p: Optional[np.ndarray] = None,
        mean_sigma_tot_c12_1e38: float,
        mean_sigma_tot_p_1e38: Optional[float] = None,
        weights_c12: Optional[np.ndarray] = None,
        weights_p: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        allow_c12_only: bool = False,
    ) -> Dict[str, Any]:
        inds_c12 = self.event_inclusive_bin_indicators(
            final_pdg_c12,
            final_p4_c12,
            e_nu_c12,
            slot_mask_c12,
            weights=weights_c12,
            beam_dir=beam_dir,
            compute_kish_cov=True,
        )
        inds_p = None
        if final_pdg_p is not None and final_p4_p is not None:
            if e_nu_p is None:
                raise ValueError("MINERvACC1Pi2017Evaluator: e_nu_p is required when final_pdg_p is provided")
            inds_p = self.event_inclusive_bin_indicators(
                final_pdg_p,
                final_p4_p,
                e_nu_p,
                slot_mask_p,
                weights=weights_p,
                beam_dir=beam_dir,
                compute_kish_cov=True,
            )

        obs = self.observables["theta_pi"]
        ie_c12 = inds_c12["observables"]["theta_pi"]
        ie_p = None if inds_p is None else inds_p["observables"]["theta_pi"]
        y_pred, c_bank = combine_ch_predictions_and_cov(
            widths=obs.widths,
            r_inc_c12=ie_c12["r_inc"],
            cov_r_c12=ie_c12["cov_r_inc"],
            sigma_tot_c12_1e38=mean_sigma_tot_c12_1e38,
            r_inc_p=None if ie_p is None else ie_p["r_inc"],
            cov_r_p=None if ie_p is None else ie_p["cov_r_inc"],
            sigma_tot_p_1e38=mean_sigma_tot_p_1e38,
            allow_c12_only=allow_c12_only,
            caller_name="MINERvACC1Pi2017Evaluator",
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

        results = {"theta_pi": sc}
        return {
            "experiment": "minerva_cc1pi_2017update",
            "n_events_c12": inds_c12["n_events"],
            "n_events_p": 0 if inds_p is None else inds_p["n_events"],
            "mean_sigma_tot_c12_1e38": float(mean_sigma_tot_c12_1e38),
            "mean_sigma_tot_p_1e38": None if mean_sigma_tot_p_1e38 is None else float(mean_sigma_tot_p_1e38),
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "obs": results,
            "observables": results,
            "theta_pi": sc,
        }

    def to_experiment_block_spec(
        self,
        observable_name: str = "theta_pi",
        *,
        beamline: str = "numi_le_fhc",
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


def _extract_enu(events: Mapping[str, np.ndarray]) -> np.ndarray:
    if "e_nu_gev" in events:
        return np.asarray(events["e_nu_gev"], dtype=np.float64).reshape(-1)
    if "initial_p4" in events:
        return np.asarray(events["initial_p4"], dtype=np.float64)[:, 0, 0]
    raise KeyError("MINERvA CC1pi requires 'initial_p4' or 'e_nu_gev' in events mapping")


def load_release_plugin(
    info: ExperimentalReleaseInfo,
    *,
    data_root: str | Path | None = None,
    observables: Sequence[str] | None = None,
    e_min_support: float = MODEL_E_MIN_GEV,
    e_max_support: float = MODEL_E_MAX_GEV,
) -> LoadedExperimentalRelease:
    rel_dir = resolve_release_subdir(info.default_subdir, data_root=data_root)
    ev = MINERvACC1Pi2017Evaluator.load(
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
            e_nu_c12=_extract_enu(events),
            final_pdg_p=None if p_ev is None else np.asarray(p_ev["final_pdg"], dtype=np.int64),
            final_p4_p=None if p_ev is None else np.asarray(p_ev["final_p4"], dtype=np.float64),
            slot_mask_p=(
                None
                if p_ev is None or "final_mask" not in p_ev
                else np.asarray(p_ev["final_mask"], dtype=bool)
            ),
            e_nu_p=None if p_ev is None else _extract_enu(p_ev),
            mean_sigma_tot_c12_1e38=float(mean_sigma_tot_1e38),
            mean_sigma_tot_p_1e38=ex.get("mean_sigma_tot_p_1e38"),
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
            n_signal=int(obs_res["theta_pi"]["n_signal_c12"]),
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
        kind="minerva",
        _predict_fn=_predict,
        _block_spec_fn=_block_spec,
    )
