"""T2K ND280 numu CC0pi + >=1p Single Transverse Variable (STV) evaluator on CH.

Reference:
    T2K Collaboration, Phys. Rev. D 98, 032003 (2018), arXiv:1802.05078.

Supports both filesystem ROOT releases (when ``data_dir`` exists and ``uproot`` is
available) and offline bundled ``nutmeg.experiments.data/t2k_nd280_cc0pi_stv.npz``
tables (zero ``uproot`` / ``data/experimental`` dependency).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from nutmeg.experiments.kinematics import (
    MUON_PDG,
    PROTON_PDG,
    active_non_remnant_slots,
    bin_1d_strict,
    compute_stv_kinematics,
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
    load_bundled_npz,
    resolve_release_subdir,
)
from nutmeg.uq.linalg import compute_shared_event_kish_cov_from_bin_ids
from nutmeg.uq.rate_flux import BinnedFluxSpectrum

T2K_STV_OBSERVABLES: Tuple[str, ...] = ("dpt", "dat", "dphit")

_OBS_META: Tuple[Tuple[str, str, str, str], ...] = (
    ("dpt", "dptResults", r"$\delta p_T$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
    ("dat", "datResults", r"$\delta \alpha_T$ [rad]", "1e-38 cm^2 / rad / nucleon"),
    ("dphit", "dphitResults", r"$\delta \phi_T$ [rad]", "1e-38 cm^2 / rad / nucleon"),
)


def select_cc0pi_base(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select exact ``nu_mu CC0pi`` events (1 ``mu-``, 0 other leptons, 0 final-state mesons)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    active = active_non_remnant_slots(pdg, slot_mask)

    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & is_lepton_pdg_array(pdg)
    is_meson = active & is_meson_pdg_array(pdg)

    cc0pi = (
        (np.sum(is_mu_minus, axis=1) == 1)
        & (np.sum(is_any_lepton, axis=1) == 1)
        & (np.sum(is_meson, axis=1) == 0)
    )

    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    row_idx = np.arange(pdg.shape[0], dtype=np.int64)
    p4_mu = np.where(cc0pi[:, None], p4[row_idx, mu_slot], 0.0)
    return cc0pi, p4_mu


def select_t2k_nd280_stv(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact T2K ND280 PRD 98, 032003 STV selection & kinematics (NUISANCE ``isT2K_CC0pi_STV``)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    n_ev = int(pdg.shape[0])
    active = active_non_remnant_slots(pdg, slot_mask)

    cc0pi, p4_mu = select_cc0pi_base(pdg, p4, slot_mask)
    is_prot = active & (pdg == PROTON_PDG)
    has_prot = np.any(is_prot, axis=1)

    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)
    p_slot = np.argmax(np.where(is_prot, pmag, -1.0), axis=1)
    row_idx = np.arange(n_ev, dtype=np.int64)
    p4_p = np.where(has_prot[:, None], p4[row_idx, p_slot], 0.0)

    kin = compute_stv_kinematics(p4_mu, p4_p, beam_dir=beam_dir)
    sig = (
        cc0pi
        & has_prot
        & (kin["p_mu"] > 0.25)
        & (kin["cos_theta_mu"] > -0.6)
        & (kin["p_p"] > 0.45)
        & (kin["p_p"] < 1.0)
        & (kin["cos_theta_p"] > 0.4)
    )
    return {
        "signal_mask": sig,
        "cc0pi_mask": cc0pi,
        "p4_mu": p4_mu,
        "p4_p": p4_p,
        "kinematics": kin,
    }


def _load_t2k_flux_from_root(
    root_path: Path,
    *,
    e_min_support: float,
    e_max_support: float,
) -> BinnedFluxSpectrum:
    import uproot

    with uproot.open(root_path) as f:
        h = f["enu_nd280_numu"]
        vals_per_50mev = np.asarray(h.values(flow=False), dtype=np.float64)
        edges = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
    e_lo_f, e_hi_f = edges[:-1], edges[1:]
    phi_bin_f = vals_per_50mev * ((e_hi_f - e_lo_f) / 0.05)
    return BinnedFluxSpectrum.from_binned_flux(
        name="t2k_nd280_2016_fhc_numu",
        beamline="t2k_nd280_fhc",
        e_lo_full=e_lo_f,
        e_hi_full=e_hi_f,
        phi_bin_full=phi_bin_f,
        e_min_support=e_min_support,
        e_max_support=e_max_support,
        subdivide_gev=None,
        source_file=str(root_path),
    )


class T2KND280STVEvaluator:
    """Evaluator for T2K ND280 ``nu_mu CC0pi + >=1p`` STV on CH (PRD 98, 032003 / 2018)."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        variant: str = "unregularized",
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        v_norm = str(variant).strip().lower()
        if v_norm not in ("unregularized", "regularized"):
            raise ValueError(f"Unsupported T2K variant={variant!r}; expected 'unregularized' or 'regularized'")
        self.data_dir = None if data_dir is None else Path(data_dir)
        self.variant = v_norm
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)
        self.observables: Dict[str, ExternalObservableData] = {}

        suffix = "_noreg" if v_norm == "unregularized" else ""
        use_fs = (
            self.data_dir is not None
            and self.data_dir.is_dir()
            and (self.data_dir / "t2kflux_2016_plus250kA.root").is_file()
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
                suffix=suffix,
                e_min_support=e_min_support,
                e_max_support=e_max_support,
            )
        elif self.data_dir is not None and not self.data_dir.exists():
            # Fall back cleanly to bundled tables when default subdir is absent
            self._init_from_bundled(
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
        suffix: str,
        e_min_support: float,
        e_max_support: float,
    ) -> None:
        import uproot

        self.flux = _load_t2k_flux_from_root(
            d / "t2kflux_2016_plus250kA.root",
            e_min_support=e_min_support,
            e_max_support=e_max_support,
        )
        for name, stem, label, unit in _OBS_META:
            fpath = d / f"{stem}{suffix}.root"
            if not fpath.is_file():
                raise FileNotFoundError(f"T2K STV ROOT file missing: {fpath}")
            with uproot.open(fpath) as f:
                h = f["Result"]
                vals_1e38 = np.asarray(h.values(flow=False), dtype=np.float64) * 1.0e38
                errs_1e38 = np.asarray(h.errors(flow=False), dtype=np.float64) * 1.0e38
                edges = np.asarray(h.axis().edges(flow=False), dtype=np.float64)
                cov_1e38 = np.asarray(f["Covariance_Matrix"].values(flow=False), dtype=np.float64)
                cor = np.asarray(f["Correlation_Matrix"].values(flow=False), dtype=np.float64)
            cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)
            cor = 0.5 * (cor + cor.T)
            cov_check = cor * np.outer(errs_1e38, errs_1e38)
            rel_diff = float(np.linalg.norm(cov_1e38 - cov_check) / max(float(np.linalg.norm(cov_1e38)), 1e-30))
            if rel_diff > 1e-6:
                raise ValueError(f"T2K {fpath.name}: Covariance_Matrix vs Correlation*err mismatch ({rel_diff:.3e})")
            self.observables[name] = ExternalObservableData.from_arrays(
                experiment="t2k_nd280_stv_2018",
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
                release_variant=self.variant,
                source_file=str(fpath),
            )

    def _init_from_bundled(
        self,
        *,
        e_min_support: float,
        e_max_support: float,
    ) -> None:
        z = load_bundled_npz("t2k_nd280_cc0pi_stv.npz")
        src = "bundled://nutmeg.experiments.data/t2k_nd280_cc0pi_stv.npz"
        self.flux = BinnedFluxSpectrum.from_binned_flux(
            name="t2k_nd280_2016_fhc_numu",
            beamline="t2k_nd280_fhc",
            e_lo_full=z["flux_e_lo_full"],
            e_hi_full=z["flux_e_hi_full"],
            phi_bin_full=z["flux_phi_bin_full"],
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=None,
            source_file=src,
        )
        for name, _stem, label, unit in _OBS_META:
            p = f"{self.variant}__{name}__"
            self.observables[name] = ExternalObservableData.from_arrays(
                experiment="t2k_nd280_stv_2018",
                name=name,
                label=label,
                unit=unit,
                edges=z[f"{p}edges"],
                y_data_1e38=z[f"{p}y_data_1e38"],
                err_tot_1e38=z[f"{p}err_tot_1e38"],
                cov_tot_1e38=z[f"{p}cov_tot_1e38"],
                corr_eig_tol=self.corr_eig_tol,
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant=self.variant,
                source_file=src,
            )

    @classmethod
    def load(cls, data_dir: str | Path | None = None, **kwargs: Any) -> "T2KND280STVEvaluator":
        return cls(data_dir, **kwargs)

    @classmethod
    def from_bundled(cls, **kwargs: Any) -> "T2KND280STVEvaluator":
        return cls(None, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return T2K_STV_OBSERVABLES

    def observable(self, name: str) -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Sequence[str] = T2K_STV_OBSERVABLES,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
        return_indicator: bool = True,
    ) -> Dict[str, Any]:
        """Compute per-event binary bin indicators ``(N_inc, M_k)`` and exact Kish covariances."""
        sel = select_t2k_nd280_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        var_map = {
            "dpt": kin["dpt"],
            "dat": kin["dalphat_rad"],
            "dphit": kin["dphit_rad"],
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        w_norm = None
        if (not compute_kish_cov) and (weights is not None):
            w_raw = np.asarray(weights, dtype=np.float64).reshape(-1)
            w_arr = np.where(w_raw > 0.0, w_raw, 0.0)
            w_norm = w_arr / max(float(np.sum(w_arr)), 1e-30)
        for oname in observable_names:
            obs = self.observables[oname]
            b_ids = bin_1d_strict(var_map[oname], obs.edges, sig)
            entry: Dict[str, Any] = {"bin_ids": b_ids, "n_in_range": int(np.sum(b_ids >= 0))}
            if return_indicator:
                entry["indicator"] = indicator_from_bin_ids(b_ids, obs.n_bins)
            if compute_kish_cov:
                r_inc, cov_r, ess = compute_shared_event_kish_cov_from_bin_ids(
                    b_ids, obs.n_bins, weights=weights
                )
                entry["r_inc"] = r_inc
                entry["cov_r_inc"] = cov_r
                entry["ess"] = ess
            else:
                n_ev = int(b_ids.shape[0])
                if n_ev == 0:
                    entry["r_inc"] = np.zeros(obs.n_bins, dtype=np.float64)
                else:
                    valid = (b_ids >= 0) & (b_ids < obs.n_bins)
                    if w_norm is None:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], minlength=obs.n_bins).astype(np.float64) / float(n_ev)
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
                    else:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], weights=w_norm[valid], minlength=obs.n_bins).astype(
                                np.float64, copy=False
                            )
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
            out_obs[oname] = entry
        return {
            "n_events": int(sig.size),
            "n_signal": int(np.sum(sig)),
            "signal_fraction": float(np.mean(sig)) if sig.size > 0 else 0.0,
            "signal_mask": sig,
            "observables": out_obs,
        }

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray],
        *,
        mean_sigma_tot_c12_1e38: float,
        observable_names: Sequence[str] = T2K_STV_OBSERVABLES,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Evaluate unweighted/weighted ``nu14_C12`` events against T2K STV observables."""
        inds = self.event_inclusive_bin_indicators(
            final_pdg,
            final_p4,
            slot_mask,
            observable_names=observable_names,
            weights=weights,
            beam_dir=beam_dir,
            compute_kish_cov=True,
            return_indicator=False,
        )
        sig_c12 = float(mean_sigma_tot_c12_1e38)
        results: Dict[str, Any] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            ie = inds["observables"][oname]
            m_diff = obs.m_diff_from_inc_prob()
            y_pred = sig_c12 * (m_diff @ ie["r_inc"])
            c_bank = (sig_c12 * sig_c12) * (m_diff @ ie["cov_r_inc"] @ m_diff.T)
            c_bank = 0.5 * (c_bank + c_bank.T)
            c_bank_q = obs.q_proj.T @ c_bank @ obs.q_proj
            c_bank_q = 0.5 * (c_bank_q + c_bank_q.T)
            sc = obs.score_prediction(y_pred)
            sc["c_bank_1e38"] = c_bank
            sc["c_bank_proj"] = c_bank_q
            sc["r_inc"] = ie["r_inc"]
            sc["n_in_range"] = ie["n_in_range"]
            sc["ess"] = ie["ess"]
            results[oname] = sc
        out: Dict[str, Any] = {
            "experiment": "t2k_nd280_stv_2018",
            "variant": self.variant,
            "n_events": inds["n_events"],
            "n_signal": inds["n_signal"],
            "signal_fraction": inds["signal_fraction"],
            "mean_sigma_tot_c12_1e38": sig_c12,
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "observables": results,
        }
        # Expose top-level per-observable entries so dict indexing ``res[k]["pred"]`` works directly
        for oname, sc in results.items():
            out[oname] = sc
        return out

    def to_experiment_block_spec(
        self,
        observable_name: str = "dpt",
        *,
        beamline: str = "t2k_nd280_fhc",
        channel: str = "nu14_C12",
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
    variant: str = "unregularized",
) -> LoadedExperimentalRelease:
    rel_dir = resolve_release_subdir(info.default_subdir, data_root=data_root)
    ev = T2KND280STVEvaluator.load(
        rel_dir,
        variant=variant,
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
        _extra: Optional[Mapping[str, Any]],
    ) -> ReleasePrediction:
        res = ev.evaluate_events(
            np.asarray(events["final_pdg"], dtype=np.int64),
            np.asarray(events["final_p4"], dtype=np.float64),
            np.asarray(events["final_mask"], dtype=bool) if "final_mask" in events else None,
            mean_sigma_tot_c12_1e38=float(mean_sigma_tot_1e38),
            observable_names=chosen,
            weights=weights,
        )
        obs_res = res["observables"]
        pred = np.concatenate([np.asarray(obs_res[k]["y_pred_1e38"], dtype=np.float64) for k in chosen])
        cov_mc = block_diag_covs([np.asarray(obs_res[k]["c_bank_1e38"], dtype=np.float64) for k in chosen])
        ess = float(obs_res[chosen[0]]["ess"]) if chosen else 0.0
        return ReleasePrediction(
            pred=pred,
            cov_mc=cov_mc,
            n_events=int(res["n_events"]),
            n_signal=int(res["n_signal"]),
            ess=ess,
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
