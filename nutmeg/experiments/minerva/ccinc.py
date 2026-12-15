"""MINERvA LE numu CC-inclusive (q_3, E_avail) low-recoil evaluator on CH.

References:
    MINERvA Collaboration, Phys. Rev. Lett. 116, 071802 (2016) &
    Erratum Phys. Rev. Lett. 121, 209902 (2018), arXiv:1511.05944v4.

Supports both filesystem ``supplemental.root`` releases and offline bundled
``nutmeg.experiments.data/minerva_le_ccinc.npz`` tables.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from nutmeg.experiments.kinematics import (
    MUON_PDG,
    active_non_remnant_slots,
    compute_minerva_q3_eavail,
    indicator_from_bin_ids,
)
from nutmeg.experiments.observables import ExternalObservableData
from nutmeg.experiments.schema import (
    CH_PER_NUCLEON_FROM_C12,
    CH_STOICHIOMETRY,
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


def select_minerva_ccinc_low_recoil(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    e_nu_gev: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
    e_nu_min_gev: float = 2.0,
    e_nu_max_gev: float = 6.0,
    e_mu_min_gev: float = 1.5,
    theta_mu_max_deg: float = 20.0,
) -> Dict[str, Any]:
    """Select exact MINERvA PRL 116, 071802 CC-inclusive low-recoil signal (NUISANCE ``isCCincLowRecoil_MINERvA``)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    e_nu = np.asarray(e_nu_gev, dtype=np.float64).reshape(-1)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    if e_nu.shape != (n_ev,):
        raise ValueError(f"e_nu_gev shape {e_nu.shape} != ({n_ev},)")

    active = active_non_remnant_slots(pdg, slot_mask)
    is_mu_minus = active & (pdg == MUON_PDG)
    has_mu = np.any(is_mu_minus, axis=1)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    row_idx = np.arange(n_ev, dtype=np.int64)
    p4_mu = np.where(has_mu[:, None], p4[row_idx, mu_slot], 0.0)

    kin = compute_minerva_q3_eavail(pdg, p4, e_nu, p4_mu, slot_mask, beam_dir=beam_dir)
    cos_cut = math.cos(math.radians(float(theta_mu_max_deg)))
    sig = (
        has_mu
        & (e_nu > float(e_nu_min_gev))
        & (e_nu < float(e_nu_max_gev))
        & (kin["e_mu"] >= float(e_mu_min_gev))
        & (kin["cos_theta_mu"] >= cos_cut)
    )
    return {
        "signal_mask": sig,
        "p4_mu": p4_mu,
        "kinematics": kin,
    }


@dataclass(frozen=True)
class MINERvACCIncCell:
    flat_idx: int
    ix: int
    iy: int
    q3_lo: float
    q3_hi: float
    eavail_lo: float
    eavail_hi: float
    area: float


class MINERvACCIncEvaluator:
    """Evaluator for MINERvA LE CCinc ``(q_3, E_avail)`` on CH (PRL 116, 071802 / arXiv:1511.05944v4)."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        corr_eig_tol: float = 1e-11,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        self.data_dir = None if data_dir is None else Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)

        use_fs = (
            self.data_dir is not None
            and self.data_dir.is_dir()
            and (self.data_dir / "supplemental.root").is_file()
        )
        if use_fs:
            try:
                import uproot  # noqa: F401
            except Exception:
                use_fs = False

        if use_fs:
            assert self.data_dir is not None
            self._init_from_root(self.data_dir / "supplemental.root")
        else:
            self._init_from_bundled()

    def _init_from_root(self, root_path: Path) -> None:
        import uproot

        with uproot.open(root_path) as rf:
            h2 = rf["crossSection"]
            vals2d = np.asarray(h2.values(flow=False), dtype=np.float64)
            vec = np.asarray(rf["crossSectionVector"].member("fElements"), dtype=np.float64)
            cov = np.asarray(rf["covarianceMatrix"].member("fElements"), dtype=np.float64)
            hf = rf["flux"]
            flux_vals = np.asarray(hf.values(flow=False), dtype=np.float64)
            flux_edges = np.asarray(hf.axis().edges(flow=False), dtype=np.float64)

        xe_clean = np.round(np.asarray(h2.axis(0).edges(flow=False), dtype=np.float64), 3)
        ye_clean = np.round(np.asarray(h2.axis(1).edges(flow=False), dtype=np.float64), 3)

        cells: List[MINERvACCIncCell] = []
        cell_lookup = np.full(vals2d.shape, -1, dtype=np.int32)
        for ix in range(vals2d.shape[0]):
            for iy in range(vals2d.shape[1]):
                if vals2d[ix, iy] != 0.0:
                    idx = len(cells)
                    dq3 = float(xe_clean[ix + 1] - xe_clean[ix])
                    dea = float(ye_clean[iy + 1] - ye_clean[iy])
                    cells.append(
                        MINERvACCIncCell(
                            flat_idx=idx,
                            ix=ix,
                            iy=iy,
                            q3_lo=float(xe_clean[ix]),
                            q3_hi=float(xe_clean[ix + 1]),
                            eavail_lo=float(ye_clean[iy]),
                            eavail_hi=float(ye_clean[iy + 1]),
                            area=dq3 * dea,
                        )
                    )
                    cell_lookup[ix, iy] = idx

        n_bins = len(cells)
        if n_bins != 67 or vec.size != 67:
            raise ValueError(f"Expected 67 active bins in MINERvA 1511, got {n_bins} / {vec.size}")

        vals_1e38 = vec * 1.0e38
        cov_1e38 = cov.reshape(n_bins, n_bins) * 1.0e76

        e_lo_f, e_hi_f = flux_edges[:-1], flux_edges[1:]
        in_win = (e_lo_f >= 2.0 - 1e-9) & (e_hi_f <= 6.0 + 1e-9)
        e_lo_f = e_lo_f[in_win]
        e_hi_f = e_hi_f[in_win]
        phi_cm2_bin = (flux_vals[in_win] * 1.0e-4) * (e_hi_f - e_lo_f)
        self._finalize_state(
            xe_clean=xe_clean,
            ye_clean=ye_clean,
            cells=cells,
            cell_lookup=cell_lookup,
            vals_1e38=vals_1e38,
            cov_1e38=cov_1e38,
            e_lo_f=e_lo_f,
            e_hi_f=e_hi_f,
            phi_cm2_bin=phi_cm2_bin,
            source_file=str(root_path),
        )

    def _init_from_bundled(self) -> None:
        z = load_bundled_npz("minerva_le_ccinc.npz")
        src = "bundled://nutmeg.experiments.data/minerva_le_ccinc.npz"
        xe_clean = z["q3_edges"]
        ye_clean = z["eavail_edges"]
        cell_lookup = z["cell_lookup"].astype(np.int32)
        cell_ix = z["cell_ix"].astype(int)
        cell_iy = z["cell_iy"].astype(int)
        cells: List[MINERvACCIncCell] = []
        for idx, (ix, iy) in enumerate(zip(cell_ix, cell_iy)):
            dq3 = float(xe_clean[ix + 1] - xe_clean[ix])
            dea = float(ye_clean[iy + 1] - ye_clean[iy])
            cells.append(
                MINERvACCIncCell(
                    flat_idx=idx,
                    ix=int(ix),
                    iy=int(iy),
                    q3_lo=float(xe_clean[ix]),
                    q3_hi=float(xe_clean[ix + 1]),
                    eavail_lo=float(ye_clean[iy]),
                    eavail_hi=float(ye_clean[iy + 1]),
                    area=dq3 * dea,
                )
            )
        self._finalize_state(
            xe_clean=xe_clean,
            ye_clean=ye_clean,
            cells=cells,
            cell_lookup=cell_lookup,
            vals_1e38=z["y_data_1e38"],
            cov_1e38=z["cov_tot_1e38"],
            e_lo_f=z["flux_e_lo_full"],
            e_hi_f=z["flux_e_hi_full"],
            phi_cm2_bin=z["flux_phi_bin_full"],
            source_file=src,
        )

    def _finalize_state(
        self,
        *,
        xe_clean: np.ndarray,
        ye_clean: np.ndarray,
        cells: List[MINERvACCIncCell],
        cell_lookup: np.ndarray,
        vals_1e38: np.ndarray,
        cov_1e38: np.ndarray,
        e_lo_f: np.ndarray,
        e_hi_f: np.ndarray,
        phi_cm2_bin: np.ndarray,
        source_file: str,
    ) -> None:
        n_bins = len(cells)
        areas = np.asarray([c.area for c in cells], dtype=np.float64)
        self.flux = BinnedFluxSpectrum.from_binned_flux(
            name="minerva_le_ccinc_2_6_gev",
            beamline="numi_le_fhc",
            e_lo_full=e_lo_f,
            e_hi_full=e_hi_f,
            phi_bin_full=phi_cm2_bin,
            e_min_support=2.0,
            e_max_support=6.0,
            subdivide_gev=None,
            source_file=source_file,
        )
        self.q3_edges = xe_clean
        self.eavail_edges = ye_clean
        self.cells = cells
        self.cell_lookup = cell_lookup
        self.areas = areas
        self.observables: Dict[str, ExternalObservableData] = {
            "q3_eavail": ExternalObservableData.from_arrays(
                experiment="minerva_ccinc_q3_eavail_1511",
                name="q3_eavail",
                label=r"$(q_3, E_{\mathrm{avail}})$ bin",
                unit="1e-38 cm^2 / GeV^2 / nucleon",
                edges=np.arange(n_bins + 1, dtype=np.float64),
                widths=areas,
                centers=np.arange(n_bins, dtype=np.float64) + 0.5,
                y_data_1e38=vals_1e38,
                cov_tot_1e38=cov_1e38,
                corr_eig_tol=self.corr_eig_tol,
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="prl116_erratum_v4",
                source_file=source_file,
            )
        }

    @classmethod
    def load(cls, data_dir: str | Path | None = None, **kwargs: Any) -> "MINERvACCIncEvaluator":
        return cls(data_dir, **kwargs)

    @classmethod
    def from_bundled(cls, **kwargs: Any) -> "MINERvACCIncEvaluator":
        return cls(None, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return ("q3_eavail",)

    def observable(self, name: str = "q3_eavail") -> ExternalObservableData:
        return self.observables[name]

    def _bin_2d_cells(self, q3: np.ndarray, e_avail: np.ndarray, sig: np.ndarray) -> np.ndarray:
        n_ev = int(sig.size)
        b_ids = np.full(n_ev, -1, dtype=np.int32)
        valid = (
            sig
            & np.isfinite(q3)
            & np.isfinite(e_avail)
            & (q3 >= 0.0)
            & (q3 < 0.8)
            & (e_avail >= 0.0)
            & (e_avail < 0.8)
        )
        if not np.any(valid):
            return b_ids
        ix = np.searchsorted(self.q3_edges, q3[valid], side="right") - 1
        iy = np.searchsorted(self.eavail_edges, e_avail[valid], side="right") - 1
        in_grid = (
            (ix >= 0)
            & (ix < self.cell_lookup.shape[0])
            & (iy >= 0)
            & (iy < self.cell_lookup.shape[1])
        )
        cand = np.flatnonzero(valid)
        if np.any(in_grid):
            flat = self.cell_lookup[ix[in_grid], iy[in_grid]]
            hit = flat >= 0
            if np.any(hit):
                b_ids[cand[in_grid][hit]] = flat[hit]
        return b_ids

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
        sel = select_minerva_ccinc_low_recoil(final_pdg, final_p4, e_nu_gev, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        obs = self.observables["q3_eavail"]
        b_ids = self._bin_2d_cells(kin["q3"], kin["e_avail"], sig)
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
        return {"n_events": int(sig.size), "observables": {"q3_eavail": entry}}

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
                raise ValueError("MINERvACCIncEvaluator: e_nu_p is required when final_pdg_p is provided")
            inds_p = self.event_inclusive_bin_indicators(
                final_pdg_p,
                final_p4_p,
                e_nu_p,
                slot_mask_p,
                weights=weights_p,
                beam_dir=beam_dir,
                compute_kish_cov=True,
            )

        obs = self.observables["q3_eavail"]
        ie_c12 = inds_c12["observables"]["q3_eavail"]
        ie_p = None if inds_p is None else inds_p["observables"]["q3_eavail"]
        y_pred, c_bank = combine_ch_predictions_and_cov(
            widths=obs.widths,
            r_inc_c12=ie_c12["r_inc"],
            cov_r_c12=ie_c12["cov_r_inc"],
            sigma_tot_c12_1e38=mean_sigma_tot_c12_1e38,
            r_inc_p=None if ie_p is None else ie_p["r_inc"],
            cov_r_p=None if ie_p is None else ie_p["cov_r_inc"],
            sigma_tot_p_1e38=mean_sigma_tot_p_1e38,
            allow_c12_only=allow_c12_only,
            caller_name="MINERvACCIncEvaluator",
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

        results = {"q3_eavail": sc}
        return {
            "experiment": "minerva_ccinc_q3_eavail_1511",
            "n_events_c12": inds_c12["n_events"],
            "n_events_p": 0 if inds_p is None else inds_p["n_events"],
            "mean_sigma_tot_c12_1e38": float(mean_sigma_tot_c12_1e38),
            "mean_sigma_tot_p_1e38": None if mean_sigma_tot_p_1e38 is None else float(mean_sigma_tot_p_1e38),
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "obs": results,
            "observables": results,
            "q3_eavail": sc,
        }

    def to_experiment_block_spec(
        self,
        observable_name: str = "q3_eavail",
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
    raise KeyError("MINERvA CCinc requires 'initial_p4' or 'e_nu_gev' in events mapping")


def load_release_plugin(
    info: ExperimentalReleaseInfo,
    *,
    data_root: str | Path | None = None,
    observables: Sequence[str] | None = None,
    e_min_support: float = 2.0,
    e_max_support: float = 6.0,
) -> LoadedExperimentalRelease:
    del e_min_support, e_max_support
    rel_dir = resolve_release_subdir(info.default_subdir, data_root=data_root)
    ev = MINERvACCIncEvaluator.load(rel_dir)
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
            n_signal=int(obs_res["q3_eavail"]["n_signal_c12"]),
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
