"""MicroBooNE arXiv:2310.06082 / Phys. Rev. D 109, 092007 (CC1p0pi GKI on 40Ar) evaluator.

Reference:
    P. Abratenko et al. (MicroBooNE Collaboration),
    "Measurement of nuclear effects in neutrino-argon interactions using
    generalized kinematic imbalance variables with the MicroBooNE detector",
    Phys. Rev. D 109, 092007 (2024), arXiv:2310.06082.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from nutmeg.experiments.kinematics import (
    ARGON_REMOVAL_ENERGY_GEV,
    CHARGED_PION_PDG,
    MUON_PDG,
    PI0_PDG,
    PROTON_PDG,
    active_non_remnant_slots,
    bin_1d_clamped,
    compute_gki_kinematics,
    indicator_from_bin_ids,
    is_lepton_pdg_array,
    is_meson_pdg_array,
)
from nutmeg.experiments.schema import (
    AR40_STOICHIOMETRY,
    ExperimentalReleaseInfo,
    LoadedExperimentalRelease,
    ReleasePrediction,
    block_diag_covs,
    load_published_generator_chi2,
    resolve_release_subdir,
)
from nutmeg.uq.linalg import (
    compute_shared_event_kish_cov,
    corr_spd_projection,
    whitened_quad_nll_and_coverage,
)
from nutmeg.uq.rate_flux import BNBFluxSpectrum
from nutmeg.uq.tension import (
    ExperimentBlockSpec,
    NormShapeBlockTransform,
    build_norm_shape_block_transform,
    build_wphys_nsbd_from_var_d,
)

MUON_P_MIN_GEV: float = 0.10
MUON_P_MAX_GEV: float = 1.20
PROTON_P_MIN_GEV: float = 0.30
PROTON_P_MAX_GEV: float = 1.00
CHARGED_PION_VETO_P_GEV: float = 0.070

GKI_1D_OBSERVABLES: Tuple[str, ...] = (
    "DeltaPn",
    "DeltaAlpha3Dq",
    "DeltaPhi3D",
    "DeltaPnPar",
    "DeltaPnPerp",
    "DeltaPnPerpx",
    "DeltaPnPerpy",
)
GKI_2D_SERIAL_OBSERVABLES: Tuple[str, ...] = (
    "SerialDeltaPn_DeltaAlpha3Dq",
    "SerialDeltaAlpha3Dq_DeltaPn",
)
GKI_ALL_OBSERVABLES: Tuple[str, ...] = GKI_1D_OBSERVABLES + GKI_2D_SERIAL_OBSERVABLES

GKI_OBSERVABLE_META: Dict[str, Tuple[str, str]] = {
    "DeltaPn": (r"$p_n$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaAlpha3Dq": (r"$\alpha_{3D}$ [deg]", "1e-38 cm^2 / deg / Ar"),
    "DeltaPhi3D": (r"$\phi_{3D}$ [deg]", "1e-38 cm^2 / deg / Ar"),
    "DeltaPnPar": (r"$p_{n\parallel}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaPnPerp": (r"$p_{n\perp}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaPnPerpx": (r"$p_{n\perp,x}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "DeltaPnPerpy": (r"$p_{n\perp,y}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / Ar"),
    "SerialDeltaPn_DeltaAlpha3Dq": (
        r"$(p_n, \alpha_{3D})$ bin",
        "1e-38 cm^2 / (GeV/c * deg) / Ar",
    ),
    "SerialDeltaAlpha3Dq_DeltaPn": (
        r"$(\alpha_{3D}, p_n)$ bin",
        "1e-38 cm^2 / (deg * GeV/c) / Ar",
    ),
}


def load_gki_published_chi2_refs() -> Dict[str, Dict[str, float]]:
    """Load PRD 109, 092007 published generator ``chi^2`` benchmarks from package data."""
    return load_published_generator_chi2("microboone_gki_2310_prd109")


def select_microboone_gki_cc1p0pi(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Select exact MicroBooNE CC1p0pi signal events (arXiv:2301.03706 / PRD 109, 092007)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    if pdg.ndim != 2 or p4.ndim != 3 or p4.shape[:2] != pdg.shape or p4.shape[2] != 4:
        raise ValueError(f"Incompatible shapes: final_pdg={pdg.shape}, final_p4={p4.shape}")
    n_ev = int(pdg.shape[0])
    active = active_non_remnant_slots(pdg, slot_mask)

    abs_pdg = np.abs(pdg)
    pmag = np.linalg.norm(p4[..., 1:4], axis=-1)

    is_mu_minus = active & (pdg == MUON_PDG)
    is_any_lepton = active & is_lepton_pdg_array(pdg)
    n_mu = np.sum(is_mu_minus, axis=1)
    n_lep = np.sum(is_any_lepton, axis=1)

    is_pi0 = active & (pdg == PI0_PDG)
    is_cpi_above = active & (abs_pdg == CHARGED_PION_PDG) & (pmag >= CHARGED_PION_VETO_P_GEV)
    is_other_meson = (
        active & is_meson_pdg_array(pdg) & (pdg != PI0_PDG) & (abs_pdg != CHARGED_PION_PDG)
    )
    meson_ok = (
        (np.sum(is_pi0, axis=1) == 0)
        & (np.sum(is_cpi_above, axis=1) == 0)
        & (np.sum(is_other_meson, axis=1) == 0)
    )

    is_prot_win = active & (pdg == PROTON_PDG) & (pmag > PROTON_P_MIN_GEV) & (pmag < PROTON_P_MAX_GEV)
    n_prot_win = np.sum(is_prot_win, axis=1)

    row_idx = np.arange(n_ev, dtype=np.int64)
    mu_slot = np.argmax(np.where(is_mu_minus, pmag, -1.0), axis=1)
    has_mu = n_mu == 1
    p4_mu = np.where(has_mu[:, None], p4[row_idx, mu_slot], 0.0)
    p_mu_mag = np.linalg.norm(p4_mu[:, 1:4], axis=1)
    mu_ok = has_mu & (n_lep == 1) & (p_mu_mag > MUON_P_MIN_GEV) & (p_mu_mag < MUON_P_MAX_GEV)

    has_1p = n_prot_win == 1
    p_slot = np.argmax(np.where(is_prot_win, pmag, -1.0), axis=1)
    p4_p = np.where(has_1p[:, None], p4[row_idx, p_slot], 0.0)

    sig = mu_ok & has_1p & meson_ok
    kin = compute_gki_kinematics(
        p4_mu,
        p4_p,
        beam_dir=beam_dir,
        removal_energy_gev=ARGON_REMOVAL_ENERGY_GEV,
    )
    return {
        "signal_mask": sig,
        "p4_mu": p4_mu,
        "p4_p": p4_p,
        "kinematics": kin,
    }


def _parse_bin_scheme(path: Path) -> Dict[str, List[Dict[str, float]]]:
    text = path.read_text(encoding="utf-8")
    sections: Dict[str, List[Dict[str, float]]] = {
        "SerialDeltaPn_DeltaAlpha3Dq": [],
        "SerialDeltaAlpha3Dq_DeltaPn": [],
    }
    cur_key: Optional[str] = None
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("SerialDeltaPn_DeltaAlpha3Dq"):
            cur_key = "SerialDeltaPn_DeltaAlpha3Dq"
            continue
        if s.startswith("SerialDeltaAlpha3Dq_DeltaPn"):
            cur_key = "SerialDeltaAlpha3Dq_DeltaPn"
            continue
        if not s or "&" not in s or not s[0].isdigit() or cur_key is None:
            continue
        parts = [p.strip() for p in s.split("&")]
        gbin = int(parts[0]) - 1
        sl_str = parts[1]
        lo = float(parts[2])
        hi = float(parts[3])
        if cur_key == "SerialDeltaPn_DeltaAlpha3Dq":
            if "< 45" in sl_str and "45^{o} <" not in sl_str:
                sl_lo, sl_hi = 0.0, 45.0
            elif "45^{o} < #alpha_{3D} < 90" in sl_str:
                sl_lo, sl_hi = 45.0, 90.0
            elif "90^{o} < #alpha_{3D} < 135" in sl_str:
                sl_lo, sl_hi = 90.0, 135.0
            else:
                sl_lo, sl_hi = 135.0, 180.0
        else:
            if "< 0.2" in sl_str and "0.2 <" not in sl_str:
                sl_lo, sl_hi = 0.0, 0.2
            elif "0.2 < p_{n} < 0.4" in sl_str:
                sl_lo, sl_hi = 0.2, 0.4
            else:
                sl_lo, sl_hi = 0.4, 0.85
        sections[cur_key].append(
            {
                "bin": gbin,
                "slice_lo": sl_lo,
                "slice_hi": sl_hi,
                "lo": lo,
                "hi": hi,
                "width": hi - lo,
                "slice_width": sl_hi - sl_lo,
                "area": (hi - lo) * (sl_hi - sl_lo),
            }
        )
    return sections


@dataclass(frozen=True)
class MicroBooNEGKIObservableData:
    """Single MicroBooNE GKI observable with Wiener-SVD ``A_C`` and full covariance."""

    name: str
    label: str
    unit: str
    is_serial_2d: bool
    edges: Optional[np.ndarray]
    widths: np.ndarray
    slice_bounds: Optional[List[Dict[str, float]]]
    y_data_diff_1e38: np.ndarray
    err_tot_diff_1e38: np.ndarray
    cov_diff_1e38: np.ndarray
    y_data_int_1e38: np.ndarray
    cov_int_1e38: np.ndarray
    ac_matrix: np.ndarray
    corr_tot: np.ndarray
    q_proj: np.ndarray
    c_proj: np.ndarray
    y_proj: np.ndarray
    corr_eigvals: np.ndarray
    n_null_dropped: int
    min_eig_c_proj: float
    cond_c_proj: float
    source_file: str

    @property
    def n_bins(self) -> int:
        return int(self.y_data_diff_1e38.size)

    @property
    def ndof(self) -> int:
        return int(self.y_proj.size)

    def m_diff_from_inc_prob(self) -> np.ndarray:
        return self.ac_matrix / self.widths[:, None]

    def fold_truth_bin_integrated(self, sigma_true_int_1e38: np.ndarray) -> np.ndarray:
        s = np.asarray(sigma_true_int_1e38, dtype=np.float64).reshape(-1)
        if s.shape != (self.n_bins,):
            raise ValueError(f"{self.name}: expected shape ({self.n_bins},), got {s.shape}")
        return (self.ac_matrix @ s) / self.widths

    def _poisson_ref_var_d(self, *, n_ref: float = 10000.0) -> np.ndarray:
        y = np.asarray(self.y_data_diff_1e38, dtype=np.float64).reshape(-1)
        bw = np.maximum(np.asarray(self.widths, dtype=np.float64).reshape(-1), 1e-12)
        s_raw = np.maximum(y, 0.0) * bw
        sum_ref = max(float(np.sum(s_raw)), float(np.sum(np.abs(y) * bw)), 1e-12)
        s_pos = np.maximum(s_raw, 0.05 * sum_ref / max(y.size, 1))
        p_b = s_pos / float(np.sum(s_pos))
        return (p_b * (sum_ref * sum_ref) / float(n_ref)) / (bw * bw)

    def build_wphys_matrix(self, *, n_ref: float = 10000.0, pure_shape: bool = True) -> np.ndarray:
        var_d = self._poisson_ref_var_d(n_ref=n_ref)
        if pure_shape and self.n_bins > 1:
            ns = self.norm_shape_transform()
            w_u = build_wphys_nsbd_from_var_d(ns, var_d, pure_shape=True)
            j_q = ns.jacobian(self.y_data_diff_1e38) @ self.q_proj
            w_q = j_q.T @ w_u @ j_q
            return 0.5 * (w_q + w_q.T)
        w_raw_diag = 1.0 / np.maximum(var_d, 1e-30)
        w_q = (self.q_proj.T * w_raw_diag[None, :]) @ self.q_proj
        return 0.5 * (w_q + w_q.T)

    def norm_shape_transform(
        self,
        *,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> NormShapeBlockTransform:
        return build_norm_shape_block_transform(
            self.widths,
            self.y_data_diff_1e38,
            self.cov_diff_1e38,
            shape_eig_tol=shape_eig_tol,
            eta_unfold=eta_unfold,
            label=f"microboone_gki_2310/{self.name}",
        )

    def build_wphys_nsbd_matrix(
        self,
        *,
        n_ref: float = 10000.0,
        shape_eig_tol: float = 1e-10,
        pure_shape: bool = True,
    ) -> np.ndarray:
        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol)
        return build_wphys_nsbd_from_var_d(ns, self._poisson_ref_var_d(n_ref=n_ref), pure_shape=pure_shape)

    def to_norm_shape_block_spec(
        self,
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> ExperimentBlockSpec:
        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol, eta_unfold=eta_unfold)
        return ExperimentBlockSpec(
            name=block_name or f"microboone_gki_2310_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=ns.u_data.copy(),
            c_tot=ns.c_nsbd.copy(),
            j_flux=None,
            w_phys=self.build_wphys_nsbd_matrix(n_ref=n_ref_wphys, shape_eig_tol=shape_eig_tol),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": "microboone_gki_2310",
                "observable": self.name,
                "unit": self.unit,
                "is_serial_2d": self.is_serial_2d,
                "has_wiener_svd_ac": True,
                "objective_mode": "norm_shape_bd",
                "ndof_shape": int(ns.ndof_shape),
                "sigma_log_rate": float(math.sqrt(max(ns.sigma_log_s2, 0.0))),
                "eta_unfold": float(eta_unfold),
            },
        )

    def score_prediction(self, y_pred_diff_1e38: np.ndarray) -> Dict[str, Any]:
        yp = np.asarray(y_pred_diff_1e38, dtype=np.float64).reshape(-1)
        if yp.shape != (self.n_bins,):
            raise ValueError(f"{self.name}: expected shape ({self.n_bins},), got {yp.shape}")
        r_phys = self.y_data_diff_1e38 - yp
        r_q = self.q_proj.T @ r_phys
        sc = whitened_quad_nll_and_coverage(
            r_q,
            self.c_proj,
            None,
            residual_phys=r_phys,
            sd_pred_phys=self.err_tot_diff_1e38,
        )
        int_data = float(np.sum(self.y_data_diff_1e38 * self.widths))
        int_pred = float(np.sum(yp * self.widths))
        sc.update(
            {
                "experiment": "microboone_gki_2310",
                "observable": self.name,
                "n_bins": self.n_bins,
                "cov": self.cov_diff_1e38,
                "y_data": self.y_data_diff_1e38,
                "pred": yp,
                "y_pred": yp,
                "y_pred_1e38": yp,
                "y_pred_proj": self.q_proj.T @ yp,
                "ac_matrix": self.ac_matrix,
                "integrated_data_1e38": int_data,
                "integrated_pred_1e38": int_pred,
                "rate_ratio": int_pred / max(int_data, 1e-30),
            }
        )
        return sc

    def to_experiment_block_spec(
        self,
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        return ExperimentBlockSpec(
            name=block_name or f"microboone_gki_2310_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=self.y_proj.copy(),
            c_tot=self.c_proj.copy(),
            j_flux=None,
            w_phys=self.build_wphys_matrix(n_ref=n_ref_wphys),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": "microboone_gki_2310",
                "observable": self.name,
                "unit": self.unit,
                "is_serial_2d": self.is_serial_2d,
                "has_wiener_svd_ac": True,
            },
        )


class MicroBooNEGKI2310Evaluator:
    """Evaluator for MicroBooNE arXiv:2310.06082 (PRD 109, 092007) CC1p0pi GKI observables on 40Ar."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        corr_eig_tol: float = 1e-11,
    ) -> None:
        import uproot

        self.data_dir = Path(data_dir)
        self.corr_eig_tol = float(corr_eig_tol)
        root_path = self.data_dir / "DataRelease.root"
        bin_scheme_path = self.data_dir / "BinScheme.txt"
        flux_path = self.data_dir / "bnb_numu_flux.txt"
        if not root_path.exists():
            raise FileNotFoundError(f"MicroBooNE GKI DataRelease.root not found: {root_path}")
        if not bin_scheme_path.exists():
            raise FileNotFoundError(f"MicroBooNE GKI BinScheme.txt not found: {bin_scheme_path}")
        if not flux_path.exists():
            raise FileNotFoundError(f"MicroBooNE GKI BNB flux not found: {flux_path}")

        self.flux = BNBFluxSpectrum.from_txt(flux_path)
        self.bin_scheme = _parse_bin_scheme(bin_scheme_path)
        self.observables: Dict[str, MicroBooNEGKIObservableData] = {}

        with uproot.open(root_path) as rf:
            for name in GKI_ALL_OBSERVABLES:
                label, unit = GKI_OBSERVABLE_META[name]
                h = rf[f"TotalUnc_{name}"]
                vals_raw = np.asarray(h.values(flow=False), dtype=np.float64)
                errs_raw = np.asarray(h.errors(flow=False), dtype=np.float64)
                cov_raw = np.asarray(rf[f"Cov_{name}"].values(flow=False), dtype=np.float64)
                cov_raw = 0.5 * (cov_raw + cov_raw.T)
                ac = np.asarray(rf[f"Ac_{name}"].values(flow=False), dtype=np.float64)

                sd_raw = np.sqrt(np.maximum(np.diag(cov_raw), 0.0))
                rel_diag = float(np.max(np.abs(sd_raw - errs_raw) / np.maximum(errs_raw, 1e-30)))
                if rel_diag > 1e-10:
                    raise ValueError(
                        f"MicroBooNE GKI {name}: Cov diagonal disagrees with TotalUnc ({rel_diag:.3e})"
                    )

                is_serial = name in GKI_2D_SERIAL_OBSERVABLES
                if not is_serial:
                    edges = np.asarray(h.axis(0).edges(flow=False), dtype=np.float64)
                    widths = np.diff(edges)
                    slice_bounds = None
                    y_diff = vals_raw
                    err_diff = errs_raw
                    cov_diff = cov_raw
                    y_int = vals_raw * widths
                    cov_int = (widths[:, None] * cov_raw) * widths[None, :]
                else:
                    edges = None
                    slice_bounds = self.bin_scheme[name]
                    widths = np.asarray([b["area"] for b in slice_bounds], dtype=np.float64)
                    y_int = vals_raw
                    cov_int = cov_raw
                    y_diff = vals_raw / widths
                    err_diff = errs_raw / widths
                    cov_diff = cov_raw / np.outer(widths, widths)
                cov_diff = 0.5 * (cov_diff + cov_diff.T)
                cov_int = 0.5 * (cov_int + cov_int.T)

                proj = corr_spd_projection(cov_diff, corr_eig_tol=self.corr_eig_tol)
                self.observables[name] = MicroBooNEGKIObservableData(
                    name=name,
                    label=label,
                    unit=unit,
                    is_serial_2d=is_serial,
                    edges=edges,
                    widths=widths,
                    slice_bounds=slice_bounds,
                    y_data_diff_1e38=y_diff,
                    err_tot_diff_1e38=err_diff,
                    cov_diff_1e38=cov_diff,
                    y_data_int_1e38=y_int,
                    cov_int_1e38=cov_int,
                    ac_matrix=ac,
                    corr_tot=proj["corr"],
                    q_proj=proj["q_proj"],
                    c_proj=proj["c_proj"],
                    y_proj=proj["q_proj"].T @ y_diff,
                    corr_eigvals=proj["corr_eigvals"],
                    n_null_dropped=proj["n_null_dropped"],
                    min_eig_c_proj=proj["min_eig_c_proj"],
                    cond_c_proj=proj["cond_c_proj"],
                    source_file=str(root_path),
                )

    @classmethod
    def load(cls, data_dir: str | Path, **kwargs: Any) -> "MicroBooNEGKI2310Evaluator":
        return cls(data_dir, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return GKI_ALL_OBSERVABLES

    def observable(self, name: str) -> MicroBooNEGKIObservableData:
        return self.observables[name]

    def _bin_serial_2d(
        self,
        name: str,
        kin: Dict[str, np.ndarray],
        sig: np.ndarray,
    ) -> np.ndarray:
        obs = self.observables[name]
        assert obs.slice_bounds is not None
        n_ev = int(sig.size)
        b_ids = np.full(n_ev, -1, dtype=np.int32)
        if name == "SerialDeltaPn_DeltaAlpha3Dq":
            sl_var = kin["alpha_3d_deg"]
            x_var = kin["pn"]
            slices = [(0.0, 45.0), (45.0, 90.0), (90.0, 135.0), (135.0, 180.0)]
        elif name == "SerialDeltaAlpha3Dq_DeltaPn":
            sl_var = kin["pn"]
            x_var = kin["alpha_3d_deg"]
            slices = [(0.0, 0.2), (0.2, 0.4), (0.4, float("inf"))]
        else:
            raise KeyError(name)

        for s_idx, (sl_lo, sl_hi) in enumerate(slices):
            matching = [i for i, b in enumerate(obs.slice_bounds) if abs(b["slice_lo"] - sl_lo) < 1e-6]
            g_start = matching[0]
            edges_s = np.asarray(
                [obs.slice_bounds[i]["lo"] for i in matching]
                + [obs.slice_bounds[matching[-1]]["hi"]],
                dtype=np.float64,
            )
            if s_idx == len(slices) - 1:
                in_sl = sig & (sl_var >= sl_lo) & (sl_var <= sl_hi)
            else:
                in_sl = sig & (sl_var >= sl_lo) & (sl_var < sl_hi)
            loc = bin_1d_clamped(x_var, edges_s, in_sl)
            hit = loc >= 0
            if np.any(hit):
                b_ids[hit] = (g_start + loc[hit]).astype(np.int32)
        return b_ids

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Sequence[str] = GKI_ALL_OBSERVABLES,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
    ) -> Dict[str, Any]:
        sel = select_microboone_gki_cc1p0pi(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        var_1d_map = {
            "DeltaPn": kin["pn"],
            "DeltaAlpha3Dq": kin["alpha_3d_deg"],
            "DeltaPhi3D": kin["phi_3d_deg"],
            "DeltaPnPar": kin["pn_par"],
            "DeltaPnPerp": kin["pn_perp"],
            "DeltaPnPerpx": kin["pn_perpx"],
            "DeltaPnPerpy": kin["pn_perpy"],
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            if not obs.is_serial_2d:
                assert obs.edges is not None
                b_ids = bin_1d_clamped(var_1d_map[oname], obs.edges, sig)
            else:
                b_ids = self._bin_serial_2d(oname, kin, sig)
            ind = indicator_from_bin_ids(b_ids, obs.n_bins)
            entry: Dict[str, Any] = {
                "indicator": ind,
                "bin_ids": b_ids,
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
        slot_mask: Optional[np.ndarray] = None,
        *,
        mean_sigma_tot_ar40_1e38: float,
        observable_names: Sequence[str] = ("DeltaPn", "DeltaAlpha3Dq", "DeltaPnPar", "DeltaPhi3D"),
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        inds = self.event_inclusive_bin_indicators(
            final_pdg,
            final_p4,
            slot_mask,
            observable_names=observable_names,
            weights=weights,
            beam_dir=beam_dir,
            compute_kish_cov=True,
        )
        sig_ar = float(mean_sigma_tot_ar40_1e38)
        results: Dict[str, Any] = {}
        for oname in observable_names:
            obs = self.observables[oname]
            ie = inds["observables"][oname]
            m_diff = obs.m_diff_from_inc_prob()
            y_pred = sig_ar * (m_diff @ ie["r_inc"])
            c_bank = (sig_ar * sig_ar) * (m_diff @ ie["cov_r_inc"] @ m_diff.T)
            c_bank = 0.5 * (c_bank + c_bank.T)
            c_bank_q = 0.5 * ((obs.q_proj.T @ c_bank @ obs.q_proj) + (obs.q_proj.T @ c_bank @ obs.q_proj).T)
            sc = obs.score_prediction(y_pred)
            sc["c_bank_1e38"] = c_bank
            sc["c_bank_proj"] = c_bank_q
            sc["r_inc"] = ie["r_inc"]
            sc["n_in_range"] = ie["n_in_range"]
            sc["ess"] = ie["ess"]
            results[oname] = sc
        out: Dict[str, Any] = {
            "experiment": "microboone_gki_2310",
            "n_events": inds["n_events"],
            "n_signal": inds["n_signal"],
            "signal_fraction": inds["signal_fraction"],
            "mean_sigma_tot_ar40_1e38": sig_ar,
            "obs": results,
            "observables": results,
        }
        for oname, sc in results.items():
            out[oname] = sc
        return out

    def to_experiment_block_spec(
        self,
        observable_name: str = "DeltaPn",
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> ExperimentBlockSpec:
        return self.observables[observable_name].to_experiment_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
        )

    def to_norm_shape_block_spec(
        self,
        observable_name: str = "DeltaPn",
        *,
        beamline: str = "bnb_fhc",
        channel: str = "nu14_Ar40",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> ExperimentBlockSpec:
        return self.observables[observable_name].to_norm_shape_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
            shape_eig_tol=shape_eig_tol,
            eta_unfold=eta_unfold,
        )


def load_release_plugin(
    info: ExperimentalReleaseInfo,
    *,
    data_root: str | Path | None = None,
    observables: Sequence[str] | None = None,
    e_min_support: float = 0.11,
    e_max_support: float = 9.0,
) -> LoadedExperimentalRelease:
    del e_min_support, e_max_support
    rel_dir = resolve_release_subdir(info.default_subdir, data_root=data_root)
    if rel_dir is None or not (rel_dir / "DataRelease.root").is_file():
        missing_path = f"<NUTMEG_DATA_DIR>/{info.default_subdir}/DataRelease.root"
        if rel_dir is not None:
            missing_path = str(rel_dir / "DataRelease.root")
        raise FileNotFoundError(
            f"MicroBooNE GKI arXiv:2310.06082 DataRelease.root not found at {missing_path}."
        )
    ev = MicroBooNEGKI2310Evaluator.load(rel_dir)
    chosen = tuple(observables) if observables else info.default_observables
    data = np.concatenate([ev.observables[k].y_data_diff_1e38 for k in chosen])
    cov = block_diag_covs([ev.observables[k].cov_diff_1e38 for k in chosen])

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
            mean_sigma_tot_ar40_1e38=float(mean_sigma_tot_1e38),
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
        target_stoichiometry=AR40_STOICHIOMETRY,
        citation=info.citation,
        units=info.units,
        observable_names=chosen,
        data=data,
        covariance=cov,
        flux_e_lo=ev.flux.e_lo.copy(),
        flux_e_hi=ev.flux.e_hi.copy(),
        flux_weights=ev.flux.flux_bin.copy(),
        backend=ev,
        kind="microboone_gki_2310",
        _predict_fn=_predict,
        _block_spec_fn=_block_spec,
    )
