"""Published differential cross-section observable container & block-spec export.

Provides :class:`PublishedObservable` (aliased as :class:`ExternalObservableData` for
backward compatibility) unifying 1D and serialized multi-differential published spectra
across T2K, MINERvA, and MicroBooNE data releases.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from nutmeg.uq.linalg import corr_spd_projection, whitened_quad_nll_and_coverage


@dataclass(frozen=True)
class PublishedObservable:
    """Single published differential cross-section observable in ``10^{-38} cm^2 / unit [/ nucleon]``."""

    experiment: str
    name: str
    label: str
    unit: str
    edges: np.ndarray
    widths: np.ndarray
    centers: np.ndarray
    y_data_1e38: np.ndarray
    err_tot_1e38: np.ndarray
    err_stat_1e38: Optional[np.ndarray]
    cov_tot_1e38: np.ndarray
    corr_tot: np.ndarray
    q_proj: np.ndarray
    c_proj: np.ndarray
    y_proj: np.ndarray
    corr_eigvals: np.ndarray
    n_null_dropped: int
    min_eig_c_proj: float
    cond_c_proj: float
    per_nucleon_scale: float
    normalization_kind: str
    release_variant: str
    source_file: str

    @classmethod
    def from_arrays(
        cls,
        *,
        experiment: str,
        name: str,
        label: str,
        unit: str,
        edges: np.ndarray,
        y_data_1e38: np.ndarray,
        cov_tot_1e38: np.ndarray,
        err_tot_1e38: Optional[np.ndarray] = None,
        err_stat_1e38: Optional[np.ndarray] = None,
        widths: Optional[np.ndarray] = None,
        centers: Optional[np.ndarray] = None,
        corr_eig_tol: float = 1e-11,
        per_nucleon_scale: float = 1.0,
        normalization_kind: str = "per_nucleon_CH",
        release_variant: str = "",
        source_file: str = "",
    ) -> "PublishedObservable":
        ed = np.asarray(edges, dtype=np.float64)
        yd = np.asarray(y_data_1e38, dtype=np.float64).reshape(-1)
        cov = np.asarray(cov_tot_1e38, dtype=np.float64)
        cov = 0.5 * (cov + cov.T)
        et = (
            np.sqrt(np.maximum(np.diag(cov), 0.0))
            if err_tot_1e38 is None
            else np.asarray(err_tot_1e38, dtype=np.float64).reshape(-1)
        )
        es = None if err_stat_1e38 is None else np.asarray(err_stat_1e38, dtype=np.float64).reshape(-1)
        w = np.diff(ed) if widths is None else np.asarray(widths, dtype=np.float64).reshape(-1)
        c = (
            0.5 * (ed[:-1] + ed[1:])
            if centers is None
            else np.asarray(centers, dtype=np.float64).reshape(-1)
        )
        proj = corr_spd_projection(cov, corr_eig_tol=float(corr_eig_tol))
        return cls(
            experiment=experiment,
            name=name,
            label=label,
            unit=unit,
            edges=ed,
            widths=w,
            centers=c,
            y_data_1e38=yd,
            err_tot_1e38=et,
            err_stat_1e38=es,
            cov_tot_1e38=cov,
            corr_tot=proj["corr"],
            q_proj=proj["q_proj"],
            c_proj=proj["c_proj"],
            y_proj=proj["q_proj"].T @ yd,
            corr_eigvals=proj["corr_eigvals"],
            n_null_dropped=proj["n_null_dropped"],
            min_eig_c_proj=proj["min_eig_c_proj"],
            cond_c_proj=proj["cond_c_proj"],
            per_nucleon_scale=float(per_nucleon_scale),
            normalization_kind=normalization_kind,
            release_variant=release_variant,
            source_file=str(source_file),
        )

    @property
    def n_bins(self) -> int:
        return int(self.y_data_1e38.size)

    @property
    def ndof(self) -> int:
        return int(self.y_proj.size)

    def m_diff_from_inc_prob(self) -> np.ndarray:
        """Linear map ``(M, M)`` converting ``<sigma> * r_inc`` -> ``dsigma/dX``."""
        return np.diag(self.per_nucleon_scale / self.widths)

    def m_proj_from_inc_prob(self) -> np.ndarray:
        """Linear map ``(ndof, M)`` into ``Q_proj`` SPD space."""
        return self.q_proj.T @ self.m_diff_from_inc_prob()

    def _poisson_ref_var_d(self, *, n_ref: float = 10000.0) -> np.ndarray:
        y = np.asarray(self.y_data_1e38, dtype=np.float64).reshape(-1)
        bw = np.maximum(np.asarray(self.widths, dtype=np.float64).reshape(-1), 1e-12)
        s_raw = np.maximum(y, 0.0) * bw
        sum_ref = max(float(np.sum(s_raw)), float(np.sum(np.abs(y) * bw)), 1e-12)
        s_pos = np.maximum(s_raw, 0.05 * sum_ref / max(y.size, 1))
        p_b = s_pos / float(np.sum(s_pos))
        return (p_b * (sum_ref * sum_ref) / float(n_ref)) / (bw * bw)

    def norm_shape_transform(
        self,
        *,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> Any:
        """Build Block-Diagonal Norm-Shape (``NSbd``) transform + covariances around ``y_data_1e38``."""
        from nutmeg.uq.tension import build_norm_shape_block_transform

        return build_norm_shape_block_transform(
            self.widths,
            self.y_data_1e38,
            self.cov_tot_1e38,
            shape_eig_tol=shape_eig_tol,
            eta_unfold=eta_unfold,
            label=f"{self.experiment}/{self.name}",
        )

    def build_wphys_matrix(self, *, n_ref: float = 10000.0, pure_shape: bool = True) -> np.ndarray:
        """Exposure- and ``C_syst``-invariant pure-physics Poisson ``W_phys`` in ``Q_proj`` space."""
        from nutmeg.uq.tension import build_wphys_nsbd_from_var_d

        var_d = self._poisson_ref_var_d(n_ref=n_ref)
        if pure_shape and self.n_bins > 1:
            ns = self.norm_shape_transform()
            w_u = build_wphys_nsbd_from_var_d(ns, var_d, pure_shape=True)
            j_q = ns.jacobian(self.y_data_1e38) @ self.q_proj
            w_q = j_q.T @ w_u @ j_q
            return 0.5 * (w_q + w_q.T)
        w_raw_diag = 1.0 / np.maximum(var_d, 1e-30)
        w_q = (self.q_proj.T * w_raw_diag[None, :]) @ self.q_proj
        return 0.5 * (w_q + w_q.T)

    def build_wphys_nsbd_matrix(
        self,
        *,
        n_ref: float = 10000.0,
        shape_eig_tol: float = 1e-10,
        pure_shape: bool = True,
    ) -> np.ndarray:
        """Pure-physics Poisson precision ``W_phys`` pushed forward into ``NSbd`` coordinates."""
        from nutmeg.uq.tension import build_wphys_nsbd_from_var_d

        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol)
        return build_wphys_nsbd_from_var_d(ns, self._poisson_ref_var_d(n_ref=n_ref), pure_shape=pure_shape)

    def to_norm_shape_block_spec(
        self,
        *,
        beamline: str,
        channel: str = "nu14_C12",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
        shape_eig_tol: float = 1e-10,
        eta_unfold: float = 0.0,
    ) -> Any:
        """Convert to Block-Diagonal Norm-Shape (``NSbd``) ``ExperimentBlockSpec`` (PPP-immune)."""
        from nutmeg.uq.tension import ExperimentBlockSpec

        ns = self.norm_shape_transform(shape_eig_tol=shape_eig_tol, eta_unfold=eta_unfold)
        return ExperimentBlockSpec(
            name=block_name or f"{self.experiment}_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=ns.u_data.copy(),
            c_tot=ns.c_nsbd.copy(),
            j_flux=None,
            w_phys=self.build_wphys_nsbd_matrix(n_ref=n_ref_wphys, shape_eig_tol=shape_eig_tol),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": self.experiment,
                "observable": self.name,
                "unit": self.unit,
                "release_variant": self.release_variant,
                "normalization_kind": self.normalization_kind,
                "per_nucleon_scale": self.per_nucleon_scale,
                "objective_mode": "norm_shape_bd",
                "ndof_shape": int(ns.ndof_shape),
                "sigma_log_rate": float(math.sqrt(max(ns.sigma_log_s2, 0.0))),
                "eta_unfold": float(eta_unfold),
            },
        )

    def score_prediction(self, y_pred_1e38: np.ndarray) -> Dict[str, Any]:
        """Score differential prediction ``(M,)`` in ``10^{-38} cm^2 / unit [/ nucleon]`` against data."""
        yp = np.asarray(y_pred_1e38, dtype=np.float64).reshape(-1)
        if yp.shape != (self.n_bins,):
            raise ValueError(f"{self.experiment}/{self.name}: expected shape ({self.n_bins},), got {yp.shape}")
        r_phys = self.y_data_1e38 - yp
        r_q = self.q_proj.T @ r_phys
        sc = whitened_quad_nll_and_coverage(
            r_q,
            self.c_proj,
            None,
            residual_phys=r_phys,
            sd_pred_phys=self.err_tot_1e38,
        )
        int_data = float(np.sum(self.y_data_1e38 * self.widths))
        int_pred = float(np.sum(yp * self.widths))
        sc.update(
            {
                "experiment": self.experiment,
                "observable": self.name,
                "n_bins": self.n_bins,
                "integrated_data_1e38": int_data,
                "integrated_pred_1e38": int_pred,
                "rate_ratio": int_pred / max(int_data, 1e-30),
                "pred": yp,
                "y_pred": yp,
                "y_pred_1e38": yp,
                "y_pred_proj": self.q_proj.T @ yp,
            }
        )
        return sc

    def to_experiment_block_spec(
        self,
        *,
        beamline: str,
        channel: str = "nu14_C12",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> Any:
        """Convert to ``ExperimentBlockSpec`` (``j_flux=None``, independent beamline ``rho = 0``)."""
        from nutmeg.uq.tension import ExperimentBlockSpec

        return ExperimentBlockSpec(
            name=block_name or f"{self.experiment}_{self.name}",
            beamline=str(beamline),
            channel=str(channel),
            y_data=self.y_proj.copy(),
            c_tot=self.c_proj.copy(),
            j_flux=None,
            w_phys=self.build_wphys_matrix(n_ref=n_ref_wphys),
            unit_scale_to_1e38=1.0,
            metadata={
                "experiment": self.experiment,
                "observable": self.name,
                "unit": self.unit,
                "release_variant": self.release_variant,
                "normalization_kind": self.normalization_kind,
                "per_nucleon_scale": self.per_nucleon_scale,
            },
        )


ExternalObservableData = PublishedObservable
