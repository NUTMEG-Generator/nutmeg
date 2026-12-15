"""MicroBooNE arXiv:2609.40237 + arXiv:2402.19216 joint BNB rate+shape target & W_phys builders.

Relocated from ``nutmeg.uq.joint_rate_shape`` so all MicroBooNE release-specific logic
lives under ``nutmeg.experiments.microboone`` while consuming generic multi-experiment
math from ``nutmeg.uq.{tension,rate_flux}``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from nutmeg.experiments.microboone.cc0pi_np_2609 import (
    EventEvaluationResult,
    MicroBooNE260940237Operator,
)
from nutmeg.experiments.microboone.ccinc_2402 import (
    BLOCKS_1D,
    NON_REDUNDANT_1D_BLOCKS,
    SIGMA_1E38_TO_1E36,
    MicroBooNE240219216Evaluator,
)
from nutmeg.uq.rate_flux import BNBSharedFluxBasis
from nutmeg.uq.tension import (
    ExperimentBlockSpec,
    MultiExperimentRateShapeTarget,
    build_norm_shape_block_transform,
    compute_joint_kish_mc_cov,
)


def compute_microboone_2609_2402_joint_kish_cov(
    ev_2609: EventEvaluationResult,
    ind_inc_2402: Mapping[str, Mapping[str, np.ndarray]],
    z_2609: Mapping[str, Any],
    j_op_2402: Mapping[str, Any],
    mean_sigma_tot_1e38: float,
    *,
    weights: Optional[np.ndarray] = None,
    block_names_2402: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    name_2609: str = "microboone_2609",
    name_2402: str = "microboone_2402_1d",
    chunk_size: int = 32768,
) -> Dict[str, Any]:
    """Exact joint Kish MC covariance across MicroBooNE ``2609`` + ``2402`` on the same BNB batch."""
    n_inc = int(ev_2609.n_events)
    if n_inc == 0:
        raise ValueError("ev_2609 has zero inclusive events")

    bin_idx_2609 = np.asarray(z_2609["bin_indices"], dtype=np.int64)
    ind_sig = ev_2609.sparse_indicator()
    sig_rows = np.flatnonzero(ev_2609.signal_mask)
    if sig_rows.size > 0:
        ind_sig_sub = ind_sig[:, bin_idx_2609].tocoo()
        ind_2609_inc = sp.csr_matrix(
            (ind_sig_sub.data, (sig_rows[ind_sig_sub.row], ind_sig_sub.col)),
            shape=(n_inc, int(bin_idx_2609.size)),
            dtype=np.float64,
        )
    else:
        ind_2609_inc = sp.csr_matrix((n_inc, int(bin_idx_2609.size)), dtype=np.float64)

    ind_2402_parts = []
    for bname in block_names_2402:
        arr = np.asarray(ind_inc_2402[bname]["indicator"], dtype=np.float64)
        if arr.shape[0] != n_inc:
            raise ValueError(
                f"2402 indicator for {bname!r} has {arr.shape[0]} rows != ev_2609.n_events ({n_inc})"
            )
        ind_2402_parts.append(arr)
    ind_2402_all = np.concatenate(ind_2402_parts, axis=1)

    sig_38 = float(mean_sigma_tot_1e38)
    sig_36 = SIGMA_1E38_TO_1E36 * sig_38
    l_2609 = sig_38 * (
        np.asarray(z_2609["t_map"], dtype=np.float64) @ np.asarray(z_2609["ac_sub"], dtype=np.float64)
    )
    q_2402 = np.asarray(j_op_2402["q_joint"], dtype=np.float64)
    m_diff_2402 = np.asarray(j_op_2402["m_diff_from_inc_prob_joint"], dtype=np.float64)
    l_2402 = sig_36 * (q_2402.T @ m_diff_2402)

    w_dict = {"bnb_shared": np.asarray(weights, dtype=np.float64)} if weights is not None else None
    return compute_joint_kish_mc_cov(
        {name_2609: ind_2609_inc, name_2402: ind_2402_all},
        exp_order=(name_2609, name_2402),
        weights_by_batch=w_dict,
        sample_batch_ids={name_2609: "bnb_shared", name_2402: "bnb_shared"},
        linear_maps_by_exp={name_2609: l_2609, name_2402: l_2402},
        chunk_size=chunk_size,
    )


def build_2609_wphys_matrix(
    z_tr: Mapping[str, Any],
    op: MicroBooNE260940237Operator,
    *,
    n_ref: float = 10000.0,
) -> np.ndarray:
    """Build exposure- and ``C_syst``-invariant pure-physics Poisson ``W_phys`` for ``2609`` rate+shape."""
    sub_idx = np.asarray(z_tr["bin_indices"], dtype=np.int64)
    d_sub = np.asarray(z_tr["d_raw"], dtype=np.float64)
    lift_to_fold = np.asarray(z_tr["u_sub"], dtype=np.float64) @ np.asarray(z_tr["vr_sub"], dtype=np.float64)
    ndof_tr = int(lift_to_fold.shape[1])

    g2loc = {int(g): loc for loc, g in enumerate(sub_idx)}
    w_phys = np.zeros((ndof_tr, ndof_tr), dtype=np.float64)
    for b in list(z_tr["blocks"]):
        loc_pos = np.array(
            [
                g2loc[int(e["global_bin"])]
                for e in op.bins
                if int(e["block"]) == int(b) and int(e["global_bin"]) in g2loc
            ],
            dtype=np.int64,
        )
        if loc_pos.size < 2:
            continue
        s_b = d_sub[loc_pos]
        sum_b = float(np.sum(s_b))
        p_b = np.maximum(s_b / max(sum_b, 1e-30), 1e-6)
        p_b = p_b / float(np.sum(p_b))
        j_b = lift_to_fold[loc_pos, :]
        sum_ref = max(sum_b, 1e-6)
        c_ref_diag = np.maximum(p_b, 1e-6) * ((sum_ref * sum_ref) / float(n_ref))
        w_phys_m = np.diag(1.0 / c_ref_diag)
        w_phys += j_b.T @ w_phys_m @ j_b
    return 0.5 * (w_phys + w_phys.T)


def build_2402_wphys_matrix(
    ev2402: MicroBooNE240219216Evaluator,
    *,
    block_names: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    corr_eig_tol: float = 1e-11,
    n_ref: float = 10000.0,
) -> np.ndarray:
    """Build exposure- and ``C_syst``-invariant pure-physics Poisson ``W_phys`` for ``2402`` rate+shape."""
    jop = ev2402.joint_rate_shape_operator(block_names=block_names, corr_eig_tol=corr_eig_tol)
    q_j = np.asarray(jop["q_joint"], dtype=np.float64)
    d_j = np.asarray(jop["d_diff_joint"], dtype=np.float64)
    w_j = np.asarray(jop["widths"], dtype=np.float64)
    block_slices: Dict[str, slice] = jop["block_slices"]

    w_phys_raw_diag = np.zeros(int(d_j.size), dtype=np.float64)
    for bname in jop["block_names"]:
        sl = block_slices[bname]
        d_b = np.maximum(d_j[sl], 0.0)
        bw = np.maximum(w_j[sl], 1e-12)
        s_b = d_b * bw
        sum_b = float(np.sum(s_b))
        p_b = np.maximum(s_b / max(sum_b, 1e-30), 1e-6)
        p_b = p_b / float(np.sum(p_b))
        sum_ref = max(sum_b, 1e-12)
        var_s = np.maximum(p_b, 1e-6) * ((sum_ref * sum_ref) / float(n_ref))
        var_d = var_s / (bw * bw)
        w_phys_raw_diag[sl] = 1.0 / np.maximum(var_d, 1e-30)

    w_phys_q = (q_j.T * w_phys_raw_diag[None, :]) @ q_j
    return 0.5 * (w_phys_q + w_phys_q.T)


def calibrate_bnb_shared_flux_for_joint(
    z_2609: Mapping[str, Any],
    ev2402: MicroBooNE240219216Evaluator,
    e_mid_gev: np.ndarray,
    *,
    h_tr_2609: Optional[np.ndarray] = None,
    h_diff_2402: Optional[np.ndarray] = None,
    y_ref_2402: Optional[np.ndarray] = None,
    block_names_2402: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    corr_eig_tol: float = 1e-11,
    n_poly: int = 2,
    ridge: float = 5e-2,
    max_modes: Optional[int] = None,
) -> Tuple[BNBSharedFluxBasis, np.ndarray, np.ndarray]:
    """Calibrate ``BNBSharedFluxBasis`` on ``2609`` and map ``J_flux_2402`` cleanly without Runge blowup."""
    j_flux_2609 = np.asarray(z_2609["woodbury_j_flux"], dtype=np.float64)
    c_flux_pot = np.asarray(z_2609["c_flux_pot_rs"], dtype=np.float64)
    n_f = int(j_flux_2609.shape[1]) if max_modes is None else min(int(max_modes), int(j_flux_2609.shape[1]))
    j_flux_2609 = j_flux_2609[:, :n_f]

    if h_tr_2609 is not None:
        basis = BNBSharedFluxBasis.from_2609_cov_flux(
            e_mid_gev,
            c_flux_pot,
            m_energy_to_t_2609=h_tr_2609,
            max_modes=n_f,
            n_poly=int(n_poly),
            j_flux_2609=j_flux_2609,
            ridge=float(ridge),
        )
    else:
        y_ref_2609 = np.asarray(z_2609["y_data"], dtype=np.float64)
        if "generator_keys" in z_2609 and "generator_y_rs" in z_2609:
            gkeys = [str(k) for k in z_2609["generator_keys"]]
            if "Hist_MicroBooNE_Tune" in gkeys:
                y_ref_2609 = np.asarray(
                    z_2609["generator_y_rs"][gkeys.index("Hist_MicroBooNE_Tune")], dtype=np.float64
                )
        basis = BNBSharedFluxBasis.from_2609_cov_flux(
            e_mid_gev,
            c_flux_pot,
            m_energy_to_t_2609=None,
            max_modes=n_f,
            n_poly=1,
            j_flux_2609=j_flux_2609,
            y_ref_2609=y_ref_2609,
            ridge=float(ridge),
        )

    jop = ev2402.joint_rate_shape_operator(block_names=block_names_2402, corr_eig_tol=corr_eig_tol)
    q_2402 = np.asarray(jop["q_joint"], dtype=np.float64)
    if h_diff_2402 is not None:
        j_flux_2402 = basis.build_target_flux_jacobian(h_diff_2402, q_proj=q_2402)
    else:
        if y_ref_2402 is None:
            y_ref_2402 = np.concatenate(
                [
                    ev2402.ac[BLOCKS_1D[b][0] : BLOCKS_1D[b][1], BLOCKS_1D[b][0] : BLOCKS_1D[b][1]]
                    @ ev2402.pred_ub[BLOCKS_1D[b][0] : BLOCKS_1D[b][1]]
                    for b in block_names_2402
                ]
            )
        j_flux_2402 = basis.build_target_flux_jacobian(y_pred_target=y_ref_2402, q_proj=q_2402)
    return basis, j_flux_2609, j_flux_2402


def build_nsbd_split_specs_with_flux(
    *,
    name: str,
    beamline: str,
    channel: str,
    y_data: np.ndarray,
    c_tot: np.ndarray,
    w_norm: np.ndarray,
    w_phys_raw: Optional[np.ndarray] = None,
    j_flux: Optional[np.ndarray] = None,
    c_stat: Optional[np.ndarray] = None,
    c_flux_pot: Optional[np.ndarray] = None,
    c_det_other: Optional[np.ndarray] = None,
    j_det: Optional[np.ndarray] = None,
    unit_scale_to_1e38: float = 1.0,
    max_flux_eig_frac: float = 0.95,
    shape_eig_tol: float = 1e-10,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[ExperimentBlockSpec, ExperimentBlockSpec, Any, np.ndarray]:
    """Split a flux-coupled dataset into ``(__norm, __shape)`` ``ExperimentBlockSpec``s."""
    yd = np.asarray(y_data, dtype=np.float64).reshape(-1)
    ct = 0.5 * (np.asarray(c_tot, dtype=np.float64) + np.asarray(c_tot, dtype=np.float64).T)
    wn = np.asarray(w_norm, dtype=np.float64).reshape(-1)
    ns = build_norm_shape_block_transform(wn, yd, ct, shape_eig_tol=shape_eig_tol, label=name)
    j_d = ns.jacobian(yd)
    j_n = j_d[:1, :]
    j_s = j_d[1:, :]

    if w_phys_raw is not None:
        wp_raw = 0.5 * (np.asarray(w_phys_raw, dtype=np.float64) + np.asarray(w_phys_raw, dtype=np.float64).T)
        try:
            l_wp = sla.cholesky(wp_raw, lower=True, check_finite=False)
            c_phys_raw = sla.cho_solve(
                (l_wp, True), np.eye(yd.size, dtype=np.float64), check_finite=False
            )
        except sla.LinAlgError:
            c_phys_raw = np.linalg.pinv(wp_raw, rcond=1e-12)
        c_phys_u = 0.5 * ((j_d @ c_phys_raw @ j_d.T) + (j_d @ c_phys_raw @ j_d.T).T)
        try:
            l_cpu = sla.cholesky(c_phys_u, lower=True, check_finite=False)
        except sla.LinAlgError:
            ridge = 1e-12 * max(float(np.max(np.diag(c_phys_u))), 1e-30)
            l_cpu = sla.cholesky(
                c_phys_u + ridge * np.eye(ns.ndof, dtype=np.float64),
                lower=True,
                check_finite=False,
            )
        w_phys_u = sla.cho_solve((l_cpu, True), np.eye(ns.ndof, dtype=np.float64), check_finite=False)
        w_phys_u = 0.5 * (w_phys_u + w_phys_u.T)
        w_phys_n = w_phys_u[:1, :1].copy()
        w_phys_s = (
            0.5 * (w_phys_u[1:, 1:] + w_phys_u[1:, 1:].T)
            if ns.ndof_shape > 0
            else np.zeros((0, 0), dtype=np.float64)
        )
    else:
        w_phys_n, w_phys_s = None, None

    def _proj_opt_mat(mat: Optional[np.ndarray], j_m: np.ndarray) -> Optional[np.ndarray]:
        if mat is None:
            return None
        a = np.asarray(mat, dtype=np.float64)
        return 0.5 * ((j_m @ a @ j_m.T) + (j_m @ a @ j_m.T).T)

    jf_arr = None if j_flux is None else np.asarray(j_flux, dtype=np.float64)
    jd_arr = None if j_det is None else np.asarray(j_det, dtype=np.float64)
    base_meta = dict(metadata or {})
    meta_n = {
        **base_meta,
        "objective_mode": "norm_shape_bd",
        "nsbd_part": "norm",
        "sigma_log_rate": math.sqrt(max(ns.sigma_log_s2, 0.0)),
    }
    meta_s = {
        **base_meta,
        "objective_mode": "norm_shape_bd",
        "nsbd_part": "shape",
        "ndof_shape": int(ns.ndof_shape),
    }

    spec_n = ExperimentBlockSpec(
        name=f"{name}__norm",
        beamline=f"{beamline}__norm",
        channel=str(channel),
        y_data=ns.u_data[:1].copy(),
        c_tot=ns.c_nsbd[:1, :1].copy(),
        j_flux=(j_n @ jf_arr) if jf_arr is not None else None,
        c_stat=_proj_opt_mat(c_stat, j_n),
        c_flux_pot=_proj_opt_mat(c_flux_pot, j_n),
        c_det_other=_proj_opt_mat(c_det_other, j_n),
        j_det=(j_n @ jd_arr) if jd_arr is not None else None,
        w_phys=w_phys_n,
        unit_scale_to_1e38=float(unit_scale_to_1e38),
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata=meta_n,
    )
    spec_s = ExperimentBlockSpec(
        name=f"{name}__shape",
        beamline=f"{beamline}__shape",
        channel=str(channel),
        y_data=ns.u_data[1:].copy(),
        c_tot=ns.c_nsbd[1:, 1:].copy(),
        j_flux=(j_s @ jf_arr) if jf_arr is not None else None,
        c_stat=_proj_opt_mat(c_stat, j_s),
        c_flux_pot=_proj_opt_mat(c_flux_pot, j_s),
        c_det_other=_proj_opt_mat(c_det_other, j_s),
        j_det=(j_s @ jd_arr) if jd_arr is not None else None,
        w_phys=w_phys_s,
        unit_scale_to_1e38=float(unit_scale_to_1e38),
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata=meta_s,
    )
    return spec_n, spec_s, ns, ns.c_full_ns.copy()


def build_microboone_2609_2402_joint_target(
    z_2609: Mapping[str, Any],
    ev2402: MicroBooNE240219216Evaluator,
    op_2609: MicroBooNE260940237Operator,
    e_mid_gev: np.ndarray,
    *,
    flux_corr_rho: float = 1.0,
    split_name_2609: Optional[str] = None,
    block_names_2402: Sequence[str] = NON_REDUNDANT_1D_BLOCKS,
    corr_eig_tol_2402: float = 1e-11,
    h_tr_2609: Optional[np.ndarray] = None,
    h_diff_2402: Optional[np.ndarray] = None,
    y_ref_2402: Optional[np.ndarray] = None,
    flux_n_poly: int = 2,
    flux_ridge: float = 5e-2,
    max_flux_eig_frac: float = 0.95,
    opaque_max_flux_eig_frac: float = 0.85,
    det_split_frac: float = 0.80,
    n_ref_wphys: float = 10000.0,
    extra_experiments: Optional[Sequence[ExperimentBlockSpec]] = None,
    objective_mode: str = "additive",
) -> Tuple[MultiExperimentRateShapeTarget, BNBSharedFluxBasis, Dict[str, Any]]:
    """Build the canonical MicroBooNE ``2609.40237 + 2402.19216`` joint rate+shape target."""
    sname = (
        str(split_name_2609)
        if split_name_2609 is not None
        else (str(np.asarray(z_2609["split_name"]).item()) if "split_name" in z_2609 else "split")
    )
    name_2609 = f"microboone_2609_{sname}"
    name_2402 = "microboone_2402_1d"

    flux_basis, j_flux_2609, j_flux_2402 = calibrate_bnb_shared_flux_for_joint(
        z_2609,
        ev2402,
        e_mid_gev,
        h_tr_2609=h_tr_2609,
        h_diff_2402=h_diff_2402,
        y_ref_2402=y_ref_2402,
        block_names_2402=block_names_2402,
        corr_eig_tol=corr_eig_tol_2402,
        n_poly=flux_n_poly,
        ridge=flux_ridge,
    )

    jop = ev2402.joint_rate_shape_operator(block_names=block_names_2402, corr_eig_tol=corr_eig_tol_2402)
    q_2402 = np.asarray(jop["q_joint"], dtype=np.float64)
    y_data_2402 = q_2402.T @ np.asarray(jop["d_diff_joint"], dtype=np.float64)
    c_tot_2402 = np.asarray(jop["c_q_joint"], dtype=np.float64)

    w_phys_2609 = build_2609_wphys_matrix(z_2609, op_2609, n_ref=n_ref_wphys)
    w_phys_2402 = build_2402_wphys_matrix(
        ev2402, block_names=block_names_2402, corr_eig_tol=corr_eig_tol_2402, n_ref=n_ref_wphys
    )

    obj_mode = str(objective_mode).strip().lower()
    if obj_mode not in ("additive", "norm_shape_bd"):
        raise ValueError(
            f"Unsupported objective_mode={objective_mode!r}; expected 'additive' or 'norm_shape_bd'"
        )

    spec_2609 = ExperimentBlockSpec(
        name=name_2609,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=np.asarray(z_2609["y_data"], dtype=np.float64),
        c_tot=np.asarray(z_2609["c_tot_rs"], dtype=np.float64),
        j_flux=j_flux_2609,
        c_stat=np.asarray(z_2609["c_stat_rs"], dtype=np.float64),
        c_flux_pot=np.asarray(z_2609["c_flux_pot_rs"], dtype=np.float64),
        c_det_other=np.asarray(z_2609["c_det_other_rs"], dtype=np.float64),
        j_det=(
            np.asarray(z_2609["woodbury_j_det_only"], dtype=np.float64)
            if "woodbury_j_det_only" in z_2609
            else None
        ),
        w_phys=w_phys_2609,
        unit_scale_to_1e38=1.0,
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata={"split_name": sname, "units": "1e-38_cm2_per_Ar"},
    )
    spec_2402 = ExperimentBlockSpec(
        name=name_2402,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=y_data_2402,
        c_tot=c_tot_2402,
        j_flux=j_flux_2402,
        c_stat=None,
        c_flux_pot=None,
        c_det_other=None,
        j_det=None,
        w_phys=w_phys_2402,
        unit_scale_to_1e38=1.0 / SIGMA_1E38_TO_1E36,
        max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        metadata={"block_names": list(block_names_2402), "units": "1e-36_cm2_per_Ar_per_GeV"},
    )

    if obj_mode == "additive":
        all_specs: List[ExperimentBlockSpec] = [spec_2609, spec_2402]
        if extra_experiments:
            all_specs.extend(extra_experiments)

        target = MultiExperimentRateShapeTarget.from_experiments(
            all_specs,
            flux_corr_rho=float(flux_corr_rho),
            max_flux_eig_frac=float(max_flux_eig_frac),
            opaque_max_flux_eig_frac=float(opaque_max_flux_eig_frac),
            det_split_frac=float(det_split_frac),
        )
        jop["objective_mode"] = "additive"
        return target, flux_basis, jop

    mb_add = MultiExperimentRateShapeTarget.from_experiments(
        [spec_2609, spec_2402],
        flux_corr_rho=float(flux_corr_rho),
        max_flux_eig_frac=float(max_flux_eig_frac),
        opaque_max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        det_split_frac=float(det_split_frac),
    )

    if "c_norm" in z_2609:
        w_2609 = np.asarray(z_2609["c_norm"], dtype=np.float64)
    else:
        e_all_26 = np.ones(len(z_2609["bin_indices"]), dtype=np.float64) / float(
            max(len(z_2609["blocks"]), 1)
        )
        w_2609 = np.asarray(z_2609["vr_sub"], dtype=np.float64).T @ e_all_26
    s26_n, s26_s, ns_2609, _ = build_nsbd_split_specs_with_flux(
        name=name_2609,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=np.asarray(z_2609["y_data"], dtype=np.float64),
        c_tot=np.asarray(z_2609["c_tot_rs"], dtype=np.float64),
        w_norm=w_2609,
        w_phys_raw=w_phys_2609,
        j_flux=j_flux_2609,
        c_stat=np.asarray(z_2609["c_stat_rs"], dtype=np.float64),
        c_flux_pot=np.asarray(z_2609["c_flux_pot_rs"], dtype=np.float64),
        c_det_other=np.asarray(z_2609["c_det_other_rs"], dtype=np.float64),
        j_det=(
            np.asarray(z_2609["woodbury_j_det_only"], dtype=np.float64)
            if "woodbury_j_det_only" in z_2609
            else None
        ),
        unit_scale_to_1e38=1.0,
        max_flux_eig_frac=float(max_flux_eig_frac),
        metadata={"split_name": sname, "units": "1e-38_cm2_per_Ar"},
    )

    inc_2402_blocks = ("0pNp_Emuon", "0pNp_CosThetaMu", "Kp", "Pmult")
    present_inc = [b for b in inc_2402_blocks if b in jop["block_slices"]]
    w_raw_2402 = np.zeros_like(np.asarray(jop["widths"], dtype=np.float64))
    if present_inc:
        for bn in present_inc:
            sl_b = jop["block_slices"][bn]
            w_raw_2402[sl_b] = np.asarray(jop["widths"], dtype=np.float64)[sl_b] / float(
                len(present_inc)
            )
    else:
        w_raw_2402 = np.asarray(jop["widths"], dtype=np.float64) / float(max(len(jop["block_names"]), 1))
    w_2402_q = q_2402.T @ w_raw_2402
    s24_n, s24_s, ns_2402, _ = build_nsbd_split_specs_with_flux(
        name=name_2402,
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=y_data_2402,
        c_tot=c_tot_2402,
        w_norm=w_2402_q,
        w_phys_raw=w_phys_2402,
        j_flux=j_flux_2402,
        c_stat=None,
        c_flux_pot=None,
        c_det_other=None,
        j_det=None,
        unit_scale_to_1e38=1.0 / SIGMA_1E38_TO_1E36,
        max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        metadata={"block_names": list(block_names_2402), "units": "1e-36_cm2_per_Ar_per_GeV"},
    )

    all_specs = [s26_n, s26_s, s24_n, s24_s]
    bl_rho: Dict[str, float] = {
        "bnb__norm": float(flux_corr_rho),
        "bnb__shape": float(flux_corr_rho),
    }
    if extra_experiments:
        all_specs.extend(extra_experiments)
        for ex in extra_experiments:
            if ex.beamline not in bl_rho:
                bl_rho[ex.beamline] = 0.0

    target = MultiExperimentRateShapeTarget.from_experiments(
        all_specs,
        flux_corr_rho=0.0,
        beamline_rho=bl_rho,
        max_flux_eig_frac=float(max_flux_eig_frac),
        opaque_max_flux_eig_frac=float(opaque_max_flux_eig_frac),
        det_split_frac=float(det_split_frac),
    )
    j_mb_ns = sla.block_diag(
        ns_2609.jacobian(np.asarray(z_2609["y_data"], dtype=np.float64)),
        ns_2402.jacobian(y_data_2402),
    )
    c_mb_full_ns = 0.5 * (
        (j_mb_ns @ mb_add.c_joint @ j_mb_ns.T) + (j_mb_ns @ mb_add.c_joint @ j_mb_ns.T).T
    )
    jop["objective_mode"] = "norm_shape_bd"
    jop["ns_2609"] = ns_2609
    jop["ns_2402"] = ns_2402
    jop["c_mb_full_ns"] = c_mb_full_ns
    return target, flux_basis, jop
