"""Comprehensive unit and real-data closure tests for MicroBooNE rate+shape operators (2609.40237 & 2402.19216)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from nutmeg.experiments.kinematics import PROTON_MASS_GEV
from nutmeg.experiments.microboone.cc0pi_np_2609 import (
    N_BLOCKS,
    N_GLOBAL_BINS,
    MicroBooNE260940237Operator,
    build_rate_shape_target_from_root,
)
from nutmeg.experiments.microboone.ccinc_2402 import (
    BLOCKS_1D,
    NON_REDUNDANT_1D_BLOCKS,
    SIGMA_1E38_TO_1E36,
    MicroBooNE240219216Evaluator,
)
from nutmeg.uq.rate_flux import BNBFluxSpectrum

DATA_2609_DIR = Path("data/experimental/microboone_2609_40237")
ROOT_2609_PATH = DATA_2609_DIR / "DataRelease.root"
BINS_2609_PATH = DATA_2609_DIR / "bin_definitions.json"
FLUX_PATH = DATA_2609_DIR / "bnb_numu_flux_2402_19216.txt"
TARGETS_2609_DIR = DATA_2609_DIR / "targets"
CHI2_EXAMPLE_PATH = DATA_2609_DIR / "scripts" / "chi2_example.py"

DATA_2402_DIR = Path("data/experimental/microboone_2402_19216")


def _make_p4(px: float, py: float, pz: float, mass: float) -> list[float]:
    e = float(np.sqrt(px * px + py * py + pz * pz + mass * mass))
    return [e, px, py, pz]


@pytest.mark.skipif(not ROOT_2609_PATH.exists(), reason="2609.40237 DataRelease.root not present")
def test_2609_rate_shape_full_and_splits_match_official_chi2_example():
    """Verify full 145-DoF rate+shape chi2 matches official chi2_example.py to < 1e-8 across all 17 generators."""
    spec = importlib.util.spec_from_file_location("ub2609_chi2_example", CHI2_EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    chi2_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chi2_mod)

    reader = chi2_mod.Reader(str(ROOT_2609_PATH))
    data_raw = reader.hist("Hist_Data")
    cov_tot = reader.matrix("Cov_Total")
    u_inv = np.linalg.inv(reader.matrix("Unfolding_Matrix"))
    vr = chi2_mod.range_projection(reader.matrix("Combination_Matrix"))
    assert vr.shape == (N_GLOBAL_BINS, 145)

    tgt_full = build_rate_shape_target_from_root(ROOT_2609_PATH, split_name="full")
    assert tgt_full.ndof == 145
    assert len(tgt_full.generator_chi2_exact) == 17

    for pred_key in reader.predictions():
        pred_vec = reader.hist(pred_key)
        ref_chi2 = chi2_mod.global_chi2(data_raw - pred_vec, cov_tot, u_inv, vr)
        got_chi2 = tgt_full.generator_chi2_exact[pred_key]
        assert abs(got_chi2 - ref_chi2) < 1e-8, f"{pred_key}: got {got_chi2}, ref {ref_chi2}"

    assert abs(tgt_full.generator_chi2_exact["Hist_MicroBooNE_Tune"] - 569.919873) < 1e-4
    assert abs(tgt_full.generator_chi2_exact["Hist_NuWro_v25.11.1"] - 678.663497) < 1e-4

    # Verify all 5 split DoFs and saved NPZ + summary artifacts
    expected_dofs = {
        "split_a_train": 94,
        "split_a_holdout": 55,
        "split_b_train": 81,
        "split_b_holdout": 68,
        "full": 145,
    }
    summary_path = TARGETS_2609_DIR / "targets_rate_shape_summary.json"
    assert summary_path.exists(), "Missing targets_rate_shape_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["observable_mode"] == "rate_shape"

    for sname, exp_dof in expected_dofs.items():
        tgt = build_rate_shape_target_from_root(ROOT_2609_PATH, split_name=sname)
        assert tgt.ndof == exp_dof
        npz_path = TARGETS_2609_DIR / f"uboone_2609_40237_rs_{sname}.npz"
        assert npz_path.exists(), f"Missing {npz_path}"
        z = np.load(npz_path, allow_pickle=True)
        assert str(z["observable_mode"]) == "rate_shape"
        assert str(z["woodbury_mode"]) == "partitioned_split"
        assert int(z["woodbury_n_flux"]) == tgt.n_flux
        np.testing.assert_allclose(z["y_data"], tgt.y_data, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(z["c_tot_rs"], tgt.c_tot_rs, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(z["c_flux_pot_rs"], tgt.c_flux_pot_rs, rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(z["woodbury_nu_op_flux"], tgt.nu_op_flux, rtol=0.0, atol=1e-14)
        assert summary["splits"][sname]["ndof"] == exp_dof


@pytest.mark.skipif(not ROOT_2609_PATH.exists(), reason="2609.40237 DataRelease.root not present")
def test_2609_partitioned_woodbury_exact_closure_and_dense_nuisance_parity():
    """Verify partitioned (J_flux, J_det) Woodbury closure < 1e-12, dense solve parity, and linear Jacobian."""
    for sname in ("split_a_train", "split_b_train", "full"):
        tgt = build_rate_shape_target_from_root(ROOT_2609_PATH, split_name=sname)
        # Exact additive covariance decomposition in T-space
        np.testing.assert_allclose(
            tgt.c_flux_pot_rs + tgt.c_det_other_rs,
            tgt.c_syst_rs,
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            tgt.c_stat_rs + tgt.c_syst_rs,
            tgt.c_tot_rs,
            rtol=1e-14,
            atol=1e-15,
        )
        # Exact diagonal preservation in unregularized partitioned Woodbury
        c_recon_raw = (
            tgt.c_stat_rs
            + tgt.j_flux @ tgt.j_flux.T
            + tgt.j_det_only @ tgt.j_det_only.T
            + np.diag(tgt.rem_flux_diag + tgt.rem_det_diag)
        )
        np.testing.assert_allclose(np.diag(c_recon_raw), np.diag(tgt.c_tot_rs), rtol=1e-14, atol=1e-15)
        assert tgt.woodbury_raw.woodbury_rel_err < 1e-10
        assert tgt.woodbury_reg.woodbury_rel_err < 1e-10

    # Full-rank untruncated partitioned Woodbury reproduces exact C_tot and exact chi2 to < 1e-12
    tgt_exact = build_rate_shape_target_from_root(
        ROOT_2609_PATH,
        split_name="split_a_train",
        flux_var_frac=1.0,
        det_var_frac=1.0,
        max_flux_rank=None,
        mc_var_scale=0.0,
        diag_floor_rel=0.0,
    )
    rel_cov_err = np.linalg.norm(tgt_exact.woodbury_raw.c_wood - tgt_exact.c_tot_rs) / np.linalg.norm(tgt_exact.c_tot_rs)
    assert rel_cov_err < 1e-13
    for k, chi2_ex in tgt_exact.generator_chi2_exact.items():
        chi2_wb = tgt_exact.generator_chi2_woodbury_raw[k]
        assert abs(chi2_wb - chi2_ex) / max(chi2_ex, 1.0) < 1e-12, f"{k}: wb={chi2_wb} vs ex={chi2_ex}"

    # Dense joint (nu_flux, nu_det) quadratic minimization parity (< 1e-12) + linear Jacobian check
    tgt = build_rate_shape_target_from_root(ROOT_2609_PATH, split_name="split_a_train")
    rng = np.random.default_rng(20261202)
    sigma_true = rng.uniform(0.05, 1.2, size=N_GLOBAL_BINS)
    sc = tgt.score_truth_xsec(sigma_true)
    resid = tgt.y_data - sc["y_pred"]

    c_base = tgt.woodbury_reg.c_base
    j_f = tgt.j_flux
    j_d = tgt.j_det_only
    j_all = np.hstack([j_f, j_d])
    p_tot = j_all.shape[1]
    c_base_inv_j = np.linalg.solve(c_base, j_all)
    c_base_inv_r = np.linalg.solve(c_base, resid)
    nu_dense = np.linalg.solve(np.eye(p_tot) + j_all.T @ c_base_inv_j, j_all.T @ c_base_inv_r)
    r_prof = resid - j_all @ nu_dense
    chi2_dense = float(r_prof @ np.linalg.solve(c_base, r_prof) + nu_dense @ nu_dense)

    np.testing.assert_allclose(sc["nu_flux_hat"], nu_dense[: tgt.n_flux], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(tgt.nu_op_flux @ resid, nu_dense[: tgt.n_flux], rtol=1e-12, atol=1e-13)
    assert abs(sc["chi2_woodbury_reg"] - chi2_dense) / max(chi2_dense, 1.0) < 1e-12

    # Rate sensitivity & exact linear Jacobian parity
    np.testing.assert_allclose(
        tgt.project_truth_xsec(2.5 * sigma_true),
        2.5 * tgt.project_truth_xsec(sigma_true),
        rtol=1e-14,
        atol=1e-14,
    )
    jac = tgt.truth_xsec_jacobian()
    np.testing.assert_allclose(jac @ sigma_true[tgt.bin_indices], sc["y_pred"], rtol=1e-14, atol=1e-15)
    eps = 1e-6
    jac_fd = np.zeros_like(jac)
    for col, gbin in enumerate(tgt.bin_indices):
        sp_p = sigma_true.copy()
        sp_m = sigma_true.copy()
        sp_p[gbin] += eps
        sp_m[gbin] -= eps
        jac_fd[:, col] = (tgt.project_truth_xsec(sp_p) - tgt.project_truth_xsec(sp_m)) / (2.0 * eps)
    np.testing.assert_allclose(jac, jac_fd, rtol=1e-6, atol=1e-9)

    # Physical sign orientation: positive data-minus-model rate residual gives positive nu_flux_hat[0]
    nu_flux_pos = tgt.nu_op_flux @ (0.20 * tgt.y_data)
    assert float(nu_flux_pos[0]) > 0.0


@pytest.mark.skipif(not BINS_2609_PATH.exists(), reason="2609.40237 bin_definitions.json not present")
def test_2609_kish_inclusive_rate_cov_analytic_and_monte_carlo_parity():
    """Verify inclusive Kish cross-section covariance against exact all-event formula and MC ensemble draws."""
    op = MicroBooNE260940237Operator(BINS_2609_PATH)
    rng = np.random.default_rng(12345)

    # Build a synthetic inclusive pool: 240 valid CC0piNp signal events + 160 non-signal (NC / pi0) events
    n_sig_pool = 240
    n_bg_pool = 160
    n_tot = n_sig_pool + n_bg_pool
    pdg = np.zeros((n_tot, 6), dtype=np.int64)
    p4 = np.zeros((n_tot, 6, 4), dtype=np.float64)
    mask = np.zeros((n_tot, 6), dtype=bool)

    for i in range(n_sig_pool):
        u_mu = rng.normal(size=3)
        u_mu /= np.linalg.norm(u_mu)
        pmu = rng.uniform(0.20, 1.40)
        pdg[i, 0] = 13
        p4[i, 0] = _make_p4(*(pmu * u_mu), 0.105658)
        mask[i, 0] = True
        n_p = int((i % 3) + 1)
        p_moms = np.sort(rng.uniform(0.26, 0.98, size=n_p))[::-1]
        for k in range(n_p):
            u_p = rng.normal(size=3)
            u_p /= np.linalg.norm(u_p)
            pdg[i, 1 + k] = 2212
            p4[i, 1 + k] = _make_p4(*(p_moms[k] * u_p), PROTON_MASS_GEV)
            mask[i, 1 + k] = True

    for i in range(n_sig_pool, n_tot):
        # Half NC, half CC1pi0 -> all rejected by CC0piNp signal selection
        if i % 2 == 0:
            pdg[i, 0] = 14
            p4[i, 0] = _make_p4(0.0, 0.0, 0.7, 0.0)
            mask[i, 0] = True
        else:
            pdg[i, :3] = [13, 2212, 111]
            p4[i, 0] = _make_p4(0.0, 0.0, 0.5, 0.105658)
            p4[i, 1] = _make_p4(0.0, 0.0, 0.5, PROTON_MASS_GEV)
            p4[i, 2] = _make_p4(0.0, 0.0, 0.2, 0.134977)
            mask[i, :3] = True

    sigma_tot = 76.4
    # 1. Unit-weight exact formula parity & block-sum binomial variance check
    ev_unit = op.evaluate_events(pdg, p4, mask)
    assert ev_unit.n_events == n_tot and ev_unit.n_signal == n_sig_pool
    cov_unit = ev_unit.kish_inclusive_rate_cov(float(n_tot), sigma_tot)

    ind_all = np.zeros((n_tot, N_GLOBAL_BINS), dtype=np.float64)
    ind_all[ev_unit.signal_mask] = ev_unit.sparse_indicator().toarray()
    f_inc = np.mean(ind_all, axis=0)
    cov_explicit_unit = (sigma_tot ** 2) * ((ind_all.T @ ind_all) / n_tot - np.outer(f_inc, f_inc)) / n_tot
    np.testing.assert_allclose(cov_unit, cov_explicit_unit, rtol=1e-13, atol=1e-14)

    f_sig = n_sig_pool / float(n_tot)
    expected_block_var = (sigma_tot ** 2) * f_sig * (1.0 - f_sig) / float(n_tot)
    block_vecs = []
    for b in range(1, N_BLOCKS + 1):
        e_b = np.zeros(N_GLOBAL_BINS, dtype=np.float64)
        for entry in op.bins_by_block[b]:
            e_b[entry["global_bin"]] = 1.0
        block_vecs.append(e_b)
        assert abs(float(e_b @ cov_unit @ e_b) - expected_block_var) < 1e-12
    # Event sharing: difference between any two block sums has exact zero variance
    for b in range(1, N_BLOCKS):
        diff_e = block_vecs[0] - block_vecs[b]
        assert abs(float(diff_e @ cov_unit @ diff_e)) < 1e-13

    # 2. Weighted inclusive Kish formula parity (both via evaluate_events weights and extra_event_weights)
    w_inc_vec = rng.lognormal(mean=0.0, sigma=0.45, size=n_tot)
    w_sum = float(np.sum(w_inc_vec))
    w_sq_sum = float(np.sum(w_inc_vec * w_inc_vec))
    ev_w = op.evaluate_events(pdg, p4, mask, weights=w_inc_vec)
    cov_w = ev_w.kish_inclusive_rate_cov(w_sum, sigma_tot, total_inclusive_weight_sq_sum=w_sq_sum)
    cov_extra_all = ev_unit.kish_inclusive_rate_cov(w_sum, sigma_tot, extra_event_weights=w_inc_vec)
    cov_extra_sig = ev_unit.kish_inclusive_rate_cov(
        w_sum,
        sigma_tot,
        total_inclusive_weight_sq_sum=w_sq_sum,
        extra_event_weights=w_inc_vec[ev_unit.signal_mask],
    )

    w_tilde = w_inc_vec / w_sum
    f_w = ind_all.T @ w_tilde
    centered = ind_all - f_w[None, :]
    cov_explicit_w = (sigma_tot ** 2) * (centered.T @ (centered * (w_tilde * w_tilde)[:, None]))
    np.testing.assert_allclose(cov_w, cov_explicit_w, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(cov_extra_all, cov_explicit_w, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(cov_extra_sig, cov_explicit_w, rtol=1e-13, atol=1e-14)

    # 3. Direct Monte Carlo multinomial parity over 12,000 independent inclusive draws
    n_mc_trials = 12000
    mult_counts = rng.multinomial(n_tot, np.full(n_tot, 1.0 / n_tot), size=n_mc_trials).astype(np.float64)
    sigma_draws = (sigma_tot / float(n_tot)) * (mult_counts @ ind_all)
    cov_mc = np.cov(sigma_draws, rowvar=False, ddof=1)
    rel_tr_err = abs(np.trace(cov_mc) - np.trace(cov_unit)) / np.trace(cov_unit)
    rel_fro_err = np.linalg.norm(cov_mc - cov_unit, ord="fro") / np.linalg.norm(cov_unit, ord="fro")
    assert rel_tr_err < 0.03
    assert rel_fro_err < 0.05


@pytest.mark.skipif(
    not all((DATA_2402_DIR / name).exists() for name in ("xs.txt", "cov.txt", "Ac.txt", "pred.txt")),
    reason="MicroBooNE 2402.19216 release files not present",
)
def test_2402_rate_shape_per_block_and_93dof_joint_ub_tune_baselines():
    """Verify PRD 110, 013006 Table IV per-block rate+shape chi2s and 93-DoF correlated joint chi2 (148.92/93)."""
    ev = MicroBooNE240219216Evaluator.load(DATA_2402_DIR)
    ub_rs = ev.evaluate_ub_tune_rate_shape()

    expected = {
        "0pNp_Emuon": (22, 50.8291),
        "0pNp_CosThetaMu": (34, 64.2993),
        "Kp": (15, 18.5344),
        "CosThetaP": (20, 16.0385),
        "Pmult": (4, 7.0844),
    }
    for bname, (exp_dof, exp_chi2) in expected.items():
        assert ub_rs[bname]["ndof"] == exp_dof
        assert abs(ub_rs[bname]["chi2_rate_shape"] - exp_chi2) < 1e-3, (
            f"{bname}: got {ub_rs[bname]['chi2_rate_shape']}, expected {exp_chi2}"
        )

    # Verify CosThetaP integrates to CC Np cross section (~0.2466e-36 cm^2/Ar), NOT unit-normalized
    assert abs(ub_rs["CosThetaP"]["integrated_data_1e36"] - 0.246588) < 1e-4

    # Verify 95-bin -> 93-DoF joint correlated operator & uB Tune baseline (148.92 / 93)
    j_op = ev.joint_rate_shape_operator(NON_REDUNDANT_1D_BLOCKS)
    assert j_op["d_diff_joint"].shape == (95,)
    assert j_op["ndof_joint"] == 93
    assert j_op["n_null_dropped"] == 2
    assert j_op["q_joint"].shape == (95, 93)
    np.testing.assert_allclose(j_op["q_joint"].T @ j_op["q_joint"], np.eye(93), atol=1e-13)
    ev_cq = np.linalg.eigvalsh(j_op["c_q_joint"])
    assert ev_cq[0] > 0.0

    ub_joint = ev.evaluate_ub_tune_joint_rate_shape()
    assert ub_joint["ndof"] == 93
    assert ub_joint["n_null_dropped"] == 2
    assert abs(ub_joint["chi2_joint_rate_shape"] - 148.92) < 0.01

    # Also verify strict positive-definiteness when redundant Xp_* blocks are included (123 bins -> 111 DoF)
    j_op_all = ev.joint_rate_shape_operator(tuple(BLOCKS_1D.keys()))
    assert j_op_all["ndof_joint"] == 111
    assert np.linalg.eigvalsh(j_op_all["c_q_joint"])[0] > 0.0


@pytest.mark.skipif(
    not all((DATA_2402_DIR / name).exists() for name in ("xs.txt", "cov.txt", "Ac.txt")) or not FLUX_PATH.exists(),
    reason="MicroBooNE 2402.19216 or BNB flux files not present",
)
def test_2402_inclusive_indicators_rate_shape_parity_and_energy_histogram_closure():
    """Verify event_inclusive_bin_indicators exact parity (< 1e-14) with evaluate_events_rate_shape & energy sum."""
    ev = MicroBooNE240219216Evaluator.load(DATA_2402_DIR)
    flux = BNBFluxSpectrum.from_txt(FLUX_PATH)
    in_02_90 = (flux.e_lo >= 0.2 - 1e-12) & (flux.e_hi <= 9.0 + 1e-12)
    e_lo_176 = flux.e_lo[in_02_90]
    e_hi_176 = flux.e_hi[in_02_90]
    assert e_lo_176.size == 176
    bnb_edges_177 = np.concatenate([e_lo_176, [e_hi_176[-1]]])
    assert bnb_edges_177.size == 177

    rng = np.random.default_rng(20261203)
    n_inc = 640
    pdg = np.zeros((n_inc, 5), dtype=np.int64)
    p4 = np.zeros((n_inc, 5, 4), dtype=np.float64)
    mask = np.zeros((n_inc, 5), dtype=bool)
    e_nu = rng.uniform(0.2001, 8.9999, size=n_inc)
    e_nu[0] = 0.20  # exact left boundary
    e_nu[1] = 9.00  # exact right boundary

    for i in range(n_inc):
        # 25% NC (no muon)
        if i % 4 == 0:
            pdg[i, 0] = 14
            p4[i, 0] = [e_nu[i] * 0.5, 0.0, 0.0, e_nu[i] * 0.5]
            mask[i, 0] = True
            continue
        p_mu = rng.uniform(0.12, 2.4)
        c_mu = rng.uniform(-0.99, 0.995)
        s_mu = np.sqrt(max(1.0 - c_mu * c_mu, 0.0))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        e_mu = np.sqrt(p_mu * p_mu + 0.10566 ** 2)
        pdg[i, 0] = 13
        p4[i, 0] = [e_mu, p_mu * s_mu * np.cos(phi), p_mu * s_mu * np.sin(phi), p_mu * c_mu]
        mask[i, 0] = True

        n_p = int(rng.choice([0, 1, 2, 3], p=[0.28, 0.44, 0.18, 0.10]))
        for k in range(n_p):
            kp = rng.uniform(0.01, 0.65)
            e_p = kp + PROTON_MASS_GEV
            pp = np.sqrt(max(e_p * e_p - PROTON_MASS_GEV ** 2, 0.0))
            c_p = rng.uniform(-0.99, 0.995)
            s_p = np.sqrt(max(1.0 - c_p * c_p, 0.0))
            phip = rng.uniform(0.0, 2.0 * np.pi)
            pdg[i, 1 + k] = 2212
            p4[i, 1 + k] = [e_p, pp * s_p * np.cos(phip), pp * s_p * np.sin(phip), pp * c_p]
            mask[i, 1 + k] = True

    mean_sigma_tot_1e38 = 78.5
    ev_rs = ev.evaluate_events_rate_shape(pdg, p4, mask, mean_sigma_tot_1e38=mean_sigma_tot_1e38)
    inds = ev.event_inclusive_bin_indicators(
        pdg,
        p4,
        mask,
        initial_e_nu_gev=e_nu,
        bnb_e_edges=bnb_edges_177,
    )
    inds_2d = ev.event_inclusive_bin_indicators(
        pdg,
        p4,
        mask,
        initial_e_nu_gev=e_nu,
        bnb_e_edges=np.column_stack([e_lo_176, e_hi_176]),
    )

    # Exact event-by-event 0p and Np count identities across all 5 non-redundant blocks
    ind_em = inds["0pNp_Emuon"]["indicator"]
    ind_cm = inds["0pNp_CosThetaMu"]["indicator"]
    ind_kp = inds["Kp"]["indicator"]
    ind_cp = inds["CosThetaP"]["indicator"]
    ind_pm = inds["Pmult"]["indicator"]

    np.testing.assert_array_equal(np.sum(ind_em[:, :11], axis=1), ind_pm[:, 0])
    np.testing.assert_array_equal(np.sum(ind_cm[:, :17], axis=1), ind_pm[:, 0])
    np.testing.assert_array_equal(ind_kp[:, 0], ind_pm[:, 0])

    np_row = np.sum(ind_pm[:, 1:], axis=1)
    np.testing.assert_array_equal(np.sum(ind_em[:, 11:], axis=1), np_row)
    np.testing.assert_array_equal(np.sum(ind_cm[:, 17:], axis=1), np_row)
    np.testing.assert_array_equal(np.sum(ind_kp[:, 1:], axis=1), np_row)
    np.testing.assert_array_equal(np.sum(ind_cp, axis=1), np_row)

    # NC rows must be identically 0 across all blocks; CosThetaP must NOT be divided by Np fraction!
    nc_rows = np.arange(0, n_inc, 4)
    for bname in BLOCKS_1D:
        assert np.max(np.abs(inds[bname]["indicator"][nc_rows])) == 0.0
    assert abs(float(np.sum(inds["CosThetaP"]["r_inc"])) - ev_rs["_meta"]["np_frac_inc"]) < 1e-15
    assert float(np.sum(inds["CosThetaP"]["r_inc"])) < float(np.sum(inds["Pmult"]["r_inc"])) < 1.0

    # Exact < 1e-14 parity between block_rate_shape_operator @ r_inc and evaluate_events_rate_shape,
    # plus exact energy-resolved histogram sum closure!
    sigma_1e36 = SIGMA_1E38_TO_1E36 * mean_sigma_tot_1e38
    for bname, (lo, hi) in BLOCKS_1D.items():
        m_b = hi - lo
        op_b = ev.block_rate_shape_operator(bname)
        assert int(op_b["ndof"]) == m_b
        r_inc = inds[bname]["r_inc"]
        folded_op = sigma_1e36 * (op_b["m_diff_from_inc_prob"] @ r_inc)
        folded_ev = np.asarray(ev_rs[bname]["p_diff"], dtype=np.float64)
        np.testing.assert_allclose(folded_op, folded_ev, rtol=1e-14, atol=1e-15)

        h_en = inds[bname]["h_energy_inc"]
        assert h_en.shape == (m_b, 176)
        np.testing.assert_allclose(np.sum(h_en, axis=1), r_inc, rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(h_en, inds_2d[bname]["h_energy_inc"], rtol=0.0, atol=1e-16)

    # Weighted inclusive parity + linear scaling with mean_sigma_tot_1e38 across all blocks (incl. CosThetaP!)
    w_inc = rng.uniform(0.3, 2.7, size=n_inc)
    ev_w1 = ev.evaluate_events_rate_shape(pdg, p4, mask, mean_sigma_tot_1e38=50.0, weights=w_inc)
    ev_w2 = ev.evaluate_events_rate_shape(pdg, p4, mask, mean_sigma_tot_1e38=100.0, weights=w_inc)
    for bname in BLOCKS_1D:
        r_w = (inds[bname]["indicator"].T @ w_inc) / float(np.sum(w_inc))
        op_b = ev.block_rate_shape_operator(bname)
        np.testing.assert_allclose(
            0.50 * (op_b["m_diff_from_inc_prob"] @ r_w),
            np.asarray(ev_w1[bname]["p_diff"]),
            rtol=1e-14,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            2.0 * np.asarray(ev_w1[bname]["p_diff"]),
            np.asarray(ev_w2[bname]["p_diff"]),
            rtol=1e-14,
            atol=1e-15,
        )

    # Joint 93-DoF evaluation on event sample succeeds cleanly
    joint_ev = ev.evaluate_joint_rate_shape_chi2(ev_rs)
    assert joint_ev["ndof"] == 93
    assert np.isfinite(joint_ev["chi2_joint_rate_shape"]) and joint_ev["chi2_joint_rate_shape"] > 0.0
