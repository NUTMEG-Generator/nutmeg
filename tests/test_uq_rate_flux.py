"""Unit, algebraic-parity, GL(d)-invariance, and 200-outer BNB closure tests for Track-1 rate+flux UQ."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

from nutmeg.uq.rate_flux import (
    BLogSplineRateModel,
    BNBSharedFluxBasis,
    compute_same_beamline_transfer_cov,
    eval_bnb_rate_and_probs_torch,
)
from nutmeg.uq.woodbury import (
    build_partitioned_woodbury_from_split,
)


def test_partitioned_woodbury_vs_dense_joint_solve_exact_parity():
    """Verify partitioned (theta, nu_flux, nu_det) Woodbury matches dense joint solve to < 1e-12."""
    rng = np.random.default_rng(20261202)
    m_bins, d_theta, p_f_true, p_d_true = 44, 9, 4, 7

    a_stat = rng.standard_normal((m_bins, m_bins - 4)) * 0.04
    c_stat = a_stat @ a_stat.T  # rank-deficient raw stat cov to test mc_var_scale restoration
    j_f_raw = rng.standard_normal((m_bins, p_f_true)) * np.array([0.35, 0.08, 0.03, 0.015])[None, :]
    j_d_raw = rng.standard_normal((m_bins, p_d_true)) * 0.06
    c_flux = j_f_raw @ j_f_raw.T + np.diag(rng.uniform(1e-6, 4e-6, size=m_bins))
    c_det = j_d_raw @ j_d_raw.T + np.diag(rng.uniform(1e-5, 5e-5, size=m_bins))

    prof, info = build_partitioned_woodbury_from_split(
        c_stat,
        c_flux,
        c_det,
        flux_var_frac=0.9999,
        det_var_frac=0.9995,
        max_flux_rank=6,
        max_det_rank=10,
        mc_var_scale=0.5,
        diag_floor=1e-8,
    )
    p_f = info["n_flux"]
    p_d = info["n_det"]
    assert p_f >= 1 and p_d >= 1
    assert info["j_flux"].shape == (m_bins, p_f)
    assert info["j_det"].shape == (m_bins, p_d)
    assert info["nu_op_flux"].shape == (p_f, m_bins)
    assert info["nu_op_det"].shape == (p_d, m_bins)
    assert info["k_nu_inv"].shape == (p_f + p_d, p_f + p_d)
    assert prof.woodbury_rel_err < 1e-13

    # Dense joint linear system over [theta (d_theta), nu_flux (p_f), nu_det (p_d)]:
    # min_{theta, nu_f, nu_d} 0.5 ||r_0 - J_theta theta - J_f nu_f - J_d nu_d||_{C_base^{-1}}^2
    #                         + 0.5 theta^T P_theta theta + 0.5 ||nu_f||^2 + 0.5 ||nu_d||^2
    j_theta = rng.standard_normal((m_bins, d_theta)) * 0.15
    a_pr = rng.standard_normal((d_theta, d_theta)) * 0.5
    p_theta = a_pr @ a_pr.T + 0.25 * np.eye(d_theta)
    r_0 = rng.standard_normal(m_bins) * 0.4

    c_base_inv = np.linalg.inv(prof.c_base)
    j_joint = np.hstack([j_theta, info["j_flux"], info["j_det"]])  # (M, d_theta + p_f + p_d)
    p_joint = np.zeros((d_theta + p_f + p_d, d_theta + p_f + p_d), dtype=np.float64)
    p_joint[:d_theta, :d_theta] = p_theta
    p_joint[d_theta:, d_theta:] = np.eye(p_f + p_d, dtype=np.float64)

    h_dense = j_joint.T @ c_base_inv @ j_joint + p_joint
    rhs_dense = j_joint.T @ (c_base_inv @ r_0)
    sol_dense = np.linalg.solve(h_dense, rhs_dense)
    cov_dense = np.linalg.inv(h_dense)

    theta_dense = sol_dense[:d_theta]
    nu_flux_dense = sol_dense[d_theta : d_theta + p_f]
    nu_det_dense = sol_dense[d_theta + p_f :]

    # Partitioned Woodbury two-step solve
    h_wood = j_theta.T @ prof.w_wood @ j_theta + p_theta
    theta_wood = np.linalg.solve(h_wood, j_theta.T @ (prof.w_wood @ r_0))
    cov_theta_wood = np.linalg.inv(h_wood)
    r_post = r_0 - j_theta @ theta_wood
    blocks = prof.profile_nu_blocks(r_post, p_f, residual_convention="data_minus_model")

    assert np.max(np.abs(theta_wood - theta_dense)) < 1e-13
    assert np.max(np.abs(blocks["nu_flux"] - nu_flux_dense)) < 1e-13
    assert np.max(np.abs(blocks["nu_det"] - nu_det_dense)) < 1e-13
    assert np.max(np.abs(blocks["nu_all"] - sol_dense[d_theta:])) < 1e-13

    # Exact objective parity
    res_joint = r_0 - j_joint @ sol_dense
    obj_dense = float(
        res_joint @ (c_base_inv @ res_joint)
        + theta_dense @ (p_theta @ theta_dense)
        + nu_flux_dense @ nu_flux_dense
        + nu_det_dense @ nu_det_dense
    )
    obj_wood = float(prof.profiled_chi2(r_post) + theta_wood @ (p_theta @ theta_wood))
    assert abs(obj_dense - obj_wood) < 1e-12

    # Exact posterior covariance block parity (theta AND nuisance blocks!)
    b_nu = prof.nu_op @ j_theta
    cov_nu_wood = info["k_nu_inv"] + b_nu @ cov_theta_wood @ b_nu.T
    assert np.max(np.abs(cov_theta_wood - cov_dense[:d_theta, :d_theta])) < 1e-13
    assert np.max(np.abs(cov_nu_wood - cov_dense[d_theta:, d_theta:])) < 1e-13

    # Batched & sign-convention checks on profile_nu_blocks
    r_batch = rng.standard_normal((5, 3, m_bins))
    b_dm = prof.profile_nu_blocks(r_batch, p_f, residual_convention="data_minus_model")
    b_md = prof.profile_nu_blocks(-r_batch, p_f, residual_convention="model_minus_data")
    assert b_dm["nu_flux"].shape == (5, 3, p_f)
    assert b_dm["nu_det"].shape == (5, 3, p_d)
    assert np.allclose(b_dm["nu_all"], b_md["nu_all"], rtol=1e-14, atol=1e-14)

    # Shape-projected partitioned Woodbury check
    p_proj = np.eye(m_bins) - np.ones((m_bins, m_bins)) / float(m_bins)
    prof_p, info_p = build_partitioned_woodbury_from_split(
        c_stat, c_flux, c_det, shape_projector=p_proj
    )
    assert prof_p.woodbury_rel_err < 1e-12
    assert np.linalg.norm(info_p["j_flux"].T @ np.ones(m_bins)) < 1e-11


def test_blog_spline_rate_model_orthogonality_interpolation_fd_and_torch(tmp_path: Path):
    """Verify BLogSplineRateModel K=0,1,5 orthogonality, world closure, FD grads (<1e-9), and PyTorch parity."""
    rng = np.random.default_rng(17)
    b_bins, n_worlds, d_z = 80, 11, 16
    e_grid = np.geomspace(0.2, 8.95, b_bins)
    z_worlds = rng.standard_normal((n_worlds, d_z)) * 0.8

    log_2mt_ps = np.tile(np.log(65.0 * (e_grid ** 0.4))[None, :], (n_worlds, 1))
    u_e = (np.log(e_grid) - np.log(e_grid[0])) / (np.log(e_grid[-1]) - np.log(e_grid[0]))
    delta_true_w = (
        0.09 * z_worlds[:, 0:1]
        + 0.06 * z_worlds[:, 1:2] * (2.0 * u_e[None, :] - 1.0)
        + 0.04 * np.sin(np.pi * u_e)[None, :] * z_worlds[:, 2:3]
    )
    log_sig_w = log_2mt_ps + delta_true_w
    tail_w = 0.014 + 0.004 * np.tanh(z_worlds[:, 0])

    # 1. K = 0 (strict z'-manifold rate only)
    rm0 = BLogSplineRateModel(
        e_grid, z_worlds, log_sig_w, log_2mt_ps, n_knots=0, sub02_tail_frac_worlds=tail_w
    )
    assert rm0.basis_matrix.shape == (b_bins, 0)
    assert rm0.prior_precision.shape == (0, 0)
    pen0, grad0, hess0 = rm0.prior_penalty_and_grad()
    assert pen0 == 0.0 and grad0.shape == (0,) and hess0.shape == (0, 0)

    # 2. K = 1 (Option 1: scalar norm offset only)
    rm1 = BLogSplineRateModel(
        e_grid, z_worlds, log_sig_w, log_2mt_ps, n_knots=1, sub02_tail_frac_worlds=tail_w
    )
    assert rm1.basis_matrix.shape == (b_bins, 1)
    assert np.allclose(rm1.basis_matrix, 1.0)
    expected_sd = max(float(np.std(np.mean(delta_true_w, axis=1))), 0.15)
    assert np.isclose(rm1.prior_precision[0, 0], 1.0 / (expected_sd ** 2), rtol=1e-14)

    # 3. K = 5 (Unified Option 2: 1 norm + 4 smooth orthogonal log-E B-spline modes)
    rm5 = BLogSplineRateModel(
        e_grid,
        z_worlds,
        log_sig_w,
        log_2mt_ps,
        n_knots=5,
        shape_prior_sd=0.08,
        shape_smooth_weight=4.0,
        kernel_ridge=1e-4,
        sub02_tail_frac_worlds=tail_w,
        include_sub02_tail=True,
    )
    b_mat = rm5.basis_matrix
    b_perp = b_mat[:, 1:]
    assert b_mat.shape == (b_bins, 5)
    # Exact zero-mean orthogonality 1^T B_perp == 0 and orthonormality B_perp^T B_perp / B == I_4
    assert np.max(np.abs(np.sum(b_perp, axis=0))) < 1e-13
    assert np.max(np.abs((b_perp.T @ b_perp) / float(b_bins) - np.eye(4))) < 1e-13
    # Ordered from smoothest to wiggliest
    rough_diag = np.diag(rm5.roughness_matrix)
    assert np.all(np.diff(rough_diag) >= -1e-14)
    # Prior precision grows monotonically with mode roughness on shape block
    p_sh_diag = np.diag(rm5.prior_precision[1:, 1:])
    assert np.all(np.diff(p_sh_diag) > 0.0)

    # 4. Base-world interpolation closure as kernel_ridge -> 0 & asymptotic reversion far away
    rm_exact = BLogSplineRateModel(
        e_grid,
        z_worlds,
        log_sig_w,
        log_2mt_ps,
        n_knots=5,
        kernel_ridge=1e-12,
        sub02_tail_frac_worlds=tail_w,
    )
    for w in range(n_worlds):
        out_w = rm_exact.eval_offset_and_grads(z_worlds[w], np.zeros(5))
        assert np.max(np.abs(out_w["delta_log_sigma_b"] - delta_true_w[w])) < 1e-9
        assert abs(out_w["sub02_tail_frac"] - tail_w[w]) < 1e-10

    z_far = np.full(d_z, 50.0 * rm_exact.kernel_ell)
    out_far = rm_exact.eval_offset_and_grads(z_far, np.zeros(5))
    assert np.max(np.abs(out_far["delta_log_sigma_b"] - np.mean(delta_true_w, axis=0))) < 1e-12
    assert abs(out_far["sub02_tail_frac"] - float(np.mean(tail_w))) < 1e-12

    # Sub-0.2 GeV tail disabled check
    rm_notail = BLogSplineRateModel(
        e_grid, z_worlds, log_sig_w, log_2mt_ps, n_knots=5, sub02_tail_frac_worlds=tail_w, include_sub02_tail=False
    )
    tf0, gtf0 = rm_notail.sub02_tail_frac(z_worlds[0])
    assert tf0 == 0.0 and np.all(gtf0 == 0.0)

    # 5. Finite-difference gradient verification wrt z_white AND theta_rate (both off-world and AT base world!)
    eps = 1e-6
    theta_test = np.array([0.07, -0.05, 0.03, -0.02, 0.015], dtype=np.float64)
    for z_pt in (rng.standard_normal(d_z) * 0.7, z_worlds[3].copy()):
        ev = rm5.eval_offset_and_grads(z_pt, theta_test)
        fd_z = np.zeros((b_bins, d_z), dtype=np.float64)
        fd_tail = np.zeros(d_z, dtype=np.float64)
        for j in range(d_z):
            dz = np.zeros(d_z, dtype=np.float64)
            dz[j] = eps
            ev_p = rm5.eval_offset_and_grads(z_pt + dz, theta_test)
            ev_m = rm5.eval_offset_and_grads(z_pt - dz, theta_test)
            fd_z[:, j] = (ev_p["delta_log_sigma_b"] - ev_m["delta_log_sigma_b"]) / (2.0 * eps)
            fd_tail[j] = (ev_p["sub02_tail_frac"] - ev_m["sub02_tail_frac"]) / (2.0 * eps)
        assert np.max(np.abs(ev["d_delta_dz_white"] - fd_z)) < 1e-9
        assert np.max(np.abs(rm5.d_ell0_dz_white(z_pt) - fd_z)) < 1e-9
        assert np.max(np.abs(ev["d_tail_dz_white"] - fd_tail)) < 1e-9

        fd_th = np.zeros((b_bins, 5), dtype=np.float64)
        pen_0, grad_pen, hess_pen = rm5.prior_penalty_and_grad(theta_test)
        fd_pen = np.zeros(5, dtype=np.float64)
        for k in range(5):
            dth = np.zeros(5, dtype=np.float64)
            dth[k] = eps
            ev_tp = rm5.eval_offset_and_grads(z_pt, theta_test + dth)
            ev_tm = rm5.eval_offset_and_grads(z_pt, theta_test - dth)
            fd_th[:, k] = (ev_tp["delta_log_sigma_b"] - ev_tm["delta_log_sigma_b"]) / (2.0 * eps)
            p_p, _, _ = rm5.prior_penalty_and_grad(theta_test + dth)
            p_m, _, _ = rm5.prior_penalty_and_grad(theta_test - dth)
            fd_pen[k] = (p_p - p_m) / (2.0 * eps)
        assert np.max(np.abs(ev["d_delta_dtheta_rate"] - fd_th)) < 1e-9
        assert np.max(np.abs(grad_pen - fd_pen)) < 1e-9
        assert pen_0 > 0.0 and np.allclose(hess_pen, rm5.prior_precision)

    # 6. PyTorch helper value & autograd parity + NPZ loader round-trip
    z_t = torch.tensor(z_worlds[1] + 0.15, dtype=torch.float64, requires_grad=True)
    th_t = torch.tensor(theta_test, dtype=torch.float64, requires_grad=True)
    lp_s_t = torch.tensor(log_2mt_ps[0] - np.log(2.0 * 37.21552658081055), dtype=torch.float64)
    phi_de = np.exp(-((e_grid - 0.8) / 0.6) ** 2)
    phi_de = phi_de / np.sum(phi_de)
    log_phi_de_t = torch.tensor(np.log(phi_de), dtype=torch.float64)

    res_t = eval_bnb_rate_and_probs_torch(lp_s_t, log_phi_de_t, rm5, z_t, th_t)
    ev_np = rm5.eval_offset_and_grads(z_t.detach().numpy(), theta_test)
    assert np.max(np.abs(res_t["delta_log_sigma_b"].detach().numpy() - ev_np["delta_log_sigma_b"])) < 1e-14
    assert abs(float(res_t["log_p_bins"].exp().sum().item()) - 1.0) < 1e-14

    weights_b = torch.linspace(0.5, 1.5, b_bins, dtype=torch.float64)
    scalar_loss = (res_t["delta_log_sigma_b"] * weights_b).sum() + 3.0 * res_t["sub02_tail_frac"]
    scalar_loss.backward()
    expected_gz = weights_b.numpy() @ ev_np["d_delta_dz_white"] + 3.0 * ev_np["d_tail_dz_white"]
    expected_gth = weights_b.numpy() @ ev_np["d_delta_dtheta_rate"]
    assert np.max(np.abs(z_t.grad.numpy() - expected_gz)) < 1e-13
    assert np.max(np.abs(th_t.grad.numpy() - expected_gth)) < 1e-13

    npz_path = tmp_path / "mock_world_rates.npz"
    np.savez(
        npz_path,
        e_bnb_mid_gev=e_grid,
        sigma_tot_worlds_bnb_grid_1e38=np.exp(log_sig_w),
        log_2mt_ps_ema_bnb_grid=log_2mt_ps,
        sub02_tail_frac_worlds=tail_w,
    )
    rm_loaded = BLogSplineRateModel.from_world_rates_npz(
        npz_path, z_worlds, n_knots=5, kernel_ridge=1e-4
    )
    ev_ld = rm_loaded.eval_offset_and_grads(z_t.detach().numpy(), theta_test)
    assert np.allclose(ev_ld["delta_log_sigma_b"], ev_np["delta_log_sigma_b"], rtol=1e-13, atol=1e-13)


def test_bnb_shared_flux_basis_calibration_and_1mode_fallback():
    """Verify BNBSharedFluxBasis exact polynomial flux recovery and 1-mode fallback."""
    rng = np.random.default_rng(99)
    b_bins, m_tr, m_tgt = 64, 30, 22
    e_grid = np.geomspace(0.2, 8.8, b_bins)

    g_true = np.array(
        [
            [0.078, 0.000, 0.000],
            [0.000, 0.012, 0.000],
            [0.000, 0.000, 0.004],
            [0.000, 0.000, 0.000],
        ],
        dtype=np.float64,
    )
    basis_true = BNBSharedFluxBasis(e_grid, n_poly=4, loading_g=g_true)
    h_2609 = rng.uniform(0.01, 0.25, size=(m_tr, b_bins))
    h_2402 = rng.uniform(0.001, 0.02, size=(m_tgt, b_bins))
    j_2609_true = basis_true.build_target_flux_jacobian(h_2609)
    j_2402_true = basis_true.build_target_flux_jacobian(h_2402)
    c_flux_2609 = j_2609_true @ j_2609_true.T

    basis_fit = BNBSharedFluxBasis.from_2609_cov_flux(
        e_grid,
        c_flux_2609,
        h_2609,
        max_modes=3,
        j_flux_2609=j_2609_true,
        ridge=1e-10,
    )
    j_2402_fit = basis_fit.build_target_flux_jacobian(h_2402)
    assert np.allclose(j_2402_fit, j_2402_true, rtol=1e-6, atol=1e-7)

    # 1-mode constant scale fallback when energy breakdown is omitted: J_{flux,m} = sigma_{rel,flux} * y_m
    y_2402 = np.sum(h_2402, axis=1)
    basis_1m = BNBSharedFluxBasis(e_grid, sigma_rel_flux=0.07833)
    j_fallback = basis_1m.build_target_flux_jacobian(y_pred_target=y_2402)
    assert j_fallback.shape == (m_tgt, 1)
    assert np.allclose(j_fallback[:, 0], 0.07833 * y_2402, rtol=1e-14, atol=1e-14)

    # Subspace projection q_proj (e.g. 95 -> 93 orthonormal complement)
    q_proj, _ = np.linalg.qr(rng.standard_normal((m_tgt, m_tgt - 2)))
    j_proj = basis_fit.build_target_flux_jacobian(h_2402, q_proj=q_proj)
    assert j_proj.shape == (m_tgt - 2, 3)
    assert np.allclose(j_proj, q_proj.T @ j_2402_fit, rtol=1e-14, atol=1e-14)


def test_same_beamline_transfer_cov_psd_identity_flux_cap_and_gld_invariance():
    """Verify strict PSD across rho_beam in {0, 0.5, 0.9, 1.0}, <1e-12 identity, and O(93)/GL(93) at kappa=1e12."""
    rng = np.random.default_rng(20261202)
    m_tgt, m_tr, r_f = 93, 94, 4

    # Construct an extreme kappa ~ 1e12 experimental target covariance to stress-test GL(93)/O(93) stability!
    q_tgt, _ = np.linalg.qr(rng.standard_normal((m_tgt, m_tgt)))
    eigs_tgt = np.geomspace(1e-12, 1.0, m_tgt)
    c_exp_tgt = 0.5 * ((q_tgt @ np.diag(eigs_tgt) @ q_tgt.T) + (q_tgt @ np.diag(eigs_tgt) @ q_tgt.T).T)
    sqrt_tgt = q_tgt * np.sqrt(eigs_tgt)[None, :]

    q_tr, _ = np.linalg.qr(rng.standard_normal((m_tr, m_tr)))
    eigs_tr = np.geomspace(1e-5, 2.0, m_tr)
    c_exp_tr = 0.5 * ((q_tr @ np.diag(eigs_tr) @ q_tr.T) + (q_tr @ np.diag(eigs_tr) @ q_tr.T).T)
    sqrt_tr = q_tr * np.sqrt(eigs_tr)[None, :]

    # Deliberately make raw j_flux_tgt slightly exceed 0.98 on top mode (1.15) to verify eigenvalue capping!
    z_f_tgt = rng.standard_normal((m_tgt, r_f))
    z_f_tgt /= np.linalg.norm(z_f_tgt, axis=0, keepdims=True)
    j_flux_tgt = sqrt_tgt @ (z_f_tgt * np.array([1.15, 0.45, 0.20, 0.10])[None, :])

    z_f_tr = rng.standard_normal((m_tr, r_f))
    z_f_tr /= np.linalg.norm(z_f_tr, axis=0, keepdims=True)
    j_flux_tr = sqrt_tr @ (z_f_tr * np.array([0.85, 0.40, 0.18, 0.08])[None, :])

    l_t2 = sqrt_tgt @ (rng.standard_normal((m_tgt, m_tr)) * 0.08) @ np.linalg.inv(sqrt_tr)
    nu_op_flux = rng.standard_normal((r_f, m_tr)) * 0.05
    r_tgt = sqrt_tgt @ rng.standard_normal(m_tgt)
    r_tr = sqrt_tr @ rng.standard_normal(m_tr)

    a_t1 = sqrt_tgt @ (rng.standard_normal((m_tgt, 11)) * 0.25)
    sigma_t1 = a_t1 @ a_t1.T
    a_bk = sqrt_tgt @ (rng.standard_normal((m_tgt, 8)) * 0.06)
    c_bank = a_bk @ a_bk.T

    # 1. Strict PSD + < 1e-12 algebraic identity across rho_beam in {0.0, 0.5, 0.9, 1.0}
    for rho in (0.0, 0.5, 0.9, 1.0):
        res = compute_same_beamline_transfer_cov(
            r_target_standalone=r_tgt,
            c_exp_target=c_exp_tgt,
            j_flux_target=j_flux_tgt,
            c_exp_train=c_exp_tr,
            j_flux_train=j_flux_tr,
            l_t2_response=l_t2,
            nu_op_flux_train=nu_op_flux,
            r_train_obs=r_tr,
            sigma_t1_target=sigma_t1,
            c_bank_target=c_bank,
            rho_beam=rho,
            max_flux_eig_frac=0.98,
        )
        assert res["max_whitened_flux_eig_target_raw"] > 1.0
        assert abs(res["max_whitened_flux_eig_target_capped"] - 0.98) < 1e-12
        for mode_key in ("naive_uncorrelated", "mode_a_standalone", "mode_b_beamline_calibrated"):
            md = res[mode_key]
            assert md["psd_vs_cross_rel_err"] < 1e-12
            assert md["min_eig_whitened"] >= 0.02 - 1e-9
            assert md["min_eig_raw"] > 0.0
            assert np.isfinite(md["chi2"]) and np.isfinite(md["nll"]) and np.isfinite(md["logdet"])
            assert 0.0 <= md["cov68_canon"] <= 1.0 and 0.0 <= md["cov90_canon"] <= 1.0

    # At rho_beam == 0.0, Mode A and Mode B equal naive_uncorrelated identically
    res_0 = compute_same_beamline_transfer_cov(
        r_tgt, c_exp_tgt, j_flux_tgt, c_exp_tr, j_flux_tr, l_t2, nu_op_flux, r_tr, sigma_t1, c_bank, rho_beam=0.0
    )
    assert abs(res_0["mode_a_standalone"]["nll"] - res_0["naive_uncorrelated"]["nll"]) < 1e-13
    assert abs(res_0["mode_b_beamline_calibrated"]["nll"] - res_0["naive_uncorrelated"]["nll"]) < 1e-13

    # 2. Live O(93) orthogonal invariance AND GL(93) general linear invariance at kappa ~ 1e12!
    base = compute_same_beamline_transfer_cov(
        r_tgt, c_exp_tgt, j_flux_tgt, c_exp_tr, j_flux_tr, l_t2, nu_op_flux, r_tr, sigma_t1, c_bank, rho_beam=1.0
    )
    o_rot, r_qr = np.linalg.qr(rng.standard_normal((m_tgt, m_tgt)))
    o_rot = o_rot * np.sign(np.where(np.diag(r_qr) >= 0.0, 1.0, -1.0))[None, :]
    rot = compute_same_beamline_transfer_cov(
        o_rot @ r_tgt,
        o_rot @ c_exp_tgt @ o_rot.T,
        o_rot @ j_flux_tgt,
        c_exp_tr,
        j_flux_tr,
        o_rot @ l_t2,
        nu_op_flux,
        r_tr,
        o_rot @ sigma_t1 @ o_rot.T,
        o_rot @ c_bank @ o_rot.T,
        rho_beam=1.0,
    )
    for mode_key in ("naive_uncorrelated", "mode_a_standalone", "mode_b_beamline_calibrated"):
        assert abs(rot[mode_key]["chi2"] - base[mode_key]["chi2"]) < 1e-3
        assert abs(rot[mode_key]["nll"] - base[mode_key]["nll"]) < 1e-3
        assert abs(rot[mode_key]["cov68_canon"] - base[mode_key]["cov68_canon"]) < 1e-12
        assert abs(rot[mode_key]["cov90_canon"] - base[mode_key]["cov90_canon"]) < 1e-12

    # Non-orthogonal GL(93) transform M = diag(1e-2 .. 1e+2) @ O_93 on top of kappa=1e12!
    scales_gl = np.geomspace(1e-2, 1e2, m_tgt)
    m_gl = np.diag(scales_gl) @ o_rot
    log_abs_det_m = float(np.sum(np.log(scales_gl)))
    gl_res = compute_same_beamline_transfer_cov(
        m_gl @ r_tgt,
        m_gl @ c_exp_tgt @ m_gl.T,
        m_gl @ j_flux_tgt,
        c_exp_tr,
        j_flux_tr,
        m_gl @ l_t2,
        nu_op_flux,
        r_tr,
        m_gl @ sigma_t1 @ m_gl.T,
        m_gl @ c_bank @ m_gl.T,
        rho_beam=1.0,
    )
    for mode_key in ("naive_uncorrelated", "mode_a_standalone", "mode_b_beamline_calibrated"):
        assert abs(gl_res[mode_key]["chi2"] - base[mode_key]["chi2"]) < 1e-3
        # Under y -> M y, logdet -> logdet + 2 log|det M|, so NLL -> NLL + log|det M|
        assert abs((gl_res[mode_key]["nll"] - log_abs_det_m) - base[mode_key]["nll"]) < 1e-3
        assert abs(gl_res[mode_key]["cov68_canon"] - base[mode_key]["cov68_canon"]) < 1e-12
        assert abs(gl_res[mode_key]["cov90_canon"] - base[mode_key]["cov90_canon"]) < 1e-12


def run_mock_bnb_rate_shape_toy_closure(
    n_outer: int = 200,
    seed: int = 20261202,
) -> Dict[str, Any]:
    """Run the 200-outer Mock MicroBooNE (1x) & DUNE-ND (100x) Pre-Data Toy Closure Gate.

    Synthetic physics truth:
      - Out-of-world low-E_nu MEC enhancement: ``+22%`` on ``[0.4, 1.0] GeV``, smoothly tapering
        to ``0%`` for ``E_nu >= 2.0 GeV``, plus a ``2402`` nullspace topology contrast.
      - Shared BNB beamline flux draws ``nu_flux ~ N(0, I_2)`` acting identically across mock
        ``2609`` (train) and mock ``2402`` (external same-beamline target).
    """
    rng = np.random.default_rng(int(seed))
    rng_mc = np.random.default_rng(int(seed) + 991)
    b_bins = 64
    e_edges = np.geomspace(0.2, 6.0, b_bins + 1)
    e_grid = 0.5 * (e_edges[:-1] + e_edges[1:])
    de = e_edges[1:] - e_edges[:-1]
    phi_pion = (e_grid / 0.75) ** 1.8 * np.exp(-((e_grid / 0.85) ** 1.6))
    phi_kaon = 0.12 * (e_grid / 2.2) ** 1.2 * np.exp(-e_grid / 2.4)
    phi_de = (phi_pion + phi_kaon) * de
    phi_de /= np.sum(phi_de)

    n_worlds, d_z = 11, 6
    z_worlds = rng.standard_normal((n_worlds, d_z)) * 0.85
    z_worlds[0] = 0.0

    sigma_base_e = 68.0 * (1.0 - np.exp(-e_grid / 0.30)) * ((e_grid / 1.0) ** 0.45)
    log_2mt_ps_worlds = np.tile(np.log(sigma_base_e)[None, :], (n_worlds, 1))
    low_e_env = np.exp(-((e_grid - 0.65) / 0.55) ** 2)
    w_tilts = (
        0.08 * z_worlds[:, 0:1] * low_e_env[None, :]
        + 0.06 * z_worlds[:, 1:2] * np.exp(-((e_grid - 1.25) / 0.5) ** 2)[None, :]
        + 0.04 * z_worlds[:, 2:3]
    )
    log_sigma_worlds = log_2mt_ps_worlds + w_tilts
    tail_worlds = 0.012 + 0.003 * np.tanh(z_worlds[:, 0])

    # Out-of-world low-E_nu MEC-boosted truth: +22% across [0.4, 1.0] GeV, 0% above 2.0 GeV
    z_true = np.array([0.20, -0.15, 0.05, 0.15, -0.10, 0.05], dtype=np.float64)
    rise = 0.5 * (1.0 - np.cos(np.pi * np.clip((e_grid - 0.20) / 0.20, 0.0, 1.0)))
    fall = np.where(
        e_grid >= 2.0,
        0.0,
        np.where(e_grid <= 1.0, 1.0, 0.5 * (1.0 + np.cos(np.pi * (e_grid - 1.0) / 1.0))),
    )
    mec_delta_true = np.log(1.0 + 0.22 * rise * fall)

    rm_k1 = BLogSplineRateModel(
        e_grid,
        z_worlds,
        log_sigma_worlds,
        log_2mt_ps_worlds,
        n_knots=1,
        norm_prior_sd=0.35,
        sub02_tail_frac_worlds=tail_worlds,
    )
    rm_k5 = BLogSplineRateModel(
        e_grid,
        z_worlds,
        log_sigma_worlds,
        log_2mt_ps_worlds,
        n_knots=5,
        norm_prior_sd=0.35,
        shape_prior_sd=0.25,
        shape_smooth_weight=1.0,
        sub02_tail_frac_worlds=tail_worlds,
    )

    m_cc_tr, m_mon_tr, m_tgt = 20, 2, 6
    m_tr = m_cc_tr + m_mon_tr
    centers_tr = np.geomspace(0.26, 5.2, m_cc_tr)
    k_tr_cc = np.exp(-0.5 * ((np.log(e_grid[None, :]) - np.log(centers_tr[:, None])) / 0.22) ** 2)
    k_tr_cc /= np.sum(k_tr_cc, axis=0, keepdims=True)
    sens_tr = rng.standard_normal((m_cc_tr, b_bins, d_z)) * 0.05
    sens_tr -= np.mean(sens_tr, axis=0, keepdims=True)

    centers_mon = np.array([0.8, 2.8], dtype=np.float64)
    k_mon = np.exp(-0.5 * ((np.log(e_grid[None, :]) - np.log(centers_mon[:, None])) / 0.45) ** 2)
    k_mon /= np.sum(k_mon, axis=0, keepdims=True)

    centers_tgt = np.geomspace(0.35, 3.8, m_tgt)
    k_tgt_base = np.exp(-0.5 * ((np.log(e_grid[None, :]) - np.log(centers_tgt[:, None])) / 0.38) ** 2)
    k_tgt_base /= np.sum(k_tgt_base, axis=0, keepdims=True)
    sens_tgt = rng.standard_normal((m_tgt, b_bins, d_z)) * 0.05
    sens_tgt -= np.mean(sens_tgt, axis=0, keepdims=True)

    def forward_tr(rm: BLogSplineRateModel, z_w: np.ndarray, theta_r: np.ndarray, extra_delta_b=None):
        off = rm.eval_offset_and_grads(z_w, theta_r)
        delta_b = off["delta_log_sigma_b"] + (0.0 if extra_delta_b is None else extra_delta_b)
        sig_b = np.exp(log_2mt_ps_worlds[0] + delta_b) * (1.0 + off["sub02_tail_frac"])
        logits = np.log(np.maximum(k_tr_cc, 1e-12)) + np.einsum("mbd,d->mb", sens_tr, z_w)
        logits -= np.max(logits, axis=0, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=0, keepdims=True)
        h_cc = probs * (phi_de * sig_b)[None, :]
        h_mon = 0.28 * k_mon * (phi_de * sigma_base_e)[None, :]
        h_tot = np.vstack([h_cc, h_mon])
        mean_sens = np.einsum("mb,mbd->bd", probs, sens_tr)
        dlogw_dz = off["d_delta_dz_white"] + (off["d_tail_dz_white"] / (1.0 + off["sub02_tail_frac"]))[None, :]
        dy_cc_dz = np.sum(
            h_cc[:, :, None] * ((sens_tr - mean_sens[None, :, :]) + dlogw_dz[None, :, :]),
            axis=1,
        )
        dy_cc_dth = h_cc @ off["d_delta_dtheta_rate"]
        jac = np.vstack([np.hstack([dy_cc_dz, dy_cc_dth]), np.zeros((m_mon_tr, d_z + rm.n_knots))])
        return np.sum(h_tot, axis=1), h_tot, jac, sig_b

    def forward_tgt(rm: BLogSplineRateModel, z_w: np.ndarray, theta_r: np.ndarray, extra_delta_b=None, chan_shift=None):
        off = rm.eval_offset_and_grads(z_w, theta_r)
        delta_b = off["delta_log_sigma_b"] + (0.0 if extra_delta_b is None else extra_delta_b)
        sig_b = np.exp(log_2mt_ps_worlds[0] + delta_b) * (1.0 + off["sub02_tail_frac"])
        logits = np.log(np.maximum(k_tgt_base, 1e-12)) + np.einsum("mbd,d->mb", sens_tgt, z_w)
        logits -= np.max(logits, axis=0, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=0, keepdims=True)
        h_mb = probs * (0.01 * phi_de * sig_b)[None, :]
        if chan_shift is not None:
            h_mb = h_mb * (1.0 + chan_shift)[:, None]
        mean_sens = np.einsum("mb,mbd->bd", probs, sens_tgt)
        dlogw_dz = off["d_delta_dz_white"] + (off["d_tail_dz_white"] / (1.0 + off["sub02_tail_frac"]))[None, :]
        dy_dz = np.sum(
            h_mb[:, :, None] * ((sens_tgt - mean_sens[None, :, :]) + dlogw_dz[None, :, :]),
            axis=1,
        )
        dy_dth = h_mb @ off["d_delta_dtheta_rate"]
        return np.sum(h_mb, axis=1), h_mb, np.hstack([dy_dz, dy_dth]), sig_b

    ood_2402_shift = 0.048 * np.cos(np.linspace(0.0, np.pi, m_tgt))
    y_tr_true, h_tr_true, _, sig_true = forward_tr(rm_k5, z_true, np.zeros(5), extra_delta_b=mec_delta_true)
    y_tgt_true, h_tgt_true, _, _ = forward_tgt(
        rm_k5, z_true, np.zeros(5), extra_delta_b=mec_delta_true, chan_shift=ood_2402_shift
    )

    g_true = np.array([[0.20, 0.0], [0.0, 0.04], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    flux_basis_true = BNBSharedFluxBasis(e_grid, n_poly=4, loading_g=g_true)
    j_flux_tr_true = flux_basis_true.build_target_flux_jacobian(h_tr_true)
    j_flux_tgt_true = flux_basis_true.build_target_flux_jacobian(h_tgt_true)
    c_flux_tr = j_flux_tr_true @ j_flux_tr_true.T
    c_flux_tgt = j_flux_tgt_true @ j_flux_tgt_true.T

    j_det_tr_true = (rng.standard_normal((m_tr, 2)) * 0.014) * y_tr_true[:, None]
    j_det_tr_true[m_cc_tr:, :] *= 0.15
    j_det_tgt_true = (rng.standard_normal((m_tgt, 2)) * 0.014) * y_tgt_true[:, None]
    c_det_tr = j_det_tr_true @ j_det_tr_true.T + np.diag((0.005 * y_tr_true) ** 2)
    c_det_tgt = j_det_tgt_true @ j_det_tgt_true.T + np.diag((0.005 * y_tgt_true) ** 2)

    stat_diag_tr = np.maximum(y_tr_true, 1e-4) * (np.sum(y_tr_true[:m_cc_tr]) / 28000.0)
    stat_diag_tr[m_cc_tr:] = (0.035 * y_tr_true[m_cc_tr:]) ** 2
    c_stat_tr_1x = np.diag(stat_diag_tr)
    c_stat_tgt_1x = np.diag(np.maximum(y_tgt_true, 1e-6) * (np.sum(y_tgt_true) / 30000.0))

    prof_1x, info_1x = build_partitioned_woodbury_from_split(
        c_stat_tr_1x, c_flux_tr, c_det_tr, mc_var_scale=0.0, max_flux_rank=2
    )
    c_stat_tr_100x = c_stat_tr_1x / 100.0
    prof_100x, _ = build_partitioned_woodbury_from_split(
        c_stat_tr_100x, c_flux_tr, c_det_tr, mc_var_scale=0.0, max_flux_rank=2
    )
    c_exp_tr_1x = c_stat_tr_1x + c_flux_tr + c_det_tr
    c_exp_tgt_1x = c_stat_tgt_1x + c_flux_tgt + c_det_tgt

    _, h_tr_nom, _, _ = forward_tr(rm_k5, np.zeros(d_z), np.zeros(5))
    cal_flux_basis = BNBSharedFluxBasis(e_grid, n_poly=4).fit_from_2609_cov_flux(
        c_flux_tr, h_tr_nom, max_modes=info_1x["n_flux"], j_flux_2609=info_1x["j_flux"]
    )

    def gn_fit(rm: BLogSplineRateModel, y_obs: np.ndarray, w_wood: np.ndarray, n_iter: int = 5):
        z = np.zeros(d_z, dtype=np.float64)
        th = np.zeros(rm.n_knots, dtype=np.float64)
        p_z = np.eye(d_z, dtype=np.float64)
        _, _, p_th = rm.prior_penalty_and_grad(th)
        p_tot = (
            np.block([[p_z, np.zeros((d_z, rm.n_knots))], [np.zeros((rm.n_knots, d_z)), p_th]])
            if rm.n_knots > 0
            else p_z
        )
        for _ in range(n_iter):
            y_p, h_p, jac, sig_p = forward_tr(rm, z, th)
            r = y_obs - y_p
            g_pen = np.concatenate([z, p_th @ th]) if rm.n_knots > 0 else z
            hess = jac.T @ w_wood @ jac + p_tot
            step = np.linalg.solve(hess, jac.T @ (w_wood @ r) - g_pen)
            z = z + step[:d_z]
            if rm.n_knots > 0:
                th = th + step[d_z:]
        y_p, h_p, jac, sig_p = forward_tr(rm, z, th)
        hess = jac.T @ w_wood @ jac + p_tot
        cov_th = np.linalg.inv(hess)
        return z, th, y_p, h_p, jac, sig_p, cov_th @ (jac.T @ w_wood), cov_th

    y_w_tr = np.zeros((n_worlds, m_tr), dtype=np.float64)
    y_w_tgt = np.zeros((n_worlds, m_tgt), dtype=np.float64)
    for w in range(n_worlds):
        w_chan = 0.062 * np.cos(np.linspace(0.0, np.pi, m_tgt) + 0.5 * w)
        y_w_tr[w], _, _, _ = forward_tr(rm_k5, z_worlds[w], np.zeros(5))
        y_w_tgt[w], _, _, _ = forward_tgt(rm_k5, z_worlds[w], np.zeros(5), chan_shift=w_chan)

    nu0_true_l, nu0_hat_l, nu0_pull_l = [], [], []
    c68_naive_a, c90_naive_a, c68_naive_b, c90_naive_b = [], [], [], []
    c68_a, c90_a, c68_b, c90_b = [], [], [], []
    dnll_a_l, dnll_b_l, nll_a_l, nll_b_l = [], [], [], []
    rmse_k1_100x, rmse_k5_100x, chi2_k1_100x, chi2_k5_100x = [], [], [], []

    l_tgt_indep = np.linalg.cholesky(c_stat_tgt_1x + c_det_tgt)
    rem_tr_diag_1x = np.diag(c_stat_tr_1x) + np.diag(c_det_tr - j_det_tr_true @ j_det_tr_true.T)
    rem_tr_diag_100x = np.diag(c_stat_tr_100x) + np.diag(c_det_tr - j_det_tr_true @ j_det_tr_true.T)
    jf_eig = info_1x["j_flux"]
    rot_to_eig = (jf_eig.T @ j_flux_tr_true) / np.sum(jf_eig * jf_eig, axis=0)[:, None]

    for _ in range(int(n_outer)):
        nu_f = rng_mc.standard_normal(2)
        nu_f_eig = rot_to_eig @ nu_f
        nu_d_tr = rng_mc.standard_normal(2)
        eps_tr_1x = np.sqrt(rem_tr_diag_1x) * rng_mc.standard_normal(m_tr)
        y_obs_1x = y_tr_true + j_flux_tr_true @ nu_f + j_det_tr_true @ nu_d_tr + eps_tr_1x
        y_tgt_obs_1x = y_tgt_true + j_flux_tgt_true @ nu_f + l_tgt_indep @ rng_mc.standard_normal(m_tgt)

        z_hat, th_hat, y_tr_hat, _, jac_tr, _, a_t2, cov_theta = gn_fit(rm_k5, y_obs_1x, prof_1x.w_wood)
        r_tr_obs = y_obs_1x - y_tr_hat
        nu_f_hat = prof_1x.profile_nu_blocks(r_tr_obs, info_1x["n_flux"])["nu_flux"]
        b_nu_th = info_1x["nu_op_flux"] @ jac_tr
        cov_nu_post = (
            info_1x["k_nu_inv"][: info_1x["n_flux"], : info_1x["n_flux"]]
            + b_nu_th @ cov_theta @ b_nu_th.T
        )
        nu0_true_l.append(float(nu_f_eig[0]))
        nu0_hat_l.append(float(nu_f_hat[0]))
        nu0_pull_l.append(float((nu_f_hat[0] - nu_f_eig[0]) / np.sqrt(cov_nu_post[0, 0])))

        y_tgt_hat, h_tgt_hat, jac_tgt, _ = forward_tgt(rm_k5, z_hat, th_hat)
        j_flux_tgt_cal = cal_flux_basis.build_target_flux_jacobian(h_tgt_hat)
        l_t2_tgt = jac_tgt @ a_t2
        l_t2_tr_self = jac_tr @ a_t2
        e_w = (y_w_tgt - y_tgt_hat[None, :]) - ((y_w_tr - y_tr_hat[None, :]) @ a_t2.T @ jac_tgt.T)
        sigma_t1 = (e_w.T @ e_w) / float(n_worlds)

        r_tgt_sa = y_tgt_obs_1x - y_tgt_hat
        tr_tot = compute_same_beamline_transfer_cov(
            r_tgt_sa,
            c_exp_tgt_1x,
            j_flux_tgt_cal,
            c_exp_tr_1x,
            info_1x["j_flux"],
            l_t2_tgt,
            info_1x["nu_op_flux"],
            r_tr_obs,
            sigma_t1,
            None,
            rho_beam=1.0,
            l_t2_train_self=l_t2_tr_self,
        )
        tr_t2 = compute_same_beamline_transfer_cov(
            r_tgt_sa,
            c_exp_tgt_1x,
            j_flux_tgt_cal,
            c_exp_tr_1x,
            info_1x["j_flux"],
            l_t2_tgt,
            info_1x["nu_op_flux"],
            r_tr_obs,
            np.zeros((m_tgt, m_tgt), dtype=np.float64),
            None,
            rho_beam=1.0,
            l_t2_train_self=l_t2_tr_self,
        )
        c68_naive_a.append(tr_tot["naive_uncorrelated"]["cov68_canon"])
        c90_naive_a.append(tr_tot["naive_uncorrelated"]["cov90_canon"])
        c68_naive_b.append(tr_tot["naive_mode_b_uncorrelated"]["cov68_canon"])
        c90_naive_b.append(tr_tot["naive_mode_b_uncorrelated"]["cov90_canon"])
        c68_a.append(tr_tot["mode_a_standalone"]["cov68_canon"])
        c90_a.append(tr_tot["mode_a_standalone"]["cov90_canon"])
        c68_b.append(tr_tot["mode_b_beamline_calibrated"]["cov68_canon"])
        c90_b.append(tr_tot["mode_b_beamline_calibrated"]["cov90_canon"])
        nll_a_l.append(tr_tot["mode_a_standalone"]["nll"])
        nll_b_l.append(tr_tot["mode_b_beamline_calibrated"]["nll"])
        dnll_a_l.append(tr_tot["mode_a_standalone"]["nll"] - tr_t2["mode_a_standalone"]["nll"])
        dnll_b_l.append(
            tr_tot["mode_b_beamline_calibrated"]["nll"] - tr_t2["mode_b_beamline_calibrated"]["nll"]
        )

        # 100x DUNE-ND exposure comparison: Option 1 (K=1) vs Unified Option 2 (K=5)
        eps_tr_100x = np.sqrt(rem_tr_diag_100x) * rng_mc.standard_normal(m_tr)
        y_obs_100x = y_tr_true + j_flux_tr_true @ nu_f + j_det_tr_true @ nu_d_tr + eps_tr_100x
        _, _, yp1, _, _, sig1, _, _ = gn_fit(rm_k1, y_obs_100x, prof_100x.w_wood, n_iter=5)
        _, _, yp5, _, _, sig5, _, _ = gn_fit(rm_k5, y_obs_100x, prof_100x.w_wood, n_iter=5)
        rmse_k1_100x.append(float(np.sqrt(np.sum(phi_de * (np.log(sig1) - np.log(sig_true)) ** 2))))
        rmse_k5_100x.append(float(np.sqrt(np.sum(phi_de * (np.log(sig5) - np.log(sig_true)) ** 2))))
        chi2_k1_100x.append(float(prof_100x.profiled_chi2(y_obs_100x - yp1)))
        chi2_k5_100x.append(float(prof_100x.profiled_chi2(y_obs_100x - yp5)))

    return {
        "n_outer": int(n_outer),
        "mec_boost_at_0p7_gev_pct": float(
            100.0 * (np.exp(mec_delta_true[np.argmin(np.abs(e_grid - 0.7))]) - 1.0)
        ),
        "mec_max_abs_above_2gev_pct": float(
            100.0 * np.max(np.abs(np.exp(mec_delta_true[e_grid >= 2.0]) - 1.0))
        ),
        "nu_flux_lead_corr": float(np.corrcoef(nu0_true_l, nu0_hat_l)[0, 1]),
        "nu_flux_pull_mean": float(np.mean(nu0_pull_l)),
        "nu_flux_pull_std": float(np.std(nu0_pull_l, ddof=1)),
        "dune_100x_log_sigma_rmse_k1": float(np.mean(rmse_k1_100x)),
        "dune_100x_log_sigma_rmse_k5": float(np.mean(rmse_k5_100x)),
        "dune_100x_chi2_k1": float(np.mean(chi2_k1_100x)),
        "dune_100x_chi2_k5": float(np.mean(chi2_k5_100x)),
        "cov68_naive_a": float(np.mean(c68_naive_a)),
        "cov90_naive_a": float(np.mean(c90_naive_a)),
        "cov68_naive_b": float(np.mean(c68_naive_b)),
        "cov90_naive_b": float(np.mean(c90_naive_b)),
        "cov68_mode_a": float(np.mean(c68_a)),
        "cov90_mode_a": float(np.mean(c90_a)),
        "cov68_mode_b": float(np.mean(c68_b)),
        "cov90_mode_b": float(np.mean(c90_b)),
        "nll_mode_a": float(np.mean(nll_a_l)),
        "nll_mode_b": float(np.mean(nll_b_l)),
        "delta_nll_t1xt2_vs_t2_mode_a": float(np.mean(dnll_a_l)),
        "delta_nll_t1xt2_vs_t2_mode_b": float(np.mean(dnll_b_l)),
    }


def test_mock_200_outer_microboone_1x_and_dune_nd_100x_closure_gate():
    """Execute and assert all 200-outer Mock MicroBooNE (1x) & DUNE-ND (100x) pre-data closure gates."""
    res = run_mock_bnb_rate_shape_toy_closure(n_outer=200, seed=20261202)

    # 1. Verify exact out-of-world low-E_nu MEC truth construction (+22% at 0.4-1.0 GeV, 0% above 2 GeV)
    assert abs(res["mec_boost_at_0p7_gev_pct"] - 22.0) < 0.05
    assert res["mec_max_abs_above_2gev_pct"] == 0.0

    # 2. K=5 (Unified Option 2) beats K=1 (Option 1) strongly at 100x DUNE-ND exposure
    assert res["dune_100x_log_sigma_rmse_k5"] < 0.60 * res["dune_100x_log_sigma_rmse_k1"]
    assert res["dune_100x_chi2_k5"] < 0.10 * res["dune_100x_chi2_k1"]

    # 3. Unbiased nu_flux recovery: r > 0.85, pull mean within +-0.15, pull std within [0.80, 1.20]
    assert res["nu_flux_lead_corr"] > 0.85
    assert abs(res["nu_flux_pull_mean"]) <= 0.15
    assert 0.80 <= res["nu_flux_pull_std"] <= 1.20

    # 4. Calibrated Cov68 (63%-75%) & Cov90 (86%-94%) on same-beamline 2402 transfer under Mode A & Mode B
    assert 0.63 <= res["cov68_mode_a"] <= 0.75
    assert 0.86 <= res["cov90_mode_a"] <= 0.94
    assert 0.63 <= res["cov68_mode_b"] <= 0.75
    assert 0.86 <= res["cov90_mode_b"] <= 0.94

    # Naive rho_beam=0 over-covers relative to accounting for shared BNB beamline correlation
    assert res["cov68_naive_a"] > res["cov68_mode_a"]
    assert res["cov90_naive_a"] > res["cov90_mode_a"]
    assert res["cov68_naive_b"] > res["cov68_mode_b"]
    assert res["cov90_naive_b"] > res["cov90_mode_b"]
    assert res["nll_mode_b"] < res["nll_mode_a"]

    # 5. Strictly negative Delta NLL (T1xT2 vs T2-only)
    assert res["delta_nll_t1xt2_vs_t2_mode_a"] < -1.0
    assert res["delta_nll_t1xt2_vs_t2_mode_b"] < -1.0


def test_matern32_default_fd_parity_at_base_world_d0_and_gaussian_legacy():
    """Verify Matern-3/2 default kernel settings and < 1e-9 FD + PyTorch autograd parity even at d == 0."""
    rng = np.random.default_rng(314)
    b_bins, n_worlds, d_z = 48, 11, 16
    e_grid = np.geomspace(0.2, 7.0, b_bins)
    z_worlds = rng.standard_normal((n_worlds, d_z)) * 0.85
    # Include a close world pair mimicking W00/W01 (0.286 Fisher units apart)
    z_worlds[1] = z_worlds[0].copy()
    z_worlds[1, 0] += 0.286

    diff_ww = z_worlds[:, None, :] - z_worlds[None, :, :]
    dists = np.sqrt(np.sum(diff_ww ** 2, axis=-1))[np.triu_indices(n_worlds, k=1)]
    med_dist = float(np.median(dists[dists > 1e-12]))

    log_2mt_ps = np.tile(np.log(55.0 * (e_grid ** 0.35))[None, :], (n_worlds, 1))
    delta_w = 0.12 * z_worlds[:, 0:1] - 0.08 * z_worlds[:, 1:2] * np.linspace(-1.0, 1.0, b_bins)[None, :]
    delta_w[1] -= 0.38  # large no_res step across small 0.286 z-gap!
    log_sig_w = log_2mt_ps + delta_w
    tail_w = 0.012 + 0.003 * np.tanh(z_worlds[:, 0])

    rm_mat = BLogSplineRateModel(
        e_grid, z_worlds, log_sig_w, log_2mt_ps, n_knots=5, sub02_tail_frac_worlds=tail_w
    )
    rm_gau = BLogSplineRateModel(
        e_grid, z_worlds, log_sig_w, log_2mt_ps, n_knots=5, kernel_kind="gaussian", sub02_tail_frac_worlds=tail_w
    )
    assert rm_mat.kernel_kind == "matern32"
    assert abs(rm_mat.kernel_ell - 0.35 * med_dist) < 1e-13
    assert abs(rm_mat.kernel_ridge - 1e-3) < 1e-15
    assert rm_gau.kernel_kind == "gaussian"
    assert abs(rm_gau.kernel_ell - med_dist) < 1e-13
    assert abs(rm_gau.kernel_ridge - 1e-4) < 1e-15
    assert np.max(np.abs(rm_mat.c_coef)) < 0.2 * np.max(np.abs(rm_gau.c_coef))

    # Exact FD and PyTorch autograd parity both off-world AND right AT z == z_worlds[0] (d == 0!)
    eps = 1e-6
    theta_test = np.array([0.04, -0.03, 0.02, -0.01, 0.008], dtype=np.float64)
    w_proj = torch.linspace(0.4, 1.3, b_bins, dtype=torch.float64)
    for z_pt in (z_worlds[0].copy(), z_worlds[1].copy(), rng.standard_normal(d_z) * 0.6):
        ev = rm_mat.eval_offset_and_grads(z_pt, theta_test)
        fd_z = np.zeros((b_bins, d_z), dtype=np.float64)
        fd_tail = np.zeros(d_z, dtype=np.float64)
        for j in range(d_z):
            dz = np.zeros(d_z, dtype=np.float64)
            dz[j] = eps
            ev_p = rm_mat.eval_offset_and_grads(z_pt + dz, theta_test)
            ev_m = rm_mat.eval_offset_and_grads(z_pt - dz, theta_test)
            fd_z[:, j] = (ev_p["delta_log_sigma_b"] - ev_m["delta_log_sigma_b"]) / (2.0 * eps)
            fd_tail[j] = (ev_p["sub02_tail_frac"] - ev_m["sub02_tail_frac"]) / (2.0 * eps)
        assert np.max(np.abs(ev["d_delta_dz_white"] - fd_z)) < 1e-9
        assert np.max(np.abs(ev["d_tail_dz_white"] - fd_tail)) < 1e-9

        # PyTorch autograd NaN-free exact parity right at d == 0!
        z_t = torch.tensor(z_pt, dtype=torch.float64, requires_grad=True)
        th_t = torch.tensor(theta_test, dtype=torch.float64, requires_grad=True)
        out_t = rm_mat.eval_offset_torch(z_t, th_t)
        loss = (out_t["delta_log_sigma_b"] * w_proj).sum() + 2.5 * out_t["sub02_tail_frac"]
        gz_1st, gth_1st = torch.autograd.grad(loss, (z_t, th_t), create_graph=True)
        h_diag_0 = torch.autograd.grad(gz_1st[0], z_t, retain_graph=True)[0]
        assert torch.all(torch.isfinite(gz_1st)) and torch.all(torch.isfinite(gth_1st))
        assert torch.all(torch.isfinite(h_diag_0))
        exp_gz = w_proj.numpy() @ ev["d_delta_dz_white"] + 2.5 * ev["d_tail_dz_white"]
        exp_gth = w_proj.numpy() @ ev["d_delta_dtheta_rate"]
        assert np.max(np.abs(gz_1st.detach().numpy() - exp_gz)) < 1e-13
        assert np.max(np.abs(gth_1st.detach().numpy() - exp_gth)) < 1e-13


def test_real_100k_world_rates_matern32_eliminates_w00_w01_dipole_and_w03_lowo():
    """Verify max|c_coef| < 3.0 and unfitted W03 LOWO < 5% on real m2_159M_step100k_world_rates.npz."""
    from nutmeg.uq.priors import whiten_zmap_embeddings_by_fisher

    repo_root = Path(__file__).resolve().parents[1]
    wr_path = repo_root / "data" / "experimental" / "microboone_2609_40237" / "m2_159M_step100k_world_rates.npz"
    fb_path = repo_root / "data" / "experimental" / "microboone_2609_40237" / "zmap_fisher_159M_step100000_ema.npz"
    if not (wr_path.exists() and fb_path.exists()):
        pytest.skip("Local 100k world_rates / fisher bundles not staged in this checkout")

    wr = np.load(wr_path, allow_pickle=True)
    fb = np.load(fb_path, allow_pickle=True)
    ch_list = [str(x) for x in fb["channels"]]
    f_ar40 = np.asarray(fb["F_total"][ch_list.index("nu14_Ar40")], dtype=np.float64)
    z_worlds = np.asarray(fb["Z_worlds"], dtype=np.float64)
    z_wh, _, _ = whiten_zmap_embeddings_by_fisher(z_worlds, [f_ar40], channel_weights=[1.0])

    pos_mask = np.asarray(wr["positive_flux_mask_02_90"], dtype=bool)
    e_grid = np.asarray(wr["e_bnb_mid_gev"], dtype=np.float64)[pos_mask]
    lsig = np.asarray(wr["log_sigma_worlds_1e38"], dtype=np.float64)[:, pos_mask]
    lps = np.asarray(wr["log_2mt_ps_worlds"], dtype=np.float64)[:, pos_mask]
    phi_de = (
        np.asarray(wr["phi_hat_bnb_02_90"], dtype=np.float64)[pos_mask]
        * np.asarray(wr["de_bnb_02_90_gev"], dtype=np.float64)[pos_mask]
    )
    tail_w = np.asarray(wr["sub02_tail_frac_worlds"], dtype=np.float64)

    rm_full = BLogSplineRateModel.from_world_rates_npz(
        wr_path, z_wh, n_knots=5, positive_flux_only=True
    )
    assert rm_full.kernel_kind == "matern32"
    assert float(np.max(np.abs(rm_full.c_coef))) < 3.0

    # Unfitted Leave-One-World-Out (LOWO) prediction on W03 (G18_10b_NUISANCE)
    w_test = 3
    keep = [i for i in range(len(z_wh)) if i != w_test]
    rm_lowo = BLogSplineRateModel(
        e_grid_gev=e_grid,
        z_worlds_white=z_wh[keep],
        log_sigma_worlds_1e38=lsig[keep],
        log_2mt_ps_worlds=lps[keep],
        n_knots=5,
        sub02_tail_frac_worlds=tail_w[keep],
    )
    off_w3 = rm_lowo.eval_offset_and_grads(z_wh[w_test], np.zeros(5))
    pred_sig_w3 = float(np.sum(phi_de * np.exp(lps[w_test] + off_w3["delta_log_sigma_b"]))) * (
        1.0 + off_w3["sub02_tail_frac"]
    )
    true_sig_w3 = float(np.sum(phi_de * np.exp(lsig[w_test]))) * (1.0 + float(tail_w[w_test]))
    rel_err_w3 = abs(pred_sig_w3 - true_sig_w3) / true_sig_w3
    assert rel_err_w3 < 0.05, f"Expected W03 unfitted LOWO error < 5%, got {100.0 * rel_err_w3:.2f}%"


def test_lock_norm_offset_normalized_shape_optimization_and_registered_defaults(tmp_path: Path):
    """Verify lock_norm_offset=True keeps theta_rate[0] == 0.0 on normalized targets & check JSON profiles."""
    import json
    import subprocess
    import sys

    from nutmeg.uq import load_eval_defaults, load_solver_defaults

    rng = np.random.default_rng(2026)
    b_bins, n_worlds, d_z, m_obs = 48, 9, 8, 16
    e_grid = np.geomspace(0.2, 6.0, b_bins)
    phi_de = np.exp(-((e_grid - 0.8) / 0.65) ** 2)
    phi_de /= np.sum(phi_de)
    z_worlds = rng.standard_normal((n_worlds, d_z)) * 0.7
    z_worlds[0] = 0.0
    log_2mt_ps = np.tile(np.log(50.0 * (e_grid ** 0.35))[None, :], (n_worlds, 1))
    log_sig_w = log_2mt_ps + 0.06 * z_worlds[:, 0:1]

    rm_locked = BLogSplineRateModel(
        e_grid, z_worlds, log_sig_w, log_2mt_ps, n_knots=5, lock_norm_offset=True
    )
    assert rm_locked.lock_norm_offset is True
    assert not rm_locked.active_theta_mask[0] and np.all(rm_locked.active_theta_mask[1:])

    # 1. Non-zero theta_rate[0] input is strictly ignored and column 0 / grad[0] are identically 0.0
    th_pert = np.array([2.75, -0.06, 0.04, -0.02, 0.01], dtype=np.float64)
    th_zero0 = np.array([0.0, -0.06, 0.04, -0.02, 0.01], dtype=np.float64)
    ev_pert = rm_locked.eval_offset_and_grads(z_worlds[0], th_pert)
    ev_zero0 = rm_locked.eval_offset_and_grads(z_worlds[0], th_zero0)
    assert np.array_equal(ev_pert["delta_log_sigma_b"], ev_zero0["delta_log_sigma_b"])
    assert np.all(ev_pert["d_delta_dtheta_rate"][:, 0] == 0.0)

    pen_p, grad_p, hess_p = rm_locked.prior_penalty_and_grad(th_pert)
    pen_z, grad_z, _ = rm_locked.prior_penalty_and_grad(th_zero0)
    assert pen_p == pen_z
    assert grad_p[0] == 0.0 and np.array_equal(grad_p, grad_z)
    assert hess_p[0, 0] > 0.0 and np.all(hess_p[0, 1:] == 0.0)

    z_t = torch.tensor(z_worlds[0], dtype=torch.float64, requires_grad=True)
    th_t = torch.tensor(th_pert, dtype=torch.float64, requires_grad=True)
    out_t = rm_locked.eval_offset_torch(z_t, th_t)
    out_t["delta_log_sigma_b"].sum().backward()
    assert float(th_t.grad[0].item()) == 0.0
    assert float(th_t.grad[1:].abs().max().item()) > 0.0

    # 2. Multi-step Gauss-Newton optimization on a purely normalized (scale-invariant) target p_obs = y / sum(y)
    centers = np.geomspace(0.25, 4.5, m_obs)
    ker = np.exp(-0.5 * ((np.log(e_grid[None, :]) - np.log(centers[:, None])) / 0.25) ** 2)
    ker /= np.sum(ker, axis=0, keepdims=True)
    sens = rng.standard_normal((m_obs, b_bins, d_z)) * 0.05
    sens -= np.mean(sens, axis=0, keepdims=True)

    def forward_norm_shape(z_w: np.ndarray, th_r: np.ndarray):
        off = rm_locked.eval_offset_and_grads(z_w, th_r)
        sig_b = np.exp(log_2mt_ps[0] + off["delta_log_sigma_b"])
        logits = np.log(np.maximum(ker, 1e-12)) + np.einsum("mbd,d->mb", sens, z_w)
        logits -= np.max(logits, axis=0, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=0, keepdims=True)
        w_b = phi_de * sig_b
        y_raw = probs @ w_b  # (M,)
        s_tot = float(np.sum(y_raw))
        p_shape = y_raw / s_tot

        mean_sens = np.einsum("mb,mbd->bd", probs, sens)
        dh_dz = (probs * w_b[None, :])[:, :, None] * (
            (sens - mean_sens[None, :, :]) + off["d_delta_dz_white"][None, :, :]
        )
        dy_dz = np.sum(dh_dz, axis=1)
        dy_dth = (probs * w_b[None, :]) @ off["d_delta_dtheta_rate"]
        j_raw = np.hstack([dy_dz, dy_dth])
        j_norm = ((np.eye(m_obs) - np.outer(p_shape, np.ones(m_obs))) / s_tot) @ j_raw
        return p_shape, j_norm

    p_target, _ = forward_norm_shape(
        np.array([0.25, -0.15, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.12, -0.07, 0.03, 0.0]),
    )
    w_shape = np.eye(m_obs) * 1.0e5
    z_cur = np.zeros(d_z, dtype=np.float64)
    th_cur = np.zeros(5, dtype=np.float64)
    _, _, p_th = rm_locked.prior_penalty_and_grad(th_cur)
    p_tot = np.block([[np.eye(d_z), np.zeros((d_z, 5))], [np.zeros((5, d_z)), p_th]])

    init_chi2 = float((p_target - forward_norm_shape(z_cur, th_cur)[0]) @ w_shape @ (p_target - forward_norm_shape(z_cur, th_cur)[0]))
    for _ in range(6):
        p_pred, j_norm = forward_norm_shape(z_cur, th_cur)
        r = p_target - p_pred
        _, g_th, _ = rm_locked.prior_penalty_and_grad(th_cur)
        g_pen = np.concatenate([z_cur, g_th])
        step = np.linalg.solve(j_norm.T @ w_shape @ j_norm + p_tot, j_norm.T @ (w_shape @ r) - g_pen)
        assert step[d_z] == 0.0
        z_cur = z_cur + step[:d_z]
        th_cur = th_cur + step[d_z:]
        assert th_cur[0] == 0.0

    fin_chi2 = float((p_target - forward_norm_shape(z_cur, th_cur)[0]) @ w_shape @ (p_target - forward_norm_shape(z_cur, th_cur)[0]))
    assert th_cur[0] == 0.0
    assert np.linalg.norm(th_cur[1:]) > 0.03
    assert fin_chi2 < 0.05 * init_chi2

    # 3. Verify registered UQ JSON profiles & scripts/check_uq_defaults.py CLI
    repo_root = Path(__file__).resolve().parents[1]
    checker_script = repo_root / "scripts" / "check_uq_defaults.py"
    for kind, loader in (("eval", load_eval_defaults), ("solver", load_solver_defaults)):
        prof = loader()
        s = prof["settings"]
        assert s["m2_multichan_base_step"] == 100000
        assert s["observable_mode"] == "rate_shape"
        assert s["rate_model"] == "blogspline_k5_matern32"
        assert s["rate_knots"] == 5
        assert s["rate_kernel_kind"] == "matern32"
        assert s["lock_norm_offset"] is False
        assert s["lock_norm_offset_on_shape"] is True
        rec_path = tmp_path / f"rec_{kind}.json"
        rec_path.write_text(json.dumps({"profile": prof["profile"], "settings": s}), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(checker_script), kind, str(rec_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

