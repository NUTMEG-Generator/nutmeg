"""Regression & algebraic parity tests for promoted UQ fast defaults (Layer A1 + A2 + B1)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
UQ_FAST_DIR = REPO_ROOT / "nutmeg" / "uq"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(UQ_FAST_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_uq_defaults
import fast_global_blocks
import woodbury_gn93

from nutmeg.uq import (
    DEFAULT_T1_BETA2_1SIGMA,
    DEFAULT_T1_D0,
    DEFAULT_T1XT2_BETA2_EXPLICIT_LR4,
    DEFAULT_T1XT2_BETA2_OPAQUE_SPLIT,
    DEFAULT_T1XT2_V2_BETA2_EXPLICIT_LR4,
    DEFAULT_T1XT2_V2_BETA2_OPAQUE_SPLIT,
    DEFAULT_T1XT2_V2_DELTA0,
    DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4,
    DEFAULT_T1XT2_V25_BETA2_OPAQUE_SPLIT,
    DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4,
    LORA_RMS_FIX_VERSION,
    build_physical_reference_blocks,
    build_woodbury_nonlin_lowrank_profile,
    calibrate_term2_logfo,
    check_lora_rms_fix_compatibility,
    compute_exact_term1_cov,
    compute_excess_ood_stat,
    compute_loo_blended_scale,
    compute_pure_nullspace_term1_sigma,
    compute_t1xt2_joint_covariance,
    compute_t1xt2_unified_interval,
    compute_two_term_t1_band,
    compute_v25_term1_cov,
    convolve_signed_boot_with_gaussian,
    estimate_c_noise_analytic,
    estimate_c_noise_from_boot,
    eval_block_ood_stats,
    evaluate_v2_ood_gate,
    evaluate_v25_ood_gate,
    extract_lowrank_nonlin_factors,
    load_eval_defaults,
    load_solver_defaults,
    mc_var_scale_from_bank,
    stamp_lora_metadata,
    verify_gauss_markov_excess_risk,
)
from nutmeg.uq.woodbury import (
    build_opaque_woodbury_from_split,
    build_opaque_woodbury_from_total,
    build_woodbury_profile,
    classify_susceptibility,
    estimate_nonlinear_det_cov,
    profile_summary,
    unclipped_signed_percentile_interval,
)


def test_registered_profiles_and_checker_pass_and_reject():
    for kind, loader in (("eval", load_eval_defaults), ("solver", load_solver_defaults)):
        profile = loader()
        assert profile["profile"].startswith("uq-")
        assert isinstance(profile["settings"], dict) and len(profile["settings"]) >= 10

        # Exact defaults pass with zero overrides
        record = {"profile": profile["profile"], "settings": copy.deepcopy(profile["settings"])}
        check_uq_defaults.check(record, profile)

        # Undeclared override must fail
        first_bool = next(k for k, v in profile["settings"].items() if isinstance(v, bool))
        bad_record = copy.deepcopy(record)
        bad_record["settings"][first_bool] = not profile["settings"][first_bool]
        with pytest.raises(ValueError, match="Missing or stale overrides"):
            check_uq_defaults.check(bad_record, profile)

        # Declared override with scope and reason must pass
        good_override = copy.deepcopy(bad_record)
        good_override["overrides"] = {
            first_bool: {
                "from": profile["settings"][first_bool],
                "to": not profile["settings"][first_bool],
                "scope": "unit test",
                "reason": "verify explicit override acceptance",
            }
        }
        check_uq_defaults.check(good_override, profile)

    # Numeric cache_gb override must be accepted on solver profile
    solver = load_solver_defaults()
    rec = {
        "profile": solver["profile"],
        "settings": {**solver["settings"], "cache_gb": 16.0},
        "overrides": {
            "cache_gb": {
                "from": "auto",
                "to": 16.0,
                "scope": "40GB A100 unit test",
                "reason": "explicit cap",
            }
        },
    }
    check_uq_defaults.check(rec, solver)

    # Verify two_tier_t2 emitted records stay in exact schema sync with registered profiles
    from nutmeg.uq import two_tier_t2

    check_uq_defaults.check(two_tier_t2.UQ_SOLVER_FAST_V1, load_solver_defaults())
    check_uq_defaults.check(two_tier_t2.UQ_EVAL_FAST_V1, load_eval_defaults())

    # Verify Track 3, Track 4, Zero-Retraining CH Opener, and WS1-WS4 defaults & qualification receipts are registered
    eval_prof = load_eval_defaults()
    solver_prof = load_solver_defaults()
    for prof in (eval_prof, solver_prof):
        s = prof["settings"]
        q = prof["qualification"]
        assert s["t1_shrinkage_mode"] == "rank_aware_neff"
        assert s["ood_nuisance_projector"] == "frozen_ref"
        assert s["lora_profile"] == "expanded_v2"
        assert s["kl_audit_events"] == 8192
        assert s["stage2_zprime_workflow"] == "stage2_screen_top3_distinct_families"
        assert s["stage2_init_mode"] == "discrete"
        assert s["nd_fd_osc_transfer_mode"] == "mode_a_t1xt2"
        for req_q in (
            "track3_rank_aware_shrinkage_and_ood_gate",
            "zero_retraining_ch_opener_100k",
            "ws1_stage2_screen_and_spherical_bma",
            "ws2_track5b1_cross_nucleus_joint",
            "ws3_track5b2_nd_fd_oscillation",
            "ws4_true_ood_holdout_evaluation",
        ):
            assert req_q in q, f"Missing qualification receipt {req_q!r}"
        assert "spherical_bma" in q["ws1_stage2_screen_and_spherical_bma"]["proposal2_spherical_bma_opt_in"]
        assert "600.2/238" in q["ws1_stage2_screen_and_spherical_bma"]["proposal2_spherical_bma_opt_in"]
        assert "1.2064" in q["ws1_stage2_screen_and_spherical_bma"]["proposal2_spherical_bma_opt_in"]
    assert solver_prof["settings"]["decoupled_zprime_fisher_step"] is True
    assert solver_prof["settings"]["confirmations_paired_dz_cap"] is True
    assert solver_prof["settings"]["stage2_screen_top_k"] == 3
    assert solver_prof["settings"]["stage2_screen_mode"] == "fast"
    assert solver_prof["settings"]["stage2_screen_selection_metric"] == "blind_j2"
    # Verify hardened WS2 Fit B cross-nucleus defaults & 4-way ablation receipt
    assert solver_prof["settings"]["cross_nucleus_lam_kl_c12"] == 300.0
    assert solver_prof["settings"]["cross_nucleus_inc_kl_events"] == 16384
    assert solver_prof["settings"]["cross_nucleus_minerva_fit_observables"] == "dpt"
    assert solver_prof["settings"]["cross_nucleus_minerva_cov_policy"] == "unscaled"
    assert solver_prof["settings"]["cross_nucleus_forbid_unscaled_multi_obs"] is True
    ws2_q = solver_prof["qualification"]["ws2_track5b1_cross_nucleus_joint"]
    ab = ws2_q["fit_b_mb_plus_minerva_blind_t2k_ablation_4way"]
    assert "th_c12[0]=+0.188" in ab["fitB_hardened_dpt_only_1obs_unscaled_lam300_16k_WINNER"]
    assert "ess=0.915" in ab["fitB_hardened_dpt_only_1obs_unscaled_lam300_16k_WINNER"]
    assert "0.0021" in ab["fitB_hardened_unscaled_4obs_FORBIDDEN"]
    assert "6.7e-5" in ab["fitB_hardened_unscaled_4obs_FORBIDDEN"]
    assert "ws1_spherical_bma_opt_in" in solver_prof["legacy_compatibility"]
    assert "ws2_cross_nucleus_cov_policy" in solver_prof["legacy_compatibility"]
    assert "ws1_and_track5b_policy" in eval_prof["notes"]
    assert "track4_expanded_v2_lora_and_audit" in eval_prof["qualification"]
    assert "track4_expanded_v2_lora_decoupled_zprime_and_confirm" in solver_prof["qualification"]


def test_woodbury_profile_rank_restoration_and_nu_optimality():
    rng = np.random.default_rng(20261129)
    m, r_eff, p = 60, 48, 8
    # Rank-deficient stat cov (mimicking exact event-overlap constraints in mx1)
    a = rng.standard_normal((m, r_eff)) * 0.05
    c_stat = a @ a.T
    assert np.linalg.matrix_rank(c_stat) == r_eff

    j_det = rng.standard_normal((m, p)) * 0.12
    prof = build_woodbury_profile(c_stat, j_det, mc_var_scale=0.5, diag_floor=1e-8)

    assert np.linalg.matrix_rank(prof.c_base) == m
    assert prof.woodbury_rel_err < 1e-12
    assert prof.cond_c_wood < 1e6

    # Verify closed-form nu_hat minimizes 0.5*(r - J nu)^T C_base^{-1} (r - J nu) + 0.5*||nu||^2
    c_base_inv = np.linalg.inv(prof.c_base)
    r = rng.standard_normal(m)
    nu_hat = prof.profile_nu(r)
    assert nu_hat.shape == (p,)

    # First-order optimality condition: -J^T C_base^{-1} (r - J nu_hat) + nu_hat == 0
    grad = -j_det.T @ (c_base_inv @ (r - j_det @ nu_hat)) + nu_hat
    assert np.linalg.norm(grad) < 1e-11

    # Profiled objective matches exact quadratic form at nu_hat
    direct_obj = float((r - j_det @ nu_hat) @ c_base_inv @ (r - j_det @ nu_hat) + nu_hat @ nu_hat)
    wood_obj = prof.profiled_chi2(r)
    assert abs(direct_obj - wood_obj) < 1e-11

    # Batched evaluation matches loop
    r_batch = rng.standard_normal((16, m))
    nu_batch = prof.profile_nu(r_batch)
    chi2_batch = prof.profiled_chi2(r_batch)
    for i in range(16):
        assert np.allclose(nu_batch[i], prof.profile_nu(r_batch[i]), rtol=1e-13, atol=1e-12)
        assert np.isclose(chi2_batch[i], prof.profiled_chi2(r_batch[i]), rtol=1e-13, atol=1e-12)

    summary = profile_summary(prof)
    assert summary["n_bins"] == m and summary["n_nuisance"] == p


def test_nonlinear_det_cov_and_t2_helpers():
    rng = np.random.default_rng(7)
    n, m, p = 256, 30, 6
    j_det = rng.standard_normal((m, p)) * 0.1
    nu = rng.standard_normal((n, p))
    quad_noise = 0.02 * (nu[:, :1] ** 2 - 1.0) * rng.standard_normal((1, m))
    det_res = nu @ j_det.T + quad_noise

    c_nl = estimate_nonlinear_det_cov(det_res, j_det, nu, mode="diag")
    assert c_nl.shape == (m, m)
    # Strictly diagonal (no cross-bin lever arms)
    assert np.allclose(c_nl - np.diag(np.diag(c_nl)), 0.0)
    assert np.all(np.diag(c_nl) >= 0.0)

    lo, hi = unclipped_signed_percentile_interval(np.linspace(-2.0, 4.0, 1001), alpha=0.10)
    assert abs(lo - (-1.7)) < 1e-6 and abs(hi - 3.7) < 1e-6

    assert classify_susceptibility(0.389) == "data-constrained"
    assert classify_susceptibility(0.492) == "partially-constrained"
    assert classify_susceptibility(0.634) == "prior-dominated"


def test_rms_in_linear_lora_hook_merge_algebraic_parity_fp64():
    """Standalone FP64 verification of the RMSInLinear LoRA hook-vs-merge fix."""
    torch.manual_seed(123)
    d_in, d_out, n_norm, rank = 24, 16, 16, 4
    w = torch.randn(d_out, d_in, dtype=torch.float64)
    b = torch.randn(d_out, dtype=torch.float64)
    a_mat = torch.randn(rank, d_in, dtype=torch.float64) * 0.1
    b_mat = torch.randn(d_out, rank, dtype=torch.float64) * 0.1
    scale = 2.0 / rank
    x = torch.randn(32, d_in, dtype=torch.float64) * 4.0 + 1.5

    def rms_norm_prefix(inp: torch.Tensor) -> torch.Tensor:
        xn = inp[..., :n_norm]
        return torch.cat((xn * torch.rsqrt(xn.pow(2).mean(-1, keepdim=True) + 1e-6), inp[..., n_norm:]), dim=-1)

    x_norm = rms_norm_prefix(x)
    y_merged = F.linear(x_norm, w + scale * (b_mat @ a_mat), b)
    y_buggy_hook = F.linear(x_norm, w, b) + ((x @ a_mat.T) @ b_mat.T) * scale
    y_fixed_hook = F.linear(x_norm, w, b) + ((x_norm @ a_mat.T) @ b_mat.T) * scale

    buggy_err = float((y_merged - y_buggy_hook).abs().max())
    fixed_err = float((y_merged - y_fixed_hook).abs().max())
    assert buggy_err > 1e-2, f"Expected large buggy error, got {buggy_err}"
    assert fixed_err < 1e-13, f"Expected machine-eps fixed error, got {fixed_err}"


def test_balanced_global_blocks_zero_idle_ranks():
    """Verify balanced multi-GPU block layout eliminates legacy rank-parity idle GPUs."""
    nrows = 968326
    chunk = 512
    nsub = 4
    watch = 8
    for world in (2, 4, 8):
        bal = fast_global_blocks.summarize_balance(
            n_rows=nrows,
            chunk=chunk,
            world=world,
            nsub=nsub,
            watch=watch,
            seed=0,
            pfrac=4,
            mode="balanced",
        )
        assert bal["total_block_imbalance"] <= 1
        for s, info in bal["per_subset"].items():
            assert info["idle_ranks"] == 0, f"world={world} subset={s} had idle ranks: {info}"
            assert info["block_imbalance"] <= 1, f"world={world} subset={s} imbalanced: {info}"
            assert info["probe_imbalance"] <= 1, f"world={world} subset={s} probe imbalanced: {info}"

        # Also verify legacy mode reproduces the idle-rank bug on watch / world=8
        leg = fast_global_blocks.summarize_balance(
            n_rows=nrows,
            chunk=chunk,
            world=world,
            nsub=nsub,
            watch=watch,
            seed=0,
            pfrac=4,
            mode="legacy_global",
        )
        assert any(info["idle_ranks"] > 0 for info in leg["per_subset"].values())


def test_woodbury_gn93_shape_projected_whitener_exact():
    """Verify woodbury_gn93.compute_woodbury_whitener matches exact projected Woodbury inverse."""
    torch.manual_seed(99)
    n_meas, bins_per_meas, n_nu = 4, 10, 5
    n_act = n_meas * bins_per_meas
    meas_act = torch.repeat_interleave(torch.arange(n_meas), bins_per_meas)

    a = torch.randn(n_act, n_act, dtype=torch.float64) * 0.05
    c_base = a @ a.T + 0.05 * torch.eye(n_act, dtype=torch.float64)
    j_det = torch.randn(n_act, n_nu, dtype=torch.float64) * 0.12

    wb = woodbury_gn93.compute_woodbury_whitener(c_base, j_det, meas_act)
    assert wb["rank_stat"] == n_act - n_meas
    assert wb["rank_prof"] == n_act - n_meas

    # L^T L == M_prof to machine precision
    ltl_err = float((wb["L"].T @ wb["L"] - wb["M_prof"]).norm() / wb["M_prof"].norm())
    assert ltl_err < 1e-13

    # Exact projected Woodbury identity: M_prof @ (P (C_base + J J^T) P) == P
    p_mat = torch.eye(n_act, dtype=torch.float64)
    for j in range(n_meas):
        e = (meas_act == j).double()
        e = e / e.norm()
        p_mat = p_mat - torch.outer(e, e)
    c_wood_proj = p_mat @ (c_base + j_det @ j_det.T) @ p_mat
    wood_err = float((wb["M_prof"] @ c_wood_proj - p_mat).norm() / p_mat.norm())
    assert wood_err < 1e-12

    # First-order optimality of nu_hat on random residual r
    r = torch.randn(n_act, dtype=torch.float64)
    nu_hat = wb["nu_map"] @ r
    w_s = wb["W_s"]
    grad_nu = -((w_s @ j_det).T @ (w_s @ (r - j_det @ nu_hat))) + nu_hat
    assert float(grad_nu.norm()) < 1e-12


def test_opaque_woodbury_split_total_and_lowrank_nonlin():
    """Verify opaque (C_stat, C_syst) split, single-matrix C_tot FA, and lowrank_diag C_nonlin."""
    rng = np.random.default_rng(20261129)
    m, r_eff, k_true = 48, 40, 6
    a = rng.standard_normal((m, r_eff)) * 0.04
    c_stat = a @ a.T
    j_true = rng.standard_normal((m, k_true)) * 0.25
    nl_noise = rng.standard_normal((m, 3)) * 0.05
    c_syst = j_true @ j_true.T + nl_noise @ nl_noise.T + np.diag(rng.uniform(1e-4, 5e-4, size=m))
    c_tot = c_stat + c_syst

    # 1. Opaque split (zero J_det) recovers top modes and exact Woodbury identity
    p_split = build_opaque_woodbury_from_split(c_stat, c_syst, var_frac=0.99)
    assert p_split.woodbury_rel_err < 1e-12
    assert p_split.j_det.shape[1] >= k_true
    assert p_split.cond_c_wood < 1e6

    # 2. Single-matrix opaque total FA (zero C_stat, zero J_det)
    p_tot = build_opaque_woodbury_from_total(c_tot)
    assert p_tot.woodbury_rel_err < 1e-12
    assert 1 <= p_tot.j_det.shape[1] < m
    assert p_tot.cond_c_wood < 1e6

    # 3. Low-rank + diagonal nonlinear residual covariance
    nu = rng.standard_normal((256, k_true))
    corr_nl = (nu[:, 0:1] ** 2 - 1.0) * rng.standard_normal((1, m)) * 0.05
    det_res = nu @ j_true.T + corr_nl
    c_nl_lr = estimate_nonlinear_det_cov(det_res, j_true, nu, mode="lowrank_diag", rank=3)
    assert c_nl_lr.shape == (m, m)
    assert np.allclose(c_nl_lr, c_nl_lr.T, atol=1e-14)
    ev = np.linalg.eigvalsh(c_nl_lr)
    assert ev.min() >= -1e-12

    # 4. Promoted woodbury_nonlin_lowrank4 builder packs J_aug = [J_det, J_nl] + rem_diag
    j_nl, rem_diag, var_cap = extract_lowrank_nonlin_factors(det_res, j_true, nu, rank=4)
    assert j_nl.shape == (m, 4)
    assert rem_diag.shape == (m,) and np.all(rem_diag >= 0.0)
    assert 0.5 < var_cap <= 1.0 + 1e-12

    prof_lr4 = build_woodbury_nonlin_lowrank_profile(c_stat, j_true, det_res, nu, nl_rank=4)
    assert prof_lr4.j_det.shape == (m, k_true + 4)
    assert prof_lr4.woodbury_rel_err < 1e-11
    # Exact covariance equivalence: C_wood == C_stat_reg + C_nonlin(lowrank_diag, rank=4) + J J^T
    c_nl_4 = estimate_nonlinear_det_cov(det_res, j_true, nu, mode="lowrank_diag", rank=4)
    prof_ref = build_woodbury_profile(c_stat, j_true, c_nonlin=c_nl_4)
    assert np.allclose(prof_lr4.c_wood, prof_ref.c_wood, rtol=1e-12, atol=1e-12)
    assert np.allclose(prof_lr4.w_wood, prof_ref.w_wood, rtol=1e-10, atol=1e-10)


def test_two_term_t1_bounds_zero_inprior_inflation_and_logfo_calibration():
    """Verify 2C_Quad_OOD_Suscep non-inflation below d0, smooth OOD activation, and LOGFO Clean-C."""
    # 1. Exact 1.00x non-inflation (Term 2 == 0.0) whenever d_ood <= d0
    s1 = np.array([1.2, 0.8, 1.5])
    chi = np.array([0.4, 0.6, 0.25])
    sc = np.array([4.0, 6.0, 3.0])
    d_inprior = np.array([0.50, 0.85, 0.0])
    band_in = compute_two_term_t1_band(s1, d_inprior, chi, sc, beta2=DEFAULT_T1_BETA2_1SIGMA, d0=DEFAULT_T1_D0, level=0.90)
    assert np.all(band_in.sigma_term2 == 0.0)
    assert np.all(band_in.term2_var_share == 0.0)
    assert np.all(~band_in.is_ood_active)
    assert np.allclose(band_in.sigma_total, s1, rtol=0.0, atol=1e-15)
    assert np.allclose(band_in.half_width, band_in.z_crit * s1, rtol=1e-14, atol=1e-14)

    # 2. Smooth monotonic OOD activation when d_ood > d0
    d_ood = np.array([1.10, 1.60, 2.20])
    band_out = compute_two_term_t1_band(s1, d_ood, chi, sc, beta2=DEFAULT_T1_BETA2_1SIGMA, d0=DEFAULT_T1_D0, level=0.90)
    assert np.all(band_out.is_ood_active)
    assert np.all(band_out.sigma_term2 > 0.0)
    assert np.all((band_out.term2_var_share > 0.0) & (band_out.term2_var_share < 1.0))
    expected_s2 = DEFAULT_T1_BETA2_1SIGMA * np.sqrt(d_ood - DEFAULT_T1_D0) * np.sqrt(chi) * sc
    assert np.allclose(band_out.sigma_term2, expected_s2, rtol=1e-14, atol=1e-14)
    assert np.allclose(band_out.sigma_total, np.hypot(s1, expected_s2), rtol=1e-14, atol=1e-14)

    # 3. Strictly Leave-One-Family-Out calibration + Clean-C GiBUUh auto-exclusion
    rng = np.random.default_rng(20261129)
    true_beta2 = 0.85
    fams = ["GENIE", "CRPA", "HF", "NEUT", "NuWro", "NoRes", "GiBUU"]
    world_names, fam_list, errs, s1_all, d_all, chi_all, sc_all = [], [], [], [], [], [], []
    for f in fams:
        wname = "GiBUUh" if f == "GiBUU" else f"{f}_w"
        d_w = 0.75 if f == "GENIE" else (1.05 + 0.15 * fams.index(f))
        for _ in range(12):
            sig1 = 0.8
            c_g = 0.5
            s_g = 5.0
            if wname == "GiBUUh":
                # Deliberate huge C-masked error spike that MUST be excluded from Clean-C calibration
                e_val = 250.0
            else:
                sig2 = true_beta2 * np.sqrt(max(d_w - DEFAULT_T1_D0, 0.0)) * np.sqrt(c_g) * s_g
                e_val = abs(rng.normal(0.0, np.hypot(sig1, sig2)))
            world_names.append(wname)
            fam_list.append(f)
            errs.append(e_val)
            s1_all.append(sig1)
            d_all.append(d_w)
            chi_all.append(c_g)
            sc_all.append(s_g)

    cal = calibrate_term2_logfo(
        np.array(errs),
        np.array(s1_all),
        np.array(d_all),
        np.array(chi_all),
        np.array(sc_all),
        fam_list,
        world_names=world_names,
        d0=DEFAULT_T1_D0,
        level=0.90,
    )
    assert cal.n_excluded_cells == 12
    assert "GiBUU" not in cal.per_family_beta2
    assert len(cal.per_family_beta2) == 6
    # Clean-C calibration must not be poisoned by GiBUUh's 250.0 outlier
    assert 0.3 < cal.median_beta2 < 2.0
    assert cal.loo_coverage >= 0.78


def test_t1xt2_excess_ood_debiasing_pure_term1_and_signed_boot_convolution():
    """Verify T1 x T2 excess-chi2 debiasing, Law-of-Total-Variance de-duplication, and SignedBoot."""
    # 1. Excess-chi2 debiasing eliminates noisy In-Prior false alarms while preserving OOD detection
    c_noise, c_std = estimate_c_noise_from_boot(np.array([0.58, 0.62, 0.65, 0.60, 0.64]))
    assert abs(c_noise - 0.618) < 1e-12 and c_std > 0.0
    q_exc_inprior = float(compute_excess_ood_stat(1.15, c_noise))
    assert q_exc_inprior < DEFAULT_T1_D0
    q_exc_ood = float(compute_excess_ood_stat(3.51, c_noise))
    assert q_exc_ood > 2.5

    # Analytic 1-ms trace sanity on identity operator
    c_ana = estimate_c_noise_analytic(np.eye(4), np.eye(4), 0.6 * np.eye(4), dof=4.0)
    assert abs(c_ana - 0.6) < 1e-14

    # 2. Pure null-space Term 1 exactly satisfies Sigma_bayes == Sigma_pure + Sigma_data_T2
    rng = np.random.default_rng(20261129)
    d_p, m_vis, n_g = 12, 20, 4
    j_vis = rng.standard_normal((m_vis, d_p)) * 0.4
    g_jac = rng.standard_normal((n_g, d_p)) * 0.5
    c_wood = np.eye(m_vis) * 0.25
    m_wood = np.linalg.inv(c_wood)
    a_p = rng.standard_normal((d_p, d_p)) * 0.3
    sigma_prior = a_p @ a_p.T + 0.1 * np.eye(d_p)
    p_prior = np.linalg.inv(sigma_prior)
    sigma_bayes = np.linalg.inv(j_vis.T @ m_wood @ j_vis + p_prior)
    k_est = sigma_bayes @ j_vis.T @ m_wood
    sig_pure = compute_pure_nullspace_term1_sigma(g_jac, k_est, j_vis, sigma_prior)
    cov_data_t2 = g_jac @ (k_est @ c_wood @ k_est.T) @ g_jac.T
    cov_bayes_g = g_jac @ sigma_bayes @ g_jac.T
    assert np.allclose(sig_pure ** 2 + np.diag(cov_data_t2), np.diag(cov_bayes_g), rtol=1e-12, atol=1e-12)

    # 3. Signed-bootstrap convolution matches unclipped percentile at sigma=0 and Gaussian at normal draws
    boot_sym = np.linspace(-2.0, 2.0, 2001)
    lo0, hi0 = convolve_signed_boot_with_gaussian(boot_sym, 0.0, level=0.90, center=10.0)
    assert abs(lo0 - 8.2) < 1e-6 and abs(hi0 - 11.8) < 1e-6

    boot_gauss = rng.normal(0.0, 1.0, size=4000)
    boot_gauss = (boot_gauss - boot_gauss.mean()) / boot_gauss.std(ddof=1)
    iv_sb = compute_t1xt2_unified_interval(
        center=20.0,
        sigma_t1_inprior=0.8,
        q_raw=1.15,
        c_noise=c_noise,
        susceptibility_chi=0.5,
        scale_s=5.0,
        boot_draws=boot_gauss,
        beta2=DEFAULT_T1XT2_BETA2_EXPLICIT_LR4,
        level=0.90,
        mode="signed_boot",
    )
    iv_q = compute_t1xt2_unified_interval(
        center=20.0,
        sigma_t1_inprior=0.8,
        q_raw=1.15,
        c_noise=c_noise,
        susceptibility_chi=0.5,
        scale_s=5.0,
        sigma_t2=1.0,
        beta2=DEFAULT_T1XT2_BETA2_EXPLICIT_LR4,
        level=0.90,
        mode="quad",
    )
    # In-Prior noisy draw: q_excess <= 0.85 => exact 0.0 Term 2 share!
    assert not iv_sb.is_ood_active and iv_sb.sigma_t1_ood == 0.0 and iv_sb.var_share_t1_ood == 0.0
    assert abs((iv_sb.var_share_t2 + iv_sb.var_share_t1_inprior + iv_sb.var_share_t1_ood) - 1.0) < 1e-12
    assert abs(iv_sb.half_width - iv_q.half_width) < 0.08

    # OOD noisy draw (opaque split slope): Term 2 activates cleanly and dominates budget
    iv_ood = compute_t1xt2_unified_interval(
        center=16.5,
        sigma_t1_inprior=0.7,
        q_raw=5.65,
        c_noise=0.78,
        susceptibility_chi=0.64,
        scale_s=6.0,
        boot_draws=boot_gauss,
        beta2=DEFAULT_T1XT2_BETA2_OPAQUE_SPLIT,
        level=0.90,
        mode="auto",
    )
    assert iv_ood.is_ood_active and iv_ood.mode == "signed_boot"
    assert iv_ood.sigma_t1_ood > 3.5 and iv_ood.var_share_t1_ood > 0.85
    assert iv_ood.lo < 16.5 < iv_ood.hi


def test_v25_pure_shape_exposure_csyst_invariance_and_noisy_null_blocks():
    """Verify V2.5 pure-shape W_phys is invariant to 100x C_stat AND 0.25x C_syst + noisy null blocks."""
    rng = np.random.default_rng(20261130)
    n_meas, bins_per_meas = 8, 8
    m = n_meas * bins_per_meas
    meas_act = np.repeat(np.arange(n_meas), bins_per_meas)
    h0 = np.full(m, 1.0 / bins_per_meas, dtype=np.float64)
    c_stat_1x = np.diag(h0 * (1.0 - h0) / 10000.0)
    c_stat_100x = c_stat_1x / 100.0
    j_sys = rng.standard_normal((m, 4)) * 0.005
    c_syst_1x = j_sys @ j_sys.T + np.diag(np.full(m, 1e-6))
    c_syst_025x = 0.0625 * c_syst_1x

    blks_1x = build_physical_reference_blocks(c_stat_1x, c_syst_1x, meas_act, h0, n_ref_phys=10000.0)
    blks_100x_025s = build_physical_reference_blocks(c_stat_100x, c_syst_025x, meas_act, h0, n_ref_phys=10000.0)

    # Inject a localized single-block (k=1) physical discrepancy in measurement 0 ONLY
    r_phys = np.zeros(m, dtype=np.float64)
    r_phys[:bins_per_meas] = np.linspace(-0.04, 0.04, bins_per_meas)

    ql_1x, e2_1x = eval_block_ood_stats(r_phys, blks_1x, use_pure_shape=True)
    ql_100x, e2_100x = eval_block_ood_stats(r_phys, blks_100x_025s, use_pure_shape=True)

    # 1. Pure-shape e2_phys_m is 100% invariant to BOTH 100x exposure AND 0.25x C_syst scaling!
    assert np.allclose(e2_1x, e2_100x, rtol=1e-13, atol=1e-14)
    assert np.allclose(ql_100x[0] / ql_1x[0], 100.0, rtol=1e-12)

    # 2. REALISTIC NOISY +8 null-block dilution invariance (NOT zero-padded!)
    boot_qg = rng.uniform(0.6, 1.1, size=256)
    boot_ql = rng.uniform(0.5, 1.3, size=(256, n_meas))
    boot_e2 = rng.uniform(0.05, 0.25, size=(256, n_meas))

    res_base = evaluate_v25_ood_gate(
        q_global=0.85,  # global does NOT trip; localized MUST trip!
        q_blocks=ql_1x,
        e2_phys_blocks=e2_1x,
        boot_q_global=boot_qg,
        boot_q_blocks=boot_ql,
        boot_e2_phys_blocks=boot_e2,
        top_k=4,
        single_block_weight=0.5,
        delta0=DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4,
    )
    assert res_base.is_stat_ood and res_base.gate_localized and not res_base.gate_global
    assert res_base.is_phys_ood and res_base.delta_eff > 0.0

    # Append 8 NOISY null blocks with realistic positive bootstrap AND observed noise!
    ql_pad = np.concatenate([ql_1x, rng.uniform(0.6, 1.0, size=8)])
    e2_pad = np.concatenate([e2_1x, rng.uniform(0.05, 0.25, size=8)])
    boot_ql_pad = np.hstack([boot_ql, rng.uniform(0.5, 1.3, size=(256, 8))])
    boot_e2_pad = np.hstack([boot_e2, rng.uniform(0.05, 0.25, size=(256, 8))])
    res_pad = evaluate_v25_ood_gate(
        q_global=0.50,
        q_blocks=ql_pad,
        e2_phys_blocks=e2_pad,
        boot_q_global=boot_qg,
        boot_q_blocks=boot_ql_pad,
        boot_e2_phys_blocks=boot_e2_pad,
        top_k=4,
        single_block_weight=0.5,
        delta0=DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4,
    )
    assert res_pad.is_stat_ood and res_pad.gate_localized
    # Per-block debiasing + single-block hybrid keeps k=1 anomaly 100% invariant to noisy null blocks!
    assert abs(res_pad.d_phys_top_k - res_base.d_phys_top_k) < 1e-13
    assert abs(res_pad.delta_eff - res_base.delta_eff) < 1e-13

    # Legacy evaluate_v2_ood_gate wrapper remains functional
    res_v2 = evaluate_v2_ood_gate(
        q_global=2.5,
        q_blocks=ql_1x,
        e2_phys_blocks=e2_1x,
        boot_q_global=boot_qg,
        boot_q_blocks=boot_ql,
        boot_e2_phys_blocks=boot_e2,
        delta0=DEFAULT_T1XT2_V2_DELTA0,
    )
    assert res_v2.is_stat_ood and res_v2.is_phys_ood


def test_v25_gauss_markov_term1_lw_floor_blended_scale_and_default_beta2_branches():
    """Verify V2.5 Gauss-Markov excess-risk identity, LW+floor Term-1, blended scale, and beta2=None branches."""
    rng = np.random.default_rng(20261130)
    d_p, m_vis, n_g = 10, 18, 5
    j_vis = rng.standard_normal((m_vis, d_p)) * 0.4
    g_jac = rng.standard_normal((n_g, d_p)) * 0.5
    c_wood = np.eye(m_vis) * 0.25
    m_wood = np.linalg.inv(c_wood)
    a_p = rng.standard_normal((d_p, d_p)) * 0.3
    sigma_prior = a_p @ a_p.T + 0.1 * np.eye(d_p)
    p_prior = np.linalg.inv(sigma_prior)
    sigma_bayes = np.linalg.inv(j_vis.T @ m_wood @ j_vis + p_prior)
    k_bayes = sigma_bayes @ j_vis.T @ m_wood
    # Mismatched isotropic ridge estimator K_200 (like V2.5 primary K_200!)
    k_ridge = np.linalg.inv(j_vis.T @ m_wood @ j_vis + 2.0 * np.eye(d_p)) @ j_vis.T @ m_wood

    rel_err, min_eig_gm, tr_ratio = verify_gauss_markov_excess_risk(
        g_jac, k_ridge, k_bayes, j_vis, sigma_prior, c_wood
    )
    assert rel_err < 1e-12
    assert min_eig_gm >= -1e-12
    assert tr_ratio > 0.0

    # Exact Bayes identity for matching K_bayes + C_bank PSD additivity
    c_bank = 0.08 * np.eye(m_vis)
    cov_t1_pure = compute_exact_term1_cov(g_jac, k_bayes, j_vis, sigma_prior)
    cov_t1_bank = compute_exact_term1_cov(g_jac, k_bayes, j_vis, sigma_prior, c_bank=c_bank)
    cov_t2 = g_jac @ (k_bayes @ c_wood @ k_bayes.T) @ g_jac.T
    cov_bayes = g_jac @ sigma_bayes @ g_jac.T
    assert np.allclose(cov_t1_pure + cov_t2, cov_bayes, rtol=1e-12, atol=1e-12)
    assert np.linalg.eigvalsh(cov_t1_bank - cov_t1_pure).min() >= -1e-13

    # V2.5 Term-1 LW shrinkage (eta1=0.25) preserves exact marginals when tau0=0 and lifts stiff contrasts when tau0=0.25
    stiff_pair = np.array([[1.0, 0.96], [0.96, 1.0]], dtype=np.float64)
    zero_bank = np.zeros((2, 2), dtype=np.float64)
    chi2 = np.array([0.6, 0.5])
    sc2 = compute_loo_blended_scale(np.array([2.0, 3.0]), np.array([4.0, 5.0]), prior_weight=0.5)
    assert np.allclose(sc2, np.sqrt(0.5 * np.array([4.0, 9.0]) + 0.5 * np.array([16.0, 25.0])))
    cov_lw_only = compute_v25_term1_cov(stiff_pair, zero_bank, chi2, sc2, eta1=0.25, tau0=0.0)
    assert np.allclose(np.diag(cov_lw_only), np.diag(stiff_pair), rtol=1e-14)
    assert np.linalg.eigvalsh(cov_lw_only).min() > np.linalg.eigvalsh(stiff_pair).min() * 5.0
    cov_v25_full = compute_v25_term1_cov(stiff_pair, zero_bank, chi2, sc2, eta1=0.25, tau0=0.25)
    assert np.linalg.eigvalsh(cov_v25_full).min() > np.linalg.eigvalsh(cov_lw_only).min()

    # Joint PSD total covariance preserves exact diagonal and handles tiny numerical indefiniteness in R_{G|F}
    d_c1 = np.sqrt(np.diag(cov_t1_pure))
    r_gf = cov_t1_pure / np.outer(d_c1, d_c1)
    r_gf[0, 1] = r_gf[1, 0] = 0.9999
    sig_ood = np.array([1.2, 0.8, 0.5, 1.5, 0.9])
    cov_tot = compute_t1xt2_joint_covariance(cov_t2, cov_t1_bank, sig_ood, r_gf, ood_corr_shrink=0.65)
    assert np.allclose(cov_tot, cov_tot.T, atol=1e-14)
    assert np.linalg.eigvalsh(cov_tot).min() > 0.0
    expected_diag = np.diag(cov_t2) + np.diag(cov_t1_bank) + sig_ood ** 2
    assert np.allclose(np.diag(cov_tot), expected_diag, rtol=1e-12, atol=1e-12)

    # Dual LOGFO calibration + min_delta_cal marginal-threshold filter
    fams = ["F1"] * 20 + ["F2"] * 20 + ["F3"] * 20 + ["F4"] * 20
    de_arr = np.full(80, 1.5)
    de_arr[0] = 0.05  # tiny marginal crossing that min_delta_cal=0.40 must exclude!
    s1_arr = np.full(80, 0.5)
    chi_arr = np.full(80, 0.5)
    sc_arr = np.full(80, 3.0)
    err_arr = np.abs(rng.normal(0.0, np.hypot(0.5, 1.2 * 1.5 * np.sqrt(0.5) * 3.0), size=80))
    err_arr[0] = 50.0  # huge noise spike on tiny delta=0.05 -> must be ignored by min_delta_cal=0.40!
    cal_rms_90 = calibrate_term2_logfo(
        err_arr, s1_arr, de_arr, chi_arr, sc_arr, fams,
        delta_eff=de_arr, min_delta_cal=0.40, method="rms_excess", level=0.90,
    )
    cal_rms_68 = calibrate_term2_logfo(
        err_arr, s1_arr, de_arr, chi_arr, sc_arr, fams,
        delta_eff=de_arr, min_delta_cal=0.40, method="rms_excess", level=0.6827,
    )
    assert abs(cal_rms_90.median_beta2 - cal_rms_68.median_beta2) < 1e-14
    assert 0.5 < cal_rms_90.median_beta2 < 2.5
    cal_conf_90 = calibrate_term2_logfo(
        err_arr, s1_arr, de_arr, chi_arr, sc_arr, fams,
        delta_eff=de_arr, min_delta_cal=0.40, method="conformal_quantile", level=0.90,
    )
    assert cal_rms_90.method == "rms_excess" and cal_conf_90.method == "conformal_quantile"

    # EXPLICIT regression test for beta2=None on BOTH legacy V1 (0.681) and V2.5 (0.3991) branches!
    iv_leg_default = compute_t1xt2_unified_interval(
        center=20.0,
        sigma_t1_inprior=0.7,
        q_raw=3.5,
        c_noise=0.65,
        susceptibility_chi=0.5,
        scale_s=4.0,
        sigma_t2=0.9,
        delta_eff=None,
        beta2=None,
        mode="quad",
    )
    expected_leg_s2 = DEFAULT_T1XT2_BETA2_EXPLICIT_LR4 * np.sqrt(3.5 - 0.65 - DEFAULT_T1_D0) * np.sqrt(0.5) * 4.0
    assert abs(iv_leg_default.sigma_t1_ood - expected_leg_s2) < 1e-12

    iv_v25_default = compute_t1xt2_unified_interval(
        center=20.0,
        sigma_t1_inprior=0.7,
        q_raw=2.1,
        c_noise=0.7,
        susceptibility_chi=0.5,
        scale_s=4.0,
        sigma_t2=0.9,
        delta_eff=1.8,
        beta2=None,
        mode="quad",
    )
    expected_v25_s2 = DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4 * 1.8 * np.sqrt(0.5) * 4.0
    assert abs(iv_v25_default.sigma_t1_ood - expected_v25_s2) < 1e-12
    assert DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4 < DEFAULT_T1XT2_V25_BETA2_OPAQUE_SPLIT
    assert DEFAULT_T1XT2_V2_BETA2_OPAQUE_SPLIT < DEFAULT_T1XT2_V2_BETA2_EXPLICIT_LR4

    micro_boot = np.linspace(-1e-5, 1e-5, 101)
    lo_m, hi_m = convolve_signed_boot_with_gaussian(micro_boot, 1e-5, level=0.90, center=0.0, tol=1e-10)
    assert lo_m < -1.5e-5 and hi_m > 1.5e-5 and abs(lo_m + hi_m) < 1e-14


def test_woodbury_shape_projection_sign_convention_mc_scale_and_lora_version_stamp():
    """Verify Tier-3 fixes: shape-projected Woodbury/opaque_split/opaque_total, profile_nu signs, ESS scale, LoRA stamp."""
    rng = np.random.default_rng(42)
    n_meas, b_m = 4, 8
    m = n_meas * b_m
    p_mat = np.eye(m, dtype=np.float64)
    for j in range(n_meas):
        e = np.zeros(m, dtype=np.float64)
        e[j * b_m : (j + 1) * b_m] = 1.0 / np.sqrt(b_m)
        p_mat -= np.outer(e, e)

    c_stat = np.diag(rng.uniform(1e-4, 5e-4, size=m))
    j_shape = p_mat @ (rng.standard_normal((m, 3)) * 0.05)
    # Huge normalization mode in null-space of P (must be annihilated by shape_projector=P!)
    norm_vec = np.zeros(m, dtype=np.float64)
    norm_vec[:b_m] = 10.0
    c_syst = np.outer(norm_vec, norm_vec) + j_shape @ j_shape.T + np.diag(np.full(m, 1e-6))

    prof_proj = build_opaque_woodbury_from_split(c_stat, c_syst, var_frac=0.99, shape_projector=p_mat)
    assert prof_proj.shape_projector is not None
    assert prof_proj.woodbury_rel_err < 1e-12
    assert np.linalg.norm(prof_proj.j_det.T @ norm_vec) < 1e-10

    # Active-subspace projected opaque_total_fa also annihilates normalization mode!
    prof_tot_proj = build_opaque_woodbury_from_total(c_stat + c_syst, shape_projector=p_mat)
    assert prof_tot_proj.shape_projector is not None
    assert prof_tot_proj.woodbury_rel_err < 1e-11
    assert np.linalg.norm(prof_tot_proj.j_det.T @ norm_vec) < 1e-10

    # Sign conventions in profile_nu: data_minus_model(r) == model_minus_data(-r)
    r = rng.standard_normal(m)
    nu_dm = prof_proj.profile_nu(r, residual_convention="data_minus_model")
    nu_md = prof_proj.profile_nu(-r, residual_convention="model_minus_data")
    assert np.allclose(nu_dm, nu_md, rtol=1e-14, atol=1e-14)
    assert profile_summary(prof_proj)["shape_projected"] is True

    # Dynamic ESS-based mc_var_scale_from_bank
    c_bank = 3.07 * c_stat
    scale = mc_var_scale_from_bank(c_bank, c_stat, shape_projector=p_mat)
    assert abs(scale - 3.07) < 1e-12

    # LoRA RMS_FIX checkpoint metadata stamp & compatibility guard
    meta_v1 = stamp_lora_metadata({"step": 12}, rms_fix=True)
    assert meta_v1["lora_rms_fix_version"] == LORA_RMS_FIX_VERSION and meta_v1["lora_rms_fix_enabled"] is True
    assert check_lora_rms_fix_compatibility(meta_v1, rms_fix=True, strict=True) is True
    with pytest.raises(RuntimeError, match="version mismatch"):
        check_lora_rms_fix_compatibility(meta_v1, rms_fix=False, strict=True)
    with pytest.warns(RuntimeWarning, match="unstamped legacy"):
        assert check_lora_rms_fix_compatibility({"step": 12}, rms_fix=True, strict=False) is False


def test_soft_theory_r10_full_solver_defaults_profile_and_sync():
    """Verify R10_full soft-theory defaults are registered in uq_solver_defaults.json and pass check_uq_defaults."""
    from nutmeg.uq import two_tier_t2

    solver_prof = load_solver_defaults()
    s = solver_prof["settings"]
    assert s["adaptation_theory_recipe"] == "R10_full"
    assert abs(float(s["adaptation_theory_lam_scale"]) - 0.50) < 1e-12
    assert s["adaptation_theory_flux_mode"] == "broadband"
    assert abs(float(s["adaptation_theory_e_lo_gev"]) - 0.15) < 1e-12
    assert abs(float(s["adaptation_theory_e_hi_gev"]) - 6.0) < 1e-12
    assert abs(float(s["adaptation_theory_max_dof_scale"]) - 1.0) < 1e-12
    assert s["adaptation_theory_pool_events"] == 8192
    assert "nu14_Ar40" in s["adaptation_theory_channels"] and "nu12_Ar40" in s["adaptation_theory_channels"]
    assert solver_prof["env_map"]["adaptation_theory_recipe"] == "SC_UQ_THEORY_RECIPE"
    assert "soft_theory_adaptation_r10_full" in solver_prof["qualification"]
    assert "soft_theory_adaptation_opt_out" in solver_prof["legacy_compatibility"]

    # Ensure two_tier_t2.UQ_SOLVER_FAST_V1 stays 100% synchronized with uq_solver_defaults.json
    check_uq_defaults.check(two_tier_t2.UQ_SOLVER_FAST_V1, solver_prof)


