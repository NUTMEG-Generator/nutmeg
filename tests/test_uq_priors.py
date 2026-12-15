"""Unit tests for Fisher-geometry inverse-density and local data-weighted T1 priors."""
from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from nutmeg.uq import priors


def _make_synthetic_bank(seed: int = 42, n_models: int = 7, k_dim: int = 24) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.35, size=(n_models, k_dim))


def test_ske_exact_200_clone_invariance():
    """Duplicating a generator 200x must leave SKE measure, auto ell, mu, and Sigma invariant."""
    A = _make_synthetic_bank(seed=7, n_models=6, k_dim=20)
    pr_base = priors.build_structured_prior_cov(
        A, n_z=8, weighting="simplex_kernel_energy", length_scale="auto",
    )
    A_200 = np.vstack([A, np.repeat(A[:1], 200, axis=0)])
    pr_200 = priors.build_structured_prior_cov(
        A_200, n_z=8, weighting="simplex_kernel_energy", length_scale="auto",
    )

    # Cluster weight of generator 0 + its 200 clones must match base weight of generator 0
    w_base = pr_base.geom_weights.weights
    w_200 = pr_200.geom_weights.weights
    w0_cluster = float(w_200[0] + np.sum(w_200[6:]))
    assert abs(w0_cluster - float(w_base[0])) < 1e-8
    assert np.allclose(w_200[1:6], w_base[1:6], atol=1e-8)
    # Exact symmetry among exact clones
    assert np.allclose(w_200[6:], w_200[0], atol=1e-12)
    # Auto length scale, mean, and full Sigma_prior must be invariant!
    assert abs(pr_200.geom_weights.length_scale - pr_base.geom_weights.length_scale) < 1e-7
    assert np.allclose(pr_200.mu, pr_base.mu, atol=1e-7)
    assert np.allclose(pr_200.sigma_prior, pr_base.sigma_prior, atol=1e-7)


def test_ske_does_not_crush_nearby_distinct_tune_unlike_sk():
    """200 clones at alpha_0 must NOT crush a distinct nearby tune at 0.8*ell."""
    ell = 1.0
    # 5 well-separated models + 1 distinct nearby tune at distance 0.8 from model 0
    A = np.zeros((6, 6), dtype=np.float64)
    for i in range(5):
        A[i, i] = 3.0
    A[5] = A[0].copy()
    A[5, 5] = 0.8  # distinct nearby tune next to model 0!

    A_clones = np.vstack([A, np.repeat(A[:1], 200, axis=0)])
    gw_sk_base = priors.compute_fisher_geometry_weights(A, method="sanderson_knutti", length_scale=ell)
    gw_sk_200 = priors.compute_fisher_geometry_weights(A_clones, method="sanderson_knutti", length_scale=ell)
    gw_ske_base = priors.compute_fisher_geometry_weights(A, method="simplex_kernel_energy", length_scale=ell)
    gw_ske_200 = priors.compute_fisher_geometry_weights(A_clones, method="simplex_kernel_energy", length_scale=ell)

    # Raw SK crushes the nearby distinct tune (index 5) by > 20x!
    assert gw_sk_200.weights[5] < 0.05 * gw_sk_base.weights[5]
    # Exact SKE keeps the nearby distinct tune completely unharmed!
    assert abs(gw_ske_200.weights[5] - gw_ske_base.weights[5]) < 1e-7


def test_fisher_geometry_label_independence_for_radically_different_tunes():
    """Two physically distant GENIE tunes get independent weight under SKE regardless of label."""
    A = np.eye(5, dtype=np.float64) * 2.0  # 5 equidistant radically different models
    fams_split = ["GENIE_A", "GENIE_B", "NEUT", "CRPA", "HF"]
    fams_lumped = ["GENIE", "GENIE", "NEUT", "CRPA", "HF"]

    gw_fam_lumped = priors.compute_fisher_geometry_weights(A, method="family_balanced", families=fams_lumped)
    gw_ske_lumped = priors.compute_fisher_geometry_weights(A, method="simplex_kernel_energy", families=fams_lumped)
    gw_ske_split = priors.compute_fisher_geometry_weights(A, method="simplex_kernel_energy", families=fams_split)

    # String-label family_balanced halves each GENIE tune (0.125 vs 0.25)
    assert np.isclose(gw_fam_lumped.weights[0], 0.125)
    assert np.isclose(gw_fam_lumped.weights[2], 0.250)
    # Fisher-geometry SKE gives all 5 equidistant models equal 0.20 weight regardless of labels!
    assert np.allclose(gw_ske_lumped.weights, 0.20, atol=1e-7)
    assert np.allclose(gw_ske_lumped.weights, gw_ske_split.weights, atol=1e-12)


def test_radial_huber_bounds_adversarial_outlier_covariance():
    """A 10x adversarial outlier blows up unweighted cov >10x, whereas Huber bounds it cleanly."""
    A = _make_synthetic_bank(seed=11, n_models=8, k_dim=16)
    A_bad = np.vstack([A, np.full((1, 16), 2.5)])  # ~10x normal radius

    pr_clean = priors.build_structured_prior_cov(A, n_z=16, weighting="simplex_kernel_energy", huber_c=2.0)
    pr_raw_bad = priors.build_structured_prior_cov(A_bad, n_z=16, weighting="simplex_kernel_energy", huber_c=None)
    pr_hub_bad = priors.build_structured_prior_cov(A_bad, n_z=16, weighting="simplex_kernel_energy", huber_c=2.0)

    tr_clean = float(np.trace(pr_clean.c_emp))
    tr_raw = float(np.trace(pr_raw_bad.c_emp))
    tr_hub = float(np.trace(pr_hub_bad.c_emp))

    assert tr_raw > 8.0 * tr_clean
    assert tr_hub < 2.2 * tr_clean
    assert pr_hub_bad.geom_weights.huber_factors[-1] < 0.10


def test_multichannel_shared_zmap_distances_and_masks():
    """Multi-channel (projectile, target) Fisher distances support masks & exact 200-clone invariance."""
    rng = np.random.default_rng(19)
    n = 7
    ch_ar = rng.normal(0.0, 0.4, size=(n, 16))
    ch_c = rng.normal(0.0, 0.4, size=(n, 24))
    ch_bar = rng.normal(0.0, 0.4, size=(n, 12))

    # Channel mask: world 6 (e.g. C-masked GiBUU) masked out in ch_bar
    mask_bar = np.array([True, True, True, True, True, True, False])
    d_mat, cw = priors.compute_multichannel_fisher_distances(
        {"numu_Ar40": ch_ar, "numu_C12": ch_c, "antinumu_Ar40": ch_bar},
        channel_masks={"antinumu_Ar40": mask_bar},
    )
    assert d_mat.shape == (n, n)
    assert np.allclose(d_mat, d_mat.T, atol=1e-14)
    assert np.all(np.diag(d_mat) == 0.0)
    assert cw is not None and np.allclose(cw, [1.0 / 3.0] * 3)

    # 200-clone invariance across multi-channel dict
    gw_base = priors.compute_fisher_geometry_weights({"numu_Ar40": ch_ar, "numu_C12": ch_c})
    gw_200 = priors.compute_fisher_geometry_weights({
        "numu_Ar40": np.vstack([ch_ar, np.repeat(ch_ar[:1], 200, axis=0)]),
        "numu_C12": np.vstack([ch_c, np.repeat(ch_c[:1], 200, axis=0)]),
    })
    assert abs((gw_200.weights[0] + gw_200.weights[n:].sum()) - gw_base.weights[0]) < 1e-8
    assert np.allclose(gw_200.weights[1:n], gw_base.weights[1:n], atol=1e-8)


def test_arbitrary_dimensions_and_z_only_prior():
    """Supports z'-only (n_ck=0) and arbitrary (n_z, n_ck) without dial Jacobian."""
    A_z = _make_synthetic_bank(seed=3, n_models=6, k_dim=24)
    pr_z = priors.build_structured_prior_cov(A_z, n_z=24, dial_to_alpha_z=None)
    assert pr_z.n_z == 24 and pr_z.n_ck == 0
    assert pr_z.sigma_prior.shape == (24, 24)
    assert np.linalg.eigvalsh(pr_z.sigma_prior).min() > 0.0
    assert pr_z.w_dial == 0.0 and np.isclose(pr_z.w_emp + pr_z.w_iso, 1.0)

    A_big = _make_synthetic_bank(seed=5, n_models=8, k_dim=96)
    dial_j = np.random.default_rng(5).normal(0.0, 0.1, size=(32, 40))
    pr_big = priors.build_structured_prior_cov(A_big, n_z=32, dial_to_alpha_z=dial_j)
    assert pr_big.n_z == 32 and pr_big.n_ck == 64
    assert pr_big.sigma_prior.shape == (96, 96)
    assert np.linalg.eigvalsh(pr_big.sigma_prior).min() > 0.0


def test_bma_woodbury_exact_parity_terrible_rejection_and_ess_floor():
    """Woodbury BMA matches dense S_marg^-1 to 1e-11, rejects terrible models, & keeps ESS >= floor."""
    rng = np.random.default_rng(101)
    n, k_dim, m_dim = 6, 12, 30
    A_good = rng.normal(0.0, 0.3, size=(n, k_dim))
    # Add 1 terrible generator far away
    a_bad = np.full((1, k_dim), 4.0)
    A = np.vstack([A_good, a_bad])

    J = rng.normal(0.0, 0.25, size=(m_dim, k_dim))
    L_c = rng.normal(0.0, 0.08, size=(m_dim, m_dim))
    C_wood = L_c @ L_c.T + 0.05 * np.eye(m_dim)
    M_wood = sla.inv(C_wood)
    K_200 = sla.solve(J.T @ M_wood @ J + 20.0 * np.eye(k_dim), J.T @ M_wood, assume_a="pos")

    # Data generated near good model 0
    df_obs = J @ A_good[0] + rng.normal(0.0, 0.05, size=m_dim)
    pr = priors.build_structured_prior_cov(A, n_z=4, dial_to_alpha_z=None, huber_c=None)

    loc_exact = priors.compute_local_data_weighted_t1_cov(
        A, pr, K_200, J, delta_f_obs=df_obs, m_wood=M_wood,
        mode="bma_mog_k200", min_ess=3.0, auto_ood_temper=False, robust_local_cap=False,
    )
    # Verify exact algebraic Woodbury marginal likelihood against brute-force dense inversion
    w_loc_sum = pr.w_dial + pr.w_iso
    sigma_loc = (pr.w_dial * pr.c_dial_blk + pr.w_iso * pr.d_iso) / w_loc_sum + 1e-6 * np.eye(k_dim)
    S_marg = J @ sigma_loc @ J.T + C_wood
    S_inv = sla.inv(S_marg)
    res = df_obs[None, :] - (A @ J.T)
    q_dense = np.einsum("ij,jk,ik->i", res, S_inv, res)
    assert np.allclose(loc_exact.component_misfit, q_dense, rtol=1e-10, atol=1e-10)

    # With default robust_local_cap=True, terrible generator (last index) is crushed cleanly!
    loc = priors.compute_local_data_weighted_t1_cov(
        A, pr, K_200, J, delta_f_obs=df_obs, m_wood=M_wood,
        mode="bma_mog_k200", min_ess=3.0, auto_ood_temper=False, robust_local_cap=True,
    )
    assert loc.posterior_weights[-1] < 1e-4
    # ESS floor prevents collapse even at 100x exposure!
    loc_100x = priors.compute_local_data_weighted_t1_cov(
        A, pr, K_200, J, delta_f_obs=df_obs, m_wood=100.0 * M_wood,
        mode="bma_mog_k200", min_ess=3.0, auto_ood_temper=False,
    )
    assert loc_100x.n_eff_post >= 2.99
    assert loc_100x.posterior_weights[-1] < 1e-4
    assert np.linalg.eigvalsh(loc_100x.sigma_alpha_t1).min() >= -1e-12


def test_wphys_local_exposure_invariance_and_external_screening():
    """wphys_local_k200 is strictly invariant to M_wood exposure scaling; external_chi2 works cleanly."""
    rng = np.random.default_rng(77)
    A = np.vstack([rng.normal(0.0, 0.3, size=(6, 10)), np.full((1, 10), 4.0)])
    J = rng.normal(0.0, 0.2, size=(20, 10))
    W_phys = np.eye(20) * 100.0
    K_est = np.zeros((10, 20))
    df_obs = J @ A[0]
    pr = priors.build_structured_prior_cov(A, n_z=4, dial_to_alpha_z=None)

    loc1 = priors.compute_local_data_weighted_t1_cov(
        A, pr, K_est, J, delta_f_obs=df_obs, m_wood=np.eye(20), w_phys=W_phys,
        mode="wphys_local_k200", min_ess=3.0,
    )
    loc100 = priors.compute_local_data_weighted_t1_cov(
        A, pr, K_est, J, delta_f_obs=df_obs, m_wood=100.0 * np.eye(20), w_phys=W_phys,
        mode="wphys_local_k200", min_ess=3.0,
    )
    assert np.allclose(loc1.posterior_weights, loc100.posterior_weights, atol=1e-14)
    assert loc1.posterior_weights[-1] < 1e-3

    # External eA/hA benchmark screening
    ext_chi2 = np.array([1.0, 1.2, 0.9, 1.5, 1.1, 1.3, 200.0])
    gw_ext = priors.compute_fisher_geometry_weights(A, external_chi2=ext_chi2, external_temp=1.0)
    assert gw_ext.weights[-1] < 1e-10


def test_select_heldout_split_gibuu_and_random_tune():
    """Zero-leakage split helper for held-out GiBUU, random tunes, and family LOGFO."""
    worlds = ["tuneA", "G18_10ah", "CRPA21h", "NEUT580h", "NEUTDCCh", "GiBUUh"]
    fams = ["GENIE", "GENIE", "CRPA", "NEUT", "NEUT", "GiBUU"]

    hi, ho = priors.select_heldout_split(worlds, holdout_worlds=["GiBUUh"])
    assert list(np.array(worlds)[ho]) == ["GiBUUh"]
    assert "GiBUUh" not in list(np.array(worlds)[hi])
    assert not np.any(hi & ho)

    hi_f, ho_f = priors.select_heldout_split(worlds, holdout_families=["NEUT"], families=fams, exclude_worlds=["GiBUUh"])
    assert set(np.array(worlds)[ho_f]) == {"NEUT580h", "NEUTDCCh"}
    assert set(np.array(worlds)[hi_f]) == {"tuneA", "G18_10ah", "CRPA21h"}


def test_whiten_zmap_embeddings_by_fisher_exact_multichannel_identity():
    """Shared ZMap Fisher whitening satisfies exact channel-averaged squared Fisher distance identity."""
    rng = np.random.default_rng(314)
    n_w, d_z = 8, 12
    z_raw = rng.normal(0.0, 1.0, size=(n_w, d_z))

    # Build 3 distinct SPD per-channel Fisher matrices (e.g. numu_Ar40, numu_C12, antinumu_Ar40)
    f_ch = {}
    for name, scale in [("numu_Ar40", 2.0), ("numu_C12", 0.5), ("antinumu_Ar40", 5.0)]:
        a = rng.normal(0.0, 1.0, size=(d_z, d_z))
        f_ch[name] = scale * (a @ a.T + 0.5 * np.eye(d_z))

    cw = [0.5, 0.3, 0.2]
    z_f, f_sqrt, f_bar = priors.whiten_zmap_embeddings_by_fisher(
        z_raw, f_ch, channel_weights=cw, normalize_channel_traces=True, cond_floor_rel=1e-12,
    )
    assert z_f.shape == (n_w, d_z)
    assert np.allclose(f_sqrt @ f_sqrt, f_bar, atol=1e-12)

    # Exact identity: ||z_f[i] - z_f[j]||_2^2 == sum_c cw[c] (z_i - z_j)^T F_c_norm (z_i - z_j)
    d2_z = np.sum((z_f[:, None, :] - z_f[None, :, :]) ** 2, axis=-1)
    d2_ref = np.zeros((n_w, n_w), dtype=np.float64)
    for w_c, fc in zip(cw, f_ch.values()):
        fc_norm = fc / (np.trace(fc) / d_z)
        diff = z_raw[:, None, :] - z_raw[None, :, :]
        d2_ref += w_c * np.einsum("ijk,kl,ijl->ij", diff, fc_norm, diff)
    assert np.allclose(d2_z, d2_ref, rtol=1e-11, atol=1e-11)




def test_bma_kernel_ess_survives_200_noisy_cloud():
    """Kernel-diversity ESS prevents a 200-tune noisy cloud from monopolizing BMA min_ess."""
    rng = np.random.default_rng(515)
    n, k_dim, m_dim = 6, 12, 30
    A_base = rng.normal(0.0, 0.45, size=(n, k_dim))
    J = rng.normal(0.0, 0.30, size=(m_dim, k_dim))
    M_wood = np.eye(m_dim) * 25.0
    K_200 = sla.solve(J.T @ M_wood @ J + 20.0 * np.eye(k_dim), J.T @ M_wood, assume_a="pos")
    df_obs = J @ A_base[0]  # data match model 0!

    pr_base = priors.build_structured_prior_cov(A_base, n_z=4, dial_to_alpha_z=None)
    # Add 200 noisy perturbations tightly around model 0
    sigma_c = 0.08 * pr_base.geom_weights.length_scale / np.sqrt(k_dim)
    A_cloud = np.vstack([A_base, A_base[:1] + rng.normal(0.0, sigma_c, size=(200, k_dim))])
    pr_cloud = priors.build_structured_prior_cov(A_cloud, n_z=4, dial_to_alpha_z=None)

    loc_base = priors.compute_local_data_weighted_t1_cov(
        A_base, pr_base, K_200, J, delta_f_obs=df_obs, m_wood=M_wood,
        mode="bma_mog_k200", min_ess=3.5, use_kernel_ess=True,
    )
    loc_cloud_kess = priors.compute_local_data_weighted_t1_cov(
        A_cloud, pr_cloud, K_200, J, delta_f_obs=df_obs, m_wood=M_wood,
        mode="bma_mog_k200", min_ess=3.5, use_kernel_ess=True,
    )
    loc_cloud_raw = priors.compute_local_data_weighted_t1_cov(
        A_cloud, pr_cloud, K_200, J, delta_f_obs=df_obs, m_wood=M_wood,
        mode="bma_mog_k200", min_ess=3.5, use_kernel_ess=False,
    )

    # Without kernel-diversity ESS, the 200-tune cloud swallows almost all weight (non-cloud < 0.25)
    non_cloud_raw = float(np.sum(loc_cloud_raw.posterior_weights[1:n]))
    non_cloud_kess = float(np.sum(loc_cloud_kess.posterior_weights[1:n]))
    non_cloud_base = float(np.sum(loc_base.posterior_weights[1:n]))
    assert non_cloud_kess > non_cloud_raw + 0.15
    assert abs(non_cloud_kess - non_cloud_base) < 0.15
    tr_base = float(np.trace(loc_base.sigma_alpha_t1))
    tr_kess = float(np.trace(loc_cloud_kess.sigma_alpha_t1))
    assert 0.70 * tr_base <= tr_kess <= 1.35 * tr_base


def test_bma_and_wphys_veto_three_simultaneous_terrible_outliers():
    """Pre-tempering veto + geometry re-solve eliminates 3 simultaneous 5x outliers cleanly."""
    rng = np.random.default_rng(808)
    n, k_dim, m_dim = 6, 12, 36
    A_good = rng.normal(0.0, 0.30, size=(n, k_dim))
    # Inject 3 simultaneous terrible outliers (~5x radius = 33% contamination!)
    u_bad = rng.normal(0.0, 1.0, size=(3, k_dim))
    u_bad /= np.linalg.norm(u_bad, axis=1, keepdims=True)
    A_bad = np.vstack([A_good, 5.0 * u_bad])

    J = rng.normal(0.0, 0.30, size=(m_dim, k_dim))
    M_wood = np.eye(m_dim) * 20.0
    W_phys = np.eye(m_dim) * 100.0
    K_200 = sla.solve(J.T @ M_wood @ J + 20.0 * np.eye(k_dim), J.T @ M_wood, assume_a="pos")
    df_obs = J @ A_good[0] + rng.normal(0.0, 0.04, size=m_dim)

    pr_clean = priors.build_structured_prior_cov(A_good, n_z=4, dial_to_alpha_z=None)
    pr_bad = priors.build_structured_prior_cov(A_bad, n_z=4, dial_to_alpha_z=None)

    loc_clean = priors.compute_local_data_weighted_t1_cov(
        A_good, pr_clean, K_200, J, delta_f_obs=df_obs, m_wood=M_wood,
        mode="bma_mog_k200", min_ess=3.5, veto_delta_q=2.5,
    )
    loc_bma = priors.compute_local_data_weighted_t1_cov(
        A_bad, pr_bad, K_200, J, delta_f_obs=df_obs, m_wood=M_wood,
        mode="bma_mog_k200", min_ess=3.5, veto_delta_q=2.5,
    )
    loc_wphys = priors.compute_local_data_weighted_t1_cov(
        A_bad, pr_bad, K_200, J, delta_f_obs=df_obs, w_phys=W_phys,
        mode="wphys_local_k200", min_ess=3.5, veto_delta_q=2.5,
    )

    # All 3 terrible outliers must be vetoed to exact 0.0!
    assert float(np.sum(loc_bma.posterior_weights[-3:])) == 0.0
    assert float(np.sum(loc_wphys.posterior_weights[-3:])) == 0.0
    assert loc_bma.vetoed_mask is not None and bool(np.all(loc_bma.vetoed_mask[-3:]))
    assert loc_wphys.vetoed_mask is not None and bool(np.all(loc_wphys.vetoed_mask[-3:]))
    # And clean recovery of Sigma_alpha_t1 (near-identical to the uncontaminated bank!)
    tr_c = float(np.trace(loc_clean.sigma_alpha_t1))
    tr_b = float(np.trace(loc_bma.sigma_alpha_t1))
    assert 0.85 * tr_c <= tr_b <= 1.20 * tr_c


def test_calibrate_term2_logfo_label_free_sample_weights_clone_invariance():
    """Passing Fisher-geometry SKE sample_weights makes Term-2 beta_2 calibration clone-invariant."""
    from nutmeg.uq.t1_bounds import calibrate_term2_logfo

    rng = np.random.default_rng(42)
    n_worlds, k_dim = 6, 8
    A = rng.normal(0.0, 0.5, size=(n_worlds, k_dim))
    gw = priors.compute_fisher_geometry_weights(A)

    # 1 cell per world with nontrivial OOD excess
    err = np.array([1.8, 2.4, 3.1, 2.0, 2.9, 1.5], dtype=np.float64)
    s1 = np.full(n_worlds, 0.5, dtype=np.float64)
    de = np.array([1.2, 1.8, 2.1, 1.4, 1.9, 1.1], dtype=np.float64)
    chi = np.full(n_worlds, 0.7, dtype=np.float64)
    sc = np.full(n_worlds, 1.0, dtype=np.float64)
    w_names = [f"W{i}" for i in range(n_worlds)]

    cal_base = calibrate_term2_logfo(
        err, s1, np.zeros(n_worlds), chi, sc,
        families=None, world_names=w_names, delta_eff=de,
        sample_weights=gw.weights, method="rms_excess", min_delta_cal=0.40,
    )

    # Duplicate world 0 fifty times!
    A_dup = np.vstack([A, np.repeat(A[0:1], 50, axis=0)])
    gw_dup = priors.compute_fisher_geometry_weights(A_dup)
    err_dup = np.concatenate([err, np.full(50, err[0])])
    s1_dup = np.concatenate([s1, np.full(50, s1[0])])
    de_dup = np.concatenate([de, np.full(50, de[0])])
    chi_dup = np.concatenate([chi, np.full(50, chi[0])])
    sc_dup = np.concatenate([sc, np.full(50, sc[0])])
    # Group exact clones into same LOO fold OR leave as individual labels:
    # With distinct world_names (zero string-label grouping!), weighted median beta2 must stay close!
    w_dup = w_names + [f"W0_clone_{c}" for c in range(50)]
    cal_dup = calibrate_term2_logfo(
        err_dup, s1_dup, np.zeros(len(w_dup)), chi_dup, sc_dup,
        families=None, world_names=w_dup, delta_eff=de_dup,
        sample_weights=gw_dup.weights, method="rms_excess", min_delta_cal=0.40,
    )
    cal_unw = calibrate_term2_logfo(
        err_dup, s1_dup, np.zeros(len(w_dup)), chi_dup, sc_dup,
        families=None, world_names=w_dup, delta_eff=de_dup,
        family_weighted=False, method="rms_excess", min_delta_cal=0.40,
    )
    # Exact clone invariance on per-fold estimates for non-cloned worlds AND tiny weighted-median drift!
    np.testing.assert_allclose(cal_dup.per_family_beta2["W2"], cal_base.per_family_beta2["W2"], rtol=1e-10, atol=1e-12)
    dup_drift = abs(cal_dup.median_beta2 - cal_base.median_beta2)
    unw_drift = abs(cal_unw.median_beta2 - cal_base.median_beta2)
    assert dup_drift < 0.01
    assert unw_drift > 8.0 * dup_drift


def test_multi_experiment_local_t1_matches_block_diag_and_attributes_veto():
    """Multi-experiment local BMA must match stacked block-diagonal to <1e-12 and attribute vetoes."""
    rng = np.random.default_rng(909)
    n, k_dim = 7, 10
    A = rng.normal(0.0, 0.35, size=(n, k_dim))
    pr = priors.build_structured_prior_cov(A, n_z=4, dial_to_alpha_z=None)

    # 3 independent experiments with different bin counts and nuisance metrics
    dims = [12, 18, 15]
    specs = []
    J_list, M_list, W_list, df_list = [], [], [], []
    lam = 50.0
    for idx, m_e in enumerate(dims):
        J_e = rng.normal(0.0, 0.30, size=(m_e, k_dim))
        R_e = rng.normal(0.0, 0.20, size=(m_e, m_e))
        M_e = (R_e @ R_e.T) + np.eye(m_e) * (5.0 + 3.0 * idx)
        W_e = np.eye(m_e) * (20.0 + 10.0 * idx)
        df_e = J_e @ A[0] + rng.normal(0.0, 0.03, size=m_e)
        specs.append(priors.ExperimentTerm1Spec(name=f"exp_{idx}", j_vis=J_e, delta_f_obs=df_e, m_wood=M_e, w_phys=W_e))
        J_list.append(J_e)
        M_list.append(M_e)
        W_list.append(W_e)
        df_list.append(df_e)

    # Stacked exact block-diagonal reference
    J_all = np.vstack(J_list)
    M_all = sla.block_diag(*M_list)
    W_all = sla.block_diag(*W_list)
    df_all = np.concatenate(df_list)
    K_all = sla.solve(J_all.T @ M_all @ J_all + lam * np.eye(k_dim), J_all.T @ M_all, assume_a="pos")

    # 1) BMA exact parity (< 1e-12)
    ref_bma = priors.compute_local_data_weighted_t1_cov(
        A, pr, K_all, J_all, delta_f_obs=df_all, m_wood=M_all, mode="bma_mog_k200", min_ess=3.5,
    )
    multi_bma = priors.compute_multi_experiment_local_t1_cov(
        A, pr, specs, mode="bma_mog_k200", kl_lambda=lam, min_ess=3.5,
    )
    np.testing.assert_allclose(multi_bma.posterior.posterior_weights, ref_bma.posterior_weights, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(multi_bma.posterior.sigma_alpha_t1, ref_bma.sigma_alpha_t1, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(multi_bma.posterior.component_misfit, ref_bma.component_misfit, rtol=1e-11, atol=1e-12)
    assert set(multi_bma.per_experiment_misfit.keys()) == {"exp_0", "exp_1", "exp_2"}

    # 2) W_phys exact parity (< 1e-12)
    ref_wp = priors.compute_local_data_weighted_t1_cov(
        A, pr, K_all, J_all, delta_f_obs=df_all, w_phys=W_all, mode="wphys_local_k200", min_ess=3.5,
    )
    multi_wp = priors.compute_multi_experiment_local_t1_cov(
        A, pr, specs, mode="wphys_local_k200", kl_lambda=lam, min_ess=3.5,
    )
    np.testing.assert_allclose(multi_wp.posterior.posterior_weights, ref_wp.posterior_weights, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(multi_wp.posterior.sigma_alpha_t1, ref_wp.sigma_alpha_t1, rtol=1e-11, atol=1e-12)

    # 3) Cross-experiment disqualification: numu_Ar is blind to dim 0; eA_hA sees bad generator!
    # Put bad generator identical to truth A[0] on neutrino-visible dims 1..K-1, and catastrophic (+12.0) on dim 0.
    bad_vec = A[0].copy()
    bad_vec[0] += 12.0
    A_cross = np.vstack([A, bad_vec[None, :]])
    pr_cross = priors.build_structured_prior_cov(A_cross, n_z=4, dial_to_alpha_z=None)
    J_nu = rng.normal(0.0, 0.30, size=(16, k_dim))
    J_nu[:, 0] = 0.0  # neutrino experiment is completely blind to dim 0
    J_ea = rng.normal(0.0, 0.30, size=(16, k_dim))
    J_ea[:, 0] = 2.0  # eA/hA experiment strongly probes dim 0
    spec_nu = priors.ExperimentTerm1Spec(name="numu_Ar", j_vis=J_nu, delta_f_obs=J_nu @ A[0], m_wood=np.eye(16) * 15.0)
    spec_ea = priors.ExperimentTerm1Spec(name="eA_hA", j_vis=J_ea, delta_f_obs=J_ea @ A[0], m_wood=np.eye(16) * 25.0)

    res_cross = priors.compute_multi_experiment_local_t1_cov(
        A_cross, pr_cross, [spec_nu, spec_ea], mode="bma_mog_k200", kl_lambda=20.0, min_ess=3.5,
    )
    assert res_cross.posterior.posterior_weights[-1] == 0.0
    assert res_cross.posterior.vetoed_mask is not None and bool(res_cross.posterior.vetoed_mask[-1])
    assert res_cross.per_experiment_misfit["numu_Ar"][-1] < 1e-10
    assert res_cross.per_experiment_misfit["eA_hA"][-1] > 50.0




def test_compute_fisher_geometry_weights_pairwise_dist_parity_and_edge_cases():
    """Precomputed pairwise_dist matches coordinate SKE/Huber/dedup bit-for-bit and sanitizes inputs."""
    rng = np.random.default_rng(20261201)
    a_base = rng.normal(0.0, 0.5, size=(7, 10))
    # Include exact clones + 1 distant outlier to exercise dedup, auto length scale, and huber_c
    a_all = np.vstack([a_base, a_base[:1], a_base[:1], np.full((1, 10), 4.0)])
    d_full, _ = priors.compute_multichannel_fisher_distances(a_all)

    for ls in ("auto", 1.25):
        for hc in (None, 2.0):
            gw_coords = priors.compute_fisher_geometry_weights(
                a_all, method="simplex_kernel_energy", length_scale=ls, huber_c=hc,
            )
            gw_dist = priors.compute_fisher_geometry_weights(
                pairwise_dist=d_full, method="simplex_kernel_energy", length_scale=ls, huber_c=hc,
            )
            np.testing.assert_allclose(gw_dist.weights, gw_coords.weights, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(gw_dist.raw_geom_weights, gw_coords.raw_geom_weights, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(gw_dist.huber_factors, gw_coords.huber_factors, rtol=1e-13, atol=1e-14)
            np.testing.assert_allclose(gw_dist.kernel_matrix, gw_coords.kernel_matrix, rtol=1e-13, atol=1e-14)
            assert abs(gw_dist.length_scale - gw_coords.length_scale) < 1e-13
            assert gw_dist.n_unique_clusters == gw_coords.n_unique_clusters

    # Multi-channel masked subset slice parity: D[idx, idx] matches multi-channel subset directly
    ch_ar = rng.normal(0.0, 0.4, size=(7, 8))
    ch_c = rng.normal(0.0, 0.4, size=(7, 6))
    mask_c = np.array([True, True, True, True, True, True, False])
    d_mc, _ = priors.compute_multichannel_fisher_distances(
        {"ar": ch_ar, "c": ch_c}, channel_masks={"c": mask_c},
    )
    sub_idx = np.array([0, 2, 3, 5, 6])
    gw_mc_sub = priors.compute_fisher_geometry_weights(
        {"ar": ch_ar[sub_idx], "c": ch_c[sub_idx]},
        channel_masks={"c": mask_c[sub_idx]},
    )
    gw_mc_slice = priors.compute_fisher_geometry_weights(
        pairwise_dist=d_mc[np.ix_(sub_idx, sub_idx)],
    )
    np.testing.assert_allclose(gw_mc_slice.weights, gw_mc_sub.weights, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(gw_mc_slice.kernel_matrix, gw_mc_sub.kernel_matrix, rtol=1e-13, atol=1e-14)

    # Tiny asymmetry and nonzero diagonal are symmetrized/zeroed without mutating caller input
    d_noisy = d_full.copy()
    d_noisy[0, 1] += 1e-14
    d_noisy[0, 0] = 1e-14
    d_orig_diag = float(d_noisy[0, 0])
    gw_noisy = priors.compute_fisher_geometry_weights(pairwise_dist=d_noisy)
    assert float(d_noisy[0, 0]) == d_orig_diag
    assert np.all(np.diag(gw_noisy.pairwise_dist) == 0.0)
    assert np.allclose(gw_noisy.pairwise_dist, gw_noisy.pairwise_dist.T, atol=0.0)

    # Single-model pairwise_dist edge case
    gw_one = priors.compute_fisher_geometry_weights(pairwise_dist=np.zeros((1, 1)))
    assert gw_one.weights.shape == (1,) and float(gw_one.weights[0]) == 1.0

    # Validation checks
    with pytest.raises(ValueError, match="Either alphas or pairwise_dist"):
        priors.compute_fisher_geometry_weights()
    with pytest.raises(ValueError, match="square"):
        priors.compute_fisher_geometry_weights(pairwise_dist=np.zeros((3, 4)))
    with pytest.raises(ValueError, match="non-negative"):
        priors.compute_fisher_geometry_weights(pairwise_dist=np.array([[0.0, -0.5], [-0.5, 0.0]]))
    with pytest.raises(ValueError, match="finite"):
        priors.compute_fisher_geometry_weights(pairwise_dist=np.array([[0.0, np.nan], [np.nan, 0.0]]))
    with pytest.raises(ValueError, match="must match pairwise_dist"):
        priors.compute_fisher_geometry_weights(a_base, pairwise_dist=d_full)


def test_local_bma_post_veto_preserves_distance_alphas_metric():
    """Post-veto SKE re-solve must use distance_alphas metric, not raw alpha_worlds."""
    rng = np.random.default_rng(2026)
    k_dim, m_dim = 8, 32

    # 6 well-separated good worlds + 1 gross outlier in Fisher-whitened distance_alphas.
    # World 0 sits at the dim-0 midpoint between worlds 1 and 2, but is well separated
    # orthogonally in distance_alphas so all 6 good worlds keep healthy SKE weight.
    z_good = np.zeros((6, k_dim), dtype=np.float64)
    for i, x0 in enumerate([0.0, -0.08, 0.08, -0.9, 0.9, 1.8]):
        z_good[i, 0] = x0
        z_good[i, 1 + i] = 1.5
    z_bad = np.zeros((1, k_dim), dtype=np.float64)
    z_bad[0, 0] = 8.0
    z_bad[0, 7] = 8.0
    z_dist = np.vstack([z_good, z_bad])

    # Strongly rescaled + anisotropically rotated alpha_worlds where SKE on raw alpha_worlds[:6]
    # collapses world 0 to exact 0.0 (reproducing the MicroBooNE split_a_zp W00 collapse bug!).
    q_rot, _ = np.linalg.qr(rng.normal(size=(k_dim, k_dim)))
    aniso_scale = np.array([80.0, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float64)
    alpha_worlds = (z_dist * aniso_scale[None, :]) @ q_rot.T

    gw_dist_adm_ref = priors.compute_fisher_geometry_weights(z_good, method="simplex_kernel_energy")
    gw_raw_adm = priors.compute_fisher_geometry_weights(alpha_worlds[:6], method="simplex_kernel_energy")
    assert gw_raw_adm.weights[0] == 0.0, "Setup must reproduce raw-alpha SKE boundary collapse on world 0"
    assert gw_dist_adm_ref.weights[0] > 0.12

    # Observable response in alpha_worlds space: world 1 fits best, world 0 is 2nd-best,
    # and world 6 (huge outlier) is decisively vetoed!
    j_vis = rng.normal(0.0, 0.25, size=(m_dim, k_dim))
    # Rescale J columns back to O(1) observable shifts across stretched alpha_worlds
    j_vis = (j_vis @ q_rot) / aniso_scale[None, :] @ q_rot.T
    m_wood = np.eye(m_dim, dtype=np.float64) * 20.0
    w_phys = np.eye(m_dim, dtype=np.float64) * 2.0
    k_est = sla.solve(j_vis.T @ m_wood @ j_vis + 20.0 * np.eye(k_dim), j_vis.T @ m_wood, assume_a="pos")

    # Data near world 1, slightly shifted toward world 0 so world 0 has 2nd-lowest misfit
    f_worlds = alpha_worlds @ j_vis.T
    df_obs = 0.72 * f_worlds[1] + 0.28 * f_worlds[0]

    prior = priors.build_structured_prior_cov(
        alpha_worlds,
        n_z=k_dim,
        dial_to_alpha_z=None,
        weighting="simplex_kernel_energy",
        distance_alphas=z_dist,
    )

    # 1) BMA mode: outlier world 6 vetoed; world 0 stays healthy and matches distance_alphas SKE exactly!
    loc_bma = priors.compute_local_data_weighted_t1_cov(
        alpha_worlds,
        prior,
        k_est,
        j_vis,
        delta_f_obs=df_obs,
        m_wood=m_wood,
        mode="bma_mog_k200",
        min_ess=3.5,
        veto_delta_q=6.0,
        use_kernel_ess=True,
    )
    assert loc_bma.vetoed_mask is not None
    assert bool(loc_bma.vetoed_mask[-1]) and not bool(np.any(loc_bma.vetoed_mask[:6]))
    assert float(loc_bma.posterior_weights[-1]) == 0.0
    assert loc_bma.component_misfit[0] < float(np.min(loc_bma.component_misfit[2:6]))
    assert float(loc_bma.posterior_weights[0]) > 0.15

    # Exact parity against direct SKE solve on distance_alphas[adm_idx]
    adm_idx = np.where(~loc_bma.vetoed_mask)[0]
    gw_ref = priors.compute_fisher_geometry_weights(z_dist[adm_idx], method="simplex_kernel_energy")
    _, grp_ref = priors._deduplicate_by_distance(gw_ref.pairwise_dist, tol=1e-10)
    t_floor_ref = max(1.0, float(np.min(loc_bma.component_misfit[adm_idx] / float(m_dim))))
    pi_ref, tau_ref = priors._solve_tempering_for_min_ess(
        gw_ref.weights,
        loc_bma.component_misfit[adm_idx],
        min_ess=3.5,
        min_temp=t_floor_ref,
        group_ids=grp_ref,
        k_mat=gw_ref.kernel_matrix,
    )
    np.testing.assert_allclose(loc_bma.posterior_weights[adm_idx], pi_ref, rtol=1e-11, atol=1e-12)
    assert abs(loc_bma.temperature - tau_ref) < 1e-11

    # 2) W_phys mode: exact same post-veto distance_alphas metric parity!
    loc_wp = priors.compute_local_data_weighted_t1_cov(
        alpha_worlds,
        prior,
        k_est,
        j_vis,
        delta_f_obs=df_obs,
        w_phys=w_phys,
        mode="wphys_local_k200",
        min_ess=3.5,
        veto_delta_q=6.0,
        use_kernel_ess=True,
    )
    assert loc_wp.vetoed_mask is not None and bool(loc_wp.vetoed_mask[-1]) and not bool(np.any(loc_wp.vetoed_mask[:6]))
    assert float(loc_wp.posterior_weights[0]) > 0.15
    t_floor_wp = max(1.0, float(np.min(loc_wp.component_misfit[adm_idx])))
    pi_wp_ref, tau_wp_ref = priors._solve_tempering_for_min_ess(
        gw_ref.weights,
        loc_wp.component_misfit[adm_idx],
        min_ess=3.5,
        min_temp=t_floor_wp,
        group_ids=grp_ref,
        k_mat=gw_ref.kernel_matrix,
    )
    np.testing.assert_allclose(loc_wp.posterior_weights[adm_idx], pi_wp_ref, rtol=1e-11, atol=1e-12)
    assert abs(loc_wp.temperature - tau_wp_ref) < 1e-11

    # 3) Multi-experiment path delegates to the same fixed core and matches identically
    spec_full = priors.ExperimentTerm1Spec(name="exp", j_vis=j_vis, delta_f_obs=df_obs, m_wood=m_wood)
    multi_bma = priors.compute_multi_experiment_local_t1_cov(
        alpha_worlds,
        prior,
        [spec_full],
        mode="bma_mog_k200",
        kl_lambda=20.0,
        min_ess=3.5,
        veto_delta_q=6.0,
        use_kernel_ess=True,
    )
    np.testing.assert_allclose(multi_bma.posterior.posterior_weights, loc_bma.posterior_weights, rtol=1e-11, atol=1e-12)

    # 4) Global rescaling invariance of alpha_worlds (keeping distance_alphas fixed):
    # proves robust_local_cap stays dimensionally consistent with alpha_worlds!
    c_scale = 25.0
    prior_scaled = priors.build_structured_prior_cov(
        c_scale * alpha_worlds,
        n_z=k_dim,
        dial_to_alpha_z=None,
        weighting="simplex_kernel_energy",
        distance_alphas=z_dist,
    )
    loc_scaled = priors.compute_local_data_weighted_t1_cov(
        c_scale * alpha_worlds,
        prior_scaled,
        c_scale * k_est,
        j_vis / c_scale,
        delta_f_obs=df_obs,
        m_wood=m_wood,
        mode="bma_mog_k200",
        min_ess=3.5,
        veto_delta_q=6.0,
        use_kernel_ess=True,
    )
    assert np.array_equal(loc_scaled.vetoed_mask, loc_bma.vetoed_mask)
    np.testing.assert_allclose(loc_scaled.posterior_weights, loc_bma.posterior_weights, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        (j_vis / c_scale) @ loc_scaled.sigma_alpha_t1 @ (j_vis / c_scale).T,
        j_vis @ loc_bma.sigma_alpha_t1 @ j_vis.T,
        rtol=1e-4,
        atol=1e-6,
    )


def test_exact_chi2_k200_is_j_invariant_and_immune_to_posterior_inversion():
    """Verify mode='exact_chi2_k200' ranks worlds strictly by exact data chi2 with zero J_vis seed dependence."""
    rng = np.random.default_rng(31415)
    n_w, k_dim, m_dim = 6, 4, 24
    # Distinct well-separated world embeddings (so SKE prior is nearly uniform)
    alpha_worlds = rng.normal(0.0, 2.0, size=(n_w, k_dim))
    prior = priors.build_structured_prior_cov(alpha_worlds, n_z=k_dim, dial_to_alpha_z=None)

    m_wood = np.eye(m_dim, dtype=np.float64)
    df_obs = np.zeros(m_dim, dtype=np.float64)
    # World 0 fits data best (chi2=24), World 1 fits 3x worse (chi2=72) purely along J_1 span,
    # World 5 is a gross outlier (chi2=2400).
    j_vis_1 = rng.normal(0.0, 1.0, size=(m_dim, k_dim))
    j_vis_2 = rng.normal(0.0, 1.0, size=(m_dim, k_dim))  # completely different noisy local J!
    k_est = np.zeros((k_dim, m_dim), dtype=np.float64)

    q_u, _ = np.linalg.qr(j_vis_1)
    f_delta = np.zeros((n_w, m_dim), dtype=np.float64)
    f_delta[0] = np.sqrt(24.0 / m_dim) * np.ones(m_dim)            # exact chi2 = 24
    f_delta[1] = np.sqrt(72.0) * q_u[:, 0]                          # exact chi2 = 72 (purely in span(J_1)!)
    f_delta[2] = np.sqrt(40.0 / m_dim) * np.ones(m_dim)            # exact chi2 = 40
    f_delta[3] = np.sqrt(55.0 / m_dim) * np.ones(m_dim)            # exact chi2 = 55
    f_delta[4] = np.sqrt(65.0 / m_dim) * np.ones(m_dim)            # exact chi2 = 65
    f_delta[5] = np.sqrt(2400.0 / m_dim) * np.ones(m_dim)          # exact chi2 = 2400 (outlier!)

    res1 = priors.compute_local_data_weighted_t1_cov(
        alpha_worlds, prior, k_est, j_vis_1,
        delta_f_obs=df_obs, m_wood=m_wood, f_heldin_delta=f_delta,
        mode="exact_chi2_k200", min_ess=2.5, veto_delta_q=6.0, use_kernel_ess=True,
    )
    res2 = priors.compute_local_data_weighted_t1_cov(
        alpha_worlds, prior, k_est, j_vis_2,
        delta_f_obs=df_obs, m_wood=m_wood, f_heldin_delta=f_delta,
        mode="exact_chi2_k200", min_ess=2.5, veto_delta_q=6.0, use_kernel_ess=True,
    )
    # 1. Exact J_vis invariance (zero MC-seed sensitivity!)
    np.testing.assert_allclose(res1.posterior_weights, res2.posterior_weights, rtol=1e-13, atol=1e-14)
    assert np.array_equal(res1.vetoed_mask, res2.vetoed_mask)
    # 2. No posterior inversion: best-fitting World 0 beats World 1, and World 5 is cleanly vetoed!
    assert res1.posterior_weights[0] > res1.posterior_weights[1]
    assert bool(res1.vetoed_mask[5]) and res1.posterior_weights[5] == 0.0

    # 3. Multi-experiment exact_chi2_k200 populates exact non-zero per_experiment_misfit
    spec = priors.ExperimentTerm1Spec(
        name="expA", j_vis=j_vis_1, delta_f_obs=df_obs, m_wood=m_wood, f_heldin_delta=f_delta
    )
    multi = priors.compute_multi_experiment_local_t1_cov(
        alpha_worlds,
        prior,
        [spec],
        mode="exact_chi2_k200",
        kl_lambda=200.0,
        min_ess=2.5,
        veto_delta_q=6.0,
        use_kernel_ess=True,
    )
    np.testing.assert_allclose(
        multi.per_experiment_misfit["expA"],
        np.array([24.0, 72.0, 40.0, 55.0, 65.0, 2400.0]),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(multi.posterior.posterior_weights, res1.posterior_weights, rtol=1e-11, atol=1e-12)


def test_veto_denominator_ndof238_k112_no_artificial_tightening():
    """With ndof=238 > K=112 and Q_min > ndof, delta_q = (Q_i - Q_min)/Q_min with zero ndof/K tightening."""
    rng = np.random.default_rng(20261211)
    ndof, k_dim, n_models = 238, 112, 6
    alpha_worlds = rng.normal(0.0, 1.5, size=(n_models, k_dim))
    prior = priors.build_structured_prior_cov(alpha_worlds, n_z=16, dial_to_alpha_z=None)

    j_vis = np.zeros((ndof, k_dim), dtype=np.float64)
    j_vis[:k_dim, :] = np.eye(k_dim, dtype=np.float64) * 1e-4
    k_est = np.zeros((k_dim, ndof), dtype=np.float64)
    m_wood = np.eye(ndof, dtype=np.float64)
    df_obs = np.zeros(ndof, dtype=np.float64)

    # Set Q_min = 2.0 * ndof = 476.0 (so q_min = 2.0 > 1.0).
    # Model 3 has (Q_3 - Q_min) / Q_min = 4.0 < veto_delta_q = 6.0 -> MUST survive!
    # (Under the old ndof/K = 238/112 = 2.125 mismatch bug, delta_q was 8.5 > 6.0 -> falsely vetoed!)
    # Model 5 has (Q_5 - Q_min) / Q_min = 7.0 > veto_delta_q = 6.0 -> MUST be vetoed!
    q_targets = np.array([476.0, 520.0, 600.0, 5.0 * 476.0, 900.0, 8.0 * 476.0], dtype=np.float64)
    f_delta = np.zeros((n_models, ndof), dtype=np.float64)
    for i, q_t in enumerate(q_targets):
        f_delta[i] = np.sqrt(q_t / float(ndof)) * np.ones(ndof, dtype=np.float64)

    for md in ("exact_chi2_k200", "wphys_local_k200", "bma_mog_k200"):
        kwargs = dict(
            delta_f_obs=df_obs,
            f_heldin_delta=f_delta,
            mode=md,
            min_ess=2.5,
            veto_delta_q=6.0,
            use_kernel_ess=True,
        )
        if md == "wphys_local_k200":
            kwargs["w_phys"] = m_wood
        else:
            kwargs["m_wood"] = m_wood
        res = priors.compute_local_data_weighted_t1_cov(alpha_worlds, prior, k_est, j_vis, **kwargs)
        assert res.vetoed_mask is not None
        assert not bool(res.vetoed_mask[3]), f"{md} falsely vetoed (Q_3-Q_min)/Q_min=4.0 model at ndof=238,K=112"
        assert float(res.posterior_weights[3]) > 0.0
        assert bool(res.vetoed_mask[5]), f"{md} failed to veto (Q_5-Q_min)/Q_min=7.0 gross outlier"
        assert float(res.posterior_weights[5]) == 0.0

    # Multi-experiment variant with total_dof = 238 = 190 + 48, K = 112
    spec1 = priors.ExperimentTerm1Spec(
        name="mb_2609",
        j_vis=j_vis[:190],
        delta_f_obs=df_obs[:190],
        m_wood=np.eye(190),
        f_heldin_delta=f_delta[:, :190],
    )
    spec2 = priors.ExperimentTerm1Spec(
        name="mb_2402",
        j_vis=j_vis[190:],
        delta_f_obs=df_obs[190:],
        m_wood=np.eye(48),
        f_heldin_delta=f_delta[:, 190:],
    )
    multi = priors.compute_multi_experiment_local_t1_cov(
        alpha_worlds, prior, [spec1, spec2], mode="exact_chi2_k200", kl_lambda=200.0, min_ess=2.5, veto_delta_q=6.0
    )
    assert multi.total_dof == 238.0
    assert multi.posterior.vetoed_mask is not None
    assert not bool(multi.posterior.vetoed_mask[3])
    assert bool(multi.posterior.vetoed_mask[5]) and float(multi.posterior.posterior_weights[5]) == 0.0




