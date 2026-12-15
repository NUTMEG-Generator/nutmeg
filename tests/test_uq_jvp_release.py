"""Unit & algebraic parity tests for Central-Fit + Exact JVP + Extreme-Universe UQ Release."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from nutmeg.uq import (
    TangentBasisV80,
    UQReleaseBundle,
    apply_alpha_shift_to_model,
    apply_whitener,
    build_block_orthogonal_whitener,
    evaluate_raw_scores_jvp,
    filter_trainable_params,
    restore_model_snapshot,
    select_extreme_universes,
)


def test_block_orthogonal_whitener_exact_orthonormality_and_roundtrip():
    rng = np.random.default_rng(1234)
    N, nz, nck = 4000, 4, 8
    raw_z = rng.standard_normal((N, nz)) @ rng.standard_normal((nz, nz))
    # Deliberately correlate CK with z' to prove exact Gram-Schmidt orthogonalization!
    raw_ck = raw_z @ rng.standard_normal((nz, nck)) + 0.5 * rng.standard_normal((N, nck))
    psi_raw = np.hstack([raw_z, raw_ck])
    w = rng.uniform(0.5, 2.0, size=N)

    res = build_block_orthogonal_whitener(psi_raw, w, n_z=nz, clip_sigma=0.0)
    assert res["ortho_err"] < 1e-12
    psi = res["psi_ortho"]
    assert psi.shape == (N, nz + nck)

    wn = w / w.sum()
    G = (psi * wn[:, None]).T @ psi
    np.testing.assert_allclose(G, np.eye(nz + nck), atol=1e-12)
    # Zero cross-block correlation between z' and CK_perp
    np.testing.assert_allclose(G[:nz, nz:], 0.0, atol=1e-12)

    # Applying saved whitener reproduces psi_ortho identically
    psi2 = apply_whitener(psi_raw, res["mu_raw"], res["sd_raw"], res["mu_post"], res["W_ortho"], clip_sigma=0.0)
    np.testing.assert_allclose(psi2, psi, atol=1e-13)


def test_exact_jvp_and_inverse_alpha_to_param_shift_parity(tmp_path):
    """Verify Delta_alpha -> Delta_theta(Delta_alpha) shifts log p(x) by identically psi(x)^T Delta_alpha."""
    torch.manual_seed(7)
    N = 128
    nz, nc, nk = 3, 4, 5
    x_c = torch.randn(N, 6, dtype=torch.float64)
    x_k = torch.randn(N, 8, dtype=torch.float64)

    class ToyC(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(6 + nz, 12), nn.Tanh(), nn.Linear(12, 1))
            self.zp_ignore = nn.Parameter(torch.ones(2))

        def logp(self, z):
            zb = z.unsqueeze(0).expand(x_c.shape[0], -1)
            return self.net(torch.cat([x_c, zb], dim=-1)).squeeze(-1)

    class ToyK(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(8 + nz, 12), nn.SiLU(), nn.Linear(12, 1))

        def logp(self, z):
            zb = z.unsqueeze(0).expand(x_k.shape[0], -1)
            return self.net(torch.cat([x_k, zb], dim=-1)).squeeze(-1)

    c_mod = ToyC().double()
    k_mod = ToyK().double()
    z_vec = nn.Parameter(torch.zeros(nz, dtype=torch.float64))

    c_names, c_params = filter_trainable_params(c_mod)
    k_names, k_params = filter_trainable_params(k_mod)
    assert "zp_ignore" not in c_names
    Dc = sum(p.numel() for p in c_params)
    Dk = sum(p.numel() for p in k_params)

    dirs_c = torch.randn(nc, Dc, dtype=torch.float32)
    dirs_c /= dirs_c.norm(dim=1, keepdim=True)
    dirs_k = torch.randn(nk, Dk, dtype=torch.float32)
    dirs_k /= dirs_k.norm(dim=1, keepdim=True)

    eval_c = lambda: c_mod.logp(z_vec)
    eval_k = lambda: k_mod.logp(z_vec)
    eps_z = 1e-4
    eps_c = np.full(nc, 1e-4)
    eps_k = np.full(nk, 1e-4)

    psi_raw, ok = evaluate_raw_scores_jvp(
        eval_c, eval_k, z_vec, c_params, k_params, dirs_c, dirs_k,
        eps_z, eps_c, eps_k, central_z=True, central_c=True, central_k=True,
    )
    assert ok.all()
    w = np.ones(N, dtype=np.float64) / N
    wh = build_block_orthogonal_whitener(psi_raw, w, n_z=nz, clip_sigma=0.0)
    psi_ortho = wh["psi_ortho"]

    basis = TangentBasisV80(
        c_param_names=c_names,
        k_param_names=k_names,
        dirs_c=dirs_c,
        dirs_k=dirs_k,
        eps_z=eps_z,
        eps_c=eps_c,
        eps_k=eps_k,
        z0_vec=z_vec.detach().numpy().copy(),
        mu_raw=wh["mu_raw"],
        sd_raw=wh["sd_raw"],
        clip_sigma=0.0,
        mu_post=wh["mu_post"],
        W_ortho=wh["W_ortho"],
        n_z=nz,
        n_c=nc,
        n_k=nk,
    )

    # Save & reload FP16 TangentBasisV80 round-trip
    p_tb = basis.save(tmp_path / "tangent_basis_v80.pt")
    basis2 = TangentBasisV80.load(p_tb)
    assert basis2.n_z == nz and basis2.n_c == nc and basis2.n_k == nk

    # Build minimal ctx duck-type and verify exact Delta_alpha -> Delta_theta parity!
    ctx = SimpleNamespace(c=c_mod, k=k_mod, zp_context=SimpleNamespace(zmap=SimpleNamespace(free_u=z_vec)))
    lp0 = (eval_c() + eval_k()).detach().numpy().copy()

    rng = np.random.default_rng(99)
    delta_alpha = rng.standard_normal(nz + nc + nk)
    delta_alpha /= np.linalg.norm(delta_alpha)
    eps_test = 1e-4

    snap = apply_alpha_shift_to_model(ctx, basis2, delta_alpha, scale=+eps_test)
    lp_p = (eval_c() + eval_k()).detach().numpy().copy()
    restore_model_snapshot(ctx, snap)

    snap2 = apply_alpha_shift_to_model(ctx, basis2, delta_alpha, scale=-eps_test)
    lp_m = (eval_c() + eval_k()).detach().numpy().copy()
    restore_model_snapshot(ctx, snap2)

    # Weights restored bitwise
    np.testing.assert_allclose((eval_c() + eval_k()).detach().numpy(), lp0, atol=1e-15)

    # Centered directional logp shift must equal centered psi_ortho @ delta_alpha (up to FP16 dir rounding ~5e-4)!
    dlp_actual = (lp_p - lp_m) / (2.0 * eps_test)
    dlp_actual -= dlp_actual.mean()
    dlp_pred = psi_ortho @ delta_alpha
    dlp_pred -= dlp_pred.mean()
    rel_err = float(np.linalg.norm(dlp_actual - dlp_pred) / np.linalg.norm(dlp_pred))
    assert rel_err < 1.5e-3, f"FP16 tangent-shift parity too loose: rel_err={rel_err:.3e}"


def test_pure_cpu_release_bundle_fine_binning_flux_and_ess(tmp_path):
    """Verify pure-CPU UQReleaseBundle: fine-binning T1 emergence, flux shift, PSD cov, and ESS warning."""
    rng = np.random.default_rng(2026)
    N, K = 3000, 12
    psi = rng.standard_normal((N, K))
    psi -= psi.mean(axis=0, keepdims=True)
    # Exact orthonormal scores
    Q, _ = np.linalg.qr(psi)
    psi = Q * np.sqrt(N)
    w0 = np.ones(N, dtype=np.float64) / N
    E = rng.uniform(0.2, 2.5, size=N)
    E_edges = np.linspace(0.2, 2.5, 11)

    # 2 coarse bins split into 4 fine sub-bins; condition Sigma_t1 strictly on the 2 coarse bins!
    fine_id = rng.integers(0, 4, size=N)
    coarse_id = fine_id // 2
    num_coarse = np.eye(2)[coarse_id]
    num_fine = np.eye(4)[fine_id]

    # Compute exact coarse Jacobian J_c [2, K] and project Sigma_prior onto null space of J_c!
    g_c = num_coarse.mean(axis=0)
    gamma_c = w0[:, None] * (num_coarse - g_c[None, :])
    J_c = gamma_c.T @ psi  # [2, K]
    Sigma_prior = np.eye(K) * 0.04
    S_inv = np.linalg.pinv(J_c @ Sigma_prior @ J_c.T)
    K_cond = Sigma_prior @ J_c.T @ S_inv
    Sigma_t1 = Sigma_prior - K_cond @ J_c @ Sigma_prior
    Sigma_t1 = 0.5 * (Sigma_t1 + Sigma_t1.T)

    t2_boots = rng.normal(0.0, 0.08, size=(64, K))
    fam_alphas = rng.normal(0.0, 0.12, size=(5, K))

    bundle = UQReleaseBundle(
        psi_80=psi,
        w0=w0,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=Sigma_t1,
        sigma_alpha_bank=np.zeros((K, K)),
        sigma_alpha_prior=Sigma_prior,
        heldin_family_alphas=fam_alphas,
        delta_eff=1.5,
        energy_GeV=E,
        cc_mask=np.ones(N, dtype=bool),
        energy_edges=E_edges,
        metadata={"release": "unit-test"},
    )
    p_rel = bundle.save(tmp_path / "uq_release_bundle.npz")
    loaded = UQReleaseBundle.load(p_rel)

    # Coarse bins: exact zero conditional Term-1 pure variance (FP32 psi roundtrip ~1e-8 pp!)
    res_c = loaded.evaluate_custom_observable(num_coarse, pin_energy=False, scale_factor=100.0)
    assert np.all(res_c.sd_t1_pure < 1e-5)
    assert np.all(res_c.chi < 1e-10)
    assert np.all(res_c.sd_ood < 1e-5)
    assert not res_c.low_ess_warning

    # Fine 4x sub-bins: T1 emerges with strictly positive chi & strictly PSD joint covariance!
    res_f = loaded.evaluate_custom_observable(num_fine, pin_energy=False, scale_factor=100.0)
    assert np.all(res_f.chi > 0.1)
    assert np.all(res_f.sd_t1_pure > 0.0)
    assert np.all(res_f.sd_ood > 0.0)
    evals = np.linalg.eigvalsh(res_f.cov_tot)
    assert evals.min() > 0.0

    # Shifted harder flux runs cleanly and changes central prediction while staying PSD
    res_hard = loaded.evaluate_custom_observable(
        num_fine, flux_ratio=(E ** 2), pin_energy=True, scale_factor=100.0
    )
    assert np.linalg.eigvalsh(res_hard.cov_tot).min() > 0.0

    # Extreme bootstrap triggers automatic low_ess_warning!
    bad_bundle = UQReleaseBundle(
        psi_80=psi, w0=w0, t2_boot_alphas=rng.normal(0.0, 2.5, size=(32, K)),
        sigma_alpha_t1=Sigma_t1, sigma_alpha_bank=np.zeros((K, K)),
        sigma_alpha_prior=Sigma_prior, heldin_family_alphas=fam_alphas, delta_eff=0.0,
    )
    res_bad = bad_bundle.evaluate_custom_observable(num_fine, pin_energy=False, ess_warn_threshold=0.30)
    assert res_bad.low_ess_warning
    assert res_bad.ess_p05 < 0.30

    # Extreme universe selector returns valid indices and optimal T1 null-space direction
    _, G_fine = loaded._observable_jacobian(w0, num_fine, np.ones_like(num_fine), eb=None, eb_valid=None, q_target=None)
    ext = select_extreme_universes(t2_boots, Sigma_t1, G_fine, obs_idx=0, z_sigma_t1=2.0)
    assert 0 <= ext["t2_lo_idx"] < 64 and 0 <= ext["t2_hi_idx"] < 64
    assert ext["t1_expected_shift"] > 0.0
    # Verify selected T1 shift leaves coarse bins invariant!
    np.testing.assert_allclose(J_c @ ext["t1_null_hi_alpha"], 0.0, atol=1e-10)


def test_uq_release_bundle_weighted_fam_rms_clone_and_veto_invariance(tmp_path):
    """Weighted fam_rms in UQReleaseBundle must be exact clone-invariant and ignore vetoed outliers."""
    from nutmeg.uq.priors import compute_fisher_geometry_weights

    rng = np.random.default_rng(123)
    N, K = 3000, 10
    psi = rng.normal(0.0, 0.25, size=(N, K))
    psi -= psi.mean(axis=0, keepdims=True)
    w0 = np.full(N, 1.0 / N, dtype=np.float64)
    num_obs = np.eye(3)[rng.integers(0, 3, size=N)]
    Sigma_prior = np.eye(K) * 0.05
    Sigma_t1 = np.eye(K) * 0.02
    t2_boots = rng.normal(0.0, 0.04, size=(32, K))

    # 6 distinct base generator shifts
    base_alphas = rng.normal(0.0, 0.20, size=(6, K))
    gw_base = compute_fisher_geometry_weights(base_alphas, method="simplex_kernel_energy")

    # 1) Clean weighted bundle
    b_clean = UQReleaseBundle(
        psi_80=psi,
        w0=w0,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=Sigma_t1,
        sigma_alpha_bank=np.zeros((K, K)),
        sigma_alpha_prior=Sigma_prior,
        heldin_family_alphas=base_alphas,
        heldin_family_weights=gw_base.weights,
        delta_eff=1.8,
    )
    res_clean = b_clean.evaluate_custom_observable(num_obs, pin_energy=False, scale_factor=100.0)

    # 2) Duplicate model 0 fifty times with exact SKE weights -> MUST match to machine precision!
    cloned_alphas = np.vstack([base_alphas, np.repeat(base_alphas[0:1], 50, axis=0)])
    gw_cloned = compute_fisher_geometry_weights(cloned_alphas, method="simplex_kernel_energy")
    b_cloned = UQReleaseBundle(
        psi_80=psi,
        w0=w0,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=Sigma_t1,
        sigma_alpha_bank=np.zeros((K, K)),
        sigma_alpha_prior=Sigma_prior,
        heldin_family_alphas=cloned_alphas,
        heldin_family_weights=gw_cloned.weights,
        delta_eff=1.8,
    )
    res_cloned = b_cloned.evaluate_custom_observable(num_obs, pin_energy=False, scale_factor=100.0)
    np.testing.assert_allclose(res_cloned.s_blend, res_clean.s_blend, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res_cloned.sd_ood, res_clean.sd_ood, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res_cloned.cov_tot, res_clean.cov_tot, rtol=1e-10, atol=1e-12)
    assert abs(res_cloned.n_eff_k - res_clean.n_eff_k) < 1e-10
    assert abs(res_cloned.eta1_eff - res_clean.eta1_eff) < 1e-12
    assert abs(res_cloned.tau0_eff - res_clean.tau0_eff) < 1e-12

    # 3) Append a massive 10x terrible outlier with vetoed weight 0.0 -> MUST match clean identically!
    outlier_alphas = np.vstack([base_alphas, np.full((1, K), 6.0)])
    outlier_weights = np.concatenate([gw_base.weights, [0.0]])
    b_veto = UQReleaseBundle(
        psi_80=psi,
        w0=w0,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=Sigma_t1,
        sigma_alpha_bank=np.zeros((K, K)),
        sigma_alpha_prior=Sigma_prior,
        heldin_family_alphas=outlier_alphas,
        heldin_family_weights=outlier_weights,
        delta_eff=1.8,
    )
    p_veto = b_veto.save(tmp_path / "bundle_veto.npz")
    b_veto_loaded = UQReleaseBundle.load(p_veto)
    assert b_veto_loaded.heldin_family_weights is not None
    res_veto = b_veto_loaded.evaluate_custom_observable(num_obs, pin_energy=False, scale_factor=100.0)
    np.testing.assert_allclose(res_veto.s_blend, res_clean.s_blend, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(res_veto.sd_ood, res_clean.sd_ood, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(res_veto.cov_tot, res_clean.cov_tot, rtol=1e-6, atol=1e-8)


def _make_synthetic_lab_events(n_ev: int, *, e_hi: float = 8.5, seed: int = 42):
    """Build synthetic 4-momentum-consistent neutrino events for testing universal 112D probes."""
    rng = np.random.default_rng(seed)
    m_mu, m_p, m_pi = 0.10566, 0.93827, 0.13957
    e_nu = np.exp(rng.uniform(np.log(0.25), np.log(e_hi), size=n_ev))
    initial_p4 = np.zeros((n_ev, 2, 4), dtype=np.float64)
    initial_p4[:, 0, 0] = e_nu
    initial_p4[:, 0, 3] = e_nu
    initial_p4[:, 1, 0] = 37.22
    initial_pdg = np.tile(np.array([14, 1000180400], dtype=np.int64), (n_ev, 1))

    final_p4 = np.zeros((n_ev, 4, 4), dtype=np.float64)
    final_pdg = np.zeros((n_ev, 4), dtype=np.int64)
    final_mask = np.zeros((n_ev, 4), dtype=bool)

    # 75% CC (half CC0pi1p, quarter CC1pi+, quarter CC0pi0p), 25% NC
    u = rng.uniform(0.0, 1.0, size=n_ev)
    is_cc = u < 0.75
    has_p = (u < 0.55) | (u >= 0.85)
    has_pi = (u >= 0.50) & (u < 0.75)

    p_lep = rng.uniform(0.15, np.maximum(0.35, 0.75 * e_nu))
    cos_l = rng.uniform(-0.3, 0.99, size=n_ev)
    phi_l = rng.uniform(0.0, 2.0 * np.pi, size=n_ev)
    sin_l = np.sqrt(np.clip(1.0 - cos_l**2, 0.0, 1.0))
    final_p4[:, 0, 0] = np.sqrt(p_lep**2 + m_mu**2)
    final_p4[:, 0, 1] = p_lep * sin_l * np.cos(phi_l)
    final_p4[:, 0, 2] = p_lep * sin_l * np.sin(phi_l)
    final_p4[:, 0, 3] = p_lep * cos_l
    final_pdg[:, 0] = np.where(is_cc, 13, 14)
    final_mask[:, 0] = True

    p_p = rng.uniform(0.25, 1.6, size=n_ev)
    cos_p = rng.uniform(-0.2, 0.98, size=n_ev)
    phi_p = phi_l + np.pi + rng.normal(0.0, 0.5, size=n_ev)
    sin_p = np.sqrt(np.clip(1.0 - cos_p**2, 0.0, 1.0))
    final_p4[:, 1, 0] = np.sqrt(p_p**2 + m_p**2)
    final_p4[:, 1, 1] = p_p * sin_p * np.cos(phi_p)
    final_p4[:, 1, 2] = p_p * sin_p * np.sin(phi_p)
    final_p4[:, 1, 3] = p_p * cos_p
    final_pdg[:, 1] = np.where(has_p, 2212, 0)
    final_mask[:, 1] = has_p

    p_pi = rng.uniform(0.12, 1.2, size=n_ev)
    cos_pi = rng.uniform(-0.5, 0.95, size=n_ev)
    phi_pi = rng.uniform(0.0, 2.0 * np.pi, size=n_ev)
    sin_pi = np.sqrt(np.clip(1.0 - cos_pi**2, 0.0, 1.0))
    final_p4[:, 2, 0] = np.sqrt(p_pi**2 + m_pi**2)
    final_p4[:, 2, 1] = p_pi * sin_pi * np.cos(phi_pi)
    final_p4[:, 2, 2] = p_pi * sin_pi * np.sin(phi_pi)
    final_p4[:, 2, 3] = p_pi * cos_pi
    final_pdg[:, 2] = np.where(has_pi, 211, 0)
    final_mask[:, 2] = has_pi

    remnant = dict(
        remnant_mass=np.full(n_ev, 36.35),
        remnant_floor=np.full(n_ev, 36.30),
        remnant_variable=np.ones(n_ev, dtype=bool),
    )
    return final_p4, final_pdg, final_mask, initial_p4, initial_pdg, remnant


def test_universal_112d_probes_formula_free_and_leakage_free():
    """Verify promoted univ_exp_enu_rff probe builder on both 9 GeV and 50 GeV banks with zero eval leakage."""
    from nutmeg.uq import (
        DEFAULT_TANGENT_BASIS_RECIPE,
        DEFAULT_TANGENT_DIM,
        DEFAULT_TANGENT_N_C,
        DEFAULT_TANGENT_N_K,
        DEFAULT_TANGENT_N_Z,
        build_universal_enu_probes,
        extract_kinematics_from_lab_arrays,
    )

    assert DEFAULT_TANGENT_BASIS_RECIPE == "univ_exp_enu_rff"
    assert (DEFAULT_TANGENT_N_Z, DEFAULT_TANGENT_N_C, DEFAULT_TANGENT_N_K) == (16, 32, 64)
    assert DEFAULT_TANGENT_DIM == 112

    for e_hi in (8.5, 48.0):
        fp4, fpdg, fmask, ip4, ipdg, rem = _make_synthetic_lab_events(3200, e_hi=e_hi, seed=int(e_hi * 10))
        kin = extract_kinematics_from_lab_arrays(
            fp4, fpdg, fmask, ip4, initial_pdg=ipdg, remnant_fields=rem
        )
        n_fit = 1600
        P = build_universal_enu_probes(kin, n_fit=n_fit, recipe="univ_exp_enu_rff")
        assert P.shape[0] == 3200
        assert P.shape[1] >= 80  # Full 128 on high-stat banks; >= 80 even on tiny 3200 synthetic bank
        assert np.all(np.isfinite(P))
        np.testing.assert_allclose(P[:n_fit].mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(P[:n_fit].std(axis=0), 1.0, atol=1e-4)

        # Strict zero-leakage check: corrupting eval-half kinematics must NOT change fit-half probes!
        kin_corrupt = {k: v.copy() for k, v in kin.items()}
        kin_corrupt["p_lep"][n_fit:] = 99.0
        kin_corrupt["e_avail"][n_fit:] = 50.0
        P_corrupt = build_universal_enu_probes(kin_corrupt, n_fit=n_fit, recipe="univ_exp_enu_rff")
        np.testing.assert_allclose(P_corrupt[:n_fit], P[:n_fit], atol=1e-6)


def test_tangent_basis_v112_roundtrip_and_v80_compatibility(tmp_path):
    """Verify 112D (16 z' + 32 C + 64 K) TangentBasisV112 round-trip and legacy 80D compatibility."""
    from nutmeg.uq import TangentBasis, TangentBasisV112

    assert TangentBasisV112 is TangentBasisV80
    assert TangentBasis is TangentBasisV80

    rng = np.random.default_rng(777)
    nz, nc, nk = 16, 32, 64
    dim = nz + nc + nk
    W_ortho = np.eye(dim, dtype=np.float64)
    basis_112 = TangentBasisV112(
        c_param_names=["c.w"],
        k_param_names=["k.w"],
        dirs_c=torch.randn(nc, 12, dtype=torch.float32),
        dirs_k=torch.randn(nk, 20, dtype=torch.float32),
        eps_z=2e-3,
        eps_c=np.full(nc, 1e-4),
        eps_k=np.full(nk, 1e-4),
        z0_vec=np.zeros(nz, dtype=np.float64),
        mu_raw=np.zeros(dim, dtype=np.float64),
        sd_raw=np.ones(dim, dtype=np.float64),
        clip_sigma=20.0,
        mu_post=np.zeros(dim, dtype=np.float64),
        W_ortho=W_ortho,
        n_z=nz,
        n_c=nc,
        n_k=nk,
        metadata={"basis_recipe": "univ_exp_enu_rff"},
    )
    assert basis_112.total_dim == 112
    assert basis_112.basis_recipe == "univ_exp_enu_rff"
    p_112 = basis_112.save(tmp_path / "tangent_basis_v112.pt")
    loaded = TangentBasisV80.load(p_112)
    assert loaded.total_dim == 112
    assert loaded.basis_recipe == "univ_exp_enu_rff"
    assert loaded.dirs_k.shape == (64, 20)

    # Pure-CPU UQReleaseBundle also supports 112-D scores seamlessly
    N = 1000
    psi_112 = rng.normal(0.0, 0.1, size=(N, dim))
    psi_112 -= psi_112.mean(axis=0, keepdims=True)
    bundle = UQReleaseBundle(
        psi_80=psi_112,
        w0=np.full(N, 1.0 / N),
        t2_boot_alphas=rng.normal(0.0, 0.02, size=(16, dim)),
        sigma_alpha_t1=np.eye(dim) * 1e-3,
        sigma_alpha_bank=np.zeros((dim, dim)),
        sigma_alpha_prior=np.eye(dim) * 2e-3,
        heldin_family_alphas=rng.normal(0.0, 0.05, size=(6, dim)),
        delta_eff=0.5,
        metadata={"basis_recipe": "univ_exp_enu_rff", "tangent_dim": 112},
    )
    res = bundle.evaluate_custom_observable(np.eye(3)[rng.integers(0, 3, size=N)], pin_energy=False)
    assert np.linalg.eigvalsh(res.cov_tot).min() > 0.0


def test_uq_release_bundle_rank_aware_shrinkage_d1_rho99_sum_rule_and_overrides(tmp_path):
    """Verify scale-invariant rank-aware shrinkage in UQReleaseBundle: d=1, r_eff=d, rho=0.99, sum rule, overrides."""
    rng = np.random.default_rng(20261211)
    N, K = 4000, 6
    # Build orthonormal scores psi [N, K]
    psi_raw = rng.standard_normal((N, K))
    psi_raw -= psi_raw.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(psi_raw)
    psi = Q * np.sqrt(N)
    w0 = np.full(N, 1.0 / N, dtype=np.float64)

    Sigma_prior = np.eye(K) * 0.05
    Sigma_t1 = np.eye(K) * 0.02
    Sigma_bank = np.eye(K) * 0.001
    t2_boots = rng.normal(0.0, 0.03, size=(32, K))
    fam_alphas = rng.normal(0.0, 0.25, size=(5, K))

    bundle = UQReleaseBundle(
        psi_80=psi,
        w0=w0,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=Sigma_t1,
        sigma_alpha_bank=Sigma_bank,
        sigma_alpha_prior=Sigma_prior,
        heldin_family_alphas=fam_alphas,
        delta_eff=0.8,
    )

    # 1. d = 1 scalar observable: eta1_eff = tau0_eff = 0.0, zero spurious tau0=0.25 floor!
    num_1d = psi[:, 0:1]
    res_1d = bundle.evaluate_custom_observable(num_1d, pin_energy=False)
    assert res_1d.eta1_eff == 0.0
    assert res_1d.tau0_eff == 0.0
    np.testing.assert_allclose(res_1d.cov_t1, res_1d.cov_t1_pure + res_1d.cov_bank, rtol=1e-14, atol=1e-16)

    # Explicit override (0.25, 0.25) remains intact when passed!
    res_1d_ov = bundle.evaluate_custom_observable(num_1d, pin_energy=False, eta1=0.25, tau0=0.25)
    assert res_1d_ov.eta1_eff == 0.25 and res_1d_ov.tau0_eff == 0.25
    assert float(res_1d_ov.cov_t1[0, 0]) > float(res_1d.cov_t1[0, 0])

    # 2. Full-rank uncorrelated 3-D observables (r_eff = d = 3) -> eta1 = tau0 = 0 & exact linear sum rule!
    num_3d = psi[:, :3]
    res_3d = bundle.evaluate_custom_observable(num_3d, pin_energy=False)
    assert abs(res_3d.r_eff - 3.0) < 1e-12
    assert res_3d.eta1_eff == 0.0
    assert res_3d.tau0_eff == 0.0
    np.testing.assert_allclose(res_3d.cov_t1, res_3d.cov_t1_pure + res_3d.cov_bank, rtol=1e-13, atol=1e-15)
    # Sum rule: 1^T cov_t1 1 matches evaluating the d=1 sum observable directly!
    res_3d_sum = bundle.evaluate_custom_observable(np.sum(num_3d, axis=1, keepdims=True), pin_energy=False)
    ones3 = np.ones(3, dtype=np.float64)
    np.testing.assert_allclose(float(ones3 @ res_3d.cov_t1 @ ones3), float(res_3d_sum.cov_t1[0, 0]), rtol=1e-12, atol=1e-14)

    # 3. Correlated 2-bin (rho = 0.99) observable: lifts stiff difference variance while preserving sum & scale invariance!
    rho = 0.99
    # Construct two observables with correlation rho = 0.99 under cov_t1_pure = 0.02 * G @ G.T:
    # g0 = psi[:, 0], g1 = rho * psi[:, 0] + sqrt(1 - rho^2) * psi[:, 1]
    num_rho = np.column_stack([psi[:, 0], rho * psi[:, 0] + np.sqrt(1.0 - rho * rho) * psi[:, 1]])
    res_rho = bundle.evaluate_custom_observable(num_rho, pin_energy=False)
    assert res_rho.r_eff < 1.05
    assert 0.0 < res_rho.eta1_eff < 0.05  # strictly positive, far below legacy 0.25 over-shrinkage
    assert res_rho.tau0_eff > 0.0

    diff_vec = np.array([1.0, -1.0], dtype=np.float64)
    sum_vec = np.array([1.0, 1.0], dtype=np.float64)
    cov_raw_rho = res_rho.cov_t1_pure + res_rho.cov_bank
    var_diff_raw = float(diff_vec @ cov_raw_rho @ diff_vec)
    var_diff_ra = float(diff_vec @ res_rho.cov_t1 @ diff_vec)
    assert var_diff_ra > var_diff_raw * 1.05  # stiff difference contrast protected!

    # Compare sum variance preservation vs legacy hardcoded (0.25, 0.25)
    res_rho_legacy = bundle.evaluate_custom_observable(num_rho, pin_energy=False, eta1=0.25, tau0=0.25)
    var_sum_raw = float(sum_vec @ cov_raw_rho @ sum_vec)
    var_sum_ra = float(sum_vec @ res_rho.cov_t1 @ sum_vec)
    var_sum_leg = float(sum_vec @ res_rho_legacy.cov_t1 @ sum_vec)
    assert abs(var_sum_ra - var_sum_raw) / var_sum_raw < 0.01
    assert abs(var_sum_ra - var_sum_raw) < abs(var_sum_leg - var_sum_raw) * 0.10

    # Heterogeneous unit/scale invariance: scaling column 1 by 50x preserves (eta1_eff, tau0_eff, r_eff)
    num_rho_scaled = np.column_stack([num_rho[:, 0], 50.0 * num_rho[:, 1]])
    res_rho_sc = bundle.evaluate_custom_observable(num_rho_scaled, pin_energy=False, scale_factor=100.0)
    assert abs(res_rho_sc.eta1_eff - res_rho.eta1_eff) < 1e-12
    assert abs(res_rho_sc.tau0_eff - res_rho.tau0_eff) < 1e-12
    assert abs(res_rho_sc.r_eff - res_rho.r_eff) < 1e-12

    # 4. Legacy .npz without shrinkage_mode (having stored 0.25, 0.25 defaults) upgrades cleanly on load()
    legacy_path = tmp_path / "legacy_bundle.npz"
    np.savez(
        legacy_path,
        psi_80=psi.astype(np.float32),
        w0=w0,
        t2_boot_alphas=t2_boots,
        sigma_alpha_t1=Sigma_t1,
        sigma_alpha_bank=Sigma_bank,
        sigma_alpha_prior=Sigma_prior,
        heldin_family_alphas=fam_alphas,
        delta_eff=np.float64(0.8),
        beta2=np.float64(0.3991),
        eta1=np.float64(0.25),
        tau0=np.float64(0.25),
        ood_corr_shrink=np.float64(0.65),
        scale_prior_weight=np.float64(0.5),
    )
    loaded_legacy = UQReleaseBundle.load(legacy_path)
    assert loaded_legacy.eta1 is None and loaded_legacy.tau0 is None
    res_leg_1d = loaded_legacy.evaluate_custom_observable(num_1d, pin_energy=False)
    assert res_leg_1d.eta1_eff == 0.0 and res_leg_1d.tau0_eff == 0.0
