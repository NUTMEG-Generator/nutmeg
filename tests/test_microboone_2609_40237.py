"""Unit tests for MicroBooNE arXiv:2609.40237 observable operator & opaque-split Woodbury target builder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nutmeg.uq.microboone_2609_40237 import (
    N_BLOCKS,
    N_GLOBAL_BINS,
    PROTON_MASS_GEV,
    BNBFluxSpectrum,
    MicroBooNE260940237Operator,
    build_split_target_from_root,
    is_meson_pdg_array,
)

DATA_DIR = Path("data/experimental/microboone_2609_40237")
ROOT_PATH = DATA_DIR / "DataRelease.root"
BINS_PATH = DATA_DIR / "bin_definitions.json"
FLUX_PATH = DATA_DIR / "bnb_numu_flux_2402_19216.txt"


def _make_p4(px: float, py: float, pz: float, mass: float) -> list[float]:
    e = float(np.sqrt(px * px + py * py + pz * pz + mass * mass))
    return [e, px, py, pz]


def test_is_meson_pdg_array():
    pdgs = np.array(
        [13, -13, 11, 14, 22, 2212, 2112, 3122, 1000180400, 111, 211, -211, 321, -321, 130, 310, 221, 223, 411],
        dtype=np.int64,
    )
    expected = np.array(
        [False, False, False, False, False, False, False, False, False, True, True, True, True, True, True, True, True, True, True],
        dtype=bool,
    )
    np.testing.assert_array_equal(is_meson_pdg_array(pdgs), expected)


@pytest.mark.skipif(not FLUX_PATH.exists(), reason="BNB flux file not present")
def test_bnb_flux_spectrum_weights():
    flux = BNBFluxSpectrum.from_txt(FLUX_PATH)
    # Normalized density integrates to 1
    integral = float(np.sum(flux.flux_density * (flux.e_hi - flux.e_lo)))
    assert abs(integral - 1.0) < 1e-12
    e = np.array([0.10, 0.50, 0.80, 2.0, 9.5])
    w = flux.event_weights(e, source_mode="flat_sigma_weighted", e_lo_cut=0.2, e_hi_cut=9.0)
    assert w[0] == 0.0  # below 0.2 GeV support
    assert w[4] == 0.0  # above 9.0 GeV support
    assert w[1] > 0.0 and w[2] > w[3] > 0.0  # BNB peaks near ~0.7-0.8 GeV


@pytest.mark.skipif(not BINS_PATH.exists(), reason="bin_definitions.json not present")
def test_operator_signal_selection_partition_and_observables():
    op = MicroBooNE260940237Operator(BINS_PATH)
    rng = np.random.default_rng(20261201)

    # Construct a rich synthetic batch with:
    # - 1p, 2p, 3p, 4p, 5p valid signal events spanning full [0.25, 1.00] GeV/c & [-1, 1] opening angles
    # - boundary events (exact p=1.00, cos=1.0, cos=-1.0, high E_avail > 0.4 GeV overflow)
    # - rejected events: pi0 present, pi+ present, p_mu < 0.10, p_p1 > 1.00, p_p1 < 0.25, NC (no mu)
    n_valid = 400
    n_reject = 6
    n_tot = n_valid + n_reject
    max_slots = 8
    pdg = np.zeros((n_tot, max_slots), dtype=np.int64)
    p4 = np.zeros((n_tot, max_slots, 4), dtype=np.float64)
    mask = np.zeros((n_tot, max_slots), dtype=bool)
    weights = rng.uniform(0.5, 2.0, size=n_tot)

    for i in range(n_valid):
        # Muon along +z or random direction with p_mu in [0.15, 1.5]
        u_mu = rng.normal(size=3)
        u_mu /= np.linalg.norm(u_mu)
        pmu = rng.uniform(0.15, 1.5)
        pdg[i, 0] = 13
        p4[i, 0] = _make_p4(*(pmu * u_mu), 0.105658)
        mask[i, 0] = True

        # Draw 1..5 signal protons with leading proton in (0.25, 1.00]
        n_p = int((i % 5) + 1)
        p_moms = np.sort(rng.uniform(0.251, 0.999, size=n_p))[::-1]
        if i == 0:
            p_moms = np.array([1.000])  # exact upper edge
        for k in range(n_p):
            u_p = rng.normal(size=3)
            u_p /= np.linalg.norm(u_p)
            if i == 0:
                u_p = u_mu.copy()  # exact cos = +1.0
            elif i == 1 and k == 0:
                u_p = -u_mu.copy()  # exact cos = -1.0
            pdg[i, 1 + k] = 2212
            p4[i, 1 + k] = _make_p4(*(p_moms[k] * u_p), PROTON_MASS_GEV)
            mask[i, 1 + k] = True
        # Add a below-threshold proton (should NOT be counted in N_p or E_avail) + remnant nucleus + neutron
        if 1 + n_p < max_slots:
            pdg[i, 1 + n_p] = 2212
            p4[i, 1 + n_p] = _make_p4(0.0, 0.0, 0.15, PROTON_MASS_GEV)
            mask[i, 1 + n_p] = True
        if 2 + n_p < max_slots:
            pdg[i, 2 + n_p] = 1000170390  # remnant Cl-39
            p4[i, 2 + n_p] = _make_p4(0.0, 0.0, 0.1, 36.3)
            mask[i, 2 + n_p] = True

    # 6 rejected events
    # R0: pi0 meson
    r0 = n_valid
    pdg[r0, :3] = [13, 2212, 111]
    p4[r0, 0] = _make_p4(0, 0, 0.5, 0.105658)
    p4[r0, 1] = _make_p4(0, 0, 0.5, PROTON_MASS_GEV)
    p4[r0, 2] = _make_p4(0, 0, 0.2, 0.13497)
    mask[r0, :3] = True
    # R1: pi+ meson
    r1 = n_valid + 1
    pdg[r1, :3] = [13, 2212, 211]
    p4[r1, 0] = _make_p4(0, 0, 0.5, 0.105658)
    p4[r1, 1] = _make_p4(0, 0, 0.5, PROTON_MASS_GEV)
    p4[r1, 2] = _make_p4(0, 0, 0.2, 0.13957)
    mask[r1, :3] = True
    # R2: muon below 0.10 GeV/c
    r2 = n_valid + 2
    pdg[r2, :2] = [13, 2212]
    p4[r2, 0] = _make_p4(0, 0, 0.09, 0.105658)
    p4[r2, 1] = _make_p4(0, 0, 0.5, PROTON_MASS_GEV)
    mask[r2, :2] = True
    # R3: leading proton > 1.00 GeV/c (excluded even with subleading proton in range!)
    r3 = n_valid + 3
    pdg[r3, :3] = [13, 2212, 2212]
    p4[r3, 0] = _make_p4(0, 0, 0.5, 0.105658)
    p4[r3, 1] = _make_p4(0, 0, 1.05, PROTON_MASS_GEV)
    p4[r3, 2] = _make_p4(0, 0, 0.50, PROTON_MASS_GEV)
    mask[r3, :3] = True
    # R4: only below-threshold proton (0p)
    r4 = n_valid + 4
    pdg[r4, :2] = [13, 2212]
    p4[r4, 0] = _make_p4(0, 0, 0.5, 0.105658)
    p4[r4, 1] = _make_p4(0, 0, 0.20, PROTON_MASS_GEV)
    mask[r4, :2] = True
    # R5: NC (nu_mu instead of mu-)
    r5 = n_valid + 5
    pdg[r5, :2] = [14, 2212]
    p4[r5, 0] = _make_p4(0, 0, 0.5, 0.0)
    p4[r5, 1] = _make_p4(0, 0, 0.5, PROTON_MASS_GEV)
    mask[r5, :2] = True

    res = op.evaluate_events(pdg, p4, mask, weights=weights)
    assert res.n_signal == n_valid
    assert not np.any(res.signal_mask[n_valid:])
    assert np.all(res.signal_mask[:n_valid])

    # Every one of the 11 blocks must sum to exact 1.0 in p_true_183!
    for b in range(1, N_BLOCKS + 1):
        b_idx = [entry["global_bin"] for entry in op.bins_by_block[b]]
        assert abs(float(np.sum(res.p_true_183[b_idx])) - 1.0) < 1e-14

    # Sparse indicator reproduces counts_183 identically
    ind = res.sparse_indicator()
    assert ind.shape == (n_valid, N_GLOBAL_BINS)
    assert ind.nnz == n_valid * N_BLOCKS
    counts_check = np.asarray(ind.T @ res.signal_weights).reshape(-1)
    np.testing.assert_allclose(counts_check, res.counts_183, rtol=1e-13, atol=1e-14)

    # Kish truth covariance is symmetric PSD and vanishes on block-sum vectors
    cov_k = res.kish_truth_cov()
    ev_k = np.linalg.eigvalsh(cov_k)
    assert ev_k[0] >= -1e-14
    for b in range(1, N_BLOCKS + 1):
        e_b = np.zeros(N_GLOBAL_BINS)
        for entry in op.bins_by_block[b]:
            e_b[entry["global_bin"]] = 1.0
        assert abs(float(e_b @ cov_k @ e_b)) < 1e-15


@pytest.mark.skipif(not ROOT_PATH.exists(), reason="DataRelease.root not present")
def test_split_targets_exact_jacobian_woodbury_and_roundtrip(tmp_path: Path):
    tgt_a_tr = build_split_target_from_root(ROOT_PATH, split_name="split_a_train")
    tgt_a_ho = build_split_target_from_root(ROOT_PATH, split_name="split_a_holdout")
    tgt_full = build_split_target_from_root(ROOT_PATH, split_name="full")

    assert tgt_a_tr.ndof == 93
    assert tgt_a_ho.ndof == 54
    assert tgt_full.ndof == 144

    # Published generator shape chi2 anchors
    assert abs(tgt_full.generator_chi2_exact["Hist_MicroBooNE_Tune"] - 213.34) < 0.1
    assert abs(tgt_a_tr.generator_chi2_exact["Hist_MicroBooNE_Tune"] - 153.4) < 0.2
    assert abs(tgt_a_ho.generator_chi2_exact["Hist_MicroBooNE_Tune"] - 116.7) < 0.2

    # Woodbury identity accuracy
    assert tgt_a_tr.woodbury_reg.woodbury_rel_err < 1e-9
    assert tgt_a_ho.woodbury_reg.woodbury_rel_err < 1e-9
    assert abs(tgt_a_tr.null_eigenvalue_ratio) < 1e-12

    # Analytical Jacobian d(y_shape)/d(p_true_sub) vs centered finite differences
    rng = np.random.default_rng(42)
    p_true = rng.uniform(0.01, 0.2, size=N_GLOBAL_BINS)
    jac = tgt_a_tr.truth_probs_jacobian(p_true)
    eps = 1e-7
    jac_fd = np.zeros_like(jac)
    for j_col, gbin in enumerate(tgt_a_tr.bin_indices):
        p_plus = p_true.copy()
        p_minus = p_true.copy()
        p_plus[gbin] += eps
        p_minus[gbin] -= eps
        jac_fd[:, j_col] = (tgt_a_tr.project_truth_probs(p_plus) - tgt_a_tr.project_truth_probs(p_minus)) / (2.0 * eps)
    np.testing.assert_allclose(jac, jac_fd, rtol=1e-6, atol=1e-9)

    # Scale invariance: multiplying p_true by any positive constant leaves y_shape unchanged
    y1 = tgt_a_tr.project_truth_probs(p_true)
    y2 = tgt_a_tr.project_truth_probs(7.35 * p_true)
    np.testing.assert_allclose(y1, y2, rtol=1e-13, atol=1e-14)

    # Save & load NPZ contract check (woodbury_gn93 keys present)
    npz_path = tgt_a_tr.save_npz(tmp_path / "split_a_train.npz")
    z = np.load(npz_path, allow_pickle=True)
    for key in (
        "y_data",
        "c_tot_shape",
        "c_stat_shape",
        "c_syst_shape",
        "woodbury_c_base",
        "woodbury_j_det",
        "woodbury_w_wood",
        "woodbury_nu_op",
        "woodbury_mode",
        "generator_y_shape",
    ):
        assert key in z.files, f"Missing key {key}"
    assert str(z["woodbury_mode"]) == "opaque_split"




def test_external_2402_indicators_and_shape_jacobian():
    """Verify exact bin indicators and Ac+shape-normalization Jacobian on all 7 1D blocks of 2402.19216."""
    from nutmeg.uq.microboone_2402_19216 import BLOCKS_1D, MicroBooNE240219216Evaluator

    d2402 = Path(__file__).resolve().parents[1] / "data" / "experimental" / "microboone_2402_19216"
    if not all((d2402 / name).exists() for name in ("xs.txt", "cov.txt", "Ac.txt")):
        pytest.skip("MicroBooNE 2402.19216 full release files (xs.txt, cov.txt, Ac.txt) not present")

    ev = MicroBooNE240219216Evaluator.load(d2402)
    rng = np.random.default_rng(20261201)
    n_ev = 512
    pdg = np.zeros((n_ev, 4), dtype=np.int64)
    p4 = np.zeros((n_ev, 4, 4), dtype=np.float64)
    mask = np.zeros((n_ev, 4), dtype=bool)

    # Generate synthetic CC nu_mu events covering 0p, 1p, 2p, 3p and all kinematic ranges
    for i in range(n_ev):
        # 80% CC (mu^-), 20% NC
        if i % 5 == 0:
            pdg[i, 0] = 14
            p4[i, 0] = [0.6, 0.0, 0.0, 0.6]
            mask[i, 0] = True
            continue
        p_mu = rng.uniform(0.15, 2.2)
        c_mu = rng.uniform(-0.98, 0.99)
        s_mu = np.sqrt(max(1.0 - c_mu * c_mu, 0.0))
        phi = rng.uniform(0.0, 2.0 * np.pi)
        e_mu = np.sqrt(p_mu * p_mu + 0.10566 ** 2)
        pdg[i, 0] = 13
        p4[i, 0] = [e_mu, p_mu * s_mu * np.cos(phi), p_mu * s_mu * np.sin(phi), p_mu * c_mu]
        mask[i, 0] = True

        n_p = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.45, 0.20, 0.10]))
        for k in range(n_p):
            kp = rng.uniform(0.01, 0.60)
            e_p = kp + 0.93827208816
            pp = np.sqrt(max(e_p * e_p - 0.93827208816 ** 2, 0.0))
            c_p = rng.uniform(-0.98, 0.99)
            s_p = np.sqrt(max(1.0 - c_p * c_p, 0.0))
            phip = rng.uniform(0.0, 2.0 * np.pi)
            pdg[i, 1 + k] = 2212
            p4[i, 1 + k] = [e_p, pp * s_p * np.cos(phip), pp * s_p * np.sin(phip), pp * c_p]
            mask[i, 1 + k] = True

    ref = ev.evaluate_events(pdg, p4, mask)
    inds = ev.event_bin_indicators(pdg, p4, mask)

    eps = 1e-6
    for bname in BLOCKS_1D:
        raw = inds[bname]["raw"]
        p_hat, j_ana = ev.shape_probs_and_jacobian(bname, raw)
        p_ref = np.asarray(ref[bname]["p_shape"], dtype=np.float64)
        np.testing.assert_allclose(p_hat, p_ref, atol=1e-13, rtol=1e-12)
        # Zero-sum tangent space invariant: column sums of dp_shape/dr vanish identically
        np.testing.assert_allclose(np.sum(j_ana, axis=0), 0.0, atol=1e-13)
        # Central finite-difference Jacobian verification
        j_fd = np.zeros_like(j_ana)
        for col in range(raw.size):
            r_p = raw.copy()
            r_m = raw.copy()
            r_p[col] += eps
            r_m[col] -= eps
            p_p, _ = ev.shape_probs_and_jacobian(bname, r_p)
            p_m, _ = ev.shape_probs_and_jacobian(bname, r_m)
            j_fd[:, col] = (p_p - p_m) / (2.0 * eps)
        np.testing.assert_allclose(j_ana, j_fd, atol=1e-7, rtol=1e-6)


def _load_pipeline_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "m2mc_pipe_p0p1",
        Path(__file__).resolve().parents[1] / "scripts" / "microboone_2609_40237_m2mc_pipeline.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod






def test_external_2402_joint_correlated_and_physics_guardrails():
    """Verify exact cov.txt-correlated 5-block joint shape chi2 (90 DoF) and physics guardrails."""
    from nutmeg.uq.microboone_2402_19216 import (
        NON_REDUNDANT_1D_BLOCKS,
        MicroBooNE240219216Evaluator,
        evaluate_physics_guardrails,
    )

    d2402 = Path(__file__).resolve().parents[1] / "data" / "experimental" / "microboone_2402_19216"
    if not all((d2402 / name).exists() for name in ("xs.txt", "cov.txt", "Ac.txt")):
        pytest.skip("MicroBooNE 2402.19216 full release files (xs.txt, cov.txt, Ac.txt) not present")

    ev = MicroBooNE240219216Evaluator.load(d2402)
    j_op = ev.joint_shape_operator(NON_REDUNDANT_1D_BLOCKS)
    assert int(j_op["d_hat_joint"].size) == 95
    assert j_op["ndof_joint"] == 90
    assert j_op["n_null_dropped"] == 5

    ub_j = ev.evaluate_ub_tune_joint()
    assert ub_j["ndof"] == 90
    assert abs(ub_j["chi2_joint_shape"] - 82.23) < 0.15

    # Synthetic physics guardrails check: 1 NC, 1 CC0pi0p, 1 CC0piNp, 1 CC1pi+, 1 CC1pi-, 1 CC1pi0, 1 CCmultipi
    pdg = np.zeros((7, 5), dtype=np.int64)
    p4 = np.zeros((7, 5, 4), dtype=np.float64)
    mask = np.zeros((7, 5), dtype=bool)
    init_p4 = np.zeros((7, 2, 4), dtype=np.float64)
    init_p4[:, 0, 0] = np.array([0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])

    # 0: NC
    pdg[0, 0] = 14; p4[0, 0] = [0.4, 0, 0, 0.4]; mask[0, 0] = True
    # 1: CC0pi 0p (proton below threshold)
    pdg[1, :2] = [13, 2212]; p4[1, 0] = [0.5, 0, 0, 0.48]; p4[1, 1] = [0.95, 0, 0, 0.15]; mask[1, :2] = True
    # 2: CC0pi Np (proton above 35 MeV KE)
    pdg[2, :2] = [13, 2212]; p4[2, 0] = [0.6, 0, 0, 0.59]; p4[2, 1] = [1.10, 0, 0, 0.57]; mask[2, :2] = True
    # 3: CC1pi+
    pdg[3, :2] = [13, 211]; p4[3, 0] = [0.6, 0, 0, 0.59]; p4[3, 1] = [0.3, 0, 0, 0.26]; mask[3, :2] = True
    # 4: CC1pi-
    pdg[4, :2] = [13, -211]; p4[4, 0] = [0.6, 0, 0, 0.59]; p4[4, 1] = [0.3, 0, 0, 0.26]; mask[4, :2] = True
    # 5: CC1pi0
    pdg[5, :2] = [13, 111]; p4[5, 0] = [0.6, 0, 0, 0.59]; p4[5, 1] = [0.3, 0, 0, 0.26]; mask[5, :2] = True
    # 6: CC multi-pi
    pdg[6, :3] = [13, 211, 111]; p4[6, 0] = [0.6, 0, 0, 0.59]; p4[6, 1] = [0.3, 0, 0, 0.26]; p4[6, 2] = [0.25, 0, 0, 0.21]; mask[6, :3] = True

    g = evaluate_physics_guardrails(pdg, p4, mask, initial_p4=init_p4)
    assert g["n_events"] == 7
    assert abs(g["cc_frac"] - 6.0 / 7.0) < 1e-12
    assert abs(g["nc_frac"] - 1.0 / 7.0) < 1e-12
    assert abs(g["cc0pi_frac"] - 2.0 / 7.0) < 1e-12
    assert abs(g["cc0pi_np_frac"] - 1.0 / 7.0) < 1e-12
    assert abs(g["cc1pip_frac"] - 1.0 / 7.0) < 1e-12
    assert abs(g["cc1pim_frac"] - 1.0 / 7.0) < 1e-12
    assert abs(g["cc1pi0_frac"] - 1.0 / 7.0) < 1e-12
    assert abs(g["cc_multipi_frac"] - 1.0 / 7.0) < 1e-12
    assert abs(g["np_frac_cc"] - 1.0 / 6.0) < 1e-12
    assert abs(g["e_nu_mean"] - 1.0) < 1e-12


@pytest.mark.skipif(not ROOT_PATH.exists(), reason="DataRelease.root not present")
def test_real_v25_ood_gate_in_prior_vs_ood():
    """Verify _run_real_v25_ood_gate returns delta_eff=0 on null residuals and delta_eff>0 on OOD residuals."""
    mod = _load_pipeline_module()
    op = MicroBooNE260940237Operator(BINS_PATH)
    tgt = build_split_target_from_root(ROOT_PATH, split_name="split_a_train")
    z_tr = {
        "y_data": tgt.y_data,
        "c_tot_shape": tgt.c_tot_shape,
        "c_stat_shape": tgt.c_stat_shape,
        "bin_indices": tgt.bin_indices,
        "blocks": np.asarray(tgt.blocks, dtype=np.int64),
        "t_map": tgt.t_map,
        "ac_sub": tgt.ac_sub,
        "u_sub": tgt.u_sub,
        "vr_sub": tgt.vr_sub,
        "c_norm": tgt.c_norm,
        "q_shape": tgt.q_shape,
    }
    p_unif = np.ones(N_GLOBAL_BINS, dtype=np.float64) / 20.0
    ndof = int(tgt.y_data.size)
    j_f = np.zeros((ndof, 4), dtype=np.float64)
    a_t2 = np.zeros((4, ndof), dtype=np.float64)

    res_null = mod._run_real_v25_ood_gate(
        z_tr=z_tr, op=op, p_cent_183=p_unif, r_data_tr=np.zeros(ndof),
        j_f=j_f, a_t2=a_t2, n_boot=64, delta0=None, seed=11,
    )
    assert res_null["syst_profiled"] is True
    assert res_null["c_phys_boot_mean"] < 0.25  # un-blinded after C_syst profiling!
    assert not res_null["stat_gate_triggered"]
    assert res_null["delta_eff"] == 0.0

    # Large physics OOD residual (flat uniform shape vs real MicroBooNE data -> non-systematic shape misfit!)
    y_unif = mod.project_truth_probs_npz(z_tr, p_unif)
    r_ood = tgt.y_data - y_unif
    res_ood = mod._run_real_v25_ood_gate(
        z_tr=z_tr, op=op, p_cent_183=p_unif, r_data_tr=r_ood,
        j_f=j_f, a_t2=a_t2, n_boot=64, delta0=None, seed=11,
    )
    assert res_ood["stat_gate_triggered"]
    assert res_ood["d_phys"] > res_ood["delta0"]
    assert res_ood["delta_eff"] > 0.0








def test_calibrate_beta2_loo_worlds_returns_valid_logfo_beta2():
    """Verify _calibrate_beta2_loo_worlds uses consistent W_phys d_phys on both fallback and active LOO paths."""
    if not ROOT_PATH.exists():
        pytest.skip("MicroBooNE ROOT release not staged locally")
    mod = _load_pipeline_module()
    op = MicroBooNE260940237Operator(BINS_PATH)
    tgt_tr = build_split_target_from_root(ROOT_PATH, split_name="split_b_train")
    tgt_ho = build_split_target_from_root(ROOT_PATH, split_name="split_b_holdout")
    z_tr = {
        "y_data": tgt_tr.y_data,
        "c_tot_shape": tgt_tr.c_tot_shape,
        "c_stat_shape": tgt_tr.c_stat_shape,
        "bin_indices": tgt_tr.bin_indices,
        "blocks": np.asarray(tgt_tr.blocks, dtype=np.int64),
        "t_map": tgt_tr.t_map,
        "ac_sub": tgt_tr.ac_sub,
        "u_sub": tgt_tr.u_sub,
        "vr_sub": tgt_tr.vr_sub,
        "c_norm": tgt_tr.c_norm,
        "q_shape": tgt_tr.q_shape,
    }
    rng = np.random.default_rng(77)
    n_w = 11
    n_tr = int(tgt_tr.y_data.size)
    n_ho = int(tgt_ho.y_data.size)
    ev_tr, vec_tr = np.linalg.eigh(tgt_tr.c_tot_shape)
    ev_ho, vec_ho = np.linalg.eigh(tgt_ho.c_tot_shape)
    p_w_183 = np.full((n_w, 183), 1.0 / 183.0, dtype=np.float64)
    w_ske = np.full(n_w, 1.0 / n_w, dtype=np.float64)
    j_f = np.zeros((n_tr, 4), dtype=np.float64)
    a_t2 = np.zeros((4, n_tr), dtype=np.float64)
    j_g = np.zeros((n_ho, 4), dtype=np.float64)

    # 1. Small/in-prior dispersion (< 3 worlds exceed min_delta_cal=0.40 in W_phys): honest fallback to 0.50
    y_small_tr = tgt_tr.y_data[None, :] + (0.05 * rng.normal(size=(n_w, n_tr)) * np.sqrt(np.maximum(ev_tr, 1e-18))[None, :]) @ vec_tr.T
    y_small_ho = tgt_ho.y_data[None, :] + (0.05 * rng.normal(size=(n_w, n_ho)) * np.sqrt(np.maximum(ev_ho, 1e-18))[None, :]) @ vec_ho.T
    beta2_fb, src_fb = mod._calibrate_beta2_loo_worlds(
        z_tr=z_tr,
        op=op,
        p_worlds_183=p_w_183,
        y_w_tr=y_small_tr,
        y_w_target=y_small_ho,
        c_exp_target=tgt_ho.c_tot_shape,
        w_ske=w_ske,
        j_f=j_f,
        a_t2=a_t2,
        j_g=j_g,
        delta0=0.25,
    )
    assert src_fb == "fallback_insufficient_ood_worlds"
    assert abs(beta2_fb - 0.50) < 1e-12

    # 2. Large non-systematic shape dispersion (>= 4 worlds clearly OOD in W_phys): active LOO logfo calibration
    scales = np.array([0.4, 0.5, 0.6, 8.0, 10.0, 0.7, 9.0, 11.0, 0.8, 0.6, 0.5], dtype=np.float64)
    y_w_tr = tgt_tr.y_data[None, :] + ((rng.normal(size=(n_w, n_tr)) * scales[:, None]) * np.sqrt(np.maximum(ev_tr, 1e-18))[None, :]) @ vec_tr.T
    y_w_ho = tgt_ho.y_data[None, :] + ((rng.normal(size=(n_w, n_ho)) * scales[:, None]) * np.sqrt(np.maximum(ev_ho, 1e-18))[None, :]) @ vec_ho.T
    beta2, src = mod._calibrate_beta2_loo_worlds(
        z_tr=z_tr,
        op=op,
        p_worlds_183=p_w_183,
        y_w_tr=y_w_tr,
        y_w_target=y_w_ho,
        c_exp_target=tgt_ho.c_tot_shape,
        w_ske=w_ske,
        j_f=j_f,
        a_t2=a_t2,
        j_g=j_g,
        delta0=0.25,
    )
    assert src == "loo_calibrate_term2_logfo"
    assert 0.10 <= beta2 <= 1.50


def test_block1_quotient_rule_projection_annihilates_block1_sum_variation():
    """Verify exact Block-1 normalization quotient-rule Jacobian satisfies 1_B1^T (P_B1 J) == 0."""
    rng = np.random.default_rng(1234)
    s_norm = 4.25
    y_raw = rng.uniform(0.05, 0.5, size=N_GLOBAL_BINS)
    scale = s_norm / float(np.sum(y_raw[:27]))
    y_phys = y_raw * scale
    e_b1 = np.zeros(N_GLOBAL_BINS, dtype=np.float64)
    e_b1[:27] = 1.0
    p_quot = np.eye(N_GLOBAL_BINS, dtype=np.float64) - np.outer(y_phys / s_norm, e_b1)

    j_raw = rng.normal(size=(N_GLOBAL_BINS, 16))
    j_phys = p_quot @ (j_raw * scale)
    assert float(np.max(np.abs(e_b1 @ j_phys))) < 1e-13

    # Exact finite-difference check against _norm_183(y_raw + eps * v)
    v = rng.normal(size=N_GLOBAL_BINS)
    eps = 1e-7
    f_p = (y_raw + eps * v) * (s_norm / float(np.sum((y_raw + eps * v)[:27])))
    f_m = (y_raw - eps * v) * (s_norm / float(np.sum((y_raw - eps * v)[:27])))
    fd = (f_p - f_m) / (2.0 * eps)
    np.testing.assert_allclose(p_quot @ (v * scale), fd, rtol=1e-7, atol=1e-9)

