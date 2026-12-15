"""Unit and integration tests for external CH experiment evaluation & cross-experiment UQ primitives."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from nutmeg.experiments import (
    C12_PER_NUCLEON_FROM_C12,
    CH_PER_NUCLEON_FROM_C12,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
)
from nutmeg.experiments.kinematics import (
    MINERVA_C12_EXCITATION_B_GEV,
    MINERVA_C12_MA_GEV,
    MINERVA_C12_MAPRIME_GEV,
    MUON_MASS_GEV,
    MUON_PDG,
    PROTON_MASS_GEV,
    PROTON_PDG,
    compute_stv_kinematics,
)
from nutmeg.experiments.minerva import (
    MINERvALESTVEvaluator,
    select_minerva_le_stv,
    verify_nu14_p_cc0pi_null_signal,
)
from nutmeg.experiments.t2k import (
    T2KND280STVEvaluator,
    select_t2k_nd280_stv,
)
from nutmeg.uq.linalg import compute_shared_event_kish_cov, corr_spd_projection
from nutmeg.uq.rate_flux import (
    BLogSplineRateModel,
    BNBFluxSpectrum,
    ExternalFluxSpectrum,
    clip_bnb_flux_support,
    compute_same_beamline_transfer_cov,
    interpolate_ar40_spline_delta_to_grid,
)
from nutmeg.uq.tension import (
    ExperimentBlockSpec,
    MultiExperimentRateShapeTarget,
    compute_dataset_tension_diagnostic,
    compute_shape_subspace_v25_t1_cov,
    inflate_t1_cov_for_tension,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
T2K_DIR = REPO_ROOT / "data/experimental/t2k_nd280_cc0pi_stv_2018"
MINERVA_DIR = REPO_ROOT / "data/experimental/minerva_le_cc0pi_ch"


def _p4(px: float, py: float, pz: float, mass: float) -> np.ndarray:
    e = math.sqrt(px * px + py * py + pz * pz + mass * mass)
    return np.array([e, px, py, pz], dtype=np.float64)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Archived Release Loading, SHA256 Manifest, Bundled Parity & SPD Checks
# ---------------------------------------------------------------------------
def test_t2k_release_manifest_sha256_and_spd():
    manifest = json.loads((T2K_DIR / "manifest.json").read_text(encoding="utf-8"))
    files_sec = manifest["files"]
    assert len(files_sec) >= 9
    for fname, meta in files_sec.items():
        fpath = T2K_DIR / fname
        assert fpath.exists(), f"Missing archived T2K file {fname}"
        assert _sha256(fpath) == meta["sha256"], f"SHA256 mismatch for T2K {fname}"

    for variant in ("unregularized", "regularized"):
        ev = T2KND280STVEvaluator.load(T2K_DIR, variant=variant)
        ev_bundled = T2KND280STVEvaluator.from_bundled(variant=variant)
        assert ev.observable_names == ("dpt", "dat", "dphit")
        assert ev.per_nucleon_scale == pytest.approx(1.0 / 13.0, rel=1e-15)
        integrals = []
        for on in ev.observable_names:
            obs = ev.observable(on)
            obs_b = ev_bundled.observable(on)
            np.testing.assert_allclose(obs_b.y_data_1e38, obs.y_data_1e38, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(obs_b.cov_tot_1e38, obs.cov_tot_1e38, rtol=0.0, atol=1e-15)
            assert obs.n_bins == 8
            assert obs.ndof == 8
            assert obs.n_null_dropped == 0
            assert float(np.min(obs.corr_eigvals)) > 0.10
            assert float(obs.min_eig_c_proj) > 0.0
            assert np.allclose(obs.cov_tot_1e38, obs.cov_tot_1e38.T, atol=1e-15)
            sc0 = obs.score_prediction(obs.y_data_1e38)
            assert sc0["chi2"] == pytest.approx(0.0, abs=1e-14)
            integrals.append(float(np.sum(obs.y_data_1e38 * obs.widths)))
        assert all(0.12 < x < 0.15 for x in integrals)


def test_minerva_release_manifest_sha256_and_spd():
    manifest = json.loads((MINERVA_DIR / "manifest.json").read_text(encoding="utf-8"))
    files_sec = manifest["files"]
    assert len(files_sec) >= 4
    for fname, meta in files_sec.items():
        fpath = MINERVA_DIR / fname
        assert fpath.exists(), f"Missing archived MINERvA file {fname}"
        assert _sha256(fpath) == meta["sha256"], f"SHA256 mismatch for MINERvA {fname}"

    ev_p = MINERvALESTVEvaluator.load(MINERVA_DIR, release_variant="prd101_updated")
    ev_pb = MINERvALESTVEvaluator.from_bundled(release_variant="prd101_updated")
    assert set(ev_p.observable_names) == {"dpt", "dalphat", "dphit", "pn", "dpTx", "dpTy"}
    expected_bins = {"dpt": 24, "dalphat": 12, "dphit": 23, "pn": 24, "dpTx": 32, "dpTy": 33}
    integrals = []
    for on, nb in expected_bins.items():
        obs = ev_p.observable(on)
        obs_b = ev_pb.observable(on)
        np.testing.assert_allclose(obs_b.y_data_1e38, obs.y_data_1e38, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(obs_b.cov_tot_1e38, obs.cov_tot_1e38, rtol=0.0, atol=1e-15)
        assert obs.n_bins == nb
        assert obs.ndof == nb
        assert obs.n_null_dropped == 0
        assert float(np.min(obs.corr_eigvals)) > 5e-3
        assert obs.err_stat_1e38 is not None
        assert np.all(obs.err_tot_1e38 >= obs.err_stat_1e38 - 1e-12)
        integrals.append(float(np.sum(obs.y_data_1e38 * obs.widths)))
    assert all(0.180 < x < 0.190 for x in integrals)

    ev_o = MINERvALESTVEvaluator.load(MINERVA_DIR, release_variant="prl121_original")
    assert ev_o.observable_names == ("dpt", "dalphat", "dphit", "pn")
    for on in ("dpt", "dalphat", "dphit", "pn"):
        obs = ev_o.observable(on)
        assert obs.n_bins == expected_bins[on]
        assert float(np.min(obs.corr_eigvals)) > 4e-3


def test_corr_spd_projection_rank_deficient_handling():
    u = np.array([[1.0, 0.0], [-0.5, 0.8660254], [-0.5, -0.8660254]])
    scales = np.array([1.0, 2.5, 0.4])
    cov = np.diag(scales) @ (u @ u.T) @ np.diag(scales)
    proj = corr_spd_projection(cov, corr_eig_tol=1e-10)
    assert proj["ndof"] == 2
    assert proj["n_null_dropped"] == 1
    assert proj["q_proj"].shape == (3, 2)
    assert proj["c_proj"].shape == (2, 2)
    assert float(proj["min_eig_c_proj"]) > 0.0


# ---------------------------------------------------------------------------
# 2. Flux Loading, [0.2, 9.0) Support Truncation & Sub-Binning Invariance
# ---------------------------------------------------------------------------
def test_flux_support_truncation_and_subdivision_invariance():
    fl_t2k = ExternalFluxSpectrum.load_t2k_2016(T2K_DIR)
    tr_t2k = fl_t2k.to_truncation_dict()
    assert (
        tr_t2k["phi_frac_lt_support"]
        + tr_t2k["phi_frac_in_support"]
        + tr_t2k["phi_frac_ge_support"]
        == pytest.approx(1.0, rel=1e-14, abs=1e-14)
    )
    assert np.all(fl_t2k.e_lo >= MODEL_E_MIN_GEV - 1e-12)
    assert np.all(fl_t2k.e_hi <= MODEL_E_MAX_GEV + 1e-12)
    assert tr_t2k["phi_frac_in_support"] == pytest.approx(0.975015, abs=1e-4)
    assert np.sum(fl_t2k.phi_over_phi_tot) == pytest.approx(tr_t2k["phi_frac_in_support"], rel=1e-14)
    assert np.sum(fl_t2k.phi_over_phi_support) == pytest.approx(1.0, rel=1e-14)

    fl_min_raw = ExternalFluxSpectrum.load_minerva_le_2016(MINERVA_DIR, subdivide_gev=None)
    fl_min_sub = ExternalFluxSpectrum.load_minerva_le_2016(MINERVA_DIR, subdivide_gev=0.1)
    assert fl_min_sub.phi_total_full == pytest.approx(fl_min_raw.phi_total_full, rel=1e-15)
    assert fl_min_sub.phi_frac_in_support == pytest.approx(fl_min_raw.phi_frac_in_support, rel=1e-15)
    assert fl_min_sub.phi_frac_lt_support == pytest.approx(fl_min_raw.phi_frac_lt_support, rel=1e-15)
    assert fl_min_sub.phi_frac_ge_support == pytest.approx(fl_min_raw.phi_frac_ge_support, rel=1e-15)
    assert (
        fl_min_sub.phi_frac_lt_support
        + fl_min_sub.phi_frac_in_support
        + fl_min_sub.phi_frac_ge_support
        == pytest.approx(1.0, rel=1e-14, abs=1e-14)
    )
    assert float(np.max(fl_min_sub.e_hi)) <= MODEL_E_MAX_GEV + 1e-12
    assert float(np.min(fl_min_sub.e_lo)) >= MODEL_E_MIN_GEV - 1e-12
    assert int(fl_min_sub.e_mid.size) == 88


# ---------------------------------------------------------------------------
# 3. Analytic STV Kinematics & Exact NUISANCE pn Formula
# ---------------------------------------------------------------------------
def test_analytic_stv_kinematics_exact():
    mu0 = _p4(0.4, 0.0, 1.8, MUON_MASS_GEV)
    pr0 = _p4(-0.4, 0.0, 0.7, PROTON_MASS_GEV)
    mu1 = _p4(0.5, 0.0, 2.0, MUON_MASS_GEV)
    pr1 = _p4(-0.3, 0.0, 0.6, PROTON_MASS_GEV)
    mu2 = _p4(0.4, 0.0, 2.2, MUON_MASS_GEV)
    pr2 = _p4(0.0, 0.3, 0.8, PROTON_MASS_GEV)
    mu3 = _p4(0.0, 0.0, 2.0, MUON_MASS_GEV)
    pr3 = _p4(0.2, 0.1, 0.7, PROTON_MASS_GEV)

    mu_p4 = np.stack([mu0, mu1, mu2, mu3], axis=0)
    pr_p4 = np.stack([pr0, pr1, pr2, pr3], axis=0)
    kin = compute_stv_kinematics(mu_p4, pr_p4)

    for v in kin.values():
        assert np.all(np.isfinite(v))

    assert kin["dpt"][0] == pytest.approx(0.0, abs=1e-14)
    assert kin["dphit_rad"][0] == pytest.approx(0.0, abs=1e-12)

    assert kin["dpt"][1] == pytest.approx(0.2, abs=1e-14)
    assert kin["dalphat_rad"][1] == pytest.approx(math.pi, abs=1e-12)
    assert kin["dalphat_deg"][1] == pytest.approx(180.0, abs=1e-10)
    assert kin["dphit_rad"][1] == pytest.approx(0.0, abs=1e-12)
    assert kin["dpTy"][1] == pytest.approx(-0.2, abs=1e-12)

    assert kin["dpt"][2] == pytest.approx(0.5, abs=1e-14)
    assert kin["dalphat_rad"][2] == pytest.approx(math.acos(-0.8), abs=1e-12)
    assert kin["dphit_deg"][2] == pytest.approx(90.0, abs=1e-11)
    assert kin["dpTy"][2] == pytest.approx(-0.4, abs=1e-12)
    assert kin["dpTx"][2] ** 2 + kin["dpTy"][2] ** 2 == pytest.approx(kin["dpt"][2] ** 2, rel=1e-13)
    assert abs(kin["dpTx"][2]) == pytest.approx(0.3, abs=1e-12)

    r_val = MINERVA_C12_MA_GEV + mu2[3] + pr2[3] - mu2[0] - pr2[0]
    dpl_expected = 0.5 * r_val - (MINERVA_C12_MAPRIME_GEV**2 + kin["dpt"][2] ** 2) / (2.0 * r_val)
    pn_expected = math.sqrt(kin["dpt"][2] ** 2 + dpl_expected**2)
    assert kin["dpl"][2] == pytest.approx(dpl_expected, rel=1e-13)
    assert kin["pn"][2] == pytest.approx(pn_expected, rel=1e-13)
    assert MINERVA_C12_EXCITATION_B_GEV == pytest.approx(0.02713, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Exact T2K vs MINERvA Selection Rules & Multi-Proton Distinction
# ---------------------------------------------------------------------------
def test_t2k_vs_minerva_selection_and_multiproton_rule():
    def _vec_from_p_theta(p: float, theta_deg: float, phi_deg: float, mass: float) -> np.ndarray:
        th = math.radians(theta_deg)
        ph = math.radians(phi_deg)
        return _p4(p * math.sin(th) * math.cos(ph), p * math.sin(th) * math.sin(ph), p * math.cos(th), mass)

    pdg = np.zeros((6, 4), dtype=np.int64)
    p4 = np.zeros((6, 4, 4), dtype=np.float64)
    mask = np.zeros((6, 4), dtype=bool)

    pdg[0, :2] = [MUON_PDG, PROTON_PDG]
    p4[0, 0] = _vec_from_p_theta(2.0, 10.0, 0.0, MUON_MASS_GEV)
    p4[0, 1] = _vec_from_p_theta(0.7, 30.0, 180.0, PROTON_MASS_GEV)
    mask[0, :2] = True

    pdg[1, :2] = [MUON_PDG, PROTON_PDG]
    p4[1, 0] = _vec_from_p_theta(0.6, 45.0, 0.0, MUON_MASS_GEV)
    p4[1, 1] = _vec_from_p_theta(0.65, 35.0, 160.0, PROTON_MASS_GEV)
    mask[1, :2] = True

    pdg[2, :2] = [MUON_PDG, PROTON_PDG]
    p4[2, 0] = _vec_from_p_theta(2.5, 10.0, 0.0, MUON_MASS_GEV)
    p4[2, 1] = _vec_from_p_theta(1.1, 25.0, 170.0, PROTON_MASS_GEV)
    mask[2, :2] = True

    pdg[3, :3] = [MUON_PDG, PROTON_PDG, PROTON_PDG]
    p4[3, 0] = _vec_from_p_theta(2.5, 8.0, 0.0, MUON_MASS_GEV)
    p4[3, 1] = _vec_from_p_theta(1.5, 20.0, 180.0, PROTON_MASS_GEV)
    p4[3, 2] = _vec_from_p_theta(0.75, 30.0, 150.0, PROTON_MASS_GEV)
    mask[3, :3] = True

    pdg[4, :3] = [MUON_PDG, PROTON_PDG, 111]
    p4[4, 0] = _vec_from_p_theta(2.0, 10.0, 0.0, MUON_MASS_GEV)
    p4[4, 1] = _vec_from_p_theta(0.7, 30.0, 180.0, PROTON_MASS_GEV)
    p4[4, 2] = _vec_from_p_theta(0.3, 40.0, 90.0, 0.1349768)
    mask[4, :3] = True

    pdg[5, :3] = [MUON_PDG, PROTON_PDG, 11]
    p4[5, 0] = _vec_from_p_theta(2.0, 10.0, 0.0, MUON_MASS_GEV)
    p4[5, 1] = _vec_from_p_theta(0.7, 30.0, 180.0, PROTON_MASS_GEV)
    p4[5, 2] = _vec_from_p_theta(0.2, 20.0, 90.0, 0.000511)
    mask[5, :3] = True

    sel_t2k = select_t2k_nd280_stv(pdg, p4, mask)
    sel_min = select_minerva_le_stv(pdg, p4, mask)

    assert sel_t2k["signal_mask"].tolist() == [True, True, False, False, False, False]
    assert sel_min["signal_mask"].tolist() == [True, False, True, True, False, False]
    assert sel_min["kinematics"]["p_p"][3] == pytest.approx(0.75, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. nu14_p Charge-Conservation Null-Signal Verification
# ---------------------------------------------------------------------------
def test_nu14_p_charge_conservation_null_signal():
    n_ev = 32
    pdg = np.zeros((n_ev, 3), dtype=np.int64)
    p4 = np.zeros((n_ev, 3, 4), dtype=np.float64)
    mask = np.ones((n_ev, 3), dtype=bool)
    pdg[:, 0] = MUON_PDG
    pdg[:, 1] = PROTON_PDG
    pdg[:, 2] = 211
    p4[:, 0] = _p4(0.3, 0.0, 2.0, MUON_MASS_GEV)
    p4[:, 1] = _p4(-0.2, 0.1, 0.7, PROTON_MASS_GEV)
    p4[:, 2] = _p4(-0.1, -0.1, 0.4, 0.1395704)

    res = verify_nu14_p_cc0pi_null_signal(pdg, p4, mask, raise_on_nonzero=True)
    assert res["strictly_zero_cc0pi"] is True
    assert res["strictly_zero_stv"] is True
    assert res["n_cc0pi_any"] == 0
    assert res["n_t2k_stv_signal"] == 0
    assert res["n_minerva_stv_signal"] == 0

    bad_pdg = np.array([[MUON_PDG, PROTON_PDG, 0]], dtype=np.int64)
    bad_mask = np.array([[True, True, False]], dtype=bool)
    with pytest.raises(AssertionError, match="charge-conservation"):
        verify_nu14_p_cc0pi_null_signal(bad_pdg, p4[:1], bad_mask, raise_on_nonzero=True)


# ---------------------------------------------------------------------------
# 6. CH Per-Nucleon 1/13 vs C12 1/12 Scaling Closure
# ---------------------------------------------------------------------------
def test_ch_per_nucleon_scaling_closure():
    ev_ch = T2KND280STVEvaluator.load(T2K_DIR, per_nucleon_scale=CH_PER_NUCLEON_FROM_C12)
    ev_c12 = T2KND280STVEvaluator.load(T2K_DIR, per_nucleon_scale=C12_PER_NUCLEON_FROM_C12)

    n_ev = 100
    pdg = np.zeros((n_ev, 2), dtype=np.int64)
    p4 = np.zeros((n_ev, 2, 4), dtype=np.float64)
    mask = np.ones((n_ev, 2), dtype=bool)
    pdg[:, 0] = MUON_PDG
    pdg[:, 1] = PROTON_PDG
    p4[:, 0] = _p4(0.25, 0.0, 0.8, MUON_MASS_GEV)
    p4[:, 1] = _p4(-0.15, 0.05, 0.65, PROTON_MASS_GEV)

    r_ch = ev_ch.evaluate_events(pdg, p4, mask, mean_sigma_tot_c12_1e38=10.0)
    r_c12 = ev_c12.evaluate_events(pdg, p4, mask, mean_sigma_tot_c12_1e38=10.0)
    for on in ev_ch.observable_names:
        y_ch = r_ch["observables"][on]["y_pred_1e38"]
        y_c12 = r_c12["observables"][on]["y_pred_1e38"]
        assert np.allclose(y_ch * 13.0, y_c12 * 12.0, rtol=1e-14, atol=1e-15)
        obs = ev_ch.observable(on)
        int_ch = float(np.sum(y_ch * obs.widths))
        assert int_ch == pytest.approx(10.0 * r_ch["signal_fraction"] / 13.0, rel=1e-14)


# ---------------------------------------------------------------------------
# 7. Exact Shared-Event Kish C_bank Brute-Force Parity (< 1e-13)
# ---------------------------------------------------------------------------
def test_shared_event_kish_cov_brute_force_parity():
    rng = np.random.default_rng(20261203)
    n_ev, m_bins = 250, 9
    ind = np.zeros((n_ev, m_bins), dtype=np.float64)
    draws = rng.integers(-2, m_bins, size=n_ev)
    for i, b in enumerate(draws):
        if b >= 0:
            ind[i, b] = 1.0

    r_u, cov_u, ess_u = compute_shared_event_kish_cov(ind, weights=None)
    r_bf = np.mean(ind, axis=0)
    diff_bf = ind - r_bf[None, :]
    cov_bf = (diff_bf.T @ diff_bf) / float(n_ev * n_ev)
    assert ess_u == pytest.approx(float(n_ev), rel=1e-15)
    assert np.allclose(r_u, r_bf, atol=1e-15)
    rel_err_u = float(np.linalg.norm(cov_u - cov_bf) / max(float(np.linalg.norm(cov_bf)), 1e-30))
    assert rel_err_u < 1e-13

    w = rng.lognormal(mean=0.0, sigma=0.7, size=n_ev)
    r_w, cov_w, ess_w = compute_shared_event_kish_cov(ind, weights=w)
    w_sum = float(np.sum(w))
    r_w_bf = (w @ ind) / w_sum
    diff_w = ind - r_w_bf[None, :]
    cov_w_bf = ((diff_w.T * (w * w)[None, :]) @ diff_w) / (w_sum * w_sum)
    ess_bf = (w_sum * w_sum) / float(np.sum(w * w))
    assert ess_w == pytest.approx(ess_bf, rel=1e-14)
    assert np.allclose(r_w, r_w_bf, atol=1e-15)
    rel_err_w = float(np.linalg.norm(cov_w - cov_w_bf) / max(float(np.linalg.norm(cov_w_bf)), 1e-30))
    assert rel_err_w < 1e-13


# ---------------------------------------------------------------------------
# 8. Carried Ar40 Spline Interpolation & Boundary Clamping
# ---------------------------------------------------------------------------
def test_interpolate_ar40_spline_delta_to_grid_and_clamping():
    rng = np.random.default_rng(7)
    n_w, d_z, n_e = 11, 4, 60
    e_bnb = np.linspace(0.225, 7.075, n_e)
    z_w = rng.normal(size=(n_w, d_z))
    log_sig_w = np.log(10.0 * e_bnb)[None, :] + 0.05 * rng.normal(size=(n_w, n_e))
    log_ps_w = log_sig_w - 2.0
    rm = BLogSplineRateModel(
        e_grid_gev=e_bnb,
        z_worlds_white=z_w,
        log_sigma_worlds_1e38=log_sig_w,
        log_2mt_ps_worlds=log_ps_w,
        n_knots=5,
        lock_norm_offset=False,
    )
    theta = np.array([0.08, -0.04, 0.03, -0.02, 0.05], dtype=np.float64)
    e_minerva = np.linspace(0.25, 8.95, 88)
    delta_t, b_t = interpolate_ar40_spline_delta_to_grid(rm, theta, e_minerva)

    assert delta_t.shape == (88,)
    assert b_t.shape == (88, 5)
    assert np.allclose(delta_t, b_t @ theta, atol=1e-15)
    hi_mask = e_minerva >= 7.075
    assert np.sum(hi_mask) >= 10
    assert np.allclose(delta_t[hi_mask], delta_t[hi_mask][0], atol=1e-15)
    delta_bnb_interp, b_bnb_interp = interpolate_ar40_spline_delta_to_grid(rm, theta, e_bnb)
    assert np.allclose(b_bnb_interp, rm.basis_matrix, atol=1e-14)
    assert np.allclose(delta_bnb_interp, rm.basis_matrix @ theta, atol=1e-14)

    rm_lock = BLogSplineRateModel(
        e_grid_gev=e_bnb,
        z_worlds_white=z_w,
        log_sigma_worlds_1e38=log_sig_w,
        log_2mt_ps_worlds=log_ps_w,
        n_knots=5,
        lock_norm_offset=True,
    )
    delta_l, b_l = interpolate_ar40_spline_delta_to_grid(rm_lock, theta, e_minerva)
    assert np.allclose(b_l[:, 0], 0.0, atol=1e-15)
    assert np.allclose(delta_l, b_l[:, 1:] @ theta[1:], atol=1e-15)


# ---------------------------------------------------------------------------
# 9. Mode A (rho = 0) T1 x T2 & Shift-Invariant Dataset-Tension Closure
# ---------------------------------------------------------------------------
def test_mode_a_rho0_zero_cross_cov_and_shift_invariant_tension_closure():
    rng = np.random.default_rng(101)
    ev_t2k = T2KND280STVEvaluator.load(T2K_DIR, variant="unregularized")
    obs = ev_t2k.observable("dpt")
    n_mb, n_ch, d_z, k_rate = 20, obs.n_bins, 6, 3
    d_tot = d_z + k_rate
    n_w = 11

    a_mb = rng.normal(scale=0.15, size=(n_mb, n_mb))
    c_mb = a_mb @ a_mb.T + 0.25 * np.eye(n_mb)
    w_phys_mb = np.diag(1.0 / np.diag(c_mb))

    j_mb = rng.normal(scale=2.5, size=(n_mb, d_tot))
    j_ch = rng.normal(scale=0.05, size=(n_ch, d_tot))
    j_ch[:, d_z:] = 0.0

    r_t2 = 10.0 * np.eye(d_tot)
    h_mb = j_mb.T @ np.linalg.solve(c_mb, j_mb) + r_t2
    a_t2 = np.linalg.solve(h_mb, j_mb.T @ np.linalg.inv(c_mb))

    theta_true = rng.normal(scale=0.2, size=d_tot)
    y_cent_mb = rng.uniform(1.0, 3.0, size=n_mb)
    y_data_mb = y_cent_mb + j_mb @ theta_true
    y_cent_ch = obs.y_proj - (j_ch @ theta_true)

    y_worlds_mb = y_cent_mb[None, :] + rng.normal(scale=0.25, size=(n_w, n_mb))
    y_worlds_ch = y_cent_ch[None, :] + rng.normal(scale=0.02, size=(n_w, n_ch))
    c_bank_ch = 1e-5 * np.eye(n_ch)
    w_loc = np.linspace(1.0, 3.0, n_w)
    w_loc /= np.sum(w_loc)

    # Shape-subspace V2.5 T1 covariance + rho=0 Mode A vs Mode B parity
    e_w_ch = (y_worlds_ch - y_cent_ch[None, :]) - ((y_worlds_mb - y_cent_mb[None, :]) @ a_t2.T @ j_ch.T)
    t1_ch = compute_shape_subspace_v25_t1_cov(
        e_w_ch,
        y_worlds_ch,
        y_cent_ch,
        w_loc,
        obs.c_proj,
        c_bank_ch,
        obs.widths,
        obs.q_proj,
        beta2=0.5,
        delta_eff=0.35,
    )
    sigma_t1_q = t1_ch["cov_t1_v25"]
    assert sigma_t1_q.shape == (n_ch, n_ch)
    assert float(np.min(np.linalg.eigvalsh(sigma_t1_q))) >= -1e-15

    r_mb = y_data_mb - y_cent_mb
    r_ch = obs.y_proj - y_cent_ch
    tr_rho0 = compute_same_beamline_transfer_cov(
        r_target_standalone=r_ch,
        c_exp_target=obs.c_proj,
        j_flux_target=np.zeros((n_ch, 1), dtype=np.float64),
        c_exp_train=c_mb,
        j_flux_train=np.zeros((n_mb, 1), dtype=np.float64),
        l_t2_response=j_ch @ a_t2,
        nu_op_flux_train=np.zeros((1, n_mb), dtype=np.float64),
        r_train_obs=r_mb,
        sigma_t1_target=sigma_t1_q,
        c_bank_target=c_bank_ch,
        rho_beam=0.0,
    )
    assert float(np.linalg.norm(tr_rho0["delta_y_beam_mode_b"])) < 1e-15
    assert abs(
        tr_rho0["mode_a_standalone"]["chi2"] - tr_rho0["mode_b_beamline_calibrated"]["chi2"]
    ) < 1e-13

    # Multi-experiment dataset-tension diagnostic: consistent null, shift invariance & detection
    spec_mb = ExperimentBlockSpec(
        name="microboone_joint",
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=y_data_mb,
        c_tot=c_mb,
        w_phys=w_phys_mb,
    )
    spec_ch = obs.to_experiment_block_spec(beamline="t2k_nd280_fhc")
    joint_target = MultiExperimentRateShapeTarget.from_experiments([spec_mb, spec_ch], flux_corr_rho=0.0)
    r_joint0 = np.concatenate([r_mb, r_ch])
    j_joint = np.vstack([j_mb, j_ch])

    tn0 = compute_dataset_tension_diagnostic(joint_target, r_joint0, j_joint, r_t2)
    assert tn0.tension_detected is False
    assert float(tn0.delta_chi2_reg) < 1e-10
    assert float(tn0.p_tension) > 0.99

    delta_theta = np.linspace(-0.5, 0.5, d_tot)
    tn_shift = compute_dataset_tension_diagnostic(
        joint_target,
        r_joint0 + j_joint @ delta_theta,
        j_joint,
        r_t2,
    )
    assert float(tn_shift.delta_chi2_reg) == pytest.approx(float(tn0.delta_chi2_reg), abs=1e-10)

    v_tens = np.zeros(d_tot, dtype=np.float64)
    v_tens[0] = 1.0
    h_ch = j_ch.T @ np.linalg.solve(obs.c_proj, j_ch)
    h_mb_only = j_mb.T @ np.linalg.solve(c_mb, j_mb)
    p_harm = float(
        v_tens @ (h_mb_only @ np.linalg.solve(h_mb_only + h_ch + 1e-12 * np.eye(d_tot), h_ch)) @ v_tens
    )
    d_theta_mag = 8.0 / math.sqrt(max(p_harm, 1e-12))
    r_joint_tens = np.concatenate([r_mb, r_ch + d_theta_mag * (j_ch @ v_tens)])
    tn_t = compute_dataset_tension_diagnostic(joint_target, r_joint_tens, j_joint, r_t2)
    assert tn_t.tension_detected is True
    assert float(tn_t.p_tension) < 1e-3
    assert float(tn_t.delta_chi2_reg) > 15.0

    infl = inflate_t1_cov_for_tension(
        sigma_t1_q,
        tn_t,
        j_target=j_ch,
        c_exp_target=obs.c_proj,
    )
    assert infl["inflation_active"] is True
    assert float(np.trace(infl["cov_t1_inflated"])) > float(np.trace(sigma_t1_q))


# ---------------------------------------------------------------------------
# 10. Stream A Dynamic Energy Support (e_lo=0.11) & Legacy [0.20, 9.0) Slicing
# ---------------------------------------------------------------------------
def test_clip_bnb_flux_support_stream_a_011_and_legacy_020_parity():
    bnb_txt = REPO_ROOT / "data/experimental/microboone_2609_40237/bnb_numu_flux_2402_19216.txt"
    flux_bnb = BNBFluxSpectrum.from_txt(bnb_txt)

    c20 = clip_bnb_flux_support(flux_bnb, e_lo=0.20, e_hi=9.0)
    assert c20["e_mid_all"].shape == (176,)
    assert c20["e_mid_pos"].shape == (138,)
    in20_legacy = (
        (flux_bnb.e_lo >= 0.20 - 1e-12)
        & (flux_bnb.e_hi <= 9.0 + 1e-12)
        & (flux_bnb.flux_bin > 0)
    )
    log_phi_legacy = np.log(
        flux_bnb.flux_density[in20_legacy] * (flux_bnb.e_hi[in20_legacy] - flux_bnb.e_lo[in20_legacy])
    )
    assert np.allclose(c20["log_phi_de_pos"], log_phi_legacy, atol=1e-14)

    c11 = clip_bnb_flux_support(flux_bnb, e_lo=0.11, e_hi=9.0)
    assert c11["e_mid_all"].shape == (178,)
    assert c11["e_mid_pos"].shape == (140,)
    assert math.isclose(float(c11["e_lo_all"][0]), 0.11, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(c11["e_hi_all"][0]), 0.15, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(c11["e_mid_all"][0]), 0.13, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(c11["de_all"][0]), 0.04, rel_tol=0.0, abs_tol=1e-15)

    with pytest.raises(ValueError, match="9-10 GeV"):
        clip_bnb_flux_support(flux_bnb, e_lo=0.11, e_hi=10.0)
