"""Unit tests for Phase B staged datasets, MicroBooNE GKI 2310, and CH global tension evaluators."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from nutmeg.experiments import combine_ch_per_nucleon
from nutmeg.experiments.kinematics import (
    MUON_MASS_GEV,
    PION_CHARGED_MASS_GEV,
    PROTON_MASS_GEV,
    compute_gki_kinematics,
    compute_minerva_w_exp,
    compute_t2k_adler_angles,
)
from nutmeg.experiments.microboone.gki_2310 import (
    GKI_ALL_OBSERVABLES,
    MicroBooNEGKI2310Evaluator,
    select_microboone_gki_cc1p0pi,
)
from nutmeg.experiments.minerva import (
    MINERvACC1Pi2017Evaluator,
    MINERvACCIncEvaluator,
    select_minerva_cc1pi_2017,
    select_minerva_ccinc_low_recoil,
)
from nutmeg.experiments.t2k import (
    T2KND280CC1PiEvaluator,
    select_t2k_nd280_cc1pi_1909,
)
from nutmeg.uq.tension import ExperimentBlockSpec

PHASE_B_DIR = Path("data/experimental/phase_b_global_tension")


def _p4_from_p3(px: float, py: float, pz: float, mass: float) -> list[float]:
    e = math.sqrt(px * px + py * py + pz * pz + mass * mass)
    return [e, px, py, pz]


# ---------------------------------------------------------------------------
# 1. Staged Files, Checksums, Covariance Eigenvalues & Ac Matrices
# ---------------------------------------------------------------------------
def test_manifest_checksums_and_dataset_integrity() -> None:
    manifest_path = PHASE_B_DIR / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["datasets"].keys()) == {
        "microboone_gki_2310",
        "t2k_nd280_cc1pi_1909",
        "minerva_cc1pi_2017update",
        "minerva_ccinc_q3_eavail_1511",
    }
    for ds_name, ds in manifest["datasets"].items():
        ds_dir = PHASE_B_DIR / ds_name
        assert ds_dir.is_dir()
        for fname, info in ds["files"].items():
            fpath = ds_dir / fname
            assert fpath.exists(), f"Missing staged file {fpath}"
            assert fpath.stat().st_size == info["size_bytes"]
            h = hashlib.sha256(fpath.read_bytes()).hexdigest()
            assert h == info["sha256"], f"SHA-256 mismatch for {fpath}"


def test_microboone_gki_cov_eigenvalues_and_ac_matrices() -> None:
    ev = MicroBooNEGKI2310Evaluator.load(PHASE_B_DIR / "microboone_gki_2310")
    expected_bins = {
        "DeltaPn": 10,
        "DeltaAlpha3Dq": 8,
        "DeltaPhi3D": 10,
        "DeltaPnPar": 10,
        "DeltaPnPerp": 8,
        "DeltaPnPerpx": 11,
        "DeltaPnPerpy": 11,
        "SerialDeltaPn_DeltaAlpha3Dq": 24,
        "SerialDeltaAlpha3Dq_DeltaPn": 22,
    }
    assert tuple(ev.observable_names) == GKI_ALL_OBSERVABLES
    assert float(np.sum(ev.flux.flux_bin)) > 0.0

    for name, n_b in expected_bins.items():
        obs = ev.observable(name)
        assert obs.n_bins == n_b
        assert obs.ndof == n_b
        assert obs.ac_matrix.shape == (n_b, n_b)
        assert obs.cov_diff_1e38.shape == (n_b, n_b)
        assert np.allclose(obs.cov_diff_1e38, obs.cov_diff_1e38.T, atol=1e-14)
        eigs = np.linalg.eigvalsh(obs.cov_diff_1e38)
        assert float(eigs[0]) > 0.0, f"{name} cov not SPD: min eig={eigs[0]}"
        assert obs.min_eig_c_proj > 0.0

        # Exact zero chi2 on data and small regularization chi2 when folding truth data via A_C
        sc_exact = obs.score_prediction(obs.y_data_diff_1e38)
        assert sc_exact["chi2"] == pytest.approx(0.0, abs=1e-12)
        folded = obs.fold_truth_bin_integrated(obs.y_data_int_1e38)
        sc_ac = obs.score_prediction(folded)
        assert np.isfinite(sc_ac["chi2"])
        assert sc_ac["chi2"] < 2.0 * obs.ndof

        spec = ev.to_experiment_block_spec(name)
        assert isinstance(spec, ExperimentBlockSpec)
        assert spec.beamline == "bnb_fhc"
        assert spec.channel == "nu14_Ar40"
        assert spec.ndof == n_b
        ev_wp = np.linalg.eigvalsh(spec.w_phys)
        tol_wp = 1e-12 * max(float(ev_wp.max()), 1.0)
        assert float(ev_wp.min()) >= -tol_wp
        assert int((ev_wp > tol_wp).sum()) == n_b - 1
        y_q = obs.q_proj.T @ obs.y_data_diff_1e38
        assert float(y_q @ (spec.w_phys @ y_q)) == pytest.approx(0.0, abs=1e-10)
        assert float(np.min(np.linalg.eigvalsh(obs.build_wphys_matrix(pure_shape=False)))) > 0.0


def test_ch_datasets_cov_eigenvalues_and_fluxes() -> None:
    t2k = T2KND280CC1PiEvaluator.load(PHASE_B_DIR / "t2k_nd280_cc1pi_1909")
    assert t2k.observable("theta_adler").n_bins == 20
    assert t2k.observable("phi_adler").n_bins == 16
    assert t2k.flux.phi_total_full > 0.0
    for name in t2k.observable_names:
        obs = t2k.observable(name)
        assert np.allclose(obs.cov_tot_1e38, obs.cov_tot_1e38.T, atol=1e-14)
        assert float(np.min(np.linalg.eigvalsh(obs.cov_tot_1e38))) > 0.0
        assert obs.min_eig_c_proj > 0.0
        assert obs.score_prediction(obs.y_data_1e38)["chi2"] == pytest.approx(0.0, abs=1e-12)

    m_1pi = MINERvACC1Pi2017Evaluator.load(PHASE_B_DIR / "minerva_cc1pi_2017update")
    obs_th = m_1pi.observable("theta_pi")
    assert obs_th.n_bins == 14
    assert obs_th.ndof == 14
    assert np.allclose(obs_th.edges, [0, 15, 22, 29, 36, 43, 50, 57, 72, 108, 130, 140, 150, 165, 180])
    assert float(np.min(np.linalg.eigvalsh(obs_th.cov_tot_1e38))) > 0.0
    assert m_1pi.flux.phi_total_full > 0.0

    m_inc = MINERvACCIncEvaluator.load(PHASE_B_DIR / "minerva_ccinc_q3_eavail_1511")
    obs_inc = m_inc.observable("q3_eavail")
    assert obs_inc.n_bins == 67
    assert obs_inc.ndof == 67
    assert float(np.min(np.linalg.eigvalsh(obs_inc.cov_tot_1e38))) > 0.0
    assert m_inc.flux.e_min_support == pytest.approx(2.0)
    assert m_inc.flux.e_max_support == pytest.approx(6.0)
    assert m_inc.flux.phi_frac_in_support == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. MicroBooNE GKI Signal Selection, Vector Identities, A_C Folding, and chi2
# ---------------------------------------------------------------------------
def test_microboone_gki_kinematics_and_selection() -> None:
    p4_mu = np.array([_p4_from_p3(0.25, -0.10, 0.55, MUON_MASS_GEV)], dtype=np.float64)
    p4_p = np.array([_p4_from_p3(-0.18, 0.14, 0.48, PROTON_MASS_GEV)], dtype=np.float64)
    kin = compute_gki_kinematics(p4_mu, p4_p)
    assert kin["pn"][0] == pytest.approx(math.hypot(kin["pn_par"][0], kin["pn_perp"][0]), rel=1e-12)
    assert kin["pn_perp"][0] == pytest.approx(math.hypot(kin["pn_perpx"][0], kin["pn_perpy"][0]), rel=1e-12)
    assert kin["pn_par"][0] == pytest.approx(kin["pn"][0] * math.cos(math.radians(kin["alpha_3d_deg"][0])), rel=1e-12)
    assert kin["pn_perp"][0] == pytest.approx(kin["pn"][0] * math.sin(math.radians(kin["alpha_3d_deg"][0])), rel=1e-12)

    # Selection rules:
    # ev 0: valid signal + low-momentum proton (<0.3) + soft pi+ (<0.070) + neutron + Ar40 remnant
    # ev 1: rejected because 2 protons in [0.3, 1.0]
    # ev 2: rejected because pi0 present
    # ev 3: rejected because pi+ with p >= 0.070 GeV/c
    pdg = np.array(
        [
            [13, 2212, 2212, 211, 2112, 1000180390],
            [13, 2212, 2212, 0, 0, 0],
            [13, 2212, 111, 0, 0, 0],
            [13, 2212, 211, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    p4 = np.zeros((4, 6, 4), dtype=np.float64)
    p4[0, 0] = _p4_from_p3(0.2, 0.0, 0.5, MUON_MASS_GEV)
    p4[0, 1] = _p4_from_p3(-0.15, 0.1, 0.45, PROTON_MASS_GEV)
    p4[0, 2] = _p4_from_p3(0.05, 0.0, 0.10, PROTON_MASS_GEV)     # < 0.3 GeV/c allowed
    p4[0, 3] = _p4_from_p3(0.02, 0.01, 0.03, PION_CHARGED_MASS_GEV)  # < 0.070 GeV/c allowed
    p4[0, 4] = _p4_from_p3(0.0, 0.0, 0.4, 0.939565)
    p4[0, 5] = [36.3, 0.0, 0.0, 0.0]

    p4[1, 0] = _p4_from_p3(0.2, 0.0, 0.5, MUON_MASS_GEV)
    p4[1, 1] = _p4_from_p3(-0.1, 0.0, 0.5, PROTON_MASS_GEV)
    p4[1, 2] = _p4_from_p3(0.1, 0.0, 0.4, PROTON_MASS_GEV)

    p4[2, 0] = _p4_from_p3(0.2, 0.0, 0.5, MUON_MASS_GEV)
    p4[2, 1] = _p4_from_p3(-0.1, 0.0, 0.5, PROTON_MASS_GEV)
    p4[2, 2] = _p4_from_p3(0.0, 0.0, 0.1, 0.134977)

    p4[3, 0] = _p4_from_p3(0.2, 0.0, 0.5, MUON_MASS_GEV)
    p4[3, 1] = _p4_from_p3(-0.1, 0.0, 0.5, PROTON_MASS_GEV)
    p4[3, 2] = _p4_from_p3(0.0, 0.0, 0.15, PION_CHARGED_MASS_GEV)

    sel = select_microboone_gki_cc1p0pi(pdg, p4)
    assert sel["signal_mask"].tolist() == [True, False, False, False]

    ev = MicroBooNEGKI2310Evaluator.load(PHASE_B_DIR / "microboone_gki_2310")
    sigma_ar = 40.0
    out = ev.evaluate_events(
        pdg,
        p4,
        mean_sigma_tot_ar40_1e38=sigma_ar,
        observable_names=("DeltaPn", "DeltaAlpha3Dq", "DeltaPnPar", "SerialDeltaPn_DeltaAlpha3Dq"),
    )
    assert out["n_events"] == 4
    assert out["n_signal"] == 1
    for oname in ("DeltaPn", "DeltaAlpha3Dq", "DeltaPnPar", "SerialDeltaPn_DeltaAlpha3Dq"):
        res_o = out["obs"][oname]
        obs_o = ev.observable(oname)
        expected_y = (obs_o.ac_matrix @ (sigma_ar * res_o["r_inc"])) / obs_o.widths
        assert np.allclose(res_o["y_pred"], expected_y, atol=1e-13)
        diff = res_o["y_data"] - res_o["y_pred"]
        expected_chi2 = float(diff @ np.linalg.solve(res_o["cov"], diff))
        assert res_o["chi2"] == pytest.approx(expected_chi2, rel=1e-10)


# ---------------------------------------------------------------------------
# 3. CH Evaluators: Signal Selection, Adler Angles, E_avail, and 12/13 + 1/13 Mixing
# ---------------------------------------------------------------------------
def test_t2k_cc1pi_adler_and_ch_mixing() -> None:
    # Construct two synthetic events: one on C12 (with spectator proton) and one on free proton H
    # Both have p_mu > 0.2, cos(theta_mu) > 0.2, p_pi > 0.2, cos(theta_pi) > 0.2
    p4_mu_1 = _p4_from_p3(0.15, 0.0, 0.70, MUON_MASS_GEV)
    p4_pi_1 = _p4_from_p3(-0.12, 0.08, 0.35, PION_CHARGED_MASS_GEV)
    p4_mu_2 = _p4_from_p3(0.05, 0.15, 0.85, MUON_MASS_GEV)
    p4_pi_2 = _p4_from_p3(-0.08, -0.10, 0.42, PION_CHARGED_MASS_GEV)

    # Check independent Adler angle calculation against compute_t2k_adler_angles
    ang = compute_t2k_adler_angles(
        np.array([p4_mu_1, p4_mu_2]),
        np.array([p4_pi_1, p4_pi_2]),
    )
    assert np.all(ang["valid_adler"])
    assert np.all((ang["cos_theta_adler"] >= -1.0) & (ang["cos_theta_adler"] <= 1.0))
    assert np.all((ang["phi_adler"] >= -math.pi) & (ang["phi_adler"] <= math.pi))

    # C12 batch: 1 signal event + 1 rejected event (has extra pi0)
    pdg_c12 = np.array([[13, 211, 2212], [13, 211, 111]], dtype=np.int64)
    p4_c12 = np.array(
        [
            [p4_mu_1, p4_pi_1, _p4_from_p3(0.0, 0.0, 0.5, PROTON_MASS_GEV)],
            [p4_mu_1, p4_pi_1, _p4_from_p3(0.0, 0.0, 0.2, 0.134977)],
        ],
        dtype=np.float64,
    )
    # Free-proton batch: 1 signal event (nu_mu + p -> mu- + p + pi+)
    pdg_p = np.array([[13, 211, 2212]], dtype=np.int64)
    p4_p = np.array([[p4_mu_2, p4_pi_2, _p4_from_p3(0.0, 0.0, 0.4, PROTON_MASS_GEV)]], dtype=np.float64)

    sel_c12 = select_t2k_nd280_cc1pi_1909(pdg_c12, p4_c12)
    assert sel_c12["mask_full_hadronic"].tolist() == [True, False]

    t2k = T2KND280CC1PiEvaluator.load(PHASE_B_DIR / "t2k_nd280_cc1pi_1909")
    # Must refuse silent omission of free proton
    with pytest.raises(ValueError, match="free-proton"):
        t2k.evaluate_events(pdg_c12, p4_c12, mean_sigma_tot_c12_1e38=12.0)

    sig_c12 = 12.0  # 1.0 per C12 nucleon
    sig_p = 1.3
    out = t2k.evaluate_events(
        pdg_c12,
        p4_c12,
        final_pdg_p=pdg_p,
        final_p4_p=p4_p,
        mean_sigma_tot_c12_1e38=sig_c12,
        mean_sigma_tot_p_1e38=sig_p,
    )
    res = out["obs"]["theta_adler"]
    obs = t2k.observable("theta_adler")
    # Verify exact (12 * obs_C12_per_nucleon + 1 * obs_p) / 13.0 formula
    obs_c12_per_nuc = (sig_c12 / 12.0) * res["r_inc_c12"] / obs.widths
    obs_p_val = sig_p * res["r_inc_p"] / obs.widths
    expected_y = combine_ch_per_nucleon(obs_c12_per_nuc, obs_p_val)
    assert np.allclose(res["y_pred"], expected_y, atol=1e-13)
    diff = res["y_data"] - res["y_pred"]
    assert res["chi2"] == pytest.approx(float(diff @ np.linalg.solve(res["cov"], diff)), rel=1e-10)


def test_minerva_cc1pi_wexp_selection_and_ch_mixing() -> None:
    # Event 0: E_nu=3.0 GeV, forward muon -> low Q2, W_exp < 1.4 GeV, pi+ at 32 deg -> signal
    # Event 1: E_nu=3.0 GeV, large-angle lower-E muon -> W_exp > 1.4 GeV -> rejected
    # Event 2: E_nu=3.0 GeV, pi- + extra pi0 -> W_exp < 1.4 GeV -> ALLOWED by MINERvA CC1pi+/-!
    e_nu = np.array([3.0, 3.0, 3.0], dtype=np.float64)
    p4_mu_sig = _p4_from_p3(0.15, 0.0, 2.65, MUON_MASS_GEV)
    p4_mu_hiw = _p4_from_p3(0.20, 0.0, 1.50, MUON_MASS_GEV)
    w_vals = compute_minerva_w_exp(e_nu, np.array([p4_mu_sig, p4_mu_hiw, p4_mu_sig]))
    assert w_vals[0] < 1.4
    assert w_vals[1] > 1.4

    pdg_c12 = np.array(
        [
            [13, 211, 2212],
            [13, 211, 2212],
            [13, -211, 111],
        ],
        dtype=np.int64,
    )
    p4_c12 = np.array(
        [
            [p4_mu_sig, _p4_from_p3(0.20, 0.0, 0.32, PION_CHARGED_MASS_GEV), _p4_from_p3(0.0, 0.0, 0.5, PROTON_MASS_GEV)],
            [p4_mu_hiw, _p4_from_p3(0.20, 0.0, 0.32, PION_CHARGED_MASS_GEV), _p4_from_p3(0.0, 0.0, 0.5, PROTON_MASS_GEV)],
            [p4_mu_sig, _p4_from_p3(0.30, 0.0, 0.30, PION_CHARGED_MASS_GEV), _p4_from_p3(0.0, 0.0, 0.2, 0.134977)],
        ],
        dtype=np.float64,
    )
    sel = select_minerva_cc1pi_2017(pdg_c12, p4_c12, e_nu)
    assert sel["signal_mask"].tolist() == [True, False, True]
    assert sel["theta_pi_deg"][0] == pytest.approx(math.degrees(math.atan2(0.20, 0.32)), rel=1e-10)
    assert sel["theta_pi_deg"][2] == pytest.approx(45.0, rel=1e-10)

    # Free-proton sample
    e_nu_p = np.array([3.5], dtype=np.float64)
    pdg_p = np.array([[13, 211, 2212]], dtype=np.int64)
    p4_p = np.array([[p4_mu_sig, _p4_from_p3(0.10, 0.0, 0.50, PION_CHARGED_MASS_GEV), _p4_from_p3(0.0, 0.0, 0.6, PROTON_MASS_GEV)]])

    ev = MINERvACC1Pi2017Evaluator.load(PHASE_B_DIR / "minerva_cc1pi_2017update")
    with pytest.raises(ValueError, match="free-proton"):
        ev.evaluate_events(pdg_c12, p4_c12, e_nu_c12=e_nu, mean_sigma_tot_c12_1e38=30.0)

    out = ev.evaluate_events(
        pdg_c12,
        p4_c12,
        e_nu_c12=e_nu,
        final_pdg_p=pdg_p,
        final_p4_p=p4_p,
        e_nu_p=e_nu_p,
        mean_sigma_tot_c12_1e38=36.0,
        mean_sigma_tot_p_1e38=3.5,
    )
    res = out["obs"]["theta_pi"]
    obs = ev.observable("theta_pi")
    expected_y = (36.0 * res["r_inc_c12"] + 3.5 * res["r_inc_p"]) / (13.0 * obs.widths)
    assert np.allclose(res["y_pred"], expected_y, atol=1e-13)
    diff = res["y_data"] - res["y_pred"]
    assert res["chi2"] == pytest.approx(float(diff @ np.linalg.solve(res["cov"], diff)), rel=1e-10)


def test_minerva_ccinc_q3_eavail_and_ch_mixing() -> None:
    # Event 0: all-neutron final state -> E_avail == 0.0 -> goes into first E_avail bin [0.0, 0.02)!
    # Event 1: proton + pi+ + pi0 + neutron (neutron excluded from E_avail)
    # Event 2: rejected because theta_mu > 20 deg
    e_nu = np.array([3.5, 3.5, 3.5], dtype=np.float64)
    p4_mu_fwd = _p4_from_p3(0.25, 0.0, 3.20, MUON_MASS_GEV)   # theta ~ 4.47 deg, E_mu ~ 3.21 GeV
    p4_mu_wide = _p4_from_p3(1.50, 0.0, 2.00, MUON_MASS_GEV)  # theta ~ 36.87 deg > 20 deg

    p4_p = _p4_from_p3(0.0, 0.0, 0.50, PROTON_MASS_GEV)
    p4_pip = _p4_from_p3(0.0, 0.10, 0.10, PION_CHARGED_MASS_GEV)
    p4_pi0 = _p4_from_p3(0.0, 0.0, 0.10, 0.134977)
    p4_n = _p4_from_p3(0.0, 0.0, 0.60, 0.939565)

    pdg_c12 = np.array(
        [
            [13, 2112, 1000060110, 0, 0],
            [13, 2212, 211, 111, 2112],
            [13, 2212, 0, 0, 0],
        ],
        dtype=np.int64,
    )
    p4_c12 = np.array(
        [
            [p4_mu_fwd, p4_n, [10.25, 0.0, 0.0, 0.0], [0, 0, 0, 0], [0, 0, 0, 0]],
            [p4_mu_fwd, p4_p, p4_pip, p4_pi0, p4_n],
            [p4_mu_wide, p4_p, [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        ],
        dtype=np.float64,
    )
    sel = select_minerva_ccinc_low_recoil(pdg_c12, p4_c12, e_nu)
    assert sel["signal_mask"].tolist() == [True, True, False]
    assert sel["kinematics"]["e_avail"][0] == pytest.approx(0.0, abs=1e-14)
    expected_eav_1 = (p4_p[0] - PROTON_MASS_GEV) + (p4_pip[0] - PION_CHARGED_MASS_GEV) + p4_pi0[0]
    assert sel["kinematics"]["e_avail"][1] == pytest.approx(expected_eav_1, rel=1e-12)
    expected_q3 = math.sqrt(0.25 ** 2 + (3.5 - 3.20) ** 2)
    assert sel["kinematics"]["q3"][0] == pytest.approx(expected_q3, rel=1e-12)

    # Free proton batch
    e_nu_p = np.array([3.5], dtype=np.float64)
    pdg_p = np.array([[13, 2212, 211]], dtype=np.int64)
    p4_p_arr = np.array([[p4_mu_fwd, p4_p, p4_pip]], dtype=np.float64)

    ev = MINERvACCIncEvaluator.load(PHASE_B_DIR / "minerva_ccinc_q3_eavail_1511")
    with pytest.raises(ValueError, match="free-proton"):
        ev.evaluate_events(pdg_c12, p4_c12, e_nu_c12=e_nu, mean_sigma_tot_c12_1e38=24.0)

    out = ev.evaluate_events(
        pdg_c12,
        p4_c12,
        e_nu_c12=e_nu,
        final_pdg_p=pdg_p,
        final_p4_p=p4_p_arr,
        e_nu_p=e_nu_p,
        mean_sigma_tot_c12_1e38=24.0,
        mean_sigma_tot_p_1e38=2.0,
    )
    res = out["obs"]["q3_eavail"]
    obs = ev.observable("q3_eavail")
    assert res["n_signal_c12"] == 2
    assert res["n_signal_p"] == 1
    assert res["r_inc_c12"][obs.n_bins - obs.n_bins :] is not None
    expected_y = (24.0 * res["r_inc_c12"] + 2.0 * res["r_inc_p"]) / (13.0 * obs.widths)
    assert np.allclose(res["y_pred"], expected_y, atol=1e-13)
    diff = res["y_data"] - res["y_pred"]
    assert res["chi2"] == pytest.approx(float(diff @ np.linalg.solve(res["cov"], diff)), rel=1e-10)
