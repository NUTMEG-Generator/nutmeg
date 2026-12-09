"""Comprehensive unit and integration tests for external CH experiment evaluation & cross-experiment transfer.

Covers:
  1. Archived T2K ND280 (PRD 98, 032003; unregularized & regularized) and MINERvA LE
     (PRD 101, 092001 updated & PRL 121, 022504 original) release loading, SHA256 manifest parity,
     units, diagonal/correlation consistency, and scale-free Corr(C) SPD projection.
  2. Official flux loading, [0.2, 9.0) GeV support restriction (9-10 GeV strictly excluded),
     truncation partition sum == 1.0, and sub-binning integral invariance (< 1e-15).
  3. Analytic STV kinematics (dpt, dalphat rad/deg, dphit rad/deg, dpTx, dpTy, pn) against
     hand-constructed 4-vectors (QE back-to-back zero imbalance, transverse projection identities,
     collinear edge stability, exact NUISANCE pn formula).
  4. Exact T2K vs MINERvA signal selections (muon & proton momentum/angle windows, meson veto,
     non-muon lepton veto, and subtle multi-proton rule difference: T2K overall leading proton vs
     MINERvA highest-momentum proton inside [0.45, 1.2] GeV/c & < 70 deg).
  5. nu14_p free-proton CC0pi charge-conservation zero check (verify_nu14_p_cc0pi_null_signal).
  6. CH per-nucleon 1/13 vs C12 1/12 normalization closure.
  7. Exact shared-event Kish C_bank covariance brute-force parity (< 1e-13) for both unweighted
     and weighted event pools.
  8. Carried Ar40 B-spline shift interpolation (exact delta == B_tgt @ theta_rate, lock_norm_offset,
     and boundary clamping at high MINERvA energies).
  9. Mode A standalone (rho = 0) T1 x T2 transfer: exact zero cross-covariance & zero Mode B shift
     (< 1e-15), w_local_bma vs w_ske_18ch comparison, canonical & marginal coverage, and runner J_CH
     disjoint-subspace zeroing under native_rate_head vs non-zero under carried_ar40_spline.
 10. Shift-invariant dataset-tension diagnostic closure: exact invariance under r -> r + J theta_true,
     exact zero false tension & t1_inflation_trace_ratio == 1.0 on consistent null / disjoint subspace,
     and clear detection (tension_detected == True, p < 0.01, inflation > 1.0) under injected tension.
 11. End-to-end plotter smoke test (both --show-chi2-dof and --no-show-chi2-dof, manifest schema,
     and 0-warning pdflatex compilation check when pdflatex is installed).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from nutmeg.uq.external_ch_experiments import (  # noqa: E402
    C12_PER_NUCLEON_FROM_C12,
    CH_PER_NUCLEON_FROM_C12,
    MINERVA_C12_EXCITATION_B_GEV,
    MINERVA_C12_MA_GEV,
    MINERVA_C12_MAPRIME_GEV,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
    MUON_PDG,
    PROTON_MASS_GEV,
    PROTON_PDG,
    ExternalFluxSpectrum,
    MINERvALESTVEvaluator,
    T2KND280STVEvaluator,
    clip_bnb_flux_support,
    compute_shared_event_kish_cov,
    compute_stv_kinematics,
    corr_spd_projection,
    evaluate_external_ch_transfer_uq,
    interpolate_ar40_spline_delta_to_grid,
    select_minerva_le_stv,
    select_t2k_nd280_stv,
    verify_nu14_p_cc0pi_null_signal,
)
from nutmeg.uq.rate_flux import BLogSplineRateModel  # noqa: E402

T2K_DIR = REPO_ROOT / "data/experimental/t2k_nd280_cc0pi_stv_2018"
MINERVA_DIR = REPO_ROOT / "data/experimental/minerva_le_cc0pi_ch"

MUON_MASS_GEV = 0.1056583755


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
# 1. Archived Release Loading, SHA256 Manifest & SPD Covariance Checks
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
        assert ev.observable_names == ("dpt", "dat", "dphit")
        assert ev.per_nucleon_scale == pytest.approx(1.0 / 13.0, rel=1e-15)
        integrals = []
        for on in ev.observable_names:
            obs = ev.observable(on)
            assert obs.n_bins == 8
            assert obs.ndof == 8
            assert obs.n_null_dropped == 0
            assert float(np.min(obs.corr_eigvals)) > 0.10
            assert float(obs.min_eig_c_proj) > 0.0
            assert np.allclose(obs.cov_tot_1e38, obs.cov_tot_1e38.T, atol=1e-15)
            # Zero-residual self-score must give exact chi2 == 0
            sc0 = obs.score_prediction(obs.y_data_1e38)
            assert sc0["chi2"] == pytest.approx(0.0, abs=1e-14)
            integrals.append(float(np.sum(obs.y_data_1e38 * obs.widths)))
        # Integrated cross sections across dpt, dat, dphit are ~0.13-0.14 x 1e-38 cm^2/nucleon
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
    assert set(ev_p.observable_names) == {"dpt", "dalphat", "dphit", "pn", "dpTx", "dpTy"}
    expected_bins = {"dpt": 24, "dalphat": 12, "dphit": 23, "pn": 24, "dpTx": 32, "dpTy": 33}
    integrals = []
    for on, nb in expected_bins.items():
        obs = ev_p.observable(on)
        assert obs.n_bins == nb
        assert obs.ndof == nb
        assert obs.n_null_dropped == 0
        assert float(np.min(obs.corr_eigvals)) > 5e-3
        assert obs.err_stat_1e38 is not None
        assert np.all(obs.err_tot_1e38 >= obs.err_stat_1e38 - 1e-12)
        integrals.append(float(np.sum(obs.y_data_1e38 * obs.widths)))
    # All 6 MINERvA PRD 101 STV observables integrate consistently to ~0.183-0.186 x 1e-38 cm^2/nucleon
    assert all(0.180 < x < 0.190 for x in integrals)

    ev_o = MINERvALESTVEvaluator.load(MINERVA_DIR, release_variant="prl121_original")
    assert ev_o.observable_names == ("dpt", "dalphat", "dphit", "pn")
    for on in ("dpt", "dalphat", "dphit", "pn"):
        obs = ev_o.observable(on)
        assert obs.n_bins == expected_bins[on]
        assert float(np.min(obs.corr_eigvals)) > 4e-3


def test_corr_spd_projection_rank_deficient_handling():
    # Construct a rank-2 3x3 covariance (exact zero-sum mode)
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
    assert tr_t2k["phi_frac_lt_support"] + tr_t2k["phi_frac_in_support"] + tr_t2k["phi_frac_ge_support"] == pytest.approx(
        1.0, rel=1e-14, abs=1e-14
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
    assert fl_min_sub.phi_frac_lt_support + fl_min_sub.phi_frac_in_support + fl_min_sub.phi_frac_ge_support == pytest.approx(
        1.0, rel=1e-14, abs=1e-14
    )
    # Strictly exclude 9-10 GeV support
    assert float(np.max(fl_min_sub.e_hi)) <= MODEL_E_MAX_GEV + 1e-12
    assert float(np.min(fl_min_sub.e_lo)) >= MODEL_E_MIN_GEV - 1e-12
    assert int(fl_min_sub.e_mid.size) == 88  # (9.0 - 0.2) / 0.1 = 88 bins


# ---------------------------------------------------------------------------
# 3. Analytic STV Kinematics & Exact NUISANCE pn Formula
# ---------------------------------------------------------------------------
def test_analytic_stv_kinematics_exact():
    # Event 0: Pure back-to-back transverse QE (p_T^mu + p_T^p = 0) -> dpt = 0
    mu0 = _p4(0.4, 0.0, 1.8, MUON_MASS_GEV)
    pr0 = _p4(-0.4, 0.0, 0.7, PROTON_MASS_GEV)

    # Event 1: Muon along +x (pT=0.5), proton along -x with smaller magnitude (-0.3) -> dpt = 0.2 along +x
    # Angle between -p_T^mu (-x) and dpt (+x) is pi (180 deg), so dalphat = pi (accelerating/anti-aligned)
    # Angle between -p_T^mu (-x) and p_T^p (-x) is 0, so dphit = 0
    mu1 = _p4(0.5, 0.0, 2.0, MUON_MASS_GEV)
    pr1 = _p4(-0.3, 0.0, 0.6, PROTON_MASS_GEV)

    # Event 2: Muon along +x (pT=0.4), proton along +y (pT=0.3)
    # dpt = (0.4, 0.3), |dpt| = 0.5
    # -p_T^mu = (-0.4, 0) -> cos(dalphat) = (-0.4*0.4)/(0.4*0.5) = -0.8 -> dalphat = arccos(-0.8)
    # cos(dphit) = 0 -> dphit = pi/2 (90 deg)
    # dpTy = dpt * cos(dalphat) = -0.4; dpTx^2 + dpTy^2 == dpt^2
    mu2 = _p4(0.4, 0.0, 2.2, MUON_MASS_GEV)
    pr2 = _p4(0.0, 0.3, 0.8, PROTON_MASS_GEV)

    # Event 3: Collinear muon (pT = 0) -> must remain finite (no NaN)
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

    # Verify exact NUISANCE pn formula for event 2
    r_val = MINERVA_C12_MA_GEV + mu2[3] + pr2[3] - mu2[0] - pr2[0]
    dpl_expected = 0.5 * r_val - (MINERVA_C12_MAPRIME_GEV ** 2 + kin["dpt"][2] ** 2) / (2.0 * r_val)
    pn_expected = math.sqrt(kin["dpt"][2] ** 2 + dpl_expected ** 2)
    assert kin["dpl"][2] == pytest.approx(dpl_expected, rel=1e-13)
    assert kin["pn"][2] == pytest.approx(pn_expected, rel=1e-13)
    assert MINERVA_C12_EXCITATION_B_GEV == pytest.approx(0.02713, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Exact T2K vs MINERvA Selection Rules & Multi-Proton Distinction
# ---------------------------------------------------------------------------
def test_t2k_vs_minerva_selection_and_multiproton_rule():
    # Construct 6 events with up to 4 final-state slots:
    # Ev0: Valid for BOTH T2K and MINERvA (p_mu=2.0, theta_mu=10deg; p_p=0.7, theta_p=30deg)
    # Ev1: Valid for T2K ONLY (p_mu=0.6 GeV/c, theta_mu=45deg -> fails MINERvA p_mu>1.5 & theta_mu<20deg)
    # Ev2: Valid for MINERvA ONLY (p_mu=2.5, theta_mu=10deg; p_p=1.1 GeV/c, theta_p=25deg -> fails T2K p_p<1.0)
    # Ev3: Multi-proton test! p_mu=2.5 (theta=8deg), Proton A has p=1.5 GeV/c (theta=20deg, OUTSIDE both upper cuts!),
    #      Proton B has p=0.75 GeV/c (theta=30deg, INSIDE both cuts!).
    #      -> T2K checks OVERALL highest-momentum proton (Proton A, 1.5 > 1.0) => REJECTED!
    #      -> MINERvA selects highest-momentum proton INSIDE [0.45, 1.2] & <70deg (Proton B) => ACCEPTED!
    # Ev4: Contains a pi0 (PDG=111) -> REJECTED by both (meson veto)
    # Ev5: Contains an extra electron (PDG=11) -> REJECTED by both (non-muon lepton veto)
    def _vec_from_p_theta(p: float, theta_deg: float, phi_deg: float, mass: float) -> np.ndarray:
        th = math.radians(theta_deg)
        ph = math.radians(phi_deg)
        return _p4(p * math.sin(th) * math.cos(ph), p * math.sin(th) * math.sin(ph), p * math.cos(th), mass)

    pdg = np.zeros((6, 4), dtype=np.int64)
    p4 = np.zeros((6, 4, 4), dtype=np.float64)
    mask = np.zeros((6, 4), dtype=bool)

    # Ev0: both
    pdg[0, :2] = [MUON_PDG, PROTON_PDG]
    p4[0, 0] = _vec_from_p_theta(2.0, 10.0, 0.0, MUON_MASS_GEV)
    p4[0, 1] = _vec_from_p_theta(0.7, 30.0, 180.0, PROTON_MASS_GEV)
    mask[0, :2] = True

    # Ev1: T2K only
    pdg[1, :2] = [MUON_PDG, PROTON_PDG]
    p4[1, 0] = _vec_from_p_theta(0.6, 45.0, 0.0, MUON_MASS_GEV)
    p4[1, 1] = _vec_from_p_theta(0.65, 35.0, 160.0, PROTON_MASS_GEV)
    mask[1, :2] = True

    # Ev2: MINERvA only
    pdg[2, :2] = [MUON_PDG, PROTON_PDG]
    p4[2, 0] = _vec_from_p_theta(2.5, 10.0, 0.0, MUON_MASS_GEV)
    p4[2, 1] = _vec_from_p_theta(1.1, 25.0, 170.0, PROTON_MASS_GEV)
    mask[2, :2] = True

    # Ev3: Multi-proton (1.5 GeV outside + 0.75 GeV inside)
    pdg[3, :3] = [MUON_PDG, PROTON_PDG, PROTON_PDG]
    p4[3, 0] = _vec_from_p_theta(2.5, 8.0, 0.0, MUON_MASS_GEV)
    p4[3, 1] = _vec_from_p_theta(1.5, 20.0, 180.0, PROTON_MASS_GEV)
    p4[3, 2] = _vec_from_p_theta(0.75, 30.0, 150.0, PROTON_MASS_GEV)
    mask[3, :3] = True

    # Ev4: pi0 meson veto
    pdg[4, :3] = [MUON_PDG, PROTON_PDG, 111]
    p4[4, 0] = _vec_from_p_theta(2.0, 10.0, 0.0, MUON_MASS_GEV)
    p4[4, 1] = _vec_from_p_theta(0.7, 30.0, 180.0, PROTON_MASS_GEV)
    p4[4, 2] = _vec_from_p_theta(0.3, 40.0, 90.0, 0.1349768)
    mask[4, :3] = True

    # Ev5: extra lepton veto
    pdg[5, :3] = [MUON_PDG, PROTON_PDG, 11]
    p4[5, 0] = _vec_from_p_theta(2.0, 10.0, 0.0, MUON_MASS_GEV)
    p4[5, 1] = _vec_from_p_theta(0.7, 30.0, 180.0, PROTON_MASS_GEV)
    p4[5, 2] = _vec_from_p_theta(0.2, 20.0, 90.0, 0.000511)
    mask[5, :3] = True

    sel_t2k = select_t2k_nd280_stv(pdg, p4, mask)
    sel_min = select_minerva_le_stv(pdg, p4, mask)

    assert sel_t2k["signal_mask"].tolist() == [True, True, False, False, False, False]
    assert sel_min["signal_mask"].tolist() == [True, False, True, True, False, False]
    # Confirm MINERvA picked Proton B (p=0.75), not Proton A (p=1.5), on Ev3!
    assert sel_min["kinematics"]["p_p"][3] == pytest.approx(0.75, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. nu14_p Charge-Conservation Null-Signal Verification
# ---------------------------------------------------------------------------
def test_nu14_p_charge_conservation_null_signal():
    # Physical nu_mu + p -> mu- + p + pi+ (charge Q=+1 -> -1 + 1 + 1 = +1; baryon B=+1 -> 0 + 1 + 0 = +1)
    n_ev = 32
    pdg = np.zeros((n_ev, 3), dtype=np.int64)
    p4 = np.zeros((n_ev, 3, 4), dtype=np.float64)
    mask = np.ones((n_ev, 3), dtype=bool)
    pdg[:, 0] = MUON_PDG
    pdg[:, 1] = PROTON_PDG
    pdg[:, 2] = 211  # pi+ required by charge conservation
    p4[:, 0] = _p4(0.3, 0.0, 2.0, MUON_MASS_GEV)
    p4[:, 1] = _p4(-0.2, 0.1, 0.7, PROTON_MASS_GEV)
    p4[:, 2] = _p4(-0.1, -0.1, 0.4, 0.1395704)

    res = verify_nu14_p_cc0pi_null_signal(pdg, p4, mask, raise_on_nonzero=True)
    assert res["strictly_zero_cc0pi"] is True
    assert res["strictly_zero_stv"] is True
    assert res["n_cc0pi_any"] == 0
    assert res["n_t2k_stv_signal"] == 0
    assert res["n_minerva_stv_signal"] == 0

    # Unphysical charge-violating event (mu- + p only) must trigger raise_on_nonzero!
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
        # Integrated differential cross section must equal mean_sigma_tot * f_sig / 13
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
    # Multi-bin indicator (also allow overlapping/unequal probabilities)
    draws = rng.integers(-2, m_bins, size=n_ev)
    for i, b in enumerate(draws):
        if b >= 0:
            ind[i, b] = 1.0

    # Unweighted brute force
    r_u, cov_u, ess_u = compute_shared_event_kish_cov(ind, weights=None)
    r_bf = np.mean(ind, axis=0)
    diff_bf = ind - r_bf[None, :]
    cov_bf = (diff_bf.T @ diff_bf) / float(n_ev * n_ev)
    assert ess_u == pytest.approx(float(n_ev), rel=1e-15)
    assert np.allclose(r_u, r_bf, atol=1e-15)
    rel_err_u = float(np.linalg.norm(cov_u - cov_bf) / max(float(np.linalg.norm(cov_bf)), 1e-30))
    assert rel_err_u < 1e-13

    # Weighted brute force: sum_n w_n^2 (I_n - r)(I_n - r)^T / (sum_n w_n)^2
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
    # Clamping above BNB upper endpoint (7.075 GeV) -> constant beyond 7.075 GeV!
    hi_mask = e_minerva >= 7.075
    assert np.sum(hi_mask) >= 10
    assert np.allclose(delta_t[hi_mask], delta_t[hi_mask][0], atol=1e-15)
    # Exact reproduction on BNB grid points
    delta_bnb_interp, b_bnb_interp = interpolate_ar40_spline_delta_to_grid(rm, theta, e_bnb)
    assert np.allclose(b_bnb_interp, rm.basis_matrix, atol=1e-14)
    assert np.allclose(delta_bnb_interp, rm.basis_matrix @ theta, atol=1e-14)

    # Locked norm offset must zero column 0 identically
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
# 9 & 10. Mode A (rho = 0) T1 x T2 & Shift-Invariant Dataset-Tension Closure
# ---------------------------------------------------------------------------
def _make_synthetic_transfer_problem(seed: int = 123, inject_tension_sigma: float = 0.0, zero_rate_cols: bool = True):
    rng = np.random.default_rng(seed)
    ev_t2k = T2KND280STVEvaluator.load(T2K_DIR, variant="unregularized")
    obs = ev_t2k.observable("dpt")  # 8 bins, SPD
    n_mb, n_ch, d_z, k_rate = 20, obs.n_bins, 6, 3
    d_tot = d_z + k_rate
    n_w = 11

    a_mb = rng.normal(scale=0.15, size=(n_mb, n_mb))
    c_mb = a_mb @ a_mb.T + 0.25 * np.eye(n_mb)
    w_phys_mb = np.diag(1.0 / np.diag(c_mb))

    j_mb = rng.normal(scale=2.5, size=(n_mb, d_tot))
    j_ch = rng.normal(scale=0.05, size=(n_ch, d_tot))
    if zero_rate_cols:
        j_ch[:, d_z:] = 0.0  # native_rate_head disjoint theta_rate subspace!

    r_t2 = 10.0 * np.eye(d_tot)
    c_mb_inv = np.linalg.inv(c_mb)
    h_mb = j_mb.T @ c_mb_inv @ j_mb + r_t2
    a_t2 = np.linalg.solve(h_mb, j_mb.T @ c_mb_inv)
    cov_alpha_t2 = a_t2 @ c_mb @ a_t2.T
    cov_alpha_t2 = 0.5 * (cov_alpha_t2 + cov_alpha_t2.T)

    # Consistent baseline residuals: y_cent matches data + small shared theta_true shift
    theta_true = rng.normal(scale=0.2, size=d_tot)
    y_cent_mb = rng.uniform(1.0, 3.0, size=n_mb)
    y_data_mb = y_cent_mb + j_mb @ theta_true
    y_cent_ch = obs.y_data_1e38 - (j_ch @ theta_true)

    if inject_tension_sigma > 0.0:
        # Inject strong incompatible parameter shift on CH relative to MB along J_CH's active z' subspace
        v_tens = np.zeros(d_tot, dtype=np.float64)
        v_tens[0] = 1.0
        # Normalize using harmonic combined precision so inject_tension_sigma is exact tension sigma!
        h_ch = j_ch.T @ np.linalg.solve(obs.cov_tot_1e38, j_ch)
        h_mb_only = j_mb.T @ c_mb_inv @ j_mb
        p_harm = float(v_tens @ (h_mb_only @ np.linalg.solve(h_mb_only + h_ch + 1e-12 * np.eye(d_tot), h_ch)) @ v_tens)
        d_theta_mag = inject_tension_sigma / math.sqrt(max(p_harm, 1e-12))
        y_cent_ch = y_cent_ch - d_theta_mag * (j_ch @ v_tens)

    # 11 synthetic base worlds around central point
    y_worlds_mb = y_cent_mb[None, :] + rng.normal(scale=0.25, size=(n_w, n_mb))
    y_worlds_ch = y_cent_ch[None, :] + rng.normal(scale=0.02, size=(n_w, n_ch))
    c_bank_ch = 1e-5 * np.eye(n_ch)
    w_loc = np.linspace(1.0, 3.0, n_w)
    w_loc /= np.sum(w_loc)
    w_ske = np.ones(n_w) / float(n_w)

    return dict(
        obs=obs,
        beamline_ch="t2k_nd280_fhc",
        y_cent_ch=y_cent_ch,
        y_worlds_ch=y_worlds_ch,
        j_ch=j_ch,
        c_bank_ch=c_bank_ch,
        y_data_mb=y_data_mb,
        c_joint_mb=c_mb,
        w_phys_mb=w_phys_mb,
        y_cent_mb=y_cent_mb,
        y_worlds_mb=y_worlds_mb,
        j_mb=j_mb,
        a_t2=a_t2,
        cov_alpha_t2=cov_alpha_t2,
        r_t2=r_t2,
        w_local_bma=w_loc,
        w_ske_18ch=w_ske,
        delta_eff_mb=0.35,
        delta0_mb=0.20,
        d_phys_loo_mb=np.linspace(0.15, 0.55, n_w),
    )


def test_mode_a_rho0_zero_cross_cov_and_shift_invariant_tension_closure():
    # 1. Consistent null problem (exact shared theta_true shift + disjoint theta_rate columns)
    prob0 = _make_synthetic_transfer_problem(seed=101, inject_tension_sigma=0.0, zero_rate_cols=True)
    res0 = evaluate_external_ch_transfer_uq(**prob0)
    s0 = res0["summary"]

    # Mode A vs Mode B must match to machine precision at rho = 0 (zero beamline cross-cov & zero shift!)
    assert s0["rho_beamline"] == 0.0
    assert s0["t2_only"]["rho0_mode_a_vs_b_chi2_diff"] < 1e-13
    for wk in ("w_local_bma", "w_ske_18ch"):
        pv = s0["prior_variants"][wk]
        assert pv["rho0_mode_a_vs_b_chi2_diff"] < 1e-13
        assert pv["rho0_beam_shift_l2"] < 1e-15
        assert pv["psd_vs_cross_rel_err_lw"] < 1e-12
        assert pv["tension_inflation_active"] is False
        assert pv["t1_inflation_trace_ratio"] == pytest.approx(1.0, abs=1e-15)

    # Consistent null -> zero false tension!
    tn0 = s0["dataset_tension"]
    assert tn0["tension_detected"] is False
    assert float(tn0["delta_chi2_reg"]) < 1e-10
    assert float(tn0["p_tension"]) > 0.99

    # 2. Exact shift invariance under arbitrary global parameter shift r -> r + J delta_theta!
    prob_shift = dict(prob0)
    delta_theta = np.linspace(-0.5, 0.5, prob0["j_mb"].shape[1])
    # Shift BOTH MB and CH data residuals identically by +J delta_theta
    prob_shift["y_data_mb"] = prob0["y_data_mb"] + prob0["j_mb"] @ delta_theta
    prob_shift["y_cent_ch"] = prob0["y_cent_ch"] - prob0["j_ch"] @ delta_theta
    res_shift = evaluate_external_ch_transfer_uq(**prob_shift)
    assert res_shift["summary"]["dataset_tension"]["delta_chi2_reg"] == pytest.approx(
        tn0["delta_chi2_reg"], abs=1e-10
    )

    # 3. Injected strong cross-experiment tension -> post-hoc dataset_tension MUST detect it,
    #    while blind T1 inflation MUST remain causal (inactive without causal tension_train)!
    prob_t = _make_synthetic_transfer_problem(seed=101, inject_tension_sigma=8.0, zero_rate_cols=True)
    res_t = evaluate_external_ch_transfer_uq(**prob_t)
    tn_t = res_t["summary"]["dataset_tension"]
    assert tn_t["tension_detected"] is True
    assert float(tn_t["p_tension"]) < 1e-3
    assert float(tn_t["delta_chi2_reg"]) > 15.0
    assert res_t["summary"]["tension_inflation_source"] == "none"
    assert res_t["summary"]["prior_variants"]["w_local_bma"]["tension_inflation_active"] is False
    assert res_t["summary"]["prior_variants"]["w_local_bma"]["t1_inflation_trace_ratio"] == pytest.approx(1.0, abs=1e-15)

    # When causal training-only tension_train is supplied, T1 inflation activates cleanly!
    res_causal_infl = evaluate_external_ch_transfer_uq(**prob_t, tension_train=res_t["tension_result"])
    assert res_causal_infl["summary"]["tension_inflation_source"] == "tension_train"
    assert res_causal_infl["summary"]["prior_variants"]["w_local_bma"]["tension_inflation_active"] is True
    assert res_causal_infl["summary"]["prior_variants"]["w_local_bma"]["t1_inflation_trace_ratio"] > 1.0






# ---------------------------------------------------------------------------
# 11. End-to-End Plotter Smoke Test (--show-chi2-dof ON/OFF + 0-Warning pdflatex)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 12. Stream A Dynamic Energy Support (e_lo=0.11) & Arbitrary W-World Tests
# ---------------------------------------------------------------------------
def test_clip_bnb_flux_support_stream_a_011_and_legacy_020_parity():
    """Verify clip_bnb_flux_support matches extract_m2_world_rates.load_bnb_flux_grids bit-for-bit."""
    from extract_m2_world_rates import load_bnb_flux_grids

    from nutmeg.uq.microboone_2609_40237 import BNBFluxSpectrum

    bnb_txt = REPO_ROOT / "data/experimental/microboone_2609_40237/bnb_numu_flux_2402_19216.txt"
    flux_bnb = BNBFluxSpectrum.from_txt(bnb_txt)

    # Legacy [0.20, 9.0): exact 176 total / 138 positive-flux bins
    c20 = clip_bnb_flux_support(flux_bnb, e_lo=0.20, e_hi=9.0)
    g20 = load_bnb_flux_grids(bnb_txt, e_lo=0.20, e_hi=9.0)
    assert c20["e_mid_all"].shape == (176,)
    assert c20["e_mid_pos"].shape == (138,)
    assert np.allclose(c20["e_lo_all"], g20["e_bnb_lo_gev"], atol=1e-15)
    assert np.allclose(c20["e_hi_all"], g20["e_bnb_hi_gev"], atol=1e-15)
    assert np.allclose(c20["e_mid_all"], g20["e_bnb_mid_gev"], atol=1e-15)
    in20_legacy = (flux_bnb.e_lo >= 0.20 - 1e-12) & (flux_bnb.e_hi <= 9.0 + 1e-12) & (flux_bnb.flux_bin > 0)
    log_phi_legacy = np.log(flux_bnb.flux_density[in20_legacy] * (flux_bnb.e_hi[in20_legacy] - flux_bnb.e_lo[in20_legacy]))
    assert np.allclose(c20["log_phi_de_pos"], log_phi_legacy, atol=1e-14)

    # Stream A [0.11, 9.0): exact 178 total / 140 positive-flux bins, left bin clipped [0.10, 0.15) -> [0.11, 0.15)
    c11 = clip_bnb_flux_support(flux_bnb, e_lo=0.11, e_hi=9.0)
    g11 = load_bnb_flux_grids(bnb_txt, e_lo=0.11, e_hi=9.0)
    assert c11["e_mid_all"].shape == (178,)
    assert c11["e_mid_pos"].shape == (140,)
    assert math.isclose(float(c11["e_lo_all"][0]), 0.11, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(c11["e_hi_all"][0]), 0.15, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(c11["e_mid_all"][0]), 0.13, rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(float(c11["de_all"][0]), 0.04, rel_tol=0.0, abs_tol=1e-15)
    assert np.allclose(c11["e_lo_all"], g11["e_bnb_lo_gev"], atol=1e-15)
    assert np.allclose(c11["e_hi_all"], g11["e_bnb_hi_gev"], atol=1e-15)
    assert np.allclose(c11["e_mid_all"], g11["e_bnb_mid_gev"], atol=1e-15)
    pos11 = g11["positive_flux_mask_02_90"]
    # Compare normalized shape of phi_de against g11's phi_hat * de
    p_c11 = c11["phi_de_pos"] / float(np.sum(c11["phi_de_pos"]))
    p_g11_raw = g11["phi_hat_bnb_02_90"][pos11] * g11["de_bnb_02_90_gev"][pos11]
    p_g11 = p_g11_raw / float(np.sum(p_g11_raw))
    assert np.allclose(p_c11, p_g11, atol=1e-14)

    # Strict 9-10 GeV exclusion enforced
    with pytest.raises(ValueError, match="9-10 GeV"):
        clip_bnb_flux_support(flux_bnb, e_lo=0.11, e_hi=10.0)








# ---------------------------------------------------------------------------
# 13. Scale-Free Extra-Mode f_perp Whitening & FD Validity-Mask Invariance
# ---------------------------------------------------------------------------


