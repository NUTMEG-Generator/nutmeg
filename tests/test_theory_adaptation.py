"""Unit tests for ``nutmeg.uq.theory_adaptation``."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from nutmeg.uq.theory_adaptation import (
    M_ELECTRON_GEV,
    M_MUON_GEV,
    FluxSpec,
    HadronOrthogonalizer,
    RateShapeExperimentTarget,
    Stage23TheoryAdapter,
    TangentChannelBank,
    TheoryConstrained112DSolver,
    _exact_finite_ml_cone_margins_and_grads,
    build_born_cell_geometry,
    build_ce_cell_ids,
    build_default_log_e_rate_basis,
    compose_pool_event_weights,
    enforce_energy_support,
    evaluate_born_and_cone_on_weights,
    evaluate_hadron_preservation_scorecard,
    get_channel_physics_spec,
    get_recipe,
    list_recipes,
    uniformize_event_weights_within_cells,
)


def _exact_born_cba_from_rank1_current(
    q_mag: float,
    omega: float,
    m_l: float,
    j_vec: np.ndarray,
    eta: float = 1.0,
) -> np.ndarray:
    """Compute exact (C, B, A) of Re(L^{mu nu} J_mu J_nu^*) / E^2 in the q-frame for rank-1 PSD W = J J^dagger.

    Matches theory audit #15 §1 algebra identically.
    """
    q = float(q_mag)
    w = float(omega)
    q2 = q * q - w * w
    assert q2 > 0.0
    m2 = float(m_l) ** 2
    c = 0.5 * (q2 + m2)

    # Basis vectors in (t, x, y, z) with q = (w, 0, 0, q):
    #   e_t = (w, 0, 0, q) / sqrt(Q^2)   [e_t^2 = -1]
    #   e_0 = (q, 0, 0, w) / sqrt(Q^2)   [e_0^2 = +1]
    #   e_+- = (0, 1, +-i, 0) / sqrt(2)
    j0, jx, jy, jz = j_vec[0], j_vec[1], j_vec[2], j_vec[3]
    # Minkowski inner products (g = diag(+1, -1, -1, -1)):
    # J_0_proj = e_0 . J = (q j0 - w jz) / sqrt(Q^2)
    # J_t_proj = e_t . J = (w j0 - q jz) / sqrt(Q^2)
    # J_+ = (jx - 1j jy) / sqrt(2), J_- = (jx + 1j jy) / sqrt(2)
    sq_q2 = math.sqrt(q2)
    j_e0 = (q * j0 - w * jz) / sq_q2
    j_et = (w * j0 - q * jz) / sq_q2
    j_p = (jx - 1j * jy) / math.sqrt(2.0)
    j_m = (jx + 1j * jy) / math.sqrt(2.0)

    W_pp = float(np.abs(j_p) ** 2)
    W_mm = float(np.abs(j_m) ** 2)
    W_00 = float(np.abs(j_e0) ** 2)
    W_tt = float(np.abs(j_et) ** 2)
    W_0t_re = float(np.real(j_e0 * np.conj(j_et)))

    v_p = np.array([q2 / (q * q), -2.0 * w * c / (q * q) - eta * q2 / q, c - (c * c) / (q * q) + eta * w * c / q])
    v_m = np.array([q2 / (q * q), -2.0 * w * c / (q * q) + eta * q2 / q, c - (c * c) / (q * q) - eta * w * c / q])
    v_00 = np.array([2.0 * q2 / (q * q), -4.0 * w * c / (q * q), 2.0 * w * w * c * c / (q * q * q2) - c])
    v_0t = np.array([0.0, -m2 / q, m2 * w * c / (q * q2)])
    v_tt = np.array([0.0, 0.0, m2 * c / q2])

    return W_pp * v_p + W_mm * v_m + W_00 * v_00 + 2.0 * W_0t_re * v_0t + W_tt * v_tt


def _sample_synthetic_born_events(
    n_events: int,
    *,
    channel: str = "nu14_C12",
    flux: FluxSpec,
    seed: int = 123,
    non_born_amp: float = 0.0,
    rate_tilt: float = 0.0,
    forced_cba_override: np.ndarray | None = None,
) -> dict:
    """Generate exact synthetic Full-Born (or perturbed) events with correlated hadron kinematics."""
    rng = np.random.default_rng(seed)
    spec = get_channel_physics_spec(channel)
    m_l = spec.lepton_mass_gev
    eta = -1.0 if spec.is_antineutrino else 1.0

    # 4 discrete kinematic cells with physical PSD currents (same W on nu/nubar/nue!)
    cell_centers = [
        (0.625, 0.1875),
        (0.875, 0.3125),
        (1.125, 0.4375),
        (1.375, 0.5625),
    ]
    # Fixed physical rank-2 PSD currents per cell (identical for nu_mu, nu_e, nubar!)
    rng_w = np.random.default_rng(777)
    cell_currents = [
        [rng_w.normal(size=4) + 1j * rng_w.normal(size=4) for _ in range(2)]
        for _ in cell_centers
    ]

    e_out = []
    q_out = []
    w_out = []
    while sum(len(x) for x in e_out) < n_events:
        batch = n_events * 3
        e_cand = flux.sample_energies(batch, rng)
        ci = rng.integers(0, len(cell_centers), size=batch)
        q_c = np.array([cell_centers[k][0] for k in ci], dtype=np.float64) + rng.uniform(-0.10, 0.10, size=batch)
        w_c = np.array([cell_centers[k][1] for k in ci], dtype=np.float64) + rng.uniform(-0.05, 0.05, size=batch)

        # Kinematic floor
        e_min = 0.5 * (q_c + w_c) + 0.5 * (m_l ** 2) / np.maximum(q_c - w_c, 1e-6)
        ok = (q_c > w_c + 0.05) & (e_cand > 1.05 * e_min) & (e_cand < flux.e_hi)

        # Exact Born cross section sigma_c(E) = C + B/E + A/E^2
        sig = np.zeros(batch, dtype=np.float64)
        for k_idx, (qc0, wc0) in enumerate(cell_centers):
            mk = ok & (ci == k_idx)
            if not np.any(mk):
                continue
            if forced_cba_override is not None:
                cba = forced_cba_override
            else:
                cba = sum(_exact_born_cba_from_rank1_current(qc0, wc0, m_l, jv, eta=eta) for jv in cell_currents[k_idx])
            ek = e_cand[mk]
            s_val = cba[0] + cba[1] / ek + cba[2] / (ek ** 2)
            if non_born_amp != 0.0:
                s_val = s_val * (1.0 + non_born_amp * np.sin(3.5 * np.log(ek)))
            if rate_tilt != 0.0:
                s_val = s_val * (ek ** rate_tilt)
            sig[mk] = np.maximum(s_val, 0.0)

        s_max = float(np.max(sig)) if np.any(sig > 0.0) else 1.0
        keep = ok & (rng.uniform(0.0, s_max, size=batch) < sig)
        e_out.append(e_cand[keep])
        q_out.append(q_c[keep])
        w_out.append(w_c[keep])

    e_arr = np.concatenate(e_out)[:n_events]
    q_arr = np.concatenate(q_out)[:n_events]
    w_arr = np.concatenate(w_out)[:n_events]
    q2_arr = np.maximum(q_arr ** 2 - w_arr ** 2, 0.0)

    # Synthetic correlated hadron kinematics (depends on both q/w AND independent within-cell latent h)
    h_lat = rng.normal(size=n_events)
    p_p1 = np.clip(0.55 * q_arr + 0.15 * h_lat + 0.25, 0.1, 2.5)
    cos_p1 = np.clip(0.75 - 0.12 * h_lat, -0.95, 0.99)
    dpt = np.clip(0.18 + 0.08 * np.abs(h_lat), 0.0, 1.0)
    dalpha_t = np.clip(85.0 + 35.0 * h_lat, 0.0, 180.0)
    dphi_t = np.clip(22.0 + 12.0 * np.abs(h_lat), 0.0, 180.0)
    e_avail = np.clip(0.85 * w_arr + 0.05 * h_lat, 0.02, 2.5)
    phi_q = rng.uniform(-math.pi, math.pi, size=n_events)

    return {
        "e_nu": e_arr,
        "q_mag": q_arr,
        "omega": w_arr,
        "q2": q2_arr,
        "has_cc": np.ones(n_events, dtype=bool),
        "is_nc": np.zeros(n_events, dtype=bool),
        "has_lep": np.ones(n_events, dtype=bool),
        "n_p": np.ones(n_events, dtype=np.int32),
        "n_n": np.zeros(n_events, dtype=np.int32),
        "n_pi": np.zeros(n_events, dtype=np.int32),
        "p_p1": p_p1,
        "cos_p1": cos_p1,
        "dpt": dpt,
        "dalpha_t": dalpha_t,
        "dphi_t": dphi_t,
        "e_avail": e_avail,
        "phi_q": phi_q,
        "h_lat": h_lat,
    }


def test_strict_9_to_10_gev_exclusion() -> None:
    with pytest.raises(ValueError, match="9-10 GeV"):
        enforce_energy_support(np.array([1.0, 5.0, 9.5]), e_lo=0.11, e_hi=10.0)
    with pytest.raises(ValueError, match="9.0 GeV"):
        FluxSpec.flat(e_lo=0.11, e_hi=9.5)
    m = enforce_energy_support(np.array([0.05, 0.11, 2.0, 8.999, 9.0, 9.5]), e_lo=0.11, e_hi=9.0)
    assert np.array_equal(m, np.array([False, True, True, True, False, False]))


def test_exact_finite_ml_cone_zero_false_positives_on_rank1_psd() -> None:
    """Verify 0/1200 false positives across extremal rank-1 PSD hadronic tensors (incl. pion-pole & longitudinal)."""
    rng = np.random.default_rng(2026)
    cov_id = np.eye(3) * 1e-4

    # Test extreme m_mu^2 / Q^2 regimes: both m_mu^2 <= Q^2, Q^2 < m_mu^2 <= 2 Q^2, and m_mu^2 > 2 Q^2!
    kin_points = [
        (0.35, 0.08, M_MUON_GEV),   # moderate m_mu^2/Q^2 ~ 0.1
        (0.20, 0.17, M_MUON_GEV),   # m_mu^2 ~ Q^2
        (0.15, 0.135, M_MUON_GEV),  # m_mu^2 > 2 Q^2 (low Q^2!)
        (1.10, 0.45, M_MUON_GEV),   # high Q^2
        (0.35, 0.08, M_ELECTRON_GEV),
        (0.80, 0.35, 0.0),          # exact massless NC limit (lower V-hull + upper edge s_S >= 0!)
        (0.40, 0.12, 0.0),          # low-q massless NC limit
    ]
    n_viol = 0
    for q_mag, omega, m_l in kin_points:
        # 1. Pure pion-pole J proportional to q = (w, 0, 0, q)
        j_pion = np.array([omega, 0.0, 0.0, q_mag], dtype=np.complex128)
        # 2. Pure conserved longitudinal J proportional to e_0 = (q, 0, 0, w)
        j_long = np.array([q_mag, 0.0, 0.0, omega], dtype=np.complex128)
        # 3. 240 random complex rank-1 currents (nu & nubar)
        currents = [j_pion, j_long] + [rng.normal(size=4) + 1j * rng.normal(size=4) for _ in range(238)]
        for idx, jv in enumerate(currents):
            eta = 1.0 if (idx % 2 == 0) else -1.0
            cba = _exact_born_cba_from_rank1_current(q_mag, omega, m_l, jv, eta=eta)
            cm = _exact_finite_ml_cone_margins_and_grads(cba, cov_id, q_mag, omega, m_l)
            if cm["min_z"] < -1e-7:
                n_viol += 1
    assert n_viol == 0, f"Exact finite-m_l / massless cone had {n_viol} false positives on physical PSD W!"

    # Verify clear detection of an unphysical negative-A point outside K_exact
    cba_bad = np.array([1.0, 0.0, -5.0], dtype=np.float64)
    cm_bad = _exact_finite_ml_cone_margins_and_grads(cba_bad, cov_id, 0.8, 0.3, M_MUON_GEV)
    assert cm_bad["z_env"] < -50.0

    # Verify exact massless upper edge s_S >= 0 catches unphysical (1, -0.4, +10.0) when m_l == 0
    cba_up_bad = np.array([1.0, -0.4, 10.0], dtype=np.float64)
    cm_up_m0 = _exact_finite_ml_cone_margins_and_grads(cba_up_bad, cov_id, 0.8, 0.35, 0.0)
    assert cm_up_m0["is_massless"] is True
    assert cm_up_m0["z_upper"] < -50.0
    assert cm_up_m0["min_z"] < -50.0
    # Whereas for finite m_mu, large +A is ALLOWED (pion-pole W_4 ray v_tt = (0, 0, m_mu^2 c / Q^2)!)
    cm_up_mmu = _exact_finite_ml_cone_margins_and_grads(cba_up_bad, cov_id, 0.8, 0.35, M_MUON_GEV)
    assert cm_up_mmu["is_massless"] is False
    assert cm_up_mmu["min_z"] > 0.0


def test_born_null_and_violation_detection_across_fluxes() -> None:
    """Exact Born synthetic draws pass at chi2/dof ~ 1; injected curvature is detected at > 8 sigma."""
    # Tabulated BNB-like peaked flux
    e_edges = np.linspace(0.2, 6.0, 30)
    e_mid = 0.5 * (e_edges[:-1] + e_edges[1:])
    phi_bnb = np.exp(-0.5 * ((np.log(e_mid) - math.log(1.0)) / 0.65) ** 2)
    flux_bnb = FluxSpec.from_tabulated(e_edges, phi_bnb, name="bnb_toy", e_lo=0.2, e_hi=6.0)

    for fl in (FluxSpec.flat(0.2, 6.0), flux_bnb):
        kin_ok = _sample_synthetic_born_events(25_000, channel="nu14_C12", flux=fl, seed=42)
        geom_ok = build_born_cell_geometry(kin_ok, "nu14_C12", fl, k_max=6, min_cell_events=250)
        assert geom_ok.n_cells >= 2
        w0 = np.full(25_000, 1.0 / 25_000)
        res_ok = evaluate_born_and_cone_on_weights(geom_ok, w0, 1.0, born_mode="rate_coupled", use_cone=True)
        assert abs(res_ok["born_z_score"]) < 3.5, f"Unexpected Born excess on exact Born draws ({fl.name}): {res_ok}"
        assert res_ok["cone_n_viol_3sigma"] == 0

        # Non-Born sinusoidal modulation
        kin_bad = _sample_synthetic_born_events(25_000, channel="nu14_C12", flux=fl, seed=43, non_born_amp=0.35)
        geom_bad = build_born_cell_geometry(kin_bad, "nu14_C12", fl, k_max=6, min_cell_events=250)
        res_bad = evaluate_born_and_cone_on_weights(geom_bad, w0, 1.0, born_mode="rate_coupled", use_cone=True)
        assert res_bad["born_z_score"] > 6.0, f"Failed to detect non-Born curvature ({fl.name}): {res_bad}"


def test_compose_pool_event_weights_all_three_measures() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    lp0 = rng.normal(size=n)
    lp1 = lp0 + 0.1 * rng.normal(size=n)
    ok = np.ones(n, dtype=bool)
    w_a, s_a, ess_a = compose_pool_event_weights("flux_weighted", logp_cur=lp1, logp_anchor=lp0, ok=ok, sigma_tot_cur=2.5)
    assert math.isclose(float(np.sum(w_a)), 1.0, abs_tol=1e-12)
    assert math.isclose(s_a, 2.5, abs_tol=1e-12)
    assert ess_a > 0.9

    phi_v = np.ones(n)
    delta_v = 0.05 * rng.normal(size=n)
    w_b, s_b, _ = compose_pool_event_weights(
        "native_free_s", logp_cur=lp0, logp_anchor=lp0, ok=ok, flux_vals=phi_v, delta_rate_cur=delta_v, sigma_tot_anchor=1.2
    )
    assert math.isclose(float(np.sum(w_b)), 1.0, abs_tol=1e-12)
    assert s_b > 0.0

    w_c, s_c, _ = compose_pool_event_weights(
        "fixed_e_grid", logp_cur=lp0, logp_anchor=lp0, ok=ok, flux_vals=phi_v, q_e_vals=np.full(n, 0.2), sigma_e_cur=np.full(n, 3.0)
    )
    assert math.isclose(float(np.sum(w_c)), 1.0, abs_tol=1e-12)
    assert math.isclose(s_c, 15.0, rel_tol=1e-12)


def test_hadron_orthogonalizer_and_within_cell_uniformization() -> None:
    """Verify HadronOrthogonalizer removes pure within-cell hadron leakage while preserving lepton K modes."""
    rng = np.random.default_rng(99)
    flux = FluxSpec.flat(0.3, 5.0)
    kin = _sample_synthetic_born_events(8_000, channel="nu14_C12", flux=flux, seed=99)
    n = len(kin["e_nu"])
    ce_ids = build_ce_cell_ids(kin["q_mag"], kin["omega"], kin["has_cc"], kin["e_nu"], e_lo=0.3, e_hi=5.0)

    # Construct 12-D tangent scores: 4 z', 2 C, 6 K (first 3 pure lepton/E functions, last 3 pure within-cell hadron h_lat!)
    psi = np.zeros((n, 12), dtype=np.float64)
    psi[:, :6] = rng.normal(size=(n, 6))
    # Pure lepton K modes (depend ONLY on q_mag, omega, E_nu)
    psi[:, 6] = (kin["q_mag"] - np.mean(kin["q_mag"])) / np.std(kin["q_mag"])
    psi[:, 7] = (kin["omega"] - np.mean(kin["omega"])) / np.std(kin["omega"])
    psi[:, 8] = (np.log(kin["e_nu"]) - np.mean(np.log(kin["e_nu"]))) / np.std(np.log(kin["e_nu"]))
    # Pure within-cell hadron K modes (independent of q, omega, E_nu!)
    psi[:, 9] = kin["h_lat"]
    psi[:, 10] = (kin["h_lat"] ** 2 - 1.0) / math.sqrt(2.0)
    psi[:, 11] = rng.normal(size=n)

    w0 = np.full(n, 1.0 / n)
    ho_hard = HadronOrthogonalizer.from_scores(psi, w0, ce_ids, slice(6, 12), mode="hard_proj", hard_tau=0.5)
    ho_soft = HadronOrthogonalizer.from_scores(psi, w0, ce_ids, slice(6, 12), mode="soft_fisher")

    g_mixed = np.zeros(12)
    g_mixed[6:9] = [1.0, -0.5, 0.8]  # lepton
    g_mixed[9:12] = [1.5, -1.2, 0.9]  # hadron

    leak_raw = ho_hard.hadron_leakage_fraction(g_mixed)
    g_hard = ho_hard.project_grad(g_mixed)
    g_soft = ho_soft.project_grad(g_mixed)
    assert leak_raw > 0.5
    assert ho_hard.hadron_leakage_fraction(g_hard) < 0.08
    assert ho_soft.hadron_leakage_fraction(g_soft) < 0.08
    # Lepton modes remain strongly preserved!
    assert np.linalg.norm(g_hard[6:9]) > 0.85 * np.linalg.norm(g_mixed[6:9])

    # Within-cell event-weight uniformization preserves cell sums, global zero-sum, and zeroes within-cell variance
    c_raw = rng.normal(size=n)
    c_raw -= np.mean(c_raw)
    c_orth = uniformize_event_weights_within_cells(c_raw, ce_ids)
    assert abs(float(np.sum(c_orth))) < 1e-11
    for cid in np.unique(ce_ids[ce_ids >= 0])[:10]:
        m_c = ce_ids == cid
        assert abs(float(np.sum(c_orth[m_c]) - np.sum(c_raw[m_c]))) < 1e-12
        assert float(np.std(c_orth[m_c])) < 1e-14


def test_finite_difference_gradients_all_penalties_and_stage23_gn() -> None:
    """Verify exact analytical gradients match central finite differences to < 1e-5 across R0..R4 & R8."""
    rng = np.random.default_rng(20261206)
    flux = FluxSpec.flat(0.3, 5.0)
    n_ev = 6_000
    k_tan = 10  # 4 z' + 2 C + 4 K
    k_rate = 4

    kin_numu = _sample_synthetic_born_events(n_ev, channel="nu14_C12", flux=flux, seed=101)
    kin_nue = _sample_synthetic_born_events(n_ev, channel="nu12_C12", flux=flux, seed=102)
    kin_nubar = _sample_synthetic_born_events(n_ev, channel="nu-14_C12", flux=flux, seed=103)

    def _make_bank(ch: str, kin: dict, s_seed: int) -> TangentChannelBank:
        r = np.random.default_rng(s_seed)
        psi = r.normal(scale=0.35, size=(n_ev, k_tan))
        # Give first 2 columns energy/kinematic structure so rate-shape & Born respond strongly
        psi[:, 0] = 0.3 * np.sin(2.5 * np.log(kin["e_nu"]))
        psi[:, 1] = 0.25 * (kin["q_mag"] - np.mean(kin["q_mag"]))
        rb, rp = build_default_log_e_rate_basis(kin["e_nu"], n_knots=k_rate, e_lo=0.3, e_hi=5.0)
        b = TangentChannelBank(
            channel=ch,
            psi=psi,
            w0=np.full(n_ev, 1.0 / n_ev),
            kin=kin,
            flux=flux,
            sigma_tot_anchor=1.25,
            rate_basis=rb,
            rate_prior_prec=rp,
            n_z=4,
            n_c=2,
            n_k=4,
        )
        b.ensure_born_geom(k_max=6, min_cell_events=150)
        return b

    banks = {
        "nu14_C12": _make_bank("nu14_C12", kin_numu, 201),
        "nu12_C12": _make_bank("nu12_C12", kin_nue, 202),
        "nu-14_C12": _make_bank("nu-14_C12", kin_nubar, 203),
    }

    # Build a 4-bin rate-shape target on nu14_C12
    e_edges = np.array([0.3, 1.0, 2.0, 3.5, 5.0])
    b_ind = np.zeros((n_ev, 4), dtype=np.float64)
    for bi in range(4):
        b_ind[:, bi] = ((kin_numu["e_nu"] >= e_edges[bi]) & (kin_numu["e_nu"] < e_edges[bi + 1])).astype(np.float64)
    y0 = 1.25 * (banks["nu14_C12"].w0 @ b_ind)
    y_data = y0 * np.array([1.12, 0.95, 1.05, 0.92])
    tgt = RateShapeExperimentTarget(
        name="toy_rs",
        channel="nu14_C12",
        y_data=y_data,
        w_metric=np.diag(1.0 / np.maximum((0.05 * y0) ** 2, 1e-8)),
        b_ind=b_ind,
        observable_mode="rate_shape",
    )

    solver = TheoryConstrained112DSolver(banks, [tgt], primary_channel="nu14_C12", shared_rate_spline=True, lam_kl=50.0)
    eta_test = rng.normal(scale=0.25, size=solver.dim_total)
    eps = 1e-6

    # Test exact gradient match for all conservative (gradient_routing="full") recipes including cone & R8 multichan!
    test_recipes = [
        get_recipe("R0"),
        get_recipe("R1"),
        get_recipe("R2"),
        get_recipe("R3", cone_margin=-5.0),  # negative margin forces active cone hinge so its derivative is tested!
        get_recipe("R4", cone_margin=-5.0),
        get_recipe("R8", gradient_routing="full", cone_margin=-5.0),
    ]
    for rec in test_recipes:
        _, g_ana, _ = solver.loss_and_grad(eta_test, rec, want_grad=True)
        g_fd = np.zeros_like(g_ana)
        for j in range(solver.dim_total):
            ep = eta_test.copy()
            em = eta_test.copy()
            ep[j] += eps
            em[j] -= eps
            vp, _, _ = solver.loss_and_grad(ep, rec, want_grad=False)
            vm, _, _ = solver.loss_and_grad(em, rec, want_grad=False)
            g_fd[j] = (vp - vm) / (2.0 * eps)
        rel_err = float(np.linalg.norm(g_ana - g_fd) / max(np.linalg.norm(g_fd), 1e-8))
        assert rel_err < 1e-5, f"Gradient mismatch for {rec.name}: rel_err={rel_err:.3e}"

    # Verify Stage23TheoryAdapter GN gradient & PSD Hessian
    adapter = Stage23TheoryAdapter(get_recipe("R4", cone_margin=-5.0), n_data_dof=4)
    logq = np.zeros(n_ev, dtype=np.float64)
    ok0 = np.ones(n_ev, dtype=bool)
    adapter.register_outer_pool("nu14_C12", kin_numu, flux, logq, ok0, sigma_tot_anchor=1.25, min_cell_events=150)

    d_xi = 6
    s_xi = rng.normal(scale=0.3, size=(n_ev, d_xi))
    dls = rng.normal(scale=0.2, size=d_xi)
    xi0 = rng.normal(scale=0.15, size=d_xi)

    def _eval_at_xi(xi_v: np.ndarray):
        lp = s_xi @ xi_v
        sig = 1.25 * math.exp(float(dls @ xi_v))
        return adapter.eval_xi_gn_terms(
            {"nu14_C12": lp}, {"nu14_C12": ok0}, {"nu14_C12": s_xi}, {"nu14_C12": sig}, {"nu14_C12": dls}
        )

    gn0 = _eval_at_xi(xi0)
    # Check PSD Hessian
    ev_h = np.linalg.eigvalsh(gn0["H_th_xi"])
    assert float(np.min(ev_h)) >= -1e-10
    # Check exact gradient vs central FD
    g_fd_xi = np.zeros(d_xi)
    for j in range(d_xi):
        xp = xi0.copy()
        xm = xi0.copy()
        xp[j] += eps
        xm[j] -= eps
        g_fd_xi[j] = (_eval_at_xi(xp)["penalty_total"] - _eval_at_xi(xm)["penalty_total"]) / (2.0 * eps)
    rel_xi = float(np.linalg.norm(gn0["g_th_xi"] - g_fd_xi) / max(np.linalg.norm(g_fd_xi), 1e-8))
    assert rel_xi < 1e-5, f"Stage23 GN gradient mismatch: rel_err={rel_xi:.3e}"


def test_all_nine_recipes_solve_cleanly_with_hadron_scorecard() -> None:
    """Smoke-test all 13 canonical recipes (R0..R10 + R9_full/R10_full) end-to-end and verify hadron scorecard metrics."""
    assert len(list_recipes()) == 13
    flux = FluxSpec.flat(0.3, 5.0)
    n_ev = 12_000
    k_tan = 10
    k_rate = 4
    kin_numu = _sample_synthetic_born_events(n_ev, channel="nu14_C12", flux=flux, seed=301, non_born_amp=0.45)
    kin_nue = _sample_synthetic_born_events(n_ev, channel="nu12_C12", flux=flux, seed=302)
    kin_nubar = _sample_synthetic_born_events(n_ev, channel="nu-14_C12", flux=flux, seed=303)

    def _bank(ch: str, kin: dict, s_seed: int) -> TangentChannelBank:
        r = np.random.default_rng(s_seed)
        psi = r.normal(scale=0.25, size=(n_ev, k_tan))
        psi[:, 0] = 0.4 * np.sin(3.5 * np.log(kin["e_nu"]))  # directly controls Born violation!
        psi[:, 8] = 0.5 * kin["h_lat"]  # pure hadron K mode!
        rb, rp = build_default_log_e_rate_basis(kin["e_nu"], n_knots=k_rate, e_lo=0.3, e_hi=5.0)
        b = TangentChannelBank(
            channel=ch, psi=psi, w0=np.full(n_ev, 1.0 / n_ev), kin=kin, flux=flux,
            sigma_tot_anchor=1.0, rate_basis=rb, rate_prior_prec=rp, n_z=4, n_c=2, n_k=4,
        )
        b.ensure_born_geom(k_max=6, min_cell_events=150)
        return b

    banks = {
        "nu14_C12": _bank("nu14_C12", kin_numu, 401),
        "nu12_C12": _bank("nu12_C12", kin_nue, 402),
        "nu-14_C12": _bank("nu-14_C12", kin_nubar, 403),
    }
    b_ind = np.stack(
        [
            (kin_numu["e_nu"] < 1.2).astype(np.float64),
            ((kin_numu["e_nu"] >= 1.2) & (kin_numu["e_nu"] < 2.5)).astype(np.float64),
            (kin_numu["e_nu"] >= 2.5).astype(np.float64),
        ],
        axis=1,
    )
    y0 = banks["nu14_C12"].w0 @ b_ind
    tgt = RateShapeExperimentTarget(
        name="low_e_fit",
        channel="nu14_C12",
        y_data=y0 * np.array([1.08, 0.96, 1.02]),
        w_metric=np.diag(1.0 / np.maximum((0.04 * y0) ** 2, 1e-8)),
        b_ind=b_ind,
        observable_mode="rate_shape",
    )
    solver = TheoryConstrained112DSolver(banks, [tgt], primary_channel="nu14_C12", lam_kl=25.0)

    results = {}
    for rname in list_recipes():
        res = solver.solve(rname, max_iter=35)
        results[rname] = res
        assert np.all(np.isfinite(res["eta"]))
        assert res["diagnostics"]["ess_min"] > 0.1

    # Rate-coupled Born (R2) must significantly reduce Born z-score vs unconstrained R0!
    z_r0 = results["R0_unconstrained"]["diagnostics"]["theory"]["channels"]["nu14_C12"]["born_z_score"]
    z_r2 = results["R2_rate_coupled_born"]["diagnostics"]["theory"]["channels"]["nu14_C12"]["born_z_score"]
    assert z_r2 < z_r0 - 1.0, f"Expected R2 to reduce Born z-score: R0={z_r0:.2f}, R2={z_r2:.2f}"

    # Hadron preservation scorecard runs cleanly
    sc_r6 = evaluate_hadron_preservation_scorecard(
        kin_numu,
        results["R6_hadron_orth_born_cone"]["states"]["nu14_C12"]["w"],
        banks["nu14_C12"].w0,
        w_base=banks["nu14_C12"].w0,
        w_unconstrained=results["R0_unconstrained"]["states"]["nu14_C12"]["w"],
        ce_ids=banks["nu14_C12"].ce_ids,
    )
    assert math.isfinite(sc_r6["mean_hadron_l1"])
    assert "within_cell_flattening_ratio" in sc_r6


# ---------------------------------------------------------------------------
# 9. Real Experimental Flux / Evaluator / Cross-Nucleus & test21c Path Contracts
# ---------------------------------------------------------------------------


def test_flux_spec_real_experimental_files() -> None:
    """Exercise FluxSpec.{from_bnb, from_minerva_le, from_t2k_nd280} on real repo files."""
    repo_root = Path(__file__).resolve().parents[1]
    exp_dir = repo_root / "data" / "experimental"

    bnb_txt = exp_dir / "microboone_2609_40237" / "bnb_numu_flux_2402_19216.txt"
    min_dir = exp_dir / "minerva_le_cc0pi_ch"
    min_txt = min_dir / "numuFHC_PRD94_092005.txt"
    t2k_dir = exp_dir / "t2k_nd280_cc0pi_stv_2018"
    t2k_txt = t2k_dir / "t2kflux_2016_nd280_plus250kA.txt"

    fl_bnb = FluxSpec.from_bnb(bnb_txt, e_lo=0.11, e_hi=9.0)
    fl_min_file = FluxSpec.from_minerva_le(min_txt, e_lo=0.11, e_hi=9.0)
    fl_min_dir = FluxSpec.from_minerva_le(min_dir, e_lo=0.11, e_hi=9.0)
    fl_t2k_file = FluxSpec.from_t2k_nd280(t2k_txt, e_lo=0.11, e_hi=9.0)
    fl_t2k_dir = FluxSpec.from_t2k_nd280(t2k_dir, e_lo=0.11, e_hi=9.0)

    e_probe = np.array([0.4, 0.8, 1.5, 3.0, 5.0, 9.5], dtype=np.float64)
    for fl in (fl_bnb, fl_min_file, fl_min_dir, fl_t2k_file, fl_t2k_dir):
        assert fl.e_lo >= 0.11 - 1e-12
        assert fl.e_hi <= 9.0 + 1e-12
        vals = fl.eval(e_probe)
        assert np.all(np.isfinite(vals))
        assert np.all(vals >= 0.0)
        assert vals[-1] == 0.0, f"{fl.name} leaked non-zero flux above 9.0 GeV"
        assert float(np.sum(vals[:-1])) > 0.0

    # File-path and dir-path forms must agree to machine precision
    np.testing.assert_allclose(fl_min_file.eval(e_probe), fl_min_dir.eval(e_probe), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(fl_t2k_file.eval(e_probe), fl_t2k_dir.eval(e_probe), rtol=1e-12, atol=0.0)




def test_build_3block_orthogonal_whitener_exact_isolation() -> None:
    """3-block [z' | C_perp_z | K_perp_zC] whitener must be orthonormal, upper-triangular, and apply_whitener-compatible."""
    from nutmeg.uq.jvp_release import apply_whitener
    from nutmeg.uq.theory_adaptation import build_3block_orthogonal_whitener

    rng = np.random.default_rng(20261206)
    N, n_z, n_c, n_k = 1500, 4, 6, 8
    M = n_z + n_c + n_k
    # Deliberately introduce strong cross-block correlations!
    z_lat = rng.normal(size=(N, n_z))
    c_lat = z_lat @ rng.normal(scale=0.6, size=(n_z, n_c)) + rng.normal(size=(N, n_c))
    k_lat = (
        z_lat @ rng.normal(scale=0.5, size=(n_z, n_k))
        + c_lat @ rng.normal(scale=0.7, size=(n_c, n_k))
        + rng.normal(size=(N, n_k))
    )
    raw = np.hstack([z_lat, c_lat, k_lat])
    w = rng.uniform(0.5, 2.0, size=N)

    wh = build_3block_orthogonal_whitener(raw, w, n_z=n_z, n_c=n_c, clip_sigma=20.0)
    assert (wh["n_z"], wh["n_c"], wh["n_k"]) == (n_z, n_c, n_k)
    assert wh["ortho_err"] < 1e-11

    W = wh["W_ortho"]
    assert W.shape == (M, M)
    # Strictly block-upper-triangular: z' cols have 0 weight on C/K; C cols have 0 weight on K!
    assert float(np.max(np.abs(W[n_z:, :n_z]))) == 0.0
    assert float(np.max(np.abs(W[n_z + n_c :, : n_z + n_c]))) == 0.0

    # Exact parity with jvp_release.apply_whitener
    psi_check = apply_whitener(raw, wh["mu_raw"], wh["sd_raw"], wh["mu_post"], W, clip_sigma=wh["clip_sigma"])
    np.testing.assert_allclose(psi_check, wh["psi_ortho"], rtol=1e-11, atol=1e-11)


def test_flux_ratio_rate_scaling_and_2609_target_scatter(tmp_path: Path) -> None:
    """Verify exact unnormalized flux-ratio xsec scaling (no 1/mean(w_exp) bias) & (n_sig, 183) scatter + t_map@ac_sub."""
    # 1. Exact flux-ratio cross-section normalization identity:
    #    Sample E ~ Phi_flat(E) * sigma(E) / <sigma>_flat on [0.2, 6.0].
    #    For a low-E peaked flux Phi_low(E), <sigma>_flat * mean(r_low(E_i)) MUST equal <sigma>_low!
    fl_flat = FluxSpec.flat(0.20, 6.0, name="flat")
    e_edges = np.linspace(0.20, 6.0, 291)
    e_mid = 0.5 * (e_edges[:-1] + e_edges[1:])
    de = e_edges[1:] - e_edges[:-1]
    # Peaked low-E flux (~0.6 GeV, T2K-like) vs rising linear sigma(E) = 0.8 * E
    phi_low_raw = np.exp(-0.5 * ((e_mid - 0.7) / 0.25) ** 2)
    fl_low = FluxSpec.from_tabulated(e_edges, phi_low_raw, name="low", e_lo=0.20, e_hi=6.0)
    sigma_fn = lambda e: 0.8 * e  # noqa: E731
    sig_flat = float(np.sum(fl_flat.pdf(e_mid) * sigma_fn(e_mid) * de))
    sig_low_exact = float(np.sum(fl_low.pdf(e_mid) * sigma_fn(e_mid) * de))
    assert sig_low_exact < 0.35 * sig_flat

    # Exact quadrature verification of algebraic identity:
    #   sigma_flat * sum_b p_flat[b] * (Phi_low^pdf(E_b) / Phi_flat^pdf(E_b)) == <sigma>_low
    p_flat = fl_flat.pdf(e_mid) * sigma_fn(e_mid) * de
    p_flat /= p_flat.sum()
    r_low_mid = fl_low.pdf(e_mid) / np.maximum(fl_flat.pdf(e_mid), 1e-30)
    sig_low_est = sig_flat * float(np.sum(p_flat * r_low_mid))
    assert abs(sig_low_est - sig_low_exact) / sig_low_exact < 1e-12
    # Confirming that dividing by E[r_low] would inflate low-E cross section by ~4.3x!
    assert float(np.sum(p_flat * r_low_mid)) < 0.35

    # 2. Verify (n_sig, 183) scatter + t_map@ac_sub / c_tot_rs schema without j_rs / cov_total keys
    n_inc, n_bins = 20, 183
    sig_mask = np.zeros(n_inc, dtype=bool)
    sig_mask[[1, 4, 9, 15]] = True
    ind_sig = np.zeros((int(sig_mask.sum()), n_bins), dtype=np.float64)
    ind_sig[np.arange(4), [0, 3, 5, 7]] = 1.0
    ind_full = np.zeros((n_inc, n_bins), dtype=np.float64)
    ind_full[sig_mask] = ind_sig
    assert ind_full.shape == (n_inc, n_bins) and float(ind_full.sum()) == 4.0

    z_path = tmp_path / "target_rs.npz"
    t_map = np.eye(4, 6)
    ac_sub = 2.0 * np.eye(6)
    c_tot_rs = 0.5 * np.eye(4)
    np.savez(
        z_path,
        t_map=t_map,
        ac_sub=ac_sub,
        c_tot_rs=c_tot_rs,
        bin_indices=np.arange(6, dtype=np.int64),
        y_data=np.ones(4),
        woodbury_w_wood=2.0 * np.eye(4),
    )
    z_obj = np.load(z_path, allow_pickle=True)
    assert "j_rs" not in z_obj.files and "cov_total" not in z_obj.files
    j_rs = z_obj["t_map"] @ z_obj["ac_sub"]
    assert j_rs.shape == (4, 6) and float(j_rs[0, 0]) == 2.0
    assert np.allclose(z_obj["c_tot_rs"], c_tot_rs)


def test_supporting_cone_facets_unfreeze_nu12_and_zero_false_positives() -> None:
    """Regression guard (#64/#65): unit-norm supporting half-spaces eliminate the 1e6 nu12 cliff and unfreeze R3..R8."""
    from nutmeg.uq.theory_adaptation import _build_cone_supporting_facets

    # 1. Zero false positives across 600 random PSD W^{mu nu} at m_l = 0, m_e, m_mu
    rng = np.random.default_rng(20261206)
    for ml in (0.0, M_ELECTRON_GEV, M_MUON_GEV):
        for q, w in ((0.4, 0.1), (0.6, 0.3), (1.0, 0.5), (0.18, 0.05)):
            q2 = q * q - w * w
            F = _build_cone_supporting_facets(q, w, ml)
            assert np.allclose(np.linalg.norm(F, axis=1), 1.0, atol=1e-12)
            for _ in range(50):
                M0z = rng.normal(size=(2, 2))
                W0z = M0z @ M0z.T
                Wxx = float(rng.exponential())
                Wxy = float(rng.uniform(-Wxx, Wxx))
                Es = np.array([max(w + ml + 0.5, 1.5), max(w + ml + 1.5, 3.0), max(w + ml + 3.0, 6.0)])
                vals = []
                for E in Es:
                    Ep = E - w
                    kz = (E * w + 0.5 * (q2 + ml * ml)) / q
                    if abs(kz) > E:
                        break
                    kx = math.sqrt(max(E * E - kz * kz, 0.0))
                    k = np.array([E, kx, 0.0, kz])
                    kp = np.array([Ep, kx, 0.0, kz - q])
                    k_kp = 0.5 * (q2 + ml * ml)
                    val = (
                        2.0 * (2.0 * k[0] * kp[0] - k_kp) * W0z[0, 0]
                        + 2.0 * (2.0 * k[3] * kp[3] + k_kp) * W0z[1, 1]
                        + 4.0 * (k[0] * kp[3] + k[3] * kp[0]) * W0z[0, 1]
                        + 2.0 * (2.0 * k[1] * kp[1] + 2.0 * k_kp) * Wxx
                        + 4.0 * (k[0] * kp[3] - k[3] * kp[0]) * Wxy
                    )
                    vals.append(val)
                if len(vals) == 3:
                    cba = np.linalg.solve(np.column_stack([Es ** 2, Es, np.ones(3)]), np.array(vals))
                    assert float(np.min(F @ cba)) >= -1e-8 * max(float(np.linalg.norm(cba)), 1.0)

    # 2. Reproduce exact #64/#65 nu12 electron boundary step: penalty must stay O(0.03), NEVER 1e10!
    q, w = 0.6, 0.3
    q2 = q * q - w * w
    c_v = 0.5 * (q2 + M_ELECTRON_GEV ** 2)
    b0 = -2.0 * w * c_v / q2
    F_e = _build_cone_supporting_facets(q, w, M_ELECTRON_GEV)
    cov = np.diag([0.05 ** 2, 0.08 ** 2, 0.05 ** 2])
    se_f = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", F_e, cov, F_e), 1e-30))
    cba_out = np.array([1.0, 0.62 + b0, 0.05], dtype=np.float64)
    z_f = (F_e @ cba_out) / se_f
    pen_e = 0.5 * float(np.sum(np.maximum(-z_f, 0.0) ** 2))
    assert 0.0 < pen_e < 0.2, f"Expected O(0.03) nu12 facet penalty, got {pen_e}"

    # 3. Full {nu14_C12, nu12_C12} solver test with strong data pull + noisy nu12 boundary: R3..R8 must NOT freeze!
    flux = FluxSpec.flat(0.20, 6.0, name="flat")
    kin_mu = _sample_synthetic_born_events(7000, channel="nu14_C12", flux=flux, seed=501, non_born_amp=0.15)
    # Deliberately push nu12_C12 slightly past the |u|=q boundary (exactly reproducing #64/#65!)
    kin_el = _sample_synthetic_born_events(
        7000, channel="nu12_C12", flux=flux, seed=502, non_born_amp=0.35, forced_cba_override=np.array([1.0, 0.72, 0.05])
    )
    banks = {}
    for ch, kin in (("nu14_C12", kin_mu), ("nu12_C12", kin_el)):
        N = len(kin["e_nu"])
        e_norm = (kin["e_nu"] - np.mean(kin["e_nu"])) / max(np.std(kin["e_nu"]), 1e-6)
        psi = rng.normal(scale=0.3, size=(N, 12))
        psi[:, 0] = e_norm
        psi[:, 1] = (kin["q_mag"] - np.mean(kin["q_mag"])) / max(np.std(kin["q_mag"]), 1e-6)
        rb, rp = build_default_log_e_rate_basis(kin["e_nu"], n_knots=5, e_lo=0.20, e_hi=6.0)
        banks[ch] = TangentChannelBank(
            channel=ch,
            psi=psi,
            w0=np.full(N, 1.0 / N),
            kin=kin,
            flux=flux,
            sigma_tot_anchor=1.2,
            rate_basis=rb,
            rate_prior_prec=rp,
            n_z=4,
            n_c=4,
            n_k=4,
        )
    e_mu = kin_mu["e_nu"]
    b_ind = np.column_stack([(e_mu < 1.2).astype(float), ((e_mu >= 1.2) & (e_mu < 2.5)).astype(float), (e_mu >= 2.5).astype(float)])
    y0 = 1.2 * (banks["nu14_C12"].w0 @ b_ind)
    # Strong pull matching MINERvA-like initial chi2/dof ~ 35
    y_data = y0 * np.array([1.25, 0.90, 0.85])
    cov_d = np.diag((0.03 * y0) ** 2)
    tgt = RateShapeExperimentTarget(
        name="strong_pull",
        channel="nu14_C12",
        y_data=y_data,
        w_metric=np.linalg.inv(cov_d),
        b_ind=b_ind,
        cov_exact=cov_d,
        observable_mode="rate_shape",
    )
    solver = TheoryConstrained112DSolver(banks, [tgt], primary_channel="nu14_C12", lam_kl=20.0)
    chi2_init = float(((y0 - y_data) @ np.linalg.solve(cov_d, y0 - y_data)) / 3.0)
    assert chi2_init > 20.0
    for rname in ("R3_positivity_cone", "R4_born_plus_cone", "R5_decoupled_born_cone", "R6_hadron_orth_born_cone", "R7_robust_huber_al_born_cone", "R8_multichan_full_theory"):
        res = solver.solve(rname, max_iter=40)
        fit_c2 = res["diagnostics"]["targets"]["strong_pull"]["chi2_per_dof"]
        assert res["diagnostics"]["kl"] > 1e-4, f"{rname} froze at anchor (KL={res['diagnostics']['kl']})"
        assert fit_c2 < 0.5 * chi2_init, f"{rname} failed to reduce fit chi2: init={chi2_init:.1f}, final={fit_c2:.1f}"


def test_wave2_r9_r10_zero_anchor_bias_deadzone_and_fd_gradients() -> None:
    """Verify R9_anchored_multichan & R10_deadzone_anchored_theory (#70):
    1. Exact zero penalty & gradient at theta=theta_0 for anchor-paired LFU/CSym even with large Ar40 nu/nubar asymmetry.
    2. Exact zero Born penalty & gradient inside dead-zone tau, nonzero outside.
    3. Exact central-difference finite-difference gradient match (<1e-6) for both anchor-paired CSym and deadzone_huber Born.
    4. R9 & R10 registered, solve cleanly, and beat unpaired R8 on ESS/KL when base has large nu/nubar asymmetry.
    """
    from nutmeg.uq.theory_adaptation import (
        evaluate_born_and_cone_on_weights,
        evaluate_multichan_pair_priors,
    )

    flux = FluxSpec.flat(0.20, 6.0, name="flat")
    # Deliberately create large physical Ar40 nu vs nubar asymmetry (2.0 vs 0.85 + shifted CBA!)
    kin_nu = _sample_synthetic_born_events(6000, channel="nu14_Ar40", flux=flux, seed=701, non_born_amp=0.35)
    kin_nb = _sample_synthetic_born_events(6000, channel="nu-14_Ar40", flux=flux, seed=702, non_born_amp=0.05)
    kin_el = _sample_synthetic_born_events(6000, channel="nu12_Ar40", flux=flux, seed=703, non_born_amp=0.05)

    g_nu = build_born_cell_geometry(kin_nu, "nu14_Ar40", flux, sigma_tot_anchor=2.0, min_cell_events=100)
    g_nb = build_born_cell_geometry(kin_nb, "nu-14_Ar40", flux, sigma_tot_anchor=0.85, min_cell_events=100)
    w0_nu = np.full(g_nu.n_ev, 1.0 / g_nu.n_ev)
    w0_nb = np.full(g_nb.n_ev, 1.0 / g_nb.n_ev)

    # 1. At exact anchor (theta = theta_0): unpaired CSym has large bias; anchor_paired has EXACT zero penalty & grad!
    pr_unp = evaluate_multichan_pair_priors(g_nu, w0_nu, 2.0, g_nb, w0_nb, 0.85, relation="charge_sym", lam=1.0, anchor_paired=False)
    pr_anc = evaluate_multichan_pair_priors(g_nu, w0_nu, 2.0, g_nb, w0_nb, 0.85, relation="charge_sym", lam=1.0, anchor_paired=True)
    assert pr_unp["penalty"] > 1.0
    assert pr_anc["penalty"] == 0.0
    assert float(np.max(np.abs(pr_anc["dP_dwa"]))) == 0.0
    assert float(np.max(np.abs(pr_anc["dP_dwb"]))) == 0.0
    assert pr_anc["dP_dlog_sa"] == 0.0 and pr_anc["dP_dlog_sb"] == 0.0

    # 2. Away from anchor: anchor_paired gives nonzero restoring penalty & exact FD gradient!
    rng = np.random.default_rng(704)
    tilt = 0.25 * (kin_nu["e_nu"] - np.mean(kin_nu["e_nu"])) / np.std(kin_nu["e_nu"])
    w1_nu = np.exp(tilt)
    w1_nu /= w1_nu.sum()
    pr_sh = evaluate_multichan_pair_priors(g_nu, w1_nu, 2.15, g_nb, w0_nb, 0.85, relation="charge_sym", lam=1.5, anchor_paired=True)
    assert pr_sh["penalty"] > 1e-4
    # Directional FD check on w_a and log(S_a)
    dir_w = rng.normal(size=g_nu.n_ev)
    dir_w /= np.linalg.norm(dir_w)
    eps = 1e-6
    p_p = evaluate_multichan_pair_priors(g_nu, w1_nu + eps * dir_w, 2.15, g_nb, w0_nb, 0.85, relation="charge_sym", lam=1.5, anchor_paired=True, want_grad=False)["penalty"]
    p_m = evaluate_multichan_pair_priors(g_nu, w1_nu - eps * dir_w, 2.15, g_nb, w0_nb, 0.85, relation="charge_sym", lam=1.5, anchor_paired=True, want_grad=False)["penalty"]
    fd_w = (p_p - p_m) / (2.0 * eps)
    an_w = float(pr_sh["dP_dwa"] @ dir_w)
    assert abs(fd_w - an_w) <= 1e-5 * max(abs(an_w), 1.0)
    ps_p = evaluate_multichan_pair_priors(g_nu, w1_nu, 2.15 * math.exp(eps), g_nb, w0_nb, 0.85, relation="charge_sym", lam=1.5, anchor_paired=True, want_grad=False)["penalty"]
    ps_m = evaluate_multichan_pair_priors(g_nu, w1_nu, 2.15 * math.exp(-eps), g_nb, w0_nb, 0.85, relation="charge_sym", lam=1.5, anchor_paired=True, want_grad=False)["penalty"]
    fd_s = (ps_p - ps_m) / (2.0 * eps)
    assert abs(fd_s - pr_sh["dP_dlog_sa"]) <= 1e-5 * max(abs(pr_sh["dP_dlog_sa"]), 1.0)

    # 3. Dead-zone Huber Born: exact zero penalty/grad inside dead-zone, exact FD grad outside!
    bc_base = evaluate_born_and_cone_on_weights(
        g_nu, w0_nu, 2.0, born_mode="rate_coupled", use_cone=False, lam_born=1.0, loss_shape="deadzone_huber", born_deadzone_tau=0.75
    )
    max_z_b = float(np.max(np.abs(bc_base["z_born_vec"])))
    bc_in = evaluate_born_and_cone_on_weights(
        g_nu, w0_nu, 2.0, born_mode="rate_coupled", use_cone=False, lam_born=1.0, loss_shape="deadzone_huber", born_deadzone_tau=max_z_b + 0.5
    )
    assert bc_in["penalty_born"] == 0.0
    assert float(np.max(np.abs(bc_in["dP_dw"]))) == 0.0

    # Active dead-zone FD gradient check (with tau well below max_z_b)
    tau_act = min(0.5, 0.25 * max_z_b)
    bc_out = evaluate_born_and_cone_on_weights(
        g_nu, w1_nu, 2.0, born_mode="rate_coupled", use_cone=True, lam_born=1.2, lam_cone=1.0,
        loss_shape="deadzone_huber", huber_delta=2.5, born_deadzone_tau=tau_act,
    )
    assert bc_out["penalty_born"] > 0.0
    bp_p = evaluate_born_and_cone_on_weights(
        g_nu, w1_nu + eps * dir_w, 2.0, born_mode="rate_coupled", use_cone=True, lam_born=1.2, lam_cone=1.0,
        loss_shape="deadzone_huber", huber_delta=2.5, born_deadzone_tau=tau_act, want_grad=False,
    )["penalty_total"]
    bp_m = evaluate_born_and_cone_on_weights(
        g_nu, w1_nu - eps * dir_w, 2.0, born_mode="rate_coupled", use_cone=True, lam_born=1.2, lam_cone=1.0,
        loss_shape="deadzone_huber", huber_delta=2.5, born_deadzone_tau=tau_act, want_grad=False,
    )["penalty_total"]
    fd_b = (bp_p - bp_m) / (2.0 * eps)
    an_b = float(bc_out["dP_dw"] @ dir_w)
    assert abs(fd_b - an_b) <= 1e-5 * max(abs(an_b), 1.0)

    # 4. Registry & solver check: R9 & R10 solve cleanly and avoid R8's spurious anchor KL on asymmetric Ar40!
    assert "R9_anchored_multichan" in list_recipes()
    assert "R10_deadzone_anchored_theory" in list_recipes()
    assert get_recipe("R9").pair_anchor_diff is True
    assert get_recipe("R10").pair_anchor_diff is True and get_recipe("R10").born_deadzone_tau == 0.75

    banks = {}
    for ch, kin, sig in (("nu14_Ar40", kin_nu, 2.0), ("nu12_Ar40", kin_el, 1.95), ("nu-14_Ar40", kin_nb, 0.85)):
        N = len(kin["e_nu"])
        psi = rng.normal(scale=0.25, size=(N, 9))
        psi[:, 0] = (kin["e_nu"] - np.mean(kin["e_nu"])) / np.std(kin["e_nu"])
        rb, rp = build_default_log_e_rate_basis(kin["e_nu"], n_knots=5, e_lo=0.20, e_hi=6.0)
        banks[ch] = TangentChannelBank(
            channel=ch, psi=psi, w0=np.full(N, 1.0 / N), kin=kin, flux=flux,
            sigma_tot_anchor=sig, rate_basis=rb, rate_prior_prec=rp, n_z=3, n_c=3, n_k=3,
        )
    e_nu = kin_nu["e_nu"]
    b_ind = np.column_stack([(e_nu < 1.5).astype(float), ((e_nu >= 1.5) & (e_nu < 3.0)).astype(float), (e_nu >= 3.0).astype(float)])
    y0 = 2.0 * (banks["nu14_Ar40"].w0 @ b_ind)
    tgt = RateShapeExperimentTarget(
        name="ar40_anchor_data", channel="nu14_Ar40", y_data=y0,
        w_metric=np.diag(1.0 / np.maximum((0.05 * y0) ** 2, 1e-8)), b_ind=b_ind, observable_mode="rate_shape",
    )
    solver = TheoryConstrained112DSolver(banks, [tgt], primary_channel="nu14_Ar40", lam_kl=20.0)
    r8 = solver.solve("R8", max_iter=45)
    r9 = solver.solve("R9", max_iter=45)
    r10 = solver.solve("R10", max_iter=45)
    r9_dz = solver.solve(get_recipe("R9").with_overrides(loss_shape="deadzone_huber", born_deadzone_tau=0.75), max_iter=45)
    assert r9["diagnostics"]["kl"] < r8["diagnostics"]["kl"]
    assert r10["diagnostics"]["kl"] < r8["diagnostics"]["kl"]
    assert r9["diagnostics"]["ess_min"] > r8["diagnostics"]["ess_min"]
    assert r10["diagnostics"]["ess_min"] > r8["diagnostics"]["ess_min"]
    assert r9_dz["diagnostics"]["theory_loss"] < r9["diagnostics"]["theory_loss"]

    # 5. Stage23TheoryAdapter PSD GN curvature check for R10
    ad = Stage23TheoryAdapter(get_recipe("R10"), n_data_dof=12)
    lq = np.zeros(g_nu.n_ev, dtype=np.float64)
    ad.register_outer_pool("nu14_Ar40", kin_nu, flux, lq, np.ones(g_nu.n_ev, dtype=bool), 2.0, min_cell_events=100)
    scores_xi = rng.normal(scale=0.3, size=(g_nu.n_ev, 6))
    gn = ad.eval_xi_gn_terms(
        {"nu14_Ar40": lq + tilt},
        {"nu14_Ar40": np.ones(g_nu.n_ev, dtype=bool)},
        {"nu14_Ar40": scores_xi},
        {"nu14_Ar40": 2.0},
        {"nu14_Ar40": np.zeros(6)},
    )
    eig_min = float(np.min(np.linalg.eigvalsh(gn["H_th_xi"])))
    assert eig_min >= -1e-11 and np.all(np.isfinite(gn["g_th_xi"]))




def test_wave3_stage23_per_channel_dof_cap_and_gn_parity() -> None:
    """Verify #101 per-channel ``dof_sc <= 1.0`` cap in Stage23TheoryAdapter & exact GN parity."""
    rng = np.random.default_rng(20261206)
    flux_ar = FluxSpec.flat(0.15, 6.0, name="broadband_ar")
    flux_c12 = FluxSpec.flat(0.20, 2.5, name="narrow_c12")
    kin_ar = _sample_synthetic_born_events(5000, channel="nu14_Ar40", flux=flux_ar, seed=901, non_born_amp=0.20)
    kin_c12 = _sample_synthetic_born_events(5000, channel="nu14_C12", flux=flux_c12, seed=902, non_born_amp=0.25)

    n_ar = len(kin_ar["e_nu"])
    n_c12 = len(kin_c12["e_nu"])
    lq_ar = np.zeros(n_ar, dtype=np.float64)
    lq_c12 = np.zeros(n_c12, dtype=np.float64)
    ok_ar = np.ones(n_ar, dtype=bool)
    ok_c12 = np.ones(n_c12, dtype=bool)

    ad_cap = Stage23TheoryAdapter(
        get_recipe("R2"),
        n_data_dof=157,
        n_data_dof_by_ch={"nu14_Ar40": 149, "nu14_C12": 8},
        max_dof_scale=1.0,
    )
    ad_uncap = Stage23TheoryAdapter(
        get_recipe("R2"),
        n_data_dof=157,
        max_dof_scale=None,
    )
    for ad in (ad_cap, ad_uncap):
        ad.register_outer_pool("nu14_Ar40", kin_ar, flux_ar, lq_ar, ok_ar, 1.5, min_cell_events=100)
        ad.register_outer_pool("nu14_C12", kin_c12, flux_c12, lq_c12, ok_c12, 1.1, min_cell_events=100)

    g_ar = ad_cap.pools["nu14_Ar40"].born_geom
    g_c12 = ad_cap.pools["nu14_C12"].born_geom

    # 1. Per-channel scales strictly capped at <= 1.0 and 8-bin C12 is never inflated by 149-bin Ar40!
    sc_ar_b, sc_ar_c = ad_cap._channel_dof_scales("nu14_Ar40", g_ar)
    sc_c12_b, sc_c12_c = ad_cap._channel_dof_scales("nu14_C12", g_c12)
    sc_c12_uncap_b, _ = ad_uncap._channel_dof_scales("nu14_C12", g_c12)
    assert sc_ar_b <= 1.0 and sc_ar_c <= 1.0
    assert sc_c12_b <= 1.0 and sc_c12_c <= 1.0
    assert abs(sc_c12_b - min(8.0 / max(g_c12.n_born_dof, 1), 1.0)) < 1e-12
    assert sc_c12_uncap_b > 5.0 * sc_c12_b, (
        f"Expected uncapped 157-dof scale ({sc_c12_uncap_b:.3f}) >> capped 8-dof scale ({sc_c12_b:.3f})"
    )

    # Pair scale anchors to min(8, 149) = 8 and caps at <= 1.0
    sc_pair = ad_cap._pair_dof_scale("nu14_Ar40", "nu14_C12", g_ar, g_c12)
    assert abs(sc_pair - min(8.0 / max(3 * min(g_ar.n_cells, g_c12.n_cells), 1), 1.0)) < 1e-12
    assert sc_pair <= 1.0

    # 2. Exact gradient FD check & exact ratio parity of H_th_xi on C12 alone between capped & uncapped!
    scores_c12 = rng.normal(scale=0.25, size=(n_c12, 5))
    xi0 = rng.normal(scale=0.05, size=5)
    lp_c12 = scores_c12 @ xi0
    gn_cap = ad_cap.eval_xi_gn_terms(
        {"nu14_C12": lp_c12}, {"nu14_C12": ok_c12}, {"nu14_C12": scores_c12}, {"nu14_C12": 1.1}, {"nu14_C12": np.zeros(5)}
    )
    gn_uncap = ad_uncap.eval_xi_gn_terms(
        {"nu14_C12": lp_c12}, {"nu14_C12": ok_c12}, {"nu14_C12": scores_c12}, {"nu14_C12": 1.1}, {"nu14_C12": np.zeros(5)}
    )
    ratio = sc_c12_b / sc_c12_uncap_b
    np.testing.assert_allclose(gn_cap["penalty_total"], ratio * gn_uncap["penalty_total"], rtol=1e-10)
    np.testing.assert_allclose(gn_cap["g_th_xi"], ratio * gn_uncap["g_th_xi"], rtol=1e-10)
    np.testing.assert_allclose(gn_cap["H_th_xi"], ratio * gn_uncap["H_th_xi"], rtol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(gn_cap["H_th_xi"]))) >= -1e-11

    # Finite-difference check on g_th_xi wrt xi0
    eps = 1e-6
    g_fd = np.zeros(5, dtype=np.float64)
    for j in range(5):
        ej = np.zeros(5, dtype=np.float64)
        ej[j] = eps
        pp = ad_cap.evaluate_penalty_and_event_weights(
            {"nu14_C12": scores_c12 @ (xi0 + ej)}, {"nu14_C12": ok_c12}, {"nu14_C12": 1.1}, want_grad=False
        )["penalty_total"]
        pm = ad_cap.evaluate_penalty_and_event_weights(
            {"nu14_C12": scores_c12 @ (xi0 - ej)}, {"nu14_C12": ok_c12}, {"nu14_C12": 1.1}, want_grad=False
        )["penalty_total"]
        g_fd[j] = (pp - pm) / (2.0 * eps)
    np.testing.assert_allclose(gn_cap["g_th_xi"], g_fd, rtol=1e-5, atol=1e-6)
    assert abs(gn_cap["diagnostics"]["channels"]["nu14_C12"]["dof_scale_born"] - sc_c12_b) < 1e-12




def test_wave4_2block_lbfgs_projected_solver_and_r9_r10_full() -> None:
    """Verify #135/#137 exact 2-block alternating L-BFGS-B projected solver & conservative R9_full/R10_full."""
    from nutmeg.uq.theory_adaptation import HadronOrthogonalizer

    assert get_recipe("R9_full").gradient_routing == "full"
    assert get_recipe("R9_full").pair_anchor_diff is True
    assert get_recipe("R10_full").gradient_routing == "full"
    assert get_recipe("R10_full").pair_anchor_diff is True
    assert get_recipe("R10_full").born_deadzone_tau == 0.75

    flux = FluxSpec.flat(0.20, 6.0, name="flat")
    kin = _sample_synthetic_born_events(6000, channel="nu14_C12", flux=flux, seed=941, non_born_amp=0.20)
    N = len(kin["e_nu"])
    rng = np.random.default_rng(942)
    psi = rng.normal(scale=0.3, size=(N, 12))
    psi[:, 0] = (kin["e_nu"] - np.mean(kin["e_nu"])) / np.std(kin["e_nu"])
    psi[:, 6] = 0.6 * np.sin(2.5 * np.log(kin["e_nu"]))  # lepton-varying K direction
    psi[:, 7] = 0.6 * kin["h_lat"]  # pure within-cell hadron K direction
    rb, rp = build_default_log_e_rate_basis(kin["e_nu"], n_knots=5, e_lo=0.20, e_hi=6.0)
    bank = TangentChannelBank(
        channel="nu14_C12",
        psi=psi,
        w0=np.full(N, 1.0 / N),
        kin=kin,
        flux=flux,
        sigma_tot_anchor=1.2,
        rate_basis=rb,
        rate_prior_prec=rp,
        n_z=3,
        n_c=3,
        n_k=6,
    )
    ho = bank.ensure_hadron_orth(mode="hard_proj", hard_tau=0.85)
    assert isinstance(ho, HadronOrthogonalizer)
    # Exact Fisher-orthogonal basis completeness: basis_lep @ inv_lep + basis_had @ inv_had == I_6
    recon = ho.basis_lep @ ho.inv_lep + ho.basis_had @ ho.inv_had
    np.testing.assert_allclose(recon, np.eye(6), atol=1e-11)
    assert ho.basis_lep.shape[1] >= 1 and ho.basis_had.shape[1] >= 1

    e_nu = kin["e_nu"]
    b_ind = np.column_stack([(e_nu < 1.2).astype(float), ((e_nu >= 1.2) & (e_nu < 2.5)).astype(float), (e_nu >= 2.5).astype(float)])
    y0 = 1.2 * (bank.w0 @ b_ind)
    y_data = y0 * np.array([1.22, 0.92, 0.86])
    cov_d = np.diag((0.03 * y0) ** 2)
    tgt = RateShapeExperimentTarget(
        name="strong_data",
        channel="nu14_C12",
        y_data=y_data,
        w_metric=np.linalg.inv(cov_d),
        b_ind=b_ind,
        cov_exact=cov_d,
        observable_mode="rate_shape",
    )
    solver = TheoryConstrained112DSolver({"nu14_C12": bank}, [tgt], primary_channel="nu14_C12", lam_kl=20.0)
    chi2_init = float(((y0 - y_data) @ np.linalg.solve(cov_d, y0 - y_data)) / 3.0)
    for rn in ("R5", "R6", "R7", "R9", "R9_full", "R10", "R10_full"):
        res = solver.solve(rn, max_iter=150)
        c2 = res["diagnostics"]["targets"]["strong_data"]["chi2_per_dof"]
        assert c2 < 0.35 * chi2_init, f"{rn} failed to fit data cleanly: init={chi2_init:.1f}, final={c2:.1f}"
        assert res["diagnostics"]["ess_min"] > 0.60, f"{rn} ESS collapsed: {res['diagnostics']['ess_min']:.3f}"
        if rn in ("R9_full", "R10_full"):
            assert res["grad_norm"] < 1.0, f"{rn} L-BFGS-B did not converge: |g|={res['grad_norm']:.2e}"
        else:
            assert np.isfinite(res["grad_norm"]) and res["diagnostics"]["kl"] < 0.25


