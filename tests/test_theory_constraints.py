"""Comprehensive unit tests for `nutmeg/theory_constraints/`.

Verifies:
1. Energy-support guardrails (9-10 GeV exclusion), vectorized `energy_floor`, `compose_born_weights`.
2. Exact Born polynomiality (`chi2/dof ~ 1`, zero excess) under flat, BNB, and tabulated MINERvA
   fluxes for `m_e` and `m_mu` (and multi-channel stratification).
3. Strong (`>10 sigma`) detection of non-Born curvature, rate-shape mismatch, negative helicity,
   LFU violation, charge-symmetry violation, and `n >= 3` azimuthal harmonics.
4. Exact finite-`m_l` Positivity Cone soundness (`0 / 600` false positives across random rank-1 &
   full-rank PSD 4x4 hadronic tensors `W_{mu nu}`, including extremal pion-pole `W_4` and pure `W_LL`
   where naive massless `cone96` fails!).
5. Exact finite-difference gradient checks (`< 1e-5`) for `compute_born_gn_terms`,
   `compute_born_event_weights` (all 3 routing modes + within-bin variance elimination),
   `positivity_cone_penalty`, LFU, charge symmetry, azimuthal, smoothness, and training combiner.
6. Exact 4-point Full-Born twin stencil kinematics invariance (`< 1e-13`), mirror-averaged exact
   annihilation (`< 1e-12`) in `d_q_omega` and `lips` (`is_log=True/False`), and tail gating.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from nutmeg.theory import (
    M_E_GEV,
    M_MU_GEV,
    BornFreeMultiChannel,
    TheoryPenaltyConfig,
    azimuthal_harmonic_penalty,
    build_twin_stencil,
    charge_symmetry_cba_penalty,
    charge_symmetry_rate_penalty,
    compose_born_weights,
    compute_born_event_weights,
    compute_born_gn_terms,
    compute_training_theory_losses,
    cone_violation_zscores,
    energy_floor,
    exact_cone_envelope,
    exact_polarization_rays,
    lab_invariants,
    lepton_mass_from_pdg,
    lfu_cba_penalty,
    lfu_rate_penalty,
    make_flux_fn,
    match_born_cells,
    positivity_cone_penalty,
    q_frame_azimuth,
    twin_stencil_penalty,
)

# ---------------------------------------------------------------------------
# Exact reference one-boson leptonic tensor contraction (independent oracle)
# ---------------------------------------------------------------------------
_G_METRIC = np.diag([1.0, -1.0, -1.0, -1.0])
_EPS4 = np.zeros((4, 4, 4, 4), dtype=np.float64)
for _perm in itertools.permutations(range(4)):
    _sign = 1
    for _i in range(4):
        for _j in range(_i + 1, 4):
            if _perm[_i] > _perm[_j]:
                _sign = -_sign
    _EPS4[_perm] = float(_sign)


def _exact_leptonic_contraction(E: float, qm: float, w: float, m2: float, W: np.ndarray, *, eta: float = 1.0, phi_lep: float = 0.0) -> float:
    """Exact Re(L^{mu nu}(E, phi_lep) W_{mu nu}) / E^2 in q-frame."""
    Q2 = qm * qm - w * w
    c = 0.5 * (Q2 + m2)
    kz = (E * w + c) / qm
    kp = math.sqrt(max(E * E - kz * kz, 0.0))
    k = np.array([E, kp * math.cos(phi_lep), kp * math.sin(phi_lep), kz], dtype=np.float64)
    q = np.array([w, 0.0, 0.0, qm], dtype=np.float64)
    kprime = k - q
    kl, kpl = _G_METRIC @ k, _G_METRIC @ kprime
    kk = float(k @ _G_METRIC @ kprime)
    L = np.outer(k, kprime) + np.outer(kprime, k) - _G_METRIC * kk - 1j * eta * np.einsum("mnab,a,b->mn", _EPS4, kl, kpl)
    return float(np.real(np.einsum("mn,mn->", L, W))) / (E * E)


def _exact_cba_from_W(qm: float, w: float, m2: float, W: np.ndarray, *, eta: float = 1.0) -> np.ndarray:
    """Exact azimuth-averaged (C, B, A) extracted directly from 4-angle average of exact L^{mu nu}."""
    Q2 = qm * qm - w * w
    emin = (Q2 + m2) / (2.0 * (qm - w))
    Es = np.array([emin * 1.15, emin * 2.4, emin * 5.8], dtype=np.float64)
    vals = []
    for e in Es:
        avg = 0.25 * sum(_exact_leptonic_contraction(float(e), qm, w, m2, W, eta=eta, phi_lep=ph) for ph in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi))
        vals.append(avg)
    V = np.column_stack([np.ones_like(Es), 1.0 / Es, 1.0 / (Es * Es)])
    return np.linalg.solve(V, np.array(vals))


def _sample_exact_born_events(
    n_events: int,
    *,
    flux: str = "flat",
    flux_e_grid: np.ndarray | None = None,
    flux_phi: np.ndarray | None = None,
    m_l: float = M_MU_GEV,
    eta: float = 1.0,
    e_min: float = 0.2,
    e_max: float = 8.0,
    seed: int = 101,
    non_born_fn=None,
) -> dict[str, np.ndarray]:
    """Generate exact Born events `(E, q_mag, omega)` under an arbitrary flux `Phi(E)`.

    Every `(q, omega)` point has an exact physical PSD helicity triplet `(s_L, s_R, s_S) > 0`
    so `p(E, q, omega) prop Phi(E) * (C(q,w) + B(q,w)/E + A(q,w)/E^2)` on `E >= E_lo(q, w)`.
    """
    rng = np.random.default_rng(seed)
    phi_fn = make_flux_fn(flux, e_grid=flux_e_grid, phi_vals=flux_phi)
    q_out, w_out, E_out = [], [], []
    got = 0
    batch = max(n_events * 3, 50_000)
    while got < n_events:
        q = rng.uniform(0.35, 1.55, batch)
        w = q * rng.uniform(0.12, 0.68, batch)
        elo = energy_floor(q, w, m_l, 0.0, e_min)
        ok = elo < e_max * 0.72
        q, w, elo = q[ok], w[ok], elo[ok]
        E = rng.uniform(e_min, e_max, len(q))
        ok2 = E >= elo
        q, w, E = q[ok2], w[ok2], E[ok2]

        # Exact PSD transverse + longitudinal weights (using exact finite-m_l polarization rays!)
        rays = exact_polarization_rays(torch.tensor(q), torch.tensor(w), m_l, eta=eta)
        w_pp = (0.8 + 0.4 * np.sin(2.5 * q))
        w_mm = (0.6 + 0.3 * np.cos(3.0 * w))
        w_LL = (0.5 + 0.2 * q * w)
        cba = (
            w_pp[:, None] * rays["r_pp"].numpy()
            + w_mm[:, None] * rays["r_mm"].numpy()
            + w_LL[:, None] * rays["r_LL"].numpy()
        )
        sig = cba[:, 0] + cba[:, 1] / E + cba[:, 2] / (E * E)
        if non_born_fn is not None:
            sig = sig * non_born_fn(E, q, w)
        dens = phi_fn(E) * np.maximum(sig, 0.0)
        dmax = max(float(np.max(dens)) * 1.05, 1e-12)
        acc = rng.uniform(0.0, dmax, len(E)) < dens
        q_out.append(q[acc])
        w_out.append(w[acc])
        E_out.append(E[acc])
        got += int(acc.sum())

    return dict(
        E=np.concatenate(E_out)[:n_events],
        q_mag=np.concatenate(q_out)[:n_events],
        omega=np.concatenate(w_out)[:n_events],
    )


def _central_diff_grad(fn, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Central finite-difference gradient of scalar `fn(x)` w.r.t. float64 tensor `x`."""
    x0 = x.detach().clone()
    g = torch.zeros_like(x0)
    flat0 = x0.reshape(-1)
    flatg = g.reshape(-1)
    for i in range(flat0.numel()):
        xp = flat0.clone()
        xm = flat0.clone()
        xp[i] += eps
        xm[i] -= eps
        with torch.no_grad():
            fp = float(fn(xp.view_as(x0)).item())
            fm = float(fn(xm.view_as(x0)).item())
        flatg[i] = (fp - fm) / (2.0 * eps)
    return g


# ---------------------------------------------------------------------------
# 1. Energy guardrails, kinematic floor, and weight composer
# ---------------------------------------------------------------------------
def test_energy_support_exclusion_and_floor():
    with pytest.raises(ValueError, match="9-10 GeV"):
        BornFreeMultiChannel(
            np.linspace(0.5, 9.5, 1000),
            np.full(1000, 0.8),
            np.full(1000, 0.3),
            e_min=0.2,
            e_max=10.0,
        )
    # Vectorized lepton mass & energy_floor (NumPy and PyTorch parity)
    pdgs = np.array([14, -14, 12, -12, 11, 14])
    is_cc = np.array([True, True, True, True, True, False])
    m_np = lepton_mass_from_pdg(pdgs, is_cc)
    assert m_np[0] == pytest.approx(M_MU_GEV)
    assert m_np[2] == pytest.approx(M_E_GEV)
    assert m_np[5] == 0.0

    q = np.full(6, 1.0)
    w = np.full(6, 0.8)
    ef_np = energy_floor(q, w, m_np, p_cut=0.25, e_bank_min=0.11)
    ef_pt = energy_floor(torch.tensor(q), torch.tensor(w), torch.tensor(m_np), p_cut=0.25, e_bank_min=0.11).numpy()
    assert np.allclose(ef_np, ef_pt, atol=1e-14)
    assert ef_np[0] >= 0.8 + math.hypot(0.25, M_MU_GEV) - 1e-12
    assert ef_np[0] > ef_np[5]  # muon mass raises floor relative to massless NC


def test_compose_born_weights_no_double_counting():
    N = 64
    log_r_cond = torch.linspace(-0.2, 0.2, N, dtype=torch.float64)
    log_p_s = torch.linspace(-1.0, 0.5, N, dtype=torch.float64)
    delta_res = torch.linspace(0.1, -0.1, N, dtype=torch.float64)
    log_sigma = log_p_s + delta_res
    log_r_joint = log_r_cond + (log_p_s - 0.3)  # anchor p_s0 = exp(0.3)

    # Joint without log_p_s_model must fail loudly (prevents squaring p_C(s)!)
    with pytest.raises(ValueError, match="log_p_s_model"):
        compose_born_weights(log_r_joint=log_r_joint, log_sigma_tot=log_sigma, mode="rate_coupled")

    # Conditional path vs joint path (with log_p_s_model cancellation) must agree up to anchor p_s0 factor
    w_cond = compose_born_weights(log_r_cond=log_r_cond, log_sigma_tot=log_sigma, base_measure_weight=1.0, mode="rate_coupled")
    w_joint = compose_born_weights(
        log_r_joint=log_r_joint,
        log_sigma_tot=log_sigma,
        log_p_s_model=log_p_s,
        base_measure_weight=math.exp(0.3),
        mode="rate_coupled",
    )
    assert torch.allclose(w_cond, w_joint, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Exact Born polynomiality across flat, BNB, and tabulated MINERvA fluxes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "flux_spec,m_l,e_min,e_max",
    [
        ("flat", M_MU_GEV, 0.2, 8.0),
        ("bnb_approx", M_MU_GEV, 0.2, 4.5),
        ("minerva_tab", M_E_GEV, 0.2, 8.5),
        ("minerva_tab", M_MU_GEV, 0.2, 8.5),
    ],
)
def test_exact_born_polynomiality_across_fluxes(flux_spec, m_l, e_min, e_max):
    e_grid = None
    phi_vals = None
    flux_arg = flux_spec
    if flux_spec == "minerva_tab":
        e_grid = np.linspace(0.1, 9.0, 180)
        phi_vals = make_flux_fn("minerva_le_approx")(e_grid)
        flux_arg = "flat"

    data = _sample_exact_born_events(
        90_000,
        flux=flux_arg,
        flux_e_grid=e_grid,
        flux_phi=phi_vals,
        m_l=m_l,
        e_min=e_min,
        e_max=e_max,
        seed=2026 + int(m_l * 1000),
    )
    pdg = 14 if m_l > 0.01 else 12
    op = BornFreeMultiChannel(
        data["E"],
        data["q_mag"],
        data["omega"],
        proj_pdg=pdg,
        target_A=40,
        is_cc=True,
        flux=flux_arg,
        flux_e_grid=e_grid,
        flux_phi=phi_vals,
        k_max=6,
        dq_fine=0.25,
        dw_fine=0.15,
        parent_factor=2,
        e_min=e_min,
        e_max=e_max,
        n_min=400.0,
        tau_slack=0.0,
        cov_shrinkage=1e-4,
    )
    assert op.n_cells >= 6
    diag = op.diagnose(residual_mode="unpaired")
    # Exact Full-Born sample must have chi2 / dof ~ 1 and |z_excess| < 3.5!
    assert 0.55 <= diag["chi2_per_dof"] <= 1.55, f"{flux_spec} m={m_l}: {diag}"
    assert abs(diag["z_excess"]) < 3.5, f"{flux_spec} m={m_l}: z_excess={diag['z_excess']}"
    # Paired residual at anchor weights must be identically zero
    z_paired = op.whitened_residual(residual_mode="paired")
    assert float(z_paired.abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# 3. Clear >10 sigma detection of non-Born curvature & rate-shape mismatch
# ---------------------------------------------------------------------------
def test_detects_non_born_curvature_and_rate_shape_mismatch():
    # A. Non-Born curvature: strong oscillatory/quadratic log-E departure
    data_bad = _sample_exact_born_events(
        100_000,
        flux="flat",
        m_l=M_MU_GEV,
        e_min=0.2,
        e_max=8.0,
        seed=301,
        non_born_fn=lambda E, q, w: np.exp(0.35 * np.sin(3.0 * np.log(E))),
    )
    op_bad = BornFreeMultiChannel(
        data_bad["E"],
        data_bad["q_mag"],
        data_bad["omega"],
        proj_pdg=14,
        flux="flat",
        k_max=6,
        dq_fine=0.25,
        dw_fine=0.15,
        e_min=0.2,
        e_max=8.0,
        n_min=400.0,
        tau_slack=0.0,
    )
    diag_bad = op_bad.diagnose()
    assert diag_bad["z_excess"] > 10.0, f"Expected >10 sigma non-Born detection, got {diag_bad['z_excess']}"

    # B. Rate-shape mismatch: exact Born sample reweighted by a non-Born rate kink
    data_clean = _sample_exact_born_events(100_000, flux="flat", m_l=M_MU_GEV, e_min=0.2, e_max=8.0, seed=302)
    op_clean = BornFreeMultiChannel(
        data_clean["E"],
        data_clean["q_mag"],
        data_clean["omega"],
        proj_pdg=14,
        flux="flat",
        k_max=6,
        dq_fine=0.25,
        dw_fine=0.15,
        e_min=0.2,
        e_max=8.0,
        n_min=400.0,
        tau_slack=0.0,
    )
    E_t = torch.tensor(data_clean["E"], dtype=torch.float64)
    # Kinked rate mismatch (e.g. shape adapted below 2.5 GeV while rate stayed frozen -> jump at 2.5 GeV)
    log_kink = torch.where(E_t < 2.5, torch.full_like(E_t, 0.30), torch.zeros_like(E_t))
    w_kink = compose_born_weights(log_sigma_tot=log_kink, mode="rate_coupled")
    w_shape_only = compose_born_weights(log_sigma_tot=log_kink, mode="shape_only")
    diag_kink = op_clean.diagnose(w_kink)
    diag_shape = op_clean.diagnose(w_shape_only)
    assert diag_kink["z_excess"] > 10.0
    assert abs(diag_shape["z_excess"]) < 3.5


# ---------------------------------------------------------------------------
# 4. Exact finite-m_l positivity cone soundness (0 / 600 false positives!)
# ---------------------------------------------------------------------------
def test_exact_finite_mass_positivity_cone_zero_false_positives():
    rng = np.random.default_rng(777)
    n_trials = 600
    qs, ws, ms, etas, cbas = [], [], [], [], []
    for t in range(n_trials):
        qm = float(rng.uniform(0.06, 4.0))
        w = float(qm * rng.uniform(0.02, 0.96))
        eta = 1.0 if (t % 2 == 0) else -1.0
        m_l = M_MU_GEV if (t % 3 == 0) else (M_E_GEV if (t % 3 == 1) else 0.0)
        if t < 30:
            # Pure pion-pole / PCAC W_4 extremal tensor: J_mu prop q_mu (breaks naive massless cone!)
            q_lo = _G_METRIC @ np.array([w, 0.0, 0.0, qm])
            W = np.outer(q_lo, q_lo)
        elif t < 60:
            # Pure conserved longitudinal W_LL extremal tensor (breaks naive massless cone for m_mu!)
            Q2 = qm * qm - w * w
            eL_lo = _G_METRIC @ (np.array([qm, 0.0, 0.0, w]) / math.sqrt(Q2))
            W = np.outer(eL_lo, eL_lo)
        elif t % 2 == 0:
            # Rank-1 extreme ray of PSD cone
            v = rng.normal(size=4) + 1j * rng.normal(size=4)
            W = np.outer(v.conj(), v)
        else:
            # Full-rank PSD Wishart tensor
            Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            W = Z.conj().T @ Z
        cba = _exact_cba_from_W(qm, w, m_l * m_l, W, eta=eta)
        qs.append(qm)
        ws.append(w)
        ms.append(m_l)
        etas.append(eta)
        cbas.append(cba)

    cba_t = torch.tensor(np.stack(cbas), dtype=torch.float64)
    # Tiny covariance so even 1e-4 violation would exceed 10 sigma!
    scales = cba_t.abs().max(dim=-1).values.clamp_min(1e-6)
    cov_t = torch.eye(3, dtype=torch.float64)[None] * (1e-4 * scales)[:, None, None].square()
    q_t = torch.tensor(qs, dtype=torch.float64)
    w_t = torch.tensor(ws, dtype=torch.float64)
    m_t = torch.tensor(ms, dtype=torch.float64)
    eta_t = torch.tensor(etas, dtype=torch.float64)

    loss, diag = positivity_cone_penalty(cba_t, cov_t, q_t, w_t, m_l=m_t, eta=eta_t)
    assert diag["n_viol_2sd"] == 0, f"False positives on PSD W: max_z={diag['max_z']}"
    assert diag["n_viol_3sd"] == 0
    assert diag["max_z"] < 1e-3
    assert float(loss.item()) < 1e-8

    # Inject clear unphysical violations on BOTH extremal pion-pole (0..19) AND interior PSD (60..79) cells:
    # subtract 2.0 * scale so even pure W_4 [0, 0, A] becomes strictly negative [0, 0, -A] (not zero tensor!)
    cba_bad = torch.cat([cba_t[:10], cba_t[60:70]], dim=0).clone()
    sc_bad = torch.cat([scales[:10], scales[60:70]], dim=0)
    cov_bad = torch.cat([cov_t[:10], cov_t[60:70]], dim=0)
    q_bad = torch.cat([q_t[:10], q_t[60:70]], dim=0)
    w_bad = torch.cat([w_t[:10], w_t[60:70]], dim=0)
    m_bad = torch.cat([m_t[:10], m_t[60:70]], dim=0)
    eta_bad = torch.cat([eta_t[:10], eta_t[60:70]], dim=0)
    cba_bad[:10, 2] -= 2.0 * sc_bad[:10]
    cba_bad[10:, 0] = -0.5 * sc_bad[10:20]
    loss_bad, diag_bad = positivity_cone_penalty(cba_bad, cov_bad, q_bad, w_bad, m_l=m_bad, eta=eta_bad)
    assert diag_bad["n_viol_3sd"] == 20
    assert diag_bad["max_z"] > 10.0
    assert float(loss_bad.item()) > 10.0


def test_cone_envelope_derivative_matches_autograd():
    q = torch.tensor([0.3, 0.8, 1.5, 0.08, 0.5], dtype=torch.float64)
    w = torch.tensor([0.15, 0.25, 0.9, 0.05, 0.2], dtype=torch.float64)
    m = torch.tensor([M_MU_GEV, M_MU_GEV, M_MU_GEV, M_MU_GEV, 0.0], dtype=torch.float64)
    # Test across all regions (far left, outer tangent, interior, outer right, far right)
    for x_off in (-1.5, -0.35, -0.1, 0.2, 1.2):
        x = (torch.full_like(q, x_off) - w).requires_grad_(True)
        y_env, dy_ana, _ = exact_cone_envelope(x, q, w, m)
        dy_auto = torch.autograd.grad(y_env.sum(), x)[0]
        assert torch.allclose(dy_ana, dy_auto, rtol=1e-7, atol=1e-7)


# ---------------------------------------------------------------------------
# 5. Multi-channel priors (LFU, Charge Symmetry, Azimuthal n >= 3)
# ---------------------------------------------------------------------------
def test_lfu_and_charge_symmetry_exact_physics():
    rng = np.random.default_rng(555)
    C = 16
    qs = rng.uniform(0.4, 2.0, C)
    ws = qs * rng.uniform(0.1, 0.65, C)
    cba_numu, cba_nue, cba_nubar = [], [], []
    for qm, w in zip(qs, ws):
        # Physical PSD hadronic tensor (including nonzero W_4, W_5!)
        Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        W = Z.conj().T @ Z
        cba_numu.append(_exact_cba_from_W(qm, w, M_MU_GEV**2, W, eta=+1.0))
        cba_nue.append(_exact_cba_from_W(qm, w, M_E_GEV**2, W, eta=+1.0))
        cba_nubar.append(_exact_cba_from_W(qm, w, M_MU_GEV**2, W, eta=-1.0))

    c_mu = torch.tensor(np.stack(cba_numu), dtype=torch.float64)
    c_e = torch.tensor(np.stack(cba_nue), dtype=torch.float64)
    c_nb = torch.tensor(np.stack(cba_nubar), dtype=torch.float64)
    q_t = torch.tensor(qs, dtype=torch.float64)
    w_t = torch.tensor(ws, dtype=torch.float64)
    cov = torch.eye(3, dtype=torch.float64)[None].expand(C, 3, 3) * (1e-3 ** 2)

    # Exact LFU: C identical, B/A within calibrated m_mu^2/(Q^2+m_mu^2) slack
    l_lfu_ok, d_lfu_ok = lfu_cba_penalty(c_mu, cov, c_e, cov, q_t, w_t, slack_scale=1.0)
    assert d_lfu_ok["max_z_C"] < 1e-8
    assert d_lfu_ok["chi2_per_dof"] < 1.0

    # Broken LFU (1.35x scale shift on C_nue) -> >10 sigma
    l_lfu_bad, d_lfu_bad = lfu_cba_penalty(c_mu, cov, c_e * 1.35, cov, q_t, w_t)
    assert d_lfu_bad["max_z_C"] > 10.0
    assert float(l_lfu_bad.item()) > float(l_lfu_ok.item()) + 10.0

    # Profile-scale LFU recovers exact shape consistency on normalized bank
    l_lfu_prof, d_lfu_prof = lfu_cba_penalty(c_mu, cov, c_e * 1.35, cov, q_t, w_t, profile_scale=True)
    assert abs(d_lfu_prof["profile_scale"] - 1.0 / 1.35) < 1e-4
    assert float(l_lfu_prof.item()) < 0.5

    # Exact finite-m_mu charge symmetry on isoscalar target (ZERO violation even with W_4, W_5!)
    l_cs_ok, d_cs_ok = charge_symmetry_cba_penalty(c_mu, cov, c_nb, cov, q_t, w_t, m_l=M_MU_GEV, isospin_asym=0.0)
    assert d_cs_ok["max_z_eq"] < 1e-8
    assert d_cs_ok["n_bound_viol"] == 0
    assert float(l_cs_ok.item()) < 1e-12

    # Profile-scale charge symmetry on rescaled nubar bank (e.g. has_abs_rate=False)
    l_cs_prof, d_cs_prof = charge_symmetry_cba_penalty(
        c_mu, cov, c_nb * 1.6, cov, q_t, w_t, m_l=M_MU_GEV, profile_scale=True
    )
    assert abs(d_cs_prof["profile_scale"] - 1.0 / 1.6) < 1e-4
    assert float(l_cs_prof.item()) < 1e-10

    # Violating charge symmetry (flipping sign of A difference + inflating |dB| past 2|q|C)
    c_nb_bad = c_nb.clone()
    c_nb_bad[:, 1] -= 5.0 * q_t * c_mu[:, 0]
    c_nb_bad[:, 2] += 1.0
    l_cs_bad, d_cs_bad = charge_symmetry_cba_penalty(c_mu, cov, c_nb_bad, cov, q_t, w_t, m_l=M_MU_GEV)
    assert d_cs_bad["max_z_eq"] > 10.0
    assert d_cs_bad["n_bound_viol"] == C

    # Rate-head LFU and Charge-Symmetry penalties
    eg = torch.linspace(0.2, 8.5, 40, dtype=torch.float64)
    ls_nu = torch.log(eg)
    l_r_ok, _ = lfu_rate_penalty(ls_nu, ls_nu, eg)
    l_r_bad, d_r_bad = lfu_rate_penalty(ls_nu, ls_nu + 0.3, eg)
    assert float(l_r_ok.item()) == 0.0 and d_r_bad["max_abs_z"] > 10.0

    l_cr_ok, _ = charge_symmetry_rate_penalty(ls_nu, ls_nu - 0.7, eg)  # ratio ~0.5 inside [1/3, 3]
    l_cr_bad, d_cr_bad = charge_symmetry_rate_penalty(ls_nu, ls_nu - 2.0, eg)  # ratio ~0.135 < 1/3
    assert float(l_cr_ok.item()) == 0.0
    assert d_cr_bad["frac_viol"] == 1.0 and float(l_cr_bad.item()) > 1.0


def test_azimuthal_n3_harmonic_penalty():
    rng = np.random.default_rng(888)
    N = 12_000
    E = np.full(N, 2.5)
    # Fixed lepton scattering in x-z plane -> q along roughly z_q
    lep = np.zeros((N, 4), dtype=np.float64)
    lep[:, 0] = 1.7
    lep[:, 1] = 0.5
    lep[:, 3] = math.sqrt(1.7**2 - M_MU_GEV**2 - 0.5**2)

    # Sample hadron azimuth phi around q_hat:
    # (a) Physical one-boson distribution: 1 + 0.35 cos(phi) + 0.20 cos(2 phi) (NO n>=3!)
    phi_phys = []
    while len(phi_phys) < N:
        ph = rng.uniform(-math.pi, math.pi, N * 2)
        p = 1.0 + 0.35 * np.cos(ph) + 0.20 * np.cos(2.0 * ph)
        acc = rng.uniform(0.0, 1.6, len(ph)) < p
        phi_phys.extend(ph[acc].tolist())
    phi_phys = np.array(phi_phys[:N])

    # Build hadron 4-vectors in q-frame with p_perp/|p| = sin(0.9) and azimuth phi
    k3 = np.zeros((N, 3))
    k3[:, 2] = E
    q3 = k3 - lep[:, 1:]
    zq = q3 / np.linalg.norm(q3, axis=1, keepdims=True)
    zb = np.tile([0.0, 0.0, 1.0], (N, 1))
    xq = zb - (zb * zq).sum(1, keepdims=True) * zq
    xq /= np.linalg.norm(xq, axis=1, keepdims=True)
    yq = np.cross(zq, xq)

    def make_had(phi_arr):
        p_abs = 0.6
        st, ct = math.sin(0.9), math.cos(0.9)
        p3 = p_abs * (st * np.cos(phi_arr)[:, None] * xq + st * np.sin(phi_arr)[:, None] * yq + ct * zq)
        p4 = np.zeros((N, 1, 4), dtype=np.float64)
        p4[:, 0, 0] = np.sqrt(0.938**2 + (p3**2).sum(1))
        p4[:, 0, 1:] = p3
        return torch.tensor(p4, dtype=torch.float64)

    E_t = torch.tensor(E, dtype=torch.float64)
    lep_t = torch.tensor(lep, dtype=torch.float64)
    had_phys = make_had(phi_phys)
    loss_phys, diag_phys = azimuthal_harmonic_penalty(E_t, lep_t, had_phys, orders=(3, 4), n_min=500)
    assert abs(diag_phys["per_order"]["cos3"]["excess_sd"]) < 4.0
    assert abs(diag_phys["per_order"]["sin4"]["excess_sd"]) < 4.0

    # (b) Reweight by unphysical cos(3 phi) modulation -> >10 sigma!
    w_bad = torch.tensor(1.0 + 0.45 * np.cos(3.0 * phi_phys), dtype=torch.float64)
    loss_bad, diag_bad = azimuthal_harmonic_penalty(E_t, lep_t, had_phys, event_weights=w_bad, orders=(3, 4), n_min=500)
    assert diag_bad["per_order"]["cos3"]["excess_sd"] > 10.0
    assert float(loss_bad.item()) > float(loss_phys.item()) + 1.0


# ---------------------------------------------------------------------------
# 6. Exact finite-difference gradient checks for all differentiable penalties
# ---------------------------------------------------------------------------
def test_finite_difference_gradients_gn_and_event_weights():
    data = _sample_exact_born_events(12_000, flux="flat", m_l=M_MU_GEV, e_min=0.2, e_max=8.0, seed=404)
    op = BornFreeMultiChannel(
        data["E"],
        data["q_mag"],
        data["omega"],
        proj_pdg=14,
        flux="flat",
        k_max=5,
        dq_fine=0.4,
        dw_fine=0.25,
        e_min=0.2,
        e_max=8.0,
        n_min=300.0,
        tau_slack=0.0,
    )
    assert op.n_cells >= 2
    N = op.n_total_events
    D = 5
    rng = np.random.default_rng(405)
    # Linear log-weight feature map phi [N, D]
    phi = torch.tensor(rng.normal(0.0, 0.2, size=(N, D)), dtype=torch.float64)
    theta0 = torch.tensor([0.1, -0.08, 0.05, 0.12, -0.06], dtype=torch.float64)

    # Inject a strong energy distortion into w so BOTH Born AND Positivity Cone are active
    E_t = torch.tensor(data["E"], dtype=torch.float64)
    bias_logw = -0.6 * torch.sin(2.5 * torch.log(E_t))

    # A. Exact Jacobian check for compute_born_gn_terms (Born + active cone):
    # (1) Default anti-gaming detached sig_env -> exact fixed-anchor FD match!
    w0 = torch.exp(bias_logw + phi @ theta0)
    cba0_norm, _ = op.extract_cba(w0, normalize_cell_mass=True)
    sig_env_0 = cone_violation_zscores(
        cba0_norm, op.cov_cba, op.cell_q, op.cell_w, m_l=op.cell_m_l, eta=op.cell_eta
    )["sig_env"]

    def eval_res_anc(th):
        w = torch.exp(bias_logw + phi @ th)
        return compute_born_gn_terms(
            op,
            w,
            phi,
            residual_mode="unpaired",
            normalize_cell_mass=True,
            include_cone=True,
            cone_weight=2.0,
            cone_margin=-10.0,
            cone_anchor_sig_env=sig_env_0,
            huber_delta=0.0,
        )

    r0, J0, _, _ = compute_born_gn_terms(
        op,
        w0,
        phi,
        residual_mode="unpaired",
        normalize_cell_mass=True,
        include_cone=True,
        cone_weight=2.0,
        cone_margin=-10.0,
        huber_delta=0.0,
    )
    eps = 1e-6
    J_fd = torch.zeros_like(J0)
    for d in range(D):
        tp = theta0.clone()
        tp[d] += eps
        tm = theta0.clone()
        tm[d] -= eps
        rp, _, _, _ = eval_res_anc(tp)
        rm, _, _, _ = eval_res_anc(tm)
        J_fd[:, d] = (rp - rm) / (2.0 * eps)
    assert torch.allclose(J0, J_fd, rtol=1e-5, atol=1e-6), f"Max GN J err (detached): {(J0 - J_fd).abs().max()}"

    # (2) Exact differentiable cone sig_g (`cone_detach_sig=False`) -> exact naive FD match!
    def eval_res_diff(th):
        w = torch.exp(bias_logw + phi @ th)
        return compute_born_gn_terms(
            op,
            w,
            phi,
            residual_mode="unpaired",
            normalize_cell_mass=True,
            include_cone=True,
            cone_weight=2.0,
            cone_margin=-10.0,
            cone_detach_sig=False,
            huber_delta=0.0,
        )

    _, J0_d, _, _ = eval_res_diff(theta0)
    J_fd_d = torch.zeros_like(J0_d)
    for d in range(D):
        tp = theta0.clone()
        tp[d] += eps
        tm = theta0.clone()
        tm[d] -= eps
        rp, _, _, _ = eval_res_diff(tp)
        rm, _, _, _ = eval_res_diff(tm)
        J_fd_d[:, d] = (rp - rm) / (2.0 * eps)
    assert torch.allclose(J0_d, J_fd_d, rtol=1e-5, atol=1e-6), f"Max GN J err (diff): {(J0_d - J_fd_d).abs().max()}"

    # B. Exact gradient check for compute_born_event_weights (all 3 routing modes!)
    lr0 = torch.tensor(rng.normal(0.0, 0.3, size=N), dtype=torch.float64)
    ls0 = bias_logw.clone()

    ev_naive, g_ls_naive, pen0, _ = compute_born_event_weights(
        op,
        lr0,
        ls0,
        mode="rate_coupled",
        gradient_mode="naive",
        lam_born=1.0,
        lam_cone=0.5,
        cone_margin=-5.0,
        cone_detach_sig=False,
        huber_delta=3.0,
    )
    assert abs(float(ev_naive.sum().item())) < 1e-11

    # Check directional derivative along random zero-sum vector u_lr and arbitrary u_ls!
    u_lr = torch.tensor(rng.normal(size=N), dtype=torch.float64)
    u_lr = u_lr - u_lr.mean()
    u_ls = torch.tensor(rng.normal(size=N), dtype=torch.float64)

    def pen_fn(lr_in, ls_in):
        _, _, pv, _ = compute_born_event_weights(
            op,
            lr_in,
            ls_in,
            mode="rate_coupled",
            gradient_mode="naive",
            lam_born=1.0,
            lam_cone=0.5,
            cone_margin=-5.0,
            cone_detach_sig=False,
            huber_delta=3.0,
        )
        return float(pv.item())

    fd_lr = (pen_fn(lr0 + eps * u_lr, ls0) - pen_fn(lr0 - eps * u_lr, ls0)) / (2.0 * eps)
    ana_lr = float((ev_naive @ u_lr).item())
    assert abs(ana_lr - fd_lr) <= 1e-5 * max(1.0, abs(fd_lr))

    fd_ls = (pen_fn(lr0, ls0 + eps * u_ls) - pen_fn(lr0, ls0 - eps * u_ls)) / (2.0 * eps)
    ana_ls = float((g_ls_naive @ u_ls).item())
    assert abs(ana_ls - fd_ls) <= 1e-5 * max(1.0, abs(fd_ls))

    # C. "decoupled_rate_lepton": zero event grad, exact log_sigma grad
    ev_dec, g_ls_dec, _, _ = compute_born_event_weights(
        op,
        lr0,
        ls0,
        mode="rate_coupled",
        gradient_mode="decoupled_rate_lepton",
        lam_born=1.0,
        lam_cone=0.5,
        cone_margin=-5.0,
        cone_detach_sig=False,
    )
    assert float(ev_dec.abs().max().item()) == 0.0
    assert torch.allclose(g_ls_dec, g_ls_naive, rtol=1e-12, atol=1e-12)

    # D. "within_cell_centered": drives within-bin gradient variance to ~0 while keeping zero-sum & exact log_sigma grad!
    ev_wcc, g_ls_wcc, _, diag_wcc = compute_born_event_weights(
        op,
        lr0,
        ls0,
        mode="rate_coupled",
        gradient_mode="within_cell_centered",
        lam_born=1.0,
        lam_cone=0.5,
        cone_margin=-5.0,
        cone_detach_sig=False,
        leverage_clip=0.0,
    )
    assert abs(float(ev_wcc.sum().item())) < 1e-11
    assert diag_wcc["within_bin_sd_before"] > 1e-8
    assert diag_wcc["within_bin_sd_after"] < 1e-14  # literally zero within-bin gradient spread!
    assert torch.allclose(g_ls_wcc, g_ls_naive, rtol=1e-12, atol=1e-12)


def test_finite_difference_gradients_cone_lfu_csym_training():
    C = 4
    q_t = torch.tensor([0.5, 0.8, 1.1, 1.4], dtype=torch.float64)
    w_t = torch.tensor([0.2, 0.3, 0.45, 0.6], dtype=torch.float64)
    m_t = torch.full((C,), M_MU_GEV, dtype=torch.float64)
    cov = torch.eye(3, dtype=torch.float64)[None].expand(C, 3, 3) * (0.05 ** 2)

    # Choose CBA outside the cone so positivity_cone_penalty has nonzero smooth gradient
    cba1 = torch.tensor([[1.0, -0.3, -0.5], [0.8, 0.2, -0.4], [1.2, -0.5, -0.8], [0.9, -0.1, -0.6]], dtype=torch.float64, requires_grad=True)
    cba2 = torch.tensor([[1.1, -0.1, -0.2], [0.7, 0.1, -0.1], [1.0, -0.2, -0.3], [1.1, 0.0, -0.2]], dtype=torch.float64, requires_grad=True)

    # Positivity cone grad check: BOTH fixed-anchor (default detach_sig=True) AND differentiable sig_g!
    sig_env_0 = cone_violation_zscores(cba1.detach(), cov, q_t, w_t, m_l=m_t)["sig_env"]
    l_cone_det, _ = positivity_cone_penalty(cba1, cov, q_t, w_t, m_l=m_t, margin=0.0, huber_delta=5.0)
    g_ana_det = torch.autograd.grad(l_cone_det, cba1)[0]
    g_fd_anc = _central_diff_grad(
        lambda x: positivity_cone_penalty(x, cov, q_t, w_t, m_l=m_t, margin=0.0, huber_delta=5.0, anchor_sig_env=sig_env_0)[0],
        cba1,
    )
    assert torch.allclose(g_ana_det, g_fd_anc, rtol=1e-5, atol=1e-6)

    l_cone, _ = positivity_cone_penalty(cba1, cov, q_t, w_t, m_l=m_t, margin=0.0, huber_delta=5.0, detach_sig=False)
    g_ana = torch.autograd.grad(l_cone, cba1)[0]
    g_fd = _central_diff_grad(
        lambda x: positivity_cone_penalty(x, cov, q_t, w_t, m_l=m_t, margin=0.0, huber_delta=5.0, detach_sig=False)[0],
        cba1,
    )
    assert torch.allclose(g_ana, g_fd, rtol=1e-5, atol=1e-6)

    # LFU CBA grad check: BOTH fixed-anchor (anti-gaming default) AND differentiable slack!
    anc_c = (0.5 * (cba1[:, 0].detach().abs() + cba2[:, 0].detach().abs())).clone()
    l_lfu_det, _ = lfu_cba_penalty(cba1, cov, cba2, cov, q_t, w_t, huber_delta=5.0)
    g_ana_det = torch.autograd.grad(l_lfu_det, cba1)[0]
    g_fd_anc = _central_diff_grad(
        lambda x: lfu_cba_penalty(x, cov, cba2.detach(), cov, q_t, w_t, anchor_c_scale=anc_c, huber_delta=5.0)[0],
        cba1,
    )
    assert torch.allclose(g_ana_det, g_fd_anc, rtol=1e-5, atol=1e-6)

    l_lfu_diff, _ = lfu_cba_penalty(cba1, cov, cba2, cov, q_t, w_t, detach_slack=False, huber_delta=5.0)
    g_ana_diff = torch.autograd.grad(l_lfu_diff, cba1)[0]
    g_fd_diff = _central_diff_grad(
        lambda x: lfu_cba_penalty(x, cov, cba2.detach(), cov, q_t, w_t, detach_slack=False, huber_delta=5.0)[0],
        cba1,
    )
    assert torch.allclose(g_ana_diff, g_fd_diff, rtol=1e-5, atol=1e-6)

    # Charge symmetry CBA grad check (both isoscalar exact AND Ar40 isospin-slack modes)
    l_cs, _ = charge_symmetry_cba_penalty(cba1, cov, cba2, cov, q_t, w_t, m_l=M_MU_GEV, isospin_asym=0.0, huber_delta=5.0)
    g_ana = torch.autograd.grad(l_cs, cba1)[0]
    g_fd = _central_diff_grad(lambda x: charge_symmetry_cba_penalty(x, cov, cba2.detach(), cov, q_t, w_t, m_l=M_MU_GEV, isospin_asym=0.0, huber_delta=5.0)[0], cba1)
    assert torch.allclose(g_ana, g_fd, rtol=1e-5, atol=1e-6)

    l_cs_ar, _ = charge_symmetry_cba_penalty(cba1, cov, cba2, cov, q_t, w_t, m_l=M_MU_GEV, isospin_asym=0.10, detach_slack=False, huber_delta=5.0)
    g_ana_ar = torch.autograd.grad(l_cs_ar, cba1)[0]
    g_fd_ar = _central_diff_grad(
        lambda x: charge_symmetry_cba_penalty(x, cov, cba2.detach(), cov, q_t, w_t, m_l=M_MU_GEV, isospin_asym=0.10, detach_slack=False, huber_delta=5.0)[0],
        cba1,
    )
    assert torch.allclose(g_ana_ar, g_fd_ar, rtol=1e-5, atol=1e-6)

    # Training combiner (IP-4) end-to-end autograd check
    eg = torch.linspace(0.2, 8.0, 20, dtype=torch.float64)
    ls_mu = (torch.log(eg) + 0.05 * torch.sin(3.0 * eg)).clone().requires_grad_(True)
    ls_e = (torch.log(eg) + 0.25).clone().requires_grad_(True)
    ls_nb = (torch.log(eg) - 1.5).clone().requires_grad_(True)
    cfg = TheoryPenaltyConfig(lam_born=0.0, lam_cone=0.0, lam_lfu=1.0, lam_csym=1.0, lam_rate_smooth=1.0)
    tot, ldict = compute_training_theory_losses(
        rate_curves={"nu14_C12": ls_mu, "nu12_C12": ls_e, "nu-14_C12": ls_nb},
        e_grid=eg,
        config=cfg,
    )
    assert all(k in ldict for k in ("rate_smooth", "lfu_rate", "csym_rate", "total"))
    g_mu = torch.autograd.grad(tot, ls_mu)[0]
    assert torch.isfinite(g_mu).all() and float(g_mu.abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 7. Exact 4-point Full-Born Twin Stencil (invariance + <1e-12 annihilation)
# ---------------------------------------------------------------------------
def test_four_point_twin_stencil_invariance_and_exact_annihilation():
    rng = np.random.default_rng(909)
    N = 64
    M = 3  # 2 hadrons + 1 nuclear remnant
    M_T = 37.21552658  # Ar40
    E_arr = rng.uniform(1.8, 4.5, N)
    lep = np.zeros((N, 4), dtype=np.float64)
    had = np.zeros((N, M, 4), dtype=np.float64)

    for i in range(N):
        Ei = E_arr[i]
        # Sample valid outgoing muon with moderate angle
        El = rng.uniform(0.5 * Ei, 0.85 * Ei)
        pl = math.sqrt(El * El - M_MU_GEV * M_MU_GEV)
        th = rng.uniform(0.12, 0.55)
        ph = rng.uniform(-math.pi, math.pi)
        lep[i] = [El, pl * math.sin(th) * math.cos(ph), pl * math.sin(th) * math.sin(ph), pl * math.cos(th)]
        k4 = np.array([Ei, 0.0, 0.0, Ei])
        P_tot = k4 + np.array([M_T, 0.0, 0.0, 0.0]) - lep[i]
        # 2 visible hadrons + closing remnant so 4-momentum conservation holds exactly
        h1 = np.array([math.hypot(0.938, 0.4), 0.25, -0.15, 0.27386127875])
        h2 = np.array([math.hypot(0.1396, 0.25), -0.1, 0.2, 0.11180339887])
        rem = P_tot - h1 - h2
        had[i, 0], had[i, 1], had[i, 2] = h1, h2, rem

    E_t = torch.tensor(E_arr, dtype=torch.float64)
    lep_t = torch.tensor(lep, dtype=torch.float64)
    had_t = torch.tensor(had, dtype=torch.float64)

    st = build_twin_stencil(E_t, lep_t, had_t, e_lo=0.11, e_hi=9.0, include_mirror=True)
    assert bool(st["valid"].all())

    # 1. Exact invariance of (|q|, omega, Q^2, m_l^2, phi, 4-momentum conservation) across all 4 twins!
    q0, w0, Q2_0, m2_0 = lab_invariants(E_t, lep_t)
    cphi0, sphi0, sth0 = q_frame_azimuth(E_t, lep_t, had_t)
    for m_idx in range(4):
        Em = st["E_stencil"][:, m_idx]
        lm = st["lep_stencil"][:, m_idx]
        hm = st["had_stencil"][:, m_idx]
        qm, wm, Q2m, m2m = lab_invariants(Em, lm)
        assert torch.allclose(qm, q0, rtol=1e-12, atol=1e-12)
        assert torch.allclose(wm, w0, rtol=1e-12, atol=1e-12)
        assert torch.allclose(Q2m, Q2_0, rtol=1e-12, atol=1e-12)
        assert torch.allclose(m2m, m2_0, rtol=1e-12, atol=1e-12)
        # Azimuth phi relative to lepton plane preserved!
        cphim, sphim, sthm = q_frame_azimuth(Em, lm, hm)
        assert torch.allclose(cphim, cphi0, rtol=1e-11, atol=1e-11)
        assert torch.allclose(sphim, sphi0, rtol=1e-11, atol=1e-11)
        assert torch.allclose(sthm, sth0, rtol=1e-11, atol=1e-11)
        # Exact 4-momentum conservation
        P_in = torch.zeros((N, 4), dtype=torch.float64)
        P_in[:, 0] = Em + M_T
        P_in[:, 3] = Em
        P_out = lm + hm.sum(dim=1)
        assert torch.allclose(P_in, P_out, rtol=1e-12, atol=1e-12)

    # 2. Exact annihilation (< 1e-12) on EXACT semi-inclusive 5-basis one-boson cross section with mirror!
    sig_direct = np.zeros((N, 4), dtype=np.float64)
    sig_mirror = np.zeros((N, 4), dtype=np.float64)
    for i in range(N):
        Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        W = Z.conj().T @ Z  # general PSD tensor with strong azimuthal k_perp/E & k_perp/E^2 terms!
        Rpi = np.diag([1.0, -1.0, -1.0, 1.0])
        W_mir = Rpi @ W @ Rpi.T
        qi, wi, m2i = float(q0[i]), float(w0[i]), float(m2_0[i])
        for m_idx in range(4):
            Ei = float(st["E_stencil"][i, m_idx])
            sig_direct[i, m_idx] = _exact_leptonic_contraction(Ei, qi, wi, m2i, W, eta=1.0, phi_lep=0.0)
            sig_mirror[i, m_idx] = _exact_leptonic_contraction(Ei, qi, wi, m2i, W_mir, eta=1.0, phi_lep=0.0)

    s_dir_t = torch.tensor(sig_direct, dtype=torch.float64)
    s_mir_t = torch.tensor(sig_mirror, dtype=torch.float64)

    # Mirror-averaged exact Born annihilates to < 1e-12!
    loss_exact, diag_exact = twin_stencil_penalty(
        s_dir_t, st["w_stencil"], mirror_sigma_stencil=s_mir_t, valid=st["valid"], density_measure="d_q_omega", trim_quantile=1.0
    )
    assert diag_exact["rms_rel_resid"] < 1e-12
    assert float(loss_exact.item()) < 1e-24

    # LIPS measure (`sigma_lips = E * sigma_d_q_omega`) with `is_log=True` (shifted by +80 nats!) also annihilates to < 1e-12!
    log_lips_dir = torch.log(s_dir_t * st["E_stencil"]) + 80.0
    log_lips_mir = torch.log(s_mir_t * st["E_stencil"]) + 80.0
    loss_lips, diag_lips = twin_stencil_penalty(
        log_lips_dir,
        st["w_stencil"],
        mirror_sigma_stencil=log_lips_mir,
        E_stencil=st["E_stencil"],
        valid=st["valid"],
        density_measure="lips",
        is_log=True,
        trim_quantile=1.0,
    )
    assert diag_lips["rms_rel_resid"] < 1e-12

    # Inject non-Born distortion -> strong penalty; inject 5% huge outlier tail -> gated cleanly by trim_quantile=0.90!
    s_nonborn = s_dir_t * torch.exp(0.4 * torch.sin(3.0 * torch.log(st["E_stencil"])))
    s_nonborn_m = s_mir_t * torch.exp(0.4 * torch.sin(3.0 * torch.log(st["E_stencil"])))
    loss_nb, diag_nb = twin_stencil_penalty(
        s_nonborn, st["w_stencil"], mirror_sigma_stencil=s_nonborn_m, valid=st["valid"], trim_quantile=1.0
    )
    assert diag_nb["rms_rel_resid"] > 1e-2 and float(loss_nb.item()) > 1e-4

    # Outlier tail test: corrupt 3 of 64 events by 100x -> trim_quantile=0.90 keeps loss == 0!
    s_tail = s_dir_t.clone()
    s_tail[:3, 2] *= 100.0
    loss_trim, diag_trim = twin_stencil_penalty(
        s_tail, st["w_stencil"], mirror_sigma_stencil=s_mir_t, valid=st["valid"], trim_quantile=0.90
    )
    assert diag_trim["rms_rel_resid"] < 1e-12
    assert float(loss_trim.item()) < 1e-24

    # Finite-difference gradient check on twin_stencil_penalty:
    # (a) Default anti-gaming detached scale -> zero net cross-section drift (sum_m g_m == 0) + exact fixed-anchor FD!
    s_var = s_nonborn.clone().requires_grad_(True)
    anc_scale = (0.5 * (s_nonborn + s_nonborn_m)).abs().mean(dim=-1)
    l_var_det, _ = twin_stencil_penalty(s_var, st["w_stencil"], mirror_sigma_stencil=s_nonborn_m, trim_quantile=1.0, huber_delta=1.0)
    g_ana_det = torch.autograd.grad(l_var_det, s_var)[0]
    assert float(g_ana_det.sum(dim=-1).abs().max().item()) < 1e-14
    g_fd_anc = _central_diff_grad(
        lambda x: twin_stencil_penalty(x, st["w_stencil"], mirror_sigma_stencil=s_nonborn_m, anchor_scale=anc_scale, trim_quantile=1.0, huber_delta=1.0)[0],
        s_var,
    )
    assert torch.allclose(g_ana_det, g_fd_anc, rtol=1e-5, atol=1e-6)

    # (b) Exact differentiable scale (`detach_scale=False`) -> exact naive central-FD match!
    l_var_diff, _ = twin_stencil_penalty(s_var, st["w_stencil"], mirror_sigma_stencil=s_nonborn_m, detach_scale=False, trim_quantile=1.0, huber_delta=1.0)
    g_ana_diff = torch.autograd.grad(l_var_diff, s_var)[0]
    g_fd_diff = _central_diff_grad(
        lambda x: twin_stencil_penalty(x, st["w_stencil"], mirror_sigma_stencil=s_nonborn_m, detach_scale=False, trim_quantile=1.0, huber_delta=1.0)[0],
        s_var,
    )
    assert torch.allclose(g_ana_diff, g_fd_diff, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 8. torch.autograd.gradcheck, scalar base_measure_weight, and full IP-4 check
# ---------------------------------------------------------------------------
def test_torch_gradcheck_and_full_training_combiner():
    # Literal torch.autograd.gradcheck across core differentiable penalties
    C = 3
    q_t = torch.tensor([0.5, 0.9, 1.3], dtype=torch.float64)
    w_t = torch.tensor([0.2, 0.35, 0.55], dtype=torch.float64)
    m_t = torch.full((C,), M_MU_GEV, dtype=torch.float64)
    cov = torch.eye(3, dtype=torch.float64)[None].expand(C, 3, 3) * (0.06 ** 2)

    cba1 = torch.tensor([[1.0, -0.3, -0.5], [0.8, 0.2, -0.4], [1.2, -0.5, -0.8]], dtype=torch.float64, requires_grad=True)
    cba2 = torch.tensor([[1.1, -0.1, -0.2], [0.7, 0.1, -0.1], [1.0, -0.2, -0.3]], dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda x: positivity_cone_penalty(x, cov, q_t, w_t, m_l=m_t, margin=0.0, detach_sig=False, huber_delta=5.0)[0],
        (cba1,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda x, y: lfu_cba_penalty(x, cov, y, cov, q_t, w_t, detach_slack=False, huber_delta=5.0)[0],
        (cba1, cba2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.autograd.gradcheck(
        lambda x, y: charge_symmetry_cba_penalty(x, cov, y, cov, q_t, w_t, m_l=M_MU_GEV, isospin_asym=0.10, detach_slack=False, huber_delta=5.0)[0],
        (cba1, cba2),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-5,
    )

    # Scalar float base_measure_weight + exact zero-double-counting log_r_joint check
    d1 = _sample_exact_born_events(6_000, flux="flat", m_l=M_MU_GEV, e_min=0.2, e_max=8.0, seed=1001)
    d2 = _sample_exact_born_events(6_000, flux="flat", m_l=M_E_GEV, e_min=0.2, e_max=8.0, seed=1002)
    op_mu = BornFreeMultiChannel(
        d1["E"], d1["q_mag"], d1["omega"], proj_pdg=14, target_A=12, flux="flat",
        k_max=5, dq_fine=0.45, dw_fine=0.3, e_min=0.2, e_max=8.0, n_min=200.0, tau_slack=0.0,
    )
    op_e = BornFreeMultiChannel(
        d2["E"], d2["q_mag"], d2["omega"], proj_pdg=12, target_A=12, flux="flat",
        k_max=5, dq_fine=0.45, dw_fine=0.3, e_min=0.2, e_max=8.0, n_min=200.0, tau_slack=0.0,
    )
    assert op_mu.n_cells >= 2 and op_e.n_cells >= 2

    N1 = op_mu.n_total_events
    lr_cond = torch.zeros(N1, dtype=torch.float64)
    log_ps = torch.linspace(-2.0, -0.5, N1, dtype=torch.float64)
    ls_tot = torch.linspace(-0.2, 0.3, N1, dtype=torch.float64)
    w_cond = compose_born_weights(log_r_cond=lr_cond, log_sigma_tot=ls_tot, base_measure_weight=1.0, mode="rate_coupled")
    w_joint = compose_born_weights(
        log_r_joint=lr_cond + log_ps, log_p_s_model=log_ps, log_sigma_tot=ls_tot, base_measure_weight=1.0, mode="rate_coupled"
    )
    assert torch.allclose(w_cond, w_joint, rtol=1e-12, atol=1e-12)

    ev_w, g_ls, pen_val, _ = compute_born_event_weights(
        op_mu, lr_cond, ls_tot, base_measure_weight=1.0, mode="rate_coupled", gradient_mode="within_cell_centered"
    )
    assert ev_w.shape == (N1,) and g_ls.shape == (N1,) and torch.isfinite(pen_val)

    # Full IP-4 compute_training_theory_losses with born_op + paired LFU + rate_curves: exact FD check!
    rng = np.random.default_rng(1003)
    w1_base = torch.tensor(rng.uniform(0.6, 1.5, N1), dtype=torch.float64)
    w2_base = torch.tensor(rng.uniform(0.6, 1.5, op_e.n_total_events), dtype=torch.float64)
    alpha = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    dir1 = torch.tensor(rng.normal(0.0, 0.1, N1), dtype=torch.float64)
    cfg = TheoryPenaltyConfig(
        lam_born=1.0, lam_cone=0.5, cone_margin=-5.0, cone_detach_sig=False, lam_lfu=1.0, lam_csym=0.0, lam_rate_smooth=0.0
    )

    def comb_fn(a):
        w1 = w1_base * torch.exp(a * dir1)
        tot, ldict = compute_training_theory_losses(
            born_op=op_mu,
            event_weights=w1,
            paired_channel_ops={"lfu": (op_mu, w1, op_e, w2_base)},
            config=cfg,
        )
        return tot, ldict

    tot0, ldict0 = comb_fn(alpha)
    assert "born" in ldict0 and "cone" in ldict0 and "lfu_cba" in ldict0
    g_a = torch.autograd.grad(tot0, alpha)[0]
    eps = 1e-6
    g_fd = (comb_fn(alpha.detach() + eps)[0] - comb_fn(alpha.detach() - eps)[0]) / (2.0 * eps)
    assert torch.allclose(g_a, g_fd, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 9. Audit regressions: exact Bessel cov, detached cone sig, massless upper face,
#    cell-mass normalization, zero excluded-event leakage, mixed-m_l floor
# ---------------------------------------------------------------------------
def test_bessel_covariance_and_lfu_null_chi2():
    # Two independent i.i.d. draws from the IDENTICAL Born distribution must have
    # 3D Mahalanobis chi2 / (3 C) ~ 1 and LFU null chi2/dof ~ 1 (catches the 1/(N-1) vs N/(N-1) bug!).
    d1 = _sample_exact_born_events(60_000, flux="flat", m_l=M_MU_GEV, e_min=0.2, e_max=8.0, seed=1101)
    d2 = _sample_exact_born_events(60_000, flux="flat", m_l=M_MU_GEV, e_min=0.2, e_max=8.0, seed=1102)
    op1 = BornFreeMultiChannel(
        d1["E"], d1["q_mag"], d1["omega"], proj_pdg=14, target_A=12, flux="flat",
        k_max=6, dq_fine=0.25, dw_fine=0.15, parent_factor=2, e_min=0.2, e_max=8.0, n_min=400.0, tau_slack=0.0,
    )
    op2 = BornFreeMultiChannel(
        d2["E"], d2["q_mag"], d2["omega"], proj_pdg=14, target_A=12, flux="flat",
        k_max=6, dq_fine=0.25, dw_fine=0.15, parent_factor=2, e_min=0.2, e_max=8.0, n_min=400.0, tau_slack=0.0,
    )
    ia, ib = match_born_cells(op1, op2)
    assert ia.numel() >= 8
    cba1, cov1 = op1.extract_cba(normalize_cell_mass=False)
    cba2, cov2 = op2.extract_cba(normalize_cell_mass=False)
    diff = cba1[ia] - cba2[ib]
    cov_sum = cov1[ia] + cov2[ib]
    # Exact 3D Mahalanobis chi2 / (3 C)
    mahal = torch.einsum("ci,cij,cj->c", diff, torch.linalg.inv(cov_sum), diff)
    chi2_3d_per_dof = float(mahal.mean().item() / 3.0)
    assert 0.45 <= chi2_3d_per_dof <= 1.75, f"Bad 3D Mahalanobis chi2/3: {chi2_3d_per_dof}"
    # Null LFU check on identical m_mu draws (m_e=m_mu -> zero mass slack)
    _, d_lfu = lfu_cba_penalty(
        cba1[ia], cov1[ia], cba2[ib], cov2[ib], op1.cell_q[ia], op1.cell_w[ia], m_mu=M_MU_GEV, m_e=M_MU_GEV
    )
    assert 0.45 <= d_lfu["chi2_per_dof"] <= 1.75, f"Bad null LFU chi2/dof: {d_lfu['chi2_per_dof']}"


def test_positivity_cone_detached_sig_and_massless_upper_edge():
    # 1. Exact parabolic-arc no-sign-flip check: (1, -0.35, -0.5) at q=0.8, w=0.35, m_mu
    cba = torch.tensor([[1.0, -0.35, -0.5]], dtype=torch.float64, requires_grad=True)
    cov = torch.eye(3, dtype=torch.float64)[None] * (0.05 ** 2)
    q = torch.tensor([0.8], dtype=torch.float64)
    w = torch.tensor([0.35], dtype=torch.float64)
    m = torch.tensor([M_MU_GEV], dtype=torch.float64)
    info = cone_violation_zscores(cba, cov, q, w, m_l=m)
    g = torch.autograd.grad(info["z_env"].sum(), cba)[0][0]
    # Exact detached gradient: d(z_env)/dC < 0 (~ -2.62), d(z_env)/dB == 0 (vertex x = -w!), d(z_env)/dA < 0
    assert float(g[0].item()) < -2.0
    assert abs(float(g[1].item())) < 1e-12
    assert float(g[2].item()) < -15.0

    # 2. Massless (m_l = 0, NC) exact upper edge A + (w/2) B - (Q^2/4) C <= 0:
    # Unphysical (1.0, -0.4, +10.0) MUST be caught strongly by z_upper!
    cba_hi = torch.tensor([[1.0, -0.4, 10.0]], dtype=torch.float64)
    m0 = torch.tensor([0.0], dtype=torch.float64)
    info_hi = cone_violation_zscores(cba_hi, cov, q, w, m_l=m0)
    assert float(info_hi["z_upper"].item()) > 10.0
    assert float(info_hi["z_max"].item()) > 10.0
    loss_hi, diag_hi = positivity_cone_penalty(cba_hi, cov, q, w, m_l=m0)
    assert diag_hi["n_viol_3sd"] == 1 and float(loss_hi.item()) > 10.0

    # Verify 0 false positives on 300 random massless PSD tensors (incl. transverse extreme rays on the upper edge!)
    rng = np.random.default_rng(1202)
    qs, ws, cbas = [], [], []
    for t in range(300):
        qm = float(rng.uniform(0.1, 3.5))
        om = float(qm * rng.uniform(0.05, 0.92))
        if t < 60:
            # Pure transverse W_++ or W_-- (sits EXACTLY on the upper face s_S == 0!)
            v = np.array([0.0, 1.0, 1j if t % 2 == 0 else -1j, 0.0]) / math.sqrt(2.0)
            W = np.outer(v.conj(), v)
        else:
            v = rng.normal(size=4) + 1j * rng.normal(size=4)
            W = np.outer(v.conj(), v)
        qs.append(qm)
        ws.append(om)
        cbas.append(_exact_cba_from_W(qm, om, 0.0, W, eta=1.0))
    cba_m0 = torch.tensor(np.stack(cbas), dtype=torch.float64)
    sc = cba_m0.abs().max(dim=-1).values.clamp_min(1e-6)
    cov_m0 = torch.eye(3, dtype=torch.float64)[None] * (1e-4 * sc)[:, None, None].square()
    _, d_m0 = positivity_cone_penalty(cba_m0, cov_m0, torch.tensor(qs), torch.tensor(ws), m_l=0.0)
    assert d_m0["n_viol_2sd"] == 0 and d_m0["max_z"] < 1e-2


def test_cell_mass_normalization_and_zero_excluded_leakage():
    data = _sample_exact_born_events(12_000, flux="flat", m_l=M_MU_GEV, e_min=0.2, e_max=8.0, seed=1303)
    # Append 200 excluded events (E = 9.5 GeV outside [0.2, 9.0)!) to verify ZERO gradient leakage
    E_aug = np.concatenate([data["E"], np.full(200, 9.5)])
    q_aug = np.concatenate([data["q_mag"], np.full(200, 1.0)])
    w_aug = np.concatenate([data["omega"], np.full(200, 0.4)])
    op = BornFreeMultiChannel(
        E_aug, q_aug, w_aug, proj_pdg=14, flux="flat",
        k_max=5, dq_fine=0.4, dw_fine=0.25, e_min=0.2, e_max=8.0, n_min=300.0, tau_slack=0.0,
    )
    assert op.n_cells >= 2
    N = op.n_total_events

    # 1. Scaling cell 0 by 0.1x leaves cell-mass-normalized Born & Cone INVARIANT, while unnormalized CBA scales by 0.1x
    w_base = torch.ones(N, dtype=torch.float64)
    w_shrunk = w_base.clone()
    cell0_ev = op.idx[op.cell_of_idx == 0]
    w_shrunk[cell0_ev] = 0.1

    z_base = op.whitened_residual(w_base, normalize_cell_mass=True)
    z_shrunk = op.whitened_residual(w_shrunk, normalize_cell_mass=True)
    assert torch.allclose(z_base, z_shrunk, rtol=1e-12, atol=1e-12)

    cba_n0, _ = op.extract_cba(w_base, normalize_cell_mass=True)
    cba_n1, _ = op.extract_cba(w_shrunk, normalize_cell_mass=True)
    assert torch.allclose(cba_n0, cba_n1, rtol=1e-12, atol=1e-12)

    cba_u0, _ = op.extract_cba(w_base, normalize_cell_mass=False)
    cba_u1, _ = op.extract_cba(w_shrunk, normalize_cell_mass=False)
    assert torch.allclose(cba_u1[0], 0.1 * cba_u0[0], rtol=1e-12, atol=1e-12)

    # 2. event_jacobian_weights(normalize_cell_mass=True) matches autograd to < 1e-12
    rng = np.random.default_rng(1304)
    w_var = torch.tensor(rng.uniform(0.5, 1.8, N), dtype=torch.float64, requires_grad=True)
    gz = torch.tensor(rng.normal(size=op.dof), dtype=torch.float64)
    z_v = op.whitened_residual(w_var, normalize_cell_mass=True)
    g_auto = torch.autograd.grad((z_v * gz).sum(), w_var)[0]
    g_ana = op.event_jacobian_weights(gz, w_var.detach(), normalize_cell_mass=True)
    assert torch.allclose(g_auto, g_ana, rtol=1e-11, atol=1e-12)

    # 3. Excluded events (incl. E=9.5 GeV tail!) get LITERALLY 0.0 weight in ALL modes + per-cell zero-sum!
    incl_mask = torch.zeros(N, dtype=torch.bool)
    incl_mask[op.idx] = True
    excl_mask = ~incl_mask
    assert int(excl_mask.sum().item()) >= 200

    lr = torch.tensor(rng.normal(0.0, 0.3, N), dtype=torch.float64)
    ls = -0.4 * torch.sin(2.5 * torch.log(torch.tensor(E_aug, dtype=torch.float64)))
    for ncm in (True, False):
        for gmode in ("naive", "within_cell_centered"):
            ev_w, _, _, _ = compute_born_event_weights(
                op, lr, ls, gradient_mode=gmode, normalize_cell_mass=ncm, lam_born=1.0, lam_cone=0.5, cone_margin=-5.0
            )
            assert float(ev_w[excl_mask].abs().max().item()) == 0.0, f"Leakage onto excluded events ({gmode}, ncm={ncm})!"
            assert abs(float(ev_w.sum().item())) < 1e-12
            if ncm or gmode == "within_cell_centered":
                c_sums = torch.zeros(op.n_cells, dtype=torch.float64).index_add_(0, op.cell_of_idx, ev_w[op.idx])
                assert float(c_sums.abs().max().item()) < 1e-12

    # 4. Mixed-m_l unstratified cell floor uses max(raw_elo): zero included events below cell_e_lo!
    d_e = _sample_exact_born_events(6_000, flux="flat", m_l=M_E_GEV, e_min=0.2, e_max=8.0, seed=1305)
    E_mix = np.concatenate([data["E"][:6_000], d_e["E"]])
    q_mix = np.concatenate([data["q_mag"][:6_000], d_e["q_mag"]])
    w_mix = np.concatenate([data["omega"][:6_000], d_e["omega"]])
    pdg_mix = np.concatenate([np.full(6_000, 14), np.full(6_000, 12)])
    op_mix = BornFreeMultiChannel(
        E_mix, q_mix, w_mix, proj_pdg=pdg_mix, flux="flat",
        k_max=5, dq_fine=0.4, dw_fine=0.25, e_min=0.2, e_max=8.0, n_min=300.0,
        stratify_by_channel=False, stratify_by_cc=False,
    )
    assert op_mix.n_cells >= 2
    assert bool((op_mix.E_of_idx >= op_mix.cell_e_lo[op_mix.cell_of_idx] - 1e-12).all())

    # 5. Scale-invariant Kish n_eff gate: scaling base_weights by 1e-3 (e.g. PDF p_C(E)~0.11 or low-sigma
    #    nu-14_p channel) must preserve identical n_cells, n_eff, and chi2/dof!
    op_scaled = BornFreeMultiChannel(
        data["E"], data["q_mag"], data["omega"], proj_pdg=14, flux="flat",
        base_weights=np.full(len(data["E"]), 1e-3, dtype=np.float64),
        k_max=5, dq_fine=0.4, dw_fine=0.25, e_min=0.2, e_max=8.0, n_min=300.0, tau_slack=0.0,
    )
    op_unit = BornFreeMultiChannel(
        data["E"], data["q_mag"], data["omega"], proj_pdg=14, flux="flat",
        k_max=5, dq_fine=0.4, dw_fine=0.25, e_min=0.2, e_max=8.0, n_min=300.0, tau_slack=0.0,
    )
    assert op_scaled.n_cells == op_unit.n_cells and op_scaled.n_cells >= 2
    assert torch.allclose(op_scaled.cell_n_eff, op_unit.cell_n_eff, rtol=1e-12, atol=1e-12)
    assert abs(op_scaled.diagnose()["chi2_per_dof"] - op_unit.diagnose()["chi2_per_dof"]) < 1e-11


def test_high_e_50gev_opt_in_born_and_twin_stencil():
    """Verify strict <= 9.0 GeV exclusion stays default while allow_high_e_beyond_9_gev=True supports <= 50 GeV."""
    data_hi = _sample_exact_born_events(12_000, flux="flat", m_l=M_MU_GEV, e_min=0.2, e_max=50.0, seed=1401)
    # Default must reject e_max > 9.0 GeV
    with pytest.raises(ValueError, match="9.0 GeV"):
        BornFreeMultiChannel(
            data_hi["E"], data_hi["q_mag"], data_hi["omega"], proj_pdg=14, flux="flat",
            e_min=0.2, e_max=50.0,
        )
    # Opt-in accepts <= 50.0 GeV and stays well-calibrated on exact Born draws
    op_hi = BornFreeMultiChannel(
        data_hi["E"], data_hi["q_mag"], data_hi["omega"], proj_pdg=14, flux="flat",
        k_max=6, dq_fine=0.5, dw_fine=0.35, e_min=0.2, e_max=50.0, n_min=200.0,
        tau_slack=0.0, allow_high_e_beyond_9_gev=True,
    )
    assert op_hi.n_cells >= 2
    assert abs(op_hi.diagnose()["z_excess"]) < 4.5
    # Still hard-caps at 50.0 GeV even with opt-in
    with pytest.raises(ValueError, match="50.0 GeV"):
        BornFreeMultiChannel(
            data_hi["E"], data_hi["q_mag"], data_hi["omega"], proj_pdg=14, flux="flat",
            e_min=0.2, e_max=60.0, allow_high_e_beyond_9_gev=True,
        )
    # Same contract on build_twin_stencil (E, lep_p4, had_p4)
    e_t = torch.tensor([15.0, 22.0, 35.0], dtype=torch.float64)
    lep_p4 = torch.tensor(
        [[14.0, 0.8, 0.0, 13.97], [20.5, 1.1, 0.0, 20.47], [32.0, 1.5, 0.0, 31.96]],
        dtype=torch.float64,
    )
    # Recompute exact on-shell muon pz so E^2 - px^2 - pz^2 = m_mu^2
    lep_p4[:, 3] = torch.sqrt((lep_p4[:, 0] ** 2 - lep_p4[:, 1] ** 2 - M_MU_GEV**2).clamp_min(1e-6))
    had_p4 = torch.zeros((3, 1, 4), dtype=torch.float64)
    had_p4[:, 0, 0] = e_t - lep_p4[:, 0] + 0.938272
    had_p4[:, 0, 1] = -lep_p4[:, 1]
    had_p4[:, 0, 3] = e_t - lep_p4[:, 3]
    with pytest.raises(ValueError, match="9.0 GeV"):
        build_twin_stencil(e_t, lep_p4, had_p4, e_lo=0.2, e_hi=50.0)
    st_hi = build_twin_stencil(e_t, lep_p4, had_p4, e_lo=0.2, e_hi=50.0, allow_high_e_beyond_9_gev=True)
    assert bool(st_hi["valid"].all()) and float(st_hi["E_stencil"].max().item()) <= 50.0
