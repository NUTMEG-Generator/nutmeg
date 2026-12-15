"""Unit tests for canonical nutmeg.physics and nutmeg.observables foundations."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import nutmeg.evaluation.fine_structure as eval_fs
import nutmeg.observables.fine_structure as obs_fs
from nutmeg.observables import observables_from_arrays
from nutmeg.physics import (
    CM2_PER_GEV_MINUS2,
    ELEMENT_SYMBOLS,
    GEV_MINUS2_TO_1E38_CM2,
    ISOSCALAR_NUCLEON_MASS_GEV,
    MUON_MASS_GEV,
    NEUTRON_MASS_GEV,
    PROTON_MASS_GEV,
    TAU_MASS_GEV,
    boost_from_rest_frame,
    boost_from_rest_frame_numpy,
    boost_to_rest_frame,
    boost_to_rest_frame_numpy,
    charged_lepton_for_projectile,
    compute_tki,
    ground_state_nuclear_mass,
    inelasticity_y,
    ion_pdg_array_from_AZ,
    ion_pdg_array_to_AZ,
    ion_pdg_code_from_AZ,
    ion_pdg_code_to_AZ,
    ion_pdg_tensor_from_AZ,
    ion_pdg_tensor_to_AZ,
    is_charged_lepton,
    is_charged_pion,
    is_kaon,
    is_neutrino,
    is_neutron,
    is_photon,
    is_pi0,
    is_pion,
    is_proton,
    load_ame2020_extrapolated_az,
    load_ame2020_nuclear_masses,
    omega,
    p4_from_pdg_p3_numpy,
    particle_mass_gev,
    q2_leptonic,
    solve_common_energy_scale,
    target_AZ_from_pdg,
    target_label_from_pdg,
    target_pdg_from_label,
    w_leptonic,
    x_bjorken,
)


def test_constants_and_signed_pdg_predicates() -> None:
    assert ISOSCALAR_NUCLEON_MASS_GEV == pytest.approx(0.5 * (PROTON_MASS_GEV + NEUTRON_MASS_GEV))
    assert CM2_PER_GEV_MINUS2 * GEV_MINUS2_TO_1E38_CM2 == pytest.approx(1.0e-38, rel=1e-6)

    # Signed baryon predicates: antiprotons (-2212) and antineutrons (-2112) must NEVER match p / n!
    assert is_proton(2212) is True
    assert is_proton(-2212) is False
    assert is_neutron(2112) is True
    assert is_neutron(-2112) is False
    np.testing.assert_array_equal(
        is_proton(np.asarray([2212, -2212, 2112])),
        np.asarray([True, False, False]),
    )
    np.testing.assert_array_equal(
        is_neutron(np.asarray([2112, -2112, 2212])),
        np.asarray([True, False, False]),
    )

    # Tau neutrino / antineutrino continuation support
    assert charged_lepton_for_projectile(12) == 11
    assert charged_lepton_for_projectile(-12) == -11
    assert charged_lepton_for_projectile(14) == 13
    assert charged_lepton_for_projectile(-14) == -13
    assert charged_lepton_for_projectile(16) == 15
    assert charged_lepton_for_projectile(-16) == -15
    assert particle_mass_gev(13) == pytest.approx(MUON_MASS_GEV)
    assert particle_mass_gev(-15) == pytest.approx(TAU_MASS_GEV)

    assert is_charged_lepton(15) and is_charged_lepton(-15) and not is_charged_lepton(16)
    assert is_neutrino(16) and is_neutrino(-16) and not is_neutrino(15)
    assert is_charged_pion(211) and is_charged_pion(-211) and not is_charged_pion(111)
    assert is_pi0(111) and not is_pi0(211)
    assert is_pion(111) and is_pion(-211)
    assert is_kaon(321) and is_kaon(-321) and is_kaon(310) and is_kaon(130) and is_kaon(311)
    assert is_photon(22) and not is_photon(111)


def test_nuclear_ion_codes_labels_and_ame2020_tables() -> None:
    assert len(ELEMENT_SYMBOLS) == 119
    assert ELEMENT_SYMBOLS[0] == ""
    assert ELEMENT_SYMBOLS[1] == "H"
    assert ELEMENT_SYMBOLS[18] == "Ar"
    assert ELEMENT_SYMBOLS[118] == "Og"

    for a, z, expected in ((40, 18, 1000180400), (12, 6, 1000060120), (16, 8, 1000080160), (56, 26, 1000260560)):
        code = ion_pdg_code_from_AZ(a, z)
        assert code == expected
        assert ion_pdg_code_to_AZ(code) == (a, z)

    # Vectorized NumPy & PyTorch roundtrips
    a_np = np.asarray([40, 12, 16, 208], dtype=np.int64)
    z_np = np.asarray([18, 6, 8, 82], dtype=np.int64)
    codes_np = ion_pdg_array_from_AZ(a_np, z_np)
    valid_np, dec_a_np, dec_z_np = ion_pdg_array_to_AZ(codes_np)
    assert valid_np.all()
    np.testing.assert_array_equal(dec_a_np, a_np)
    np.testing.assert_array_equal(dec_z_np, z_np)

    codes_t = ion_pdg_tensor_from_AZ(torch.from_numpy(a_np), torch.from_numpy(z_np))
    valid_t, dec_a_t, dec_z_t = ion_pdg_tensor_to_AZ(codes_t)
    assert bool(valid_t.all())
    assert torch.equal(dec_a_t, torch.from_numpy(a_np))
    assert torch.equal(dec_z_t, torch.from_numpy(z_np))

    # Free-proton H1 <-> 2212 and ion label roundtrips
    assert target_pdg_from_label("H1") == 2212
    assert target_label_from_pdg(2212) == "H1"
    assert target_AZ_from_pdg(2212) == (1, 1)
    assert target_AZ_from_pdg(2112) == (1, 0)
    assert target_pdg_from_label("Ar40") == 1000180400
    assert target_label_from_pdg(1000180400) == "Ar40"
    assert target_AZ_from_pdg(1000180400) == (40, 18)

    masses = load_ame2020_nuclear_masses()
    extrap = load_ame2020_extrapolated_az()
    assert len(masses) > 3500
    assert len(extrap) == 177
    assert ground_state_nuclear_mass(40, 18) == pytest.approx(37.2155, rel=1e-4)


def test_lorentz_boost_numpy_torch_parity_and_energy_scale_gradcheck() -> None:
    rng = np.random.default_rng(20261215)
    p3 = rng.normal(scale=0.6, size=(8, 4, 3))
    masses = np.asarray([0.1056583755, 0.938272088, 0.13957039, 1.115683], dtype=np.float64)
    e = np.sqrt((p3**2).sum(axis=-1) + masses[None, :] ** 2)
    p4_lab = np.concatenate([e[..., None], p3], axis=-1)

    frame_p3 = rng.normal(scale=1.2, size=(8, 3))
    frame_e = np.sqrt((frame_p3**2).sum(axis=-1) + 4.5**2)
    frame_p4 = np.concatenate([frame_e[:, None], frame_p3], axis=-1)

    cm_np = boost_to_rest_frame_numpy(p4_lab, frame_p4)
    back_np = boost_from_rest_frame_numpy(cm_np.p4, frame_p4)
    assert cm_np.frame_valid.all()
    np.testing.assert_allclose(back_np.p4, p4_lab, rtol=1e-13, atol=1e-13)

    # Frame vector boosted to its own rest frame has zero spatial momentum
    self_rest = boost_to_rest_frame_numpy(frame_p4, frame_p4)
    np.testing.assert_allclose(self_rest.p4[:, 1:], 0.0, atol=1e-13)
    np.testing.assert_allclose(self_rest.p4[:, 0], 4.5, rtol=1e-13, atol=1e-13)

    # Exact PyTorch <-> NumPy parity
    cm_t = boost_to_rest_frame(torch.from_numpy(p4_lab), torch.from_numpy(frame_p4))
    back_t = boost_from_rest_frame(cm_t.p4, torch.from_numpy(frame_p4))
    np.testing.assert_allclose(cm_t.p4.numpy(), cm_np.p4, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(back_t.p4.numpy(), p4_lab, rtol=1e-13, atol=1e-13)

    # Implicit autograd gradcheck on solve_common_energy_scale
    m_t = torch.tensor([[0.13957, 0.93827, 0.49368], [0.10566, 1.11568, 0.93957]], dtype=torch.float64, requires_grad=True)
    q_t = torch.tensor([[0.5, 0.8, 0.3], [1.1, 0.4, 0.7]], dtype=torch.float64, requires_grad=True)
    mx_t = torch.tensor([2.6, 3.4], dtype=torch.float64, requires_grad=True)
    sol = solve_common_energy_scale(m_t, q_t, mx_t)
    assert bool(sol.feasible.all()) and bool(sol.converged.all())
    assert float(sol.energy_residual_GeV.detach().abs().max()) < 1e-12

    def _scale_fn(m_in: torch.Tensor, q_in: torch.Tensor, mx_in: torch.Tensor) -> torch.Tensor:
        return solve_common_energy_scale(m_in, q_in, mx_in).scale

    assert torch.autograd.gradcheck(_scale_fn, (m_t, q_t, mx_t), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_unified_kinematics_and_tki_rad_vs_deg() -> None:
    p_beam = np.asarray([[3.0, 0.0, 0.0, 3.0], [2.0, 0.0, 0.0, 2.0]], dtype=np.float64)
    p_lep = np.asarray(
        [
            [np.sqrt(1.5**2 + MUON_MASS_GEV**2), 0.4, 0.0, 1.4456832],
            [np.sqrt(1.2**2 + MUON_MASS_GEV**2), 0.0, 0.0, 1.2],  # exact zero pT guard
        ],
        dtype=np.float64,
    )
    p_prot = np.asarray(
        [
            [np.sqrt(0.8**2 + PROTON_MASS_GEV**2), -0.3, 0.2, 0.7141428],
            [np.sqrt(0.5**2 + PROTON_MASS_GEV**2), 0.0, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    q2 = q2_leptonic(p_beam, p_lep)
    om = omega(p_beam, p_lep)
    w = w_leptonic(p_beam, p_lep)
    xbj = x_bjorken(q2, om)
    y = inelasticity_y(om, p_beam[:, 0])
    assert np.all(q2 >= 0.0)
    assert np.all(np.isfinite(w))
    assert np.all(np.isfinite(xbj))
    assert np.all((y >= 0.0) & (y <= 1.0))

    tki_rad = compute_tki(p_lep, p_prot, beam_axis=(0.0, 0.0, 1.0), units="rad")
    tki_deg = compute_tki(p_lep, p_prot, beam_axis=(0.0, 0.0, 1.0), units="deg")
    np.testing.assert_allclose(tki_rad["delta_pT"], tki_deg["delta_pT"], rtol=1e-12)
    np.testing.assert_allclose(np.degrees(tki_rad["delta_alpha_T"][0]), tki_deg["delta_alpha_T"][0], rtol=1e-12)
    np.testing.assert_allclose(np.degrees(tki_rad["delta_phi_T"][0]), tki_deg["delta_phi_T"][0], rtol=1e-12)
    # Row 1 has zero transverse momentum: angles cleanly return NaN rather than inf/ZeroDivisionError
    assert tki_deg["delta_pT"][1] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(tki_deg["delta_alpha_T"][1])
    assert np.isnan(tki_deg["delta_phi_T"][1])


def test_545_species_observables_exact_hyperon_and_charm_conservation() -> None:
    """Verify hyperons (Lambda0, Sigma+, Xi-) and charm (D+, Lambda_c+) conserve Q, B, L without NaNs."""
    assert eval_fs.FINE_LINES == obs_fs.FINE_LINES
    assert eval_fs.write_fine_structure_plots is obs_fs.write_fine_structure_plots

    m_ar40 = ground_state_nuclear_mass(40, 18)
    m_ar39 = ground_state_nuclear_mass(39, 18)
    m_cl39 = ground_state_nuclear_mass(39, 17)

    # Event 0: nu_mu (14) + Ar40 (Q=18,B=40) -> mu- (13, Q=-1) + K+ (321, Q=+1) + Lambda0 (3122, Q=0,B=1) + Ar39 (Q=18,B=39)
    # Event 1: nu_mu (14) + Ar40 (Q=18,B=40) -> mu- (13, Q=-1) + D+ (411, Q=+1,B=0) + Sigma+ (3222, Q=+1,B=1) + Cl39 (Q=17,B=39)
    # Event 2: nu_mu (14) + Ar40 (Q=18,B=40) -> mu- (13, Q=-1) + K+ (321, Q=+1) + K0 (311, Q=0) + Xi- (3312, Q=-1,B=1) + Lambda_c+ (4122, Q=+1,B=1) + Ar38 (Q=18,B=38)
    m_ar38 = ground_state_nuclear_mass(38, 18)

    final_pdg = np.asarray(
        [
            [13, 321, 3122, 0, 0],
            [13, 411, 3222, 0, 0],
            [13, 321, 311, 3312, 4122],
        ],
        dtype=np.int64,
    )
    final_p3 = np.asarray(
        [
            [[0.1, 0.0, 1.5], [-0.1, 0.1, 0.6], [0.0, -0.1, 0.9], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.2, 0.0, 2.0], [-0.1, 0.2, 1.2], [-0.1, -0.2, 1.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.1, 0.1, 2.5], [0.1, -0.1, 0.8], [-0.1, 0.0, 0.7], [-0.1, 0.1, 1.0], [0.0, -0.1, 1.5]],
        ],
        dtype=np.float64,
    )
    final_mask = final_pdg != 0
    final_p4 = p4_from_pdg_p3_numpy(final_pdg, final_p3)
    final_p4[~final_mask] = 0.0

    rem_A = np.asarray([39, 39, 38], dtype=np.int64)
    rem_Z = np.asarray([18, 17, 18], dtype=np.int64)
    rem_N = rem_A - rem_Z
    rem_m = np.asarray([m_ar39, m_cl39, m_ar38], dtype=np.float64)

    initial_pdg = np.asarray([[14, 1000180400]] * 3, dtype=np.int64)
    initial_p4 = np.zeros((3, 2, 4), dtype=np.float64)
    rem_p4 = np.zeros((3, 4), dtype=np.float64)
    for i in range(3):
        e_vis = float(final_p4[i, :, 0].sum())
        px_vis, py_vis, pz_vis = (float(final_p4[i, :, c].sum()) for c in (1, 2, 3))
        a_c = e_vis - m_ar40
        pt2 = px_vis**2 + py_vis**2
        e_nu = (rem_m[i] ** 2 + pt2 + pz_vis**2 - a_c**2) / (2.0 * (pz_vis - a_c))
        initial_p4[i, 0] = [e_nu, 0.0, 0.0, e_nu]
        initial_p4[i, 1] = [m_ar40, 0.0, 0.0, 0.0]
        rem_p3 = np.asarray([-px_vis, -py_vis, e_nu - pz_vis], dtype=np.float64)
        rem_p4[i] = [np.sqrt(rem_m[i] ** 2 + float((rem_p3**2).sum())), *rem_p3]

    obs = observables_from_arrays(
        initial_pdg=initial_pdg,
        initial_p4=initial_p4,
        initial_mask=np.ones((3, 2), dtype=bool),
        final_pdg=final_pdg,
        final_p4=final_p4,
        final_mask=final_mask,
        remnant_present=np.ones(3, dtype=bool),
        remnant_A=rem_A,
        remnant_Z=rem_Z,
        remnant_N=rem_N,
        remnant_ground_mass=rem_m,
        remnant_p4=rem_p4,
        remnant_excitation=np.zeros(3, dtype=np.float64),
        remnant_valid_AZ=np.ones(3, dtype=bool),
        remnant_valid_closure=np.ones(3, dtype=bool),
    )
    np.testing.assert_allclose(obs["charge_residual"], 0.0, atol=1e-12)
    np.testing.assert_allclose(obs["baryon_residual"], 0.0, atol=1e-12)
    np.testing.assert_allclose(obs["lepton_mu_residual"], 0.0, atol=1e-12)
    np.testing.assert_allclose(obs["closure_norm"], 0.0, atol=1e-6)
