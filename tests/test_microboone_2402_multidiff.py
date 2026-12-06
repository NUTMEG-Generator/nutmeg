"""Comprehensive mathematical, physical, and end-to-end tests for Track 5a MicroBooNE arXiv:2402.19216 (704 bins)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from nutmeg.uq.microboone_2402_19216 import (
    ALL_14_BLOCKS,
    ALL_BLOCKS,
    BLOCKS_1D,
    BLOCKS_REMAINING_7,
    MULTIDIFF_SUITES,
    PION_CHARGED_MASS_GEV,
    PRD_TABLE4_GENERATORS,
    PROTON_MASS_GEV,
    SIGMA_1E38_TO_1E36,
    MicroBooNE240219216Evaluator,
    compute_wirecell_e_avail,
)
from nutmeg.uq.microboone_2609_40237 import (
    BNBFluxSpectrum,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_2402_DIR = REPO_ROOT / "data" / "experimental" / "microboone_2402_19216"
DATA_2609_DIR = REPO_ROOT / "data" / "experimental" / "microboone_2609_40237"
FLUX_PATH = DATA_2402_DIR / "numu_flux.txt"
BINS_2609_PATH = DATA_2609_DIR / "bin_definitions.json"
SPLIT_A_RS_NPZ = DATA_2609_DIR / "targets" / "uboone_2609_40237_rs_split_a_train.npz"

HAS_2402_FULL = all(
    (DATA_2402_DIR / fn).exists()
    for fn in ("xs.txt", "pred.txt", "cov.txt", "Ac.txt", "real_bins.txt", "numu_flux.txt")
)


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _p4_from_ke(ke: float, mass: float, cos_t: float = 1.0, phi: float = 0.0) -> list[float]:
    e = float(ke + mass)
    p = float(np.sqrt(max(e * e - mass * mass, 0.0)))
    s = float(np.sqrt(max(1.0 - cos_t * cos_t, 0.0)))
    return [e, p * s * np.cos(phi), p * s * np.sin(phi), p * cos_t]


@pytest.mark.skipif(not HAS_2402_FULL, reason="MicroBooNE 2402.19216 full release files not present")
def test_all_14_blocks_partition_ac_block_diagonal_and_ub_tune_prd_table4_parity():
    """Verify exact 704-bin partition, zero Ac off-block leakage, and exact PRD Table IV uB Tune chi2s."""
    ev = MicroBooNE240219216Evaluator.load(DATA_2402_DIR)
    assert ev.xs.shape == (704,)
    assert ev.pred_ub.shape == (704,)
    assert ev.cov.shape == (704, 704)
    assert ev.ac.shape == (704, 704)

    # Exact disjoint 704-bin partition across all 14 blocks (123 1D + 581 remaining = 704)
    n_1d = sum(hi - lo for lo, hi in BLOCKS_1D.values())
    n_rem = sum(hi - lo for lo, hi in BLOCKS_REMAINING_7.values())
    assert n_1d == 123
    assert n_rem == 581
    assert n_1d + n_rem == 704
    covered = np.zeros(704, dtype=int)
    for bname, (lo, hi) in ALL_BLOCKS.items():
        covered[lo:hi] += 1
    assert np.all(covered == 1), "ALL_BLOCKS must partition [0, 704) exactly once"

    # Strict Ac block-diagonality across all 14 blocks AND non-zero 0p-Np cross-smearing inside 0pNp_* blocks
    assert ev.verify_ac_block_diagonal() == 0.0
    for bname, split_idx in (
        ("0pNp_Emuon", 11),
        ("0pNp_CosThetaMu", 17),
        ("0pNp_Enu", 10),
        ("0pNp_nu", 3),
        ("0pNp_Eavail", 5),
        ("0pNp_CosThetaMu_Emu", 55),
    ):
        lo, hi = ALL_BLOCKS[bname]
        ac_b = ev.ac[lo:hi, lo:hi]
        cross_0n = float(np.max(np.abs(ac_b[:split_idx, split_idx:])))
        cross_n0 = float(np.max(np.abs(ac_b[split_idx:, :split_idx])))
        assert cross_0n > 1e-4 and cross_n0 > 1e-4, f"Expected 0p/Np Ac coupling in {bname}"

    # Verify ALL 14 blocks uB Tune rate+shape chi2 match PRD 110, 013006 Table IV to 0.06
    ub_14 = ev.evaluate_ub_tune_rate_shape()
    assert set(ub_14.keys()) == set(ALL_14_BLOCKS)
    for bname, ref in PRD_TABLE4_GENERATORS.items():
        got = ub_14[bname]
        assert got["ndof"] == int(ref["ndof"])
        assert abs(got["chi2_rate_shape"] - ref["ub_tune"]) < 0.06, (
            f"{bname}: got {got['chi2_rate_shape']:.4f}, PRD Table IV={ref['ub_tune']}"
        )

    # Physical integral consistency of pred.txt across 1D/2D/3D and bin-wise flux-averaged 0pNp_Enu
    assert abs(ub_14["0pNp_Enu"]["integrated_pred_1e36"] - 0.30911) < 5e-4
    assert abs(ub_14["0pNp_Emuon"]["integrated_pred_1e36"] - 0.31023) < 5e-4
    assert abs(ub_14["0pNp_Eavail"]["integrated_pred_1e36"] - 0.30827) < 5e-4
    assert abs(ub_14["0pNp_CosThetaP_Kp"]["integrated_data_1e36"] - 0.22546) < 5e-4
    assert abs(ub_14["Xp_Eavail_CosThetaMu_Emu"]["integrated_data_1e36"] - 0.31904) < 5e-4


@pytest.mark.skipif(not HAS_2402_FULL, reason="MicroBooNE 2402.19216 full release files not present")
def test_0pNp_Enu_binwise_flux_averaging_and_no_gev_division():
    """Verify 0pNp_Enu averages each bin over its OWN BNB flux slice (NO /GeV width division)."""
    ev = MicroBooNE240219216Evaluator.load(DATA_2402_DIR)
    flux = BNBFluxSpectrum.from_txt(FLUX_PATH)

    # Construct 1 deterministic synthetic event at the center of EVERY positive-flux bin in [0.0, 7.0] GeV
    # (1 each for 0p and Np, plus 1 NC event per energy bin), with exact known sigma(E)!
    pos_b = np.flatnonzero(flux.flux_bin > 0.0)
    e_mid = 0.5 * (flux.e_lo[pos_b] + flux.e_hi[pos_b])
    phi_b = flux.flux_bin[pos_b]
    phi_tot = float(np.sum(flux.flux_bin))
    n_e = int(e_mid.size)

    # Case 1: constant sigma_0p(E) = 0.05, sigma_Np(E) = 0.25, sigma_NC(E) = 0.10 (all in 10^{-36} cm^2/Ar)
    sig_0p_const = 0.05
    sig_np_const = 0.25
    sig_nc_const = 0.10
    sig_tot_const_1e36 = sig_0p_const + sig_np_const + sig_nc_const  # 0.40 -> 40.0 in 1e-38

    # Build 3*n_e weighted events: [0p_b, Np_b, NC_b] with weights proportional to Phi_b * sigma_c(E_b)
    n_tot = 3 * n_e
    pdg = np.zeros((n_tot, 2), dtype=np.int64)
    p4 = np.zeros((n_tot, 2, 4), dtype=np.float64)
    mask = np.zeros((n_tot, 2), dtype=bool)
    e_nu = np.zeros(n_tot, dtype=np.float64)
    w_const = np.zeros(n_tot, dtype=np.float64)
    w_lin = np.zeros(n_tot, dtype=np.float64)

    # Case 2: linearly rising sigma_0p(E) = 0.04 * E, sigma_Np(E) = 0.20 * E, sigma_NC(E) = 0.08 * E
    a0, an, anc = 0.04, 0.20, 0.08
    for i in range(n_e):
        e_i = float(e_mid[i])
        ph_i = float(phi_b[i])
        # 0p CC event (mu^- only)
        j0 = 3 * i
        pdg[j0, 0] = 13
        p4[j0, 0] = _p4_from_ke(max(min(0.4 * e_i, 1.5), 0.05), 0.105658)
        mask[j0, 0] = True
        e_nu[j0] = e_i
        w_const[j0] = ph_i * sig_0p_const
        w_lin[j0] = ph_i * (a0 * e_i)
        # Np CC event (mu^- + proton KE=0.10 GeV > 35 MeV)
        jn = 3 * i + 1
        pdg[jn, 0] = 13
        p4[jn, 0] = _p4_from_ke(max(min(0.4 * e_i, 1.5), 0.05), 0.105658)
        pdg[jn, 1] = 2212
        p4[jn, 1] = _p4_from_ke(0.10, PROTON_MASS_GEV)
        mask[jn, :2] = True
        e_nu[jn] = e_i
        w_const[jn] = ph_i * sig_np_const
        w_lin[jn] = ph_i * (an * e_i)
        # NC event (nu_mu only)
        jc = 3 * i + 2
        pdg[jc, 0] = 14
        p4[jc, 0] = [0.5 * e_i, 0.0, 0.0, 0.5 * e_i]
        mask[jc, 0] = True
        e_nu[jc] = e_i
        w_const[jc] = ph_i * sig_nc_const
        w_lin[jc] = ph_i * (anc * e_i)

    # Check Case 1: constant sigma -> diff_true for 0pNp_Enu must be ~[0.05]*10 + [0.25]*10!
    # (Tiny ~1-2% piecewise-discretization difference only on bins whose edges cut mid-way through a 0.05 GeV flux bin)
    res_c = ev.evaluate_events_rate_shape(
        pdg,
        p4,
        mask,
        mean_sigma_tot_1e38=sig_tot_const_1e36 / SIGMA_1E38_TO_1E36,
        weights=w_const,
        initial_e_nu_gev=e_nu,
        block_names=("0pNp_Enu",),
    )
    diff_c = np.asarray(res_c["0pNp_Enu"]["diff_true"], dtype=np.float64)
    # Using exact midpoint weights over 0.05-GeV bins vs exact fractional overlap: check exact ratio on aligned bins!
    # Aligned bins: [0.92,1.05] not aligned, [1.05,1.20] (idx 5) and [2.05,4.0] (idx 9) ARE exact multiples of 0.05 GeV!
    assert abs(diff_c[5] - sig_0p_const) < 1e-12
    assert abs(diff_c[9] - sig_0p_const) < 1e-12
    assert abs(diff_c[15] - sig_np_const) < 1e-12
    assert abs(diff_c[19] - sig_np_const) < 1e-12
    # And even on non-0.05-aligned bins, constant sigma matches within the 0.05-GeV midpoint discretization
    assert np.all(np.abs(diff_c[:10] - sig_0p_const) < 0.012)
    assert np.all(np.abs(diff_c[10:] - sig_np_const) < 0.06)

    # Check Case 2: linearly rising sigma(E) = a * E on exact 0.05-aligned bins [1.05, 1.20] and [2.05, 4.00]
    mean_sig_lin_1e36 = float(np.sum(phi_b * ((a0 + an + anc) * e_mid))) / phi_tot
    res_l = ev.evaluate_events_rate_shape(
        pdg,
        p4,
        mask,
        mean_sigma_tot_1e38=mean_sig_lin_1e36 / SIGMA_1E38_TO_1E36,
        weights=w_lin,
        initial_e_nu_gev=e_nu,
        block_names=("0pNp_Enu",),
    )
    diff_l = np.asarray(res_l["0pNp_Enu"]["diff_true"], dtype=np.float64)
    for j_aligned, (ea, eb) in ((5, (1.05, 1.20)), (9, (2.05, 4.00))):
        m_e = (e_mid >= ea) & (e_mid < eb)
        e_bar = float(np.sum(phi_b[m_e] * e_mid[m_e]) / np.sum(phi_b[m_e]))
        assert abs(diff_l[j_aligned] - a0 * e_bar) < 1e-12
        assert abs(diff_l[10 + j_aligned] - an * e_bar) < 1e-12


def test_wirecell_e_avail_prd_eq17_species_and_thresholds():
    """Verify PRD 110, 013006 Eq. (17) E_avail particle species rules and 35/10 MeV kinetic thresholds."""
    # 5 synthetic events testing every species category cleanly
    pdg = np.zeros((5, 6), dtype=np.int64)
    p4 = np.zeros((5, 6, 4), dtype=np.float64)
    mask = np.zeros((5, 6), dtype=bool)

    # Event 0: mu^- + sub-threshold proton (34 MeV) + sub-threshold pi^+ (9 MeV) + neutron + nuclear remnant -> E_avail = 0
    pdg[0, :5] = [13, 2212, 211, 2112, 1000180390]
    p4[0, 0] = _p4_from_ke(0.50, 0.105658)
    p4[0, 1] = _p4_from_ke(0.034, PROTON_MASS_GEV)
    p4[0, 2] = _p4_from_ke(0.009, PION_CHARGED_MASS_GEV)
    p4[0, 3] = _p4_from_ke(0.300, 0.939565)
    p4[0, 4] = [36.3, 0.0, 0.0, 0.1]
    mask[0, :5] = True

    # Event 1: mu^- + proton (0.120 GeV KE) + pi^+ (0.080 GeV KE) + pi^- (0.045 GeV KE) -> 0.245 GeV
    pdg[1, :4] = [13, 2212, 211, -211]
    p4[1, 0] = _p4_from_ke(0.60, 0.105658)
    p4[1, 1] = _p4_from_ke(0.120, PROTON_MASS_GEV)
    p4[1, 2] = _p4_from_ke(0.080, PION_CHARGED_MASS_GEV)
    p4[1, 3] = _p4_from_ke(0.045, PION_CHARGED_MASS_GEV)
    mask[1, :4] = True

    # Event 2: mu^- + pi^0 (E=0.320) + photon (E=0.055) + e^- (E=0.090) + K^+ (E=0.610) -> total energy = 1.075 GeV
    pdg[2, :5] = [13, 111, 22, 11, 321]
    p4[2, 0] = _p4_from_ke(0.50, 0.105658)
    p4[2, 1] = [0.320, 0.0, 0.0, np.sqrt(0.320**2 - 0.134977**2)]
    p4[2, 2] = [0.055, 0.0, 0.0, 0.055]
    p4[2, 3] = [0.090, 0.0, 0.0, 0.0899]
    p4[2, 4] = [0.610, 0.0, 0.0, np.sqrt(0.610**2 - 0.493677**2)]
    mask[2, :5] = True

    # Event 3: masked-out proton (must contribute 0) + unmasked neutrino (must contribute 0) + 2 protons (0.050 + 0.150)
    pdg[3, :4] = [2212, 14, 2212, 2212]
    p4[3, 0] = _p4_from_ke(0.500, PROTON_MASS_GEV)
    p4[3, 1] = [0.700, 0.0, 0.0, 0.700]
    p4[3, 2] = _p4_from_ke(0.050, PROTON_MASS_GEV)
    p4[3, 3] = _p4_from_ke(0.150, PROTON_MASS_GEV)
    mask[3, :4] = [False, True, True, True]

    # Event 4: just-below threshold proton (35 MeV - 1e-9) & pi^+ (10 MeV - 1e-9) -> excluded (0.0)
    # Event 5: just-above threshold proton (35 MeV + 1e-6) & pi^+ (10 MeV + 1e-6) -> included (0.045002)
    pdg = np.vstack([pdg, np.zeros((1, 6), dtype=np.int64)])
    p4 = np.vstack([p4, np.zeros((1, 6, 4), dtype=np.float64)])
    mask = np.vstack([mask, np.zeros((1, 6), dtype=bool)])

    pdg[4, :2] = [2212, 211]
    p4[4, 0] = _p4_from_ke(0.035 - 1e-9, PROTON_MASS_GEV)
    p4[4, 1] = _p4_from_ke(0.010 - 1e-9, PION_CHARGED_MASS_GEV)
    mask[4, :2] = True

    pdg[5, :2] = [2212, 211]
    p4[5, 0] = _p4_from_ke(0.035 + 1e-6, PROTON_MASS_GEV)
    p4[5, 1] = _p4_from_ke(0.010 + 1e-6, PION_CHARGED_MASS_GEV)
    mask[5, :2] = True

    e_av = compute_wirecell_e_avail(pdg, p4, mask)
    np.testing.assert_allclose(e_av, [0.0, 0.245, 1.075, 0.200, 0.0, 0.045002], atol=1e-12, rtol=1e-12)


@pytest.mark.skipif(not HAS_2402_FULL, reason="MicroBooNE 2402.19216 full release files not present")
def test_all_14_blocks_indicators_sparse_kish_and_h_energy_inc_closure():
    """Verify <1e-14 parity across all 14 blocks: dense indicators, sparse summary, Kish cov, and h_energy_inc."""
    ev = MicroBooNE240219216Evaluator.load(DATA_2402_DIR)
    flux = BNBFluxSpectrum.from_txt(FLUX_PATH)
    in_02_90 = (flux.e_lo >= 0.2 - 1e-12) & (flux.e_hi <= 9.0 + 1e-12) & (flux.flux_bin > 0)
    bnb_edges = np.column_stack([flux.e_lo[in_02_90], flux.e_hi[in_02_90]])
    n_eb = int(bnb_edges.shape[0])

    rng = np.random.default_rng(20261204)
    n_inc = 800
    pdg = np.zeros((n_inc, 6), dtype=np.int64)
    p4 = np.zeros((n_inc, 6, 4), dtype=np.float64)
    mask = np.zeros((n_inc, 6), dtype=bool)
    e_nu = rng.uniform(0.25, 5.2, size=n_inc)
    # Force explicit edge cases: low E_nu, high E_nu > 4.0 (excluded from 0pNp_Enu), high E_mu > 2.506, high Kp > 0.8
    e_nu[1] = 0.20
    e_nu[2] = 4.00
    e_nu[3] = 4.80

    for i in range(n_inc):
        if i % 5 == 0:
            # NC event
            pdg[i, 0] = 14
            p4[i, 0] = [0.5 * e_nu[i], 0.0, 0.0, 0.5 * e_nu[i]]
            mask[i, 0] = True
            continue
        # CC event with physically valid E_mu < E_nu
        e_mu_max = min(e_nu[i] - 0.02, 2.85 if i % 17 == 0 else 2.35)
        e_mu_lo = 0.115
        e_mu = rng.uniform(e_mu_lo, max(e_mu_max, e_mu_lo + 0.02))
        c_mu = rng.uniform(-0.99, 0.995)
        p4[i, 0] = _p4_from_ke(e_mu - 0.105658, 0.105658, cos_t=c_mu, phi=rng.uniform(0, 2 * np.pi))
        pdg[i, 0] = 13
        mask[i, 0] = True

        n_p = int(rng.choice([0, 1, 2, 3], p=[0.28, 0.44, 0.18, 0.10]))
        slot = 1
        for _ in range(n_p):
            kp = rng.uniform(0.01, 0.92 if i % 19 == 0 else 0.65)
            pdg[i, slot] = 2212
            p4[i, slot] = _p4_from_ke(kp, PROTON_MASS_GEV, cos_t=rng.uniform(-0.99, 0.995), phi=rng.uniform(0, 2 * np.pi))
            mask[i, slot] = True
            slot += 1
        if i % 3 == 0 and slot < 6:
            pdg[i, slot] = int(rng.choice([211, -211, 111, 22]))
            if abs(pdg[i, slot]) == 211:
                p4[i, slot] = _p4_from_ke(rng.uniform(0.005, 0.35), PION_CHARGED_MASS_GEV)
            elif pdg[i, slot] == 111:
                p4[i, slot] = _p4_from_ke(rng.uniform(0.02, 0.35), 0.134977)
            else:
                eg = rng.uniform(0.02, 0.30)
                p4[i, slot] = [eg, 0.0, 0.0, eg]
            mask[i, slot] = True

    mean_sig_1e38 = 41.25
    sig_1e36 = SIGMA_1E38_TO_1E36 * mean_sig_1e38

    inds = ev.event_inclusive_bin_indicators(
        pdg, p4, mask, initial_e_nu_gev=e_nu, bnb_e_edges=bnb_edges
    )
    assert set(inds.keys()) == set(ALL_14_BLOCKS)

    ev_rs = ev.evaluate_events_rate_shape(
        pdg, p4, mask, mean_sigma_tot_1e38=mean_sig_1e38, initial_e_nu_gev=e_nu
    )
    assert set(k for k in ev_rs if k != "_meta") == set(ALL_14_BLOCKS)

    sp_sum = ev.event_inclusive_sparse_summary(
        pdg, p4, mask, block_names=ALL_14_BLOCKS, initial_e_nu_gev=e_nu, bnb_e_edges=bnb_edges, compute_kish_cov=True
    )

    # 1. NC events strictly zero across ALL 14 blocks; row sums <= 1
    nc_rows = np.arange(0, n_inc, 5)
    for bname in ALL_14_BLOCKS:
        ind_b = inds[bname]["indicator"]
        assert np.max(np.abs(ind_b[nc_rows])) == 0.0
        assert np.all(np.sum(ind_b, axis=1) <= 1.0 + 1e-15)

    # 2. Exact event-by-event 0p/Np and 2D/3D cross-block identities
    ind_pm = inds["Pmult"]["indicator"]
    is_0p_ev = ind_pm[:, 0] > 0.5
    assert np.max(np.abs(inds["0pNp_CosThetaP_Kp"]["indicator"][is_0p_ev])) == 0.0
    np.testing.assert_array_equal(
        np.sum(inds["0pNp_CosThetaMu_Emu"]["indicator"], axis=1),
        np.sum(inds["Xp_CosThetaMu_Emu"]["indicator"], axis=1),
    )
    # 0pNp_Enu strictly excludes E_nu > 4.0 (e.g. event 3 at 4.80 GeV!)
    assert float(np.sum(inds["0pNp_Enu"]["indicator"][3])) == 0.0

    # 3. Exact < 1e-14 closure for block_rate_shape_operator, h_energy_inc, and sparse summary across ALL 14 blocks!
    for bname in ALL_14_BLOCKS:
        op_b = ev.block_rate_shape_operator(bname)
        r_inc = inds[bname]["r_inc"]
        h_en = inds[bname]["h_energy_inc"]
        assert h_en.shape == (int(op_b["ndof"]), n_eb)
        # Exact closure of h_energy_inc over BNB energy bins
        np.testing.assert_allclose(np.sum(h_en, axis=1), r_inc, rtol=1e-14, atol=1e-15)
        # Exact closure of energy-resolved folded differential cross section H_diff_b -> folded_diff
        h_diff_b = op_b["m_diff_from_inc_prob"] @ (sig_1e36 * h_en)
        folded_from_h = np.sum(h_diff_b, axis=1)
        folded_ev = np.asarray(ev_rs[bname]["p_diff"], dtype=np.float64)
        np.testing.assert_allclose(folded_from_h, folded_ev, rtol=1e-14, atol=1e-15)
        # Exact parity with sparse summary
        np.testing.assert_allclose(sp_sum["r_inc_by_block"][bname], r_inc, rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(sp_sum["h_energy_inc_by_block"][bname], h_en, rtol=1e-15, atol=1e-15)

    # 4. Special 0pNp_Enu flux-localization check: h_energy_inc[j, b] == 0 whenever b does NOT overlap [E_j_lo, E_j_hi]!
    lo_enu, hi_enu = ALL_BLOCKS["0pNp_Enu"]
    enu_edges = ev.edges[lo_enu:hi_enu]
    h_enu = inds["0pNp_Enu"]["h_energy_inc"]
    for j in range(20):
        a, b_hi = enu_edges[j, 0], enu_edges[j, 1]
        disjoint = (bnb_edges[:, 1] <= a - 1e-12) | (bnb_edges[:, 0] >= b_hi + 1e-12)
        assert np.max(np.abs(h_enu[j, disjoint])) == 0.0, f"0pNp_Enu bin {j} leaked into disjoint energy bins!"

    # 5. Exact < 1e-14 parity of sparse 704x704 Kish covariance (unit-weighted and arbitrarily weighted)
    ind_dense_704 = np.concatenate([inds[b]["indicator"] for b in ALL_14_BLOCKS], axis=1)
    r_dense_704 = np.mean(ind_dense_704, axis=0)
    cov_dense_unit = ((ind_dense_704.T @ ind_dense_704) / n_inc - np.outer(r_dense_704, r_dense_704)) / n_inc
    np.testing.assert_allclose(sp_sum["cov_r_inc_joint"], cov_dense_unit, rtol=1e-13, atol=1e-15)

    w_inc = rng.lognormal(0.0, 0.4, size=n_inc)
    sp_w = ev.event_inclusive_sparse_summary(
        pdg, p4, mask, block_names=ALL_14_BLOCKS, weights=w_inc, initial_e_nu_gev=e_nu, compute_kish_cov=True
    )
    w_tilde = w_inc / float(np.sum(w_inc))
    r_w = ind_dense_704.T @ w_tilde
    cent = ind_dense_704 - r_w[None, :]
    cov_dense_w = cent.T @ (cent * (w_tilde * w_tilde)[:, None])
    np.testing.assert_allclose(sp_w["cov_r_inc_joint"], cov_dense_w, rtol=1e-13, atol=1e-15)


@pytest.mark.skipif(not HAS_2402_FULL, reason="MicroBooNE 2402.19216 full release files not present")
def test_all_7_multidiff_suites_scale_free_rank_spd_and_gl_invariance():
    """Verify scale-free Corr(C) rank filtering, strict SPD, Cholesky, and GL(d) invariance on all 7 suites."""
    ev = MicroBooNE240219216Evaluator.load(DATA_2402_DIR)
    pipe = _load_script_module("m2mc_pipe_t5a", "scripts/microboone_2609_40237_m2mc_pipeline.py")

    expected_ranks = {
        "1d_non_redundant": (95, 93, 0),
        "energy_transfer_1d": (43, 43, 0),
        "2d_0pNp": (220, 210, 6),
        "2d_Xp": (69, 69, 0),
        "3d_Xp": (249, 242, 0),
        "multidiff_7blocks": (581, 520, 45),
        "all_14_blocks": (704, 621, 63),
    }

    for sname, (exp_bins, exp_ndof, exp_neg) in expected_ranks.items():
        op_s = ev.joint_rate_shape_operator(MULTIDIFF_SUITES[sname], corr_eig_tol=1e-11)
        assert int(op_s["d_diff_joint"].size) == exp_bins
        assert int(op_s["ndof_joint"]) == exp_ndof
        assert int(op_s["n_neg_corr_eigs"]) == exp_neg
        q = op_s["q_joint"]
        c_q = op_s["c_q_joint"]
        assert q.shape == (exp_bins, exp_ndof)
        np.testing.assert_allclose(q.T @ q, np.eye(exp_ndof), atol=1e-13)
        assert float(op_s["min_eig_c_q_joint"]) > 0.0

        # Correlation Cholesky strictly succeeds on projected c_q
        sd_q = np.sqrt(np.diag(c_q))
        rc_q = c_q / np.outer(sd_q, sd_q)
        rc_q = 0.5 * (rc_q + rc_q.T)
        np.fill_diagonal(rc_q, 1.0)
        np.linalg.cholesky(rc_q)

        # Verify evaluate_ub_tune_suite matches exact correlation-space projection to < 1e-7
        ub_s = ev.evaluate_ub_tune_suite(sname, corr_eig_tol=1e-11)
        c_sub = op_s["c_diff_joint"]
        sd_sub = np.sqrt(np.maximum(np.diag(c_sub), 1e-30))
        corr_sub = 0.5 * (c_sub / np.outer(sd_sub, sd_sub) + (c_sub / np.outer(sd_sub, sd_sub)).T)
        ev_r, vec_r = np.linalg.eigh(corr_sub)
        keep_r = ev_r > 1e-11 * ev_r[-1]
        res_raw = op_s["d_diff_joint"] - op_s["ac_joint"] @ ev.pred_ub[op_s["raw_indices"]]
        proj_c = vec_r[:, keep_r].T @ (res_raw / sd_sub)
        chi2_corr = float(np.sum((proj_c * proj_c) / ev_r[keep_r]))
        assert abs(ub_s["chi2_joint_rate_shape"] - chi2_corr) < 1e-7

        # Verify diagonal scaling (1e8 dynamic range), O(d), and dense GL(d) invariance on 2d_0pNp & multidiff_7blocks
        if sname in ("2d_0pNp", "multidiff_7blocks"):
            rng = np.random.default_rng(1234 + exp_ndof)
            r_q = q.T @ res_raw
            m_base = pipe._whitened_quad_and_nll(r_q, c_q, None)

            # 1. Arbitrary 1e8 diagonal rescaling -> exact < 1e-13 invariance
            d_big = np.exp(rng.uniform(-9.0, 9.0, size=exp_ndof))
            m_diag = pipe._whitened_quad_and_nll(d_big * r_q, (d_big[:, None] * c_q) * d_big[None, :], None)
            assert abs(m_diag["chi2"] - m_base["chi2"]) / max(m_base["chi2"], 1.0) < 1e-12

            # 2. Orthogonal rotation O(d) + moderate dense GL(d) within float64 dynamic range
            q_orth, _ = np.linalg.qr(rng.normal(size=(exp_ndof, exp_ndof)))
            m_orth = pipe._whitened_quad_and_nll(q_orth @ r_q, q_orth @ c_q @ q_orth.T, None)
            assert abs(m_orth["chi2"] - m_base["chi2"]) / max(m_base["chi2"], 1.0) < 1e-5

            d_mod = np.exp(rng.uniform(-1.0, 1.0, size=exp_ndof))
            a_gl = q_orth @ np.diag(d_mod)
            m_gl = pipe._whitened_quad_and_nll(a_gl @ r_q, a_gl @ c_q @ a_gl.T, None)
            assert abs(m_gl["chi2"] - m_base["chi2"]) / max(m_base["chi2"], 1.0) < 5e-5

    # Explicit scale-free correlation-rank invariance check: rescaling bins by 1e8 leaves ndof & chi2 invariant!
    rng_sf = np.random.default_rng(20261206)
    s_diag = np.exp(rng_sf.uniform(-9.0, 9.0, size=704))
    ev_scaled = MicroBooNE240219216Evaluator(
        data_dir=ev.data_dir,
        xs=ev.xs * s_diag,
        pred_ub=ev.pred_ub,
        cov=(s_diag[:, None] * ev.cov) * s_diag[None, :],
        ac=s_diag[:, None] * ev.ac,
        edges=ev.edges,
        row_edges=ev.row_edges,
        subrow_edges=ev.subrow_edges,
        enu_flux_fracs=ev.enu_flux_fracs,
        flux_total=ev.flux_total,
        flux_02_40=ev.flux_02_40,
    )
    for sname in ("2d_0pNp", "3d_Xp", "multidiff_7blocks"):
        op0 = ev.joint_rate_shape_operator(MULTIDIFF_SUITES[sname], corr_eig_tol=1e-11)
        op1 = ev_scaled.joint_rate_shape_operator(MULTIDIFF_SUITES[sname], corr_eig_tol=1e-11)
        np.testing.assert_allclose(op1["corr_eigvals"], op0["corr_eigvals"], rtol=1e-12, atol=1e-12)
        u0 = ev.evaluate_ub_tune_suite(sname, corr_eig_tol=1e-11)
        u1 = ev_scaled.evaluate_ub_tune_suite(sname, corr_eig_tol=1e-11)
        assert u1["ndof"] == u0["ndof"]
        assert abs(u1["chi2_joint_rate_shape"] - u0["chi2_joint_rate_shape"]) / max(u0["chi2_joint_rate_shape"], 1.0) < 5e-5


@pytest.mark.skipif(
    not (HAS_2402_FULL and SPLIT_A_RS_NPZ.exists() and BINS_2609_PATH.exists()),
    reason="Full 2402.19216 or 2609.40237 target files not present",
)


@pytest.mark.skipif(not HAS_2402_FULL, reason="MicroBooNE 2402.19216 full release files not present")
def test_1d_vs_2d_event_by_event_marginalization_and_no_overflow_tails():
    """Verify exact event-by-event 1D-vs-2D marginalization including E_mu > 2.506 & K_p > 0.800 tails."""
    ev = MicroBooNE240219216Evaluator.load(DATA_2402_DIR)
    m_mu = 0.1056583755
    rng = np.random.default_rng(20261203)

    # Mix of in-range 0p/Np events, high-E_mu (>2.506 GeV) tail events, high-K_p (>0.800 GeV) tail events,
    # low-E_mu (<0.106 GeV) underflow, exact upper/lower edge events, and NC events.
    n_rand = 400
    specs = []
    # Explicit edge & tail events: (has_mu, e_mu, cos_mu, kp_or_None, cos_p)
    specs.extend([
        (True, 3.20, 0.95, None, 0.0),         # 0p, E_mu > 2.506 (excluded in both 1D & 2D)
        (True, 2.80, 0.72, 0.25, 0.60),        # Np, E_mu > 2.506, K_p in range
        (True, 0.90, 0.55, 0.95, 0.40),        # Np, E_mu in range, K_p > 0.800 (excluded in Kp[1:] & 2D)
        (True, 3.10, -0.30, 1.15, -0.70),      # Np, BOTH E_mu > 2.506 and K_p > 0.800
        (True, 0.1058, 0.10, 0.20, 0.20),      # Np, E_mu < 0.106 underflow (excluded in both 1D & 2D)
        (True, 2.506, 1.0, 0.800, 1.0),        # Np, exact closed upper boundaries
        (True, 0.106, -1.0, 0.035, -1.0),      # exact 0p boundary (K_p == 0.035 -> 0p) & lower cos=-1
        (True, 0.50, 0.0, 0.03501, 0.0),       # just above Np threshold (K_p > 0.035 -> Np)
        (False, 0.0, 0.0, 0.40, 0.50),         # NC event (unassigned everywhere)
    ])
    for _ in range(n_rand):
        is_cc = rng.random() < 0.85
        e_mu = float(rng.uniform(0.1057, 3.5))
        cos_mu = float(rng.uniform(-1.0, 1.0))
        has_p = rng.random() < 0.70
        kp = float(rng.uniform(0.0, 1.15)) if has_p else None
        cos_p = float(rng.uniform(-1.0, 1.0))
        specs.append((is_cc, e_mu, cos_mu, kp, cos_p))

    n_ev = len(specs)
    pdg = np.zeros((n_ev, 3), dtype=np.int64)
    p4 = np.zeros((n_ev, 3, 4), dtype=np.float64)
    mask = np.zeros((n_ev, 3), dtype=bool)
    e_nu = np.full(n_ev, 1.5, dtype=np.float64)
    for i, (is_cc, e_mu, cos_mu, kp, cos_p) in enumerate(specs):
        slot = 0
        if is_cc:
            pdg[i, slot] = 13
            p4[i, slot] = _p4_from_ke(max(e_mu - m_mu, 1e-6), m_mu, cos_t=cos_mu)
            mask[i, slot] = True
            slot += 1
        if kp is not None:
            pdg[i, slot] = 2212
            p4[i, slot] = _p4_from_ke(kp, PROTON_MASS_GEV, cos_t=cos_p)
            mask[i, slot] = True
            slot += 1

    blocks = (
        "0pNp_Emuon",
        "0pNp_CosThetaMu_Emu",
        "Xp_Emuon",
        "Xp_CosThetaMu_Emu",
        "Kp",
        "0pNp_CosThetaP_Kp",
        "Pmult",
    )
    inds = ev.event_inclusive_bin_indicators(pdg, p4, mask, initial_e_nu_gev=e_nu, block_names=blocks)

    ind_emu_0pnp = inds["0pNp_Emuon"]["indicator"]
    ind_2d_mu = inds["0pNp_CosThetaMu_Emu"]["indicator"]
    ind_emu_xp = inds["Xp_Emuon"]["indicator"]
    ind_2d_xp = inds["Xp_CosThetaMu_Emu"]["indicator"]
    ind_kp = inds["Kp"]["indicator"]
    ind_2d_p = inds["0pNp_CosThetaP_Kp"]["indicator"]

    # 0pNp_CosThetaMu_Emu splits 0p (first 55 bins) / Np (last 69 bins)
    sp_mu = 55
    np.testing.assert_array_equal(ind_emu_0pnp[:, :11].sum(axis=1), ind_2d_mu[:, :sp_mu].sum(axis=1))
    np.testing.assert_array_equal(ind_emu_0pnp[:, 11:].sum(axis=1), ind_2d_mu[:, sp_mu:].sum(axis=1))
    np.testing.assert_array_equal(ind_emu_xp.sum(axis=1), ind_2d_xp.sum(axis=1))
    np.testing.assert_array_equal(ind_emu_0pnp[:, :11] + ind_emu_0pnp[:, 11:], ind_emu_xp)
    np.testing.assert_array_equal(ind_kp[:, 1:].sum(axis=1), ind_2d_p.sum(axis=1))

    # Explicit tail checks on rows 0..3:
    # Row 0: 0p with E_mu = 3.20 > 2.506 -> excluded in Emuon 1D & 2D, still counted in Kp[0] (0p) & Pmult[0]
    assert ind_emu_0pnp[0].sum() == 0.0 and ind_2d_mu[0].sum() == 0.0 and ind_emu_xp[0].sum() == 0.0
    assert ind_kp[0, 0] == 1.0 and inds["Pmult"]["indicator"][0, 0] == 1.0
    # Row 1: Np with E_mu = 2.80 > 2.506, K_p = 0.25 -> excluded in Emuon 1D/2D, included in Kp[1:] & 2D Kp
    assert ind_emu_0pnp[1].sum() == 0.0 and ind_2d_mu[1].sum() == 0.0
    assert ind_kp[1, 1:].sum() == 1.0 and ind_2d_p[1].sum() == 1.0
    # Row 2: Np with E_mu = 0.90, K_p = 0.95 > 0.800 -> included in Emuon 1D/2D, excluded in Kp & 2D Kp, in Pmult[1]
    assert ind_emu_0pnp[2, 11:].sum() == 1.0 and ind_2d_mu[2, sp_mu:].sum() == 1.0
    assert ind_kp[2].sum() == 0.0 and ind_2d_p[2].sum() == 0.0 and inds["Pmult"]["indicator"][2, 1] == 1.0
    # Row 3: BOTH E_mu > 2.506 and K_p > 0.800 -> excluded in all kinematic blocks, kept in Pmult[1]
    assert ind_emu_0pnp[3].sum() == 0.0 and ind_kp[3].sum() == 0.0 and inds["Pmult"]["indicator"][3, 1] == 1.0
    # Row 5: exact upper boundary E_mu = 2.506, K_p = 0.800, cos = +1.0 -> included in last bin
    assert ind_emu_0pnp[5, 21] == 1.0 and ind_kp[5, 14] == 1.0 and ind_2d_mu[5, sp_mu:].sum() == 1.0 and ind_2d_p[5].sum() == 1.0

    # Verify optional legacy overflow flag still reproduces last-bin tail folding when requested explicitly
    b_leg, _ = ev._assign_block_bin_indices(
        pdg, p4, mask, block_names=("0pNp_Emuon", "Kp", "Xp_Emuon"), overflow_1d_legacy=True
    )
    assert b_leg["0pNp_Emuon"][0] == 10 and b_leg["0pNp_Emuon"][1] == 21
    assert b_leg["Xp_Emuon"][0] == 10 and b_leg["Kp"][2] == 14




