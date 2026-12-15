"""Fast CPU-only synthetic smoke & library tests for standalone ``benchmarks/``."""
from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks.ood_holdout_eval import (
    AR40_PDG,
    C12_PDG,
    GEV2_TO_1E38,
    NUMU_PDG,
    PROTON_PDG,
    OODLeakageError,
    assert_ood_generators_strictly_held_out,
    build_2609_ood_gate_geometry,
    build_minerva_ood_gate_geometry,
    build_track4_baseline_comparison_table,
    decompose_stat_syst_spd,
    default_ood_data_path,
    evaluate_exposure_invariant_ood_gate_sweep,
    evaluate_ood_against_uq_release_bundle,
    evaluate_ood_t1xt2_scorecard_and_coverage,
    filter_energy_support_strict,
    load_hf_qel_ar40_pseudodata,
    load_minerva_ch_ood_pseudodata,
    summarize_track4_baseline_arm,
)
from benchmarks.ood_holdout_eval import main as ood_main
from benchmarks.oscillation_nd_fd import (
    ARM_NAMES,
    MUON_MASS_GEV,
    NEUTRON_MASS_GEV,
    PROTON_MASS_GEV,
    OscillationParams,
    _compute_gl_invariant_rank_aware_t1_from_cov,
    build_synthetic_nd_fd_benchmark_inputs,
    build_uq_release_bundle_from_track2_artifacts,
    eval_osc_probabilities,
    extract_oscillation_params,
    make_dune_like_config,
    make_t2k_like_config,
    osc_prob_2flavor_and_grad,
    osc_prob_2flavor_numu_survival,
    osc_prob_3flavor_matrix,
    predict_fd_spectrum,
    propagate_uq_bundle_to_fd_osc,
    reconstruct_event_enu,
    run_heldout_world_oscillation_benchmark,
    scan_delta_cp_sensitivity,
)
from benchmarks.oscillation_nd_fd import build_arg_parser as osc_build_arg_parser
from benchmarks.oscillation_nd_fd import main as osc_main
from nutmeg.experiments.minerva.cc0pi_stv import select_minerva_le_stv
from nutmeg.experiments.observables import ExternalObservableData
from nutmeg.uq.rate_flux import BNBFluxSpectrum
from nutmeg.uq.tangents import UQReleaseBundle


# ---------------------------------------------------------------------------
# Helpers: Synthetic Fixtures (Zero External Files)
# ---------------------------------------------------------------------------
def _make_cc0pi_ar40_events(
    rng: np.random.Generator, n: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    final_pdg = np.zeros((n, 4), dtype=np.int64)
    final_p4 = np.zeros((n, 4, 4), dtype=np.float64)
    final_mask = np.zeros((n, 4), dtype=bool)
    final_pdg[:, 0] = 13
    final_pdg[:, 1] = 2212
    final_mask[:, :2] = True
    p_mu = rng.uniform(0.30, 1.40, n)
    p_p = rng.uniform(0.32, 0.92, n)
    final_p4[:, 0, 0] = np.sqrt(p_mu ** 2 + 0.10566 ** 2)
    final_p4[:, 0, 1] = p_mu * 0.22
    final_p4[:, 0, 3] = p_mu * math.sqrt(1.0 - 0.22 ** 2)
    final_p4[:, 1, 0] = np.sqrt(p_p ** 2 + 0.93827 ** 2)
    final_p4[:, 1, 1] = -p_p * 0.28
    final_p4[:, 1, 3] = p_p * math.sqrt(1.0 - 0.28 ** 2)
    return final_pdg, final_p4, final_mask


@dataclass
class _SyntheticEval2609Result:
    counts_183: np.ndarray
    n_signal: int
    signal_weight_sum: float
    signal_weights: np.ndarray
    _ind: csr_matrix

    def sparse_indicator(self) -> csr_matrix:
        return self._ind


class _Synthetic2609Operator:
    """Minimal synthetic 183-bin truth operator stub for pure-CPU H5 loader & OOD-gate tests."""

    def __init__(self) -> None:
        self.bins: List[Dict[str, int]] = [
            {"global_bin": g, "block": (g % 6) + 1} for g in range(183)
        ]

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray,
        *,
        weights: np.ndarray,
    ) -> _SyntheticEval2609Result:
        w = np.asarray(weights, dtype=np.float64)
        # CC0pi signal: leading muon slot == 13 and proton slot == 2212
        sig = final_mask[:, 0] & (final_pdg[:, 0] == 13) & final_mask[:, 1] & (final_pdg[:, 1] == 2212)
        idx_sig = np.flatnonzero(sig)
        n_sig = int(idx_sig.size)
        if n_sig == 0:
            return _SyntheticEval2609Result(
                counts_183=np.zeros(183, dtype=np.float64),
                n_signal=0,
                signal_weight_sum=0.0,
                signal_weights=np.zeros(0, dtype=np.float64),
                _ind=csr_matrix((0, 183), dtype=np.float64),
            )
        p_mu = np.linalg.norm(final_p4[idx_sig, 0, 1:4], axis=1)
        b_idx = np.clip((p_mu * 100.0).astype(np.int64) % 183, 0, 182)
        w_sig = w[idx_sig]
        counts = np.bincount(b_idx, weights=w_sig, minlength=183).astype(np.float64)
        ind = csr_matrix(
            (np.ones(n_sig, dtype=np.float64), (np.arange(n_sig, dtype=np.int64), b_idx)),
            shape=(n_sig, 183),
        )
        return _SyntheticEval2609Result(
            counts_183=counts,
            n_signal=n_sig,
            signal_weight_sum=float(np.sum(w_sig)),
            signal_weights=w_sig,
            _ind=ind,
        )


def _make_synthetic_bnb_flux() -> BNBFluxSpectrum:
    edges = np.linspace(0.0, 10.0, 101, dtype=np.float64)
    e_lo = edges[:-1]
    e_hi = edges[1:]
    e_mid = 0.5 * (e_lo + e_hi)
    raw = np.exp(-((e_mid - 0.85) ** 2) / (2.0 * 0.65 ** 2)) + 0.05 * np.exp(-e_mid / 2.5)
    flux_bin = raw * (e_hi - e_lo)
    flux_bin = flux_bin / float(np.sum(flux_bin))
    flux_density = flux_bin / (e_hi - e_lo)
    return BNBFluxSpectrum(e_lo=e_lo, e_hi=e_hi, flux_bin=flux_bin, flux_density=flux_density)


def _make_synthetic_external_observable(
    name: str, edges: np.ndarray, seed: int
) -> ExternalObservableData:
    rng = np.random.default_rng(seed)
    nb = int(edges.size - 1)
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    y = np.linspace(0.8, 0.2, nb, dtype=np.float64)
    err_stat = 0.04 * y
    a_sy = rng.standard_normal((nb, 3)) * (0.06 * y[:, None])
    cov_syst = a_sy @ a_sy.T + np.diag((0.03 * y) ** 2)
    cov_tot = np.diag(err_stat ** 2) + cov_syst
    cov_tot = 0.5 * (cov_tot + cov_tot.T)
    err_tot = np.sqrt(np.diag(cov_tot))
    inv_sd = 1.0 / np.maximum(err_tot, 1e-30)
    corr = (inv_sd[:, None] * cov_tot) * inv_sd[None, :]
    corr = 0.5 * (corr + corr.T)
    q_proj = np.eye(nb, dtype=np.float64)
    ev = np.linalg.eigvalsh(cov_tot)
    return ExternalObservableData(
        experiment="synthetic_minerva",
        name=name,
        label=name,
        unit="GeV/c",
        edges=edges,
        widths=widths,
        centers=centers,
        y_data_1e38=y,
        err_tot_1e38=err_tot,
        err_stat_1e38=err_stat,
        cov_tot_1e38=cov_tot,
        corr_tot=corr,
        q_proj=q_proj,
        c_proj=cov_tot,
        y_proj=y.copy(),
        corr_eigvals=np.linalg.eigvalsh(corr),
        n_null_dropped=0,
        min_eig_c_proj=float(ev[0]),
        cond_c_proj=float(ev[-1] / max(ev[0], 1e-30)),
        per_nucleon_scale=1.0,
        normalization_kind="per_nucleon",
        release_variant="synthetic",
        source_file="synthetic",
    )


class _SyntheticMinervaEvaluator:
    def __init__(self) -> None:
        self._obs: Dict[str, ExternalObservableData] = {
            "dpt": _make_synthetic_external_observable(
                "dpt", np.array([0.0, 0.15, 0.30, 0.50, 0.80, 1.20], dtype=np.float64), seed=11
            ),
            "dalphat": _make_synthetic_external_observable(
                "dalphat", np.array([0.0, 30.0, 60.0, 90.0, 135.0, 180.0], dtype=np.float64), seed=12
            ),
            "dphit": _make_synthetic_external_observable(
                "dphit", np.array([0.0, 15.0, 30.0, 60.0, 120.0, 180.0], dtype=np.float64), seed=13
            ),
            "pn": _make_synthetic_external_observable(
                "pn", np.array([0.0, 0.20, 0.40, 0.65, 1.00, 1.50], dtype=np.float64), seed=14
            ),
        }
        self.observable_names: Tuple[str, ...] = tuple(self._obs.keys())

    def observable(self, name: str) -> ExternalObservableData:
        return self._obs[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray,
        *,
        observable_names: Tuple[str, ...],
        weights: np.ndarray | None = None,
        beam_dir: np.ndarray | None = None,
        compute_kish_cov: bool = False,
    ) -> Dict[str, object]:
        _ = (weights, compute_kish_cov)
        sel = select_minerva_le_stv(final_pdg, final_p4, final_mask, beam_dir=beam_dir)
        sig = np.asarray(sel["signal_mask"], dtype=bool)
        n_ev = int(final_pdg.shape[0])
        obs_map: Dict[str, Dict[str, np.ndarray]] = {}
        kin = sel["kinematics"]
        key_map = {"dpt": "dpt", "dalphat": "dalphat_deg", "dphit": "dphit_deg", "pn": "pn"}
        for on in observable_names:
            obs = self._obs[on]
            vals = np.asarray(kin[key_map[on]], dtype=np.float64)
            ind = np.zeros((n_ev, obs.n_bins), dtype=np.float64)
            in_b = sig & np.isfinite(vals) & (vals >= obs.edges[0]) & (vals < obs.edges[-1])
            if np.any(in_b):
                b_idx = np.clip(np.searchsorted(obs.edges, vals[in_b], side="right") - 1, 0, obs.n_bins - 1)
                ind[np.flatnonzero(in_b), b_idx] = 1.0
            obs_map[on] = {"indicator": ind}
        return {
            "signal_mask": sig,
            "n_signal": int(np.sum(sig)),
            "observables": obs_map,
        }


# ---------------------------------------------------------------------------
# 1. Oscillation Physics & ND -> FD Benchmark Tests
# ---------------------------------------------------------------------------
def test_oscillation_probabilities_exact_unitarity_2flavor_reduction_and_cp_asymmetry() -> None:
    """Verify 3-flavor unitarity (<1e-14), exact 2-flavor reduction, analytic grads, and CP asymmetry."""
    e_grid = np.linspace(0.25, 7.5, 80, dtype=np.float64)
    osc = OscillationParams(dm2_32=2.45e-3, sin2_th23=0.545, delta_cp=-0.5 * math.pi)

    for rho in (0.0, 2.848):
        for anti in (False, True):
            p_mat = osc_prob_3flavor_matrix(
                e_grid, 1300.0, osc.with_overrides(antineutrino=anti), matter_density_g_cm3=rho
            )
            assert p_mat.shape == (e_grid.size, 3, 3)
            assert np.all(p_mat >= 0.0) and np.all(p_mat <= 1.0 + 1e-14)
            np.testing.assert_allclose(np.sum(p_mat, axis=-1), 1.0, atol=1e-14)
            np.testing.assert_allclose(np.sum(p_mat, axis=-2), 1.0, atol=1e-14)

    osc_2f_limit = OscillationParams(
        dm2_32=2.45e-3, sin2_th23=0.56, dm2_21=0.0, sin2_th12=0.0, sin2_th13=0.0, delta_cp=0.0
    )
    p3_surv = osc_prob_3flavor_matrix(e_grid, 1300.0, osc_2f_limit, matter_density_g_cm3=0.0)[:, 1, 1]
    p2_surv = osc_prob_2flavor_numu_survival(e_grid, 1300.0, 2.45e-3, 0.56)
    np.testing.assert_allclose(p3_surv, p2_surv, atol=1e-14)

    _, dp_dm2, dp_s2 = osc_prob_2flavor_and_grad(e_grid, 1300.0, 2.45e-3, 0.56)
    eps_d, eps_s = 1e-8, 1e-7
    dp_dm2_fd = (
        osc_prob_2flavor_numu_survival(e_grid, 1300.0, 2.45e-3 + eps_d, 0.56)
        - osc_prob_2flavor_numu_survival(e_grid, 1300.0, 2.45e-3 - eps_d, 0.56)
    ) / (2.0 * eps_d)
    dp_s2_fd = (
        osc_prob_2flavor_numu_survival(e_grid, 1300.0, 2.45e-3, 0.56 + eps_s)
        - osc_prob_2flavor_numu_survival(e_grid, 1300.0, 2.45e-3, 0.56 - eps_s)
    ) / (2.0 * eps_s)
    np.testing.assert_allclose(dp_dm2, dp_dm2_fd, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(dp_s2, dp_s2_fd, rtol=1e-6, atol=1e-8)

    p_nu_cpv = eval_osc_probabilities(
        e_grid, 1300.0, osc, osc_model="3flavor", channel="nue_app", matter_density_g_cm3=0.0
    )
    p_anu_cpv = eval_osc_probabilities(
        e_grid,
        1300.0,
        osc.with_overrides(antineutrino=True),
        osc_model="3flavor",
        channel="nue_app",
        matter_density_g_cm3=0.0,
    )
    assert float(np.max(np.abs(p_nu_cpv - p_anu_cpv))) > 0.01

    p_nu_0 = eval_osc_probabilities(
        e_grid,
        1300.0,
        osc.with_overrides(delta_cp=0.0),
        osc_model="3flavor",
        channel="nue_app",
        matter_density_g_cm3=0.0,
    )
    p_anu_0 = eval_osc_probabilities(
        e_grid,
        1300.0,
        osc.with_overrides(delta_cp=0.0, antineutrino=True),
        osc_model="3flavor",
        channel="nue_app",
        matter_density_g_cm3=0.0,
    )
    np.testing.assert_allclose(p_nu_0, p_anu_0, atol=1e-14)


def test_event_level_enu_reco_calorimetric_qe_and_strict_9gev_exclusion() -> None:
    """Verify calorimetric missing-neutron response, exact QE kinematics, and strict 9-10 GeV exclusion."""
    cfg_dune = make_dune_like_config(neutron_vis_frac=0.20)
    p4 = np.zeros((3, 4, 4), dtype=np.float64)
    pdg = np.zeros((3, 4), dtype=np.int64)
    mask = np.zeros((3, 4), dtype=bool)
    e_true = np.array([2.5, 2.5, 9.4], dtype=np.float64)

    for i in (0, 1, 2):
        e_mu = 1.5
        p_mu = math.sqrt(e_mu * e_mu - MUON_MASS_GEV ** 2)
        p4[i, 0] = [e_mu, 0.0, 0.0, p_mu]
        pdg[i, 0] = 13
        mask[i, 0] = True

        ke_p = 0.5
        e_p = PROTON_MASS_GEV + ke_p
        p4[i, 1] = [e_p, 0.0, 0.0, math.sqrt(e_p * e_p - PROTON_MASS_GEV ** 2)]
        pdg[i, 1] = 2212
        mask[i, 1] = True

        ke_n = 0.4 if i != 1 else 0.0
        e_n = NEUTRON_MASS_GEV + ke_n
        p4[i, 2] = [e_n, 0.0, 0.0, math.sqrt(max(e_n * e_n - NEUTRON_MASS_GEV ** 2, 0.0))]
        pdg[i, 2] = 2112
        mask[i, 2] = i != 1

        p4[i, 3] = [36.3, 0.0, 0.0, 0.1]
        pdg[i, 3] = 1000180390
        mask[i, 3] = True

    rec_d = reconstruct_event_enu(p4, pdg, mask, e_true, cfg_dune, exclude_9_10_gev=True, smear_events=False)
    assert rec_d.n_excluded_ge_9gev == 1
    assert rec_d.selected_mask[0] and rec_d.selected_mask[1] and (not rec_d.selected_mask[2])
    np.testing.assert_allclose(
        rec_d.e_rec_gev[0], 1.5 + 0.5 + cfg_dune.binding_offset_per_proton_gev + 0.20 * 0.4, atol=1e-12
    )
    np.testing.assert_allclose(rec_d.e_neutron_missing_gev[0], 0.80 * 0.4, atol=1e-12)

    cfg_t2k = make_t2k_like_config(target_nucleus="CH")
    mn_eff = NEUTRON_MASS_GEV - cfg_t2k.qe_binding_energy_gev
    e_nu_exact = 0.75
    e_mu_q = 0.58
    p_mu_q = math.sqrt(e_mu_q * e_mu_q - MUON_MASS_GEV ** 2)
    cos_th_exact = (
        2.0 * e_nu_exact * (e_mu_q - mn_eff)
        + (PROTON_MASS_GEV ** 2)
        - (mn_eff ** 2)
        - (MUON_MASS_GEV ** 2)
        + 2.0 * mn_eff * e_mu_q
    ) / (2.0 * e_nu_exact * p_mu_q)
    sin_th_exact = math.sqrt(max(1.0 - cos_th_exact ** 2, 0.0))

    p4_q = np.zeros((2, 2, 4), dtype=np.float64)
    pdg_q = np.zeros((2, 2), dtype=np.int64)
    mask_q = np.zeros((2, 2), dtype=bool)
    for i in (0, 1):
        p4_q[i, 0] = [e_mu_q, p_mu_q * sin_th_exact, 0.0, p_mu_q * cos_th_exact]
        pdg_q[i, 0] = 13
        mask_q[i, 0] = True
    p4_q[1, 1] = [0.25, 0.0, 0.0, 0.20]
    pdg_q[1, 1] = 211
    mask_q[1, 1] = True

    rec_t = reconstruct_event_enu(p4_q, pdg_q, mask_q, np.array([e_nu_exact, e_nu_exact]), cfg_t2k)
    assert rec_t.selected_mask[0] and (not rec_t.selected_mask[1])
    np.testing.assert_allclose(rec_t.e_rec_gev[0], e_nu_exact, atol=1e-12)


def test_exact_zero_bias_asimov_recovery_all_arms_dune_and_t2k() -> None:
    """Verify exact zero-bias Asimov recovery (<1e-8) across all 4 arms on DUNE-like and T2K-like."""
    osc_true = OscillationParams(dm2_32=2.45e-3, sin2_th23=0.545, delta_cp=-0.5 * math.pi)
    for cfg in (
        make_dune_like_config(include_nue_appearance=True),
        make_t2k_like_config(include_nue_appearance=False),
    ):
        syn = build_synthetic_nd_fd_benchmark_inputs(
            cfg, osc_true, n_events_per_world=1600, n_t2_boot=16, seed=101
        )
        prop = propagate_uq_bundle_to_fd_osc(
            syn["bundle"],
            syn["cent_reco"].e_rec_gev,
            syn["cent_reco"].selected_mask,
            cfg,
            osc_true,
            flux_basis=syn["flux_basis"],
            h_rt_base=syn["h_rt_base"],
            fd_world_h_rt=syn["fd_world_h_rt"],
            nd_world_preds=syn["nd_world_preds"],
            nd_cent_pred=syn["nd_cent_pred"],
            world_weights=syn["world_weights"],
            l_t2_nd_to_fd=syn["l_t2_nd_to_fd"],
            l_t2_nd_self=syn["l_t2_nd_self"],
            c_exp_nd=syn["c_exp_nd"],
            j_flux_nd=syn["j_flux_nd"],
            nu_op_flux_nd=syn["nu_op_flux_nd"],
        )
        for arm in ARM_NAMES:
            h_arm = prop.h_rt_base if arm == "base_unadapted" else prop.h_rt_cent
            sh_arm = prop.delta_y_beam_mode_b if arm == "mode_b_t1xt2" else None
            y_as = predict_fd_spectrum(h_arm, cfg, osc_true) + (0.0 if sh_arm is None else sh_arm)
            fit = extract_oscillation_params(
                y_as, h_arm, prop.cov_by_arm[arm], cfg, osc_true, y_shift_fixed=sh_arm, compute_grid=False
            )
            assert abs(fit.bias_dm2) < 1e-9, f"{cfg.name} {arm} bias_dm2={fit.bias_dm2}"
            assert abs(fit.bias_sin2_th23) < 1e-8, f"{cfg.name} {arm} bias_sin2={fit.bias_sin2_th23}"
            assert fit.chi2_min < 1e-12
            assert fit.dchi2_true < 1e-12
            assert fit.covered_2d_68 and fit.covered_2d_90


def test_propagated_fd_covariances_strictly_spd_and_gl_d_scale_sanity() -> None:
    """Verify strict SPD of all propagated FD covariances, GL(d) invariance, and Mode A/B parity."""
    osc_true = OscillationParams(dm2_32=2.45e-3, sin2_th23=0.545)
    cfg_rho = make_dune_like_config(rho_nd_fd=0.92)
    cfg_zero = make_dune_like_config(rho_nd_fd=0.0)

    syn = build_synthetic_nd_fd_benchmark_inputs(
        cfg_rho, osc_true, n_events_per_world=1800, n_t2_boot=16, seed=202
    )
    prop_rho = propagate_uq_bundle_to_fd_osc(
        syn["bundle"],
        syn["cent_reco"].e_rec_gev,
        syn["cent_reco"].selected_mask,
        cfg_rho,
        osc_true,
        flux_basis=syn["flux_basis"],
        h_rt_base=syn["h_rt_base"],
        fd_world_h_rt=syn["fd_world_h_rt"],
        nd_world_preds=syn["nd_world_preds"],
        nd_cent_pred=syn["nd_cent_pred"],
        world_weights=syn["world_weights"],
        l_t2_nd_to_fd=syn["l_t2_nd_to_fd"],
        l_t2_nd_self=syn["l_t2_nd_self"],
        c_exp_nd=syn["c_exp_nd"],
        j_flux_nd=syn["j_flux_nd"],
        nu_op_flux_nd=syn["nu_op_flux_nd"],
    )
    for arm in ARM_NAMES:
        c = prop_rho.cov_by_arm[arm]
        np.testing.assert_allclose(c, c.T, atol=1e-12)
        assert float(np.linalg.eigvalsh(c)[0]) > 0.0
        assert prop_rho.min_eig_by_arm[arm] > 0.0

    prop_zero = propagate_uq_bundle_to_fd_osc(
        syn["bundle"],
        syn["cent_reco"].e_rec_gev,
        syn["cent_reco"].selected_mask,
        cfg_zero,
        osc_true,
        flux_basis=syn["flux_basis"],
        h_rt_base=syn["h_rt_base"],
        fd_world_h_rt=syn["fd_world_h_rt"],
        nd_world_preds=syn["nd_world_preds"],
        nd_cent_pred=syn["nd_cent_pred"],
        world_weights=syn["world_weights"],
        l_t2_nd_to_fd=syn["l_t2_nd_to_fd"],
        l_t2_nd_self=syn["l_t2_nd_self"],
        c_exp_nd=syn["c_exp_nd"],
        j_flux_nd=syn["j_flux_nd"],
        nu_op_flux_nd=syn["nu_op_flux_nd"],
    )
    np.testing.assert_allclose(
        prop_zero.cov_by_arm["mode_a_t1xt2"], prop_zero.cov_by_arm["mode_b_t1xt2"], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(prop_zero.delta_y_beam_mode_b, 0.0, atol=1e-15)

    prop_standalone = propagate_uq_bundle_to_fd_osc(
        syn["bundle"],
        syn["cent_reco"].e_rec_gev,
        syn["cent_reco"].selected_mask,
        cfg_rho,
        osc_true,
        flux_basis=syn["flux_basis"],
    )
    assert float(np.trace(prop_standalone.cov_by_arm["mode_b_t1xt2"])) < float(
        np.trace(prop_standalone.cov_by_arm["mode_a_t1xt2"])
    )

    rng = np.random.default_rng(777)
    d = prop_standalone.cov_exp_fd.shape[0]
    o_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    m_gl = np.diag(np.geomspace(1e-2, 1e2, d)) @ o_mat
    t1_orig = _compute_gl_invariant_rank_aware_t1_from_cov(
        prop_standalone.cov_t1_raw_fd,
        prop_standalone.cov_t1_raw_fd * 2.0 + 0.05 * prop_standalone.cov_exp_fd,
        prop_standalone.cov_exp_fd,
        prop_standalone.cov_bank_fd,
        delta_eff=0.85,
        beta2=0.40,
        n_eff=3.5,
        shrinkage_mode="rank_aware_neff",
    )
    t1_gl = _compute_gl_invariant_rank_aware_t1_from_cov(
        m_gl @ prop_standalone.cov_t1_raw_fd @ m_gl.T,
        m_gl @ (prop_standalone.cov_t1_raw_fd * 2.0 + 0.05 * prop_standalone.cov_exp_fd) @ m_gl.T,
        m_gl @ prop_standalone.cov_exp_fd @ m_gl.T,
        m_gl @ prop_standalone.cov_bank_fd @ m_gl.T,
        delta_eff=0.85,
        beta2=0.40,
        n_eff=3.5,
        shrinkage_mode="rank_aware_neff",
    )
    for key in ("eta1_eff", "tau0_eff", "r_eff", "rank_deficiency_frac", "chi_bar"):
        assert abs(t1_gl["shrinkage_telemetry"][key] - t1_orig["shrinkage_telemetry"][key]) < 1e-11
    c_push = m_gl @ t1_orig["cov_t1_v25"] @ m_gl.T
    assert float(np.linalg.norm(t1_gl["cov_t1_v25"] - c_push) / np.linalg.norm(c_push)) < 1e-11


@pytest.mark.slow
def test_mode_a_and_b_t1xt2_coverage_and_winkler_vs_t2_only_under_erec_bias() -> None:
    """Under synthetic E_nu^rec bias, Mode A/B T1xT2 restore coverage & beat T2-only on Winkler score."""
    osc_true = OscillationParams(dm2_32=2.45e-3, sin2_th23=0.545)
    cfg = make_dune_like_config(rho_nd_fd=0.92)
    syn = build_synthetic_nd_fd_benchmark_inputs(
        cfg, osc_true, n_events_per_world=2500, n_t2_boot=20, seed=303
    )
    prop = propagate_uq_bundle_to_fd_osc(
        syn["bundle"],
        syn["cent_reco"].e_rec_gev,
        syn["cent_reco"].selected_mask,
        cfg,
        osc_true,
        flux_basis=syn["flux_basis"],
        h_rt_base=syn["h_rt_base"],
        fd_world_h_rt=syn["fd_world_h_rt"],
        nd_world_preds=syn["nd_world_preds"],
        nd_cent_pred=syn["nd_cent_pred"],
        world_weights=syn["world_weights"],
        l_t2_nd_to_fd=syn["l_t2_nd_to_fd"],
        l_t2_nd_self=syn["l_t2_nd_self"],
        c_exp_nd=syn["c_exp_nd"],
        j_flux_nd=syn["j_flux_nd"],
        nu_op_flux_nd=syn["nu_op_flux_nd"],
    )
    res = run_heldout_world_oscillation_benchmark(
        config=cfg,
        osc_true=osc_true,
        propagated=prop,
        heldout_worlds=syn["world_migs"],
        world_nd_residuals=syn["world_nd_residuals"],
        c_exp_nd=syn["c_exp_nd"],
        j_flux_nd=syn["j_flux_nd"],
        nu_op_flux_nd=syn["nu_op_flux_nd"],
        l_t2_nd_to_fd=syn["l_t2_nd_to_fd"],
        l_t2_nd_self=syn["l_t2_nd_self"],
        n_toys_per_world=12,
        n_grid_dm2=17,
        n_grid_sin2=15,
        seed=303,
    )
    sc = res["scorecard"]
    assert sc["nd_adapted_t2_only"]["toy_cov_2d_90"] < 0.65
    assert sc["mode_a_t1xt2"]["toy_cov_2d_90"] >= 0.75
    assert sc["mode_b_t1xt2"]["toy_cov_2d_90"] >= 0.75
    assert sc["mode_a_t1xt2"]["mean_winkler_2d_90_e3"] < sc["nd_adapted_t2_only"]["mean_winkler_2d_90_e3"]
    assert sc["mode_b_t1xt2"]["mean_winkler_2d_90_e3"] < sc["nd_adapted_t2_only"]["mean_winkler_2d_90_e3"]
    assert res["worlds"]["GiBUU_2025p1"]["e_rec_bias_shift_vs_adapted_mev"] > 30.0
    assert res["worlds"]["NuWro_25.3"]["e_rec_bias_shift_vs_adapted_mev"] < -30.0


@pytest.mark.slow
def test_track2_bundle_replay_delta_cp_and_cli_help(tmp_path: Path) -> None:
    """Verify Stream A W=16 Track 2 replay, delta_CP scan, and python -m benchmarks.oscillation_nd_fd --help."""
    rng = np.random.default_rng(404)
    n_w, k_tot, z_dim = 16, 33, 16
    e_grid = np.linspace(0.11, 8.95, 90, dtype=np.float64)
    labels = [f"World_{i:02d}" for i in range(n_w)]
    z_worlds = rng.standard_normal((n_w, z_dim))
    a_cov = rng.standard_normal((k_tot, k_tot)) * 0.05
    cov_t2 = 0.5 * ((a_cov @ a_cov.T + 0.01 * np.eye(k_tot)) + (a_cov @ a_cov.T + 0.01 * np.eye(k_tot)).T)
    w_loc = np.full(n_w, 1.0 / n_w, dtype=np.float64)
    sig_w = np.stack([(38.0 + 1.5 * i) * np.maximum(e_grid - 0.10, 0.02) for i in range(n_w)], axis=0)

    t2_p = tmp_path / "stream_a_track2_uq_bundle.npz"
    wr_p = tmp_path / "stream_a_world_rates.npz"
    fi_p = tmp_path / "stream_a_fisher.npz"
    np.savez(
        t2_p,
        campaign=np.array("joint_full2609_2402"),
        z_cent=np.mean(z_worlds, axis=0),
        theta_rate_cent=np.array([0.02, -0.01, 0.0, 0.0, 0.0]),
        cov_alpha_t2=cov_t2,
        w_local_bma=w_loc,
        w_ske_18ch=w_loc,
        flux_loading_g=np.array([[0.075, 0.0], [0.0, 0.02]]),
    )
    np.savez(wr_p, e_bnb_mid_gev=e_grid, sigma_tot_worlds_bnb_grid_1e38=sig_w)
    np.savez(fi_p, labels=np.asarray(labels), Z_worlds=z_worlds)

    cfg = make_dune_like_config(e_lo_support=0.11, e_hi_support=8.0, include_nue_appearance=True)
    osc = OscillationParams(dm2_32=2.45e-3, sin2_th23=0.545, delta_cp=-0.5 * math.pi)
    out = build_uq_release_bundle_from_track2_artifacts(
        track2_uq_bundle_npz=t2_p,
        world_rates_npz=wr_p,
        fisher_npz=fi_p,
        config=cfg,
        osc_ref=osc,
        n_synthetic_events=1800,
        n_t2_boot=16,
        seed=404,
    )
    assert len(out["world_names"]) == 16
    assert out["bundle"].psi_80.shape == (1800, k_tot)
    prop = propagate_uq_bundle_to_fd_osc(
        out["bundle"], out["e_rec_cent"], out["sel_cent"], cfg, osc, e_true_gev=out["e_true_cent"]
    )
    y_as = predict_fd_spectrum(prop.h_rt_cent, cfg, osc)
    scan = scan_delta_cp_sensitivity(y_as, prop.h_rt_cent, prop.cov_by_arm["mode_a_t1xt2"], cfg, osc, n_points=25)
    assert abs(scan["delta_cp_hat_rad"] - osc.delta_cp) < 0.30
    assert scan["cpv_significance_sigma"] > 0.4

    # Verify CLI parser defaults and subprocess --help
    parsed = osc_build_arg_parser().parse_args([])
    assert parsed.t1_shrinkage_mode == "rank_aware_neff"
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.oscillation_nd_fd", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--uq-release-bundle" in proc.stdout

    # Run minimal CLI synthetic smoke + standalone UQReleaseBundle replay
    out_dir = tmp_path / "osc_cli"
    man = osc_main(
        [
            "--out-dir",
            str(out_dir),
            "--tag",
            "smoke",
            "--experiment",
            "dune_like",
            "--synthetic",
            "--smoke",
            "--n-events-per-world",
            "1200",
            "--n-toys",
            "3",
            "--n-grid-dm2",
            "13",
            "--n-grid-sin2",
            "11",
            "--heldout-worlds",
            "GiBUU",
        ]
    )
    uqb_path = man["runs"]["dune_like"]["paths"]["uq_release_bundle_npz"]
    assert Path(uqb_path).exists()
    rep = osc_main(
        [
            "--experiment",
            "dune_like",
            "--uq-release-bundle",
            str(uqb_path),
            "--smoke",
            "--n-toys",
            "3",
            "--n-grid-dm2",
            "13",
            "--n-grid-sin2",
            "11",
            "--heldout-worlds",
            "GiBUU",
        ]
    )
    assert rep["runs"]["dune_like"]["scorecard"]["mode_a_t1xt2"]["min_eig_cov_fd"] > 0.0


# ---------------------------------------------------------------------------
# 2. OOD Provenance Guard, Loaders, Exposure-Invariant Gate & T1xT2 Scorecard
# ---------------------------------------------------------------------------
def test_ood_provenance_guard_passes_clean_registries_and_fails_loud_on_leakage(tmp_path: Path) -> None:
    """Verify synthetic 11-world Fisher NPZ & Stream A registry pass, while any OOD leak fails loud."""
    clean_11 = [
        "GENIE / 3.2.0 / G18_10a_NUISANCE",
        "GENIE / 3.2.0 / G18_10b",
        "GENIE / 3.4.0 / AR23_20i",
        "GENIE / 3.4.0 / CRPA21",
        "GENIE / 3.4.0 / SuSAv2",
        "NEUT / 5.8.0 / default",
        "NEUT / 5.8.0 / DCC",
        "NuWro / 19.02 / LFG",
        "NuWro / 25.3.1 / default",
        "NuWro / 21.09 / SF",
        "GiBUU / 2025p1 / default",
    ]
    fi_npz = tmp_path / "fisher_11w.npz"
    np.savez(fi_npz, labels=np.asarray(clean_11), Z_worlds=np.zeros((11, 16), dtype=np.float64))
    audit_11 = assert_ood_generators_strictly_held_out(fisher_npz=fi_npz)
    assert audit_11.passed is True
    assert audit_11.n_trained_worlds_checked == 11
    assert audit_11.leaked_matches == ()

    stream_a_reg = {
        "worlds": [
            {"tag": "nu14_Ar40__tuneA", "name": "GENIE", "release": "ours", "tune": "G18_10a_02_11a", "share": 0.5, "held_out": False},
            {"tag": "nu14_Ar40__neut580", "name": "NEUT", "release": "5.8.0", "tune": "default", "share": 0.5, "held_out": False},
            {"tag": "nu14_Ar40__hf_qel", "name": "GENIE", "release": "ours", "tune": "G18_10a_hf_qel", "share": 0.0, "held_out": True},
        ],
        "channels": {
            "nu14_Ar40": {
                "active_worlds": ["nu14_Ar40__tuneA", "nu14_Ar40__neut580"],
                "held_out_worlds": ["nu14_Ar40__hf_qel"],
            }
        },
    }
    audit_sa = assert_ood_generators_strictly_held_out(registry=stream_a_reg)
    assert audit_sa.passed is True
    assert len(audit_sa.explicitly_held_out_worlds) == 1

    with pytest.raises(ValueError, match="failed closed"):
        assert_ood_generators_strictly_held_out(world_names=[])

    for leaked_name, expected_bid in (
        ("GENIE / ours-G18_10a_02_11a-bank / G18_10a_hf_qel", "g18_10a_hf_qel_ar40"),
        ("nu14_Ar40__hf_qel", "g18_10a_hf_qel_ar40"),
        ("NEUT / 5.9.2 / default", "neut_592_minerva_ch"),
        ("NEUT592", "neut_592_minerva_ch"),
        ("NuWro / 25.11.1 / default", "nuwro_25111_minerva_ch"),
        ("NUWROv25.11.1", "nuwro_25111_minerva_ch"),
    ):
        with pytest.raises(OODLeakageError, match=expected_bid):
            assert_ood_generators_strictly_held_out(world_names=clean_11[:4] + [leaked_name])

    bad_reg = {
        "worlds": [
            {"tag": "nu14_Ar40__hf_qel", "name": "GENIE", "release": "ours", "tune": "G18_10a_hf_qel", "share": 0.05, "held_out": True},
        ]
    }
    with pytest.raises(OODLeakageError, match="g18_10a_hf_qel_ar40"):
        assert_ood_generators_strictly_held_out(registry=bad_reg)

    with pytest.raises(OODLeakageError, match="neut_592_minerva_ch"):
        assert_ood_generators_strictly_held_out(ckpt={"contract": {"world_names": clean_11[:3] + ["NEUT / 5.9.2 / default"]}})

    leaked_ch_reg = {
        "worlds": [{"tag": "nu14_C12__tuneA", "name": "GENIE", "release": "3.2.0", "tune": "G18_10a_NUISANCE", "share": 1.0, "held_out": False}],
        "channels": {"nu14_C12": {"active_worlds": ["nu14_C12__nuwro_25.11.1"]}},
    }
    with pytest.raises(OODLeakageError, match="nuwro_25111_minerva_ch"):
        assert_ood_generators_strictly_held_out(registry=leaked_ch_reg)


def test_strict_9_to_10_gev_exclusion_and_synthetic_h5_loaders(tmp_path: Path, monkeypatch) -> None:
    """Verify strict 9-10 GeV filtering, flat-to-BNB normalization parity, and 12/13 pure-C12 CH scaling."""
    import h5py

    monkeypatch.delenv("NUTMEG_DATA_DIR", raising=False)
    assert default_ood_data_path("g18_10a_hf_qel_ar40") is None
    monkeypatch.setenv("NUTMEG_DATA_DIR", str(tmp_path / "data_root"))
    assert default_ood_data_path("g18_10a_hf_qel_ar40") == tmp_path / "data_root" / "ood_holdouts" / "g18_10a_hf_qel_ar40"

    with pytest.raises(ValueError, match="9-10 GeV"):
        filter_energy_support_strict(np.array([1.0, 2.0, 9.5]), e_lo=0.2, e_hi=10.0)

    rng = np.random.default_rng(20261204)
    n_in, n_lo, n_9_10 = 400, 30, 70
    e_all = np.concatenate([rng.uniform(0.25, 8.85, n_in), rng.uniform(0.05, 0.19, n_lo), rng.uniform(9.01, 9.99, n_9_10)])
    pdg, p4, mask = _make_cc0pi_ar40_events(rng, e_all.size)
    init_p4 = np.zeros((e_all.size, 2, 4), dtype=np.float64)
    init_p4[:, 0, 0] = e_all
    init_p4[:, 0, 3] = e_all
    init_p4[:, 1, 0] = 37.211
    init_pdg = np.tile(np.array([NUMU_PDG, AR40_PDG], dtype=np.int64), (e_all.size, 1))

    h5_p = tmp_path / "hf_qel_with_910.h5"
    with h5py.File(h5_p, "w") as h:
        g = h.create_group("val")
        g.create_dataset("final_pdg", data=pdg)
        g.create_dataset("final_p4", data=p4)
        g.create_dataset("final_mask", data=mask)
        g.create_dataset("initial_p4", data=init_p4)
        g.create_dataset("initial_pdg", data=init_pdg)
        g.create_group("rate").create_dataset("rate_event_weight", data=np.ones(e_all.size, dtype=np.float64))
        h.create_group("rate").create_group("normalization").create_dataset(
            "integral_target", data=np.array([1.5e-8], dtype=np.float64)
        )

    op = _Synthetic2609Operator()
    flux = _make_synthetic_bnb_flux()
    with pytest.raises(ValueError, match="9-10 GeV"):
        load_hf_qel_ar40_pseudodata(h5_p, op_2609=op, flux_bnb=flux, e_lo=0.2, e_hi=9.5)

    res = load_hf_qel_ar40_pseudodata(h5_p, op_2609=op, flux_bnb=flux, e_lo=0.2, e_hi=9.0)
    aud = res["energy_audit"]
    assert aud["n_raw_rows"] == n_in + n_lo + n_9_10
    assert aud["n_excluded_lt_elo"] == n_lo
    assert aud["n_excluded_9_to_10_gev"] == n_9_10
    assert aud["n_kept_rows"] == n_in
    assert aud["strictly_excludes_9_10_gev"] is True
    assert aud["e_max_kept_gev"] < 9.0
    assert res["mean_sigma_tot_1e38"] > 0.0
    assert float(np.linalg.eigvalsh(res["cov_kish_183"])[0]) >= -1e-12

    # Verify flat-to-BNB source_files fallback matches integral_target to <1e-12
    e_bank = np.linspace(0.2, 10.0, 491, dtype=np.float64)
    pdg_a, p4_a, mask_a = _make_cc0pi_ar40_events(rng, e_bank.size)
    ip4_a = np.zeros((e_bank.size, 2, 4), dtype=np.float64)
    ip4_a[:, 0, 0] = e_bank
    ip4_a[:, 0, 3] = e_bank
    ipdg_a = np.tile(np.array([NUMU_PDG, AR40_PDG], dtype=np.int64), (e_bank.size, 1))
    sigma_flat_per_nuc_cm2 = 2.5e-38
    int_target_gev2 = (sigma_flat_per_nuc_cm2 * (40.0 / 1.0e-38) * 9.8) / GEV2_TO_1E38
    h5_int = tmp_path / "hf_int.h5"
    h5_sf = tmp_path / "hf_sf.h5"
    for hp, use_sf in ((h5_int, False), (h5_sf, True)):
        with h5py.File(hp, "w") as h:
            g = h.create_group("val")
            g.create_dataset("final_pdg", data=pdg_a)
            g.create_dataset("final_p4", data=p4_a)
            g.create_dataset("final_mask", data=mask_a)
            g.create_dataset("initial_p4", data=ip4_a)
            g.create_dataset("initial_pdg", data=ipdg_a)
            if use_sf:
                h.create_group("source_files").create_dataset(
                    "sigma_kept_cm2_per_nucleon", data=np.array([sigma_flat_per_nuc_cm2], dtype=np.float64)
                )
            else:
                h.create_group("rate").create_group("normalization").create_dataset(
                    "integral_target", data=np.array([int_target_gev2], dtype=np.float64)
                )
    r_int = load_hf_qel_ar40_pseudodata(h5_int, op_2609=op, flux_bnb=flux, e_lo=0.2, e_hi=9.0)
    r_sf = load_hf_qel_ar40_pseudodata(h5_sf, op_2609=op, flux_bnb=flux, e_lo=0.2, e_hi=9.0)
    assert r_sf["sigma_source"] == "h5_source_files_sigma_kept_flat_to_bnb"
    np.testing.assert_allclose(r_sf["sigma_true_183"], r_int["sigma_true_183"], rtol=1e-12)

    # Verify MINERvA CH v2 H5 loader: CH (C12 + H1) scale == 1.0, pure C12 scale == 12/13, H1 CC0pi null check
    ev_min = _SyntheticMinervaEvaluator()
    n_c12, n_h1, n_hi = 300, 60, 40
    n_tot = n_c12 + n_h1 + n_hi
    enu = np.concatenate([rng.uniform(2.0, 7.5, n_c12 + n_h1), rng.uniform(9.1, 11.0, n_hi)])
    tgta = np.concatenate([np.full(n_c12, 12), np.full(n_h1, 1), np.full(n_hi, 12)]).astype(np.int32)
    tgt_pdg = np.where(tgta == 12, C12_PDG, PROTON_PDG).astype(np.int64)
    p_mu = rng.uniform(2.0, 4.5, n_tot)
    th_mu = rng.uniform(0.03, 0.25, n_tot)
    phi_mu = rng.uniform(0.0, 2.0 * math.pi, n_tot)
    p_p = rng.uniform(0.55, 1.05, n_tot)
    th_p = rng.uniform(0.15, 0.85, n_tot)
    phi_p = phi_mu + math.pi + rng.normal(0.0, 0.35, n_tot)
    pdg_m = np.zeros((n_tot, 3), dtype=np.int64)
    p4_m = np.zeros((n_tot, 3, 4), dtype=np.float64)
    mask_m = np.zeros((n_tot, 3), dtype=bool)
    pdg_m[:, 0] = 13
    p4_m[:, 0] = np.column_stack(
        [np.sqrt(p_mu ** 2 + 0.10566 ** 2), p_mu * np.sin(th_mu) * np.cos(phi_mu), p_mu * np.sin(th_mu) * np.sin(phi_mu), p_mu * np.cos(th_mu)]
    )
    pdg_m[:, 1] = 2212
    p4_m[:, 1] = np.column_stack(
        [np.sqrt(p_p ** 2 + 0.93827 ** 2), p_p * np.sin(th_p) * np.cos(phi_p), p_p * np.sin(th_p) * np.sin(phi_p), p_p * np.cos(th_p)]
    )
    mask_m[:, :2] = True
    is_h1 = tgta == 1
    pdg_m[is_h1, 2] = 211
    p4_m[is_h1, 2, 0] = 0.45
    p4_m[is_h1, 2, 3] = math.sqrt(0.45 ** 2 - 0.13957 ** 2)
    mask_m[is_h1, 2] = True
    ip4_m = np.zeros((n_tot, 2, 4), dtype=np.float64)
    ip4_m[:, 0, 0] = enu
    ip4_m[:, 0, 3] = enu
    ipdg_m = np.column_stack([np.full(n_tot, NUMU_PDG, dtype=np.int64), tgt_pdg])

    ch_dir = tmp_path / "h5v2_nuwro2511"
    ch_dir.mkdir()
    with h5py.File(ch_dir / "train_0000.h5", "w") as h:
        g = h.create_group("train")
        g.create_dataset("final_pdg", data=pdg_m)
        g.create_dataset("final_p4", data=p4_m)
        g.create_dataset("final_mask", data=mask_m)
        g.create_dataset("initial_p4", data=ip4_m)
        g.create_dataset("initial_pdg", data=ipdg_m)
        sf = h.create_group("source_files")
        sf.create_dataset("path", data=np.array([b"NUWROv25.11.1_NUISFLAT.root"]))
        sf.create_dataset("sigma_kept_cm2_per_nucleon", data=np.array([1.0e-38], dtype=np.float64))

    res_ch = load_minerva_ch_ood_pseudodata(
        ch_dir, benchmark_id="nuwro_25111_minerva_ch", ev_minerva=ev_min, input_format="h5v2"
    )
    assert res_ch["target_composition_detected"] == "CH"
    assert res_ch["per_nucleon_target_scale_applied"] == 1.0
    assert res_ch["h1_charge_conservation_null_ok"] is True
    assert res_ch["energy_audit"]["strictly_excludes_9_10_gev"] is True
    assert res_ch["n_high_e_ge9_signal_excluded_audit"] > 0

    c12_dir = tmp_path / "h5v2_neut592"
    c12_dir.mkdir()
    c12_sl = slice(0, n_c12)
    with h5py.File(c12_dir / "train_0000.h5", "w") as h:
        g = h.create_group("train")
        g.create_dataset("final_pdg", data=pdg_m[c12_sl])
        g.create_dataset("final_p4", data=p4_m[c12_sl])
        g.create_dataset("final_mask", data=mask_m[c12_sl])
        g.create_dataset("initial_p4", data=ip4_m[c12_sl])
        g.create_dataset("initial_pdg", data=ipdg_m[c12_sl])
        sf = h.create_group("source_files")
        sf.create_dataset("path", data=np.array([b"NEUT592_NUISFLAT.root"]))
        sf.create_dataset("sigma_kept_cm2_per_nucleon", data=np.array([1.0e-38], dtype=np.float64))

    res_c12 = load_minerva_ch_ood_pseudodata(
        c12_dir, benchmark_id="neut_592_minerva_ch", ev_minerva=ev_min, input_format="h5v2"
    )
    assert res_c12["target_composition_detected"] == "pure_C12"
    assert abs(res_c12["per_nucleon_target_scale_applied"] - (12.0 / 13.0)) < 1e-12


def test_exposure_invariant_ood_gate_sweep_and_2609_folded_parity() -> None:
    """Verify SPD stat/syst split, <1e-12 P_prof exposure invariance, OOD firing, and 2609 folded/unfolded parity."""
    ev_min = _SyntheticMinervaEvaluator()
    hl_objs = [ev_min.observable(on) for on in ("dpt", "dalphat", "dphit", "pn")]
    for obs in hl_objs:
        c_st, c_sy = decompose_stat_syst_spd(obs.c_proj, err_stat=obs.err_stat_1e38)
        assert float(np.linalg.eigvalsh(c_st)[0]) > 0.0
        assert float(np.linalg.eigvalsh(c_sy)[0]) > 0.0
        assert float(np.linalg.norm((c_st + c_sy) - obs.c_proj) / np.linalg.norm(obs.c_proj)) < 1e-13

    geom = build_minerva_ood_gate_geometry(hl_objs, n_ref=10000.0)
    d = int(geom["c_stat_1x"].shape[0])
    sd_1x = np.sqrt(np.diag(geom["c_stat_1x"] + geom["c_syst"]))
    r_ood = 3.5 * sd_1x * np.where(np.arange(d) % 2 == 0, 1.0, -1.0)
    sweep = evaluate_exposure_invariant_ood_gate_sweep(
        r_ood_raw=r_ood,
        c_stat_1x=geom["c_stat_1x"],
        c_syst=geom["c_syst"],
        c_ref=geom["c_ref"],
        block_ops=geom["block_ops"],
        j_nuis=None,
        exposure_scales=(0.1, 1.0, 10.0, 100.0),
        n_trials=120,
        n_boot=128,
        seed=20261204,
    )
    assert sweep["p_prof_strictly_invariant"] is True
    assert sweep["max_p_prof_drift_vs_ref"] < 1e-12
    assert sweep["max_null_far_phys"] <= 0.04
    assert sweep["min_ood_firing_rate_ge_1x"] >= 0.95
    de_1x = float(sweep["per_exposure"]["1x"]["noiseless_delta_eff"])
    de_100x = float(sweep["per_exposure"]["100x"]["noiseless_delta_eff"])
    assert de_1x > 0.5 and abs(de_100x - de_1x) / de_1x < 0.05

    # Synthetic 2609 folded vs unfolded c_ref parity + explicit j_nuis projector check
    rng = np.random.default_rng(77)
    m_sub = 24
    sub_idx = np.arange(m_sub, dtype=np.int64)
    ac_sub = 0.85 * np.eye(m_sub) + 0.15 / m_sub * np.ones((m_sub, m_sub))
    j_nuis = rng.standard_normal((m_sub, 2)) * 0.04
    z_syn = {
        "bin_indices": sub_idx,
        "ac_sub": ac_sub,
        "t_map": np.eye(m_sub, dtype=np.float64),
        "u_sub": np.eye(m_sub, dtype=np.float64),
        "vr_sub": np.eye(m_sub, dtype=np.float64),
        "blocks": np.array([1, 2, 3, 4, 5, 6], dtype=np.int64),
        "c_stat_rs": 0.01 * np.eye(m_sub, dtype=np.float64),
        "c_syst_rs": 0.005 * np.eye(m_sub, dtype=np.float64) + j_nuis @ j_nuis.T,
        "woodbury_raw_j_det": j_nuis,
    }
    op_2609 = _Synthetic2609Operator()
    p_unfolded = np.full(183, 0.25, dtype=np.float64)
    p_folded = np.zeros(183, dtype=np.float64)
    p_folded[sub_idx] = ac_sub @ p_unfolded[sub_idx]
    g_unf = build_2609_ood_gate_geometry(z_syn, op_2609, p_unfolded, n_ref=10000.0, p_cent_is_folded=False)
    g_fld = build_2609_ood_gate_geometry(z_syn, op_2609, p_folded, n_ref=10000.0, p_cent_is_folded=True)
    np.testing.assert_allclose(g_unf["c_ref"], g_fld["c_ref"], rtol=1e-12, atol=1e-15)
    assert g_unf["j_nuis"] is not None


def test_honest_t1xt2_rank_aware_coverage_bundle_eval_and_baseline_table() -> None:
    """Verify T1xT2 (rank_aware_neff) Mode A/B coverage, UQReleaseBundle OOD eval, and baseline table diffs."""
    rng = np.random.default_rng(314159)
    d_tgt, d_tr, k_par, n_w = 24, 20, 6, 11
    c_exp_t = 0.01 * np.eye(d_tgt)
    c_exp_tr = 0.01 * np.eye(d_tr)
    jf_t = rng.standard_normal((d_tgt, 2)) * 0.04
    jf_tr = rng.standard_normal((d_tr, 2)) * 0.04
    c_exp_t = 0.5 * ((c_exp_t + jf_t @ jf_t.T) + (c_exp_t + jf_t @ jf_t.T).T)
    c_exp_tr = 0.5 * ((c_exp_tr + jf_tr @ jf_tr.T) + (c_exp_tr + jf_tr @ jf_tr.T).T)
    nu_op = np.linalg.solve(np.eye(2) + jf_tr.T @ (100.0 * jf_tr), jf_tr.T * 100.0)
    j_tr = rng.standard_normal((d_tr, k_par)) * 0.25
    j_tgt = rng.standard_normal((d_tgt, k_par)) * 0.25
    w_tr = np.linalg.solve(c_exp_tr, np.eye(d_tr))
    a_t2 = np.linalg.solve(j_tr.T @ w_tr @ j_tr + 2.0 * np.eye(k_par), j_tr.T @ w_tr)
    cov_a = 0.5 * ((a_t2 @ c_exp_tr @ a_t2.T) + (a_t2 @ c_exp_tr @ a_t2.T).T)

    u_phys, _ = np.linalg.qr(rng.standard_normal((d_tgt, 6)))
    y_cent = np.ones(d_tgt)
    y_cent_tr = np.ones(d_tr)
    y_w_t = y_cent[None, :] + (rng.standard_normal((n_w, 6)) * 0.28) @ u_phys.T
    y_w_tr = y_cent_tr[None, :] + rng.standard_normal((n_w, d_tr)) * 0.15
    y_ood_t = y_cent + (u_phys @ np.array([0.35, -0.30, 0.28, -0.22, 0.20, 0.18]))
    y_ood_tr = y_cent_tr + rng.standard_normal(d_tr) * 0.15
    w_prior = np.full(n_w, 1.0 / n_w, dtype=np.float64)

    res_rho1 = evaluate_ood_t1xt2_scorecard_and_coverage(
        y_ood_tgt=y_ood_t,
        y_cent_tgt=y_cent,
        y_worlds_tgt=y_w_t,
        j_tgt=j_tgt,
        c_exp_tgt=c_exp_t,
        c_bank_tgt=1e-4 * np.eye(d_tgt),
        w_prior=w_prior,
        cov_alpha_t2=cov_a,
        a_t2=a_t2,
        y_worlds_tr=y_w_tr,
        y_cent_tr=y_cent_tr,
        c_exp_tr=c_exp_tr,
        j_tr=j_tr,
        y_ood_tr=y_ood_tr,
        j_flux_tgt=jf_t,
        j_flux_tr=jf_tr,
        nu_op_flux_tr=nu_op,
        rho_beam=1.0,
        delta_eff=1.2,
        beta2=0.50,
        n_cov_trials=160,
        adaptive_linear_t2=True,
        seed=101,
    )
    ft2_a = res_rho1["frequentist"]["t2_only"]["mode_a"]
    fra_a = res_rho1["frequentist"]["t1xt2_rank_aware_neff"]["mode_a"]
    fra_b = res_rho1["frequentist"]["t1xt2_rank_aware_neff"]["mode_b"]
    assert fra_a["cov68_canon"] > ft2_a["cov68_canon"]
    assert fra_a["cov90_canon"] > ft2_a["cov90_canon"]
    assert fra_a["cov68_canon"] >= 0.62 and fra_a["cov90_canon"] >= 0.85
    assert fra_b["cov68_canon"] >= 0.62 and fra_b["cov90_canon"] >= 0.85
    assert fra_a["mean_nll"] < ft2_a["mean_nll"]

    res_rho0 = evaluate_ood_t1xt2_scorecard_and_coverage(
        y_ood_tgt=y_ood_t,
        y_cent_tgt=y_cent,
        y_worlds_tgt=y_w_t,
        j_tgt=j_tgt,
        c_exp_tgt=c_exp_t,
        c_bank_tgt=1e-4 * np.eye(d_tgt),
        w_prior=w_prior,
        cov_alpha_t2=cov_a,
        a_t2=a_t2,
        y_worlds_tr=y_w_tr,
        y_cent_tr=y_cent_tr,
        c_exp_tr=c_exp_tr,
        j_tr=j_tr,
        rho_beam=0.0,
        delta_eff=1.0,
        beta2=0.50,
        n_cov_trials=60,
        adaptive_linear_t2=False,
        seed=202,
    )
    assert res_rho0["beam_shift_mode_b_l2"] == 0.0
    assert res_rho0["deterministic"]["t1xt2_rank_aware_neff"]["mode_a_vs_b_chi2_diff"] < 1e-12

    # UQReleaseBundle direct OOD eval + leakage guard
    rng_b = np.random.default_rng(88)
    n_ev, k_dim, d_obs = 600, 6, 4
    psi = rng_b.standard_normal((n_ev, k_dim))
    w0 = np.full(n_ev, 1.0 / n_ev, dtype=np.float64)
    num_vals = np.eye(d_obs, dtype=np.float64)[rng_b.integers(0, d_obs, size=n_ev)]
    clean_meta = {"world_names": ["GENIE / 3.2.0 / G18_10a_NUISANCE", "NEUT / 5.8.0 / default", "GiBUU / 2025p1 / default"]}
    bundle = UQReleaseBundle(
        psi_80=psi,
        w0=w0,
        t2_boot_alphas=rng_b.standard_normal((32, k_dim)) * 0.08,
        sigma_alpha_t1=0.08 * np.eye(k_dim),
        sigma_alpha_bank=0.002 * np.eye(k_dim),
        sigma_alpha_prior=0.15 * np.eye(k_dim),
        heldin_family_alphas=rng_b.standard_normal((3, k_dim)) * 0.18,
        delta_eff=0.6,
        metadata=clean_meta,
    )
    y_ood = np.array([0.27, 0.23, 0.26, 0.24], dtype=np.float64)
    c_exp = 0.0004 * np.eye(d_obs)
    out = evaluate_ood_against_uq_release_bundle(
        bundle, y_ood_obs=y_ood, num_values=num_vals, c_exp_obs=c_exp, pin_energy=False, n_cov_trials=100, seed=7
    )
    assert out["provenance_audit"]["passed"] is True
    assert out["frequentist"]["t1xt2"]["cov68_canon"] >= 0.60
    assert out["frequentist"]["t1xt2"]["cov90_canon"] >= 0.85

    leaked_bundle = UQReleaseBundle(
        psi_80=psi,
        w0=w0,
        t2_boot_alphas=bundle.t2_boot_alphas,
        sigma_alpha_t1=bundle.sigma_alpha_t1,
        sigma_alpha_bank=bundle.sigma_alpha_bank,
        sigma_alpha_prior=bundle.sigma_alpha_prior,
        heldin_family_alphas=bundle.heldin_family_alphas,
        delta_eff=0.6,
        metadata={"world_names": clean_meta["world_names"] + ["NuWro / 25.11.1 / default"]},
    )
    with pytest.raises(OODLeakageError, match="nuwro_25111_minerva_ch"):
        evaluate_ood_against_uq_release_bundle(
            leaked_bundle, y_ood_obs=y_ood, num_values=num_vals, c_exp_obs=c_exp, pin_energy=False
        )

    # Track 4 baseline comparison table deltas + CLI smoke
    arm_ref = summarize_track4_baseline_arm(
        arm_id="t4_v2_lora_w10_159M",
        label="Track 4 expanded_v2 LoRA (159M)",
        checkpoint_tag="step_0100000_rate_159M",
        init_mode="discrete_W10",
        track2_full_summary={"joint_fit_score": {"chi2_joint": 235.0, "ndof": 238}, "priors_multi_exp": {"n_eff_post": 4.2}},
        ood_results={"g18_10a_hf_qel_ar40": {"headline": {"t1xt2_ra_mode_b_chi2_per_ndof": 1.12}}},
    )
    arm_sa = summarize_track4_baseline_arm(
        arm_id="t4_v2_lora_zbma_stream_a",
        label="Track 4 expanded_v2 LoRA (Stream A)",
        checkpoint_tag="step_0100000_stream_a",
        init_mode="spherical_bma",
        track2_full_summary={"joint_fit_score": {"chi2_joint": 218.5, "ndof": 238}},
        ood_results={"g18_10a_hf_qel_ar40": {"headline": {"t1xt2_ra_mode_b_chi2_per_ndof": 0.98}}},
    )
    tbl = build_track4_baseline_comparison_table([arm_ref, arm_sa], reference_arm_id="t4_v2_lora_w10_159M")
    d_tbl = tbl["deltas_vs_reference"]["t4_v2_lora_zbma_stream_a"]
    assert abs(d_tbl["microboone_joint_full2609_2402"]["delta_joint_chi2"] - (-16.5)) < 1e-12
    assert abs(d_tbl["true_ood_holdouts"]["g18_10a_hf_qel_ar40"]["delta_t1xt2_ra_mode_b_chi2_per_ndof"] - (-0.14)) < 1e-12

    cli_payload = ood_main(["--synthetic", "--smoke"])
    assert cli_payload["provenance_audit"]["passed"] is True


def test_benchmarks_lazy_heavy_imports() -> None:
    """Verify importing benchmarks modules does not eagerly import h5py, awkward, or matplotlib."""
    code = (
        "import sys; "
        "import benchmarks, benchmarks.oscillation_nd_fd, benchmarks.ood_holdout_eval; "
        "heavy = [m for m in ('h5py', 'awkward', 'matplotlib') if m in sys.modules]; "
        "assert not heavy, f'Eagerly imported heavy modules: {heavy}'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
