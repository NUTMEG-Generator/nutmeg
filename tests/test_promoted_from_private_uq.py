"""Pure public unit tests for `nutmeg.uq`, `nutmeg.theory`, and `nutmeg.data` promoted from private UQ test suites."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg as sla
import torch
import torch.nn as nn

from nutmeg.adapt.screening import (
    compute_spherical_bma_barycenter,
    compute_stage1_local_bma_weights,
    infer_world_family,
    select_distinct_family_starts,
)
from nutmeg.adapt.solver import (
    C12LogSplineRateShift,
    DualNucleusDisjointP0AuditBank,
    PerNucleusRateConfig,
    compute_c12_rate_delta_and_basis,
    solve_cross_nucleus_xi_gn_step,
)
from nutmeg.adapt.theory import Stage23RuntimeTheoryHook
from nutmeg.experiments.microboone.cc0pi_np_2609 import (
    BNBFluxSpectrum,
    EventEvaluationResult,
    MicroBooNE260940237Operator,
)
from nutmeg.experiments.microboone.ccinc_2402 import (
    SIGMA_1E38_TO_1E36,
    MicroBooNE240219216Evaluator,
)
from nutmeg.experiments.microboone.gki_2310 import (
    ExperimentBlockSpec,
    MicroBooNEGKIObservableData,
    build_norm_shape_block_transform,
    build_wphys_nsbd_from_var_d,
    compute_shared_event_kish_cov,
    corr_spd_projection,
)
from nutmeg.experiments.microboone.joint import (
    MultiExperimentRateShapeTarget,
    build_nsbd_split_specs_with_flux,
    compute_joint_kish_mc_cov,
    compute_microboone_2609_2402_joint_kish_cov,
)
from nutmeg.experiments.minerva.cc0pi_stv import MINERvALESTVEvaluator
from nutmeg.experiments.t2k.cc0pi_stv import (
    ExternalObservableData,
    T2KND280STVEvaluator,
    compute_shared_event_kish_cov_from_bin_ids,
)
from nutmeg.m2.composition import RateHeadM2
from nutmeg.m2.kinematics import MultiKinematicsContext
from nutmeg.uq import UQ_FAST_ADAPT_CONTRACT
from nutmeg.uq import __all__ as uq_fast_all
from nutmeg.uq.fast_lora_zp import (
    LORA_EXCLUDE_STANDARD_V1,
    LORA_RMS_FIX_VERSION,
    inject_rms_fixed_lora,
    load_lora_checkpoint_into_models,
    lora_state_dict,
    merge_and_strip_lora,
    resolve_lora_checkpoint_spec,
    resolve_lora_exclude_substrings,
    stamp_lora_metadata,
)
from nutmeg.uq.priors import (
    ExperimentTerm1Spec,
    build_structured_prior_cov,
    compute_local_data_weighted_t1_cov,
    compute_multi_experiment_local_t1_cov,
    whiten_zmap_embeddings_by_fisher,
)
from nutmeg.uq.rate_flux import _build_equilibrated_whitener
from nutmeg.uq.t1_bounds import (
    build_exposure_invariant_nuisance_projector,
    compute_invariant_v25_t1_cov,
    compute_rank_aware_t1_shrinkage,
    run_exposure_invariant_v25_ood_gate,
)
from nutmeg.uq.tension import (
    apply_unfold_corr_floor,
    compute_dataset_tension_diagnostic,
    compute_joint_same_beamline_transfer_cov,
    evaluate_multi_experiment_bma_and_tension,
    inflate_t1_cov_for_tension,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_2609_DIR = REPO_ROOT / "data/experimental/microboone_2609_40237"
TARGETS_2609_DIR = DATA_2609_DIR / "targets"
EXT_2402_DIR = REPO_ROOT / "data/experimental/microboone_2402_19216"
T2K_DIR = REPO_ROOT / "data/experimental/t2k_nd280_cc0pi_stv_2018"
MINERVA_DIR = REPO_ROOT / "data/experimental/minerva_le_cc0pi_ch"
BNB_FLUX_TXT = DATA_2609_DIR / "bnb_numu_flux_2402_19216.txt"
FISHER_100K_NPZ = DATA_2609_DIR / "zmap_fisher_159M_step100000_ema.npz"

HAVE_REAL_DATA = (
    (TARGETS_2609_DIR / "uboone_2609_40237_rs_full.npz").exists()
    and (EXT_2402_DIR / "Ac.txt").exists()
    and T2K_DIR.exists()
    and MINERVA_DIR.exists()
)


# ===========================================================================
# Promoted from test_adapt_audit_uq_fixes.py
# ===========================================================================


def _make_synthetic_obs(
    *,
    y_data: np.ndarray,
    cov_tot: np.ndarray,
    widths: np.ndarray | None = None,
) -> ExternalObservableData:
    n_bins = int(y_data.size)
    w = np.ones(n_bins, dtype=np.float64) if widths is None else np.asarray(widths, dtype=np.float64)
    edges = np.concatenate([[0.0], np.cumsum(w)])
    c = 0.5 * (cov_tot + cov_tot.T)
    proj = corr_spd_projection(c, corr_eig_tol=1e-11)
    return ExternalObservableData(
        experiment="synth_exp",
        name="synth_obs",
        label="synth",
        unit="1e-38 cm^2 / unit / nucleon",
        edges=edges,
        widths=w,
        centers=0.5 * (edges[:-1] + edges[1:]),
        y_data_1e38=np.asarray(y_data, dtype=np.float64),
        err_tot_1e38=np.sqrt(np.diag(c)),
        err_stat_1e38=None,
        cov_tot_1e38=c,
        corr_tot=proj["corr"],
        q_proj=proj["q_proj"],
        c_proj=proj["c_proj"],
        y_proj=proj["q_proj"].T @ y_data,
        corr_eigvals=proj["corr_eigvals"],
        n_null_dropped=int(proj["n_null_dropped"]),
        min_eig_c_proj=float(proj["min_eig_c_proj"]),
        cond_c_proj=float(proj["cond_c_proj"]),
        per_nucleon_scale=1.0,
        normalization_kind="absolute",
        release_variant="synthetic",
        source_file="synthetic",
    )


def _make_synthetic_gki_obs(
    *,
    y_data: np.ndarray,
    cov_tot: np.ndarray,
) -> MicroBooNEGKIObservableData:
    n_bins = int(y_data.size)
    w = np.full(n_bins, 0.2, dtype=np.float64)
    edges = np.concatenate([[0.0], np.cumsum(w)])
    c = 0.5 * (cov_tot + cov_tot.T)
    proj = corr_spd_projection(c, corr_eig_tol=1e-11)
    return MicroBooNEGKIObservableData(
        name="DeltaPnPar",
        label="DeltaPnPar",
        unit="1e-38 cm^2 / Ar / (GeV/c)",
        is_serial_2d=False,
        edges=edges,
        widths=w,
        slice_bounds=None,
        y_data_diff_1e38=np.asarray(y_data, dtype=np.float64),
        err_tot_diff_1e38=np.sqrt(np.diag(c)),
        cov_diff_1e38=c,
        y_data_int_1e38=np.asarray(y_data, dtype=np.float64) * w,
        cov_int_1e38=(c * w[:, None]) * w[None, :],
        ac_matrix=np.eye(n_bins, dtype=np.float64),
        corr_tot=proj["corr"],
        q_proj=proj["q_proj"],
        c_proj=proj["c_proj"],
        y_proj=proj["q_proj"].T @ y_data,
        corr_eigvals=proj["corr_eigvals"],
        n_null_dropped=int(proj["n_null_dropped"]),
        min_eig_c_proj=float(proj["min_eig_c_proj"]),
        cond_c_proj=float(proj["cond_c_proj"]),
        source_file="synthetic",
    )


def test_uq_fast_adapt_contract_export() -> None:
    assert UQ_FAST_ADAPT_CONTRACT == "2026-12-08-r2fixes"
    assert "UQ_FAST_ADAPT_CONTRACT" in uq_fast_all


def test_critical1_negative_bin_floor_and_pure_shape_invariance() -> None:
    # Unfolded spectrum with negative/zero edge bins whose experimental uncertainty is O(0.05)
    y_data = np.array([-0.02, 0.5, 1.2, 0.8, 0.0, -0.01], dtype=np.float64)
    sd_exp = np.array([0.05, 0.08, 0.12, 0.10, 0.06, 0.05], dtype=np.float64)
    cov_tot = np.diag(sd_exp ** 2)

    obs_ext = _make_synthetic_obs(y_data=y_data, cov_tot=cov_tot)
    obs_gki = _make_synthetic_gki_obs(y_data=y_data, cov_tot=cov_tot)

    for obs, y_ref in ((obs_ext, y_data), (obs_gki, y_data)):
        vd4 = obs._poisson_ref_var_d(n_ref=1e4)
        vd5 = obs._poisson_ref_var_d(n_ref=1e5)
        assert np.all(np.isfinite(vd4)) and np.all(vd4 > 0.0)
        assert np.allclose(vd4, 10.0 * vd5, rtol=1e-12, atol=1e-15)

        ns = obs.norm_shape_transform()
        w_phys_pure = obs.build_wphys_nsbd_matrix(n_ref=1e4)
        w_phys_pure5 = obs.build_wphys_nsbd_matrix(n_ref=1e5)
        assert np.allclose(w_phys_pure[0, :], 0.0, atol=1e-15)
        assert np.allclose(w_phys_pure[:, 0], 0.0, atol=1e-15)
        assert np.linalg.eigvalsh(w_phys_pure[1:, 1:]).min() > 0.0
        assert np.allclose(w_phys_pure5, 10.0 * w_phys_pure, rtol=1e-10, atol=1e-12)

        # Verify marginal (d-1)x(d-1) inversion of c_phys_u[1:, 1:] (NOT Schur complement)
        j_d = ns.jacobian(ns.y_data)
        c_phys_u = (j_d * vd4[None, :]) @ j_d.T
        assert np.allclose(w_phys_pure[1:, 1:], np.linalg.inv(c_phys_u[1:, 1:]), rtol=1e-10, atol=1e-12)

        # Pure-shape projection in Q_proj additive space too: y_ref^T W_phys y_ref == 0
        w_q4 = obs.build_wphys_matrix(n_ref=1e4)
        w_q5 = obs.build_wphys_matrix(n_ref=1e5)
        assert np.allclose(w_q5, 10.0 * w_q4, rtol=1e-10, atol=1e-8)
        y_q = obs.q_proj.T @ y_ref
        assert float(y_q @ (w_q4 @ y_q)) == pytest.approx(0.0, abs=1e-10)
        assert np.linalg.eigvalsh(obs.build_wphys_matrix(n_ref=1e4, pure_shape=False)).min() > 0.0

        # Exact invariance under overall cross-section scaling y -> alpha * y (pure normalization shift)
        for alpha in (0.35, 1.0, 2.75):
            r_u = ns.transform(alpha * np.maximum(y_data, 0.05)) - ns.transform(np.maximum(y_data, 0.05))
            assert float(r_u @ (w_phys_pure @ r_u)) == pytest.approx(0.0, abs=1e-12)

        # Backward compatibility when pure_shape=False is explicitly requested
        w_phys_full = build_wphys_nsbd_from_var_d(ns, vd4, pure_shape=False)
        assert w_phys_full[0, 0] > 0.0
        assert np.linalg.eigvalsh(w_phys_full).min() > 0.0

    # d_tot == 1 edge case must not crash for pure_shape=True or pure_shape=False
    obs_1 = _make_synthetic_obs(y_data=np.array([1.2]), cov_tot=np.array([[0.04]]))
    ns_1 = obs_1.norm_shape_transform()
    assert ns_1.ndof == 1
    w1_pure = obs_1.build_wphys_nsbd_matrix(pure_shape=True)
    w1_full = obs_1.build_wphys_nsbd_matrix(pure_shape=False)
    assert w1_pure.shape == (1, 1) and float(w1_pure[0, 0]) == 0.0
    assert w1_full.shape == (1, 1) and float(w1_full[0, 0]) > 0.0
    wq_1 = obs_1.build_wphys_matrix(pure_shape=True)
    assert wq_1.shape == (1, 1) and float(wq_1[0, 0]) > 0.0


def test_high3_apply_unfold_corr_floor_and_nsbd_coordinate_alignment() -> None:
    rng = np.random.default_rng(2026)
    n = 12
    # Create ill-conditioned unfolding correlation matrix (cond ~ 2500)
    u, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs_corr = np.geomspace(1e-3, 2.5, n)
    eigs_corr *= n / float(np.sum(eigs_corr))
    corr_raw = (u * eigs_corr[None, :]) @ u.T
    sd = np.linspace(0.05, 0.25, n)
    corr_raw = corr_raw / np.outer(np.sqrt(np.diag(corr_raw)), np.sqrt(np.diag(corr_raw)))
    cov_raw = corr_raw * np.outer(sd, sd)

    # eta_unfold <= 0 returns exact copy
    assert np.array_equal(apply_unfold_corr_floor(cov_raw, eta_unfold=0.0), 0.5 * (cov_raw + cov_raw.T))

    # eta_unfold = 0.02 preserves diagonal variances and caps Corr condition number
    cov_reg = apply_unfold_corr_floor(cov_raw, eta_unfold=0.02)
    assert np.allclose(np.diag(cov_reg), np.diag(cov_raw), rtol=1e-13, atol=1e-15)
    sd_reg = np.sqrt(np.diag(cov_reg))
    corr_reg = cov_reg / np.outer(sd_reg, sd_reg)
    ev_raw = np.linalg.eigvalsh(corr_raw)
    ev_reg = np.linalg.eigvalsh(corr_reg)
    assert ev_reg.min() >= 0.02 - 1e-12
    assert (ev_reg.max() / ev_reg.min()) < 0.25 * (ev_raw.max() / ev_raw.min())

    # Threading through ExternalObservableData & MicroBooNEGKIObservableData preserves q_shape/u_data
    y_d = np.linspace(0.4, 1.5, n)
    obs = _make_synthetic_obs(y_data=y_d, cov_tot=cov_raw)
    ns_eval = obs.norm_shape_transform(eta_unfold=0.0)
    ns_fit = obs.norm_shape_transform(eta_unfold=0.02)
    ns_direct = build_norm_shape_block_transform(obs.widths, obs.y_data_1e38, cov_raw, eta_unfold=0.02)
    assert np.allclose(ns_fit.c_nsbd, ns_direct.c_nsbd)
    assert np.array_equal(ns_eval.q_shape, ns_fit.q_shape)
    assert np.array_equal(ns_eval.u_data, ns_fit.u_data)
    assert not np.allclose(ns_eval.c_nsbd, ns_fit.c_nsbd)
    spec_fit = obs.to_norm_shape_block_spec(beamline="numi", eta_unfold=0.02)
    assert np.allclose(spec_fit.c_tot, ns_fit.c_nsbd)
    assert spec_fit.metadata["eta_unfold"] == pytest.approx(0.02)
    # Original obs.cov_tot_1e38 untouched
    assert np.allclose(obs.cov_tot_1e38, 0.5 * (cov_raw + cov_raw.T))

    gki = _make_synthetic_gki_obs(y_data=y_d, cov_tot=cov_raw)
    ns_g_eval = gki.norm_shape_transform(eta_unfold=0.0)
    ns_g_fit = gki.norm_shape_transform(eta_unfold=0.02)
    assert np.array_equal(ns_g_eval.q_shape, ns_g_fit.q_shape)
    spec_g_fit = gki.to_norm_shape_block_spec(eta_unfold=0.02)
    assert spec_g_fit.metadata["eta_unfold"] == pytest.approx(0.02)












def test_h2_oracle_tension_dispersion_unbiased_and_continuous_across_gamma005() -> None:
    rng = np.random.default_rng(12345)
    m1, m2, d_th = 24, 24, 3
    c1 = 0.01 * np.eye(m1)
    c2 = 0.01 * np.eye(m2)
    jt = MultiExperimentRateShapeTarget.from_experiments(
        [
            ExperimentBlockSpec(name="exp1", beamline="b1", channel="nu14_Ar40", y_data=np.zeros(m1), c_tot=c1),
            ExperimentBlockSpec(name="exp2", beamline="b2", channel="nu14_C12", y_data=np.zeros(m2), c_tot=c2),
        ],
        flux_corr_rho=0.0,
    )
    q1, _ = np.linalg.qr(rng.standard_normal((m1, d_th)))
    q2, _ = np.linalg.qr(rng.standard_normal((m2, d_th)))
    j1 = 0.4 * q1  # H1 = 16.0 * I
    j2 = 0.4 * q2  # H2 = 16.0 * I -> H_perp = 8.0 * I -> gamma = 8/(8 + 1) = 0.889 >> 0.05
    j_joint = np.vstack([j1, j2])
    r_theta_mc = 1.0 * np.eye(d_th)

    # 1. Monte Carlo unbiasedness (~1.0x tau^2) with noisy draws + noise subtraction
    tau_sd = 1.2
    tau_var = tau_sd * tau_sd
    disp_samples = []
    for _ in range(128):
        d1 = rng.normal(0.0, tau_sd)
        d2 = rng.normal(0.0, tau_sd)
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        th1 = np.array([sgn * tau_sd + 0.25 * d1, 0.0, 0.0])
        th2 = np.array([-sgn * tau_sd + 0.25 * d2, 0.0, 0.0])
        # Exact sample cross-experiment variance sum_e (th_e - th_bar)^2 / (E - 1) = (th1 - th2)^2 / 2
        true_var_mc = 0.5 * ((th1[0] - th2[0]) ** 2)
        eps = np.concatenate([rng.normal(0.0, 0.1, size=m1), rng.normal(0.0, 0.1, size=m2)])
        r_draw = np.concatenate([j1 @ th1, j2 @ th2]) + eps
        t_res = compute_dataset_tension_diagnostic(jt, r_draw, j_joint, r_theta_mc, p_threshold=0.05)
        disp_samples.append((float(t_res.sigma_theta_tension_disp[0, 0]), true_var_mc))
    mean_est = float(np.mean([x[0] for x in disp_samples]))
    mean_true = float(np.mean([x[1] for x in disp_samples]))
    assert 0.75 * mean_true <= mean_est <= 1.25 * mean_true, (
        f"Oracle MC tension dispersion biased: est={mean_est:.3f} vs true={mean_true:.3f} (tau_var={tau_var:.3f})"
    )

    # 2. Smooth continuity across gamma = 0.05 (no threshold cliff!)
    # H_perp = 8.0 * I -> r_theta = (8.0 * (1 - gamma) / gamma) * I gives exact gamma on contrast!
    tau_c = np.array([3.5, 0.0, 0.0], dtype=np.float64)
    r_c = np.concatenate([j1 @ tau_c, j2 @ (-tau_c)])
    vals = []
    for g_val in (0.045, 0.049, 0.051, 0.055):
        lam_r = 8.0 * (1.0 - g_val) / g_val
        t_c = compute_dataset_tension_diagnostic(jt, r_c, j_joint, lam_r * np.eye(d_th), p_threshold=0.05)
        assert t_c.tension_detected is True
        vals.append(float(t_c.sigma_theta_tension_disp[0, 0]))
    assert all(v > 0.0 for v in vals)
    for a, b in zip(vals[:-1], vals[1:]):
        assert abs(b - a) / max(a, b, 1e-12) < 0.25, f"Discontinuity across gamma=0.05: {vals}"




# ===========================================================================
# Promoted from test_adaptation_uq_speedups.py
# ===========================================================================


class _FakeCompModel(nn.Module):
    """Minimal differentiable composition stand-in with real RateHeadM2."""

    def __init__(self, rate_mode: str = "s_head_residual", d_hid: int = 24, zdim: int = 8) -> None:
        super().__init__()
        self.d_hid = int(d_hid)
        self.zdim = int(zdim)
        self.z_proj = nn.Linear(zdim, d_hid)
        self.e_slope = nn.Linear(d_hid, 1)
        self.evt_proj = nn.Linear(zdim, 1)
        self.rate_head = RateHeadM2(
            d_hid,
            rate_knots=5,
            e_lo=0.11,
            e_hi=9.0,
            log_i_ref=0.0,
            rate_mode=rate_mode,
            device="cpu",
        )
        # Non-zero RateHeadM2 weights so rate_head gradients and derivatives are non-trivial.
        with torch.no_grad():
            if self.rate_head.rate_mode == "direct_log_sigma_over_e":
                nn.init.normal_(self.rate_head.fc1.weight, std=0.1)
                nn.init.normal_(self.rate_head.fc2.weight, std=0.1)
                nn.init.normal_(self.rate_head.out_proj.weight, std=0.15)
                nn.init.uniform_(self.rate_head.out_proj.bias, -0.05, 0.05)
            else:
                nn.init.normal_(self.rate_head.net[0].weight, std=0.1)
                nn.init.normal_(self.rate_head.net[2].weight, std=0.15)
                nn.init.uniform_(self.rate_head.net[2].bias, -0.05, 0.05)
        self.reactions = {"nu14_Ar40": object(), "nu12_Ar40": object(), "nu14_C12": object()}

    def prefix_h1(self, channel: str, z: torch.Tensor) -> torch.Tensor:
        z_b = z.view(1, self.zdim) if z.ndim == 1 else z
        shift = 0.07 if "C12" in channel else (-0.04 if "nu12" in channel else 0.0)
        return torch.tanh(self.z_proj(z_b.float()) + shift)

    def _log_sigma_from_h1(
        self, channel: str, h1: torch.Tensor, e_gev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ls_ref = torch.log(e_gev.double().clamp_min(1e-6)) + 0.1 * self.e_slope(h1).double()
        delta = self.rate_head.delta_log_sigma(h1, e_gev)
        return ls_ref + delta, delta

    def predict_log_sigma_tot(self, channel: str, e_gev: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self.prefix_h1(channel, z)
        ls, _ = self._log_sigma_from_h1(channel, h1, e_gev)
        return ls, torch.exp(ls)

    def fast_score_channel(
        self,
        channel: str,
        rows_d: dict[str, torch.Tensor],
        *,
        node_worlds=None,
        want_mds_cache: bool = False,
        include_s_loss: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz = int(rows_d["W"].shape[0])
        z_f = rows_d["zp_free"].view(bsz, self.zdim)
        e_ev = rows_d["initial_p4"][:, 0, 0].double()
        s_term = (0.05 * torch.log(e_ev.clamp_min(1e-6))) if include_s_loss else torch.zeros_like(e_ev)
        cnll = self.evt_proj(z_f).squeeze(-1).double() + s_term
        return cnll, {"masked_truth": torch.zeros(bsz, dtype=torch.bool)}


class _FakeKModel(nn.Module):
    def __init__(self, zdim: int = 8) -> None:
        super().__init__()
        self.k_lin = nn.Linear(zdim, 1)

    def nll(self, enc: dict[str, torch.Tensor], geo: dict[str, torch.Tensor], aux: float = 0.0):
        nll = self.k_lin(enc["zp"]).squeeze(-1).double() + 0.02 * geo["scale"].double()
        return nll, {"nll59": nll}


class _FakeHook(Stage23RuntimeTheoryHook):
    def __init__(self) -> None:
        super().__init__(
            recipe="R10_full",
            lam_scale=0.5,
            channels=("nu14_Ar40", "nu12_Ar40"),
            flux_mode="broadband",
            n_data_dof=10,
        )


@pytest.mark.parametrize("rate_mode", ["s_head_residual", "direct_log_sigma_over_e"])
def test_5pass_rate_head_jacobian_matches_per_bin_autograd(rate_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(17)
    from nutmeg.m2 import kinematics as mc_kin

    def _pack_fake(ctx_val, rows_d, zmap):
        return {"zp": rows_d["zp_free"].view(-1, int(zmap.zdim))}

    monkeypatch.setattr(mc_kin, "set_lepton_chart", lambda *a, **kw: None)
    monkeypatch.setattr(mc_kin, "pack_k_encoded", _pack_fake)

    comp = _FakeCompModel(rate_mode=rate_mode, d_hid=20, zdim=6)
    k_mod = _FakeKModel(zdim=6)
    rt = SimpleNamespace(
        c=comp,
        k=k_mod,
        ucat={},
        context=lambda ch, tbl, phys: phys,
        zmap=SimpleNamespace(zdim=6),
        device=torch.device("cpu"),
        zdim=6,
        ndial=1,
    )
    hook = _FakeHook()

    z_cur = np.linspace(-0.3, 0.4, 6, dtype=np.float64)
    z_g = torch.as_tensor(z_cur, dtype=torch.float32).clone().detach().requires_grad_(True)
    edges = np.linspace(0.15, 6.0, 118, dtype=np.float64)
    e_lo, e_hi = edges[:-1], edges[1:]

    r_info = hook._channel_flat_rate_info_torch(rt, "nu12_Ar40", z_g, e_lo_b=e_lo, e_hi_b=e_hi)
    assert r_info["h1"] is not None and r_info["e_mid_t"] is not None

    # 117-pass reference autograd
    delta_b = r_info["delta_b"]
    n_b = int(delta_b.shape[0])
    ref = np.zeros((n_b, 6), dtype=np.float64)
    for bi in range(n_b):
        gb = torch.autograd.grad(delta_b[bi], z_g, retain_graph=True)[0]
        ref[bi] = gb.detach().cpu().double().numpy()

    # 5-pass RateHeadM2 Jacobian parity
    rh = rt.c.rate_head
    di_g, th_g = rh(r_info["h1"])
    rh_raw = torch.cat([di_g.unsqueeze(-1), th_g], dim=-1).double()[0]
    d_rh_raw_dz = np.zeros((int(rh_raw.numel()), 6), dtype=np.float64)
    for j in range(int(rh_raw.numel())):
        gj = torch.autograd.grad(rh_raw[j], z_g, retain_graph=(j + 1 < int(rh_raw.numel())))[0]
        d_rh_raw_dz[j] = gj.detach().cpu().double().numpy()
    b_perp_np = rh.eval_b_perp(r_info["e_mid_t"]).detach().cpu().double().numpy()
    b_full_rh = np.concatenate([np.ones((n_b, 1), dtype=np.float64), b_perp_np], axis=1)
    fast = b_full_rh @ d_rh_raw_dz
    assert np.max(np.abs(fast - ref)) < 1e-6

    # End-to-end Stage23RuntimeTheoryHook._eval_all_channels(..., want_scores=True) parity
    e_events = np.linspace(0.25, 5.75, 16, dtype=np.float64)
    init_p4 = torch.zeros((16, 2, 4), dtype=torch.float64)
    init_p4[:, 0, 0] = torch.as_tensor(e_events, dtype=torch.float64)
    r_sub = {"W": torch.full((16,), 2.0, dtype=torch.float64), "initial_p4": init_p4}
    geo = {"row_ok": torch.ones(16, dtype=torch.bool), "scale": torch.arange(16, dtype=torch.float64)}
    hook._round_state = {
        "nu12_Ar40": {
            "source": "broadband",
            "mode": "generic_rate_head",
            "geo": [(r_sub, {}, geo)],
            "e_lo_b": e_lo,
            "e_hi_b": e_hi,
            "ok0": np.ones(16, dtype=bool),
        }
    }
    ev_out = hook._eval_all_channels(rt, z_cur, want_scores=True, d_xi=6)
    sc_fast = ev_out["scores_by_ch"]["nu12_Ar40"]

    # Reference per-event d/dz(lp_raw + ref_delta[b_ix] - log_sigma_flat)
    z_ref = torch.as_tensor(z_cur, dtype=torch.float32).clone().detach().requires_grad_(True)
    r_ref = hook._channel_flat_rate_info_torch(rt, "nu12_Ar40", z_ref, e_lo_b=e_lo, e_hi_b=e_hi)
    g_ls_ref = torch.autograd.grad(r_ref["log_sigma_flat"], z_ref)[0].detach().cpu().double().numpy()

    z_ev_r = torch.as_tensor(z_cur, dtype=torch.float32).view(1, 1, 6).expand(16, 1, 6).clone().detach().requires_grad_(True)
    rows_r = dict(r_sub, zp_free=z_ev_r)
    _, k_out_r = k_mod.nll(_pack_fake({}, rows_r, rt.zmap), geo)
    is_direct = rate_mode == "direct_log_sigma_over_e"
    cnll_r, _ = comp.fast_score_channel("nu12_Ar40", rows_r, include_s_loss=(not is_direct))
    lp_raw_r = -(k_out_r["nll59"].double() + cnll_r.double())
    e_ev_r = rows_r["initial_p4"][:, 0, 0].double()
    if is_direct:
        lp_raw_r = lp_raw_r + torch.log(e_ev_r.clamp_min(1e-12))
    g_ev_ref = torch.autograd.grad(lp_raw_r.sum(), z_ev_r)[0].squeeze(1).detach().cpu().double().numpy()
    b_ix_np = np.clip(np.searchsorted(e_hi, e_events, side="left"), 0, n_b - 1)
    sc_ref = g_ev_ref + ref[b_ix_np] - g_ls_ref[None, :]
    assert np.max(np.abs(sc_fast - sc_ref)) < 2e-6


def _indicator_from_bin_ids(bin_ids: np.ndarray, n_bins: int) -> np.ndarray:
    ids = np.asarray(bin_ids, dtype=np.int64).reshape(-1)
    out = np.zeros((len(ids), int(n_bins)), dtype=np.float64)
    valid = (ids >= 0) & (ids < int(n_bins))
    out[np.nonzero(valid)[0], ids[valid]] = 1.0
    return out


def test_kish_cov_from_bin_ids_exact_parity() -> None:
    rng = np.random.default_rng(99)
    n_ev = 4096
    m_bins = 19
    bin_ids = rng.integers(-3, m_bins + 2, size=n_ev)
    bin_ids[bin_ids >= m_bins] = -1
    ind = _indicator_from_bin_ids(bin_ids, m_bins)
    weights = rng.uniform(0.1, 3.5, size=n_ev)

    for w in (None, weights):
        r0, c0, ess0 = compute_shared_event_kish_cov(ind, weights=w)
        r1, c1, ess1 = compute_shared_event_kish_cov_from_bin_ids(bin_ids, m_bins, weights=w)
        assert np.max(np.abs(r1 - r0)) < 1e-14
        assert np.max(np.abs(c1 - c0)) < 1e-14
        assert abs(ess1 - ess0) / max(ess0, 1.0) < 1e-14

    # All-invalid (-1) check
    all_neg = np.full(128, -1, dtype=np.int64)
    r_a0, c_a0, e_a0 = compute_shared_event_kish_cov(_indicator_from_bin_ids(all_neg, m_bins))
    r_a1, c_a1, e_a1 = compute_shared_event_kish_cov_from_bin_ids(all_neg, m_bins)
    assert np.allclose(r_a1, r_a0, atol=1e-15)
    assert np.allclose(c_a1, c_a0, atol=1e-15)
    assert abs(e_a1 - e_a0) < 1e-12

    # Verify T2KND280STVEvaluator.event_inclusive_bin_indicators return_indicator=False parity
    ev = T2KND280STVEvaluator.load("data/experimental/t2k_nd280_cc0pi_stv_2018")
    pdg = np.zeros((32, 4), dtype=np.int64)
    p4 = np.zeros((32, 4, 4), dtype=np.float64)
    sm = np.zeros((32, 4), dtype=bool)
    pdg[:, 0], pdg[:, 1] = 13, 2212
    sm[:, :2] = True
    p4[:, 0] = [1.0, 0.1, 0.1, math.sqrt(max(1.0**2 - 0.105658**2 - 0.02, 0.01))]
    p4[:, 1] = [1.1, -0.05, 0.08, math.sqrt(max(1.1**2 - 0.938272**2 - 0.0089, 0.01))]

    res_full = ev.event_inclusive_bin_indicators(pdg, p4, sm, compute_kish_cov=True, return_indicator=True)
    res_fast = ev.event_inclusive_bin_indicators(pdg, p4, sm, compute_kish_cov=True, return_indicator=False)
    for oname in res_full["observables"]:
        assert "indicator" in res_full["observables"][oname]
        assert "indicator" not in res_fast["observables"][oname]
        assert np.array_equal(res_fast["observables"][oname]["bin_ids"], res_full["observables"][oname]["bin_ids"])
        assert np.allclose(res_fast["observables"][oname]["r_inc"], res_full["observables"][oname]["r_inc"], atol=1e-15)
        assert np.allclose(
            res_fast["observables"][oname]["cov_r_inc"], res_full["observables"][oname]["cov_r_inc"], atol=1e-15
        )


# ===========================================================================
# Promoted from test_phase_b_balanced_and_diag.py
# ===========================================================================




# ===========================================================================
# Promoted from test_phase_b_nsbd_and_ragged_chunks.py
# ===========================================================================


def _make_synthetic_ppp_observable() -> ExternalObservableData:
    """Create a synthetic high-correlation stiff-shape observable exhibiting severe additive PPP."""
    rng = np.random.default_rng(12345)
    n_bins = 12
    edges = np.linspace(0.0, 2.4, n_bins + 1)
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    y_data = 0.6 + 0.4 * np.exp(-centers)
    # 12% fully correlated multiplicative norm mode + ultra-tight shape errors (0.5%)
    g_norm = 0.12 * y_data
    a = rng.normal(0.0, 1.0, size=(n_bins, n_bins))
    c_shape = 0.5 * (a @ a.T) / n_bins * (0.004**2) + np.diag((0.004 * y_data) ** 2)
    cov_tot = np.outer(g_norm, g_norm) + c_shape
    cov_tot = 0.5 * (cov_tot + cov_tot.T)
    proj = corr_spd_projection(cov_tot, corr_eig_tol=1e-11)
    return ExternalObservableData(
        experiment="synthetic_ppp",
        name="toy_spec",
        label="toy",
        unit="1e-38 cm^2 / unit / nucleon",
        edges=edges,
        widths=widths,
        centers=centers,
        y_data_1e38=y_data,
        err_tot_1e38=np.sqrt(np.diag(cov_tot)),
        err_stat_1e38=None,
        cov_tot_1e38=cov_tot,
        corr_tot=proj["corr"],
        q_proj=proj["q_proj"],
        c_proj=proj["c_proj"],
        y_proj=proj["q_proj"].T @ y_data,
        corr_eigvals=proj["corr_eigvals"],
        n_null_dropped=int(proj["n_null_dropped"]),
        min_eig_c_proj=float(proj["min_eig_c_proj"]),
        cond_c_proj=float(proj["cond_c_proj"]),
        per_nucleon_scale=1.0,
        normalization_kind="absolute",
        release_variant="synthetic",
        source_file="synthetic",
    )


def test_nsbd_jacobian_vs_fd_and_ppp_immunity() -> None:
    obs = _make_synthetic_ppp_observable()
    ns = obs.norm_shape_transform()
    assert ns.ndof == obs.n_bins  # full rank C_tot -> 1 norm + (M - 1) shape == M

    rng = np.random.default_rng(99)
    y0 = obs.y_data_1e38 * (0.85 + 0.3 * rng.random(obs.n_bins))
    j_ana = ns.jacobian(y0)
    eps = 1e-7
    j_fd = np.zeros_like(j_ana)
    for k in range(obs.n_bins):
        dy = np.zeros(obs.n_bins, dtype=np.float64)
        dy[k] = eps
        j_fd[:, k] = (ns.transform(y0 + dy) - ns.transform(y0 - dy)) / (2.0 * eps)
    assert np.allclose(j_ana, j_fd, atol=1e-8, rtol=1e-7)

    # Distort shape slightly (~8% ripple) preserving shape variation as in real MC models
    y_model = obs.y_data_1e38 * (1.0 + 0.08 * np.sin(np.linspace(0.0, math.pi, obs.n_bins)))
    # Rescale to exact data integral so rate_ratio(alpha * y_model) == alpha
    y_model = y_model * (float(np.dot(obs.widths, obs.y_data_1e38)) / float(np.dot(obs.widths, y_model)))

    # Under additive covariance, optimal scaling alpha* collapses due to PPP
    alpha_add = float(
        (obs.y_proj @ np.linalg.solve(obs.c_proj, obs.q_proj.T @ y_model))
        / ((obs.q_proj.T @ y_model) @ np.linalg.solve(obs.c_proj, obs.q_proj.T @ y_model))
    )
    assert alpha_add < 0.25

    # Under NSbd, chi2_shape(alpha * y_model) is alpha-invariant, so optimal alpha* == 1.0000
    alphas = np.linspace(0.05, 2.0, 200)
    chi2_sh = [ns.score(a * y_model)["chi2_shape"] for a in alphas]
    assert np.max(np.abs(np.asarray(chi2_sh) - chi2_sh[0])) < 1e-10
    chi2_nsbd = [ns.score(a * y_model)["chi2_nsbd"] for a in alphas]
    best_idx = int(np.argmin(chi2_nsbd))
    assert abs(float(alphas[best_idx]) - 1.0) <= 0.01

    w_phys_nsbd = obs.build_wphys_nsbd_matrix()
    assert np.allclose(w_phys_nsbd[0, :], 0.0) and np.allclose(w_phys_nsbd[:, 0], 0.0)
    eig_w = np.linalg.eigvalsh(w_phys_nsbd)
    assert eig_w.min() >= -1e-12 and np.all(np.isfinite(w_phys_nsbd))
    assert np.linalg.eigvalsh(w_phys_nsbd[1:, 1:]).min() > 0.0
    w_phys_nsbd_full = obs.build_wphys_nsbd_matrix(pure_shape=False)
    assert np.linalg.eigvalsh(w_phys_nsbd_full).min() > 0.0


def test_norm_shape_jacobian_s_floor_piecewise_clip_guard() -> None:
    obs = _make_synthetic_ppp_observable()
    ns = obs.norm_shape_transform()
    # Zero / near-zero integral: piecewise clip branch zeroes norm gradient & keeps exact clamped shape Jacobian
    y_tiny = np.full(obs.n_bins, 1e-35, dtype=np.float64)
    j_tiny = ns.jacobian(y_tiny)
    j_half = ns.jacobian(0.5 * y_tiny)
    assert np.all(np.isfinite(j_tiny))
    assert np.allclose(j_tiny[0], 0.0)
    expected_shape_j = ns.q_shape.T / (1e-12 * max(float(ns.s_data), 1e-30))
    assert np.allclose(j_tiny[1:], expected_shape_j, rtol=1e-10, atol=1e-6)
    assert np.allclose(j_tiny, j_half, rtol=1e-12, atol=1e-12)


def test_build_nsbd_split_specs_with_flux_and_congruence_psd() -> None:
    import scipy.linalg as sla

    d = 8
    y1 = np.linspace(1.0, 2.0, d)
    y2 = np.linspace(0.8, 1.8, d)
    x = np.linspace(-1.0, 1.0, d)
    jf1 = np.column_stack([0.15 * y1 + 0.12 * y1 * x, 0.12 * y1 * x, 0.10 * y1 * (x**2)])
    jf2 = np.column_stack([0.15 * y2 + 0.12 * y2 * x, 0.12 * y2 * x, 0.10 * y2 * (x**2)])
    c1 = np.diag((0.02 * y1) ** 2) + jf1 @ jf1.T
    c2 = np.diag((0.02 * y2) ** 2) + jf2 @ jf2.T
    w1 = np.ones(d, dtype=np.float64)
    w2 = np.ones(d, dtype=np.float64)

    s1n, s1s, ns1, cf1 = build_nsbd_split_specs_with_flux(
        name="e1", beamline="bnb", channel="nu14_Ar40", y_data=y1, c_tot=c1, w_norm=w1, j_flux=jf1
    )
    s2n, s2s, ns2, _ = build_nsbd_split_specs_with_flux(
        name="e2", beamline="bnb", channel="nu14_Ar40", y_data=y2, c_tot=c2, w_norm=w2, j_flux=jf2
    )
    assert cf1.shape == (ns1.ndof, ns1.ndof)
    jt_ns = MultiExperimentRateShapeTarget.from_experiments(
        [s1n, s1s, s2n, s2s], flux_corr_rho=0.0, beamline_rho={"bnb__norm": 1.0, "bnb__shape": 1.0}
    )
    # Exact 0 cross-covariance between norm & shape blocks -> PPP elimination (alpha* == 1)
    sl1n = jt_ns.experiment_slices["e1__norm"]
    sl2s = jt_ns.experiment_slices["e2__shape"]
    assert np.max(np.abs(jt_ns.c_joint[sl1n, sl2s])) == 0.0
    alphas = np.linspace(0.4, 1.6, 121)
    c2s = []
    for a in alphas:
        u1, u2 = ns1.transform(a * y1), ns2.transform(a * y2)
        c2s.append(
            jt_ns.score_predictions({"e1__norm": u1[:1], "e1__shape": u1[1:], "e2__norm": u2[:1], "e2__shape": u2[1:]})["chi2_joint"]
        )
    assert abs(float(alphas[int(np.argmin(c2s))]) - 1.0) <= 1e-6

    # Congruence full sandwich covariance is strictly PD (regression vs naive block-patching)
    e_add1 = ExperimentBlockSpec(name="e1", beamline="bnb", channel="nu14_Ar40", y_data=y1, c_tot=c1, j_flux=jf1)
    e_add2 = ExperimentBlockSpec(name="e2", beamline="bnb", channel="nu14_Ar40", y_data=y2, c_tot=c2, j_flux=jf2)
    mb_add = MultiExperimentRateShapeTarget.from_experiments([e_add1, e_add2], flux_corr_rho=1.0)
    j_blk = sla.block_diag(ns1.jacobian(y1), ns2.jacobian(y2))
    c_full = 0.5 * ((j_blk @ mb_add.c_joint @ j_blk.T) + (j_blk @ mb_add.c_joint @ j_blk.T).T)
    assert np.linalg.eigvalsh(c_full).min() > 0.0




def test_per_nucleus_rate_config_kp_and_gn_step() -> None:
    cfg = PerNucleusRateConfig(z_dim=4, k_ar40=2, k_c12=3, k_p=2, rate_shift_mode="per_nucleus_spline")
    assert cfg.d_xi == 11 and cfg.slice_p == slice(9, 11)
    xi = cfg.pack_xi(np.ones(4), np.full(2, 2.0), np.full(3, 3.0), np.full(2, 4.0))
    z, ta, tc, tp = cfg.unpack_xi_full(xi)
    assert np.allclose(z, 1.0) and np.allclose(ta, 2.0) and np.allclose(tc, 3.0) and np.allclose(tp, 4.0)
    v_p = cfg.embed_p_vec(np.ones(4), np.array([5.0, -5.0]))
    assert np.all(v_p[cfg.slice_ar40] == 0.0) and np.all(v_p[cfg.slice_c12] == 0.0) and np.allclose(v_p[cfg.slice_p], [5.0, -5.0])

    rng = np.random.default_rng(701)
    spec = ExperimentBlockSpec(name="blk", beamline="t2k", channel="nu14_CH", y_data=np.ones(6), c_tot=0.05 * np.eye(6))
    jt = MultiExperimentRateShapeTarget.from_experiments([spec], flux_corr_rho=0.0)
    j_mat = rng.normal(0.0, 0.2, size=(6, cfg.d_xi))
    r_vec = rng.normal(0.0, 0.3, size=(6,))
    gn = solve_cross_nucleus_xi_gn_step(
        joint_target=jt,
        resid_joint=r_vec,
        j_joint_xi=j_mat,
        rate_cfg=cfg,
        fisher_ar40_xi=np.eye(cfg.d_xi),
        g_kl_ar40_xi=np.zeros(cfg.d_xi),
        fisher_c12_xi=np.eye(cfg.d_xi),
        g_kl_c12_xi=np.zeros(cfg.d_xi),
        xi_cur=np.zeros(cfg.d_xi),
        lam_kl_ar40=5.0,
        lam_kl_c12=5.0,
        p_rate_prior_grad=np.array([0.5, -0.5]),
        p_rate_prior_prec=np.diag([16.0, 16.0]),
        max_fisher_step=2.0,
    )
    assert gn["dtheta_rate_p"].shape == (2,) and float(np.linalg.norm(gn["dtheta_rate_p"])) > 0.0


def test_bma_schur_profiling_matches_manual_block_schur() -> None:
    from nutmeg.uq.priors import (
        ExperimentTerm1Spec,
        build_structured_prior_cov,
        compute_multi_experiment_local_t1_cov,
    )

    rng = np.random.default_rng(88)
    n_y0, n_y1, n_z, n_nuis, n_w = 5, 5, 3, 4, 8
    n_y = n_y0 + n_y1
    d_tot = n_z + n_nuis
    spec0 = ExperimentBlockSpec(
        name="b0", beamline="bnb", channel="nu14_Ar40", y_data=np.zeros(n_y0), c_tot=0.04 * np.eye(n_y0), w_phys=np.eye(n_y0)
    )
    spec1 = ExperimentBlockSpec(
        name="b1", beamline="t2k", channel="nu14_C12", y_data=np.zeros(n_y1), c_tot=0.05 * np.eye(n_y1), w_phys=np.eye(n_y1)
    )
    jt = MultiExperimentRateShapeTarget.from_experiments([spec0, spec1], flux_corr_rho=0.0)
    jj = rng.normal(0.0, 0.8, size=(n_y, d_tot))
    rt = 2.5 * np.eye(d_tot)
    z_w = rng.normal(0.0, 0.35, size=(n_w, n_z))
    y_w = rng.normal(0.0, 0.25, size=(n_w, n_y))
    r_joint = rng.normal(0.0, 0.15, size=(n_y,))
    prior_res = build_structured_prior_cov(z_w, n_z=n_z)
    res = evaluate_multi_experiment_bma_and_tension(
        joint_target=jt,
        alphas_heldin=z_w,
        prior_res=prior_res,
        r_joint=r_joint,
        j_joint=jj,
        f_heldin_delta_joint=y_w,
        r_theta=rt,
    )
    w_jj = jt.woodbury.apply_w_wood(jj)
    h_full = 0.5 * ((jj.T @ w_jj + rt) + (jj.T @ w_jj + rt).T)
    expected_i_kj = np.linalg.solve(h_full, rt)[:n_z, :n_z]
    res_unprof = evaluate_multi_experiment_bma_and_tension(
        joint_target=jt,
        alphas_heldin=z_w,
        prior_res=prior_res,
        r_joint=r_joint,
        j_joint=jj,
        f_heldin_delta_joint=y_w,
        r_theta=rt,
        j_joint_z=jj[:, :n_z],
        r_theta_z=rt[:n_z, :n_z],
    )
    assert np.max(np.abs(res["multi_bma"].posterior.sigma_alpha_t1 - res_unprof["multi_bma"].posterior.sigma_alpha_t1)) > 1e-6

    exp_specs = [
        ExperimentTerm1Spec(
            name=e.name,
            j_vis=jj[jt.experiment_slices[e.name], :n_z],
            delta_f_obs=r_joint[jt.experiment_slices[e.name]],
            m_wood=jt.w_exp_by_exp[e.name],
            w_phys=jt.w_phys_by_exp[e.name],
            f_heldin_delta=y_w[:, jt.experiment_slices[e.name]],
            weight=1.0,
            dof=float(e.ndof),
        )
        for e in jt.experiments
    ]
    ref_bma = compute_multi_experiment_local_t1_cov(
        z_w,
        prior_res,
        exp_specs,
        mode="exact_chi2_k200",
        i_minus_kj=expected_i_kj,
        joint_m_wood=jt.w_joint,
        min_ess=2.0,
        veto_delta_q=6.0,
        use_kernel_ess=True,
    )
    assert np.allclose(res["multi_bma"].posterior.sigma_alpha_t1, ref_bma.posterior.sigma_alpha_t1, atol=1e-12)
    assert np.allclose(res["multi_bma"].posterior.posterior_weights, ref_bma.posterior.posterior_weights, atol=1e-12)


def test_r10_partner_rate_spline_invariance_and_gn_fd_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Minimal mock C and runtime exercising Stage23RuntimeTheoryHook R10 partner channel propagation
    class _RateHeadMock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rate_mode = "s_head_residual"
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def delta_log_sigma(self, h1, e_ev):
            # Identical lepton-flavor / charge-symmetry symmetric baseline
            return torch.zeros((h1.shape[0], e_ev.shape[1]), dtype=torch.float64, device=h1.device)

    class _CMock:
        def __init__(self, reactions):
            self.reactions = reactions
            self.rate_head = _RateHeadMock()

        def prefix_h1(self, ch, z_t):
            return z_t.view(1, -1).double()

        def predict_log_sigma_tot(self, ch, e_t, z_t):
            # LFU and CSym exact symmetric log(sigma) = 0.05 * z[0] + 0.1 * log(E)
            ls = 0.05 * z_t[:, :1].double() + 0.1 * torch.log(e_t.double().clamp_min(0.1))
            return ls, torch.exp(ls)

        def fast_score_channel(self, ch, rows_d, node_worlds=None, want_mds_cache=False, include_s_loss=True):
            b = int(rows_d["W"].shape[0])
            zp = rows_d["zp_free"].squeeze(1).double()
            e_ev = rows_d["initial_p4"][:, 0, 0].double()
            cnll = 0.02 * (zp[:, 0] ** 2) + 0.01 * zp[:, 1] * torch.log(e_ev.clamp_min(0.1))
            masked = torch.zeros(b, dtype=torch.bool)
            return cnll, {"masked_truth": masked}

    class _KMock(torch.nn.Module):
        def forward(self):
            return None

        def nll(self, enc, geo_d, aux=0.0):
            b = int(geo_d["row_ok"].shape[0])
            return torch.tensor(0.0), {"nll59": torch.zeros(b, dtype=torch.float64)}

    class _RateModelMock:
        def __init__(self, k_ar: int = 3):
            self.n_knots = k_ar
            self.knot_centers_log_e = np.linspace(math.log(0.2), math.log(9.0), k_ar)

        def eval_offset_and_grads(self, z_wh, th):
            # Evaluate on fake BNB energy grid [0.5..4.5]
            return {"d_delta_dz_white": np.zeros((20, len(z_wh))), "d_delta_dtheta_rate": np.ones((20, self.n_knots))}

    class _RTMock:
        def __init__(self):
            self.device = torch.device("cpu")
            self.zdim = 4
            self.ndial = 1
            self.zmap = {}
            self.ucat = {}
            self.bnb_e_lo = np.linspace(0.2, 4.0, 20)
            self.bnb_e_hi = np.linspace(0.4, 4.2, 20)
            self.bnb_e_mid = 0.5 * (self.bnb_e_lo + self.bnb_e_hi)
            self.rate_model = _RateModelMock(k_ar=2)
            self.w_wh = np.eye(4)
            self.z_mean_wh = np.zeros(4)
            self.c = _CMock({"nu14_Ar40": None, "nu12_Ar40": None, "nu14_C12": None, "nu-14_C12": None})
            self.k = _KMock()

        def context(self, ch, tbl, phys_d):
            return None

        def bnb_energy_log_probs_and_sigma(self, z_t, theta_rate=None):
            b_sz = len(self.bnb_e_mid)
            th = np.zeros(2) if theta_rate is None else np.asarray(theta_rate, dtype=np.float64)
            delta = torch.ones((b_sz, 2), dtype=torch.float64) @ torch.as_tensor(th, dtype=torch.float64)
            ls = 0.05 * z_t.view(-1)[0].double() + 0.1 * torch.log(torch.tensor(self.bnb_e_mid)) + delta
            log_sig_02_90 = torch.logsumexp(ls, dim=0) - math.log(b_sz)
            return {
                "log_sigma_b_1e38": ls,
                "delta_log_sigma_b": delta,
                "log_sigma_bnb_02_90": log_sig_02_90,
            }

        def c12_energy_log_probs_and_sigma(
            self, flux, z_t, *, rate_shift_mode, c12_spline=None, theta_rate_c12=None, theta_rate_ar40=None
        ):
            e_t = torch.tensor(flux.e_mid, dtype=torch.float64)
            ls = 0.05 * z_t.view(-1)[0].double() + 0.1 * torch.log(e_t)
            if rate_shift_mode == "per_nucleus_spline" and c12_spline is not None:
                b = c12_spline.eval_basis(flux.e_mid)
                th_t = torch.zeros(c12_spline.n_knots, dtype=torch.float64) if theta_rate_c12 is None else torch.as_tensor(theta_rate_c12, dtype=torch.float64)
                dt = torch.as_tensor(b, dtype=torch.float64) @ th_t
                bc12, bar = b, None
            elif rate_shift_mode == "carried_ar40_spline":
                b = np.column_stack([np.ones_like(flux.e_mid), np.sin(np.linspace(-1.0, 1.0, flux.e_mid.size))])
                th_t = torch.zeros(2, dtype=torch.float64) if theta_rate_ar40 is None else torch.as_tensor(theta_rate_ar40, dtype=torch.float64)
                dt = torch.as_tensor(b, dtype=torch.float64) @ th_t
                bc12, bar = None, b
            else:
                dt = torch.zeros_like(ls)
                bc12, bar = None, None
            ls_eff = ls + dt
            w_log = torch.tensor(np.log(flux.de / np.sum(flux.de)), dtype=torch.float64)
            log_tot = torch.logsumexp(ls_eff + w_log, dim=0)
            return {
                "log_sigma_b_1e38": ls_eff,
                "delta_total_b": dt,
                "log_sigma_tot": log_tot,
                "sigma_tot_1e38": torch.exp(log_tot),
                "basis_c12": bc12,
                "basis_carried_ar40": bar,
            }

    import nutmeg.uq.rate_flux as ext_mod

    # Patch interpolate_ar40_spline_delta_to_grid locally on ext_mod? Use real knot_centers or direct B=[1, logE]
    class _FakeRateModel:
        def __init__(self):
            self.n_knots = 2
            self.n_knots_grid = 2
            self.e_grid = np.linspace(0.2, 9.0, 20)
            self.basis_grid = np.column_stack([np.ones(20), np.sin(np.linspace(-1.0, 1.0, 20))])

        def eval_offset_and_grads(self, z_wh, th):
            d = self.basis_grid @ np.asarray(th, dtype=np.float64)
            return {
                "delta_b": d,
                "d_delta_dz_white": np.zeros((20, len(z_wh))),
                "d_delta_dtheta_rate": self.basis_grid,
            }

    orig_interp = ext_mod.interpolate_ar40_spline_delta_to_grid

    def _mock_interp(rm, th, e_grid):
        b = np.column_stack([np.ones(len(e_grid)), np.sin(np.linspace(-1.0, 1.0, len(e_grid)))])
        return b @ np.asarray(th, dtype=np.float64), b

    ext_mod.interpolate_ar40_spline_delta_to_grid = _mock_interp
    import types

    monkeypatch.setitem(sys.modules, "en50", types.SimpleNamespace(_LEP={}))
    monkeypatch.setattr("nutmeg.m2.kinematics.pack_k_encoded", lambda ctx, rows, zmap: None)
    try:
        rt = _RTMock()
        rt.ucat = {"stock_size": 2, "pdg": torch.tensor([13, 11])}
        rt.rate_model = _FakeRateModel()
        edges_b = np.linspace(0.2, 9.0, 21)
        e_lo_b = edges_b[:-1]
        e_hi_b = edges_b[1:]
        rt.bnb_e_lo = e_lo_b
        rt.bnb_e_hi = e_hi_b
        rt.bnb_e_mid = 0.5 * (e_lo_b + e_hi_b)
        def _mock_bnb(z_t, theta_rate=None):
            th_t = torch.zeros(2, dtype=torch.float64) if theta_rate is None else torch.as_tensor(theta_rate, dtype=torch.float64)
            delta = torch.as_tensor(rt.rate_model.basis_grid, dtype=torch.float64) @ th_t
            ls = 0.05 * z_t.view(-1)[0].double() + 0.1 * torch.log(torch.tensor(rt.bnb_e_mid, dtype=torch.float64)) + delta
            return {
                "log_sigma_b_1e38": ls,
                "delta_log_sigma_b": delta,
                "log_sigma_bnb_02_90": torch.logsumexp(ls, dim=0) - math.log(len(rt.bnb_e_mid)),
            }

        rt.bnb_energy_log_probs_and_sigma = _mock_bnb
        hook = Stage23RuntimeTheoryHook(
            recipe="R10_full",
            channels=("nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu-14_C12"),
            lam_scale=1.0,
            n_data_dof=40,
            min_cell_events=4,
        )
        c12_sp = C12LogSplineRateShift(e_lo_gev=0.2, e_hi_gev=9.0, n_knots=3)
        z_t = torch.zeros(4)
        ta = np.array([0.23, -0.11])
        tc = np.array([0.19, -0.07, 0.04])

        # Under per_nucleus_spline, partner channels inherit exact matching rate-spline shifts
        i_ar = hook._channel_flat_rate_info_torch(
            rt, "nu14_Ar40", z_t, e_lo_b=e_lo_b, e_hi_b=e_hi_b, theta_rate_ar40=ta, theta_rate_c12=tc, c12_spline=c12_sp, rate_shift_mode="per_nucleus_spline"
        )
        i_nu12 = hook._channel_flat_rate_info_torch(
            rt, "nu12_Ar40", z_t, e_lo_b=e_lo_b, e_hi_b=e_hi_b, theta_rate_ar40=ta, theta_rate_c12=tc, c12_spline=c12_sp, rate_shift_mode="per_nucleus_spline"
        )
        assert abs(float(i_ar["log_sigma_flat"].item() - i_nu12["log_sigma_flat"].item())) < 1e-10

        i_c12 = hook._channel_flat_rate_info_torch(
            rt, "nu14_C12", z_t, e_lo_b=e_lo_b, e_hi_b=e_hi_b, theta_rate_ar40=ta, theta_rate_c12=tc, c12_spline=c12_sp, rate_shift_mode="per_nucleus_spline"
        )
        i_ac12 = hook._channel_flat_rate_info_torch(
            rt, "nu-14_C12", z_t, e_lo_b=e_lo_b, e_hi_b=e_hi_b, theta_rate_ar40=ta, theta_rate_c12=tc, c12_spline=c12_sp, rate_shift_mode="per_nucleus_spline"
        )
        assert abs(float(i_c12["log_sigma_flat"].item() - i_ac12["log_sigma_flat"].item())) < 1e-10

        # Under carried_ar40_spline, nu-14_C12 inherits theta_rate_ar40 too!
        i_c12_car = hook._channel_flat_rate_info_torch(
            rt, "nu14_C12", z_t, e_lo_b=e_lo_b, e_hi_b=e_hi_b, theta_rate_ar40=ta, theta_rate_c12=None, c12_spline=None, rate_shift_mode="carried_ar40_spline"
        )
        i_ac12_car = hook._channel_flat_rate_info_torch(
            rt, "nu-14_C12", z_t, e_lo_b=e_lo_b, e_hi_b=e_hi_b, theta_rate_ar40=ta, theta_rate_c12=None, c12_spline=None, rate_shift_mode="carried_ar40_spline"
        )
        assert abs(float(i_c12_car["log_sigma_flat"].item() - i_ac12_car["log_sigma_flat"].item())) < 1e-10

        # Check exact FD gradient parity of Stage23RuntimeTheoryHook.eval_xi_gn_terms vs eval_penalty_only
        from nutmeg.adapt.theory import FluxSpec

        rng_m = np.random.default_rng(77)
        n_ev_m = 48
        e_ev_m = torch.tensor(rng_m.uniform(0.3, 8.8, size=n_ev_m), dtype=torch.float64)
        p4_init = torch.zeros((n_ev_m, 1, 4), dtype=torch.float64)
        p4_init[:, 0, 0] = e_ev_m
        r_sub_m = {"W": torch.full((n_ev_m,), 2.0, dtype=torch.float64), "initial_p4": p4_init}
        geo_m = [(r_sub_m, {}, {"row_ok": torch.ones(n_ev_m, dtype=torch.bool)})]
        flx_m = FluxSpec.flat(0.2, 9.0, name="flat_mock")
        kin_m = {
            "e_nu": e_ev_m.numpy(),
            "q_mag": rng_m.uniform(0.3, 1.4, size=n_ev_m),
            "omega": rng_m.uniform(0.15, 0.9, size=n_ev_m),
            "phi_q": rng_m.uniform(-math.pi, math.pi, size=n_ev_m),
            "has_cc": np.ones(n_ev_m, dtype=bool),
            "n_pi": np.zeros(n_ev_m, dtype=np.int64),
            "n_p": np.ones(n_ev_m, dtype=np.int64),
        }
        for ch_m in ("nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu-14_C12"):
            lp0_m = np.zeros(n_ev_m, dtype=np.float64)
            ok0_m = np.ones(n_ev_m, dtype=bool)
            hook.adapter.register_outer_pool(ch_m, kin_m, flx_m, lp0_m, ok0_m, 1.0, min_cell_events=4)
            hook._round_state[ch_m] = {
                "source": "broadband",
                "mode": "mock",
                "geo": geo_m,
                "flux": flx_m,
                "e_lo_b": e_lo_b,
                "e_hi_b": e_hi_b,
                "logq": lp0_m,
                "ok0": ok0_m,
                "sigma_tot_anchor": 1.0,
            }
        cfg_r = PerNucleusRateConfig(z_dim=4, k_ar40=2, k_c12=3, rate_shift_mode="per_nucleus_spline")
        z_0 = np.array([0.05, -0.04, 0.02, -0.01], dtype=np.float64)
        ta_0 = np.array([0.12, -0.08], dtype=np.float64)
        tc_0 = np.array([-0.15, 0.06, -0.03], dtype=np.float64)
        xi_0 = cfg_r.pack_xi(z_0, ta_0, tc_0)
        gn_m = hook.eval_xi_gn_terms(
            rt, z_0, theta_rate_ar40=ta_0, theta_rate_c12=tc_0, c12_spline=c12_sp, rate_shift_mode="per_nucleus_spline", rate_cfg=cfg_r, d_xi=cfg_r.d_xi
        )
        g_fd_m = np.zeros(cfg_r.d_xi, dtype=np.float64)
        eps_m = 1e-6
        for k_i in range(cfg_r.d_xi):
            xp = xi_0.copy()
            xp[k_i] += eps_m
            xm = xi_0.copy()
            xm[k_i] -= eps_m
            zp, tap, tcp = cfg_r.unpack_xi(xp)
            zm, tam, tcm = cfg_r.unpack_xi(xm)
            pp = float(hook.eval_penalty_only(rt, zp, theta_rate_ar40=tap, theta_rate_c12=tcp, c12_spline=c12_sp, rate_shift_mode="per_nucleus_spline", rate_cfg=cfg_r)["penalty_total"])
            pm = float(hook.eval_penalty_only(rt, zm, theta_rate_ar40=tam, theta_rate_c12=tcm, c12_spline=c12_sp, rate_shift_mode="per_nucleus_spline", rate_cfg=cfg_r)["penalty_total"])
            g_fd_m[k_i] = (pp - pm) / (2.0 * eps_m)
        assert np.allclose(gn_m["g_th_xi"], g_fd_m, atol=1e-6, rtol=1e-5)
    finally:
        ext_mod.interpolate_ar40_spline_delta_to_grid = orig_interp


# ===========================================================================
# Promoted from test_phase_b_pipeline.py
# ===========================================================================


def test_phase_b_lora_save_and_merge_contract() -> None:
    import torch.nn as nn

    from nutmeg.uq.fast_lora_zp import (
        inject_rms_fixed_lora,
        lora_state_dict,
        merge_and_strip_lora,
        resolve_lora_exclude_substrings,
        stamp_lora_metadata,
    )

    mod = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 32))
    excl = resolve_lora_exclude_substrings("expanded_v2", exclude_rate_head=True)
    params, hooks, _ = inject_rms_fixed_lora(mod, rank=2, alpha=4.0, exclude_substrings=excl)
    assert len(params) > 0
    sd = lora_state_dict(mod)
    assert len(sd) > 0 and all(".lora_ad." in k for k in sd)
    meta = stamp_lora_metadata({"tag": "pb_test"}, rms_fix=True, lora_profile="expanded_v2")
    assert meta["lora_rms_fix_enabled"] is True and meta["lora_profile"] == "expanded_v2"
    merge_and_strip_lora(mod, hooks)
    assert not any(".lora_ad." in k for k in mod.state_dict())


# ===========================================================================
# Promoted from test_track2_joint_rate_shape.py
# ===========================================================================


def _make_synthetic_two_exp_target(
    seed: int = 20261203,
    *,
    m1: int = 24,
    m2: int = 20,
    n_flux: int = 4,
    n_det1: int = 5,
    n_det2: int = 6,
    scale1: float = 1.0,
    scale2: float = 0.01,
    flux_corr_rho: float = 1.0,
    overamp_exp2_flux: float = 1.0,
    include_third_beamline: bool = False,
    m3: int = 16,
    n_flux3: int = 3,
):
    """Build synthetic multi-scale, multi-beamline MultiExperimentRateShapeTarget with exact truth."""
    rng = np.random.default_rng(seed)

    # Experiment 1 (explicit flux + explicit det + diag stat, scale1 ~ 1e-38)
    j_f1 = scale1 * 0.14 * rng.standard_normal((m1, n_flux))
    j_d1 = scale1 * 0.10 * rng.standard_normal((m1, n_det1))
    d_stat1 = (scale1 * rng.uniform(0.06, 0.14, size=m1)) ** 2
    c_base1 = np.diag(d_stat1)
    c_det1 = j_d1 @ j_d1.T
    c_flux1 = j_f1 @ j_f1.T
    c_tot1 = c_base1 + c_det1 + c_flux1
    y_data1 = scale1 * rng.uniform(0.8, 2.2, size=m1)

    # Experiment 2 (opaque single cov matrix, scale2 ~ 1e-36 = 0.01 * scale1)
    # Optionally inflate raw j_f2 amplitude to exercise whitened spectral capping!
    j_f2_true = scale2 * 0.12 * rng.standard_normal((m2, n_flux))
    j_d2 = scale2 * 0.11 * rng.standard_normal((m2, n_det2))
    d_stat2 = (scale2 * rng.uniform(0.05, 0.12, size=m2)) ** 2
    c_tot2 = np.diag(d_stat2) + j_d2 @ j_d2.T + j_f2_true @ j_f2_true.T
    j_f2_raw = float(overamp_exp2_flux) * j_f2_true
    y_data2 = scale2 * rng.uniform(0.8, 2.2, size=m2)

    specs = [
        ExperimentBlockSpec(
            name="ub_2609",
            beamline="bnb",
            y_data=y_data1,
            c_tot=c_tot1,
            j_flux=j_f1,
            c_stat=c_base1,
            c_flux_pot=c_flux1,
            c_det_other=c_det1,
            j_det=j_d1,
            unit_scale_to_1e38=1.0,
        ),
        ExperimentBlockSpec(
            name="ub_2402",
            beamline="bnb",
            y_data=y_data2,
            c_tot=c_tot2,
            j_flux=j_f2_raw,
            unit_scale_to_1e38=1.0 / SIGMA_1E38_TO_1E36,
        ),
    ]

    if include_third_beamline:
        j_f3 = 0.5 * 0.13 * rng.standard_normal((m3, n_flux3))
        j_d3 = 0.5 * 0.09 * rng.standard_normal((m3, 4))
        d_stat3 = (0.5 * rng.uniform(0.06, 0.13, size=m3)) ** 2
        c_base3 = np.diag(d_stat3)
        c_det3 = j_d3 @ j_d3.T
        c_flux3 = j_f3 @ j_f3.T
        c_tot3 = c_base3 + c_det3 + c_flux3
        y_data3 = 0.5 * rng.uniform(0.8, 2.0, size=m3)
        specs.append(
            ExperimentBlockSpec(
                name="t2k_c12",
                beamline="jparc",
                y_data=y_data3,
                c_tot=c_tot3,
                j_flux=j_f3,
                channel="nu14_C12",
                c_stat=c_base3,
                c_flux_pot=c_flux3,
                c_det_other=c_det3,
                j_det=j_d3,
                unit_scale_to_1e38=1.0,
            )
        )

    jt = MultiExperimentRateShapeTarget.from_experiments(specs, flux_corr_rho=flux_corr_rho)
    return jt, specs


@pytest.mark.parametrize("rho", [1.0, 0.5, 0.0])
def test_1a_synthetic_joint_woodbury_dense_closure_and_zero_double_counting(rho: float) -> None:
    """Verify exact < 1e-12 dense-vs-Woodbury closure across 1e-38 & 1e-36 scales + zero double-counting."""
    jt, specs = _make_synthetic_two_exp_target(
        seed=101,
        scale1=1.0,
        scale2=SIGMA_1E38_TO_1E36,
        flux_corr_rho=rho,
        overamp_exp2_flux=1.8,  # triggers whitened capping on opaque exp2
        include_third_beamline=True,
    )
    rng = np.random.default_rng(102)
    d_th = 8

    # Check exact diagonal preservation (ZERO flux double-counting!)
    audit = jt.joint_psd_audit
    assert audit["diag_block_max_rel_err"] < 1e-14
    assert audit["offdiag_block_max_rel_err"] < 1e-14
    assert audit["min_eig_c_joint_whitened"] > 0.05
    assert jt.per_exp_audits["ub_2402"].cap_applied is True
    assert jt.per_exp_audits["ub_2402"].capped_max_gen_eig <= 0.85 + 1e-9

    # Check cross-beamline block is EXACT 0.0, and rho=0 gives zero BNB cross-block
    sl1 = jt.experiment_slices["ub_2609"]
    sl2 = jt.experiment_slices["ub_2402"]
    sl3 = jt.experiment_slices["t2k_c12"]
    assert np.all(jt.c_joint[sl1, sl3] == 0.0)
    assert np.all(jt.c_joint[sl2, sl3] == 0.0)
    if rho == 0.0:
        assert np.all(jt.c_joint[sl1, sl2] == 0.0)
    else:
        assert np.linalg.norm(jt.c_joint[sl1, sl2]) > 0.0

    # Verify < 1e-12 dense-vs-Woodbury closure on chi2, theta_hat, nu_flux, nu_det, cov_theta, cov_nu
    cl = jt.woodbury.verify_dense_closure(rng_seed=102, d_theta=d_th)
    assert cl["chi2_wood_vs_dense_rel_err"] < 1e-12
    assert cl["chi2_wood_vs_direct_rel_err"] < 1e-12
    assert cl["theta_rel_err"] < 1e-12
    assert cl["nu_flux_rel_err"] < 1e-12
    assert cl["nu_det_rel_err"] < 1e-12
    assert cl["cov_theta_rel_err"] < 1e-12
    assert cl["cov_nu_rel_err"] < 1e-12

    # At rho=0.0, chi2_joint MUST equal exact sum of standalone per-experiment chi2s
    r_test = np.concatenate([
        rng.standard_normal(specs[0].ndof) * 0.2,
        rng.standard_normal(specs[1].ndof) * 0.002,
        rng.standard_normal(specs[2].ndof) * 0.1,
    ])
    sc = jt.score_predictions(jt.y_data - r_test)
    if rho == 0.0:
        assert abs(sc["chi2_joint"] - sc["chi2_sum_indep"]) / max(sc["chi2_joint"], 1.0) < 1e-12


def test_1c_rho_05_same_beamline_transfer_no_double_scaling() -> None:
    """Verify compute_joint_same_beamline_transfer_cov at rho=0.5 has exact rho cross-cov & (1-rho) private var (NO rho^(3/2))."""
    rng = np.random.default_rng(1303)
    m1, m2, m_ho, n_flux = 16, 14, 10, 3

    # Build uncapped BNB joint target at rho=0.5 (plus an independent 3rd beamline to verify slicing!)
    j_f1 = 0.08 * rng.standard_normal((m1, n_flux))
    j_d1 = 0.06 * rng.standard_normal((m1, 3))
    c_s1 = np.diag(np.full(m1, 0.09**2))
    c_t1 = c_s1 + j_d1 @ j_d1.T + j_f1 @ j_f1.T

    j_f2 = 0.01 * 0.08 * rng.standard_normal((m2, n_flux))
    j_d2 = 0.01 * 0.06 * rng.standard_normal((m2, 3))
    c_s2 = np.diag(np.full(m2, (0.01 * 0.09) ** 2))
    c_t2 = c_s2 + j_d2 @ j_d2.T + j_f2 @ j_f2.T

    j_f3 = 0.08 * rng.standard_normal((8, 2))
    c_s3 = np.diag(np.full(8, 0.09**2))
    c_t3 = c_s3 + j_f3 @ j_f3.T

    specs = [
        ExperimentBlockSpec("ub_2609", "bnb", np.zeros(m1), c_t1, j_f1, c_stat=c_s1, c_flux_pot=j_f1 @ j_f1.T, c_det_other=j_d1 @ j_d1.T, j_det=j_d1),
        ExperimentBlockSpec("ub_2402", "bnb", np.zeros(m2), c_t2, j_f2, c_stat=c_s2, c_flux_pot=j_f2 @ j_f2.T, c_det_other=j_d2 @ j_d2.T, j_det=j_d2),
        ExperimentBlockSpec("t2k_c12", "jparc", np.zeros(8), c_t3, j_f3, channel="nu14_C12", c_stat=c_s3, c_flux_pot=j_f3 @ j_f3.T),
    ]
    rho_test = 0.5
    jt = MultiExperimentRateShapeTarget.from_experiments(specs, flux_corr_rho=rho_test, max_flux_eig_frac=0.98)
    assert jt.per_exp_audits["ub_2609"].cap_applied is False
    assert jt.per_exp_audits["ub_2402"].cap_applied is False

    # Holdout on same BNB beamline (uncapped)
    j_f_ho = 0.08 * rng.standard_normal((m_ho, n_flux))
    c_ho = np.diag(np.full(m_ho, 0.09**2)) + j_f_ho @ j_f_ho.T
    r_ho = 0.15 * rng.standard_normal(m_ho)
    r_tr = np.concatenate([0.15 * rng.standard_normal(m1), 0.0015 * rng.standard_normal(m2), 0.15 * rng.standard_normal(8)])
    l_t2_ho = np.hstack([0.15 * rng.standard_normal((m_ho, m1)), 15.0 * rng.standard_normal((m_ho, m2)), 0.05 * rng.standard_normal((m_ho, 8))])
    sig_t1 = 0.002 * np.eye(m_ho)
    c_bank = 0.001 * np.eye(m_ho)

    res = compute_joint_same_beamline_transfer_cov(
        jt, "bnb", r_ho, c_ho, j_f_ho, l_t2_ho, r_tr, sig_t1, c_bank_target=c_bank
    )
    assert abs(res["rho_beamline_input"] - rho_test) < 1e-15
    assert abs(res["rho_beam_transfer_arg"] - math.sqrt(rho_test)) < 1e-15

    # Exact analytical Mode A predictive cov under shared-factor model with Cov(nu_ho, nu_tr_bnb) = rho_test * I:
    # C_cross_exact = rho_test * J_ho @ [J_f1; J_f2; 0]^T @ L^T
    j_f_bnb_unscaled = np.vstack([j_f1, j_f2, np.zeros((8, n_flux))])
    c_cross_exact = rho_test * (j_f_ho @ (j_f_bnb_unscaled.T @ l_t2_ho.T))
    c_mode_a_exact = c_ho + l_t2_ho @ jt.c_joint @ l_t2_ho.T - (c_cross_exact + c_cross_exact.T) + sig_t1 + c_bank
    c_mode_a_exact = 0.5 * (c_mode_a_exact + c_mode_a_exact.T)
    assert np.allclose(res["mode_a_standalone"]["cov_pred"], c_mode_a_exact, rtol=1e-12, atol=1e-14)

    # Verify private holdout flux term is (1 - rho_test) = 0.5 (NOT 1 - rho_test^2 = 0.75!)
    # Check directly by verifying Mode A differs from buggy rho^(3/2) formula by a large margin
    c_cross_buggy = (rho_test ** 1.5) * (j_f_ho @ (j_f_bnb_unscaled.T @ l_t2_ho.T))
    c_mode_a_buggy = c_ho + l_t2_ho @ jt.c_joint @ l_t2_ho.T - (c_cross_buggy + c_cross_buggy.T) + sig_t1 + c_bank
    rel_diff_buggy = np.linalg.norm(res["mode_a_standalone"]["cov_pred"] - c_mode_a_buggy) / np.linalg.norm(c_mode_a_exact)
    assert rel_diff_buggy > 1e-2

    # Verify exact Mode B shift = +sqrt(rho_test) * J_ho @ nu_hat_shared_bnb
    fl_sl = jt.woodbury.flux_slices_by_beamline["bnb"]
    nu_hat_bnb = jt.woodbury.nu_op_flux[fl_sl, :] @ r_tr
    r_mode_b_exact = r_ho - math.sqrt(rho_test) * (j_f_ho @ nu_hat_bnb)
    c_mode_b = res["mode_b_beamline_calibrated"]["cov_pred"]
    chi2_b_exact = float(r_mode_b_exact @ sla.solve(c_mode_b, r_mode_b_exact, assume_a="pos"))
    assert abs(res["mode_b_beamline_calibrated"]["chi2"] - chi2_b_exact) / max(chi2_b_exact, 1.0) < 1e-12

    # Also check rho=0.0 produces exact zero cross-cov (Mode A == Mode B == Naive)
    jt0 = MultiExperimentRateShapeTarget.from_experiments(specs, flux_corr_rho=0.0, max_flux_eig_frac=0.98)
    res0 = compute_joint_same_beamline_transfer_cov(
        jt0, "bnb", r_ho, c_ho, j_f_ho, l_t2_ho, r_tr, sig_t1, c_bank_target=c_bank
    )
    assert res0["rho_beam_transfer_arg"] == 0.0
    assert np.allclose(res0["mode_a_standalone"]["cov_pred"], res0["naive_uncorrelated"]["cov_pred"], rtol=1e-13, atol=1e-15)
    assert np.allclose(res0["mode_b_beamline_calibrated"]["cov_pred"], res0["naive_uncorrelated"]["cov_pred"], rtol=1e-13, atol=1e-15)


def test_2_exact_joint_kish_mc_covariance_shared_and_independent() -> None:
    """Verify exact diagonal parity, non-zero cross-exp MC cov on shared BNB batch, and zero on separate batch."""
    rng = np.random.default_rng(202)
    n_ev = 6000
    m1, m2, m3 = 6, 5, 4

    # Simulated events where 2609 CC0pi-Np is a subset of 2402 CC-inclusive!
    is_cc0pi = rng.random(n_ev) < 0.45
    b1 = rng.integers(0, m1, size=n_ev)
    b2 = np.where(is_cc0pi, b1 % m2, rng.integers(0, m2, size=n_ev))
    ind1 = np.zeros((n_ev, m1), dtype=np.float64)
    ind1[np.arange(n_ev), b1] = is_cc0pi.astype(np.float64)
    ind2 = np.zeros((n_ev, m2), dtype=np.float64)
    ind2[np.arange(n_ev), b2] = 1.0

    # Separate C12 batch (independent events)
    n_ev3 = 4000
    b3 = rng.integers(0, m3, size=n_ev3)
    ind3 = np.zeros((n_ev3, m3), dtype=np.float64)
    ind3[np.arange(n_ev3), b3] = 1.0

    # Importance weights on BNB batch
    w_bnb = np.exp(0.25 * rng.standard_normal(n_ev))
    sig_tot_38 = 0.85
    # Arbitrary linear maps (e.g. Ac matrices + unit transform)
    l1 = rng.uniform(0.5, 1.5, size=(m1, m1))
    l2 = rng.uniform(0.5, 1.5, size=(m2, m2))

    res_shared = compute_joint_kish_mc_cov(
        {"ub_2609": sig_tot_38 * ind1, "ub_2402": (sig_tot_38 * SIGMA_1E38_TO_1E36) * ind2, "t2k_c12": ind3},
        exp_order=["ub_2609", "ub_2402", "t2k_c12"],
        weights_by_batch={"bnb": w_bnb},
        sample_batch_ids={"ub_2609": "bnb", "ub_2402": "bnb", "t2k_c12": "jparc"},
        linear_maps_by_exp={"ub_2609": l1, "ub_2402": l2},
        chunk_size=1024,
    )
    res_unchunked = compute_joint_kish_mc_cov(
        {"ub_2609": sig_tot_38 * ind1, "ub_2402": (sig_tot_38 * SIGMA_1E38_TO_1E36) * ind2, "t2k_c12": ind3},
        exp_order=["ub_2609", "ub_2402", "t2k_c12"],
        weights_by_batch={"bnb": w_bnb},
        sample_batch_ids={"ub_2609": "bnb", "ub_2402": "bnb", "t2k_c12": "jparc"},
        linear_maps_by_exp={"ub_2609": l1, "ub_2402": l2},
        chunk_size=100000,
    )
    c_mc = res_shared["c_mc_joint"]
    assert np.allclose(c_mc, res_unchunked["c_mc_joint"], rtol=1e-13, atol=1e-16)
    assert np.allclose(c_mc, c_mc.T, rtol=1e-14, atol=1e-16)

    sl1 = res_shared["exp_slices"]["ub_2609"]
    sl2 = res_shared["exp_slices"]["ub_2402"]
    sl3 = res_shared["exp_slices"]["t2k_c12"]

    # 1. Diagonal 2609 block matches exact textbook Kish ratio-estimator covariance to < 1e-14
    wt = w_bnb / np.sum(w_bnb)
    x1_eff = sig_tot_38 * ind1
    xc1 = x1_eff - (wt @ x1_eff)[None, :]
    cov_2609_ref = l1 @ ((xc1.T * (wt * wt)[None, :]) @ xc1) @ l1.T
    assert np.allclose(c_mc[sl1, sl1], cov_2609_ref, rtol=1e-13, atol=1e-16)

    # 2. Cross-experiment (2609, 2402) MC covariance is STRICTLY NON-ZERO!
    cross_12 = c_mc[sl1, sl2]
    assert np.linalg.norm(cross_12) > 0.0
    assert res_shared["cross_stats"]["ub_2609__x__ub_2402"]["max_abs_corr"] > 0.10

    # 3. Separate batch (t2k_c12) has EXACT ZERO cross-covariance with both BNB blocks!
    assert np.all(c_mc[sl1, sl3] == 0.0)
    assert np.all(c_mc[sl2, sl3] == 0.0)

    # 4. Monte Carlo empirical validation of cross-experiment Kish covariance on unweighted events
    n_rep = 800
    n_draw = 400
    y1_reps = np.zeros((n_rep, m1))
    y2_reps = np.zeros((n_rep, m2))
    p_cc = 0.5
    for r_i in range(n_rep):
        cc = rng.random(n_draw) < p_cc
        k1 = rng.integers(0, m1, size=n_draw)
        k2 = np.where(cc, k1 % m2, rng.integers(0, m2, size=n_draw))
        x1 = np.zeros((n_draw, m1))
        x1[np.arange(n_draw), k1] = cc.astype(np.float64)
        x2 = np.zeros((n_draw, m2))
        x2[np.arange(n_draw), k2] = 1.0
        y1_reps[r_i] = sig_tot_38 * np.mean(x1, axis=0)
        y2_reps[r_i] = (sig_tot_38 * SIGMA_1E38_TO_1E36) * np.mean(x2, axis=0)
    emp_cov_12 = np.cov(y1_reps.T, y2_reps.T)[:m1, m1:]
    # Single large-N theoretical Kish estimate scaled to n_draw
    n_big = 40000
    cc_b = rng.random(n_big) < p_cc
    k1_b = rng.integers(0, m1, size=n_big)
    k2_b = np.where(cc_b, k1_b % m2, rng.integers(0, m2, size=n_big))
    x1_b = np.zeros((n_big, m1))
    x1_b[np.arange(n_big), k1_b] = cc_b.astype(np.float64)
    x2_b = np.zeros((n_big, m2))
    x2_b[np.arange(n_big), k2_b] = 1.0
    th_cov_12 = compute_joint_kish_mc_cov(
        {"ub_2609": sig_tot_38 * x1_b, "ub_2402": (sig_tot_38 * SIGMA_1E38_TO_1E36) * x2_b},
        exp_order=["ub_2609", "ub_2402"],
    )["c_mc_joint"][:m1, m1:] * (n_big / n_draw)
    # Strong agreement between empirical replicate covariance and analytical Kish cross-covariance
    corr_flat = float(np.corrcoef(emp_cov_12.ravel(), th_cov_12.ravel())[0, 1])
    assert corr_flat > 0.92


def test_2b_microboone_2609_2402_joint_kish_cov_direct() -> None:
    """Direct test of compute_microboone_2609_2402_joint_kish_cov with EventEvaluationResult + 2402 indicators."""
    rng = np.random.default_rng(209)
    n_inc = 500
    sig_mask = rng.random(n_inc) < 0.42
    n_sig = int(np.sum(sig_mask))
    m_sub = 8
    m_2609_out = 6
    m_2402_raw = 7
    m_2402_out = 5

    # Construct valid EventEvaluationResult with (n_sig, 11) integer bin indices (N_BLOCKS=11)
    bin_arr = np.full((n_sig, 11), 20, dtype=np.int32)
    counts_183 = np.zeros(183, dtype=np.float64)
    for i_s in range(n_sig):
        b0 = int(rng.integers(0, m_sub))
        b1 = int((b0 + 1) % m_sub)
        bin_arr[i_s, 0] = b0
        bin_arr[i_s, 1] = b1
        for k in range(2, 11):
            bin_arr[i_s, k] = 20 + k  # outside 0..m_sub-1 subset
        for b in bin_arr[i_s]:
            counts_183[int(b)] += 1.0
    ev_2609 = EventEvaluationResult(
        n_events=n_inc,
        n_signal=n_sig,
        signal_mask=sig_mask,
        signal_weight_sum=float(n_sig),
        counts_183=counts_183,
        p_true_183=counts_183 / max(float(n_sig), 1.0),
        bin_indices_per_signal=bin_arr,
        signal_weights=np.ones(n_sig, dtype=np.float64),
    )

    # Correlated 2402 indicators on the exact same n_inc inclusive events
    ind_b0 = np.zeros((n_inc, 4), dtype=np.float64)
    ind_b1 = np.zeros((n_inc, 3), dtype=np.float64)
    sig_rows = np.flatnonzero(sig_mask)
    for idx_s, row in enumerate(sig_rows):
        ind_b0[row, int(bin_arr[idx_s, 0]) % 4] = 1.0
        ind_b1[row, int(bin_arr[idx_s, 0]) % 3] = 1.0
    bg_rows = np.flatnonzero(~sig_mask)
    ind_b0[bg_rows, rng.integers(0, 4, size=bg_rows.size)] = 1.0
    ind_b1[bg_rows, rng.integers(0, 3, size=bg_rows.size)] = 1.0
    ind_inc_2402 = {"blk_a": {"indicator": ind_b0}, "blk_b": {"indicator": ind_b1}}

    # Minimal z_2609 & j_op_2402 linear maps
    t_map = rng.uniform(0.2, 1.0, size=(m_2609_out, m_sub))
    ac_sub = np.eye(m_sub, dtype=np.float64)
    z_2609 = {
        "observable_mode": np.array("rate_shape"),
        "bin_indices": np.arange(m_sub, dtype=np.int64),
        "t_map": t_map,
        "ac_sub": ac_sub,
    }
    l_2402 = rng.uniform(0.2, 1.0, size=(m_2402_out, m_2402_raw))
    j_op_2402 = {
        "q_joint": np.eye(m_2402_out, dtype=np.float64),
        "m_diff_from_inc_prob_joint": l_2402,
    }

    w_ev = np.exp(0.2 * rng.standard_normal(n_inc))
    sig_tot_38 = 0.88
    res = compute_microboone_2609_2402_joint_kish_cov(
        ev_2609,
        ind_inc_2402,
        z_2609,
        j_op_2402,
        mean_sigma_tot_1e38=sig_tot_38,
        weights=w_ev,
        block_names_2402=("blk_a", "blk_b"),
    )
    c_mc = res["c_mc_joint"]
    assert c_mc.shape == (m_2609_out + m_2402_out, m_2609_out + m_2402_out)
    assert np.all(np.linalg.eigvalsh(0.5 * (c_mc + c_mc.T)) >= -1e-15)

    # Brute-force reference Kish covariance on exact same weighted vectors
    x2609_dense = np.zeros((n_inc, m_sub), dtype=np.float64)
    for idx_s, row in enumerate(sig_rows):
        for b in bin_arr[idx_s]:
            if 0 <= int(b) < m_sub:
                x2609_dense[row, int(b)] += 1.0
    x2402_dense = np.hstack([ind_b0, ind_b1])
    y_ev = np.hstack([
        (sig_tot_38 * x2609_dense) @ (t_map @ ac_sub).T,
        (sig_tot_38 * SIGMA_1E38_TO_1E36 * x2402_dense) @ l_2402.T,
    ])
    wt = w_ev / np.sum(w_ev)
    yc = y_ev - (wt @ y_ev)[None, :]
    c_ref = (yc.T * (wt * wt)[None, :]) @ yc

    assert np.allclose(c_mc, c_ref, rtol=1e-13, atol=1e-16)
    cross_blk = c_mc[:m_2609_out, m_2609_out:]
    assert np.linalg.norm(cross_blk) > 0.0


def test_3_synthetic_multi_experiment_mock_closure_shared_and_indep_beamlines() -> None:
    """Mock closure with shared BNB (2609 + 2402, rho=1) + independent J-PARC (C12, rho=0).

    Verifies:
      - Unbiased shared BNB & independent J-PARC nu_flux pull recovery
      - Strictly tighter 0p/Np parameter uncertainty in joint fit vs 2609-only fit
      - Calibrated 68%/90% coverage on held-out / target observables
    """
    rng = np.random.default_rng(303)
    m1, m2, m3 = 22, 20, 18
    n_flux_bnb = 3
    n_flux_jparc = 2
    d_th = 5  # param 0 = 0p/Np split (weakly seen by 2609, strongly seen by 2402!)

    # Build clean multi-beamline target with explicit flux/det/stat so we can draw exact generative mocks
    j_f1 = 0.09 * rng.standard_normal((m1, n_flux_bnb))
    j_d1 = 0.08 * rng.standard_normal((m1, 3))
    c_base1 = np.diag(np.full(m1, 0.08**2))
    c_rem1 = c_base1 + j_d1 @ j_d1.T
    c_tot1 = c_rem1 + j_f1 @ j_f1.T

    j_f2 = 0.01 * 0.09 * rng.standard_normal((m2, n_flux_bnb))
    j_d2 = 0.01 * 0.08 * rng.standard_normal((m2, 3))
    c_base2 = np.diag(np.full(m2, (0.01 * 0.08) ** 2))
    c_rem2 = c_base2 + j_d2 @ j_d2.T
    c_tot2 = c_rem2 + j_f2 @ j_f2.T

    j_f3 = 0.09 * rng.standard_normal((m3, n_flux_jparc))
    j_d3 = 0.07 * rng.standard_normal((m3, 3))
    c_base3 = np.diag(np.full(m3, 0.08**2))
    c_rem3 = c_base3 + j_d3 @ j_d3.T
    c_tot3 = c_rem3 + j_f3 @ j_f3.T

    specs = [
        ExperimentBlockSpec("ub_2609", "bnb", np.zeros(m1), c_tot1, j_f1, c_stat=c_base1, c_flux_pot=j_f1 @ j_f1.T, c_det_other=j_d1 @ j_d1.T, j_det=j_d1),
        ExperimentBlockSpec("ub_2402", "bnb", np.zeros(m2), c_tot2, j_f2, c_stat=c_base2, c_flux_pot=j_f2 @ j_f2.T, c_det_other=j_d2 @ j_d2.T, j_det=j_d2),
        ExperimentBlockSpec("t2k_c12", "jparc", np.zeros(m3), c_tot3, j_f3, channel="nu14_C12", c_stat=c_base3, c_flux_pot=j_f3 @ j_f3.T, c_det_other=j_d3 @ j_d3.T, j_det=j_d3),
    ]
    jt = MultiExperimentRateShapeTarget.from_experiments(specs, flux_corr_rho=1.0, max_flux_eig_frac=0.98)
    assert jt.per_exp_audits["ub_2609"].cap_applied is False
    assert jt.per_exp_audits["ub_2402"].cap_applied is False
    assert jt.per_exp_audits["t2k_c12"].cap_applied is False

    # Physics Jacobians: param 0 is 0p/Np (weakly visible to 2609 CC0pi-Np, strongly visible to 2402 0p/Np!)
    j_th1 = 0.20 * rng.standard_normal((m1, d_th))
    j_th1[:, 0] *= 0.08  # 2609 has very weak sensitivity to 0p/Np!
    j_th2 = 0.01 * 0.20 * rng.standard_normal((m2, d_th))
    j_th2[:, 0] *= 2.5   # 2402 0p/Np strongly constrains param 0!
    j_th3 = 0.18 * rng.standard_normal((m3, d_th))
    j_th_joint = np.vstack([j_th1, j_th2, j_th3])

    # Tiny prior precision (weakly informative) so posterior is data-dominated for exact frequentist closure
    r_theta = np.diag(np.full(d_th, 1e-3))

    # Compare 0p/Np parameter uncertainty: joint vs 2609-only!
    sol_zero = jt.woodbury.solve_linear_theta(j_th_joint, np.zeros(jt.ndof), r_theta)
    cov_th_joint = sol_zero["cov_theta"]
    cov_th_2609 = sla.inv(j_th1.T @ sla.solve(c_tot1, j_th1, assume_a="pos") + r_theta)
    assert cov_th_joint[0, 0] < 0.15 * cov_th_2609[0, 0], (
        f"Expected strictly tighter 0p/Np variance: joint={cov_th_joint[0,0]:.4e} vs 2609={cov_th_2609[0,0]:.4e}"
    )
    assert np.trace(cov_th_joint) < 0.65 * np.trace(cov_th_2609)

    # Held-out blind target observable (with realistic held-out experimental covariance C_ho_exp!)
    m_ho = 10
    j_ho = 0.25 * rng.standard_normal((m_ho, d_th))
    c_ho_exp = np.diag(np.full(m_ho, 0.04**2))
    l_ho_exp = sla.cholesky(c_ho_exp, lower=True)
    c_ho_tot = c_ho_exp + j_ho @ cov_th_joint @ j_ho.T
    l_ho_tot = sla.cholesky(0.5 * (c_ho_tot + c_ho_tot.T), lower=True)

    # Posterior covariance of nu_flux given (theta_hat, data) -> exact conditional error variance for pulls!
    # Under linear model r = J_th theta_true + J_f nu_f + eps_rem, the residual error nu_f_hat - nu_f_true
    # has exact covariance Cov(nu_f_hat - nu_f_true) = (I - B_f) Cov(nu_f) (I - B_f)^T + ...
    # Simpler & exact: evaluate full posterior (theta, nu_f) covariance!
    wb = jt.woodbury
    n_tot_flux = n_flux_bnb + n_flux_jparc
    j_f_all = np.zeros((jt.ndof, n_tot_flux), dtype=np.float64)
    sl1, sl2, sl3 = jt.experiment_slices["ub_2609"], jt.experiment_slices["ub_2402"], jt.experiment_slices["t2k_c12"]
    j_f_all[sl1, :n_flux_bnb] = j_f1
    j_f_all[sl2, :n_flux_bnb] = j_f2
    j_f_all[sl3, n_flux_bnb:] = j_f3
    c_rem_all = sla.block_diag(c_rem1, c_rem2, c_rem3)
    w_rem = sla.inv(c_rem_all)
    j_aug = np.hstack([j_th_joint, j_f_all])
    r_aug = sla.block_diag(r_theta, np.eye(n_tot_flux))
    cov_aug = sla.inv(j_aug.T @ w_rem @ j_aug + r_aug)
    sd_nu_post = np.sqrt(np.diag(cov_aug[d_th:, d_th:]))

    # Run 220 Monte Carlo mock draws
    n_draws = 220
    theta_true = np.array([0.8, -0.5, 0.4, -0.3, 0.6])
    l_rem1 = sla.cholesky(c_rem1, lower=True)
    l_rem2 = sla.cholesky(c_rem2, lower=True)
    l_rem3 = sla.cholesky(c_rem3, lower=True)

    nu_true_all = np.zeros((n_draws, n_tot_flux))
    nu_hat_all = np.zeros((n_draws, n_tot_flux))
    th_err_pulls = np.zeros((n_draws, d_th))
    ho_z_list = []

    sd_th_post = np.sqrt(np.diag(cov_th_joint))
    for i in range(n_draws):
        nu_bnb = rng.standard_normal(n_flux_bnb)
        nu_jparc = rng.standard_normal(n_flux_jparc)
        nu_true = np.concatenate([nu_bnb, nu_jparc])
        r1 = j_th1 @ theta_true + j_f1 @ nu_bnb + l_rem1 @ rng.standard_normal(m1)
        r2 = j_th2 @ theta_true + j_f2 @ nu_bnb + l_rem2 @ rng.standard_normal(m2)
        r3 = j_th3 @ theta_true + j_f3 @ nu_jparc + l_rem3 @ rng.standard_normal(m3)
        r_vec = np.concatenate([r1, r2, r3])

        sol = wb.solve_linear_theta(j_th_joint, r_vec, r_theta)
        th_hat = sol["theta_hat"]
        r_post = r_vec - j_th_joint @ th_hat
        nu_bl = wb.profile_nu_blocks(r_post)["nu_flux_by_beamline"]
        nu_hat = np.concatenate([nu_bl["bnb"], nu_bl["jparc"]])

        nu_true_all[i] = nu_true
        nu_hat_all[i] = nu_hat
        th_err_pulls[i] = (th_hat - theta_true) / sd_th_post

        # Blind held-out data draw & canonical pull against exact posterior predictive cov (C_ho_exp + J_ho Cov_th J_ho^T)
        y_ho_obs = j_ho @ theta_true + l_ho_exp @ rng.standard_normal(m_ho)
        ho_resid = y_ho_obs - j_ho @ th_hat
        z_ho = np.abs(sla.solve_triangular(l_ho_tot, ho_resid, lower=True))
        ho_z_list.append(z_ho)

    # 1. Unbiased nu_flux pull recovery (BOTH BNB and J-PARC!)
    nu_pulls = (nu_hat_all - nu_true_all) / sd_nu_post[None, :]
    assert np.all(np.abs(np.mean(nu_pulls, axis=0)) < 0.22)
    assert np.all((np.std(nu_pulls, axis=0) > 0.80) & (np.std(nu_pulls, axis=0) < 1.20))
    for k in range(n_tot_flux):
        r_corr = float(np.corrcoef(nu_true_all[:, k], nu_hat_all[:, k])[0, 1])
        assert r_corr > 0.85, f"Flux mode {k} correlation too low: {r_corr:.3f}"

    # 2. Unbiased theta recovery
    assert np.all(np.abs(np.mean(th_err_pulls, axis=0)) < 0.22)
    assert np.all((np.std(th_err_pulls, axis=0) > 0.82) & (np.std(th_err_pulls, axis=0) < 1.18))

    # 3. Calibrated 68% / 90% held-out coverage
    z_all = np.concatenate(ho_z_list, axis=0)
    cov68 = float(np.mean(z_all <= 1.0))
    cov90 = float(np.mean(z_all <= 1.64485))
    assert 0.60 <= cov68 <= 0.76, f"Held-out Cov68 out of calibration: {cov68:.3f}"
    assert 0.84 <= cov90 <= 0.95, f"Held-out Cov90 out of calibration: {cov90:.3f}"


def test_4a_tension_shift_invariance_and_disjoint_nullspace_immunity() -> None:
    """Verify exact invariance to arbitrary shared theta_true and zero false tension on disjoint subspaces."""
    jt, specs = _make_synthetic_two_exp_target(seed=401, m1=20, m2=18, flux_corr_rho=1.0)
    rng = np.random.default_rng(402)
    m1, m2 = specs[0].ndof, specs[1].ndof
    d_th = 6
    j_shared = np.vstack([
        rng.standard_normal((m1, d_th)) * 0.25,
        rng.standard_normal((m2, d_th)) * 0.0025,
    ])
    r_theta = np.diag(np.full(d_th, 1.0))
    eps = np.concatenate([rng.standard_normal(m1) * 0.1, rng.standard_normal(m2) * 0.001])

    # 1. Exact shift invariance under HUGE shared physics shift theta_huge = 50!
    theta_huge = np.array([50.0, -35.0, 22.0, -18.0, 40.0, -25.0])
    t_base = compute_dataset_tension_diagnostic(jt, eps, j_shared, r_theta)
    t_shift = compute_dataset_tension_diagnostic(jt, eps + j_shared @ theta_huge, j_shared, r_theta)
    assert abs(t_base.delta_chi2_reg - t_shift.delta_chi2_reg) < 1e-10
    assert abs(t_base.p_tension - t_shift.p_tension) < 1e-10
    for nm in jt.experiment_names:
        assert np.allclose(t_base.delta_theta_active_by_exp[nm], t_shift.delta_theta_active_by_exp[nm], atol=1e-10)

    # 2. Disjoint subspaces: exp1 sees coords 0..2, exp2 sees coords 3..5 -> EXACT ZERO tension!
    j_disj = np.zeros((m1 + m2, d_th), dtype=np.float64)
    j_disj[:m1, :3] = rng.standard_normal((m1, 3)) * 0.25
    j_disj[m1:, 3:] = rng.standard_normal((m2, 3)) * 0.0025
    r_disj = j_disj @ theta_huge + eps
    t_disj = compute_dataset_tension_diagnostic(jt, r_disj, j_disj, r_theta)
    assert t_disj.dof_eff_tension < 1e-12
    assert t_disj.delta_chi2_reg < 1e-12
    assert t_disj.p_tension == 1.0
    assert t_disj.tension_detected is False
    assert np.all(t_disj.sigma_theta_tension_disp == 0.0)


def test_4b_synthetic_injected_tension_fires_inflates_and_restores_coverage() -> None:
    """Verify exact zero inflation on consistent mocks, clean p<0.01 fire & coverage restoration under tension."""
    rng = np.random.default_rng(404)
    m1, m2 = 24, 22
    d_th = 4
    jt, specs = _make_synthetic_two_exp_target(
        seed=405, m1=m1, m2=m2, scale1=1.0, scale2=0.01, flux_corr_rho=1.0
    )
    j1 = 0.25 * rng.standard_normal((m1, d_th))
    j2 = 0.01 * 0.25 * rng.standard_normal((m2, d_th))
    j_joint = np.vstack([j1, j2])
    r_theta = np.diag(np.full(d_th, 0.05))
    l_joint = sla.cholesky(jt.c_joint, lower=True)

    # Held-out target observable (8 bins)
    m_tgt = 8
    j_tgt = 0.22 * rng.standard_normal((m_tgt, d_th))
    cov_t1_base = 1e-4 * (j_tgt @ j_tgt.T)  # small baseline T1

    # --- Phase A: Consistent mocks (200 draws with shared theta_true & shared BNB flux) ---
    n_cons = 200
    theta_shared = np.array([1.2, -0.8, 0.5, -0.4])
    n_false_alarms = 0
    q_red_cons = []
    for _ in range(n_cons):
        r_draw = j_joint @ theta_shared + l_joint @ rng.standard_normal(jt.ndof)
        t_res = compute_dataset_tension_diagnostic(jt, r_draw, j_joint, r_theta, p_threshold=0.01)
        q_red_cons.append(t_res.q_tension_red)
        if t_res.tension_detected:
            n_false_alarms += 1
        else:
            # EXACT IDENTITY = BIT-FOR-BIT ZERO INFLATION when consistent!
            infl = inflate_t1_cov_for_tension(cov_t1_base, t_res, j_target=j_tgt)
            assert infl["inflation_active"] is False
            assert np.all(infl["cov_t1_tension_add"] == 0.0)
            assert np.array_equal(infl["cov_t1_inflated"], 0.5 * (cov_t1_base + cov_t1_base.T))
            assert infl["trace_ratio_vs_base"] == 1.0

    far = n_false_alarms / float(n_cons)
    assert far <= 0.04, f"False alarm rate too high on consistent mocks: {far:.3f}"
    assert 0.75 <= float(np.mean(q_red_cons)) <= 1.25

    # --- Phase B: Injected genuine cross-experiment physical inconsistency ---
    # Random-effects model: theta_1 = theta_0 + d_1, theta_2 = theta_0 + d_2, target theta_tgt = theta_0 + d_tgt
    # with d_e ~ N(0, tau^2 I) along tension direction v_tens (tau = 1.4 >> sigma_T2 ~ 0.12)
    n_tens = 180
    tau_vec = np.array([1.3, 0.9, 0.0, 0.0])  # strong inconsistency in first 2 physics directions
    n_detected = 0
    z_uninflated = []
    z_inflated = []

    cov_th_t2 = jt.woodbury.solve_linear_theta(j_joint, np.zeros(jt.ndof), r_theta)["cov_theta"]
    cov_tgt_t2 = 0.5 * (j_tgt @ cov_th_t2 @ j_tgt.T + (j_tgt @ cov_th_t2 @ j_tgt.T).T)
    c_tgt_uninfl = cov_tgt_t2 + cov_t1_base + 1e-9 * np.eye(m_tgt)
    _ = sla.cholesky(c_tgt_uninfl, lower=True)

    for _ in range(n_tens):
        # Deterministic + random tension injection so every draw has strong cross-experiment inconsistency
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        d1 = sgn * tau_vec + 0.35 * tau_vec * rng.standard_normal(d_th)
        d2 = -sgn * tau_vec + 0.35 * tau_vec * rng.standard_normal(d_th)
        d_tgt = rng.standard_normal(d_th) * tau_vec  # new target drawn from cross-exp spread!

        r_draw = np.concatenate([
            j1 @ (theta_shared + d1),
            j2 @ (theta_shared + d2),
        ]) + l_joint @ rng.standard_normal(jt.ndof)

        t_res = compute_dataset_tension_diagnostic(jt, r_draw, j_joint, r_theta, p_threshold=0.01)
        if t_res.tension_detected and t_res.p_tension < 0.01:
            n_detected += 1

        infl = inflate_t1_cov_for_tension(
            cov_t1_base, t_res, j_target=j_tgt, gamma_disp=1.0, gamma_floor=0.25
        )
        c_tgt_infl = cov_tgt_t2 + infl["cov_t1_inflated"] + 1e-9 * np.eye(m_tgt)
        _ = sla.cholesky(0.5 * (c_tgt_infl + c_tgt_infl.T), lower=True)

        y_pred_err = j_tgt @ (t_res.theta_joint - (theta_shared + d_tgt))
        # Project error onto the active tension directions' observable subspace (rank-2 image of j_tgt[:, :2])
        # or test directly on full target vector: check 1D linear functional along tension direction too!
        v_obs = j_tgt @ (tau_vec / np.linalg.norm(tau_vec))
        v_obs = v_obs / np.linalg.norm(v_obs)
        err_proj = float(v_obs @ y_pred_err)
        sd_un = math.sqrt(float(v_obs @ c_tgt_uninfl @ v_obs))
        sd_in = math.sqrt(float(v_obs @ c_tgt_infl @ v_obs))
        z_uninflated.append(abs(err_proj) / sd_un)
        z_inflated.append(abs(err_proj) / sd_in)

    det_rate = n_detected / float(n_tens)
    assert det_rate >= 0.95, f"Tension detection rate too low: {det_rate:.3f}"

    z_un = np.asarray(z_uninflated)
    z_in = np.asarray(z_inflated)
    cov68_un = float(np.mean(z_un <= 1.0))
    cov68_in = float(np.mean(z_in <= 1.0))
    cov90_un = float(np.mean(z_un <= 1.64485))
    cov90_in = float(np.mean(z_in <= 1.64485))

    # Uninflated severely under-covers; structural T1 inflation restores calibrated coverage!
    assert cov68_un < 0.35, f"Expected severe under-coverage uninflated, got {cov68_un:.3f}"
    assert cov68_in >= 0.62, f"Expected restored Cov68 >= 0.62, got {cov68_in:.3f}"
    assert cov90_un < 0.50, f"Expected severe Cov90 under-coverage uninflated, got {cov90_un:.3f}"
    assert cov90_in >= 0.85, f"Expected restored Cov90 >= 0.85, got {cov90_in:.3f}"


def test_4c_multi_experiment_bma_joint_m_wood_parity_and_overlap() -> None:
    """Verify compute_multi_experiment_local_t1_cov joint_m_wood parity & BMA overlap diagnostics."""
    rng = np.random.default_rng(409)
    n_worlds, n_z = 9, 4
    alphas = rng.standard_normal((n_worlds, n_z))
    prior_res = build_structured_prior_cov(alphas, n_z=n_z, weighting="simplex_kernel_energy")

    jt_rho0, specs0 = _make_synthetic_two_exp_target(seed=410, m1=14, m2=12, flux_corr_rho=0.0)
    jt_rho1, _ = _make_synthetic_two_exp_target(seed=410, m1=14, m2=12, flux_corr_rho=1.0)
    m1, m2 = specs0[0].ndof, specs0[1].ndof
    j_z = np.vstack([
        0.2 * rng.standard_normal((m1, n_z)),
        0.002 * rng.standard_normal((m2, n_z)),
    ])
    f_worlds = alphas @ j_z.T + 0.02 * np.hstack([
        rng.standard_normal((n_worlds, m1)),
        0.01 * rng.standard_normal((n_worlds, m2)),
    ])  # shape (n_worlds, m1+m2)
    r_obs = f_worlds[2] + np.concatenate([0.05 * rng.standard_normal(m1), 0.0005 * rng.standard_normal(m2)])
    r_theta = np.diag(np.full(n_z, 0.5))

    # 1. At rho=0.0, passing block-diagonal joint_m_wood MUST match joint_m_wood=None to < 1e-12!
    exp_specs = []
    for e in jt_rho0.experiments:
        sl = jt_rho0.experiment_slices[e.name]
        exp_specs.append(
            ExperimentTerm1Spec(
                name=e.name,
                j_vis=j_z[sl],
                delta_f_obs=r_obs[sl],
                m_wood=jt_rho0.w_exp_by_exp[e.name],
                w_phys=jt_rho0.w_phys_by_exp[e.name],
                f_heldin_delta=f_worlds[:, sl],
                weight=1.0,
                dof=float(e.ndof),
            )
        )
    res_none = compute_multi_experiment_local_t1_cov(
        alphas, prior_res, exp_specs, mode="exact_chi2_k200", joint_m_wood=None
    )
    res_blk = compute_multi_experiment_local_t1_cov(
        alphas, prior_res, exp_specs, mode="exact_chi2_k200", joint_m_wood=jt_rho0.w_joint
    )
    assert np.allclose(res_none.posterior.posterior_weights, res_blk.posterior.posterior_weights, rtol=1e-12, atol=1e-13)
    assert np.allclose(res_none.posterior.sigma_alpha_t1, res_blk.posterior.sigma_alpha_t1, rtol=1e-12, atol=1e-13)

    # 2. Full wrapper evaluate_multi_experiment_bma_and_tension at rho=1.0
    out_cons = evaluate_multi_experiment_bma_and_tension(
        jt_rho1, alphas, prior_res, r_obs, j_z, f_worlds, r_theta, mode="exact_chi2_k200"
    )
    assert out_cons["tension"].bma_overlap_min is not None
    assert 0.0 <= out_cons["tension"].bma_overlap_min <= 1.0 + 1e-12
    assert out_cons["tension"].bma_jsd is not None and out_cons["tension"].bma_jsd >= 0.0
    assert np.all(np.linalg.eigvalsh(out_cons["multi_bma"].posterior.sigma_alpha_t1) >= -1e-12)

    # 3. Conflicting world preference across exp1 (world 0) vs exp2 (world 5) drops BMA overlap!
    r_conflict = np.concatenate([f_worlds[0, :m1], f_worlds[5, m1:]])
    out_conf = evaluate_multi_experiment_bma_and_tension(
        jt_rho1, alphas, prior_res, r_conflict, j_z, f_worlds, r_theta, mode="exact_chi2_k200"
    )
    assert out_conf["tension"].bma_overlap_min < out_cons["tension"].bma_overlap_min


# ===========================================================================
# Promoted from test_track3_shrinkage_ood.py
# ===========================================================================


def test_rank_aware_shrinkage_gl_d_invariance_at_high_cond_1e12() -> None:
    """Verify equilibrated whitener preserves GL(d) invariance (< 1e-12 multi-scale, eps*sqrt(kappa) dense) at kappa=1e12."""
    rng = np.random.default_rng(7711)
    d, nw = 24, 6
    w_act = np.ones(nw, dtype=np.float64) / float(nw)
    c_bank = np.zeros((d, d), dtype=np.float64)

    # 1. Multi-scale C_exp = D R_C D with kappa(C_exp) > 1e12 -> exact < 1e-12 under arbitrary diagonal GL(d) scaling!
    d_base = np.geomspace(1e-6, 1.0, d)
    a_r = rng.standard_normal((d, d)) * 0.15
    r_c = a_r @ a_r.T + np.eye(d)
    r_sd = np.sqrt(np.diag(r_c))
    r_c = r_c / np.outer(r_sd, r_sd)
    c_ms = 0.5 * ((np.outer(d_base, d_base) * r_c) + (np.outer(d_base, d_base) * r_c).T)
    e_ms = rng.standard_normal((nw, d)) * d_base[None, :]
    g_ms = rng.standard_normal((nw, d)) * d_base[None, :]
    d_scale = np.geomspace(1e-4, 1e4, d)
    t1_ms = compute_invariant_v25_t1_cov(e_ms, g_ms, w_act, c_ms, c_bank, n_eff=2.0)
    t1_ms_sc = compute_invariant_v25_t1_cov(
        e_ms * d_scale[None, :],
        g_ms * d_scale[None, :],
        w_act,
        0.5 * ((np.outer(d_scale, d_scale) * c_ms) + (np.outer(d_scale, d_scale) * c_ms).T),
        c_bank,
        n_eff=2.0,
    )
    for key in ("eta1_eff", "tau0_eff", "r_eff", "rank_deficiency_frac", "tr_t1_white", "tr_pr_white", "chi_bar"):
        assert abs(t1_ms_sc[key] - t1_ms[key]) < 1e-12, f"multi-scale kappa=1e12 key={key}"

    # 2. Dense rotated kappa(R_C) = 1e12 (IEEE-754 eps * sqrt(kappa) ~ 1e-9 for diag, eps * kappa ~ 1e-4 for O(d))
    q0, _ = np.linalg.qr(rng.standard_normal((d, d)))
    ev = np.geomspace(1e-14, 1e-2, d)
    c_exp = 0.5 * ((q0 @ np.diag(ev) @ q0.T) + (q0 @ np.diag(ev) @ q0.T).T)
    e_act = (rng.standard_normal((nw, d)) * np.sqrt(ev)[None, :]) @ q0.T
    g_act = (rng.standard_normal((nw, d)) * np.sqrt(ev)[None, :]) @ q0.T
    m_diag = np.diag(d_scale)
    t1_base = compute_invariant_v25_t1_cov(e_act, g_act, w_act, c_exp, c_bank, n_eff=2.0)
    t1_diag = compute_invariant_v25_t1_cov(
        e_act * d_scale[None, :],
        g_act * d_scale[None, :],
        w_act,
        0.5 * ((m_diag @ c_exp @ m_diag) + (m_diag @ c_exp @ m_diag).T),
        c_bank,
        n_eff=2.0,
    )
    for key in ("eta1_eff", "tau0_eff", "r_eff", "rank_deficiency_frac", "tr_t1_white", "tr_pr_white", "chi_bar"):
        assert abs(t1_diag[key] - t1_base[key]) < 1e-5, f"dense diag kappa=1e12 key={key}"

    o_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    t1_rot = compute_invariant_v25_t1_cov(
        e_act @ o_mat.T,
        g_act @ o_mat.T,
        w_act,
        0.5 * ((o_mat @ c_exp @ o_mat.T) + (o_mat @ c_exp @ o_mat.T).T),
        c_bank,
        n_eff=2.0,
    )
    assert abs(t1_rot["eta1_eff"] - t1_base["eta1_eff"]) < 1e-4
    assert abs(t1_rot["tau0_eff"] - t1_base["tau0_eff"]) < 1e-4
    assert abs(t1_rot["r_eff"] - t1_base["r_eff"]) < 1e-3


def test_rank_aware_shrinkage_asymptotics_and_boundaries() -> None:
    """Verify exact asymptotics: N_eff -> inf => (0, 0), r_eff -> d => (0, 0), d=1 => (0, 0)."""
    # 1. N_eff -> inf monotonic decay to (0, 0)
    etas, taus = [], []
    for ne in (2.0, 5.0, 20.0, 100.0, 1000.0, 1e6):
        sh = compute_rank_aware_t1_shrinkage(
            dim=242, tr_s_white=120.0, tr_s2_white=7200.0, n_eff=ne, shrinkage_mode="rank_aware_neff"
        )
        assert 0.0 <= sh.eta1_eff < 1.0
        assert sh.tau0_eff >= 0.0
        etas.append(sh.eta1_eff)
        taus.append(sh.tau0_eff)
    assert all(etas[i] > etas[i + 1] for i in range(len(etas) - 1))
    assert all(taus[i] > taus[i + 1] for i in range(len(taus) - 1))
    assert etas[-1] < 1e-9
    assert taus[-1] < 1e-5

    # 2. r_eff -> d (full-rank orthonormal scatter spanning R^d) => (eta1, tau0) == (0, 0)
    d = 16
    q_full, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((d, d)))
    sh_full = compute_rank_aware_t1_shrinkage(q_full, np.ones(d) / float(d), shrinkage_mode="rank_aware_neff")
    assert abs(sh_full.r_eff - float(d)) < 1e-12
    assert sh_full.rank_deficiency_frac == 0.0
    assert sh_full.eta1_eff == 0.0
    assert sh_full.tau0_eff == 0.0

    # 3. Monotonic ramp in rank-deficiency as d grows at fixed (r_eff, N_eff)
    e_low_d = compute_rank_aware_t1_shrinkage(dim=10, tr_s_white=2.0, tr_s2_white=2.0, n_eff=2.0)
    e_mid_d = compute_rank_aware_t1_shrinkage(dim=55, tr_s_white=2.0, tr_s2_white=2.0, n_eff=2.0)
    e_hi_d = compute_rank_aware_t1_shrinkage(dim=621, tr_s_white=2.0, tr_s2_white=2.0, n_eff=2.0)
    assert 0.0 < e_low_d.eta1_eff < e_mid_d.eta1_eff < e_hi_d.eta1_eff < 0.30
    assert 0.0 < e_low_d.tau0_eff < e_mid_d.tau0_eff < e_hi_d.tau0_eff < 0.30

    # 4. Edge cases: d=1 and zero scatter
    sh_d1 = compute_rank_aware_t1_shrinkage(dim=1, tr_s_white=0.5, tr_s2_white=0.25, n_eff=2.0)
    assert sh_d1.eta1_eff == 0.0 and sh_d1.tau0_eff == 0.0
    sh_zero = compute_rank_aware_t1_shrinkage(np.zeros((3, 12)), np.ones(3) / 3.0)
    assert sh_zero.eta1_eff == 0.0 and math.isfinite(sh_zero.tau0_eff)

    # 5. Error handling
    with pytest.raises(ValueError):
        compute_rank_aware_t1_shrinkage(dim=10, tr_s_white=1.0, tr_s2_white=1.0, n_eff=2.0, shrinkage_mode="bogus")
    with pytest.raises(ValueError):
        compute_rank_aware_t1_shrinkage(dim=10, tr_s_white=1.0, tr_s2_white=1.0, n_eff=-1.0)


def test_rank_aware_shrinkage_strict_psd_d_7_to_621() -> None:
    """Verify strict symmetry and PSD across d = 7, 43, 55, 93, 242, 621."""
    rng = np.random.default_rng(12345)
    for d in (7, 43, 55, 93, 242, 621):
        nw = 5
        diag_e = np.geomspace(1e-3, 1.0, d)
        c_exp = np.diag(diag_e)
        # Add mild off-diagonal correlations while staying strictly SPD
        u_low = rng.standard_normal((d, 3)) * np.sqrt(diag_e)[:, None] * 0.2
        c_exp = 0.5 * ((c_exp + u_low @ u_low.T) + (c_exp + u_low @ u_low.T).T)
        e_act = rng.standard_normal((nw, d)) * np.sqrt(diag_e)[None, :]
        g_act = rng.standard_normal((nw, d)) * np.sqrt(diag_e)[None, :] * 1.5
        w_act = np.array([0.40, 0.25, 0.15, 0.12, 0.08], dtype=np.float64)
        c_bank = np.zeros((d, d), dtype=np.float64)

        res = compute_invariant_v25_t1_cov(
            e_act, g_act, w_act, c_exp, c_bank, delta_eff=0.5, beta2=0.5, shrinkage_mode="rank_aware_neff", n_eff=2.0
        )
        cov_v25 = res["cov_t1_v25"]
        cov_t2 = res["cov_t1_term2"]
        assert np.max(np.abs(cov_v25 - cov_v25.T)) < 1e-14
        assert np.max(np.abs(cov_t2 - cov_t2.T)) < 1e-14
        assert float(np.linalg.eigvalsh(cov_v25)[0]) > 0.0
        assert float(np.linalg.eigvalsh(cov_t2)[0]) >= -1e-14
        assert float(np.linalg.eigvalsh(c_exp + cov_v25 + cov_t2)[0]) > 0.0
        # Full telemetry present
        for k in ("eta1_eff", "tau0_eff", "n_eff", "r_eff", "rank_deficiency_frac", "tr_t1_white", "tr_pr_white", "chi_bar"):
            assert k in res and math.isfinite(float(res[k]))


def test_legacy_fixed_and_raw_exact_parity_lt_1e14() -> None:
    """Verify shrinkage_mode='fixed' reproduces legacy LW(0.10, 0.10) to < 1e-14 and 'raw' reproduces (0, 0)."""
    rng = np.random.default_rng(404)
    d, nw = 35, 6
    a = rng.standard_normal((d, d)) * 0.2
    c_exp = 0.5 * ((a @ a.T + np.eye(d)) + (a @ a.T + np.eye(d)).T)
    e_act = rng.standard_normal((nw, d)) * 0.5
    g_act = rng.standard_normal((nw, d)) * 0.9
    w_act = np.array([0.30, 0.25, 0.20, 0.12, 0.08, 0.05], dtype=np.float64)
    c_bank = 0.01 * np.eye(d)

    # Exact manual legacy computation
    wv, _, _, _ = _build_equilibrated_whitener(c_exp)
    cov_raw_ref = 0.5 * (((e_act.T * w_act[None, :]) @ e_act) + ((e_act.T * w_act[None, :]) @ e_act).T)
    g_c = g_act - (w_act @ g_act)[None, :]
    ew = wv(e_act.T).T
    gw = wv(g_c.T).T
    tr_t1 = float(np.mean(np.sum(w_act[:, None] * (ew * ew), axis=0)))
    tr_pr = float(np.mean(np.sum(w_act[:, None] * (gw * gw), axis=0)))
    chi_bar = float(np.clip(tr_t1 / max(tr_pr, 1e-18), 0.0, 1.0))
    cov_legacy_ref = 0.90 * cov_raw_ref + (0.10 * tr_t1 + 0.01 * chi_bar * tr_pr) * c_exp + c_bank
    cov_legacy_ref = 0.5 * (cov_legacy_ref + cov_legacy_ref.T)

    res_fix = compute_invariant_v25_t1_cov(
        e_act, g_act, w_act, c_exp, c_bank, delta_eff=0.4, beta2=0.5, shrinkage_mode="fixed", eta1=0.10, tau0=0.10
    )
    rel_err = float(np.linalg.norm(res_fix["cov_t1_v25"] - cov_legacy_ref) / np.linalg.norm(cov_legacy_ref))
    assert rel_err < 1e-14
    assert res_fix["eta1_eff"] == 0.10 and res_fix["tau0_eff"] == 0.10

    res_raw = compute_invariant_v25_t1_cov(
        e_act, g_act, w_act, c_exp, c_bank, delta_eff=0.4, beta2=0.5, shrinkage_mode="raw"
    )
    rel_raw = float(np.linalg.norm(res_raw["cov_t1_v25"] - (cov_raw_ref + c_bank)) / np.linalg.norm(cov_raw_ref + c_bank))
    assert rel_raw < 1e-14
    assert res_raw["eta1_eff"] == 0.0 and res_raw["tau0_eff"] == 0.0


def test_rank_aware_beats_raw_and_unmodified_oas_on_spiked_mc() -> None:
    """Verify rank_aware_neff strictly improves NLL over both raw and unmodified OAS on spiked high-D MC."""
    rng = np.random.default_rng(9001)
    d, ne = 242, 2
    ev_true = np.full(d, 0.08 * 0.5, dtype=np.float64)
    spikes = np.geomspace(1.0, 0.08, 5)
    ev_true[:5] += spikes / spikes.sum() * (0.92 * 0.5 * d)
    sq_true = np.sqrt(ev_true)
    tr_tot = float(np.sum(1.0 + ev_true))

    nlls = {m: [] for m in ("raw", "oas", "rank_aware_neff")}
    for _ in range(40):
        x_mat = rng.standard_normal((ne, d)) * sq_true[None, :]
        _, sv, vt = np.linalg.svd(x_mat / math.sqrt(float(ne)), full_matrices=False)
        s_nz = sv * sv
        tr_s = float(np.sum(s_nz))
        tr_s2 = float(np.sum(s_nz * s_nz))
        mu = tr_s / float(d)
        v_sig_v = np.sum((vt * (1.0 + ev_true)[None, :]) * vt, axis=1)
        for m in nlls:
            sh = compute_rank_aware_t1_shrinkage(dim=d, tr_s_white=tr_s, tr_s2_white=tr_s2, n_eff=float(ne), shrinkage_mode=m)
            a = 1.0 + sh.eta1_eff * mu + (sh.tau0_eff ** 2) * mu
            lt = a + (1.0 - sh.eta1_eff) * s_nz
            nlls[m].append(0.5 * (tr_tot / a + float(np.sum((1.0 / lt - 1.0 / a) * v_sig_v)) + (d - s_nz.size) * math.log(a) + float(np.sum(np.log(lt)))))

    assert float(np.mean(nlls["rank_aware_neff"])) < float(np.mean(nlls["raw"])) - 1.5
    assert float(np.mean(nlls["rank_aware_neff"])) < float(np.mean(nlls["oas"]))


def test_nuisance_projector_explicit_vs_opaque_parity_full_and_rank_deficient() -> None:
    """Verify explicit (I - J_nuis K_{nu,ref}) == opaque C_ref(C_ref + C_syst)^{-1} to < 1e-12 (full & rank-def)."""
    rng = np.random.default_rng(2026)

    # 1. Full-rank SPD C_ref
    d, k = 40, 12
    a = rng.standard_normal((d, d)) * 0.2
    c_ref_spd = 0.5 * ((a @ a.T + 0.5 * np.eye(d)) + (a @ a.T + 0.5 * np.eye(d)).T)
    j_nuis = rng.standard_normal((d, k)) * 0.8
    c_syst = j_nuis @ j_nuis.T

    pr_exp = build_exposure_invariant_nuisance_projector(c_ref_spd, j_nuis=j_nuis)
    pr_opq = build_exposure_invariant_nuisance_projector(c_ref_spd, c_syst=c_syst)
    p_dense = c_ref_spd @ np.linalg.inv(c_ref_spd + c_syst)

    assert pr_exp.mode == "explicit_j_nuis" and pr_opq.mode == "opaque_c_syst"
    assert pr_exp.rank_c_ref == d and pr_opq.rank_c_ref == d
    assert float(np.linalg.norm(pr_exp.p_prof - pr_opq.p_prof) / np.linalg.norm(pr_exp.p_prof)) < 1e-12
    assert float(np.linalg.norm(pr_exp.p_prof - p_dense) / np.linalg.norm(p_dense)) < 1e-12
    assert float(np.linalg.norm(pr_opq.p_prof - p_dense) / np.linalg.norm(p_dense)) < 1e-12

    # 2. Rank-deficient shape-like C_ref (rank = d - 3, J_nuis has components in both range and kernel!)
    q_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    ev_rd = np.concatenate([np.zeros(3), np.geomspace(1e-3, 1.0, d - 3)])
    c_ref_rd = 0.5 * ((q_mat @ np.diag(ev_rd) @ q_mat.T) + (q_mat @ np.diag(ev_rd) @ q_mat.T).T)
    pr_rd_exp = build_exposure_invariant_nuisance_projector(c_ref_rd, j_nuis=j_nuis)
    pr_rd_opq = build_exposure_invariant_nuisance_projector(c_ref_rd, c_syst=c_syst)

    assert pr_rd_exp.rank_c_ref == d - 3 and pr_rd_opq.rank_c_ref == d - 3
    err_rd = float(np.linalg.norm(pr_rd_exp.p_prof - pr_rd_opq.p_prof) / np.linalg.norm(pr_rd_exp.p_prof))
    assert err_rd < 1e-11, f"Rank-deficient explicit-vs-opaque parity failed: {err_rd}"


def test_run_exposure_invariant_ood_gate_synthetic_opaque_vs_explicit() -> None:
    """Verify run_exposure_invariant_v25_ood_gate returns identical outputs (< 1e-12) for explicit vs opaque paths."""
    rng = np.random.default_rng(555)
    d, k = 20, 5
    c_ref = np.diag(np.linspace(0.01, 0.05, d))
    j_nuis = rng.standard_normal((d, k)) * 0.4
    c_syst = j_nuis @ j_nuis.T
    c_stat = 0.02 * np.eye(d)
    c_tot = c_stat + c_syst
    block_ops = [
        ("B0", np.eye(d)[:10, :], np.linalg.inv(c_ref[:10, :10]), 10),
        ("B1", np.eye(d)[10:, :], np.linalg.inv(c_ref[10:, 10:]), 10),
    ]
    r_obs = rng.standard_normal(d) * 0.5
    res_exp = run_exposure_invariant_v25_ood_gate(
        r_obs, c_tot, c_ref, block_ops, j_nuis=j_nuis, n_boot=64, seed=99, return_projector=True
    )
    res_opq = run_exposure_invariant_v25_ood_gate(
        r_obs, c_tot, c_ref, block_ops, c_syst=c_syst, n_boot=64, seed=99, return_projector=True
    )
    assert float(np.linalg.norm(res_exp["p_prof"] - res_opq["p_prof"])) < 1e-12
    assert abs(res_exp["d_phys"] - res_opq["d_phys"]) < 1e-12
    assert abs(res_exp["delta_eff"] - res_opq["delta_eff"]) < 1e-12


# ===========================================================================
# Promoted from test_track4_lora_and_confirm.py
# ===========================================================================


def _populate_nonzero_lora(mod: nn.Module, *, seed: int = 123, scale: float = 0.08) -> None:
    """Fill all attached LoRA (A, B) weights with deterministic non-zero values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in mod.modules():
            ad = getattr(m, "lora_ad", None)
            if ad is not None:
                ad.A.copy_(torch.randn(ad.A.shape, generator=g, dtype=ad.A.dtype) * scale)
                ad.B.copy_(torch.randn(ad.B.shape, generator=g, dtype=ad.B.dtype) * scale)




def test_expanded_v2_multichan_context_initial_encoder_out_proj_parity():
    """Verify real MultiKinematicsContext.initial_encoder out_proj LoRA parity < 1e-5."""
    torch.manual_seed(31)
    ctx = MultiKinematicsContext({"pdg": list(range(32))}, width=32, heads=4, layers=2).eval()
    _, ctx_handles, attached = inject_rms_fixed_lora(
        ctx, rank=4, alpha=4.0, exclude_substrings=resolve_lora_exclude_substrings("expanded_v2")
    )
    assert "initial_encoder.layers.0.self_attn.out_proj" in attached
    assert "initial_encoder.layers.1.self_attn.out_proj" in attached

    x = torch.randn(5, 3, 32)
    with torch.no_grad():
        y_base = ctx.initial_encoder(x).clone()
    _populate_nonzero_lora(ctx, seed=303, scale=0.12)
    with torch.no_grad():
        y_hook = ctx.initial_encoder(x)
    assert float((y_hook - y_base).abs().max().item()) > 1e-2
    merge_and_strip_lora(ctx, ctx_handles)
    with torch.no_grad():
        y_merged = ctx.initial_encoder(x)
    assert float((y_hook - y_merged).abs().max().item()) < 1e-5


def test_lora_checkpoint_backwards_compat_standard_v1_and_expanded_v2():
    """Verify automatic loading for legacy standard_v1 (unstamped) and Track 4 expanded_v2 checkpoints."""
    torch.manual_seed(55)
    d = 32

    class _PairC(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
            self.tr = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
            self.head = nn.Linear(d, d)
            self.rate_head = nn.Linear(d, d)
            self.zp_map = nn.Linear(d, d)

    class _PairK(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Linear(d, d)
            self.xi_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
            self.q_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
            self.out_proj = nn.Linear(d, d)
            self.zp_inj = nn.Linear(d, d)

    base_c = _PairC().eval()
    base_k = _PairK().eval()
    x = torch.randn(4, 3, d)

    # --- Case A: Legacy unstamped standard_v1 checkpoint (no lora_profile / lora_exclude_substrings!) ---
    c_v1 = copy.deepcopy(base_c)
    k_v1 = copy.deepcopy(base_k)
    _, c_v1_h, c_v1_names = inject_rms_fixed_lora(
        c_v1, rank=4, alpha=4.0, exclude_substrings=LORA_EXCLUDE_STANDARD_V1 + ("rate_head",)
    )
    _, k_v1_h, k_v1_names = inject_rms_fixed_lora(k_v1, rank=4, alpha=4.0, exclude_substrings=LORA_EXCLUDE_STANDARD_V1)
    assert "tr.layers.0.self_attn.out_proj" not in c_v1_names
    assert "xi_head.0" not in k_v1_names and "q_head.0" not in k_v1_names and "out_proj" not in k_v1_names
    _populate_nonzero_lora(c_v1, seed=11, scale=0.1)
    _populate_nonzero_lora(k_v1, seed=12, scale=0.1)

    legacy_ckpt = {
        "meta": stamp_lora_metadata(
            {
                "lora_rank": 4,
                "lora_alpha": 4.0,
                "c_lora_layers": c_v1_names,
                "k_lora_layers": k_v1_names,
            },
            rms_fix=True,
        ),
        "ema": {"c_lora": lora_state_dict(c_v1), "k_lora": lora_state_dict(k_v1)},
    }
    spec_v1 = resolve_lora_checkpoint_spec(legacy_ckpt["meta"], legacy_ckpt["ema"]["c_lora"], module_key="c")
    assert spec_v1["lora_profile"] == "standard_v1"
    assert "out_proj" in spec_v1["exclude_substrings"]
    assert "rate_head" in spec_v1["exclude_substrings"]

    merge_and_strip_lora(c_v1, c_v1_h)
    merge_and_strip_lora(k_v1, k_v1_h)

    c_load_v1 = copy.deepcopy(base_c)
    k_load_v1 = copy.deepcopy(base_k)
    info_v1 = load_lora_checkpoint_into_models(c_load_v1, k_load_v1, legacy_ckpt, which="ema", merge=True)
    assert info_v1["lora_profile"] == "standard_v1"
    assert torch.allclose(c_load_v1.head.weight, c_v1.head.weight, atol=1e-6)
    assert torch.allclose(c_load_v1.tr.layers[0].self_attn.out_proj.weight, base_c.tr.layers[0].self_attn.out_proj.weight)
    assert torch.allclose(k_load_v1.body.weight, k_v1.body.weight, atol=1e-6)
    assert torch.allclose(k_load_v1.xi_head[0].weight, base_k.xi_head[0].weight)

    # Also test legacy standard_v1 WITHOUT c_lora_layers / k_lora_layers metadata (pure weight-key inference!)
    legacy_minimal = {
        "meta": {"lora_rms_fix_version": LORA_RMS_FIX_VERSION, "lora_rank": 4, "lora_alpha": 4.0},
        "ema": legacy_ckpt["ema"],
    }
    c_load_min = copy.deepcopy(base_c)
    k_load_min = copy.deepcopy(base_k)
    load_lora_checkpoint_into_models(c_load_min, k_load_min, legacy_minimal, which="ema", merge=True)
    assert torch.allclose(c_load_min.head.weight, c_v1.head.weight, atol=1e-6)
    assert torch.allclose(k_load_min.body.weight, k_v1.body.weight, atol=1e-6)

    # --- Case B: Track 4 expanded_v2 stamped checkpoint ---
    c_v2 = copy.deepcopy(base_c)
    k_v2 = copy.deepcopy(base_k)
    c_excl_v2 = resolve_lora_exclude_substrings("expanded_v2", exclude_rate_head=True)
    k_excl_v2 = resolve_lora_exclude_substrings("expanded_v2", exclude_rate_head=False)
    _, _, c_v2_names = inject_rms_fixed_lora(c_v2, rank=4, alpha=4.0, exclude_substrings=c_excl_v2)
    _, _, k_v2_names = inject_rms_fixed_lora(k_v2, rank=4, alpha=4.0, exclude_substrings=k_excl_v2)
    assert "tr.layers.0.self_attn.out_proj" in c_v2_names
    assert "xi_head.0" in k_v2_names and "q_head.0" in k_v2_names and "out_proj" in k_v2_names
    _populate_nonzero_lora(c_v2, seed=21, scale=0.1)
    _populate_nonzero_lora(k_v2, seed=22, scale=0.1)

    v2_ckpt = {
        "meta": stamp_lora_metadata(
            {
                "lora_rank": 4,
                "lora_alpha": 4.0,
                "c_lora_exclude_substrings": list(c_excl_v2),
                "k_lora_exclude_substrings": list(k_excl_v2),
                "c_lora_layers": c_v2_names,
                "k_lora_layers": k_v2_names,
            },
            rms_fix=True,
            lora_profile="expanded_v2",
            lora_exclude_substrings=c_excl_v2,
        ),
        "ema": {"c_lora": lora_state_dict(c_v2), "k_lora": lora_state_dict(k_v2)},
    }
    assert v2_ckpt["meta"]["lora_profile"] == "expanded_v2"
    assert v2_ckpt["meta"]["lora_exclude_substrings"] == list(c_excl_v2)

    with torch.no_grad():
        y_c_v2_hook = c_v2.head(c_v2.tr(x))
        y_k_v2_hook = k_v2.out_proj(k_v2.body(x)) + k_v2.xi_head(x)[..., :1].sum() + k_v2.q_head(x)[..., :1].sum()

    c_load_v2 = copy.deepcopy(base_c)
    k_load_v2 = copy.deepcopy(base_k)
    info_v2 = load_lora_checkpoint_into_models(c_load_v2, k_load_v2, v2_ckpt, which="ema", merge=True)
    assert info_v2["lora_profile"] == "expanded_v2"
    with torch.no_grad():
        y_c_v2_loaded = c_load_v2.head(c_load_v2.tr(x))
        y_k_v2_loaded = (
            k_load_v2.out_proj(k_load_v2.body(x))
            + k_load_v2.xi_head(x)[..., :1].sum()
            + k_load_v2.q_head(x)[..., :1].sum()
        )
    assert float((y_c_v2_hook - y_c_v2_loaded).abs().max().item()) < 1e-5
    assert float((y_k_v2_hook - y_k_v2_loaded).abs().max().item()) < 1e-5
    # out_proj and xi_head weights actually changed vs base!
    assert not torch.allclose(c_load_v2.tr.layers[0].self_attn.out_proj.weight, base_c.tr.layers[0].self_attn.out_proj.weight)
    assert not torch.allclose(k_load_v2.xi_head[0].weight, base_k.xi_head[0].weight)
    # rate_head stayed frozen
    assert torch.allclose(c_load_v2.rate_head.weight, base_c.rate_head.weight)

    # --- Case C: Unfixed legacy checkpoint (version 0) is rejected under strict_rms_fix=True ---
    bad_ckpt = copy.deepcopy(legacy_ckpt)
    bad_ckpt["meta"]["lora_rms_fix_version"] = 0
    with pytest.raises(RuntimeError):
        load_lora_checkpoint_into_models(
            copy.deepcopy(base_c), copy.deepcopy(base_k), bad_ckpt, which="ema", merge=True, strict_rms_fix=True
        )


def test_shared_zmap_label_map_alias_exclusion_and_legacy_zero_b_loading():
    """Verify #36/#37 fix: fresh runs exclude c.label_map AND legacy checkpoints with zero-B zp_map.dial.0 load cleanly."""
    torch.manual_seed(88)
    d = 32

    class _SharedZMap(nn.Module):
        def __init__(self):
            super().__init__()
            self.dial = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    class _SharedC(nn.Module):
        def __init__(self, zmap: nn.Module):
            super().__init__()
            self.label_map = zmap
            self.head = nn.Linear(d, d)
            self.rate_head = nn.Linear(d, d)

    class _SharedK(nn.Module):
        def __init__(self, zmap: nn.Module):
            super().__init__()
            self.zp_map = zmap
            self.body = nn.Linear(d, d)
            self.xi_head = nn.Linear(d, d)

    # 1. Fresh standard_v1 & expanded_v2 runs MUST exclude BOTH label_map and zp_map!
    for prof in ("standard_v1", "expanded_v2"):
        excl = resolve_lora_exclude_substrings(prof, exclude_rate_head=True)
        assert "label_map" in excl and "zp_map" in excl
        zm = _SharedZMap().eval()
        cm = _SharedC(zm).eval()
        km = _SharedK(zm).eval()
        _, ch, c_names = inject_rms_fixed_lora(cm, rank=4, alpha=4.0, lora_profile=prof, exclude_rate_head=True)
        _, kh, k_names = inject_rms_fixed_lora(km, rank=4, alpha=4.0, lora_profile=prof, exclude_rate_head=False)
        assert all("label_map" not in n for n in c_names)
        assert all("zp_map" not in n for n in k_names)
        assert not hasattr(zm.dial[0], "lora_ad")
        assert all("zp_map" not in k and "label_map" not in k for k in lora_state_dict(km))
        merge_and_strip_lora(cm, ch)
        merge_and_strip_lora(km, kh)

    # 2. Reproduce exact legacy Track 2 / live t4_v2_lora shared-zmap checkpoint artifact:
    #    c_lora_layers includes label_map.dial.0 (with B == 0.0), k_lora_layers omits zp_map.dial.0,
    #    and k_lora state_dict contains aliased zp_map.dial.0.lora_ad.{A,B} with B == 0.0!
    zm_src = _SharedZMap().eval()
    c_src = _SharedC(zm_src).eval()
    k_src = _SharedK(zm_src).eval()
    zm_w0 = zm_src.dial[0].weight.detach().clone()

    # Simulate old exclusion tuple (missing "label_map") that attached lora_ad to c.label_map.dial.0
    _, ch_old, c_names_old = inject_rms_fixed_lora(
        c_src, rank=4, alpha=4.0, exclude_substrings=("zp_map", "zp_inj", "out_proj", "xi_head", "q_head", "rate_head")
    )
    _, kh_old, k_names_old = inject_rms_fixed_lora(
        k_src, rank=4, alpha=4.0, exclude_substrings=("zp_map", "zp_inj", "out_proj", "xi_head", "q_head")
    )
    assert "label_map.dial.0" in c_names_old
    assert "zp_map.dial.0" not in k_names_old

    # Train real layers (head, body) with non-zero weights while keeping shared zmap.dial.0 B == 0.0
    _populate_nonzero_lora(c_src, seed=701, scale=0.12)
    _populate_nonzero_lora(k_src, seed=702, scale=0.12)
    with torch.no_grad():
        zm_src.dial[0].lora_ad.B.zero_()
        zm_src.dial[2].lora_ad.B.zero_()

    c_sd_legacy = lora_state_dict(c_src)
    k_sd_legacy = lora_state_dict(k_src)
    assert "zp_map.dial.0.lora_ad.B" in k_sd_legacy
    assert float(k_sd_legacy["zp_map.dial.0.lora_ad.B"].abs().max().item()) == 0.0

    legacy_alias_ckpt = {
        "meta": stamp_lora_metadata(
            {
                "lora_rank": 4,
                "lora_alpha": 4.0,
                "c_lora_layers": c_names_old,
                "k_lora_layers": k_names_old,
            },
            rms_fix=True,
        ),
        "ema": {"c_lora": c_sd_legacy, "k_lora": k_sd_legacy},
    }

    # Reference merged weights on source
    c_head_base = c_src.head.weight.detach().clone()
    k_body_base = k_src.body.weight.detach().clone()
    merge_and_strip_lora(c_src, ch_old)
    merge_and_strip_lora(k_src, kh_old)
    c_head_expected = c_src.head.weight.detach().clone()
    k_body_expected = k_src.body.weight.detach().clone()
    assert not torch.allclose(c_head_expected, c_head_base)
    assert not torch.allclose(k_body_expected, k_body_base)

    # Load into fresh shared-(c, k) models in BOTH merge=True AND merge=False modes!
    for do_merge in (True, False):
        zm_dst = _SharedZMap().eval()
        zm_dst.load_state_dict(zm_src.state_dict())
        c_dst = _SharedC(zm_dst).eval()
        k_dst = _SharedK(zm_dst).eval()
        with torch.no_grad():
            c_dst.head.weight.copy_(c_head_base)
            k_dst.body.weight.copy_(k_body_base)
        with pytest.warns(RuntimeWarning, match="zero-B aliased zmap"):
            info = load_lora_checkpoint_into_models(c_dst, k_dst, legacy_alias_ckpt, which="ema", merge=do_merge)
        assert "zp_map.dial.0" in info["k_dropped_zero_aliases"]
        assert "label_map.dial.0" in info["c_dropped_zero_aliases"]
        assert not hasattr(zm_dst.dial[0], "lora_ad")
        assert torch.allclose(zm_dst.dial[0].weight, zm_w0, atol=0.0)
        if not do_merge:
            merge_and_strip_lora(c_dst, info["c_handles"])
            merge_and_strip_lora(k_dst, info["k_handles"])
        assert torch.allclose(c_dst.head.weight, c_head_expected, atol=1e-6)
        assert torch.allclose(k_dst.body.weight, k_body_expected, atol=1e-6)

    # 3. Non-zero B on zp_map.dial.0 MUST STILL raise RuntimeError (never silently drop real weights!)
    bad_nonzero_b = copy.deepcopy(legacy_alias_ckpt)
    bad_nonzero_b["ema"]["k_lora"]["zp_map.dial.0.lora_ad.B"].fill_(0.05)
    zm_bad = _SharedZMap().eval()
    with pytest.raises(RuntimeError, match="disagrees with state_dict adapter keys"):
        load_lora_checkpoint_into_models(_SharedC(zm_bad), _SharedK(zm_bad), bad_nonzero_b, which="ema", merge=True)

    # 4. Non-zmap extra layer (even with B == 0.0!) MUST STILL raise RuntimeError!
    bad_other_layer = copy.deepcopy(legacy_alias_ckpt)
    bad_other_layer["ema"]["k_lora"]["xi_head.lora_ad.A"] = torch.zeros(4, d)
    bad_other_layer["ema"]["k_lora"]["xi_head.lora_ad.B"] = torch.zeros(d, 4)
    zm_bad2 = _SharedZMap().eval()
    with pytest.raises(RuntimeError, match="disagrees with state_dict adapter keys"):
        load_lora_checkpoint_into_models(_SharedC(zm_bad2), _SharedK(zm_bad2), bad_other_layer, which="ema", merge=True)


# ===========================================================================
# Promoted from test_track5b_cross_nucleus.py
# ===========================================================================


@pytest.fixture(scope="module")
def real_data_stack():
    if not HAVE_REAL_DATA:
        pytest.skip("Real MicroBooNE / T2K / MINERvA target files not present locally")
    op_2609 = MicroBooNE260940237Operator(DATA_2609_DIR / "bin_definitions.json")
    with np.load(TARGETS_2609_DIR / "uboone_2609_40237_rs_full.npz", allow_pickle=True) as _zf:
        z_full = {k: _zf[k] for k in _zf.files}
    ev2402 = MicroBooNE240219216Evaluator.load(EXT_2402_DIR)
    ev_t2k = T2KND280STVEvaluator.load(T2K_DIR, variant="unregularized", e_min_support=0.2, e_max_support=9.0)
    ev_min = MINERvALESTVEvaluator.load(MINERVA_DIR, release_variant="prd101_updated", e_min_support=0.2, e_max_support=9.0)
    flux_bnb = BNBFluxSpectrum.from_txt(BNB_FLUX_TXT)
    e_mid_bnb = 0.5 * (flux_bnb.e_lo + flux_bnb.e_hi)
    mask_bnb = (e_mid_bnb >= 0.2) & (e_mid_bnb < 9.0)
    return {
        "op_2609": op_2609,
        "z_full": z_full,
        "ev2402": ev2402,
        "ev_t2k": ev_t2k,
        "ev_min": ev_min,
        "e_mid_bnb": e_mid_bnb[mask_bnb],
    }






def test_dual_nucleus_disjoint_p0_audit_bank() -> None:
    rng = np.random.default_rng(20261204)
    n_ar, n_c = 1024, 768
    lp0_ar = rng.normal(-40.0, 2.5, size=n_ar)
    lp0_t2k = rng.normal(-35.0, 2.0, size=n_c)
    lp0_min = rng.normal(-38.0, 2.2, size=n_c)
    ok_ar = np.ones(n_ar, dtype=bool)
    ok_c = np.ones(n_c, dtype=bool)

    bank = DualNucleusDisjointP0AuditBank(
        ar40_seed=111,
        ar40_geo=[],
        ar40_logp0=lp0_ar,
        ar40_ok0=ok_ar,
        c12_banks={
            "t2k": {"seed": 222, "geo": [], "logp0": lp0_t2k, "ok0": ok_c},
            "minerva": {"seed": 333, "geo": [], "logp0": lp0_min, "ok0": ok_c},
        },
        lam_kl_ar40=100.0,
        lam_kl_c12=100.0,
    )

    # Exact 0 KL and ESS = 1 at p_0, and invariant to constant logp shifts
    rec0 = bank.evaluate_from_logps(
        ar40_logp=lp0_ar + 3.7,
        ar40_ok=ok_ar,
        ar40_kl_anchor=0.0,
        c12_logps={
            "t2k": (lp0_t2k - 2.1, ok_c, 0.0),
            "minerva": (lp0_min + 0.9, ok_c, 0.0),
        },
        round_idx=0,
        global_step=0,
    )
    assert rec0["ar40"]["kl_base_audit"] == pytest.approx(0.0, abs=1e-12)
    assert rec0["ar40"]["ess_base_audit"] == pytest.approx(1.0, abs=1e-12)
    assert rec0["c12"]["kl_base_audit"] == pytest.approx(0.0, abs=1e-12)
    assert rec0["c12"]["ess_base_audit_min"] == pytest.approx(1.0, abs=1e-12)
    assert rec0["combined"]["weighted_kl_audit"] == pytest.approx(0.0, abs=1e-12)

    # Independent Ar40-only drift leaves C12 KL == 0
    drift_ar = rng.normal(0.0, 0.45, size=n_ar)
    rec1 = bank.evaluate_from_logps(
        ar40_logp=lp0_ar + drift_ar,
        ar40_ok=ok_ar,
        ar40_kl_anchor=0.05,
        c12_logps={
            "t2k": (lp0_t2k, ok_c, 0.0),
            "minerva": (lp0_min, ok_c, 0.0),
        },
        round_idx=1,
        global_step=10,
    )
    assert rec1["ar40"]["kl_base_audit"] > 0.05
    assert rec1["ar40"]["ess_base_audit"] < 0.95
    assert rec1["c12"]["kl_base_audit"] == pytest.approx(0.0, abs=1e-12)
    assert rec1["c12"]["ess_base_audit_min"] == pytest.approx(1.0, abs=1e-12)

    # Independent C12-only drift (final evaluation) leaves Ar40 KL == 0
    drift_c = rng.normal(0.0, 0.35, size=n_c)
    rec2 = bank.evaluate_from_logps(
        ar40_logp=lp0_ar,
        ar40_ok=ok_ar,
        ar40_kl_anchor=0.0,
        c12_logps={
            "t2k": (lp0_t2k + drift_c, ok_c, 0.03),
            "minerva": (lp0_min, ok_c, 0.0),
        },
        round_idx=None,
        global_step=20,
        is_final=True,
    )
    assert rec2["ar40"]["kl_base_audit"] == pytest.approx(0.0, abs=1e-12)
    assert rec2["c12"]["per_experiment"]["t2k"]["kl_base_audit"] > 0.02
    assert rec2["c12"]["per_experiment"]["minerva"]["kl_base_audit"] == pytest.approx(0.0, abs=1e-12)
    assert rec2["combined"]["min_ess_audit"] == pytest.approx(rec2["c12"]["per_experiment"]["t2k"]["ess_base_audit"])

    sd = bank.to_summary_dict()
    assert sd["ar40_final_kl_audit"] == pytest.approx(0.0, abs=1e-12)
    assert sd["c12_final_kl_audit_mean"] > 0.01
    assert len(sd["per_round"]) == 2


def test_c12_log_spline_and_per_nucleus_isolation() -> None:
    # Strict 9-10 GeV exclusion enforced
    with pytest.raises(ValueError, match="9-10 GeV"):
        C12LogSplineRateShift(e_lo_gev=0.2, e_hi_gev=9.5, n_knots=5)

    # Works seamlessly on both e_lo=0.20 and Stream A e_lo=0.11
    for e_lo in (0.20, 0.11):
        spl = C12LogSplineRateShift(e_lo_gev=e_lo, e_hi_gev=9.0, n_knots=5, norm_prior_sd=0.25, shape_prior_sd=0.08)
        e_grid = np.linspace(e_lo + 0.02, 8.8, 40)
        b_mat = spl.eval_basis(e_grid)
        assert b_mat.shape == (40, 5)
        np.testing.assert_allclose(b_mat[:, 0], 1.0, atol=1e-12)

        # Zero at theta = 0
        delta0, _ = spl.eval_delta_and_basis(e_grid, np.zeros(5))
        np.testing.assert_allclose(delta0, 0.0, atol=1e-15)

        # Finite-difference check of prior_penalty_and_grad
        th = np.array([0.12, -0.05, 0.04, -0.02, 0.03], dtype=np.float64)
        pen, grad, prec = spl.prior_penalty_and_grad(th)
        eps = 1e-6
        grad_fd = np.zeros_like(th)
        for j in range(5):
            tp, tm = th.copy(), th.copy()
            tp[j] += eps
            tm[j] -= eps
            grad_fd[j] = (spl.prior_penalty_and_grad(tp)[0] - spl.prior_penalty_and_grad(tm)[0]) / (2.0 * eps)
        np.testing.assert_allclose(grad, grad_fd, rtol=1e-7, atol=1e-9)
        assert np.all(np.linalg.eigvalsh(prec) > 0.0)

        # lock_norm_offset=True suppresses normalization column
        spl_lock = C12LogSplineRateShift(e_lo_gev=e_lo, e_hi_gev=9.0, n_knots=5, lock_norm_offset=True)
        np.testing.assert_allclose(spl_lock.eval_basis(e_grid)[:, 0], 0.0, atol=1e-15)

    # Per-nucleus Jacobian & score isolation across all 3 rate_shift_modes
    rng = np.random.default_rng(123)
    s_z = rng.normal(size=(16, 16))
    s_ar = rng.normal(size=(16, 5))
    s_c12 = rng.normal(size=(16, 5))

    cfg_pn = PerNucleusRateConfig(z_dim=16, k_ar40=5, k_c12=5, rate_shift_mode="per_nucleus_spline")
    assert cfg_pn.d_xi == 26
    ar_emb = cfg_pn.embed_ar40_scores(s_z, s_ar)
    c12_emb = cfg_pn.embed_c12_scores(s_z, s_c12=s_c12)
    # Exact zero cross-nucleus leakage (< 1e-15)
    assert float(np.max(np.abs(ar_emb[:, cfg_pn.slice_c12]))) == 0.0
    assert float(np.max(np.abs(c12_emb[:, cfg_pn.slice_ar40]))) == 0.0

    cfg_sh = PerNucleusRateConfig(z_dim=16, k_ar40=5, k_c12=0, rate_shift_mode="shared_z_native_c12")
    c12_sh = cfg_sh.embed_c12_scores(s_z)
    assert float(np.max(np.abs(c12_sh[:, cfg_sh.slice_ar40]))) == 0.0

    # compute_c12_rate_delta_and_basis exact isolation check
    spl = C12LogSplineRateShift(e_lo_gev=0.2, e_hi_gev=9.0, n_knots=5)
    e_g = np.linspace(0.3, 6.0, 25)
    th_ar_nonzero = np.array([0.4, -0.2, 0.1, 0.05, -0.08])
    th_c12_zero = np.zeros(5)
    out_pn = compute_c12_rate_delta_and_basis(
        e_g, rate_shift_mode="per_nucleus_spline", c12_spline=spl, theta_rate_c12=th_c12_zero, theta_rate_ar40=th_ar_nonzero
    )
    # Non-zero theta_rate_ar40 MUST NOT affect C12 in per_nucleus_spline mode!
    np.testing.assert_allclose(out_pn["delta_c12_b"], 0.0, atol=1e-15)
    assert out_pn["basis_carried_ar40"].shape == (25, 0)
    assert out_pn["basis_c12"].shape == (25, 5)
















# ===========================================================================
# Promoted from test_zprime_screen_bma.py
# ===========================================================================


def _load_real_w11_fisher():
    if FISHER_100K_NPZ.exists():
        fb = np.load(FISHER_100K_NPZ, allow_pickle=True)
        labels = [str(x) for x in fb["labels"]]
        families = [str(x) for x in fb["families"]]
        z_worlds = np.asarray(fb["Z_worlds"], dtype=np.float64)
        ch_list = [str(x) for x in fb["channels"]]
        f_ar40 = np.asarray(fb["F_total"][ch_list.index("nu14_Ar40")], dtype=np.float64)
    else:
        rng = np.random.default_rng(20261201)
        labels = [
            "GENIE / ours-G18_10a_02_11a-bank / G18_10a_02_11a",
            "GENIE / ours-G18_10a_02_11a-bank / G18_10a_no_res",
            "GENIE / 3.2.0 / G18_10a_NUISANCE",
            "GENIE / 3.2.0 / G18_10b_NUISANCE",
            "GENIE / 3.2.0 / G18_10c_NUISANCE",
            "GENIE / 3.2.0 / CRPA21_04a",
            "NEUT / 5.8.0 / default",
            "NEUT / 5.8.0 / DCC",
            "NuWro / 19.02.2 / default",
            "NuWro / 25.3.1 / default",
            "GiBUU / 2025 / default",
        ]
        families = [
            "GENIE",
            "GENIE",
            "GENIE",
            "GENIE",
            "GENIE",
            "GENIE",
            "NEUT",
            "NEUT",
            "NuWro",
            "NuWro",
            "GiBUU",
        ]
        f_ar40 = np.eye(16, dtype=np.float64)
        z_worlds = np.zeros((11, 16), dtype=np.float64)
        # Cluster siblings (W00/W01/W05 near W02; W07 near W06; W09 near W08), keep families & G18_10b/c far apart
        w02 = rng.normal(scale=0.3, size=16)
        w02 = w02 / np.linalg.norm(w02) * 3.0
        z_worlds[2] = w02
        z_worlds[0] = w02 + rng.normal(scale=0.10, size=16)
        z_worlds[1] = w02 + rng.normal(scale=0.12, size=16)
        z_worlds[5] = w02 + rng.normal(scale=0.14, size=16)
        for idx, axis in ((3, 0), (4, 1), (6, 2), (8, 4), (10, 6)):
            v = rng.normal(scale=0.25, size=16)
            v[axis] += 3.5
            z_worlds[idx] = v
        z_worlds[7] = z_worlds[6] + rng.normal(scale=0.10, size=16)
        z_worlds[9] = z_worlds[8] + rng.normal(scale=0.10, size=16)
    z_wh, w_wh, _ = whiten_zmap_embeddings_by_fisher(z_worlds, [f_ar40], channel_weights=[1.0])
    return z_worlds, z_wh, w_wh, labels, families, f_ar40


def _make_synthetic_stream_a_w16(seed: int = 20261204):
    """Build a synthetic Stream A W=16 world bank (e_lo=0.11 GeV) spanning 4 distinct families + new tunes."""
    rng = np.random.default_rng(seed)
    d_z = 16
    labels = [
        "GENIE / ours-G18_10a_02_11a-bank / G18_10a_02_11a",
        "GENIE / ours-G18_10a_02_11a-bank / G18_10a_no_res",
        "GENIE / 3.2.0 / G18_10a_NUISANCE",
        "GENIE / 3.2.0 / G18_10b_NUISANCE",
        "GENIE / 3.2.0 / G18_10c_NUISANCE",
        "GENIE / 3.2.0 / CRPA21_04a",
        "GENIE / 3.4.0 / AR23_20i_00_000",
        "GENIE / 3.4.0 / G21_11a_00_000_SuSAv2",
        "GENIE / 3.2.0 / G18_02a_00_000",
        "NEUT / 5.8.0 / default",
        "NEUT / 5.8.0 / DCC",
        "NEUT / 5.4.0 / Pittsburgh",
        "NuWro / 19.02.2 / LFG_RPA",
        "NuWro / 25.3.1 / default",
        "NuWro / 21.09 / NUWRO_SF",
        "GiBUU / 2025p1 / default",
    ]
    families = [infer_world_family(lbl) for lbl in labels]
    # Place distinct family anchors on a ~5.0-radius shell, with tight sibling perturbations
    anchors = {}
    for fam in ("GENIE", "NEUT", "NuWro", "GiBUU"):
        v = rng.standard_normal(d_z)
        anchors[fam] = 5.0 * v / np.linalg.norm(v)
    z_rows = []
    for i, fam in enumerate(families):
        if i in (0, 1, 2):
            # Tight G18_10a sibling cluster
            v = anchors["GENIE"] + 0.12 * rng.standard_normal(d_z)
        elif fam == "GENIE":
            v = anchors["GENIE"] + 1.4 * rng.standard_normal(d_z)
        elif fam == "NEUT":
            v = anchors["NEUT"] + (0.10 if i in (9, 10) else 0.9) * rng.standard_normal(d_z)
        elif fam == "NuWro":
            v = anchors["NuWro"] + (0.20 if i in (12, 13) else 1.1) * rng.standard_normal(d_z)
        else:
            v = anchors["GiBUU"].copy()
        r_target = rng.uniform(4.80, 5.25)
        z_rows.append(r_target * v / np.linalg.norm(v))
    z_worlds = np.stack(z_rows, axis=0)
    # SPD Fisher metric
    a = rng.standard_normal((d_z, d_z))
    f_ar40 = (a.T @ a) / d_z + 0.5 * np.eye(d_z)
    z_wh, _, _ = whiten_zmap_embeddings_by_fisher(z_worlds, [f_ar40], channel_weights=[1.0])
    return z_worlds, z_wh, labels, families, f_ar40


def test_1_spherical_bma_shell_radius_exactness_w11_and_w16() -> None:
    """Verify ||z_bma||_2 == r_bma = sum_w w_w ||z_w||_2 to <1e-13 on both W=11 and W=16."""
    z11, _, _, labels11, _, _ = _load_real_w11_fisher()
    w11 = np.array([0.05, 0.02, 0.14, 0.03, 0.01, 0.04, 0.01, 0.02, 0.08, 0.10, 0.50], dtype=np.float64)
    res11 = compute_spherical_bma_barycenter(z11, w11, labels=labels11)

    radii11 = np.linalg.norm(z11, axis=1)
    r_expected = float(np.dot(w11 / np.sum(w11), radii11))
    assert abs(res11.r_bma - r_expected) < 1e-14
    assert abs(np.linalg.norm(res11.z_bma) - res11.r_bma) < 1e-13
    assert abs(res11.z_bma_norm - res11.r_bma) < 1e-13
    # Multi-world barycenter pulls radially inward before rescaling -> scale strictly > 1.0
    assert res11.euclid_norm < res11.r_bma
    assert res11.radial_rescaling_factor > 1.0
    # Direction matches Euclidean barycenter exactly
    cos_sim = float(np.dot(res11.z_bma, res11.z_euclid) / (res11.z_bma_norm * res11.euclid_norm))
    assert abs(cos_sim - 1.0) < 1e-14

    # Invariance to positive rescaling of weights
    res11_scaled = compute_spherical_bma_barycenter(z11, 7.5 * w11, labels=labels11)
    assert np.allclose(res11_scaled.z_bma, res11.z_bma, atol=1e-14, rtol=1e-14)

    # Degenerate one-hot weight reproduces exact discrete world
    w_one = np.zeros(len(labels11), dtype=np.float64)
    w_one[10] = 1.0
    res_one = compute_spherical_bma_barycenter(z11, w_one, labels=labels11)
    assert np.allclose(res_one.z_bma, z11[10], atol=1e-13, rtol=1e-13)
    assert abs(res_one.radial_rescaling_factor - 1.0) < 1e-13

    # Exact antipodal cancellation must raise cleanly rather than returning NaN
    z_anti = np.array([[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="antipodal|degenerate|norm"):
        compute_spherical_bma_barycenter(z_anti, np.array([0.5, 0.5]))

    # Dynamic Stream A W=16 check
    z16, _, labels16, _, _ = _make_synthetic_stream_a_w16()
    rng = np.random.default_rng(16)
    w16 = rng.dirichlet(np.ones(16))
    res16 = compute_spherical_bma_barycenter(z16, w16, labels=labels16)
    assert res16.n_worlds == 16
    assert abs(np.linalg.norm(res16.z_bma) - float(np.dot(w16, np.linalg.norm(z16, axis=1)))) < 1e-13


def test_2_distinct_family_dedup_skips_w00_w02_siblings() -> None:
    """Verify select_distinct_family_starts skips near-duplicate siblings (W00/W01/W02, W06/W07, W08/W09)."""
    _, z_wh, _, labels, families, _ = _load_real_w11_fisher()

    # Scenario A: split_a_2402-like Stage-1 order where GENIE siblings W02, W00, W01 hold top-3 raw slots!
    scores_split_a = np.array(
        [
            415.0,  # W00 GENIE bank (sibling of W02!)
            428.0,  # W01 GENIE no_res (sibling of W02!)
            405.0,  # W02 GENIE G18_10a NUIS (#1)
            620.0,  # W03 GENIE G18_10b
            690.0,  # W04 GENIE G18_10c
            540.0,  # W05 GENIE CRPA21
            595.0,  # W06 NEUT default
            605.0,  # W07 NEUT DCC
            470.0,  # W08 NuWro 19.02
            485.0,  # W09 NuWro 25.3
            445.0,  # W10 GiBUU 2025
        ],
        dtype=np.float64,
    )
    sel_a = select_distinct_family_starts(
        scores_split_a, labels, top_k=3, families=families, z_worlds_white=z_wh
    )
    assert sel_a.selected_world_indices == (2, 10, 8)
    assert sel_a.selected_families == ("GENIE", "GiBUU", "NuWro")
    dec_by_w = {d["world_idx"]: d for d in sel_a.ranked_decisions}
    assert dec_by_w[0]["selected"] is False and "same_family_as:W02" in str(dec_by_w[0]["skip_reason"])
    assert dec_by_w[1]["selected"] is False and "same_family_as:W02" in str(dec_by_w[1]["skip_reason"])

    # Scenario B: full2609_2402-like order where W10 (#1), W02 (#2), W00 (#3), W09 (#4)
    scores_full = np.array(
        [520.0, 535.0, 510.0, 700.0, 740.0, 610.0, 630.0, 640.0, 560.0, 545.0, 480.0],
        dtype=np.float64,
    )
    sel_f = select_distinct_family_starts(
        scores_full, labels, top_k=3, families=families, z_worlds_white=z_wh
    )
    assert sel_f.selected_world_indices == (10, 2, 9)
    assert sel_f.selected_families == ("GiBUU", "GENIE", "NuWro")

    # Scenario C: pure Fisher-geometry dedup (zero string family labels!) STILL skips W00/W01 near W02 (d_F=0.70 < 0.9*ell)
    sel_fisher = select_distinct_family_starts(
        scores_split_a,
        [f"world_{i}" for i in range(len(labels))],
        top_k=3,
        families=None,
        z_worlds_white=z_wh,
        dedup_mode="fisher_only",
    )
    assert sel_fisher.selected_world_indices == (2, 10, 8)
    dec_f = {d["world_idx"]: d for d in sel_fisher.ranked_decisions}
    assert "near_fisher_sibling:W02" in str(dec_f[0]["skip_reason"])

    # Scenario D: Pass-2 fallback when top_k=5 > 4 coarse families picks a genuinely Fisher-distant 5th world (W03, d_F>=1.8)
    sel_5 = select_distinct_family_starts(
        scores_split_a, labels, top_k=5, families=families, z_worlds_white=z_wh, allow_fisher_fallback=True
    )
    assert len(sel_5.selected_world_indices) == 5
    assert set(sel_5.selected_world_indices[:4]) == {2, 10, 8, 6}
    assert sel_5.selected_world_indices[4] in (3, 4)  # G18_10b/c are >1.5 Fisher units from W02; W00/W01/W05 are <1.0!


@pytest.mark.parametrize("world_bank", ["w11_real", "w16_stream_a"])
def test_4_stage1_local_bma_weights_exact_parity_with_priors_and_dynamic_worlds(world_bank: str) -> None:
    """Verify compute_stage1_local_bma_weights matches priors.py exact_chi2_k200 to <1e-13 for W=11 & W=16."""
    if world_bank == "w11_real":
        z_worlds, z_wh, _, labels, _, _ = _load_real_w11_fisher()
    else:
        z_worlds, z_wh, labels, _, _ = _make_synthetic_stream_a_w16()
    n_w, d_z = z_worlds.shape

    rng = np.random.default_rng(404 + n_w)
    m_obs = 40
    a_m = rng.standard_normal((m_obs, m_obs))
    c_obs = (a_m.T @ a_m) / m_obs + 0.5 * np.eye(m_obs)
    m_wood = np.linalg.inv(c_obs)
    y_data = rng.standard_normal(m_obs)
    y_worlds = y_data[None, :] + rng.normal(0.0, 1.1, size=(n_w, m_obs))
    # Make two worlds closer to data and two worlds gross outliers
    y_worlds[0] = y_data + rng.normal(0.0, 0.35, size=m_obs)
    y_worlds[-1] = y_data + rng.normal(0.0, 0.30, size=m_obs)
    y_worlds[3] = y_data + rng.normal(0.0, 6.0, size=m_obs)

    # 1. Stage-1 helper via matrix path
    s1_mat = compute_stage1_local_bma_weights(
        z_wh, y_data=y_data, y_worlds=y_worlds, m_wood=m_wood, mode="exact_chi2_k200", min_ess=2.0, veto_delta_q=6.0
    )
    # 2. Stage-1 helper via precomputed chi2_worlds path
    chi2_w = np.array([float((y_data - y_worlds[i]) @ (m_wood @ (y_data - y_worlds[i]))) for i in range(n_w)])
    s1_c2 = compute_stage1_local_bma_weights(
        z_wh, chi2_worlds=chi2_w, ndof=m_obs, mode="exact_chi2_k200", min_ess=2.0, veto_delta_q=6.0
    )
    # 3. Stage-4 priors.py path around an ARBITRARY central prediction y_cent (proving y_cent cancels identically!)
    y_cent = rng.standard_normal(m_obs) * 5.0
    prior_res = build_structured_prior_cov(z_wh, n_z=d_z, weighting="simplex_kernel_energy", distance_alphas=z_wh)
    j_fake = rng.standard_normal((m_obs, d_z))
    k_fake = rng.standard_normal((d_z, m_obs))
    s4_post = compute_local_data_weighted_t1_cov(
        z_wh,
        prior_res,
        k_fake,
        j_fake,
        delta_f_obs=(y_data - y_cent),
        m_wood=m_wood,
        f_heldin_delta=(y_worlds - y_cent[None, :]),
        mode="exact_chi2_k200",
        min_ess=2.0,
        veto_delta_q=6.0,
        use_kernel_ess=True,
    )

    assert np.allclose(s1_mat["weights"], s4_post.posterior_weights, atol=1e-13, rtol=1e-13)
    assert np.allclose(s1_c2["weights"], s4_post.posterior_weights, atol=1e-13, rtol=1e-13)
    assert math.isclose(s1_mat["temperature"], s4_post.temperature, rel_tol=1e-12, abs_tol=1e-12)
    assert np.array_equal(s1_mat["vetoed_mask"], s4_post.vetoed_mask)

    # Spherical barycenter built from these weights lies strictly on mean shell radius
    bma = compute_spherical_bma_barycenter(z_worlds, s1_mat["weights"], labels=labels, bma_meta=s1_mat)
    assert bma.n_worlds == n_w
    assert abs(bma.z_bma_norm - bma.r_bma) < 1e-13
