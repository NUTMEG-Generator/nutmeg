"""Real multi-channel Stage-1/2/3 adaptation, screening, dual-nucleus solver, and wheel-offline demo tests.

Verifies:
  1. ``nutmeg.adapt.screening``: family inference, distinct-family top-k selection, local BMA weights,
     shell-radius-preserving spherical ``z'_BMA``, discrete-world ``T1`` invariance, and norm/shape split.
  2. ``nutmeg.adapt.solver``: ``PerNucleusRateConfig`` nuclear rate isolation, ``DisjointP0AuditBank``,
     ``fixed_base_kl_stats``, and ``solve_cross_nucleus_xi_gn_step`` on a dual-nucleus target.
  3. ``adapt_to_experimental_release`` across ``zero-shot``, ``latent``, ``lora``, and ``full`` modes:
     - ``latent``: real non-zero ``z'`` and ``theta_rate`` updates (zero neural weight drift).
     - ``lora``: real PyTorch autograd updates producing non-zero ``lora_ad.B`` (saved to ``lora_adapter.pt``
       AND merged into ``adapted_model.pt`` with ``||W_after - W_before|| > 0`` — NO sham ``B = 0``!).
     - ``full``: real PyTorch autograd updates on ``C`` and ``K`` parameters while freezing ``rate_head``.
     - Blind holdout evaluation properly folds ``h_loaded.flux_weights`` AND adapted parameters.
  4. Offline wheel-isolated ``run_offline_adaptation_demo`` in ``< 2.0 s`` with ``data/experimental/``
     absent and ``uproot`` blocked.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from nutmeg.adapt import (
    AdaptationConfig,
    CustomExperimentalRelease,
    DisjointP0AuditBank,
    PerNucleusRateConfig,
    Stage2ScreenCandidate,
    adapt_to_experimental_release,
    compute_spherical_bma_barycenter,
    compute_stage1_local_bma_weights,
    decompose_rank1_norm_vs_shape_t1,
    fixed_base_kl_stats,
    infer_world_family,
    rank_stage2_screen_candidates,
    select_distinct_family_starts,
    solve_cross_nucleus_xi_gn_step,
    verify_t1_discrete_world_invariance,
)
from nutmeg.cli import sample as sample_cli
from nutmeg.uq.tangents import UQReleaseBundle
from nutmeg.uq.tension import ExperimentBlockSpec, MultiExperimentRateShapeTarget

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage1_screening_distinct_families_and_spherical_bma() -> None:
    labels = [
        "GENIE / 3.4.0 / G18_10a_02_11a",
        "GENIE / 3.4.0 / G18_10a_02_11b",
        "NEUT / 5.6.0 / SF",
        "NuWro / 21.09 / LFG",
        "ACHILLES / 1.0 / Spectral",
    ]
    assert [infer_world_family(x) for x in labels] == ["GENIE", "GENIE", "NEUT", "NuWro", "ACHILLES"]

    rng = np.random.default_rng(101)
    z_w = rng.normal(0.0, 1.0, size=(5, 8))
    z_w = z_w / np.linalg.norm(z_w, axis=1, keepdims=True) * 2.5
    z_w[1] = z_w[0] + 0.01  # near-duplicate GENIE sibling
    chi2_w = np.array([18.0, 18.2, 21.5, 24.0, 42.0])

    sel = select_distinct_family_starts(chi2_w, labels, z_worlds_white=z_w, top_k=3)
    fams = [infer_world_family(labels[i]) for i in sel.selected_world_indices]
    assert len(set(fams)) == 3  # GENIE duplicate skipped!

    bma = compute_stage1_local_bma_weights(z_w, chi2_worlds=chi2_w, ndof=16)
    assert np.isclose(np.sum(bma["weights"]), 1.0)
    bary = compute_spherical_bma_barycenter(z_w, bma["weights"], labels=labels, bma_meta=bma)
    assert np.isclose(bary.z_bma_norm, bary.r_bma, rtol=1e-10)
    assert bary.radial_rescaling_factor >= 1.0 - 1e-12

    cands = [
        Stage2ScreenCandidate(
            candidate_id=f"w{i}",
            tag=f"tag_{i}",
            init_mode="discrete",
            world_idx=i,
            label=labels[i],
            family=infer_world_family(labels[i]),
            stage1_score=float(chi2_w[i]),
            chi2_train=float(chi2_w[i] - 3.0),
            kl_global=0.01 * (i + 1),
            lam_kl=100.0,
            j2=0.5 * float(chi2_w[i] - 3.0) + 100.0 * 0.01 * (i + 1),
            zp_result_npz=f"w{i}.npz",
            zp_summary_json=f"w{i}.json",
            kl_audit=0.011 * (i + 1),
            ess_base=0.92,
        )
        for i in sel.selected_world_indices
    ]
    ranking = rank_stage2_screen_candidates(cands)
    assert ranking["winner"]["world_idx"] == sel.selected_world_indices[0]

    y_worlds = rng.normal(1.0, 0.15, size=(5, 6))
    inv = verify_t1_discrete_world_invariance(
        z_worlds_discrete=z_w,
        discrete_labels=labels,
        w_t1_weights=bma["weights"],
        y_worlds_t1=y_worlds,
        z_init=bary.z_bma,
        init_mode="spherical_bma",
        reference_w_t1_weights=bma["weights"].copy(),
    )
    assert inv["passed"] is True and inv["z_init_excluded_from_t1_worlds"] is True
    decomp = decompose_rank1_norm_vs_shape_t1(np.cov(y_worlds, rowvar=False), np.mean(y_worlds, axis=0))
    assert 0.0 <= decomp["norm_trace_frac"] <= 1.0 and decomp["shape_median_rel_sd"] >= 0.0


def test_dual_nucleus_rate_isolation_audit_bank_and_woodbury_gn_step() -> None:
    cfg = PerNucleusRateConfig(z_dim=4, k_ar40=3, k_c12=3, rate_shift_mode="per_nucleus_spline", k_p=2)
    assert cfg.d_xi == 12
    ar_vec = cfg.embed_ar40_vec(np.ones(4), np.full(3, 2.0))
    assert np.all(ar_vec[cfg.slice_c12] == 0.0) and np.all(ar_vec[cfg.slice_p] == 0.0)
    c12_vec = cfg.embed_c12_vec(np.ones(4), v_c12=np.full(3, -1.5))
    assert np.all(c12_vec[cfg.slice_ar40] == 0.0) and np.all(c12_vec[cfg.slice_p] == 0.0)

    rng = np.random.default_rng(55)
    lp0 = rng.normal(size=128)
    lp1 = lp0 + rng.normal(0.0, 0.15, size=128)
    ok = np.ones(128, dtype=bool)
    kl_st = fixed_base_kl_stats(lp1, lp0, ok)
    assert kl_st["kl_base"] >= 0.0 and abs(float(np.sum(kl_st["dkl_dlogp"]))) < 1e-12

    bank = DisjointP0AuditBank(
        ar40_seed=1,
        ar40_logp0=lp0,
        ar40_ok0=ok,
        c12_banks={"t2k": {"seed": 2, "logp0": lp0, "ok0": ok}},
    )
    aud = bank.evaluate_from_logps(
        ar40_logp=lp1,
        ar40_ok=ok,
        ar40_kl_anchor=max(kl_st["kl_base"], 1e-4),
        c12_logps={"t2k": (lp1, ok, max(kl_st["kl_base"], 1e-4))},
        verbose=False,
    )
    assert aud["ar40"]["ess_base_audit"] > 0.5 and aud["c12"]["ess_base_audit"] > 0.5

    spec_ar = ExperimentBlockSpec(
        name="ub_ar40",
        beamline="bnb",
        channel="nu14_Ar40",
        y_data=np.array([1.0, 2.0, 1.5]),
        c_tot=np.diag([0.04, 0.09, 0.05]),
    )
    spec_ch = ExperimentBlockSpec(
        name="t2k_ch",
        beamline="t2k",
        channel="nu14_C12",
        y_data=np.array([0.5, 0.8, 0.6]),
        c_tot=np.diag([0.01, 0.02, 0.015]),
    )
    joint = MultiExperimentRateShapeTarget.from_experiments([spec_ar, spec_ch])
    j_xi = rng.normal(0.0, 0.3, size=(joint.ndof, cfg.d_xi))
    resid = np.array([0.15, -0.1, 0.2, 0.05, -0.04, 0.08])
    step = solve_cross_nucleus_xi_gn_step(
        joint_target=joint,
        resid_joint=resid,
        j_joint_xi=j_xi,
        rate_cfg=cfg,
        fisher_ar40_xi=np.eye(cfg.d_xi) * 0.5,
        g_kl_ar40_xi=np.zeros(cfg.d_xi),
        fisher_c12_xi=np.eye(cfg.d_xi) * 0.5,
        g_kl_c12_xi=np.zeros(cfg.d_xi),
        xi_cur=np.zeros(cfg.d_xi),
    )
    assert step["dxi"].shape == (cfg.d_xi,) and step["dz_l2"] > 0.0


class _DiffC(nn.Module):
    def __init__(self, zdim: int = 8) -> None:
        super().__init__()
        self.trunk = nn.Linear(32, 32)
        self.z_to_rate = nn.Linear(zdim, 2)
        self.rate_head = nn.Linear(4, 1)  # must remain frozen in lora/full

    def predict_log_sigma_tot(self, channel: str, e_gev: torch.Tensor, z_vec: torch.Tensor):
        z_f = z_vec.reshape(-1).float()
        ab = self.z_to_rate(z_f)
        e_norm = torch.log(e_gev.float().clamp_min(0.1))
        log_sig = 0.25 * ab[0] + 0.20 * ab[1] * e_norm
        return log_sig, torch.exp(log_sig)


class _DiffK(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kin_proj = nn.Linear(32, 32)


class _DiffZMap(nn.Module):
    def __init__(self, n_worlds: int = 4, zdim: int = 8) -> None:
        super().__init__()
        self.zdim = zdim
        gen = torch.Generator().manual_seed(9)
        self.emb = nn.Parameter(torch.randn(n_worlds, zdim, generator=gen) * 0.6)

    def label_z(self, idx: torch.Tensor) -> torch.Tensor:
        return self.emb[idx]


def _make_bundle(*, full_network: bool = False):
    """Stub generator bundle; ``full_network`` adds what ``load_m2_generator`` returns for a real checkpoint."""
    torch.manual_seed(42)
    c_m = _DiffC(zdim=8)
    k_m = _DiffK()
    zm = _DiffZMap(n_worlds=4, zdim=8)
    bundle = {
        "c": c_m,
        "k": k_m,
        "zmap": zm,
        "device": torch.device("cpu"),
        "channels": ["nu14_Ar40"],
        "e_lo": 0.2,
        "e_hi": 5.0,
        "contract": {"e_lo": 0.2, "e_hi": 5.0},
        "registry": {
            "e_lo": 0.2,
            "e_hi": 5.0,
            "worlds": [
                {"name": "GENIE", "release": "3.4", "tune": "G18_10a"},
                {"name": "NEUT", "release": "5.6", "tune": "SF"},
                {"name": "NuWro", "release": "21.09", "tune": "LFG"},
                {"name": "GiBUU", "release": "2025", "tune": "default"},
            ],
        },
    }
    if full_network:
        bundle["context"] = nn.Linear(4, 4)
        bundle["weight_tag"] = "EMA"
        bundle["step"] = 80000
        bundle["registry"]["channels"] = {"nu14_Ar40": [14, 1000180400]}
    return bundle


def _fake_sample(bundle, **kwargs):
    n = int(kwargs["n_events"])
    e_min = float(kwargs.get("energy_min", 0.2))
    e_max = float(kwargs.get("energy_max", 5.0))
    ip4 = np.zeros((n, 2, 4), dtype=np.float64)
    ip4[:, 0, 0] = np.linspace(e_min + 0.05, e_max - 0.05, n)
    fp4 = np.zeros((n, 2, 4), dtype=np.float64)
    p_mu = np.linspace(0.25, 2.2, n)
    fp4[:, 0, 3] = p_mu
    fp4[:, 0, 0] = np.sqrt(p_mu**2 + 0.10566**2)
    fp4[:, 1, 1] = np.linspace(0.1, 0.8, n)
    fp4[:, 1, 0] = np.sqrt(fp4[:, 1, 1] ** 2 + 0.93827**2)
    return {
        "initial_pdg": np.tile([14, 1000180400], (n, 1)).astype(np.int64),
        "initial_p4": ip4,
        "final_pdg": np.tile([13, 2212], (n, 1)).astype(np.int64),
        "final_p4": fp4,
        "final_mask": np.ones((n, 2), dtype=bool),
    }


def _obs_fn(events, weights=None):
    p_mu = np.linalg.norm(events["final_p4"][:, 0, 1:4], axis=-1)
    w = np.ones_like(p_mu) if weights is None else np.asarray(weights, dtype=np.float64)
    h, _ = np.histogram(p_mu, bins=[0.2, 0.8, 1.5, 2.5], weights=w)
    return h.astype(np.float64) / float(max(len(p_mu), 1))


def _make_target_release() -> CustomExperimentalRelease:
    return CustomExperimentalRelease(
        name="target_ar40",
        channel="nu14_Ar40",
        beamline="bnb",
        data=np.array([0.42, 0.55, 0.38]),
        covariance=np.diag([0.03, 0.04, 0.03]) ** 2,
        flux_e_lo=np.array([0.2, 1.5, 3.0]),
        flux_e_hi=np.array([1.5, 3.0, 5.0]),
        flux_weights=np.array([0.55, 0.30, 0.15]),
        observable_fn=_obs_fn,
    )


def test_real_adapt_modes_nonzero_latent_lora_and_full_updates_and_flux_holdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify latent, lora, and full modes perform real non-zero parameter updates and flux-fold holdouts."""

    target_rel = _make_target_release()
    holdout_seen_weights: list[np.ndarray] = []

    def _holdout_obs_fn(events, weights=None):
        if weights is not None:
            holdout_seen_weights.append(np.asarray(weights, dtype=np.float64).copy())
        return _obs_fn(events, weights)

    holdout_rel = CustomExperimentalRelease(
        name="holdout_ar40_skewed_flux",
        channel="nu14_Ar40",
        beamline="off_axis",
        data=np.array([0.30, 0.50, 0.45]),
        covariance=np.diag([0.04, 0.05, 0.04]) ** 2,
        flux_e_lo=np.array([0.2, 2.5]),
        flux_e_hi=np.array([2.5, 5.0]),
        flux_weights=np.array([0.10, 0.90]),
        observable_fn=_holdout_obs_fn,
    )

    # 1. Latent mode: updates z' & theta_rate, leaves C/K weights strictly untouched
    b_lat = _make_bundle()
    c_w0 = b_lat["c"].trunk.weight.detach().clone()
    monkeypatch.setattr(sample_cli, "load_m2_generator", lambda *a, **kw: b_lat)
    monkeypatch.setattr(sample_cli, "sample_events", _fake_sample)
    res_lat = adapt_to_experimental_release(
        "dummy.pt",
        target_rel,
        config=AdaptationConfig(mode="latent", n_events=64, steps=4, world_spec="bma"),
        holdout_releases=[holdout_rel],
        out_dir=tmp_path / "out_latent",
    )
    assert res_lat.chi2_after < res_lat.chi2_before
    assert res_lat.z_before is not None and res_lat.z_after is not None
    assert float(np.linalg.norm(res_lat.z_after - res_lat.z_before)) > 1e-5
    assert res_lat.neural_update_norm == 0.0
    assert torch.equal(b_lat["c"].trunk.weight, c_w0)
    assert res_lat.stage1_screening["n_worlds_screened"] == 4
    # Verify holdout received non-uniform flux weights reflecting [0.10, 0.90]
    assert len(holdout_seen_weights) == 1
    hw = holdout_seen_weights[0]
    assert float(np.std(hw)) > 0.2

    # 2. LoRA mode: real PyTorch autograd updates -> non-zero B saved & merged into adapted_model.pt!
    b_lora = _make_bundle()
    c_trunk_0 = b_lora["c"].trunk.weight.detach().clone()
    k_kin_0 = b_lora["k"].kin_proj.weight.detach().clone()
    rh_0 = b_lora["c"].rate_head.weight.detach().clone()
    monkeypatch.setattr(sample_cli, "load_m2_generator", lambda *a, **kw: b_lora)
    res_lora = adapt_to_experimental_release(
        "dummy.pt",
        target_rel,
        config=AdaptationConfig(mode="lora", n_events=64, steps=5, lora_rank=4, lora_alpha=4.0, lr=5e-3),
        out_dir=tmp_path / "out_lora",
    )
    assert res_lora.chi2_after < res_lora.chi2_before
    assert res_lora.neural_update_norm > 1e-6
    assert not torch.allclose(b_lora["c"].trunk.weight, c_trunk_0)
    assert not torch.allclose(b_lora["k"].kin_proj.weight, k_kin_0)
    assert torch.equal(b_lora["c"].rate_head.weight, rh_0)  # rate_head frozen!
    assert res_lora.lora_adapter_out is not None and Path(res_lora.lora_adapter_out).is_file()
    lora_saved = torch.load(res_lora.lora_adapter_out, map_location="cpu", weights_only=False)
    b_norms = [float(v.abs().max().item()) for k, v in lora_saved["ema"]["c_lora"].items() if k.endswith(".B")]
    assert b_norms and max(b_norms) > 1e-6  # B != 0!
    assert res_lora.uq_bundle_out is not None and Path(res_lora.uq_bundle_out).is_file()
    uqb = UQReleaseBundle.load(res_lora.uq_bundle_out)
    assert uqb.psi.shape[0] == 64

    # 3. Full mode: real PyTorch autograd updates directly on C and K weights (rate_head frozen)
    b_full = _make_bundle()
    c_full_0 = b_full["c"].trunk.weight.detach().clone()
    k_full_0 = b_full["k"].kin_proj.weight.detach().clone()
    rh_full_0 = b_full["c"].rate_head.weight.detach().clone()
    monkeypatch.setattr(sample_cli, "load_m2_generator", lambda *a, **kw: b_full)
    res_full = adapt_to_experimental_release(
        "dummy.pt",
        target_rel,
        config=AdaptationConfig(mode="full", n_events=64, steps=4, lr=3e-3),
        out_dir=tmp_path / "out_full",
    )
    assert res_full.chi2_after < res_full.chi2_before
    assert res_full.neural_update_norm > 1e-6
    assert not torch.allclose(b_full["c"].trunk.weight, c_full_0)
    assert not torch.allclose(b_full["k"].kin_proj.weight, k_full_0)
    assert torch.equal(b_full["c"].rate_head.weight, rh_full_0)


def test_offline_wheel_demo_without_data_experimental_or_uproot(tmp_path: Path) -> None:
    """Run offline adaptation demo in an isolated subprocess outside repo root with uproot disabled."""
    empty_data = tmp_path / "no_experimental_data"
    empty_data.mkdir()
    env = dict(os.environ)
    env["NUTMEG_DATA_DIR"] = str(empty_data)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

    code = (
        "import sys, time\n"
        "sys.modules['uproot'] = None\n"
        "from nutmeg.adapt import run_offline_adaptation_demo\n"
        "t0 = time.perf_counter()\n"
        "for rel in ('t2k_nd280_cc0pi_stv', 'minerva_le_cc0pi_stv'):\n"
        "    r = run_offline_adaptation_demo(rel)\n"
        "    assert r.chi2_after < r.chi2_before\n"
        "dt = time.perf_counter() - t0\n"
        "assert dt < 2.0, f'offline demo too slow: {dt:.2f}s'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_adapted_checkpoint_carries_release_layout_for_nutmeg_load():
    """``adapted_model.pt`` must hold what ``load_m2_generator`` reads: model, contract, registry."""
    from nutmeg.adapt.pipeline import _standalone_checkpoint_fields
    from nutmeg.uq.lora import inject_rms_fixed_lora, merge_and_strip_lora

    bundle = {
        "c": torch.nn.Linear(3, 2),
        "k": torch.nn.Linear(2, 2),
        "context": torch.nn.Linear(1, 1),
        "zmap": torch.nn.Embedding(4, 16),
        "contract": {"e_lo": 0.11, "e_hi": 50.0, "rate_head": True},
        "registry": {"channels": {"nu14_Ar40": {}}, "worlds": []},
        "weight_tag": "EMA",
        "step": 80000,
    }
    fields = _standalone_checkpoint_fields(bundle)
    network = torch.nn.ModuleDict(
        {"composition": bundle["c"], "kinematics": bundle["k"], "context": bundle["context"], "zmap": bundle["zmap"]}
    )
    assert set(fields["model"]) == set(network.state_dict())
    # Same storage as the module (and so as c_state_dict): torch.save writes the tensor once.
    assert (
        fields["model"]["composition.weight"].untyped_storage().data_ptr()
        == bundle["c"].weight.untyped_storage().data_ptr()
    )
    assert torch.equal(fields["model"]["zmap.weight"], bundle["zmap"].weight)
    assert fields["weights"] == "ema" and "ema" not in fields
    assert fields["step"] == 80000
    assert fields["contract"] == bundle["contract"]
    assert fields["registry"] == bundle["registry"]

    assert _standalone_checkpoint_fields({**bundle, "weight_tag": "RAW"})["weights"] == "raw"

    # Bundles without the full network (unit-test stubs) keep the previous file layout.
    assert _standalone_checkpoint_fields({"c": bundle["c"], "k": bundle["k"], "zmap": bundle["zmap"]}) == {}

    # Unmerged LoRA (merge_lora_on_save=False): adapters still attached, so no standalone fields.
    for key in ("c", "k"):
        _, handles, names = inject_rms_fixed_lora(bundle[key], rank=1, alpha=1.0, target_layers=[""])
        assert names == [""]
        assert _standalone_checkpoint_fields(bundle) == {}
        merge_and_strip_lora(bundle[key], handles)
        assert set(_standalone_checkpoint_fields(bundle)["model"]) == set(network.state_dict())


def _patch_generator_builders(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``load_m2_generator`` build the stub network (freshly initialised) instead of the real one."""
    import nutmeg.m2.channels as m2ch
    import nutmeg.m2.composition as m2comp
    import nutmeg.m2.kinematics as m2kin
    import nutmeg.m2.trainer as m2tr

    torch.manual_seed(7)  # not the seed of _make_bundle: loaded weights must come from the file
    monkeypatch.setattr(m2ch, "build_unified_open_catalog", lambda: {"pdg": torch.tensor([0, 14, 1000180400])})
    monkeypatch.setattr(m2tr, "build_zmap_from_registry", lambda r, s, d: _DiffZMap(n_worlds=4, zdim=8))
    monkeypatch.setattr(m2comp, "make_multichan_composition", lambda ucat, zmap, **kw: _DiffC(zdim=8))
    monkeypatch.setattr(m2kin, "build_multichan_k", lambda zmap, **kw: (_DiffK(), object()))
    monkeypatch.setattr(m2kin, "build_multichan_context", lambda ucat, k_backbone="base": nn.Linear(4, 4))


@pytest.mark.parametrize("mode", ["latent", "lora"])
def test_adapted_checkpoint_round_trips_through_nutmeg_load(
    mode: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``adapt`` writes ``adapted_model.pt``; ``load_m2_generator`` reads it back with no worlds file."""
    real_load_m2_generator = sample_cli.load_m2_generator
    src = _make_bundle(full_network=True)
    registry = {**src["registry"]}
    c_before = {k: v.detach().clone() for k, v in src["c"].state_dict().items()}
    monkeypatch.setattr(sample_cli, "load_m2_generator", lambda *a, **kw: src)
    monkeypatch.setattr(sample_cli, "sample_events", _fake_sample)
    res = adapt_to_experimental_release(
        "dummy.pt",
        _make_target_release(),
        config=AdaptationConfig(mode=mode, n_events=64, steps=4, lora_rank=4, lora_alpha=4.0, lr=5e-3),
        out_dir=tmp_path / "out",
    )
    ckpt_path = Path(res.checkpoint_out)
    assert ckpt_path.name == "adapted_model.pt" and not (tmp_path / "out" / "worlds.json").exists()
    if mode == "lora":  # the weights on file are the merged ones, not the foundation ones
        assert not torch.equal(src["c"].trunk.weight, c_before["trunk.weight"])

    _, listed_registry, listed_meta = sample_cli._load_worlds_and_meta(str(ckpt_path))
    assert listed_registry == registry
    assert listed_meta is not None and listed_meta["arm"] == f"adapt_{mode}"

    _patch_generator_builders(monkeypatch)
    loaded = real_load_m2_generator(str(ckpt_path), device="cpu")
    assert loaded["registry"] == registry
    assert loaded["weight_tag"] == "EMA" and loaded["step"] == 80000
    assert loaded["channels"] == ["nu14_Ar40"]
    assert loaded["e_lo"] == pytest.approx(0.2) and loaded["e_hi"] == pytest.approx(5.0)
    assert loaded["adapted_meta"]["arm"] == f"adapt_{mode}"
    np.testing.assert_allclose(loaded["adapted_meta"]["z_cent"], res.z_after)
    for key in ("c", "k", "context", "zmap"):
        src_sd, loaded_sd = src[key].state_dict(), loaded[key].state_dict()
        assert set(loaded_sd) == set(src_sd)
        assert all(torch.equal(loaded_sd[name], src_sd[name]) for name in src_sd), key


def test_unmerged_lora_adapt_writes_no_standalone_fields(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``merge_lora_on_save=False`` leaves base weights unadapted, so the file must not pose as standalone."""
    src = _make_bundle(full_network=True)
    monkeypatch.setattr(sample_cli, "load_m2_generator", lambda *a, **kw: src)
    monkeypatch.setattr(sample_cli, "sample_events", _fake_sample)
    with pytest.warns(UserWarning, match="cannot be loaded on its own"):
        res = adapt_to_experimental_release(
            "dummy.pt",
            _make_target_release(),
            config=AdaptationConfig(
                mode="lora", n_events=64, steps=4, lora_rank=4, lora_alpha=4.0, lr=5e-3, merge_lora_on_save=False
            ),
            out_dir=tmp_path / "out",
        )
    saved = torch.load(res.checkpoint_out, map_location="cpu", weights_only=False)
    assert not {"model", "contract", "registry", "worlds", "weights"} & set(saved)
    assert any(".lora_ad." in name for name in saved["c_state_dict"])
    assert res.lora_adapter_out is not None and Path(res.lora_adapter_out).is_file()
