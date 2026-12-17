"""Tests for the typed top-level ``nutmeg`` v0.1 Python API and lazy import latency."""
from __future__ import annotations

import importlib.resources
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

import nutmeg
from nutmeg.api import EventBatch, Generator, resolve_auto_batch_size


def test_import_nutmeg_under_30ms_without_heavy_modules():
    """Verify PEP 562 lazy `import nutmeg` completes in < 30 ms and skips torch/scipy/h5py."""
    code = (
        "import json, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import nutmeg\n"
        "dt = time.perf_counter() - t0\n"
        "v = nutmeg.__version__\n"
        "heavy = [m for m in ('torch', 'scipy', 'h5py', 'matplotlib', 'uproot') if m in sys.modules]\n"
        "print(json.dumps({'dt_ms': dt * 1000.0, 'version': v, 'heavy': heavy, 'exports': list(nutmeg.__all__)}))\n"
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    best_ms = float("inf")
    payload = None
    for _ in range(2):
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(proc.stdout.strip())
        best_ms = min(best_ms, float(payload["dt_ms"]))
        if best_ms < 30.0 and not payload["heavy"]:
            break
    assert payload is not None
    assert payload["heavy"] == [], f"Heavy modules imported eagerly on `import nutmeg`: {payload['heavy']}"
    assert best_ms < 30.0, f"`import nutmeg` took {best_ms:.2f} ms (expected < 30 ms)"


def test_top_level_exports_and_py_typed_marker():
    expected = {
        "__version__",
        "Generator",
        "EventBatch",
        "load",
        "sample",
        "log_prob",
        "cross_section",
        "adapt",
        "load_release",
        "AdaptationConfig",
        "AdaptationResult",
        "CustomExperimentalRelease",
    }
    assert expected.issubset(set(nutmeg.__all__))
    for name in expected:
        assert hasattr(nutmeg, name), f"Missing top-level export nutmeg.{name}"
    assert importlib.resources.files("nutmeg").joinpath("py.typed").is_file()
    # Verify `from nutmeg.adapt import ...` does not clobber callable `nutmeg.adapt(...)`
    from nutmeg.adapt import AdaptationConfig as SubpkgConfig

    assert SubpkgConfig is nutmeg.AdaptationConfig
    assert callable(nutmeg.adapt)
    assert nutmeg.adapt.AdaptationConfig is SubpkgConfig
    with pytest.raises(AttributeError):
        _ = nutmeg.not_a_real_nutmeg_symbol  # type: ignore[attr-defined]


def test_resolve_auto_batch_size_hardware_tiers(monkeypatch: pytest.MonkeyPatch):
    assert resolve_auto_batch_size(512, device="cpu") == 512
    assert resolve_auto_batch_size("auto", device="cpu") == 1024
    assert resolve_auto_batch_size("auto", device="mps") == 1024

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=int(40.0 * (1024 ** 3))),
    )
    assert resolve_auto_batch_size("auto", device="cuda:0") == 32768

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(total_memory=int(24.0 * (1024 ** 3))),
    )
    assert resolve_auto_batch_size("auto", device="cuda:0") == 16384

    with pytest.raises(ValueError, match="batch_size"):
        resolve_auto_batch_size(0, device="cpu")


def test_packaged_configs_and_load_release():
    from nutmeg.configs import list_profiles, load_profile

    names = list_profiles()
    assert names == [
        "m2_multichan_inference_defaults.json",
        "m2_train_fast_defaults.json",
        "m2_validation_defaults.json",
        "uq_eval_defaults.json",
        "uq_solver_defaults.json",
    ]
    for name in names:
        prof = load_profile(name)
        assert isinstance(prof.get("profile"), str) and prof["profile"]
        assert prof.get("schema_version") == 1

    rel = nutmeg.load_release("t2k_nd280_cc0pi_stv")
    assert rel.channel == "nu14_C12"
    assert rel.n_bins > 0


def test_event_batch_observables_npz_and_h5_export(tmp_path: Path):
    m_ar40 = 37.215526
    m_p = 0.938272
    p_init = np.array(
        [[[1.5, 0.0, 0.0, 1.5], [m_ar40, 0.0, 0.0, 0.0]]],
        dtype=np.float64,
    )
    p_mu = np.array([0.75, -0.10, 0.0, 0.72], dtype=np.float64)
    p_p = np.array([m_p + 0.06, 0.12, 0.0, 0.32], dtype=np.float64)
    p_rem = p_init[0].sum(axis=0) - p_mu - p_p

    batch = EventBatch(
        channel="nu14_Ar40",
        world_index=0,
        world={"name": "GENIE", "release": "AR23_20i", "tune": "00_000"},
        n_events=1,
        n_valid=1,
        valid_frac=1.0,
        max_dp_lab_gev=1e-15,
        initial_pdg=np.array([[14, 1000180400]], dtype=np.int64),
        initial_p4=p_init,
        final_pdg=np.array([[13, 2212, 1000180390]], dtype=np.int64),
        final_p4=np.array([[p_mu, p_p, p_rem]], dtype=np.float64),
        final_mask=np.array([[True, True, True]], dtype=bool),
        final_variable=np.array([[False, False, True]], dtype=bool),
    )
    assert len(batch) == 1
    assert batch["channel"] == "nu14_Ar40"

    obs = batch.observables()
    assert np.allclose(obs["projectile_energy_GeV"], [1.5])
    assert bool(obs["continuation_cc_like"][0])
    assert np.allclose(obs["omega"], [0.75])
    assert int(obs["multiplicity"][0]) == 2
    assert int(obs["n_p"][0]) == 1
    assert obs["p4_residual_norm"][0] < 1e-13

    npz_path = batch.to_npz(tmp_path / "events.npz")
    assert npz_path.is_file()
    loaded_npz = np.load(npz_path, allow_pickle=False)
    assert loaded_npz["final_p4"].shape == (1, 3, 4)

    h5_path = batch.to_h5(tmp_path / "events.h5", split="train", overwrite=True)
    assert h5_path.is_file()
    with h5py.File(h5_path, "r") as fh:
        g = fh["train"]
        assert bool(g["remnant_present"][0]) is True
        assert int(g["remnant_A"][0]) == 39
        assert g["final_pdg"].shape == (1, 2)


@pytest.mark.slow
def test_end_to_end_generator_sample_log_prob_and_cross_section():
    from nutmeg.m2.channels import build_unified_open_catalog
    from nutmeg.m2.composition import make_multichan_composition
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
    from nutmeg.m2.trainer import build_zmap_from_registry

    reg = {
        "e_lo": 0.11,
        "e_hi": 50.0,
        "allow_high_e_beyond_9_gev": True,
        "slot_cap": 120,
        "qmax": 60.0,
        "zdim": 16,
        "ndial": 0,
        "channels": {"nu14_Ar40": [14, 1000180400]},
        "worlds": [{"name": "GENIE", "release": "AR23_20i", "tune": "00_000", "key": "g"}],
    }
    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(reg, 12345, torch.device("cpu"))
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=["nu14_Ar40"],
        device="cpu",
        seed=12345,
        rate_head=True,
        rate_knots=16,
        rate_mode="direct_log_sigma_over_e",
        e_lo=0.11,
        e_hi=50.0,
        slot_cap=120,
        allow_high_e_beyond_9_gev=True,
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=12345,
        device="cpu",
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone="base",
        slot_cap=120,
        qmax=60.0,
    )
    ctx = build_multichan_context(ucat, k_backbone="base")
    c.eval()
    k.eval()
    ctx.eval()
    k._val59 = True
    k.cmp_eps = 0.0

    gen = Generator(
        {
            "checkpoint": "synthetic://qmax60",
            "step": 0,
            "weight_tag": "EMA",
            "registry": reg,
            "contract": {"slot_cap": 120, "e_lo": 0.11, "e_hi": 50.0, "qmax": 60.0, "rate_head": True},
            "ucat": ucat,
            "c": c,
            "k": k,
            "k_trainer": k_trainer,
            "context": ctx,
            "zmap": zmap,
            "device": torch.device("cpu"),
            "channels": ["nu14_Ar40"],
            "adapted_meta": None,
        }
    )

    events = nutmeg.sample(
        gen,
        channel="nu14_Ar40",
        n_events=3,
        energy=(0.8, 3.0),
        world=0,
        batch_size="auto",
        seed=123,
    )
    assert isinstance(events, EventBatch)
    assert len(events) == 3
    assert events.max_dp_lab_gev < 1e-12

    lp_np = nutmeg.log_prob(gen, events, world=0)
    assert lp_np.shape == (3,)
    assert np.all(np.isfinite(lp_np))

    z_req = torch.zeros(16, dtype=torch.float32, requires_grad=True)
    lp_t = nutmeg.log_prob(gen, events, zprime=z_req, as_tensor=True)
    assert isinstance(lp_t, torch.Tensor)
    assert lp_t.shape == (3,)
    grad_lp = torch.autograd.grad(lp_t.sum(), z_req)[0]
    assert torch.isfinite(grad_lp).all()

    xs_np = nutmeg.cross_section(gen, [0.5, 1.5, 5.0], channel="nu14_Ar40", world=0)
    assert xs_np.shape == (3,)
    assert np.all(xs_np > 0.0) and np.all(np.isfinite(xs_np))

    z_xs = torch.zeros(16, dtype=torch.float32, requires_grad=True)
    xs_t = nutmeg.cross_section(gen, torch.tensor([1.0, 2.0]), channel="nu14_Ar40", zprime=z_xs, as_tensor=True)
    assert isinstance(xs_t, torch.Tensor)
    grad_xs = torch.autograd.grad(xs_t.sum(), z_xs)[0]
    assert torch.isfinite(grad_xs).all()


def test_cross_section_gp_and_adapted_meta_dispatch() -> None:
    """Verify multi-world GP stabilization, N_E==W batching, autograd at z_w, and adapted_meta theta_rate."""
    import torch.nn as nn

    class _MockZMap(nn.Module):
        def __init__(self, z_worlds: torch.Tensor):
            super().__init__()
            self.register_buffer("z_tbl", z_worlds)
            self.zdim = int(z_worlds.shape[1])
            self.ndial = 0
            self.dummy = nn.Parameter(torch.zeros(1))

        def label_z(self, idx: torch.Tensor) -> torch.Tensor:
            return self.z_tbl[idx.long()]

    class _MockRateHead(nn.Module):
        rate_mode = "direct_log_sigma_over_e"

    class _MockC(nn.Module):
        def __init__(self, z_worlds: torch.Tensor):
            super().__init__()
            self.register_buffer("z_tbl", z_worlds)
            self.rate_head = _MockRateHead()
            self.dummy = nn.Parameter(torch.zeros(1))

        def predict_log_sigma_tot(self, channel: str, e_gev, z_or_rows, *, use_rate_head: bool = True):
            e_t = torch.as_tensor(e_gev, dtype=torch.float64)
            if not torch.is_floating_point(torch.as_tensor(z_or_rows)):
                z_vec = self.z_tbl[torch.as_tensor(z_or_rows, dtype=torch.long)]
            else:
                z_vec = torch.as_tensor(z_or_rows, dtype=torch.float64)
            # Linear-in-z near worlds + steep cubic drift off-hull to mimic unconstrained MLP extrapolation
            if z_vec.ndim == 1:
                z0 = z_vec[0]
                drift = -0.5 * (z_vec[1] ** 2)
                log_sig = torch.log(e_t.clamp_min(1e-6)) + 3.5 + 0.1 * z0 + drift
            else:
                z0 = z_vec[:, 0:1]
                drift = -0.5 * (z_vec[:, 1:2] ** 2)
                e_2d = e_t if e_t.ndim == 2 else e_t.unsqueeze(0)
                log_sig = torch.log(e_2d.clamp_min(1e-6)) + 3.5 + 0.1 * z0 + drift
            return log_sig, torch.exp(log_sig)

    z_worlds = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    reg = {
        "e_lo": 0.11,
        "e_hi": 50.0,
        "channels": {"nu14_Ar40": [14, 1000180400]},
        "worlds": [
            {"name": "G", "release": "1", "tune": f"t{i}", "channel": "nu14_Ar40"}
            for i in range(4)
        ],
    }
    zmap = _MockZMap(z_worlds)
    c_mod = _MockC(z_worlds)
    gen = Generator(
        "synthetic://mock",
        device="cpu",
        channels=["nu14_Ar40"],
        e_lo=0.11,
        e_hi=50.0,
        registry=reg,
        c=c_mod,
        zmap=zmap,
    )

    # 1. Base world matches raw exactly
    e_four = np.array([0.5, 1.0, 2.0, 4.0])  # length == W == 4 tests N_E == W pitfall!
    xs_w0_auto = gen.cross_section(e_four, channel="nu14_Ar40", world=0)
    xs_w0_raw = gen.cross_section(e_four, channel="nu14_Ar40", world=0, rate_mode="raw")
    assert xs_w0_auto.shape == (4,)
    assert np.allclose(xs_w0_auto, xs_w0_raw, rtol=1e-12)

    # 2. Far off-hull z' along unsupervised dim 1: raw collapses via -0.5*z1^2, auto GP stays bounded near world mean
    z_off = np.array([0.5, 4.0, 0.5, 0.5], dtype=np.float32)
    xs_off_raw = gen.cross_section(e_four, channel="nu14_Ar40", zprime=z_off, rate_mode="raw")
    xs_off_auto = gen.cross_section(e_four, channel="nu14_Ar40", zprime=z_off)
    world_mean = float(np.mean([gen.cross_section(1.0, channel="nu14_Ar40", world=i) for i in range(4)]))
    assert xs_off_raw[1] < 0.01 * world_mean
    assert abs(xs_off_auto[1] - world_mean) / world_mean < 0.05

    # 3. Autograd finite even at exact base world z_w (tests smooth sqrt(d^2 + eps)) and wrt energy_gev
    z_at_w0 = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32, requires_grad=True)
    e_req = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    xs_grad_t = gen.cross_section(e_req, channel="nu14_Ar40", zprime=z_at_w0, as_tensor=True)
    gz, ge = torch.autograd.grad(xs_grad_t.sum(), (z_at_w0, e_req))
    assert torch.isfinite(gz).all() and torch.isfinite(ge).all()

    # 4. adapted_meta theta_rate applies log-spline shift on auto/adapted, not on raw/world=0
    gen.adapted_meta = {
        "z_cent": [0.5, 4.0, 0.5, 0.5],
        "theta_rate": [math.log(1.5), 0.0, 0.0, 0.0, 0.0],
        "rate_knots_adapt": 5,
        "rate_basis": "log_spline",
        "rate_e_lo": 0.11,
        "rate_e_hi": 50.0,
    }
    xs_ad = gen.cross_section(1.0, channel="nu14_Ar40")
    xs_gp = gen.cross_section(1.0, channel="nu14_Ar40", rate_mode="gp")
    assert isinstance(xs_ad, float) and np.isclose(xs_ad / xs_gp, 1.5, rtol=1e-6)
    assert np.allclose(gen.cross_section(e_four, channel="nu14_Ar40", world=0), xs_w0_raw, rtol=1e-12)
