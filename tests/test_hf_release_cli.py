"""Tests for Hugging Face QMAX=60 release CLI, LoRA loading, UQReleaseBundle 112D, and adapt pipeline."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from nutmeg.adapt import (
    AdaptationConfig,
    CustomExperimentalRelease,
    adapt_to_experimental_release,
    run_offline_adaptation_demo,
)
from nutmeg.cli import sample as sample_cli
from nutmeg.evaluation.m2_physics_validation import resolve_validation_contract
from nutmeg.uq.fast_lora_zp import (
    inject_rms_fixed_lora,
    lora_state_dict,
    merge_and_strip_lora,
    stamp_lora_metadata,
)
from nutmeg.uq.jvp_release import UQReleaseBundle


def _make_q60_registry() -> dict:
    return {
        "e_lo": 0.11,
        "e_hi": 50.0,
        "allow_high_e_beyond_9_gev": True,
        "slot_cap": 120,
        "qmax": 60.0,
        "zdim": 16,
        "ndial": 0,
        "channels": {"nu14_Ar40": [14, 1000180400]},
        "worlds": [
            {"name": "GENIE", "release": "AR23_20i", "tune": "00_000", "key": "genie_ar23"},
            {"name": "NuWro", "release": "25.11.1", "tune": "default", "key": "nuwro"},
        ],
    }


def test_resolve_validation_contract_qmax60():
    reg = _make_q60_registry()
    saved = {
        "contract": {
            "e_lo": 0.11,
            "e_hi": 50.0,
            "allow_high_e_beyond_9_gev": True,
            "k_backbone": "base",
            "slot_cap": 120,
            "qmax": 60.0,
            "rate_head": True,
            "rate_knots": 16,
            "rate_mode": "direct_log_sigma_over_e",
        },
        "model": {},
    }
    contract = resolve_validation_contract(saved, reg)
    assert contract["qmax"] == pytest.approx(60.0)
    assert contract["rate_mode"] == "direct_log_sigma_over_e"
    assert contract["rate_knots"] == 16
    assert contract["slot_cap"] == 120
    assert contract["e_lo"] == pytest.approx(0.11)
    assert contract["e_hi"] == pytest.approx(50.0)
    assert contract["allow_high_e_beyond_9_gev"] is True

    # Also verify inference of direct_log_sigma_over_e from model state_dict key
    saved_inferred = {
        "contract": {"e_lo": 0.11, "e_hi": 50.0, "slot_cap": 120, "qmax": 60.0, "rate_knots": 16},
        "model": {"composition.rate_head.out_proj.weight": torch.zeros(16, 256)},
    }
    contract_inf = resolve_validation_contract(saved_inferred, reg)
    assert contract_inf["rate_head"] is True
    assert contract_inf["rate_mode"] == "direct_log_sigma_over_e"
    assert contract_inf["qmax"] == pytest.approx(60.0)
    assert contract_inf["slot_cap"] == 120


def test_sample_main_cli_arg_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    calls: list[dict] = []

    def _fake_load(model_or_path, **kwargs):
        calls.append({"fn": "load", "model": model_or_path, **kwargs})
        return {
            "checkpoint": str(model_or_path),
            "step": 80000,
            "weight_tag": "EMA",
            "adapted_meta": {"arm": "r10_full_p2_bma_lora", "z_cent": [0.0] * 16},
        }

    def _fake_sample(bundle, **kwargs):
        calls.append({"fn": "sample", **kwargs})
        n = int(kwargs["n_events"])
        return {
            "channel": kwargs["channel"],
            "world_index": -1 if kwargs["world"] is None else 0,
            "world": (
                {"name": "adapted (r10_full_p2_bma_lora)", "adapted": True}
                if kwargs["world"] is None
                else {"name": "GENIE", "release": "AR23_20i", "tune": "00_000"}
            ),
            "n_events": n,
            "n_valid": n,
            "valid_frac": 1.0,
            "max_dp_lab_gev": 1.2e-14,
            "initial_pdg": np.tile([14, 1000180400], (n, 1)).astype(np.int64),
            "initial_p4": np.zeros((n, 2, 4), dtype=np.float64),
            "final_pdg": np.zeros((n, 2), dtype=np.int64),
            "final_p4": np.zeros((n, 2, 4), dtype=np.float64),
            "final_mask": np.ones((n, 2), dtype=bool),
        }

    monkeypatch.setattr(sample_cli, "load_m2_generator", _fake_load)
    monkeypatch.setattr(sample_cli, "sample_events", _fake_sample)

    out_npz = tmp_path / "events.npz"
    rc = sample_cli.sample_main(
        [
            "--model",
            "NUTMEG-Generator/nutmeg-m2-microboone-tune",
            "--filename",
            "model_r10_bma_full.pt",
            "--lora-adapter",
            "lora_adapter_r10_bma.pt",
            "--n-events",
            "17",
            "--e-min",
            "0.11",
            "--e-max",
            "50.0",
            "--out",
            str(out_npz),
        ]
    )
    assert rc == 0
    assert calls[0]["filename"] == "model_r10_bma_full.pt"
    assert calls[0]["lora_adapter"] == "lora_adapter_r10_bma.pt"
    assert calls[1]["n_events"] == 17
    assert calls[1]["energy_min"] == pytest.approx(0.11)
    assert calls[1]["energy_max"] == pytest.approx(50.0)
    assert calls[1]["world"] is None
    assert out_npz.is_file()
    out_txt = capsys.readouterr().out
    assert "adapted (r10_full_p2_bma_lora)" in out_txt


class _StubZMap(nn.Module):
    def __init__(self, zdim: int = 16, ndial: int = 0):
        super().__init__()
        self.zdim = zdim
        self.ndial = ndial
        self.e_name = nn.Embedding(2, zdim)

    def label_z(self, world: torch.Tensor) -> torch.Tensor:
        return self.e_name(world.clamp(0, 1))


class _StubC(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 32)
        self.reactions = {"nu14_Ar40": SimpleNamespace(initial_classes=torch.tensor([1, 2], dtype=torch.long))}

    def state_dict(self, *args, **kwargs):
        return super().state_dict(*args, **kwargs)


class _StubK(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(32, 32)


def test_load_m2_generator_ema_only_adapted_and_lora(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import nutmeg.evaluation.m2_physics_validation as m2pv
    import nutmeg.m2.channels as m2ch
    import nutmeg.m2.composition as m2comp
    import nutmeg.m2.kinematics as m2kin
    import nutmeg.m2.trainer as m2tr

    reg = _make_q60_registry()
    (tmp_path / "worlds.json").write_text(json.dumps(reg), encoding="utf-8")

    built: dict = {}

    def _fake_make_c(ucat, zmap, **kwargs):
        built["c_kwargs"] = kwargs
        c = _StubC()
        built["c"] = c
        return c

    def _fake_make_k(zmap, **kwargs):
        built["k_kwargs"] = kwargs
        k = _StubK()
        built["k"] = k
        return k, SimpleNamespace(C=SimpleNamespace(chart=lambda bt, m: bt))

    def _fake_ctx(ucat, k_backbone="base"):
        built["ctx_backbone"] = k_backbone
        return nn.Identity()

    def _fake_load_sd(network, state_dict, **kwargs):
        built["load_sd_kwargs"] = kwargs
        return None

    monkeypatch.setattr(m2ch, "build_unified_open_catalog", lambda: {"pdg": torch.tensor([0, 14, 1000180400])})
    monkeypatch.setattr(m2tr, "build_zmap_from_registry", lambda r, s, d: _StubZMap())
    monkeypatch.setattr(m2comp, "make_multichan_composition", _fake_make_c)
    monkeypatch.setattr(m2comp, "load_multichan_network_state_dict", _fake_load_sd)
    monkeypatch.setattr(m2kin, "build_multichan_k", _fake_make_k)
    monkeypatch.setattr(m2kin, "build_multichan_context", _fake_ctx)

    # 1. EMA-only exported checkpoint with adapted_meta
    z_cent = [float(i) * 0.1 for i in range(16)]
    ckpt_ema = tmp_path / "model.pt"
    torch.save(
        {
            "model": {"dummy": torch.zeros(1)},
            "weights": "ema",
            "step": 80000,
            "contract": {
                "e_lo": 0.11,
                "e_hi": 50.0,
                "allow_high_e_beyond_9_gev": True,
                "slot_cap": 120,
                "qmax": 60.0,
                "rate_head": True,
                "rate_knots": 16,
                "rate_mode": "direct_log_sigma_over_e",
            },
            "adapted_meta": {"arm": "r10_full_p2_bma_lora", "z_cent": z_cent, "campaign": "joint_full2609_2402"},
        },
        ckpt_ema,
    )

    bundle = sample_cli.load_m2_generator(str(ckpt_ema), device="cpu")
    assert bundle["weight_tag"] == "EMA"
    assert bundle["adapted_meta"]["arm"] == "r10_full_p2_bma_lora"
    assert built["c_kwargs"]["rate_mode"] == "direct_log_sigma_over_e"
    assert built["k_kwargs"]["qmax"] == pytest.approx(60.0)
    assert built["load_sd_kwargs"]["ckpt_contract"]["qmax"] == pytest.approx(60.0)

    # Verify sample_events defaults to adapted world when world is None and preserves array lengths
    seen_chunks: list[dict] = []

    def _fake_chunk(c, k, context, zmap, k_trainer, ucat, channel, rows_cpu, device, seed, k_max_slots=450_000):
        seen_chunks.append(rows_cpu)
        bsz = len(rows_cpu["W"])
        # Simulate 1 dropped row on chunk to verify length/consistency alignment
        keep = torch.arange(max(bsz - 1, 0), dtype=torch.long)
        nv = len(keep)
        return {
            "n_total": bsz,
            "n_c_dead": bsz - nv,
            "n_k_fail": 0,
            "n_valid": nv,
            "flags": {},
            "valid_src": keep,
            "p4_lab": torch.zeros((nv, 3, 4), dtype=torch.float64),
            "pdg": torch.zeros((nv, 3), dtype=torch.int64),
            "slot_mask": torch.ones((nv, 3), dtype=bool),
            "initial_p4": rows_cpu["initial_p4"][keep],
            "lab_closure": torch.full((nv,), 2.5e-14, dtype=torch.float64),
        }

    monkeypatch.setattr(m2pv, "sample_multichan_chunk", _fake_chunk)
    res = sample_cli.sample_events(bundle, channel="nu14_Ar40", n_events=5, batch_size=5)
    assert res["world_index"] == -1
    assert res["world"]["name"] == "adapted (r10_full_p2_bma_lora)"
    assert res["n_valid"] == 4
    assert res["valid_frac"] == pytest.approx(0.8)
    assert res["max_dp_lab_gev"] == pytest.approx(2.5e-14)
    assert res["initial_pdg"].shape == (4, 2)
    assert res["initial_p4"].shape == (4, 2, 4)
    assert res["final_pdg"].shape == (4, 3)
    assert res["final_p4"].shape == (4, 3, 4)
    assert res["final_mask"].shape == (4, 3)
    assert torch.all(seen_chunks[0]["zp_world"] == -1)
    np.testing.assert_allclose(seen_chunks[0]["zp_free"][0, 0].numpy(), np.array(z_cent, dtype=np.float32))

    # 2. Standalone LoRA adapter merged onto base model
    base_ckpt = tmp_path / "base_model.pt"
    torch.save(
        {
            "model": {"dummy": torch.zeros(1)},
            "weights": "ema",
            "step": 80000,
            "contract": {
                "e_lo": 0.11,
                "e_hi": 50.0,
                "allow_high_e_beyond_9_gev": True,
                "slot_cap": 120,
                "qmax": 60.0,
                "rate_head": True,
                "rate_knots": 16,
                "rate_mode": "direct_log_sigma_over_e",
            },
        },
        base_ckpt,
    )

    c_src, k_src = _StubC(), _StubK()
    _, c_h, c_names = inject_rms_fixed_lora(c_src, rank=2, alpha=2.0)
    _, k_h, k_names = inject_rms_fixed_lora(k_src, rank=2, alpha=2.0)
    for mod in (c_src, k_src):
        mod.proj.lora_ad.A.data.fill_(0.5)
        mod.proj.lora_ad.B.data.fill_(0.25)
    z_lora = torch.linspace(-0.5, 0.5, 16)
    lora_meta = stamp_lora_metadata(
        {
            "lora_rank": 2,
            "lora_alpha": 2.0,
            "c_lora_layers": c_names,
            "k_lora_layers": k_names,
            "arm": "p2_bma_lora",
            "base_model": str(base_ckpt),
        },
        rms_fix=True,
        lora_profile="expanded_v2",
    )
    lora_ckpt = tmp_path / "lora_adapter.pt"
    torch.save(
        {
            "meta": lora_meta,
            "raw": {"z": z_lora * 0.5, "c_lora": lora_state_dict(c_src), "k_lora": lora_state_dict(k_src)},
            "ema": {"z": z_lora, "c_lora": lora_state_dict(c_src), "k_lora": lora_state_dict(k_src)},
        },
        lora_ckpt,
    )
    merge_and_strip_lora(c_src, c_h)
    merge_and_strip_lora(k_src, k_h)

    bundle_lora = sample_cli.load_m2_generator(str(base_ckpt), device="cpu", lora_adapter=lora_ckpt)
    assert bundle_lora["weight_tag"] == "EMA"
    assert bundle_lora["adapted_meta"]["arm"] == "p2_bma_lora"
    np.testing.assert_allclose(bundle_lora["adapted_meta"]["z_cent"], z_lora.numpy(), atol=1e-6)
    # Verify LoRA was merged and stripped from C & K
    assert not hasattr(bundle_lora["c"].proj, "lora_ad")
    assert not hasattr(bundle_lora["k"].proj, "lora_ad")

    # Standalone LoRA checkpoint loaded directly via base_model metadata
    bundle_standalone = sample_cli.load_m2_generator(str(lora_ckpt), device="cpu")
    assert bundle_standalone["weight_tag"] == "EMA"
    np.testing.assert_allclose(bundle_standalone["adapted_meta"]["z_cent"], z_lora.numpy(), atol=1e-6)


def test_uq_release_bundle_112d_roundtrip_and_tangent_dim(tmp_path: Path):
    rng = np.random.default_rng(77)
    N, K = 512, 112
    psi = rng.standard_normal((N, K))
    psi -= psi.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(psi)
    psi_112 = Q * np.sqrt(N)
    w0 = np.full(N, 1.0 / N, dtype=np.float64)
    E = rng.uniform(0.11, 50.0, size=N)
    E_edges = np.geomspace(0.11, 50.0, 9)

    Sigma_prior = np.eye(K) * 0.03
    Sigma_t1 = np.eye(K) * 0.015
    bundle = UQReleaseBundle(
        psi_80=psi_112,
        w0=w0,
        t2_boot_alphas=rng.normal(0.0, 0.04, size=(24, K)),
        sigma_alpha_t1=Sigma_t1,
        sigma_alpha_bank=np.zeros((K, K)),
        sigma_alpha_prior=Sigma_prior,
        heldin_family_alphas=rng.normal(0.0, 0.08, size=(6, K)),
        delta_eff=1.2,
        energy_GeV=E,
        cc_mask=np.ones(N, dtype=bool),
        energy_edges=E_edges,
        metadata={"basis_recipe": "univ_exp_enu_rff", "tangent_dim": 112},
    )
    assert bundle.tangent_dim == 112

    out_path = bundle.save(tmp_path / "jvp_release_112d.npz")
    loaded = UQReleaseBundle.load(out_path)
    assert loaded.tangent_dim == 112

    obs = np.eye(4)[rng.integers(0, 4, size=N)]
    res = loaded.evaluate_custom_observable(obs, pin_energy=True, scale_factor=100.0)
    assert res.central.shape == (4,)
    assert np.linalg.eigvalsh(res.cov_tot).min() > 0.0


def test_adapt_pipeline_offline_demo_and_signatures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    res_demo = run_offline_adaptation_demo("t2k_nd280_cc0pi_stv")
    assert res_demo.chi2_after < res_demo.chi2_before
    assert np.all(res_demo.sigma_total >= res_demo.sigma_fit_only)

    # Signature inspection on adapt_to_experimental_release
    src = inspect.getsource(adapt_to_experimental_release)
    assert "world_spec=" not in src
    assert "merge_and_strip_lora(bundle[\"c\"], c_lora_handles)" in src
    assert "merge_and_strip_lora(bundle[\"k\"], k_lora_handles)" in src

    # End-to-end mocked adaptation exercising rate_head + LoRA inject/merge + sample_events(world=...)
    class _RateC(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(32, 32)
            self.rate_head = object()
            self.called_args = None

        def predict_log_sigma_tot(self, channel: str, e_gev, z_or_rows):
            self.called_args = (channel, e_gev.shape, z_or_rows.shape)
            return torch.zeros_like(e_gev), torch.ones_like(e_gev)

    c_mod = _RateC()
    k_mod = _StubK()
    zmap = _StubZMap()

    def _fake_load(*args, **kwargs):
        return {
            "c": c_mod,
            "k": k_mod,
            "zmap": zmap,
            "device": torch.device("cpu"),
            "channels": ["nu14_Ar40"],
            "registry": _make_q60_registry(),
            "contract": {"e_lo": 0.11, "e_hi": 50.0},
        }

    def _fake_sample(bundle, **kwargs):
        assert "world_spec" not in kwargs or kwargs["world_spec"] is None
        assert kwargs["world"] == "0"
        n = int(kwargs["n_events"])
        ip4 = np.zeros((n, 2, 4), dtype=np.float64)
        ip4[:, 0, 0] = np.linspace(0.3, 2.0, n)
        fp4 = np.zeros((n, 2, 4), dtype=np.float64)
        fp4[:, 0, 1] = np.linspace(0.1, 1.0, n)
        return {
            "initial_pdg": np.tile([14, 1000180400], (n, 1)).astype(np.int64),
            "initial_p4": ip4,
            "final_pdg": np.tile([13, 2212], (n, 1)).astype(np.int64),
            "final_p4": fp4,
            "final_mask": np.ones((n, 2), dtype=bool),
        }

    monkeypatch.setattr(sample_cli, "load_m2_generator", _fake_load)
    monkeypatch.setattr(sample_cli, "sample_events", _fake_sample)

    custom = CustomExperimentalRelease(
        name="toy_ar40_adapt",
        channel="nu14_Ar40",
        beamline="toy",
        data=np.array([1.2, 2.4]),
        covariance=np.diag([0.1, 0.2]) ** 2,
        flux_e_lo=np.array([0.2, 1.0]),
        flux_e_hi=np.array([1.0, 3.0]),
        flux_weights=np.array([0.5, 0.5]),
        observable_fn=lambda ev, w=None: np.array([1.0, 2.0]) * (1.0 if w is None else float(np.mean(w))),
    )
    res = adapt_to_experimental_release(
        "dummy.pt",
        custom,
        config=AdaptationConfig(mode="lora", n_events=32, steps=2, lora_rank=2, lora_alpha=2.0),
        out_dir=tmp_path / "adapt_out",
    )
    assert res.chi2_after < res.chi2_before
    assert c_mod.called_args == ("nu14_Ar40", (32,), (16,))
    assert not hasattr(c_mod.lin, "lora_ad")
    assert not hasattr(k_mod.proj, "lora_ad")
    assert (tmp_path / "adapt_out" / "adapted_model.pt").is_file()


@pytest.mark.slow
def test_standalone_zero_mock_qmax60_build_and_sample(tmp_path: Path):
    """In a clean subprocess with all SC_* env vars stripped, build C+K+Context and sample 2 events on CPU."""
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SC_") and k not in ("LB67_CACHE", "T29_V3")}
    clean_env["XDG_CACHE_HOME"] = str(tmp_path / "xdg_cache")
    script = """
import json
import torch
from nutmeg.cli.sample import sample_events
from nutmeg.m2.channels import build_unified_open_catalog
from nutmeg.m2.composition import make_multichan_composition
from nutmeg.m2.fast.config import M2FastConfig
from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
from nutmeg.m2.qmax import verify_k_model_qmax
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
assert ucat["argon_open_count"] == 2214, ucat["argon_open_count"]
assert ucat["nue_class"] == len(ucat["pdg"]) - 1, (ucat["nue_class"], len(ucat["pdg"]))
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
assert getattr(k, "_qmax", None) == 60.0
verify_k_model_qmax(k, 60.0)
k.eval()
c.eval()
ctx.eval()
k._val59 = True
k.cmp_eps = 0.0
bundle = {
    "registry": reg,
    "contract": {"slot_cap": 120, "e_lo": 0.11, "e_hi": 50.0},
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
res = sample_events(bundle, channel="nu14_Ar40", n_events=2, energy_min=0.5, energy_max=3.0, batch_size=2, seed=42)
assert res["n_valid"] == 2, res
assert res["valid_frac"] == 1.0
assert res["max_dp_lab_gev"] < 1e-12
print(json.dumps({
    "argon_open_count": int(ucat["argon_open_count"]),
    "nue_class": int(ucat["nue_class"]),
    "qmax": float(k._qmax),
    "n_valid": int(res["n_valid"]),
    "max_dp_lab_gev": float(res["max_dp_lab_gev"]),
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["argon_open_count"] == 2214
    assert payload["qmax"] == 60.0
    assert payload["n_valid"] == 2
    assert payload["max_dp_lab_gev"] < 1e-12


def test_uq_release_bundle_zero_pytorch_subprocess(tmp_path: Path):
    """Verify UQReleaseBundle imports, saves, loads, and evaluates 112D observables with PyTorch disabled."""
    script = f"""
import sys
sys.modules["torch"] = None
import numpy as np
from nutmeg.uq.jvp_release import UQReleaseBundle
from nutmeg.uq import UQReleaseBundle as UQReleaseBundleFromPkg

assert UQReleaseBundle is UQReleaseBundleFromPkg
rng = np.random.default_rng(1234)
N, K = 256, 112
psi = rng.standard_normal((N, K))
psi -= psi.mean(axis=0, keepdims=True)
Q, _ = np.linalg.qr(psi)
psi_112 = Q * np.sqrt(N)
w0 = np.full(N, 1.0 / N, dtype=np.float64)
E = rng.uniform(0.11, 50.0, size=N)
E_edges = np.geomspace(0.11, 50.0, 9)

bundle = UQReleaseBundle(
    psi_80=psi_112,
    w0=w0,
    t2_boot_alphas=rng.normal(0.0, 0.04, size=(16, K)),
    sigma_alpha_t1=np.eye(K) * 0.015,
    sigma_alpha_bank=np.zeros((K, K)),
    sigma_alpha_prior=np.eye(K) * 0.03,
    heldin_family_alphas=rng.normal(0.0, 0.08, size=(4, K)),
    delta_eff=1.1,
    energy_GeV=E,
    cc_mask=np.ones(N, dtype=bool),
    energy_edges=E_edges,
    metadata={{"basis_recipe": "univ_exp_enu_rff", "tangent_dim": 112}},
)
assert bundle.tangent_dim == 112
p = bundle.save({str(tmp_path / "bundle_112d.npz")!r})
loaded = UQReleaseBundle.load(p)
assert loaded.tangent_dim == 112
obs = np.eye(4)[rng.integers(0, 4, size=N)]
res = loaded.evaluate_custom_observable(obs, pin_energy=True, scale_factor=100.0)
assert res.central.shape == (4,)
assert np.linalg.eigvalsh(res.cov_tot).min() > 0.0
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_configure_hf_proxy_defaults(monkeypatch: pytest.MonkeyPatch):
    from nutmeg.cli.hf import _configure_hf_proxy_defaults

    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8888")
    _configure_hf_proxy_defaults()
    assert os.environ.get("HF_HUB_DISABLE_XET") == "1"

    # Respect explicit user override
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    _configure_hf_proxy_defaults()
    assert os.environ.get("HF_HUB_DISABLE_XET") == "0"


def test_sampled_events_to_h5_arrays_separates_remnant(tmp_path: Path):
    import h5py

    from nutmeg.data.h5_writer import write_generated_h5_shard

    # Construct 3 exact-conservation events in one batch:
    # Event 0: nu_mu (1.5 GeV) + Ar40 -> mu- + p + excited Ar39 remnant (final_variable=True)
    # Event 1: nu_mu (1.8 GeV) + Ar40 -> mu- + p + ground-state Cl39 remnant (final_variable=False)
    # Event 2: nu_mu (1.0 GeV) + H1 (at rest) -> mu- + n (no nuclear remnant)
    m_ar40 = 37.215526
    m_cl39 = 36.289783
    m_p = 0.938272
    m_n = 0.939565

    p_init0 = np.array([[1.5, 0.0, 0.0, 1.5], [m_ar40, 0.0, 0.0, 0.0]], dtype=np.float64)
    p_p0 = np.array([m_p + 0.05, 0.1, 0.0, 0.3], dtype=np.float64)
    p_mu0 = np.array([0.7, -0.1, 0.0, 0.5], dtype=np.float64)
    p_rem0 = p_init0.sum(axis=0) - p_mu0 - p_p0

    p_init1 = np.array([[1.8, 0.0, 0.0, 1.8], [m_ar40, 0.0, 0.0, 0.0]], dtype=np.float64)
    p_p1 = np.array([m_p + 0.08, -0.15, 0.1, 0.35], dtype=np.float64)
    p_mu1 = np.array([0.85, 0.15, -0.1, 0.7], dtype=np.float64)
    p_rem1_3 = p_init1.sum(axis=0)[1:4] - p_mu1[1:4] - p_p1[1:4]
    p_rem1 = np.array([np.sqrt(m_cl39 ** 2 + np.dot(p_rem1_3, p_rem1_3)), *p_rem1_3], dtype=np.float64)

    p_init2 = np.array([[1.0, 0.0, 0.0, 1.0], [m_p, 0.0, 0.0, 0.0]], dtype=np.float64)
    p_mu2 = np.array([0.6, 0.0, 0.0, 0.5], dtype=np.float64)
    p_n2 = p_init2.sum(axis=0) - p_mu2
    assert abs(p_n2[0] - m_n) < 1.0  # kinematic dummy test check

    res = {
        "initial_pdg": np.array([[14, 1000180400], [14, 1000180400], [14, 2212]], dtype=np.int64),
        "initial_p4": np.stack([p_init0, p_init1, p_init2], axis=0),
        "final_pdg": np.array(
            [
                [13, 2212, 1000180390],
                [13, 2212, 1000170390],
                [13, 2112, 0],
            ],
            dtype=np.int64,
        ),
        "final_p4": np.array(
            [
                [p_mu0, p_p0, p_rem0],
                [p_mu1, p_p1, p_rem1],
                [p_mu2, p_n2, [0.0, 0.0, 0.0, 0.0]],
            ],
            dtype=np.float64,
        ),
        "final_mask": np.array([[True, True, True], [True, True, True], [True, True, False]], dtype=bool),
        "final_variable": np.array([[False, False, True], [False, False, False], [False, True, False]], dtype=bool),
    }

    h5_arr = sample_cli.sampled_events_to_h5_arrays(res)
    assert bool(h5_arr["remnant_present"][0]) is True
    assert bool(h5_arr["remnant_present"][1]) is True
    assert bool(h5_arr["remnant_present"][2]) is False
    assert int(h5_arr["remnant_A"][0]) == 39 and int(h5_arr["remnant_Z"][0]) == 18 and int(h5_arr["remnant_N"][0]) == 21
    assert int(h5_arr["remnant_A"][1]) == 39 and int(h5_arr["remnant_Z"][1]) == 17 and int(h5_arr["remnant_N"][1]) == 22
    assert abs(float(h5_arr["remnant_excitation"][1])) < 1e-3
    assert h5_arr["final_pdg"].shape == (3, 2)
    assert np.all(np.abs(h5_arr["final_pdg"]) < 1_000_000_000)

    out_h5 = tmp_path / "sampled_remnant.h5"
    write_generated_h5_shard(out_h5, h5_arr, split="train", overwrite=True)
    with h5py.File(out_h5, "r") as fh:
        g = fh["train"]
        assert g["remnant_present"][0]
        assert g["remnant_present"][1]
        assert not g["remnant_present"][2]
        dp0 = (g["final_p4"][0] * g["final_mask"][0][:, None]).sum(axis=0) + g["remnant_p4"][0] - g["initial_p4"][0].sum(axis=0)
        dp2 = (g["final_p4"][2] * g["final_mask"][2][:, None]).sum(axis=0) + g["remnant_p4"][2] - g["initial_p4"][2].sum(axis=0)
        assert float(np.linalg.norm(dp0)) < 1e-5
        assert float(np.linalg.norm(dp2)) < 1e-5
        assert float(np.linalg.norm(g["p4_residual"][0])) < 1e-12


def test_world_listing_centroid_and_zprime_parsing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # Build a 4-entry registry with 3 unique worlds across 2 generator families (2 GENIE, 1 NEUT)
    reg = {
        "zdim": 4,
        "worlds": [
            {"name": "GENIE", "release": "bank", "tune": "G18_10a"},
            {"name": "GENIE", "release": "bank", "tune": "G18_10a"},  # duplicate channel row
            {"name": "GENIE", "release": "3.4.0", "tune": "AR23_20i"},
            {"name": "NEUT", "release": "5.8.0", "tune": "default"},
        ],
    }
    uniq = sample_cli.list_unique_worlds(reg)
    assert [u["index"] for u in uniq] == [0, 2, 3]
    assert uniq[0]["n_entries"] == 2

    zmap = _StubZMap(zdim=4)
    zmap.e_name = nn.Embedding(4, 4)
    zmap.label_z = lambda idx: zmap.e_name(idx)
    with torch.no_grad():
        zmap.e_name.weight.copy_(
            torch.tensor(
                [
                    [1.0, 0.0, 0.0, 0.0],  # idx 0: GENIE G18_10a
                    [1.0, 0.0, 0.0, 0.0],  # idx 1: duplicate
                    [3.0, 0.0, 0.0, 0.0],  # idx 2: GENIE AR23_20i  -> GENIE mean = [2,0,0,0]
                    [0.0, 4.0, 0.0, 0.0],  # idx 3: NEUT default   -> NEUT mean  = [0,4,0,0]
                ],
                dtype=torch.float32,
            )
        )
    z_bal, meta_bal = sample_cli._compute_centroid_zprime(reg, zmap, family_balanced=True)
    assert np.allclose(z_bal, [1.0, 2.0, 0.0, 0.0])
    assert meta_bal["centroid"] is True and meta_bal["family_balanced"] is True

    z_uni, meta_uni = sample_cli._compute_centroid_zprime(reg, zmap, family_balanced=False)
    assert np.allclose(z_uni, [4.0 / 3.0, 4.0 / 3.0, 0.0, 0.0])
    assert meta_uni["family_balanced"] is False

    # Parse z' from CSV, JSON file, and .npy
    assert np.allclose(sample_cli._parse_zprime_spec("0.1, -0.2, 0.3, 0.4", 4), [0.1, -0.2, 0.3, 0.4])
    jpath = tmp_path / "zp.json"
    jpath.write_text(json.dumps({"z_cent": [1.0, 2.0, 3.0, 4.0]}), encoding="utf-8")
    assert np.allclose(sample_cli._parse_zprime_spec(str(jpath), 4), [1.0, 2.0, 3.0, 4.0])
    npath = tmp_path / "zp.npy"
    np.save(npath, np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64))
    assert np.allclose(sample_cli._parse_zprime_spec(str(npath), 4), [5.0, 6.0, 7.0, 8.0])
    with pytest.raises(ValueError, match="length 4"):
        sample_cli._parse_zprime_spec("1.0,2.0", 4)

    # Verify --list-worlds and --world + --zprime mutual exclusion on sample_main
    ckpt_p = tmp_path / "model.pt"
    torch.save({"model": {}, "step": 100}, ckpt_p)
    (tmp_path / "worlds.json").write_text(json.dumps(reg), encoding="utf-8")

    rc = sample_cli.sample_main(["--model", str(ckpt_p), "--list-worlds"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Unique generator worlds (3):" in out
    assert "GENIE/bank/G18_10a  [default]" in out
    assert "centroid" in out

    with pytest.raises(SystemExit) as exc:
        sample_cli.sample_main(["--model", str(ckpt_p), "--world", "0", "--zprime", "0,0,0,0"])
    assert exc.value.code == 2
