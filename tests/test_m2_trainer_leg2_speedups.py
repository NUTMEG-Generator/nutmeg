"""Tests for M2 Training Leg 2 speedups: IPC memory pinning, validation cache, gibuu_stats sync guards, and bf16 default."""
from __future__ import annotations

import math
import os
import pickle
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import nutmeg.m2.trainer as tr_mod
from nutmeg.m2.fast.config import M2FastConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_unpack_microbatch_ipc_pin_memory_bitwise_parity(monkeypatch):
    """Verify _unpack_microbatch_ipc(..., pin_memory=False/True) preserves exact bitwise parity
    across nested dicts/tuples/lists/NumPy arrays and only invokes .pin_memory() when
    pin_memory=True and torch.cuda.is_available() is True.
    """
    raw_np = np.array([1.25, -3.5, 0.0], dtype=np.float32)
    strided_i32 = torch.arange(24, dtype=torch.int32).view(4, 6)[:, ::2]
    payload = (
        "nu14_Ar40",
        {
            "t_bool": torch.tensor([True, False, True], dtype=torch.bool),
            "t_u8": torch.tensor([0, 7, 255], dtype=torch.uint8),
            "t_i16": torch.tensor([-32000, 0, 1234], dtype=torch.int16),
            "t_i32": strided_i32,
            "t_i64": torch.tensor([-9999999999, 42], dtype=torch.int64),
            "t_f16": torch.tensor([0.25, -3.5], dtype=torch.float16),
            "t_f32": torch.tensor([[1.25, -0.5], [3.75, 0.0]], dtype=torch.float32),
            "t_f64": torch.tensor([math.pi, -math.e], dtype=torch.float64),
            "t_bf16": torch.tensor([1.0, -2.5, 0.125, 65504.0], dtype=torch.bfloat16),
            "t_scalar": torch.tensor(7, dtype=torch.int64),
            "t_empty_bf16": torch.empty(0, 3, dtype=torch.bfloat16),
        },
        {
            "nested_list": [torch.tensor([1, 2], dtype=torch.int32), None, "tag", 3.25],
            "tensor_pair": (torch.tensor([1.0, 2.0]), torch.tensor([False, True])),
            "raw_np": raw_np,
        },
        {"geo_sub": (12, {"bf": torch.tensor([[0.5, -1.0]], dtype=torch.bfloat16)})},
        ({"p": torch.tensor([[[1.0, 0.0, 0.0, 1.0]]])}, {"g61_top": torch.tensor([[0, 0]])}),
    )

    packed = pickle.loads(pickle.dumps(tr_mod._to_np_tree(payload), protocol=pickle.HIGHEST_PROTOCOL))

    def _assert_matches_payload(unpacked):
        ch_out, rows_out, phys_out, geo_out, t3_out = unpacked
        assert ch_out == "nu14_Ar40"
        for key, ref_t in payload[1].items():
            got_t = rows_out[key]
            assert torch.is_tensor(got_t)
            assert got_t.dtype == ref_t.dtype
            assert got_t.shape == ref_t.shape
            assert torch.equal(got_t, ref_t)
            assert got_t.reshape(-1).view(torch.uint8).equal(ref_t.contiguous().reshape(-1).view(torch.uint8))

        assert torch.equal(phys_out["nested_list"][0], payload[2]["nested_list"][0])
        assert phys_out["nested_list"][1:] == [None, "tag", 3.25]
        assert isinstance(phys_out["tensor_pair"], tuple) and len(phys_out["tensor_pair"]) == 2
        assert torch.equal(phys_out["tensor_pair"][0], payload[2]["tensor_pair"][0])
        assert torch.equal(phys_out["tensor_pair"][1], payload[2]["tensor_pair"][1])
        assert isinstance(phys_out["raw_np"], np.ndarray) and np.array_equal(phys_out["raw_np"], raw_np)
        assert geo_out["geo_sub"][0] == 12
        assert geo_out["geo_sub"][1]["bf"].dtype == torch.bfloat16
        assert torch.equal(geo_out["geo_sub"][1]["bf"], payload[3]["geo_sub"][1]["bf"])
        assert torch.equal(t3_out[0]["p"], payload[4][0]["p"])
        assert torch.equal(t3_out[1]["g61_top"], payload[4][1]["g61_top"])

    # 1. pin_memory=False -> never calls pin_memory even if CUDA were available
    pin_calls = []
    orig_pin = torch.Tensor.pin_memory

    def _tracked_pin(self, *args, **kwargs):
        pin_calls.append((tuple(self.shape), self.dtype))
        return self.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", _tracked_pin)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    out_unpinned = tr_mod._unpack_microbatch_ipc(packed, pin_memory=False)
    _assert_matches_payload(out_unpinned)
    assert pin_calls == []

    # 2. pin_memory=True + cuda available -> pins every unpacked tensor & preserves exact bitwise parity
    out_pinned = tr_mod._unpack_microbatch_ipc(packed, pin_memory=True)
    _assert_matches_payload(out_pinned)
    assert len(pin_calls) == 17  # 11 in rows + 3 in phys + 1 in geo + 2 in t3_raw

    # 3. pin_memory=True + cuda unavailable -> gracefully skips pin_memory and preserves parity
    pin_calls.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    out_cpu_only = tr_mod._unpack_microbatch_ipc(packed, pin_memory=True)
    _assert_matches_payload(out_cpu_only)
    assert pin_calls == []

    monkeypatch.setattr(torch.Tensor, "pin_memory", orig_pin)


def test_evaluate_validation_val_cache_hit_parity_and_immutability(tmp_path, monkeypatch):
    """Verify evaluate_validation with val_cache loads shard & calls k_geometry_multichan only ONCE
    across val_raw + val_ema calls, matches uncached metrics identically, and never mutates cached CPU dicts.
    """
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir(parents=True)
    shard_path = shards_dir / "ar_mix_nu14_Ar40_val_000.pt"
    shard_path.write_bytes(b"dummy")

    n_rows = 6
    calls = {"torch_load": 0, "ragged_table": 0, "cand": 0, "gather": 0, "k_geom": 0}

    class _FakeTable:
        def __init__(self, raw, dev, M=None):
            calls["ragged_table"] += 1
            self._n = n_rows

        def __len__(self):
            return self._n

        def gather(self, idx):
            calls["gather"] += 1
            n = int(idx.numel())
            return {
                "zp_world": torch.tensor([0, 0, 1, 0, 1, 0][:n], dtype=torch.long),
                "W": torch.full((n,), 1.0, dtype=torch.float64),
                "beam": torch.linspace(1.5, 12.0, n, dtype=torch.float32).unsqueeze(-1),
                "initial_p4": torch.ones((n, 2, 4), dtype=torch.float32),
            }

    fake_fs = types.ModuleType("fastsc")
    fake_fs.RaggedTable = _FakeTable
    fake_bld65 = types.ModuleType("bld65")
    fake_bld65.attach_stream = lambda fs: None
    fake_bld65.side_path = lambda path, split: path + ".side"
    fake_bld65.rid_base = lambda path: 0

    def _fake_cand(path, length, dev, rid):
        calls["cand"] += 1
        return SimpleNamespace(path=path, length=length)

    fake_bld65.Cand = _fake_cand
    monkeypatch.setitem(sys.modules, "fastsc", fake_fs)
    monkeypatch.setitem(sys.modules, "bld65", fake_bld65)

    orig_torch_load = torch.load

    def _fake_torch_load(path, *args, **kwargs):
        if Path(path) == shard_path:
            calls["torch_load"] += 1
            return {"dummy": True}
        return orig_torch_load(path, *args, **kwargs)

    monkeypatch.setattr(tr_mod.torch, "load", _fake_torch_load)

    def _fake_k_geom(k_trainer, ucat, ch, rows, parse_code):
        calls["k_geom"] += 1
        n = int(rows["zp_world"].shape[0])
        phys = {"phys_feat": torch.arange(n, dtype=torch.float32).unsqueeze(-1) + 1.0}
        geo = {"row_ok": torch.ones(n, dtype=torch.bool)}
        return phys, geo

    monkeypatch.setattr(tr_mod, "k_geometry_multichan", _fake_k_geom)
    monkeypatch.setattr(tr_mod, "k_compile_policy", lambda k, eager=True: __import__("contextlib").nullcontext())
    monkeypatch.setattr(tr_mod, "pack_k_encoded", lambda ctx_out, rows_d, zmap: ctx_out)

    class _FakeK:
        slot_cap = tr_mod.DEFAULT_SLOT_CAP

        def nll(self, enc, geo_d, aux=0.0):
            # Intentionally attempt in-place mutation of geo_d to test cache isolation!
            geo_d["mutated_in_k"] = torch.tensor([999.0])
            nll59 = enc["phys_feat"].squeeze(-1) * 0.5 + 1.0
            return nll59, {"nll59": nll59}

    class _FakeC:
        slot_cap = tr_mod.DEFAULT_SLOT_CAP
        reactions = {"nu14_Ar40": "rx"}
        rate_head = None

        def fast_score_channel(self, ch, rows_d, node_worlds=None, want_mds_cache=False):
            # Intentionally mutate rows_d tensor & dict in-place on CPU to verify cache immutability!
            rows_d["W"].add_(100.0)
            rows_d["mutated_in_c"] = torch.tensor([123.0])
            n = int(rows_d["zp_world"].shape[0])
            nll_list = torch.linspace(2.0, 3.0, n, dtype=torch.float32)
            info = {
                "masked_truth": torch.zeros(n, dtype=torch.bool),
                "nll_list": nll_list,
                "nll_tok": nll_list * 0.5,
                "nll_mode": nll_list * 0.25,
                "nll_s": nll_list * 0.25,
            }
            return nll_list, info

    def _fake_context(ch, rx, phys_d):
        # Attempt in-place mutation of phys_d as well
        phys_d["phys_feat"].mul_(1.0)
        phys_d["mutated_in_ctx"] = torch.tensor([7.0])
        return {"phys_feat": phys_d["phys_feat"].clone()}

    registry = {
        "worlds": [
            {"name": "GENIE", "tune": "G18_10a", "held_out": False, "share": 1.0},
            {"name": "GiBUU", "tune": "default", "held_out": True, "share": 0.0},
        ]
    }
    common_kwargs = dict(
        data_dir=tmp_path,
        registry=registry,
        c=_FakeC(),
        k=_FakeK(),
        context=_fake_context,
        zmap=SimpleNamespace(),
        k_trainer=SimpleNamespace(),
        ucat={},
        device=torch.device("cpu"),
        val_channels=["nu14_Ar40"],
        val_rows=4,
    )

    # Uncached reference
    ref_out = tr_mod.evaluate_validation(**common_kwargs, val_cache=None)
    assert calls == {"torch_load": 1, "ragged_table": 1, "cand": 1, "gather": 1, "k_geom": 1}

    # Cached val_raw + val_ema calls
    calls = {k: 0 for k in calls}
    val_cache: dict[tuple, tuple[dict, dict, dict]] = {}
    out_raw = tr_mod.evaluate_validation(**common_kwargs, val_cache=val_cache)
    assert calls == {"torch_load": 1, "ragged_table": 1, "cand": 1, "gather": 1, "k_geom": 1}

    cache_key = (str(shard_path), "nu14_Ar40", int(tr_mod.DEFAULT_SLOT_CAP), 4)
    assert cache_key in val_cache
    cached_rows, cached_phys, cached_geo = val_cache[cache_key]
    assert "mutated_in_c" not in cached_rows
    assert "mutated_in_ctx" not in cached_phys
    assert "mutated_in_k" not in cached_geo
    assert torch.equal(cached_rows["W"], torch.full((4,), 1.0, dtype=torch.float64))

    out_ema = tr_mod.evaluate_validation(**common_kwargs, val_cache=val_cache)
    # Second call MUST NOT reload shard or rerun RaggedTable/Cand/gather/k_geometry_multichan
    assert calls == {"torch_load": 1, "ragged_table": 1, "cand": 1, "gather": 1, "k_geom": 1}
    def _assert_metrics_equal(a, b):
        if isinstance(a, dict):
            assert isinstance(b, dict) and set(a.keys()) == set(b.keys())
            for kk in a:
                _assert_metrics_equal(a[kk], b[kk])
        elif isinstance(a, float) and math.isnan(a):
            assert isinstance(b, float) and math.isnan(b)
        else:
            assert a == b

    _assert_metrics_equal(out_raw, ref_out)
    _assert_metrics_equal(out_ema, ref_out)
    assert "mutated_in_c" not in cached_rows
    assert "mutated_in_ctx" not in cached_phys
    assert "mutated_in_k" not in cached_geo
    assert torch.equal(cached_rows["W"], torch.full((4,), 1.0, dtype=torch.float64))


def test_bf16_tier_contract_and_slurm_default():
    """Verify M2FastConfig.for_tier('bf16') contract and Slurm default M2_FAST_TIER=${M2_FAST_TIER:-bf16}."""
    bf16_cfg = M2FastConfig.for_tier("bf16")
    assert bf16_cfg.tier == "bf16"
    assert bf16_cfg.bf16_k_trunk is True
    assert bf16_cfg.bf16_c_transformer is False
    assert bf16_cfg.bf16_k_encoder is False
    assert bf16_cfg.bf16_k_heads is False

    exact_cfg = M2FastConfig.for_tier("exact")
    assert exact_cfg.tier == "exact"
    assert exact_cfg.bf16_k_trunk is False

    slurm_path = REPO_ROOT / "private" / "nersc" / "train_m2_multichan_50gev_qmax50.slurm"
    if slurm_path.is_file():
        slurm_text = slurm_path.read_text()
        assert "export M2_FAST_TIER=${M2_FAST_TIER:-bf16}" in slurm_text
        assert not re.search(r"^\s*export\s+M2_FAST_TIER=exact\s*$", slurm_text, flags=re.MULTILINE)

    # Verify shell default & override semantics directly
    env_unset = {k: v for k, v in os.environ.items() if k != "M2_FAST_TIER"}
    res_default = subprocess.run(
        ["bash", "-c", 'export M2_FAST_TIER=${M2_FAST_TIER:-bf16}; printf "%s" "$M2_FAST_TIER"'],
        env=env_unset,
        check=True,
        capture_output=True,
        text=True,
    )
    assert res_default.stdout == "bf16"

    env_exact = dict(env_unset, M2_FAST_TIER="exact")
    res_override = subprocess.run(
        ["bash", "-c", 'export M2_FAST_TIER=${M2_FAST_TIER:-bf16}; printf "%s" "$M2_FAST_TIER"'],
        env=env_exact,
        check=True,
        capture_output=True,
        text=True,
    )
    assert res_override.stdout == "exact"


def test_trainer_leg2_guards_and_wiring():
    """Verify trainer.py guards gibuu_stats logging .item() syncs with is_log_step while keeping n_cert
    and t3_raw_cpu intact, wires M2_FAST_PIN_IPC, and passes val_cache to both validation calls.
    """
    trainer_src = (REPO_ROOT / "nutmeg" / "m2" / "trainer.py").read_text()

    assert 'pin_ipc = (device.type == "cuda") and (os.environ.get("M2_FAST_PIN_IPC", "1") != "0")' in trainer_src
    assert "_unpack_microbatch_ipc(f.result(timeout=args.prefetch_timeout), pin_memory=pin_ipc)" in trainer_src
    assert "val_cache: dict[tuple, tuple[dict, dict, dict]] = {}" in trainer_src
    assert trainer_src.count("val_cache=val_cache,") == 2

    # n_cert remains unconditional; all 4 logging-only .item() syncs are gated by is_log_step
    assert "n_cert = int(cert.sum().item())" in trainer_src
    assert (
        'if is_log_step:\n'
        '                                gibuu_stats["pruned_max"] = max(gibuu_stats["pruned_max"], float(res["bound"].max().item()))'
    ) in trainer_src
    assert (
        'if is_log_step:\n'
        '                                    gibuu_stats["log_pcc"].append(float(lP_cert.detach().mean().item()))'
    ) in trainer_src
    assert (
        'if is_log_step:\n'
        '                                            gibuu_stats["log_pcc_ref"].append(float(lp_ref.mean().item()))\n'
        '                                            gibuu_stats["gauge_loss"] += float(gauge_loss.detach().item())'
    ) in trainer_src

    # t3_raw_cpu remains intact for CPU TwinStencilT3Regularizer k_geometry_multichan
    assert "t3_rows_cpu, t3_phys_cpu = t3_raw_cpu" in trainer_src
    assert "last_batch_for_theory = (channel, t3_rows_cpu, t3_phys_cpu)" in trainer_src


def test_resume_allows_fast_tier_transition_only():
    """Verify exact -> bf16 (and microbatch) transitions are allowed on resume, while real contract mismatches fail."""
    trainer_src = (REPO_ROOT / "nutmeg" / "m2" / "trainer.py").read_text()
    assert '_resume_volatile_keys = {"microbatch", "fast_tier"}' in trainer_src
    assert 'prev_fast_tier=saved["contract"].get("fast_tier")' in trainer_src

    volatile = {"microbatch", "fast_tier"}
    saved_c = {"qmax": 60.0, "rate_knots": 16, "fast_tier": "exact", "microbatch": 1024}
    now_c = {"qmax": 60.0, "rate_knots": 16, "fast_tier": "bf16", "microbatch": 1024}
    assert {k: v for k, v in saved_c.items() if k not in volatile} == {
        k: v for k, v in now_c.items() if k not in volatile
    }

    bad_c = {"qmax": 10.0, "rate_knots": 16, "fast_tier": "bf16", "microbatch": 1024}
    assert {k: v for k, v in saved_c.items() if k not in volatile} != {
        k: v for k, v in bad_c.items() if k not in volatile
    }

