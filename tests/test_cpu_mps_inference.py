"""Tests for CPU and hybrid Apple Silicon MPS M2 inference optimizations."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

import nutmeg._runtime  # noqa: F401
from nutmeg.cli.sample import load_m2_generator, sample_events
from nutmeg.m2.channels import build_unified_open_catalog
from nutmeg.m2.composition import make_multichan_composition
from nutmeg.m2.fast.config import M2FastConfig
from nutmeg.m2.fast_inference import (
    DEFAULT_CPU_K_MAX_SLOTS,
    configure_cpu_inference_threads,
    enable_m2_multichan_fast_inference,
    partition_sorted_k_buckets,
    recommended_cpu_threads,
)
from nutmeg.m2.kinematics import (
    build_multichan_context,
    build_multichan_k,
    ensure_m2_standalone_env,
)
from nutmeg.m2.trainer import build_zmap_from_registry

_STAGING_50GEV = Path(os.environ.get("NUTMEG_TEST_50GEV_DIR", Path.home() / "opt" / "nutmeg-hf-staging" / "nutmeg-m2-50gev"))
_STAGING_UBOONE = Path(os.environ.get("NUTMEG_TEST_UBOONE_DIR", Path.home() / "opt" / "nutmeg-hf-staging" / "nutmeg-m2-microboone-tune"))


def _scratch_registry(slot_cap: int = 120) -> dict:
    return {
        "e_lo": 0.11,
        "e_hi": 50.0,
        "allow_high_e_beyond_9_gev": True,
        "slot_cap": slot_cap,
        "qmax": 60.0,
        "zdim": 16,
        "ndial": 0,
        "channels": {
            "nu14_Ar40": [14, 1000180400],
            "nu14_C12": [14, 1000060120],
            "nu14_p": [14, 2212],
        },
        "worlds": [{"name": "GENIE", "release": "AR23_20i", "tune": "00_000", "key": "g"}],
    }


def _build_scratch_bundle(device: str = "cpu", slot_cap: int = 120) -> dict:
    ensure_m2_standalone_env()
    reg = _scratch_registry(slot_cap=slot_cap)
    ucat = build_unified_open_catalog()
    build_dev = torch.device("cpu")
    zmap = build_zmap_from_registry(reg, 12345, build_dev)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=sorted(reg["channels"].keys()),
        device=build_dev,
        seed=12345,
        rate_head=True,
        rate_knots=16,
        rate_mode="direct_log_sigma_over_e",
        e_lo=0.11,
        e_hi=50.0,
        slot_cap=slot_cap,
        allow_high_e_beyond_9_gev=True,
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=12345,
        device=build_dev,
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone="base",
        slot_cap=slot_cap,
        qmax=60.0,
    )
    ctx = build_multichan_context(ucat, k_backbone="base").to(build_dev)
    c.eval()
    k.eval()
    ctx.eval()
    k._val59 = True
    k.cmp_eps = 0.0
    req_dev = torch.device(device)
    enable_m2_multichan_fast_inference(c, ucat, device=req_dev, k_model=k)
    return {
        "registry": reg,
        "contract": {"slot_cap": slot_cap, "e_lo": 0.11, "e_hi": 50.0},
        "ucat": ucat,
        "c": c,
        "k": k,
        "k_trainer": k_trainer,
        "context": ctx,
        "zmap": zmap,
        "device": req_dev,
        "channels": sorted(reg["channels"].keys()),
        "adapted_meta": None,
    }


def test_build_unified_open_catalog_cache_roundtrip():
    rebuilt = build_unified_open_catalog(force_rebuild=True)
    cached = build_unified_open_catalog(force_rebuild=False)
    assert set(rebuilt.keys()) == set(cached.keys())
    for key in rebuilt:
        v_a, v_b = rebuilt[key], cached[key]
        if torch.is_tensor(v_a):
            assert torch.equal(v_a, v_b), f"Mismatch in tensor {key}"
        else:
            assert v_a == v_b, f"Mismatch in {key}"


def test_cpu_thread_config_respects_omp_env(monkeypatch: pytest.MonkeyPatch):
    prev = torch.get_num_threads()
    try:
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        assert recommended_cpu_threads() == 3
        torch.set_num_threads(2)
        assert configure_cpu_inference_threads() == 3
        assert torch.get_num_threads() == 3

        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        rec = recommended_cpu_threads()
        assert 1 <= rec <= (os.cpu_count() or 8)
        configured = configure_cpu_inference_threads()
        assert configured == rec
        assert torch.get_num_threads() == rec
    finally:
        torch.set_num_threads(prev)


def test_partition_sorted_k_buckets_cpu_budget():
    n_slots = torch.tensor([3, 30, 5, 4, 22, 6, 3, 18, 4, 5], dtype=torch.long)
    buckets = partition_sorted_k_buckets(n_slots, max_slots=DEFAULT_CPU_K_MAX_SLOTS)
    merged = torch.cat(buckets).sort().values
    assert torch.equal(merged, torch.arange(len(n_slots)))

    tight = partition_sorted_k_buckets(n_slots, max_slots=40)
    assert len(tight) > 1
    for b in tight:
        assert int(len(b)) * int(n_slots[b].max().item()) <= 40


def test_fast_masks_exact_parity_cap120():
    ensure_m2_standalone_env()
    ucat = build_unified_open_catalog()
    reg = _scratch_registry(slot_cap=120)
    zmap = build_zmap_from_registry(reg, 123, torch.device("cpu"))
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=["nu14_Ar40", "nu14_C12", "nu14_p"],
        device="cpu",
        seed=123,
        slot_cap=120,
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
    )
    g = torch.Generator().manual_seed(99)
    for ch in ("nu14_Ar40", "nu14_C12", "nu14_p"):
        tbl = c.reactions[ch]
        B = 64
        last = torch.randint(0, 20, (B,), generator=g)
        budget = torch.randint(1, 119, (B,), generator=g)
        W = torch.DoubleTensor(B).uniform_(1.2, 10.0)
        E = tbl.energy(W)
        M = torch.DoubleTensor(B).uniform_(0.0, 2.0)
        X = tbl.init_tensor[None] - torch.randint(-3, 4, (B, 4), generator=g)
        # Include repeated t=0 rows and out-of-pack-range coordinates
        last[:16] = 0
        budget[:16] = 119
        X[:16] = tbl.init_tensor[None]
        M[:16] = 0.0

        # Reference unoptimized two_level evaluation
        tokens = torch.arange(len(tbl.part))
        allowed_ref = (tokens[None] >= last[:, None]) & (budget[:, None] >= 1)
        row, tok = allowed_ref.nonzero(as_tuple=True)
        nx = X[row] - tbl.qtok[tok]
        nm = M[row] + tbl.mtok[tok]
        eq = nx[:, 0:1].long()
        eb = nx[:, 1:2].long()
        ele = nx[:, 2:3].long()
        elm = nx[:, 3:4].long()
        dq = eq - tbl.nucZ[None, :]
        db = eb - tbl.nucA[None, :]
        particle_ref = tbl.two_level.value(
            tok.long()[:, None].expand_as(db),
            (budget[row] - 1).long()[:, None].expand_as(db),
            torch.stack((db, dq, ele.expand_as(db), elm.expand_as(db)), dim=-1),
        )
        res_ref, _ = tbl._finish_eager_with_particle(
            particle_ref, torch.isfinite(particle_ref), nm, W[row], E[row]
        )
        allowed_ref[row, tok] = res_ref
        eos = tbl.mode_masks(X, M, W, E).any(dim=1)
        m_ref = torch.cat((allowed_ref, eos[:, None]), dim=1)

        m_fast, l_fast = tbl.masks(last, budget, X, M, W, E)
        assert torch.equal(m_ref, m_fast), f"Bitwise mask mismatch on {ch}"
        assert torch.all(torch.isfinite(l_fast) | (l_fast == float("inf")))


def test_enable_fast_inference_cpu_installs_safe_subset():
    import chart91

    bundle = _build_scratch_bundle(device="cpu", slot_cap=120)
    assert getattr(bundle["c"], "_m2_fast_c_sample_installed", False) is True
    assert chart91.INVERSE_IMPLEMENTATION == "reuse"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS not available")
def test_mps_hybrid_scratch_model():
    bundle = _build_scratch_bundle(device="mps", slot_cap=120)
    assert getattr(bundle["c"], "_m2_mps_hybrid_installed", False) is True
    assert getattr(bundle["k"], "_m2_mps_hybrid_installed", False) is True
    res = sample_events(bundle, channel="nu14_Ar40", n_events=8, energy_min=0.5, energy_max=3.0, batch_size=8, seed=7)
    assert res["n_valid"] == 8
    assert res["valid_frac"] == 1.0
    assert res["max_dp_lab_gev"] < 1e-12


@pytest.mark.skipif(not _STAGING_50GEV.is_dir(), reason="Staged nutmeg-m2-50gev not available")
def test_cpu_sampling_real_50gev_and_microboone():
    b50 = load_m2_generator(str(_STAGING_50GEV), device="cpu")
    r50 = sample_events(b50, channel="nu14_Ar40", n_events=32, world="0", batch_size=32, seed=42)
    assert r50["valid_frac"] == 1.0
    assert r50["max_dp_lab_gev"] < 1e-12

    if _STAGING_UBOONE.is_dir():
        bub = load_m2_generator(str(_STAGING_UBOONE), device="cpu")
        rub = sample_events(bub, channel="nu14_Ar40", n_events=32, world="adapted", batch_size=32, seed=42)
        assert rub["valid_frac"] == 1.0
        assert rub["max_dp_lab_gev"] < 1e-12


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and _STAGING_50GEV.is_dir()),
    reason="MPS or staged nutmeg-m2-50gev not available",
)
def test_mps_hybrid_sampling_real_50gev():
    b50 = load_m2_generator(str(_STAGING_50GEV), device="mps")
    assert getattr(b50["c"], "_m2_mps_hybrid_installed", False) is True
    r50 = sample_events(b50, channel="nu14_Ar40", n_events=32, world="0", batch_size=32, seed=42)
    assert r50["valid_frac"] == 1.0
    assert r50["max_dp_lab_gev"] < 1e-12


def test_cgroup_quota_parsers_and_omp_restore(monkeypatch: pytest.MonkeyPatch):
    from nutmeg.m2.fast_inference import _parse_cgroup_v1_quota, _parse_cgroup_v2_cpu_max

    assert _parse_cgroup_v2_cpu_max("100000 100000\n") == 1
    assert _parse_cgroup_v2_cpu_max("400000 100000\n") == 4
    assert _parse_cgroup_v2_cpu_max("150000 100000\n") == 2
    assert _parse_cgroup_v2_cpu_max("max 100000\n") is None

    assert _parse_cgroup_v1_quota("100000\n", "100000\n") == 1
    assert _parse_cgroup_v1_quota("400000\n", "100000\n") == 4
    assert _parse_cgroup_v1_quota("-1\n", "100000\n") is None

    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        monkeypatch.setenv("OMP_NUM_THREADS", "1")
        assert recommended_cpu_threads() == 1
        assert configure_cpu_inference_threads() == 1
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(prev_threads)


def test_scheduler_cpu_limit_and_condor_job_ad(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import nutmeg.m2.fast_inference as fi
    from nutmeg.m2.fast_inference import _parse_condor_job_ad_cpus, _scheduler_cpu_limit

    assert _parse_condor_job_ad_cpus('MachineAttrCpus0 = 1\nCpus = "1"\nRequestCpus = 2\n') == 1
    assert _parse_condor_job_ad_cpus("RequestCpus = 3\nMemoryProvisioned = 6000\n") == 3
    assert _parse_condor_job_ad_cpus("# comment\nMemory = 3000\n") is None

    job_ad = tmp_path / ".job.ad"
    job_ad.write_text('Cpus = "1"\nRequestCpus = 1\nMemoryProvisioned = 3000\n', encoding="utf-8")
    monkeypatch.setenv("_CONDOR_JOB_AD", str(job_ad))
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("PBS_NP", raising=False)
    monkeypatch.delenv("LSB_DJOB_NUMPROC", raising=False)
    assert _scheduler_cpu_limit() == 1

    monkeypatch.delenv("_CONDOR_JOB_AD", raising=False)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4(x2)")
    assert _scheduler_cpu_limit() == 4

    # Verify recommended_cpu_threads honors _CONDOR_JOB_AD on Linux even when OMP_NUM_THREADS is unset
    monkeypatch.setenv("_CONDOR_JOB_AD", str(job_ad))
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(fi.sys, "platform", "linux")
    monkeypatch.setattr(fi, "_linux_effective_cpu_count", lambda: 40)
    assert fi.recommended_cpu_threads() == 1

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert fi.recommended_cpu_threads() == 2
