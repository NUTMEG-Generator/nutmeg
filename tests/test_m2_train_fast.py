"""Unit and numerical parity tests for nutmeg.m2.fast."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nutmeg.m2.fast.config import DEFAULT_CONFIG_PATH, M2FastConfig, load_defaults_json
from nutmeg.m2.fast.trainer_fast import FastFlatGrad, configure_inductor
from nutmeg.m2.models.chooser63 import _FastChooserLogp
from nutmeg.m2.models.composition_c76_fast import (
    _FastCPrepFeats,
    _FastMultiCBucketForward,
    _FastMultiCPostHead,
)
from nutmeg.m2.models.trunk90 import _FastTrunk90Blocks


def test_config_tiers_and_env_overrides(monkeypatch):
    off = M2FastConfig.for_tier("off")
    assert off.tier == "off"
    assert not off.c_fast_support
    assert not off.k_fast_trunk
    assert not off.bf16_k_trunk
    assert off.builder_workers == 1

    exact = M2FastConfig.for_tier("exact")
    assert exact.tier == "exact"
    assert exact.c_fast_support and exact.c_batched_sterm and exact.c_compile and exact.c_compile_nll
    assert exact.k_fast_trunk and exact.k_compile_trunk and exact.k_clean_graphs and exact.k_c2f52
    assert exact.k_cache_chooser_live65 and exact.k_compile_chooser
    assert exact.single_canon_build and exact.builder_workers == 2
    assert exact.mds_fast_choose and exact.mds_nograd_k and exact.mds_reuse_c_cache and exact.ddp_overlap_k_sync
    assert not (exact.bf16_k_trunk or exact.bf16_c_transformer or exact.bf16_k_encoder or exact.bf16_k_heads)

    bf16 = M2FastConfig.for_tier("bf16")
    assert bf16.tier == "bf16"
    assert bf16.bf16_k_trunk is True
    assert bf16.bf16_c_transformer is False  # launch/cast-bound at d=256 under MPS; opt-in via M2_FAST_BF16_C=1
    assert bf16.bf16_k_encoder is False      # avoids extra graph breaks; opt-in via M2_FAST_BF16_K_ENC=1
    assert bf16.bf16_k_heads is False        # explicitly disabled due to compile/latency/precision regression

    with pytest.raises(ValueError, match="Unknown M2_FAST_TIER"):
        M2FastConfig.for_tier("fp8")

    monkeypatch.setenv("M2_FAST_TIER", "exact")
    monkeypatch.setenv("M2_FAST_BF16_TRUNK", "1")
    monkeypatch.setenv("M2_FAST_BUILDER_WORKERS", "3")
    monkeypatch.setenv("M2_FAST_C2F52", "0")
    env_cfg = M2FastConfig.from_env()
    assert env_cfg.tier == "exact"
    assert env_cfg.bf16_k_trunk is True
    assert env_cfg.bf16_c_transformer is False
    assert env_cfg.builder_workers == 3
    assert env_cfg.k_c2f52 is False


def test_fast_flatgrad_partition_and_norm_parity():
    torch.manual_seed(0)
    k_p1 = nn.Parameter(torch.randn(16, 8))
    k_p2 = nn.Parameter(torch.randn(12))
    z_p1 = nn.Parameter(torch.randn(5, 4))
    z_p2 = nn.Parameter(torch.randn(3))
    params = [k_p1, z_p1, k_p2, z_p2]

    fg = FastFlatGrad(params, world=1, zmap_params=[z_p1, z_p2])
    assert fg.k_only_end == k_p1.numel() + k_p2.numel()
    assert fg.flat.numel() == sum(p.numel() for p in params)

    fg.zero()
    for p, v in zip(params, fg.views):
        assert p.grad is v
        assert torch.all(p.grad == 0)

    # Verify non-zmap grads land strictly inside [0 : k_only_end] and zmap grads in [k_only_end:]
    loss_k = (k_p1.pow(2).sum() * 0.5) + (k_p2 * 2.0).sum()
    loss_k.backward()
    assert torch.all(fg.flat[fg.k_only_end :] == 0)
    assert fg.flat[: fg.k_only_end].norm().item() > 0

    loss_z = (z_p1.pow(2).sum() * 0.3) - (z_p2 * 1.5).sum()
    loss_z.backward()
    assert fg.flat[fg.k_only_end :].norm().item() > 0

    ref_norm = torch.nn.utils.get_total_norm([p.grad for p in params], 2.0)
    fast_norm = torch.linalg.vector_norm(fg.flat)
    assert torch.allclose(fast_norm, ref_norm, rtol=1e-6, atol=1e-6)

    ref_sq64 = sum(p.grad.double().square().sum() for p in params)
    fast_sq64 = torch.linalg.vector_norm(fg.flat, dtype=torch.float64).square()
    assert torch.allclose(fast_sq64, ref_sq64, rtol=1e-12, atol=1e-12)


def test_fast_flatgrad_async_ddp_overlap_race_free(monkeypatch):
    """Verify async non-zmap K all-reduce does not race with subsequent zmap accumulation."""
    import torch.distributed as dist

    torch.manual_seed(3)
    k_p = nn.Parameter(torch.randn(10, 4))
    z_p = nn.Parameter(torch.randn(6))
    fg = FastFlatGrad([k_p, z_p], world=2, zmap_params=[z_p])
    fg.zero()

    # Step 1: K backward populates k_p.grad and initial z_p.grad
    k_init = torch.randn_like(k_p)
    z_init = torch.randn_like(z_p)
    k_p.grad.copy_(k_init)
    z_p.grad.copy_(z_init)

    pending = []

    class _FakeWork:
        def __init__(self, tensor):
            self.tensor = tensor
            self.waited = False

        def wait(self):
            # Simulate second rank contributing identical gradients (2x sum)
            self.tensor.mul_(2.0)
            self.waited = True

    def fake_all_reduce(tensor, async_op=False):
        if async_op:
            w = _FakeWork(tensor)
            pending.append(w)
            return w
        tensor.mul_(2.0)
        return None

    monkeypatch.setenv("SC_IPC_REDUCE", "0")
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    # Launch async K-only all-reduce while z_p is still about to receive C + MDS grads
    fg.start_async_k_only()
    assert len(pending) == 1 and not pending[0].waited

    # Step 2: C + MDS backward accumulates additional gradients into z_p ONLY
    z_c_mds = torch.randn_like(z_p)
    z_p.grad.add_(z_c_mds)

    # Step 3: Finalize sync
    fg()
    assert pending[0].waited

    expected_k = 2.0 * k_init
    expected_z = 2.0 * (z_init + z_c_mds)
    assert torch.allclose(k_p.grad, expected_k, rtol=1e-6, atol=1e-6)
    assert torch.allclose(z_p.grad, expected_z, rtol=1e-6, atol=1e-6)

    # Check gradient-noise statistics (|g_local|^2, |g_global|^2)
    sl_expected = k_init.double().pow(2).sum() + (z_init + z_c_mds).double().pow(2).sum()
    sg_expected = expected_k.double().pow(2).sum() + expected_z.double().pow(2).sum()
    assert torch.allclose(fg.noise[0], sl_expected, rtol=1e-12, atol=1e-12)
    assert torch.allclose(fg.noise[1], sg_expected, rtol=1e-12, atol=1e-12)


class _DummyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class _DummyTrunkBlock(nn.Module):
    def __init__(self, d: int = 32, h: int = 4):
        super().__init__()
        self.h = h
        self.dh = d // h
        self.n1 = _DummyRMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = _DummyRMSNorm(self.dh)
        self.kn = _DummyRMSNorm(self.dh)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = _DummyRMSNorm(d)
        self.f1 = nn.Linear(d, 4 * d)
        self.f2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, h: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
        nx = self.n1(h)
        B, L, D = nx.shape
        qkv = self.qkv(nx).view(B, L, 3, self.h, self.dh)
        q, k, v = qkv.unbind(dim=2)
        q = self.qn(q).transpose(1, 2)
        k = self.kn(k).transpose(1, 2)
        v = v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        h = h + self.o(a.transpose(1, 2).reshape(B, L, D))
        h = h + self.f2(F.gelu(self.f1(self.n2(h))))
        return h


def test_fast_trunk90_blocks_forward_and_backward_parity():
    torch.manual_seed(42)
    B, L, D = 8, 13, 32
    trunk = SimpleNamespace(
        blocks=nn.ModuleList([_DummyTrunkBlock(D, 4) for _ in range(2)]),
        out_norm=_DummyRMSNorm(D),
    )
    fast = _FastTrunk90Blocks(trunk, use_bf16=False)

    x_ref = torch.randn(B, L, D, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)
    i = torch.arange(L)
    causal = (i[None, :] <= i[:, None])[None, None]

    # Reference forward
    h = x_ref
    for blk in trunk.blocks:
        h = blk(h, causal)
    y_ref = trunk.out_norm(h)

    # Fast forward (is_causal=True, allow=None)
    y_fast = fast(x_fast, None)
    assert torch.allclose(y_fast, y_ref, rtol=1e-5, atol=1e-5)

    probe = torch.randn_like(y_ref)
    (y_ref * probe).sum().backward()
    dx_ref = x_ref.grad.clone()
    dp_ref = [p.grad.clone() for p in fast.parameters()]
    fast.zero_grad()

    (y_fast * probe).sum().backward()
    assert torch.allclose(x_fast.grad, dx_ref, rtol=1e-5, atol=1e-5)
    for p, g0 in zip(fast.parameters(), dp_ref):
        assert torch.allclose(p.grad, g0, rtol=1e-5, atol=1e-5)


def test_fast_c_prep_bucket_and_post_head_parity():
    """Verify native v0.1 _FastCPrepFeats, _FastMultiCBucketForward, and _FastMultiCPostHead."""
    torch.manual_seed(19)
    B, T, D, ntok, eos, s_max, nmix, nfreq, ncls = 6, 16, 32, 31, 31, 32, 4, 4, 40
    s_lo, s_hi, u_eps = 1400.0, 2070.0, 1e-12

    layer = nn.TransformerEncoderLayer(
        d_model=D, nhead=4, dim_feedforward=64, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    tmdl = SimpleNamespace(
        cls=nn.Embedding(ncls, D),
        role=nn.Embedding(2, D),
        eos=nn.Embedding(1, D),
        pos=nn.Embedding(40, D),
        cond=nn.Sequential(nn.Linear(3 + 2 * nfreq, D), nn.GELU(), nn.Linear(D, D)),
        s_in=nn.Linear(3 + 2 * nfreq, D),
        feat=nn.Linear(8, D),
        tr=nn.TransformerEncoder(layer, num_layers=2),
        norm=nn.LayerNorm(D),
        head=nn.Linear(D, ntok + 1),
        mode_head=nn.Linear(D, 2),
        s_head=nn.Linear(D, 3 * nmix),
        s_lo=s_lo,
        s_hi=s_hi,
        nfreq=nfreq,
        s_loss=True,
        _c_mode_drop=False,
        _c_film=False,
        nmix=nmix,
        u_eps=u_eps,
        logs_min=-7.0,
        logs_max=3.0,
    )
    part = torch.arange(ntok, dtype=torch.long)

    n = torch.tensor([3, 5, 14, 15, 2, 12], dtype=torch.long)
    Xc = torch.randint(0, 40, (B, T, 4))
    X0 = torch.tensor([[40, 18, 0, 1]]).expand(B, 4)
    sl = s_max - torch.arange(T)[None].expand(B, T)
    Mc = torch.rand(B, T, dtype=torch.float64) * 2.0
    W = torch.full((B,), 40.0, dtype=torch.float64)
    lcs_f = torch.rand(B, T, dtype=torch.float64) * 1.5
    lists_T = torch.where(torch.arange(T)[None] < n[:, None], torch.randint(0, ntok, (B, T)), torch.full((B, T), -1))

    prep = _FastCPrepFeats(ntok, eos, s_max)
    feats, x_tok, y = prep(Xc, sl, Mc, W, lcs_f, X0, lists_T, n)
    assert feats.shape == (B, T + 1, 8)
    assert torch.equal(x_tok, y)
    assert torch.all(feats[0, n[0] + 2 :] == 0)
    assert torch.allclose(feats[0, n[0] + 1], feats[0, n[0]])

    bucket = _FastMultiCBucketForward(tmdl, ntok=ntok, u_eps=u_eps, part=part)
    cls_i = torch.tensor([[1, 2]]).expand(B, 2).clone()
    s = torch.linspace(s_lo + 20.0, s_hi - 20.0, B, dtype=torch.float64)
    m = torch.tensor([[0.0, 37.2155]], dtype=torch.float64).expand(B, 2).clone()
    zc = torch.randn(B, D, requires_grad=True)
    s_lo_t = torch.tensor(s_lo, dtype=torch.float64)
    s_hi_t = torch.tensor(s_hi, dtype=torch.float64)
    log_s_span_t = torch.tensor(math.log(s_hi - s_lo), dtype=torch.float64)

    h_out = bucket(cls_i, s, m, zc, x_tok, feats, s_lo_t, s_hi_t)
    assert h_out.shape == (B, T + 3, D)

    allowed = torch.ones(B, T, ntok + 1, dtype=torch.bool)
    live_T = torch.arange(T)[None] <= n[:, None]
    mm = torch.ones(B, 2, dtype=torch.bool)
    mode = torch.randint(0, 2, (B,))
    sfac = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=torch.float64)

    post = _FastMultiCPostHead(tmdl)
    nll, mt, nlls, nlll, *_ = post(h_out, n, y, mode, allowed, live_T, mm, s, sfac, s_lo_t, s_hi_t, log_s_span_t)
    assert nll.shape == (B,) and torch.isfinite(nll).all()
    assert float(nlls[1].detach()) == 0.0 and float(nlls[4].detach()) == 0.0
    nll.sum().backward()
    assert zc.grad is not None and float(zc.grad.abs().max().item()) > 0.0


def test_fast_chooser_logp_forward_and_backward_parity():
    torch.manual_seed(23)
    B, M, NO = 8, 7, 20
    n_g, n_tok, n_s, d_rec, d_f = 16, 12, 10, 6, 12
    n_types, n_extra, n_sp = 15, 5, 8
    n_in = n_g + 4 + d_rec + 1 + 1 + d_f + n_types + 2 + n_tok + n_s

    class _DummyCh63(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_types = n_types
            self.n_extra = n_extra
            self.trunk = nn.Sequential(nn.Linear(n_in, 32), nn.SiLU())
            self.species = nn.Linear(32, n_types)
            self.extra = nn.Linear(32, n_extra)

        def forward(self, feat):
            h = self.trunk(feat)
            return torch.cat((self.species(h), self.extra(h)), dim=-1).double()

    ch63 = _DummyCh63()
    mod = _FastChooserLogp(ch63, mask_classes=False, dt=torch.float32)

    lens = torch.randint(3, M, (B,))
    slot = torch.arange(M)[None] < lens[:, None]
    g = torch.randn(B, M, n_g)
    tok = torch.randn(B, M, n_tok)
    s = torch.randn(B, n_s)
    zs = torch.randn(B, M)
    cs = torch.randn(B, M)
    zpres = torch.ones(B, M, dtype=torch.bool)
    act = slot.clone()
    c63cls = torch.randint(0, n_types, (B, M))
    rec = torch.randn(B, M, d_rec)
    frame2 = torch.randn(B, M)
    Mj = torch.rand(B, M, dtype=torch.float64) + 1.0
    m_geo = torch.rand(B, M, dtype=torch.float64) * 0.2
    A_geo = torch.rand(B, M, dtype=torch.float64) * 0.2
    o_b = torch.randint(0, B, (NO,))
    o_j = torch.minimum(torch.randint(0, M - 1, (NO,)), (lens[o_b] - 2).clamp_min(0))
    o_tgt = c63cls[o_b, o_j]
    top_tbl = torch.randint(0, 3, (n_extra, n_sp))
    o_cnt = torch.randint(0, 4, (NO, n_sp))

    lp, row, cls65 = mod(g, tok, s, slot, zs, cs, zpres, act, c63cls, rec, frame2, Mj, m_geo, A_geo, o_b, o_j, o_cnt, o_tgt, top_tbl)
    assert lp.shape == (NO,) and lp.dtype == torch.float64 and torch.isfinite(lp).all()
    assert row.shape == (B,) and torch.allclose(row.sum(), lp.sum(), rtol=1e-12, atol=1e-12)
    assert cls65.shape == (n_extra,) and torch.all(cls65 >= 0)
    (-row.sum() / B).backward()
    assert ch63.species.weight.grad is not None and ch63.species.weight.grad.norm().item() > 0


def test_defaults_json_if_present():
    if not DEFAULT_CONFIG_PATH.exists():
        pytest.skip("defaults json not written yet")
    data = load_defaults_json(DEFAULT_CONFIG_PATH)
    assert data["schema_version"] >= 2
    assert "tiers" in data and {"off", "exact", "bf16"} <= set(data["tiers"])
    for tier in ("off", "exact", "bf16"):
        assert data["tiers"][tier] == M2FastConfig.for_tier(tier).to_dict()
    assert data["tiers"]["exact"]["bf16_k_trunk"] is False
    assert data["tiers"]["bf16"]["bf16_k_trunk"] is True
    assert data["tiers"]["bf16"]["bf16_k_heads"] is False
    # Verify Leg-2 66780dc2 zero-bias speedup defaults are registered under stream_a_v2_profile
    leg2 = data["m2_multichan_defaults"]["stream_a_v2_profile"]["leg2_zero_bias_speedups_66780dc2"]
    assert leg2["commit"] == "66780dc2"
    assert leg2["rate_every"] == 8
    assert leg2["pcc_every"] == 8
    assert leg2["pcc_refresh_every"] == 1600
    assert leg2["mds_every"] == 32
    assert leg2["prefetch_workers"] == 4
    assert leg2["max_resident"] == 48
    assert leg2["gauge_anchor_cache"]["batched_ref_worlds"] is True
    assert leg2["gauge_anchor_cache"]["stagger_channels_crc32"] is True
    # Verify WS5 High-E Next-Leg validated 50 GeV / cap120 blueprint & LXPLUS pilot receipts are registered
    nextleg = data["m2_multichan_defaults"]["high_e_nextleg_profile"]
    assert nextleg["energy_support_gev"] == [0.11, 50.0]
    assert nextleg["locked_e_hi_gev"] == 50.0
    assert nextleg["legacy_e_hi_cap_gev"] == 8.0
    assert nextleg["h5_max_final_particles"] == 120
    assert nextleg["supported_slot_caps"] == [33, 64, 120]
    assert nextleg["default_slot_cap"] == 33
    sc = nextleg["slot_cap_contract"]
    assert sc["module"] == "nutmeg/m2_multichan/slot_cap.py"
    assert set(sc["caps"].keys()) == {"33", "64", "120"}
    assert sc["caps"]["64"]["s_max"] == 63 and sc["caps"]["120"]["s_max"] == 119
    assert sc["data_and_checkpoint_rules"]["legacy_32slot_auto_padding"] is True
    gpu_node = nextleg["gpu_smoke_receipt_39ff3e5c"]
    assert gpu_node["commit"] == "39ff3e5c"
    assert gpu_node["cap64"]["triton_mask_mismatches"] == 0 and gpu_node["cap120"]["triton_mask_mismatches"] == 0
    assert gpu_node["cap64"]["upcast_step100k_rate_k_nll_max_diff"] < 1e-14
    assert gpu_node["cap120"]["upcast_step100k_rate_k_nll_max_diff"] < 1e-14
    assert nextleg["rate_head_nextleg_knots"] == 8
    assert nextleg["rate_head_nextleg_knots_25_30gev"] == 7
    assert nextleg["spline_contract"]["min_e_max_gev"] == 100.0
    assert nextleg["spline_contract"]["min_knots"] == 1000
    assert nextleg["spline_contract"]["condor_job_flavour"] == "testmatch"
    assert nextleg["spline_contract"]["gmkspl_timeout_sec"] == 252000
    assert nextleg["dis_truncation_audit_20261204"]["shards_scanned"] == 1120
    assert nextleg["dis_truncation_audit_20261204"]["slot_cap_32_ceiling_gev"] == 25.0
    assert nextleg["lxplus_bundle"]["e_hi_gev"] == 50.0
    assert nextleg["lxplus_bundle"]["max_final_particles"] == 120
    assert nextleg["lxplus_bundle"]["publish_ghep"] is False
    assert nextleg["lxplus_bundle"]["eos_footprint_logical_tb_conservative"] < 0.25
    assert nextleg["pilot_validation_receipt"]["pilot_cluster_25gev"] == 4820567
    assert nextleg["pilot_validation_receipt"]["pilot_cluster_50gev"] == 4821267


def test_configure_inductor_never_disables_fx_graph_cache():
    import torch._inductor.config as icfg

    before = getattr(icfg, "fx_graph_cache", True)
    configure_inductor(M2FastConfig.for_tier("exact"))
    assert getattr(icfg, "fx_graph_cache", True) == before
    assert isinstance(load_defaults_json(), dict)
