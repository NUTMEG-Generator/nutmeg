"""Unit and numerical parity tests for nutmeg.m2.fast."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nutmeg.m2.fast.builder_fast import _reconstruct_parent_chunks
from nutmeg.m2.fast.c_fast import (
    _fast_c_rows,
    _FastCBucketForward,
    _FastCPostHead,
    _FastCPrepFeats,
    _FastTopoTransformer,
    _run_bucketed_c,
)
from nutmeg.m2.fast.config import DEFAULT_CONFIG_PATH, M2FastConfig, load_defaults_json
from nutmeg.m2.fast.k_fast import (
    _batch_has_special_c2f,
    _FastChooserLogp,
    _FastTrunk90Blocks,
    _rms70_context,
)
from nutmeg.m2.fast.trainer_fast import FastFlatGrad, patch_trainzp_m2_source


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


def test_rms70_context_split_linear_exact_parity():
    torch.manual_seed(7)
    P, D, ctx, fdim, hid = 64, 3, 32, 14, 48
    lin0 = nn.Linear(ctx + fdim, hid)
    lin0.n_norm70 = ctx

    g = torch.randn(P, ctx, requires_grad=True)
    feats = [torch.randn(P, fdim, requires_grad=True) for _ in range(D)]

    # Reference stab70.RMSInLinear applied on [g, feat_l] for each level
    ref_levels = []
    for f_l in feats:
        x_cat = torch.cat((g, f_l), dim=-1)
        head = x_cat[..., :ctx]
        head_rms = head * torch.rsqrt(head.pow(2).mean(-1, keepdim=True) + 1e-6)
        ref_levels.append(F.linear(torch.cat((head_rms, x_cat[..., ctx:]), dim=-1), lin0.weight, lin0.bias))
    ref_out = torch.stack(ref_levels, dim=0)

    # Split RMS-aware context-once path
    g2 = g.detach().clone().requires_grad_(True)
    feats2 = [f.detach().clone().requires_grad_(True) for f in feats]
    g_in = _rms70_context(g2, lin0)
    assert g_in is not None
    hg = F.linear(g_in, lin0.weight[:, :ctx])
    hf = F.linear(torch.cat(feats2, dim=0), lin0.weight[:, ctx:], lin0.bias)
    fast_out = hf.view(D, P, hid) + hg[None]

    assert torch.allclose(fast_out, ref_out, rtol=1e-5, atol=1e-5)

    probe = torch.randn_like(ref_out)
    (ref_out * probe).sum().backward()
    g_ref_grad = g.grad.clone()
    w_ref_grad = lin0.weight.grad.clone()
    lin0.zero_grad()

    (fast_out * probe).sum().backward()
    assert torch.allclose(g2.grad, g_ref_grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(lin0.weight.grad, w_ref_grad, rtol=1e-5, atol=1e-5)

    # Partial n_norm70 < ctx and fallback n_norm70 > ctx
    lin_partial = nn.Linear(ctx + fdim, hid)
    lin_partial.n_norm70 = ctx // 2
    g_part = _rms70_context(g2.detach(), lin_partial)
    assert g_part is not None and g_part.shape == g2.shape
    assert torch.allclose(g_part[..., ctx // 2 :], g2.detach()[..., ctx // 2 :])

    lin_wide = nn.Linear(ctx + fdim, hid)
    lin_wide.n_norm70 = ctx + 4
    assert _rms70_context(g2.detach(), lin_wide) is None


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


def test_fast_topo_transformer_forward_and_backward_parity():
    torch.manual_seed(11)
    B, L, D = 6, 15, 32
    layer = nn.TransformerEncoderLayer(
        d_model=D, nhead=4, dim_feedforward=64, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
    )
    tr = nn.TransformerEncoder(layer, num_layers=2)
    norm = nn.LayerNorm(D)
    fast = _FastTopoTransformer(tr, norm, use_bf16=False)

    x_ref = torch.randn(B, L, D, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)
    causal = torch.triu(torch.full((L, L), float("-inf")), diagonal=1)

    y_ref = norm(tr(x_ref, mask=causal, is_causal=True))
    y_fast = fast(x_fast)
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


def test_batch_has_special_c2f_conservative_bound():
    mdl = SimpleNamespace(
        xi_head=SimpleNamespace(s=0.1),
        q_head=SimpleNamespace(s=0.05),
        xs_head=SimpleNamespace(s=0.2),
    )
    normal_geo = {
        "xwidth": torch.tensor([0.5, 1.2, 0.0], dtype=torch.float64),
        "xhi": torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64),
        "pQwidth": torch.tensor([0.2, 0.4], dtype=torch.float64),
        "pQhi": torch.tensor([1.0, 2.0], dtype=torch.float64),
        "c62": {
            "t_xwidth": torch.tensor([0.3], dtype=torch.float64),
            "t_xhi": torch.tensor([1.5], dtype=torch.float64),
        },
    }
    assert _batch_has_special_c2f(mdl, normal_geo) is False

    # Negative width encodes partner log-width -> must trigger fallback
    neg_geo = dict(normal_geo, pQwidth=torch.tensor([0.2, -35.0], dtype=torch.float64))
    assert _batch_has_special_c2f(mdl, neg_geo) is True

    # Narrow positive window -> must trigger fallback
    narrow_geo = dict(normal_geo, xwidth=torch.tensor([0.5, 1e-10, 0.0], dtype=torch.float64))
    assert _batch_has_special_c2f(mdl, narrow_geo) is True

    # Verify sufficiency of bound across wide range of (hi, s): whenever w >= 1e-6*(|hi|+w+s),
    # asinh(hi/s) - asinh((hi-w)/s) >> 3.7e-9 * max(|asinh(hi/s)|, 1).
    for s_val in (1e-3, 0.05, 0.1, 1.0, 10.0):
        for hi_val in (0.0, 1e-4, 0.1, 1.0, 100.0, 1e4):
            w_edge = 1e-6 * (abs(hi_val) + s_val) / (1.0 - 1e-6)
            span = math.asinh(hi_val / s_val) - math.asinh((hi_val - w_edge) / s_val)
            thresh = 3.7e-9 * max(abs(math.asinh(hi_val / s_val)), 1.0)
            assert span > 10.0 * thresh


def test_reconstruct_parent_chunks_zero_copy():
    n = 4
    bC = {"a": torch.arange(6), "b": torch.randn(6, 3)}
    eC = ("enc",)
    dropped = torch.tensor(0)
    gC = {"row_ok": torch.tensor([True, True, False, True, True, True]), "_dropped": dropped}
    compact = [(None, None, 12, {"_dropped": dropped}, (bC, eC, gC, n), "fp123")]
    out = _reconstruct_parent_chunks(compact)
    bt, enc, Mb, geo, canon, fp = out[0]
    assert enc is None and Mb == 12 and fp == "fp123"
    assert torch.equal(bt["a"], bC["a"][:n])
    assert bt["a"].data_ptr() == bC["a"].data_ptr()  # zero-copy view
    assert torch.equal(geo["row_ok"], gC["row_ok"][:n])
    assert geo["_dropped"] is dropped


def test_patch_trainzp_m2_source_compiles_all_tiers():
    sample_src = """
def main():
    sync_grads = FlatGrad(params, world) if flatgrad else FS.GradSync(params, world)
    if comp and not head62 and E('SC_ZP_WARMUP', '1') == '1':
        pass
    for _ in range(1):
        for ci_m2 in range(1):
            if zp91c is not None:                                        # zp: payload for builder-process chunks
                enc = ZT.enc_payload(enc, bt, mdl, zp91c)
                enc = zp91c.open.open_identity(enc, bt) if zp91c.open is not None else enc   # zp: open-catalog remnant identity
            if True:
                if comp:                                                 # m2: c62 int / key / 0-1 classes seen (printed every 10)
                    c62s_m2.setdefault(ZM2.c62_class(geoK_), []).append(canon_upd_m2)
                    if ci_m2 == 0 and canon_upd_m2 % 10 == 0:
                        print(f"{tag} ZPC62 r{rank} {canon_upd_m2} " + json.dumps(dict(n_classes=len(c62s_m2),
                              classes=[dict(first_update=v_[0], n_updates=len(v_), cls=k_) for k_, v_ in c62s_m2.items()])), flush=True)
                if comp:                                                 # m2: a K input structure the warm-up did not compile
                    sk_m2 = ZM2.struct_sig(encK_, geoK_)[0]
                    if sk_m2 not in sigs_m2:
                        print(f"{tag} ZPSTRUCT_ALARM r{rank} {canon_upd_m2}: new K input structure {sk_m2}", flush=True)
                        sigs_m2.add(sk_m2)
            (tz.sum() / B).backward()
            if spike_m2 is not None:
                spike_m2.stop('k')
            if True:
                if True:
                    if True:
                        if True:
                            if E('SC_ZP_MDS_GRADMODE', 'enabled') == 'enabled':   # m2: the SAME compiled graph as training
                                with torch.enable_grad():
                                    _, o2_ = nll(encK_[:5] + (e5_,), geoK_, aux=aux)
                                o2_ = {k_: (v_.detach() if torch.is_tensor(v_) else v_) for k_, v_ in o2_.items()}
                            else:                                                # 'nograd': the 24 Nov behaviour (grad_mode variant)
                                _, o2_ = nll(encK_[:5] + (e5_,), geoK_, aux=aux)
                            rdev_ = ri_.to(dev)
                            sub_ = {k: v[rdev_] for k, v in bt.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == len(bt['zp_world'])}
                            sub_['zp_world'] = wj_.to(dev)
                            _, ti2_ = tmdl.nll_rows(ZT.c_rows(sub_))       # C's list term (tokens + mode per c_mode); no s term
        if clip_adapt > 0:                               # clip at k x the running median of the pre-clip gradient norm
            grads_ = [p_.grad for p_ in params if p_.grad is not None]
            gn = torch.nn.utils.get_total_norm(grads_, 2.0)
            clip_ring[clip_k % clip_win] = gn.float(); clip_k += 1
            clip_thr = clip_adapt * clip_ring[:min(clip_k, clip_win)].median()
            torch._foreach_mul_(grads_, torch.clamp(clip_thr / (gn + 1e-6), max=1.0))
        if True:
            tgn_ = torch.nn.utils.get_total_norm(tg_, 2.0)
            if g68 is not None:
                g68.push_t(tgn_)                         # Test 68: T's norm, its own row (T keeps its own clip)
            tfin_ = torch.isfinite(tgn_)
            if clip_adapt > 0:
                tring[tclip['k'] % len(tring)] = torch.where(tfin_, tgn_, torch.zeros_like(tgn_)).float(); tclip['k'] += 1
                tthr_ = clip_adapt * tring[:min(tclip['k'], len(tring))].median()
                sc_ = torch.clamp(tthr_ / (tgn_ + 1e-6), max=1.0)
            else:
                sc_ = torch.clamp(clip / (tgn_ + 1e-6), max=1.0)
            torch._foreach_mul_(tg_, torch.where(tfin_, sc_, torch.zeros_like(sc_)))
"""
    for tier in ("off", "exact", "bf16"):
        cfg = M2FastConfig.for_tier(tier)
        patched = patch_trainzp_m2_source(sample_src, cfg)
        if tier == "off":
            assert patched == sample_src
        else:
            assert "_FastFlatGrad_m2" in patched
            assert "start_async_k_only" in patched
            assert "aux=0.0" in patched
            assert "_m2_fast_mds_c" in patched
        compile(patched, f"<test_{tier}>", "exec")


def test_fast_c_rows_zero_sync_parity():
    bt = {
        "classes": torch.tensor([[10, 20, 5, 0], [11, 6, 0, 0], [0, 0, 0, 0]], dtype=torch.int64),
        "slot_mask": torch.tensor(
            [[True, True, True, False], [True, True, False, False], [False, False, False, False]]
        ),
        "zp_rem_phys": torch.tensor([312, -1, -1], dtype=torch.int32),
    }
    out = _fast_c_rows(bt)
    assert int(out["classes"][0, 2]) == 312
    assert int(out["classes"][1, 1]) == 6
    assert int(out["classes"][2, 0]) == 0
    # Original tensor untouched
    assert int(bt["classes"][0, 2]) == 5
    # No zp_rem_phys key -> passthrough
    bt_plain = {"classes": bt["classes"], "slot_mask": bt["slot_mask"]}
    assert _fast_c_rows(bt_plain) is bt_plain


def test_fast_c_prep_bucket_folded_nodes_and_post_head_parity():
    """Verify compiled-C modules match stock TopoModel76 math including folded STerm prefix rows."""
    torch.manual_seed(19)
    B, T, D, ntok, eos, s_max, nmix, nfreq, ncls = 6, 16, 32, 31, 31, 32, 4, 4, 40
    s_lo, s_hi, u_eps = 1400.0, 2070.0, 1e-12

    # Build lightweight mock TopoModel76 with identical submodules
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
    )
    part = torch.arange(ntok, dtype=torch.long)

    # 1. Test _FastCPrepFeats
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
    assert torch.equal(x_tok, y)  # ntok == eos == 31
    assert torch.all(feats[0, n[0] + 2 :] == 0)
    assert torch.allclose(feats[0, n[0] + 1], feats[0, n[0]])

    # 2. Test _FastCBucketForward + _run_bucketed_c with folded STerm prefix rows vs unbucketed & standalone L=3!
    bucket = _FastCBucketForward(tmdl, ntok=ntok, u_eps=u_eps, part=part, use_bf16=False)
    cls_i = torch.tensor([[1, 2]]).expand(B, 2).clone()
    s = torch.linspace(s_lo + 20.0, s_hi - 20.0, B, dtype=torch.float64)
    m = torch.tensor([[0.0, 37.2155]], dtype=torch.float64).expand(B, 2).clone()
    zc = torch.randn(B, D, requires_grad=True)

    Lg = 3
    cls_g = cls_i[:1].expand(Lg, -1).contiguous()
    s_g = s[:1].expand(Lg).contiguous()
    m_g = m[:1].expand(Lg, -1).contiguous()
    zc_g = torch.randn(Lg, D, requires_grad=True)

    # Reference: unbucketed main pass + standalone L=3 prefix pass (x_tok len 1 dummy)
    zc_ref = zc.detach().clone().requires_grad_(True)
    zc_g_ref = zc_g.detach().clone().requires_grad_(True)
    h_ref = bucket(cls_i, s, m, zc_ref, x_tok, feats)
    hs_ref = bucket(cls_g, s_g, m_g, zc_g_ref, torch.full((Lg, 1), ntok, dtype=torch.long), torch.zeros(Lg, 2, 8))[:, 1]

    # Bucketed (short_max=12 splits B=6 into 4 short + 2 long) WITH folded STerm prefix rows!
    h_fast, hs_fast = _run_bucketed_c(
        bucket, cls_i, s, m, zc, x_tok, feats, ntok=ntok, short_max=12, node_prefix=(cls_g, s_g, m_g, zc_g)
    )
    assert hs_fast is not None and hs_fast.shape == (Lg, D)
    assert torch.allclose(hs_fast, hs_ref, rtol=1e-5, atol=1e-5)
    # All live positions (0 .. n+3) must match unbucketed reference exactly
    for i in range(B):
        end_pos = int(n[i]) + 4
        assert torch.allclose(h_fast[i, :end_pos], h_ref[i, :end_pos], rtol=1e-5, atol=1e-5)

    # Check backward parity through BOTH h and folded hs_nodes simultaneously!
    allowed = torch.ones(B, T, ntok + 1, dtype=torch.bool)
    live_T = torch.arange(T)[None] <= n[:, None]
    mm = torch.ones(B, 2, dtype=torch.bool)
    mode = torch.randint(0, 2, (B,))
    sfac = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=torch.float64)

    post = _FastCPostHead(tmdl, nmix=nmix, u_eps=u_eps, logs_min=-7.0, logs_max=3.0)
    nll_ref, mt_ref, nlls_ref, nlll_ref, *_ = post(h_ref, n, y, mode, allowed, live_T, mm, s, sfac)
    nll_fast, mt_fast, nlls_fast, nlll_fast, *_ = post(h_fast, n, y, mode, allowed, live_T, mm, s, sfac)
    assert torch.equal(mt_fast, mt_ref)
    assert torch.allclose(nll_fast, nll_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(nlls_fast, nlls_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(nlll_fast, nlll_ref, rtol=1e-5, atol=1e-5)
    assert float(nlls_fast[1].detach()) == 0.0 and float(nlls_fast[4].detach()) == 0.0  # zp_sfac == 0 rows

    probe_hs = torch.randn_like(hs_ref)
    (nll_ref.sum() + (hs_ref * probe_hs).sum()).backward()
    dzc_ref = zc_ref.grad.clone()
    dzcg_ref = zc_g_ref.grad.clone()
    for p in bucket.parameters():
        p.grad = None
    for p in post.parameters():
        p.grad = None

    (nll_fast.sum() + (hs_fast * probe_hs).sum()).backward()
    assert torch.allclose(zc.grad, dzc_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(zc_g.grad, dzcg_ref, rtol=1e-5, atol=1e-5)

    # Also verify c_mode_drop=True omits nmode from nll_list
    tmdl._c_mode_drop = True
    post_drop = _FastCPostHead(tmdl, nmix=nmix, u_eps=u_eps, logs_min=-7.0, logs_max=3.0)
    _, _, _, nlll_drop, _, ntok_drop, _, _, _ = post_drop(h_fast.detach(), n, y, mode, allowed, live_T, mm, s, sfac)
    assert torch.allclose(nlll_drop, ntok_drop, rtol=1e-12, atol=1e-12)


def test_fast_chooser_logp_forward_and_backward_parity():
    torch.manual_seed(23)
    B, M, NO = 8, 7, 20
    n_g, n_tok, n_s, d_rec, d_f = 16, 12, 10, 6, 4
    n_types, n_extra, n_sp = 15, 5, 8
    n_in = n_g + 4 + d_rec + 1 + 1 + d_f + n_types + 2 + n_tok + n_s

    class _DummyCh63(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(n_in, 32), nn.SiLU())
            self.species = nn.Linear(32, n_types)
            self.extra = nn.Linear(32, n_extra)

        def forward(self, feat):
            h = self.trunk(feat)
            return torch.cat((self.species(h), self.extra(h)), dim=-1).double()

    ch63 = _DummyCh63()
    b_scalar = lambda b: torch.log1p(b.clamp_min(0))  # noqa: E731
    b_fourier = lambda b: torch.stack([torch.sin(b * (k + 1)) for k in range(d_f)], dim=-1)  # noqa: E731

    mod = _FastChooserLogp(
        ch63,
        n_types=n_types,
        n_extra=n_extra,
        mask_classes=False,
        dt=torch.float32,
        b_scalar_fn=b_scalar,
        b_fourier_fn=b_fourier,
    )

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
    gpu_node = nextleg["epnu_gpu_smoke_receipt_39ff3e5c"]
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


def test_preflight_cli_script_runs():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "check_m2_train_defaults.py"
    spec = importlib.util.spec_from_file_location("check_m2_train_defaults", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    rep_exact = mod.run_preflight(tier="exact")
    assert rep_exact["ok"] is True
    assert rep_exact["tier"] == "exact"
    assert rep_exact["recommended_env"]["M2_FAST_TIER"] == "exact"
    assert rep_exact["recommended_env"]["SC_BF16"] == "0"

    rep_bf16 = mod.run_preflight(tier="bf16")
    assert rep_bf16["ok"] is True
    assert rep_bf16["config"]["bf16_k_trunk"] is True
    assert rep_bf16["config"]["bf16_k_heads"] is False
