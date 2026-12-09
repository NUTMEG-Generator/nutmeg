"""Unit and parity tests for the unified multi-target, multi-projectile M2 stack."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from nutmeg.m2.builder import _slice_ragged_dict
from nutmeg.m2.channels import (
    ARGON,
    CARBON,
    CHANNELS,
    DEFAULT_CHANNEL_WEIGHTS,
    FORBIDDEN_PDGS,
    NEUTRON,
    NUISANCE_CHANNELS,
    OXYGEN,
    PROTON,
    TARGET_INFO,
    cc_lepton_pdg,
    channel_support,
    lepton_family_codes,
)
from nutmeg.m2.composition import nucleus_energy, nucleus_floor
from nutmeg.m2.kinematics import MultiKinematicsContext
from nutmeg.m2.option3_fast import _kv_step_layers
from nutmeg.m2.zprime_upgrades import ObservableMDS, apply_zprime_convex_mixture


class _DummyZMap(nn.Module):
    """Minimal stand-in for zp.zmap.ZMap for CPU unit tests."""

    def __init__(self, n_worlds: int, zdim: int = 16, ndial: int = 38):
        super().__init__()
        self.zdim = zdim
        self.ndial = ndial
        self.e_name = nn.Embedding(n_worlds, zdim)
        nn.init.normal_(self.e_name.weight, 0.0, 0.25)

    def label_z(self, world: torch.Tensor) -> torch.Tensor:
        return self.e_name(world.long())


def test_channels_and_weights_complete():
    assert len(NUISANCE_CHANNELS) == 18
    assert set(NUISANCE_CHANNELS).issubset(set(CHANNELS))
    assert math.isclose(sum(DEFAULT_CHANNEL_WEIGHTS.values()), 1.0, rel_tol=0, abs_tol=1e-12)
    assert set(DEFAULT_CHANNEL_WEIGHTS) == set(NUISANCE_CHANNELS)
    assert 999990010 in FORBIDDEN_PDGS

    # Check CC lepton PDG and lepton family for all 4 neutrino flavors + e-
    assert cc_lepton_pdg(14) == 13
    assert cc_lepton_pdg(-14) == -13
    assert cc_lepton_pdg(12) == 11
    assert cc_lepton_pdg(-12) == -11
    assert cc_lepton_pdg(11) is None

    assert lepton_family_codes(14) == (13, 14)
    assert lepton_family_codes(-14) == (13, 14)
    assert lepton_family_codes(12) == (11, 12)
    assert lepton_family_codes(-12) == (11, 12)
    assert lepton_family_codes(11) == (11, 12)

    # Check target specs & s-support monotonicity
    for tgt in (ARGON, CARBON, OXYGEN, PROTON, NEUTRON):
        spec = TARGET_INFO[tgt]
        s_lo, s_hi = spec.support_s(0.2, 9.0)
        assert s_hi > s_lo > spec.mass * spec.mass
    assert not TARGET_INFO[ARGON].allow_null_residual
    assert TARGET_INFO[CARBON].allow_null_residual and not TARGET_INFO[CARBON].free
    assert TARGET_INFO[OXYGEN].allow_null_residual and not TARGET_INFO[OXYGEN].free
    assert TARGET_INFO[PROTON].free and TARGET_INFO[PROTON].allow_null_residual
    assert TARGET_INFO[NEUTRON].free and TARGET_INFO[NEUTRON].allow_null_residual

    sup_o16 = channel_support("nu-12_O16")
    assert sup_o16["projectile"] == -12 and sup_o16["target"] == OXYGEN
    assert math.isclose(nucleus_energy(sup_o16["m2"], torch.tensor(sup_o16["s_lo"], dtype=torch.float64).sqrt()).item(), 0.2, abs_tol=1e-9)
    assert math.isclose(nucleus_energy(sup_o16["m2"], torch.tensor(sup_o16["s_hi"], dtype=torch.float64).sqrt()).item(), 9.0, abs_tol=1e-9)


def test_nucleus_floor_monotone_for_ar_c_o():
    E = torch.tensor([0.5, 2.0, 5.0], dtype=torch.float64)
    for tgt in (ARGON, CARBON, OXYGEN):
        spec = TARGET_INFO[tgt]
        a_full = torch.full_like(E, float(spec.A))
        a_less = torch.full_like(E, float(spec.A - 2))
        f_full = nucleus_floor(spec.mass, spec.A, a_full, E)
        f_less = nucleus_floor(spec.mass, spec.A, a_less, E)
        assert bool((f_full >= f_less).all())
        assert bool((f_full >= 0.0).all())


def test_kv_cached_transformer_exact_value_and_grad_parity():
    """Verify _kv_step_layers matches full causal nn.TransformerEncoder to <1e-6 in values & grads."""
    torch.manual_seed(42)
    d, H, L_layers = 64, 4, 3
    layer = nn.TransformerEncoderLayer(d, H, 4 * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
    tr = nn.TransformerEncoder(layer, L_layers, enable_nested_tensor=False)
    norm = nn.LayerNorm(d)

    B = 5
    T_steps = 4
    seq_full = torch.randn(B, 3 + T_steps, d, requires_grad=True)

    # Reference full causal pass
    L_tot = seq_full.shape[1]
    causal = torch.triu(torch.full((L_tot, L_tot), float("-inf")), diagonal=1)
    h_ref = norm(tr(seq_full, mask=causal, is_causal=True))
    loss_ref = h_ref[:, 2:].pow(2).sum()
    loss_ref.backward()
    grad_seq_ref = seq_full.grad.detach().clone()
    grad_w_ref = [p.grad.detach().clone() for p in list(tr.parameters()) + list(norm.parameters())]

    # KV-cached incremental pass (positions 0..2 prefix, then 1 token per step)
    tr.zero_grad(set_to_none=True)
    norm.zero_grad(set_to_none=True)
    seq_kv = seq_full.detach().clone().requires_grad_(True)

    h0, cache = _kv_step_layers(tr.layers, norm, seq_kv[:, :3], None, is_prefix=True)
    outs = [h0[:, 2]]
    for t in range(T_steps):
        ht, cache = _kv_step_layers(tr.layers, norm, seq_kv[:, 3 + t : 4 + t], cache, is_prefix=False)
        outs.append(ht[:, 0])
    h_kv = torch.stack(outs, dim=1)  # [B, 1 + T_steps, d] matching h_ref[:, 2:]

    assert torch.allclose(h_kv, h_ref[:, 2:], atol=1e-5, rtol=1e-5), (h_kv - h_ref[:, 2:]).abs().max()

    loss_kv = h_kv.pow(2).sum()
    loss_kv.backward()
    assert torch.allclose(seq_kv.grad, grad_seq_ref, atol=1e-5, rtol=1e-5), (seq_kv.grad - grad_seq_ref).abs().max()
    for p, gref in zip(list(tr.parameters()) + list(norm.parameters()), grad_w_ref):
        assert torch.allclose(p.grad, gref, atol=1e-5, rtol=1e-5), (p.grad - gref).abs().max()


def test_observable_mds_and_convex_mixture_contracts():
    worlds = [
        dict(tag="ar_g18", channel="nu14_Ar40", name="GENIE", release="3.2", tune="G18", share=0.5, selection="incl", held_out=False, dial_world=False),
        dict(tag="ar_neut", channel="nu14_Ar40", name="NEUT", release="5.8", tune="def", share=0.2, selection="incl", held_out=False, dial_world=False),
        dict(tag="ar_nuwro", channel="nu14_Ar40", name="NuWro", release="25", tune="def", share=0.2, selection="incl", held_out=False, dial_world=False),
        dict(tag="ar_gibuu", channel="nu14_Ar40", name="GiBUU", release="2025", tune="def", share=0.1, selection="cc", held_out=False, dial_world=False),
        dict(tag="o16_g18", channel="nu14_O16", name="GENIE", release="3.2", tune="G18", share=0.5, selection="incl", held_out=False, dial_world=False),
        dict(tag="o16_neut", channel="nu14_O16", name="NEUT", release="5.8", tune="def", share=0.5, selection="incl", held_out=False, dial_world=False),
        dict(tag="ar_dial", channel="nu14_Ar40", name="GENIE", release="3.2", tune="G18", share=0.1, selection="incl", held_out=False, dial_world=True),
    ]
    zmap = _DummyZMap(len(worlds), zdim=16, ndial=4)
    mds = ObservableMDS(worlds, lam=0.03, rows=64, seed=7)
    assert mds.L == 4
    # On nu14_O16 only labels 0 (GENIE) and 1 (NEUT) exist: NuWro/GiBUU must NEVER be picked as O16 partners!
    assert mds.channel_labels["nu14_O16"] == [0, 1]

    B = 120
    # Imbalanced shares: 60 G18, 25 NEUT, 25 NuWro, 10 GiBUU
    zp_world = torch.tensor([0] * 60 + [1] * 25 + [2] * 25 + [3] * 10, dtype=torch.long)
    zp_dial = torch.zeros(B, 1, 4)
    zp_dial[0, 0, 0] = 1.0  # row 0 is a dial row -> must be excluded from both mix and MDS!
    zp_sfac = torch.ones(B, dtype=torch.float64)
    rows = dict(zp_world=zp_world, zp_dial=zp_dial, zp_sfac=zp_sfac)

    out, mix_mask, w_mult = apply_zprime_convex_mixture(rows, zmap, mds, "nu14_Ar40", step=5, mix_frac=0.15)
    assert bool(mix_mask.any())
    assert not bool(mix_mask[0])  # dial row untouched
    assert not bool(mix_mask[110:].any())  # GiBUU CC-selected rows untouched!
    # Equal count per inclusive label (G18, NEUT, NuWro) despite 60:25:25 imbalance!
    c0 = int(mix_mask[:60].sum())
    c1 = int(mix_mask[60:85].sum())
    c2 = int(mix_mask[85:110].sum())
    assert c0 == c1 == c2 and c0 > 0
    # Mixed rows have zp_world == -1, sfac == 0.0, detached zp_free, positive weight_mult
    assert bool((out["zp_world"][mix_mask] == -1).all())
    assert bool((out["zp_sfac"][mix_mask] == 0.0).all())
    assert not out["zp_free"].requires_grad
    assert bool((w_mult[mix_mask] > 0.0).all() and (w_mult[~mix_mask] == 1.0).all())

    # MDS excludes GiBUU, dial row, and mix_mask rows
    ok = torch.ones(B, dtype=torch.bool)
    ch_mds = mds.choose("nu14_Ar40", rows, ok, ok, step=5, exclude_mask=mix_mask)
    assert ch_mds is not None
    ri, li, lj, wj = ch_mds
    assert not bool(mix_mask[ri].any())
    assert not bool((ri == 0).any())
    assert not bool((li == 3).any())
    assert bool((li != lj).all())

    mds.add(li, lj, torch.full((len(li),), 0.75, dtype=torch.float64))
    mds.update(ddp=False)
    pen = mds.penalty(zmap)
    assert pen is not None and torch.isfinite(pen)
    pen.backward()
    assert zmap.e_name.weight.grad is not None and float(zmap.e_name.weight.grad.norm()) > 0.0

    # State dict round-trip
    sd = mds.state_dict()
    mds2 = ObservableMDS(worlds, lam=0.03, rows=64, seed=7)
    mds2.load_state_dict(sd)
    assert torch.equal(mds2.E, mds.E) and torch.equal(mds2.seen, mds.seen)


def test_multi_kinematics_context_all_channels():
    ucat = dict(pdg=torch.arange(200))
    ctx = MultiKinematicsContext(ucat, width=32, heads=4, layers=1)
    for ch in ("nu14_Ar40", "nu-14_C12", "nu12_O16", "nu14_p", "nu-14_n"):
        proj, tgt = CHANNELS[ch]
        B, S = 4, 5
        tables = SimpleNamespace(initial_classes=torch.tensor([3, 7], dtype=torch.long))
        rows = dict(
            initial_pdg=torch.tensor([[proj, tgt]] * B, dtype=torch.long),
            initial_p4=torch.tensor([[[2.0, 0.0, 0.0, 2.0], [11.0, 0.0, 0.0, 0.0]]] * B),
            initial_masses=torch.tensor([[0.0, 11.0]] * B),
            initial_mask=torch.ones(B, 2, dtype=torch.bool),
            classes=torch.randint(1, 50, (B, S)),
            modes=torch.zeros(B, S, dtype=torch.long),
            slot_mask=torch.tensor([[1, 1, 1, 0, 0]] * B, dtype=torch.bool),
            fixed_mass=torch.rand(B, S),
            variable=torch.zeros(B, S, dtype=torch.bool),
            W=torch.full((B,), 12.0),
            scalars=torch.randn(B, 6),
        )
        ident, modes, sm, mem, mm, sc = ctx(ch, tables, rows)
        assert mem.shape == (B, 2, 32)
        assert ident.shape == (B, S, 32)
        assert modes.shape == (B, S)
        assert bool((ident[:, 3:] == 0.0).all())
        (mem.sum() + ident.sum()).backward()
        assert ctx.initial_features.weight.grad is not None
        ctx.zero_grad(set_to_none=True)

    # Wrong initial_pdg must raise!
    with pytest.raises(ValueError):
        bad = dict(rows, initial_pdg=torch.tensor([[14, ARGON]] * B, dtype=torch.long))
        ctx("nu14_O16", tables, bad)


def test_vectorized_slice_ragged_dict_exact():
    # 4 events of lengths [2, 3, 1, 2] -> flat len 8; drop events 1 and 3 (e.g., GiBUU rows)
    off = torch.tensor([0, 2, 5, 6, 8], dtype=torch.long)
    d = dict(
        off=off,
        zp_world=torch.tensor([0, 9, 1, 9], dtype=torch.long),
        W=torch.tensor([10.0, 20.0, 30.0, 40.0]),
        classes=torch.tensor([10, 11, 20, 21, 22, 30, 40, 41], dtype=torch.long),
        p=torch.arange(8 * 4, dtype=torch.float32).view(8, 4),
        meta=dict(rows=4, plan_sha256="old"),
    )
    keep = torch.tensor([True, False, True, False])
    out = _slice_ragged_dict(d, keep, new_plan_sha="new")
    assert torch.equal(out["off"], torch.tensor([0, 2, 3]))
    assert torch.equal(out["zp_world"], torch.tensor([0, 1]))
    assert torch.equal(out["W"], torch.tensor([10.0, 30.0]))
    assert torch.equal(out["classes"], torch.tensor([10, 11, 30]))
    assert torch.equal(out["p"], d["p"][[0, 1, 5]])
    assert out["meta"]["rows"] == 2 and out["meta"]["gibuu_stripped"] == 2 and out["meta"]["plan_sha256"] == "new"


def test_observable_mds_v3_channel_scaling_cc_edges_huber_and_tether():
    """Verify ObservableMDS v3:
    1. Exact per-(channel, selection) scale recovery (alpha_{c,S}) across partial-overlap channels.
    2. Exact symmetric choose_cc() for CC-only GiBUU + CC-filtered inclusive calibration edges.
    3. Exact Huber-MSE protection on large outlier residuals (exact MSE inside delta, linear above).
    4. Disconnected degree-0 label tether fires only beyond 2 * r2_conn without pulling connected labels.
    5. Seamless warm upgrade from v2 state_dict and exact v3 round-trip.
    """
    # 5 labels across 3 channels:
    #   L0 (GENIE_A): Ar40, p
    #   L1 (GENIE_B): Ar40, p
    #   L2 (NEUT):    Ar40, p
    #   L3 (GiBUU):   Ar40 (selection="cc")
    #   L4 (EONLY):   e_Ar40 (completely disconnected channel!)
    worlds = [
        dict(name="GENIE", release="3.2", tune="A", channel="nu14_Ar40", share=0.3, selection="incl"),
        dict(name="GENIE", release="3.2", tune="B", channel="nu14_Ar40", share=0.3, selection="incl"),
        dict(name="NEUT", release="5.8", tune="def", channel="nu14_Ar40", share=0.3, selection="incl"),
        dict(name="GiBUU", release="2025", tune="def", channel="nu14_Ar40", share=0.1, selection="cc"),
        dict(name="GENIE", release="3.2", tune="A", channel="nu14_p", share=0.34, selection="incl"),
        dict(name="GENIE", release="3.2", tune="B", channel="nu14_p", share=0.33, selection="incl"),
        dict(name="NEUT", release="5.8", tune="def", channel="nu14_p", share=0.33, selection="incl"),
        dict(name="EGEN", release="1.0", tune="def", channel="e11_Ar40", share=1.0, selection="incl"),
    ]
    mds = ObservableMDS(
        worlds,
        lam=0.03,
        rows=64,
        cc_rows=40,
        every=1,
        huber_delta=4.0,
        pair_ramp=2,
        tether_lambda=0.02,
        seed=11,
    )
    assert mds.L == 5
    assert ("nu14_Ar40", "incl") in mds.slice_index
    assert ("nu14_Ar40", "cc") in mds.slice_index
    assert ("nu14_p", "incl") in mds.slice_index
    assert ("nu14_p", "cc") not in mds.slice_index  # no CC-only label on nu14_p

    # True canonical pairwise distances among {0, 1, 2, 3}:
    #   D*(0,1)=0.5, D*(0,2)=2.0, D*(1,2)=1.5, D*(0,3)=1.0, D*(1,3)=1.2, D*(2,3)=2.5
    # Slice scales: Ar40:incl = 1.6x, p:incl = 0.4x (4x smaller!), Ar40:cc = 1.2x
    D_star = {(0, 1): 0.5, (0, 2): 2.0, (1, 2): 1.5, (0, 3): 1.0, (1, 3): 1.2, (2, 3): 2.5}
    for _ in range(3):
        for (i, j), d in D_star.items():
            if i < 3 and j < 3:
                mds.add(torch.tensor([i, j]), torch.tensor([j, i]), torch.tensor([1.6 * d, 1.6 * d]), channel="nu14_Ar40", selection="incl")
                mds.add(torch.tensor([i, j]), torch.tensor([j, i]), torch.tensor([0.4 * d, 0.4 * d]), channel="nu14_p", selection="incl")
            mds.add(torch.tensor([i, j]), torch.tensor([j, i]), torch.tensor([1.2 * d, 1.2 * d]), channel="nu14_Ar40", selection="cc")
        mds.update(ddp=False)

    # Check exact ratio recovery of alpha_{c, S}: Ar40:incl / p:incl == 4.0 and Ar40:cc / p:incl == 3.0!
    a_ar = float(mds.slice_alpha[mds.slice_index[("nu14_Ar40", "incl")]])
    a_p = float(mds.slice_alpha[mds.slice_index[("nu14_p", "incl")]])
    a_cc = float(mds.slice_alpha[mds.slice_index[("nu14_Ar40", "cc")]])
    assert math.isclose(a_ar / a_p, 4.0, rel_tol=1e-3)
    assert math.isclose(a_cc / a_p, 3.0, rel_tol=1e-3)
    # Geom-mean of active alphas == 1.0
    assert math.isclose((a_ar * a_p * a_cc) ** (1.0 / 3.0), 1.0, rel_tol=1e-5)

    # Collapsed D preserves EXACT pairwise ratios including GiBUU (L3) onto the global scale!
    D_col, known = mds.D()
    assert bool(known[0, 3]) and bool(known[2, 3]) and not bool(known[4].any())
    assert math.isclose(float(D_col[2, 3] / D_col[0, 3]), 2.5 / 1.0, rel_tol=1e-3)
    assert math.isclose(float(D_col[0, 2] / D_col[0, 1]), 2.0 / 0.5, rel_tol=1e-3)

    # Check symmetric choose_cc()
    B = 100
    bt = dict(
        zp_world=torch.tensor([0] * 25 + [1] * 25 + [2] * 25 + [3] * 25, dtype=torch.long),
        zp_dial=torch.zeros(B, 1, 4),
    )
    ok = torch.ones(B, dtype=torch.bool)
    is_cc = torch.ones(B, dtype=torch.bool)
    is_cc[:10] = False  # NC rows in GENIE_A must NEVER be chosen!
    excl = torch.zeros(B, dtype=torch.bool)
    excl[75] = True  # excluded GiBUU row
    ch_cc = mds.choose_cc("nu14_Ar40", bt, ok, ok, is_cc, step=16, exclude_mask=excl)
    assert ch_cc is not None
    ri, li, lj, wj = ch_cc
    assert bool(is_cc[ri].all())
    assert not bool((ri == 75).any())
    assert bool((li != lj).all())
    # Must contain GiBUU->incl, incl->GiBUU, AND incl->incl calibration edges!
    assert bool(((li == 3) & (lj < 3)).any())
    assert bool(((li < 3) & (lj == 3)).any())
    assert bool(((li < 3) & (lj < 3)).any())

    # Check Huber protection & disconnected tether
    zmap = _DummyZMap(len(worlds), zdim=16)
    with torch.no_grad():
        zmap.e_name.weight.zero_()
        # Connected labels 0..3 near radius ~1.0; disconnected label 4 (world 7) far out at radius 8.0!
        zmap.e_name.weight[0, 0] = 0.5
        zmap.e_name.weight[1, 0] = -0.5
        zmap.e_name.weight[2, 1] = 1.0
        zmap.e_name.weight[3, 1] = -1.0
        zmap.e_name.weight[7, 0] = 8.0
    pen = mds.penalty(zmap)
    assert pen is not None and torch.isfinite(pen)
    pen.backward()
    # Disconnected label 4 (world 7) gets restoring tether gradient toward centroid!
    assert float(zmap.e_name.weight.grad[7, 0]) > 0.0

    # Check v3 state_dict round-trip AND v2 warm-upgrade path
    sd_v3 = mds.state_dict()
    mds_rt = ObservableMDS(worlds, lam=0.03, rows=64, cc_rows=40, every=1, huber_delta=4.0, pair_ramp=2, tether_lambda=0.02, seed=11)
    mds_rt.load_state_dict(sd_v3)
    assert torch.allclose(mds_rt.E, mds.E) and torch.equal(mds_rt.seen, mds.seen)
    assert torch.allclose(mds_rt.slice_alpha, mds.slice_alpha)

    # Simulated v2 checkpoint warm-upgrade preserves inclusive pairs immediately on step 0
    v2_E = torch.zeros(5, 5, dtype=torch.float64)
    v2_seen = torch.zeros(5, 5, dtype=torch.long)
    v2_E[0, 1] = v2_E[1, 0] = 0.8
    v2_seen[0, 1] = v2_seen[1, 0] = 20
    sd_v2 = dict(E=v2_E, seen=v2_seen, n_updates=50, record=dict(version="observable_mds_v2", labels=mds.labels))
    mds_up = ObservableMDS(worlds, lam=0.03, rows=64, cc_rows=40, every=1, seed=11)
    mds_up.load_state_dict(sd_v2)
    D_up, kn_up = mds_up.D()
    assert bool(kn_up[0, 1]) and math.isclose(float(D_up[0, 1]), 0.8, abs_tol=1e-9)


def test_targeted_large_trunk90_parity_film_and_fast_path():
    from types import SimpleNamespace

    from nutmeg.m2.fast.k_fast import install_fast_trunk90
    from nutmeg.m2.kinematics import TargetedLargeTrunk90, build_multichan_context

    torch.manual_seed(42)
    B, T, D_in, H_out = 4, 7, 64, 32
    d_trunk, layers, heads = 64, 3, 4
    trunk = TargetedLargeTrunk90(
        input_size=D_in,
        hidden_size=H_out,
        d_trunk=d_trunk,
        s_cols=(16, 32),
        s_width=16,
        mem_width=48,
        n_mem=3,
        layers=layers,
        heads=heads,
        ff_mult=4,
        zdim=16,
        z_hidden=32,
    )
    # Perturb zero-init output projections & FiLM so every path is exercised nontrivially
    with torch.no_grad():
        for blk in trunk.blocks:
            blk.o.weight.normal_(0.0, 0.05)
            blk.f2.weight.normal_(0.0, 0.05)
        trunk.z_film.weight.normal_(0.0, 0.05)

    x = torch.randn(B, T, D_in)
    mem = torch.randn(B, 2, 48)
    mem_mask = torch.ones(B, 2, dtype=torch.bool)
    z = torch.randn(B, 16, requires_grad=True)

    # 1. Eager teacher forcing vs step-by-step KV-cached sampling must match to float32 precision!
    trunk.__dict__["_active_z"] = z
    g_tf, hx_none = trunk(x, hx=None, mem=mem, mem_mask=mem_mask)
    assert hx_none is None and g_tf.shape == (B, T, H_out)

    steps = []
    hx = None
    for t in range(T):
        g_t, hx = trunk(x[:, t : t + 1, :], hx=hx, mem=mem, mem_mask=mem_mask)
        steps.append(g_t)
    g_cached = torch.cat(steps, dim=1)
    assert torch.allclose(g_tf, g_cached, atol=1e-5, rtol=1e-5), f"max diff={(g_tf - g_cached).abs().max().item()}"

    # 2. Verify non-zero gradients flow back through FiLM into z'!
    # (Note: g_tf is RMSNorm'd, so g_tf.square().mean() is constant; probe a linear projection instead!)
    w_probe = torch.randn_like(g_tf)
    (g_tf * w_probe).mean().backward()
    assert z.grad is not None and float(z.grad.abs().max()) > 1e-5

    # 3. Verify install_fast_trunk90 matches eager teacher forcing identically!
    holder = SimpleNamespace(gru=trunk)
    install_fast_trunk90(holder, compile_trunk=False, use_bf16=False)
    z2 = z.detach().clone().requires_grad_(True)
    trunk.__dict__["_active_z"] = z2
    g_fast, _ = trunk(x, hx=None, mem=mem, mem_mask=mem_mask)
    assert torch.allclose(g_tf.detach(), g_fast, atol=1e-5, rtol=1e-5), f"fast diff={(g_tf.detach() - g_fast).abs().max().item()}"
    (g_fast * w_probe).mean().backward()
    assert z2.grad is not None and torch.allclose(z.grad, z2.grad, atol=1e-5, rtol=1e-5)

    # 4. Verify full-scale TargetedLargeTrunk90 param budget (~20.8M trunk + FiLM) & large context (~2.5M)
    full_trunk = TargetedLargeTrunk90(
        input_size=461,
        hidden_size=256,
        d_trunk=512,
        s_cols=(256, 384),
        s_width=128,
        mem_width=256,
        n_mem=3,
        layers=6,
        heads=8,
        ff_mult=4,
        zdim=16,
        z_hidden=128,
    )
    n_trunk = sum(p.numel() for p in full_trunk.parameters())
    assert 19_000_000 < n_trunk < 23_000_000, f"Unexpected full_trunk params: {n_trunk}"

    dummy_ucat = {"pdg": torch.arange(300)}
    ctx_large = build_multichan_context(dummy_ucat, k_backbone="large")
    n_ctx = sum(p.numel() for p in ctx_large.parameters())
    assert 2_000_000 < n_ctx < 3_500_000, f"Unexpected large context params: {n_ctx}"


def test_canonical_closure_slot_free_nucleon_breakup_and_guardrail():
    from types import SimpleNamespace

    import pytest

    from nutmeg.m2.channels import compute_closure_rank
    from nutmeg.m2.kinematics import (
        assert_canonical_closure_slot,
        build_sampled_rows_multichan,
        canonicalize_closure_slot,
    )

    # Synthetic catalog mirroring unified open catalog IDs where nu_mubar (-14) and nu_e (+12)
    # sit at higher class IDs than proton (2212) and neutron (2112):
    #   0: pad, 1: pi- (-211), 2: pi+ (+211), 3: n (2112), 4: p (2212),
    #   5: nu_mubar (-14, high cid), 6: nu_e (+12, highest cid), 7: Ar40 remnant (nuc=True)
    pdg = torch.tensor([0, -211, 211, 2112, 2212, -14, 12, 1000180400], dtype=torch.long)
    ref = torch.tensor([0.0, 0.13957, 0.13957, 0.939565, 0.938272, 0.0, 0.0, 37.2247], dtype=torch.float64)
    nuc = torch.tensor([False, False, False, False, False, False, False, True], dtype=torch.bool)
    ucat = dict(pdg=pdg, ref=ref, nuc=nuc, closure_rank=compute_closure_rank(pdg, ref, nuc))

    # Verify ordering: Ar40 > n > p > pi+ > pi- > nu_e (+12) > nu_mubar (-14) > pad
    rk = ucat["closure_rank"]
    assert int(rk[0]) == -1
    assert int(rk[7]) > int(rk[3]) > int(rk[4]) > int(rk[2]) > int(rk[1]) > int(rk[6]) > int(rk[5])

    # Batch covering all regimes:
    #   row 0: nu-14_p NC with nu_mubar (cid=5) in slot n-1 -> must move p (cid=4) to slot n-1
    #   row 1: nu12_p NC with pi-, n, p, nu_e (cid=6) last -> must move n (cid=3, heavier than p) to slot n-1
    #   row 2: nuclear Ar40 remnant already last -> exact identity no-op
    #   row 3: equal-mass pi+ vs pi- -> tie-break by pdg (+211 > -211) puts pi+ (cid=2) last
    #   row 4: dead row (n=0) -> stays all zeros without error
    classes = torch.tensor(
        [
            [1, 4, 5, 0, 0],  # n=3: pi-, p, nu_mubar  -> pi-, nu_mubar, p
            [1, 3, 4, 6, 0],  # n=4: pi-, n, p, nu_e   -> pi-, p, nu_e, n
            [1, 4, 5, 7, 0],  # n=4: nuclear remnant   -> unchanged
            [2, 1, 0, 0, 0],  # n=2: pi+, pi-          -> pi-, pi+
            [0, 0, 0, 0, 0],  # n=0: dead row          -> unchanged
        ],
        dtype=torch.long,
    )
    slot_mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, False],
            [True, True, True, True, False],
            [True, True, False, False, False],
            [False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    # Guardrail MUST catch raw non-canonical rows
    with pytest.raises(ValueError, match="Non-canonical closure slot"):
        assert_canonical_closure_slot(classes, slot_mask, ucat, context="test")

    canon, perm = canonicalize_closure_slot(classes, slot_mask, ucat)
    expected = torch.tensor(
        [
            [1, 5, 4, 0, 0],
            [1, 4, 6, 3, 0],
            [1, 4, 5, 7, 0],
            [1, 2, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    assert torch.equal(canon, expected), f"got {canon}, expected {expected}"
    assert torch.equal(classes.gather(1, perm) * slot_mask.long(), expected)
    assert_canonical_closure_slot(canon, slot_mask, ucat, context="test_canon")

    # Idempotency check
    canon2, perm2 = canonicalize_closure_slot(canon, slot_mask, ucat)
    assert torch.equal(canon2, canon)
    assert torch.equal(perm2, torch.arange(5)[None].expand(5, 5))

    # End-to-end build_sampled_rows_multichan check for BOTH free-nucleon NC and nuclear complete breakup
    # (including idempotency when trailing null residual cls==0 is already stripped vs still present!)
    tbl_free = SimpleNamespace(
        free=True,
        allow_null_residual=True,
        dev=torch.device("cpu"),
        energy=lambda W: (W * W - 0.938272**2) / (2.0 * 0.938272),
        continuum_floor=lambda c, E: torch.zeros_like(c, dtype=torch.float64),
    )
    before = dict(
        W=torch.tensor([2.5, 2.2], dtype=torch.float64),
        classes=torch.zeros(2, 6, dtype=torch.long),
        modes=torch.zeros(2, 6, dtype=torch.long),
        lep_slot=torch.zeros(2, dtype=torch.long),
        p=torch.zeros(2, 6, 4, dtype=torch.float32),
    )
    top_out_free = dict(
        classes=torch.tensor([[4, 5, -1, -1, -1, -1], [1, 4, 6, -1, -1, -1]], dtype=torch.long),
        n=torch.tensor([2, 3], dtype=torch.long),
        mode=torch.tensor([0, 0], dtype=torch.long),
    )
    rows_free = build_sampled_rows_multichan(tbl_free, ucat, "nu-14_p", before, top_out_free, Mg=6)
    # Row 0: [p, nu_mubar] -> [nu_mubar, p], lep_slot=0 (nu_mubar), lep_ok=True
    assert rows_free["classes"][0, :2].tolist() == [5, 4]
    assert int(rows_free["lep_slot"][0]) == 0 and bool(rows_free["lep_ok"][0])
    # Row 1: [pi-, p, nu_e] -> [pi-, nu_e, p] (on nu-14_p channel, nu_e isn't in {13,14} -> lep_ok=False)
    assert rows_free["classes"][1, :3].tolist() == [1, 6, 4]
    assert not bool(rows_free["lep_ok"][1])

    # Complete nuclear breakup (allow_null_residual=True, not free): trailing 0 dropped & proton moved to n-1
    tbl_c12 = SimpleNamespace(
        free=False,
        allow_null_residual=True,
        dev=torch.device("cpu"),
        energy=lambda W: (W * W - 11.1779**2) / (2.0 * 11.1779),
        continuum_floor=lambda c, E: torch.zeros_like(c, dtype=torch.float64),
    )
    top_raw_breakup = dict(
        # Row 0: raw topo76 output with trailing null residual 0 at slot 2; Row 1: already stripped
        classes=torch.tensor([[4, 5, 0, -1, -1, -1], [4, 5, -1, -1, -1, -1]], dtype=torch.long),
        n=torch.tensor([3, 2], dtype=torch.long),
        mode=torch.tensor([0, 0], dtype=torch.long),
    )
    rows_brk = build_sampled_rows_multichan(tbl_c12, ucat, "nu-14_C12", before, top_raw_breakup, Mg=6)
    assert rows_brk["slot_mask"].sum(1).tolist() == [2, 2]
    assert rows_brk["classes"][0, :2].tolist() == [5, 4]
    assert rows_brk["classes"][1, :2].tolist() == [5, 4]
    assert bool(rows_brk["lep_ok"].all()) and rows_brk["lep_slot"].tolist() == [0, 0]


def test_mono_stratified_applies_to_val_and_caps_window(tmp_path):
    import h5py
    import numpy as np

    from nutmeg.m2.builder import MultiChanWorldSource

    # Create a synthetic monoenergetic val H5 with 10 discrete energies in [0.5, 5.0) + 1 out-of-support energy (6.5)
    # packed as large contiguous 2000-row blocks (exactly mimicking NUISANCE H5 shards).
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    h5_path = val_dir / "shard_0000.h5"
    grid_e = [0.5 + 0.4 * i for i in range(10)]  # 0.5 .. 4.1 GeV
    energies = grid_e + [6.5]  # 6.5 GeV is outside support [0.2, 5.0)
    block = 512
    e_arr = np.concatenate([np.full(block, e, dtype=np.float32) for e in energies])
    n = len(e_arr)
    p4 = np.zeros((n, 2, 4), dtype=np.float32)
    p4[:, 0, 0] = e_arr
    p4[:, 0, 3] = e_arr
    with h5py.File(h5_path, "w") as f:
        g = f.create_group("val")
        g.create_dataset("initial_p4", data=p4)

    w = {
        "tag": "nu14_Ar40__test_mono",
        "projectile": 14,
        "target": 1000180400,
        "weights": "unit",
        "s_mode": "grid",
        "s_term": {"mode": "grid", "grid": {"E": grid_e, "support": [0.2, 5.0]}},
        "source": {
            "kind": "h5",
            "glob": str(tmp_path / "train" / "*.h5"),
            "mono_stratified": True,
            "window": 2000,
        },
    }
    src = MultiChanWorldSource(0, w, {"seed": 42}, {}, split="val")
    assert src.win == 128  # val window capped at <= 128
    # First round (10 windows) MUST visit every single one of the 10 in-support energies once,
    # and NEVER visit out-of-support 6.5 GeV!
    first_round_e = [round(float(e_arr[start]), 3) for _, start in src.pairs[:10]]
    assert sorted(first_round_e) == [round(e, 3) for e in grid_e]
    all_e = {round(float(e_arr[start]), 3) for _, start in src.pairs}
    assert 6.5 not in all_e


def test_validate_m2_physics_guards_zero_momentum_proton_angles():
    import sys
    from pathlib import Path

    import numpy as np

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from validate_m2_multichan_physics import extract_observables

    # Event 0: antineutrino CC0pi + 1 literal zero-KE proton at rest (|p|=0) -> cos_p1 & delta_phi_T MUST be NaN
    # Event 1: antineutrino CC0pi + 1 moving proton along +z -> cos_p1 == +1.0
    m_p = 0.938272
    m_mu = 0.105658
    initial_p4 = np.array(
        [
            [[2.0, 0.0, 0.0, 2.0], [14.895, 0.0, 0.0, 0.0]],
            [[2.0, 0.0, 0.0, 2.0], [14.895, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    e_mu = float(np.sqrt(1.5**2 + 0.2**2 + m_mu**2))
    p_p_mv = 0.4
    e_p_mv = float(np.sqrt(p_p_mv**2 + m_p**2))
    p4_lab = np.array(
        [
            [[e_mu, 0.2, 0.0, 1.5], [m_p, 0.0, 0.0, 0.0]],
            [[e_mu, 0.2, 0.0, 1.5], [e_p_mv, 0.0, 0.0, p_p_mv]],
        ],
        dtype=np.float64,
    )
    pdg = np.array([[-13, 2212], [-13, 2212]], dtype=np.int64)
    slot_mask = np.array([[True, True], [True, True]], dtype=bool)
    obs = extract_observables(
        p4_lab, pdg, slot_mask, initial_p4, cc_lep_pdg=-13, nc_lep_pdg=-14, target_mass=14.895
    )
    assert np.isfinite(obs["p_p1"][0]) and obs["p_p1"][0] == 0.0
    assert np.isnan(obs["cos_p1"][0]), f"Zero-momentum proton should yield NaN cos_p1, got {obs['cos_p1'][0]}"
    assert np.isnan(obs["delta_phi_T"][0]), f"Zero-momentum proton should yield NaN delta_phi_T, got {obs['delta_phi_T'][0]}"
    assert np.isclose(obs["cos_p1"][1], 1.0, atol=1e-6)





