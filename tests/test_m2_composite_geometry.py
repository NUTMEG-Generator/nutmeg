"""Regression tests for single-source-of-truth composite constants and K91 cluster geometry."""
from __future__ import annotations

import json
import math
from importlib import resources

import pytest
import torch
import torch.nn as nn

import nutmeg.m2.geometry as geom_pkg
import nutmeg.m2.geometry.composite_constants as cc
import nutmeg.m2.geometry.composite_geom as cg
import nutmeg.m2.geometry.composite_vocab as cv
from nutmeg.m2.brc import brc_kmag, scalar_context
from nutmeg.m2.channels import CHANNELS, TARGET_INFO, build_unified_open_catalog
from nutmeg.m2.charts.chart91 import DEFAULT_SCALES
from nutmeg.m2.composition import make_multichan_composition
from nutmeg.m2.fast.config import M2FastConfig
from nutmeg.m2.geometry.teacher_forcing import build_k91_teacher_geometry, reorder_rows
from nutmeg.m2.kinematics import (
    build_multichan_context,
    build_multichan_k,
    lepton_mask_for_channel,
    pack_k_encoded,
)
from nutmeg.m2.trainer import build_zmap_from_registry


def _build_small_nu14_ar40(seed: int = 123):
    ucat = build_unified_open_catalog()
    worlds = [
        {"name": "GENIE", "release": "3.4.0", "tune": "AR23_20i_00_000", "tag": "g0"},
    ]
    reg = {
        "zdim": 16,
        "ndial": 0,
        "e_lo": 0.11,
        "e_hi": 9.0,
        "slot_cap": 33,
        "qmax": 10.0,
        "worlds": worlds,
    }
    zmap = build_zmap_from_registry(reg, seed, torch.device("cpu"))
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=["nu14_Ar40"],
        device="cpu",
        seed=seed,
        rate_head=True,
        rate_knots=5,
        e_lo=0.11,
        e_hi=9.0,
        slot_cap=33,
    )
    k, kt = build_multichan_k(
        zmap,
        seed=seed,
        device="cpu",
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone="base",
        slot_cap=33,
        qmax=10.0,
    )
    ctx = build_multichan_context(ucat, k_backbone="base")
    _ = nn.ModuleDict(dict(composition=c, kinematics=k, context=ctx, zmap=zmap))
    c.eval()
    k.eval()
    ctx.eval()
    zmap.eval()
    return ucat, c, k, kt, ctx, zmap


def _make_nu14_ar40_cluster_batch(
    ucat: dict,
    tbl,
    zmap,
    *,
    e_beam_gev: float,
    m_gg_list: list[float],
    with_g61: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Construct exact on-shell CM events: [mu-, gamma, gamma, p, 39K(var)] with a ``g g`` cluster."""
    proj_pdg, tgt_pdg = CHANNELS["nu14_Ar40"]
    m_tgt = float(TARGET_INFO[tgt_pdg].mass)
    cls_mu, cls_g, cls_p, cls_rem = 11, 13, 23, 788  # mu-, gamma, p, 39K (remnant)
    m_mu = float(ucat["ref"][cls_mu].double().item())
    m_g = float(ucat["ref"][cls_g].double().item())
    m_p = float(ucat["ref"][cls_p].double().item())
    m_rem_ref = float(ucat["ref"][cls_rem].double().item())
    assert m_g == 0.0

    bsz = len(m_gg_list)
    m_slots = 5
    p4_init = torch.zeros((bsz, 2, 4), dtype=torch.float64)
    p4_init[:, 0, 0] = e_beam_gev
    p4_init[:, 0, 3] = e_beam_gev
    p4_init[:, 1, 0] = m_tgt
    p_tot = p4_init.sum(dim=1)
    s_vals = (p_tot[:, 0].square() - p_tot[:, 1:].square().sum(dim=-1)).clamp_min(1e-12)
    w_vals = s_vals.sqrt()
    kmag = brc_kmag(p4_init[:, 0], p_tot, w_vals)
    scal = scalar_context(torch.full((bsz,), e_beam_gev, dtype=torch.float64), w_vals)

    # Exact 3-body decay in CM frame: W -> (mu- + p + rem) + X(m_gg), with X -> g + g
    # Place mu- along +z, p along +x, rem carrying recoil, X along -z.
    p_cm = torch.zeros((bsz, m_slots, 4), dtype=torch.float64)
    p_mu_mag = 0.8
    p_p_mag = 0.4
    p_x_vec = torch.tensor([0.2, 0.15, -0.5], dtype=torch.float64)
    p_x_mag = float(p_x_vec.norm().item())
    m_rem_actual = m_rem_ref + 0.05  # variable-mass remnant slightly above ground state

    p_mu = torch.tensor([math.hypot(m_mu, p_mu_mag), 0.0, 0.0, p_mu_mag], dtype=torch.float64)
    p_p = torch.tensor([math.hypot(m_p, p_p_mag), p_p_mag, 0.0, 0.0], dtype=torch.float64)
    for b, m_gg in enumerate(m_gg_list):
        e_x = math.hypot(m_gg, p_x_mag)
        # Boost two back-to-back photons from X rest frame (orthogonal to p_x) into CM frame
        n_dir = p_x_vec / p_x_mag
        e_g_rf = 0.5 * m_gg
        # Choose unit vector perpendicular to n_dir
        orth = torch.cross(n_dir, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), dim=0)
        orth = orth / orth.norm()
        beta = p_x_mag / e_x
        gamma = e_x / m_gg
        g1_3 = orth * e_g_rf + n_dir * (gamma * beta * e_g_rf)
        g2_3 = -orth * e_g_rf + n_dir * (gamma * beta * e_g_rf)
        g1 = torch.cat((torch.tensor([gamma * e_g_rf], dtype=torch.float64), g1_3))
        g2 = torch.cat((torch.tensor([gamma * e_g_rf], dtype=torch.float64), g2_3))
        # Adjust remnant momentum and exact mass by absorbing the remaining CM 4-vector
        p_rem = torch.tensor([float(w_vals[b].item()), 0.0, 0.0, 0.0], dtype=torch.float64) - p_mu - p_p - g1 - g2
        rem_m2 = float((p_rem[0].square() - p_rem[1:].square().sum()).item())
        assert rem_m2 > m_rem_ref**2, f"Remnant off-shell/below floor: sqrt({rem_m2}) vs {m_rem_ref} (ref={m_rem_actual})"
        p_cm[b, 0] = p_mu
        p_cm[b, 1] = g1
        p_cm[b, 2] = g2
        p_cm[b, 3] = p_p
        p_cm[b, 4] = p_rem

    classes = torch.tensor([[cls_mu, cls_g, cls_g, cls_p, cls_rem]], dtype=torch.long).expand(bsz, m_slots).clone()
    proxy_classes = ucat["proxy_class"][classes].long()
    slot_mask = torch.ones((bsz, m_slots), dtype=torch.bool)
    variable = torch.tensor([[False, False, False, False, True]], dtype=torch.bool).expand(bsz, m_slots).clone()
    ref = ucat["ref"].double()[classes]
    fixed64 = ref.clone()
    mass_lower = ref.clone()
    init_masses = torch.tensor([0.0, m_tgt], dtype=torch.float32).unsqueeze(0).expand(bsz, 2).clone()

    common = {
        "initial_p4": p4_init,
        "initial_pdg": torch.tensor([proj_pdg, tgt_pdg], dtype=torch.long).unsqueeze(0).expand(bsz, 2).clone(),
        "initial_species_id": tbl.initial_classes.detach().cpu().long().unsqueeze(0).expand(bsz, 2).clone(),
        "initial_masses": init_masses,
        "initial_mask": torch.ones((bsz, 2), dtype=torch.bool),
        "W": w_vals,
        "P": p_tot,
        "basis": torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(bsz, 3, 3).clone(),
        "beam": torch.full((bsz,), e_beam_gev, dtype=torch.float32),
        "kmag": kmag.float(),
        "projectile_index": torch.zeros(bsz, dtype=torch.long),
        "scalars": scal.float(),
        "modes": variable.long(),
        "slot_mask": slot_mask,
        "variable": variable,
        "fixed_mass64": fixed64,
        "fixed_mass": fixed64.float(),
        "mass_lower": mass_lower,
        "reference": ref,
        "lep_slot": torch.zeros(bsz, dtype=torch.long),
        "lep_ok": torch.ones(bsz, dtype=torch.bool),
        "p": p_cm,
        "p_true": p_cm,
        "zp_world": torch.zeros(bsz, dtype=torch.long),
        "zp_dial": torch.zeros((bsz, int(zmap.ndial)), dtype=torch.float32),
        "zp_free": torch.zeros((bsz, int(zmap.zdim)), dtype=torch.float32),
        "zp_sfac": torch.ones(bsz, dtype=torch.float64),
    }
    bt_phys = dict(common, classes=classes)
    bt_proxy = dict(common, classes=proxy_classes)
    if with_g61:
        # Slots 1 and 2 are the two photons -> bitmask (1 << 1) | (1 << 2) == 0b110
        bt_proxy["g61_top"] = torch.tensor([[0b110, 0, 0, 0, 0, 0]], dtype=torch.int64).expand(bsz, 6).clone()
        bt_proxy["g61_sub"] = torch.zeros((bsz, 6, 3), dtype=torch.int64)
    return bt_phys, bt_proxy, m_slots


def test_composite_constants_single_source_of_truth():
    sig65 = json.loads(
        resources.files("nutmeg.m2.reference").joinpath("SIG65.json").read_text(encoding="utf-8")
    )
    expected_delta = float(sig65["delta"])

    assert cc.REST_FREE == cv.REST_FREE == cg.REST_FREE == geom_pkg.REST_FREE == 0
    assert cc.REST_VARDEP == cv.REST_VARDEP == cg.REST_VARDEP == geom_pkg.REST_VARDEP == 1
    assert cc.REST_FIXED == cv.REST_FIXED == cg.REST_FIXED == geom_pkg.REST_FIXED == 2

    assert cc.K_MT == cv.K_MT == cg.K_MT == geom_pkg.K_MT == 0
    assert cc.K_OT == cv.K_OT == cg.K_OT == geom_pkg.K_OT == 1
    assert cc.K_MEM == cv.K_MEM == geom_pkg.K_MEM == 2
    assert cc.K_SOT == cv.K_SOT == cg.K_SOT == geom_pkg.K_SOT == 3

    assert cc.DELTA == cv.DELTA == cg.DELTA == geom_pkg.DELTA == pytest.approx(expected_delta)
    assert cc.DELTA == pytest.approx(0.97)
    assert cc.MCAP == cv.MCAP == cg.MCAP == geom_pkg.MCAP == 1.0e9
    assert cc.N_ROLE == cv.N_ROLE == cg.N_ROLE == geom_pkg.N_ROLE == 12
    assert cc.N_X == cv.N_X == cg.N_X == geom_pkg.N_X == 8

    # Verify remx_fields uses canonical DELTA=0.97 (not legacy 0.6)
    m = torch.zeros((2, 4), dtype=torch.float64)
    tb = torch.tensor([0, 1], dtype=torch.long)
    M = torch.tensor([2.0, 2.0], dtype=torch.float64)
    kap = torch.tensor([0.85, 1.2], dtype=torch.float64)
    restb = torch.tensor([0b11, 0b11], dtype=torch.int64)
    MS = torch.tensor([0.5, 0.5], dtype=torch.float64)
    sizeS = torch.tensor([2, 2], dtype=torch.long)
    xshi, _, _, _ = cg.remx_fields(m, tb, M, kap, restb, MS, sizeS, 4)
    assert torch.allclose(xshi, torch.tensor([0.85, 0.97], dtype=torch.float64))


def test_emit_object_and_split_geometry91_roundtrip_all_rest_kinds():
    R = torch.tensor(
        [
            [2.0, 0.1, -0.05, 0.2],
            [3.0, -0.1, 0.08, 0.15],
            [40.0, 0.2, 0.0, -0.3],
        ],
        dtype=torch.float64,
    )
    m_o = torch.tensor([0.0, 0.14, 0.548], dtype=torch.float64)
    lo = torch.tensor([0.0, 0.28, 36.28], dtype=torch.float64)
    A = lo.clone()
    rk = torch.tensor([cc.REST_FIXED, cc.REST_FREE, cc.REST_VARDEP], dtype=torch.long)
    m_rest = torch.tensor([0.0, 0.28, 36.28], dtype=torch.float64)
    kmag = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64)
    W = torch.tensor([40.0, 40.0, 40.5], dtype=torch.float64)

    wd = cg.window(R, m_o, lo, A, rk, kmag, W)
    kap = wd["kap"]
    span = kap * (kap + 2.0 * lo)
    above = torch.tensor([0.0, 0.35 * float(span[1]), 0.40 * float(span[2])], dtype=torch.float64)
    up = span - above
    u = torch.tensor([0.2, -0.3, 0.1], dtype=torch.float64)
    phi = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)

    po, rec, _, _, _ = cg.emit_object(wd, above, up, u, phi, m_rest, from_c=False)
    assert float((po + rec - R).abs().max().item()) < 1e-12

    gm = cg.split_geometry91(
        R,
        po,
        m_o,
        lo,
        A,
        rk,
        m_rest,
        kmag,
        W,
        scales=DEFAULT_SCALES,
        parent_mass=wd["M"],
        stable_above=above,
    )
    assert bool(gm["ok"].all())
    assert torch.equal(gm["zpres"], rk != cc.REST_FIXED)
    assert torch.equal(gm["hp"], rk == cc.REST_VARDEP)
    assert bool(torch.isfinite(gm["logrho"]).all())


def test_teacher_forcing_and_k91_nll_with_composite_clusters():
    ucat, c, k, _kt, ctx, zmap = _build_small_nu14_ar40(seed=17)
    tbl = c.reactions["nu14_Ar40"]
    lep_mask = lepton_mask_for_channel(ucat, "nu14_Ar40", "cpu")

    # 0.548 GeV (< 0.6) and 0.800 GeV (in (0.6, 0.97], catching DELTA=0.6 regressions)
    bt_phys, bt_proxy, mb = _make_nu14_ar40_cluster_batch(
        ucat, tbl, zmap, e_beam_gev=3.0, m_gg_list=[0.548, 0.800], with_g61=True
    )
    bt_proxy_ord, _ = reorder_rows(bt_proxy)
    perm = bt_proxy_ord["o63_perm"]
    bt_phys_ord = dict(bt_phys)
    for key in ("classes", "modes", "fixed_mass", "variable", "slot_mask", "fixed_mass64", "mass_lower", "reference", "p"):
        v = bt_phys[key]
        ix = perm.view(perm.shape + (1,) * (v.dim() - 2)).expand_as(v)
        bt_phys_ord[key] = v.gather(1, ix)

    geo = build_k91_teacher_geometry(bt_proxy_ord, mb, qmax=float(k.qmax), lepton_mask=lep_mask)
    c62 = geo["c62"]
    assert bool(c62["has_grp"].all())
    assert bool(c62["t_ok"].all())
    t_kind = c62["t_kind"]
    t_comp = c62["t_comp"]
    assert bool((t_kind == cc.K_OT).any())
    assert bool((t_kind == cc.K_MEM).any())
    assert bool(t_comp[t_kind == cc.K_OT].all())
    assert not bool(t_comp[t_kind == cc.K_MEM].any())

    with torch.no_grad():
        enc = pack_k_encoded(ctx("nu14_Ar40", tbl, bt_phys_ord), bt_phys_ord, zmap)
        kloss, k_out = k.nll(enc, geo)
    assert bool(torch.isfinite(kloss).all())
    assert bool(torch.isfinite(k_out["nll59"]).all())


def test_k91_sample_forced_composite_cluster_succeeds():
    ucat, c, k, kt, ctx, zmap = _build_small_nu14_ar40(seed=29)
    tbl = c.reactions["nu14_Ar40"]
    lep_mask = lepton_mask_for_channel(ucat, "nu14_Ar40", "cpu")

    # Bias chooser extra logit for class 0 ("g g") so every event opens a composite cluster
    with torch.no_grad():
        k.ch63.extra.bias.fill_(-100.0)
        k.ch63.extra.bias[0] = 1000.0
        k.ch63.species.bias.fill_(-100.0)

    bt_phys, bt_proxy, mb = _make_nu14_ar40_cluster_batch(
        ucat, tbl, zmap, e_beam_gev=3.0, m_gg_list=[0.548] * 8, with_g61=False
    )
    chart = kt.C.chart(bt_proxy, mb, lepton_mask=lep_mask)
    with torch.no_grad():
        enc = pack_k_encoded(ctx("nu14_Ar40", tbl, bt_phys), bt_phys, zmap)
        gens = [torch.Generator().manual_seed(101 + i) for i in range(3)]
        p_cm, st = k.sample(enc, chart, gens[0], gens[1], gen_c63=gens[2])

    assert bool(((st["c59_code"] & 1) > 0).any(dim=1).all())
    assert not bool(st["fail"].any())
    assert bool(torch.isfinite(p_cm).all())
    sm = bt_phys["slot_mask"]
    p_sum = p_cm.double().masked_fill(~sm[..., None], 0.0).sum(dim=1)
    assert float((p_sum[:, 0] - bt_phys["W"].double()).abs().max().item()) < 1e-6
    assert float(p_sum[:, 1:].abs().max().item()) < 1e-6
