"""Exact mathematical & gradient equivalence tests for optimized all_worlds_loss (DDP sharding + fused ops) and T1."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from nutmeg.m2.channels import CHANNELS, TARGET_INFO
from nutmeg.m2.composition import (
    ChannelRateManager,
    RateHeadM2,
    _eval_clamped_bspline_np,
    _eval_clamped_bspline_torch,
    make_multichan_composition,
)
from nutmeg.m2.theory_regularizers import (
    M2TheoryRegularizerManager,
    RateHeadTheoryRegularizer,
    TheoryRegularizerConfig,
    sample_theory_z_probes,
)
from nutmeg.m2.trainer import theory_step_want_stats
from tests.test_m2_multichan_rate_head import _TestZMap, install_cpu_m2_env


def _extend_ucat_with_c12_o16(ucat: dict) -> dict:
    """Append C12 and O16 nuclei to compact CPU test catalog so Ar40/C12/O16/p channels all construct cleanly."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ucat.items()}
    for pdg, a_v, z_v in ((1000060120, 12, 6), (1000080160, 16, 8)):
        if int(out["azcls"][a_v, z_v].item()) >= 0:
            continue
        cls_id = int(len(out["pdg"]))
        m_v = float(TARGET_INFO[pdg].mass)
        out["pdg"] = torch.cat([out["pdg"], torch.tensor([pdg], dtype=torch.long)])
        out["ref"] = torch.cat([out["ref"], torch.tensor([m_v], dtype=torch.float64)])
        out["q"] = torch.cat([out["q"], torch.tensor([[z_v, a_v, 0, 0]], dtype=torch.long)])
        out["nuc"] = torch.cat([out["nuc"], torch.tensor([True], dtype=torch.bool)])
        out["continuum_min"] = torch.cat([out["continuum_min"], torch.tensor([0.0], dtype=torch.float64)])
        out["ground_allowed"] = torch.cat([out["ground_allowed"], torch.tensor([True], dtype=torch.bool)])
        out["proxy_class"] = torch.cat([out["proxy_class"], torch.tensor([32], dtype=torch.long)])
        out["closure_rank"] = torch.cat([out["closure_rank"], torch.tensor([cls_id], dtype=torch.long)])
        out["azcls"][a_v, z_v] = cls_id
        out["nucA"] = torch.cat([out["nucA"], torch.tensor([a_v], dtype=torch.long)])
        out["nucZ"] = torch.cat([out["nucZ"], torch.tensor([z_v], dtype=torch.long)])
        out["nucCls"] = torch.cat([out["nucCls"], torch.tensor([cls_id], dtype=torch.long)])
        out["nucRef"] = torch.cat([out["nucRef"], torch.tensor([m_v], dtype=torch.float64)])
    return out


def _make_mixed_kind_registry(n_channels_subset: list[str] | None = None) -> tuple[list[str], dict]:
    """Build multi-channel registry covering all 6 calibrated kinds + normalized-only/dial/held-out worlds."""
    chans = (
        list(n_channels_subset)
        if n_channels_subset is not None
        else [
            "nu14_Ar40",
            "nu-14_Ar40",
            "nu12_Ar40",
            "nu-12_Ar40",
            "nu14_C12",
            "nu-14_C12",
            "nu12_C12",
            "nu-12_C12",
            "nu14_O16",
            "nu-14_O16",
            "nu14_p",
        ]
    )
    rng = np.random.default_rng(20261206)
    worlds: list[dict] = []

    def _frb(e0: float, e1: float, n_bins: int, fk: str, scale: float) -> dict:
        edges = np.geomspace(e0, e1, n_bins + 1)
        mids = np.sqrt(edges[:-1] * edges[1:])
        de = np.diff(edges)
        if fk == "uniform":
            phi = np.ones_like(mids)
            fp, fr, fv = 0.0, 1.0, 1.0
        else:
            phi = (mids / 10.0) ** (-1.0)
            fp, fr, fv = -1.0, 10.0, 1.0
        ints = scale * mids * phi * de
        return dict(
            edges=edges.tolist(),
            log_int_target_1e38=np.log(ints).tolist(),
            rate_total_1e38=float(ints.sum()),
            flux_kind=fk,
            flux_power=fp,
            flux_reference_gev=fr,
            flux_value=fv,
        )

    # 13 calibrated worlds (prime number so uneven for world_size in {2, 3, 8}!) covering ALL 6 kinds:
    specs_plan = [
        (chans[0], "GENIE", "3.4.0", "T1", "flux_uni_16"),
        (chans[0], "GENIE", "3.4.0", "T1", "flux_pl_10"),
        (chans[1 % len(chans)], "GENIE", "3.4.0", "T2", "grid"),
        (chans[2 % len(chans)], "GiBUU", "2025p1", "default", "grid_cc"),
        (chans[3 % len(chans)], "NEUT", "5.8.0", "DCC", "cal_sigma"),
        (chans[4 % len(chans)], "GiBUU", "2025p1", "default", "cal_sigma_cc"),
        (chans[5 % len(chans)], "NuWro", "25.3.1", "SF", "integral_solo"),
        (chans[0], "GENIE", "3.4.0", "T1", "integral_overdet"),
        (chans[6 % len(chans)], "GENIE", "3.4.0", "T3", "flux_uni_4"),
        (chans[7 % len(chans)], "NEUT", "5.8.0", "default", "cal_sigma"),
        (chans[8 % len(chans)], "NuWro", "25.3.1", "LFGRPA", "grid"),
        (chans[9 % len(chans)], "GENIE", "3.4.0", "T2", "flux_pl_10"),
        (chans[10 % len(chans)], "GiBUU", "2025p1", "default", "cal_sigma_cc"),
    ]
    for idx, (ch, nm, rl, tn, kind_tag) in enumerate(specs_plan):
        proj, tgt = CHANNELS[ch]
        base = dict(
            tag=f"{ch}__{nm}_{tn}_{idx}",
            channel=ch,
            projectile=proj,
            target=tgt,
            name=nm,
            release=rl,
            tune=tn,
            share=0.05,
            selection="incl",
            held_out=False,
            dial_world=False,
            has_abs_rate=True,
        )
        if kind_tag == "flux_uni_16":
            frb = _frb(0.20, 8.0, 16, "uniform", 32.0 + idx)
            base["s_term"] = dict(mode="stock", flux_rate_bins=frb, support=[0.20, 8.0])
        elif kind_tag == "flux_uni_4":
            frb = _frb(8.0, 10.0, 4, "uniform", 30.0 + idx)
            base["s_term"] = dict(mode="stock", flux_rate_bins=frb, support=[8.0, 10.0])
        elif kind_tag == "flux_pl_10":
            frb = _frb(10.0, 48.0, 10, "power_law", 35.0 + idx)
            base["s_term"] = dict(mode="flux_tilt", flux_rate_bins=frb, support=[10.0, 48.0])
        elif kind_tag == "grid":
            e_g = np.array([0.4, 0.9, 2.0, 4.9, 12.0, 30.0])
            base["s_term"] = dict(
                mode="grid",
                grid=dict(
                    E=e_g.tolist(),
                    Delta=[0.4, 0.7, 1.5, 3.0, 8.0, 18.0],
                    log_sigma_grid_1e38=np.log((24.0 + idx) * e_g).tolist(),
                    support=[0.4, 30.0],
                ),
            )
        elif kind_tag == "grid_cc":
            e_g = np.array([0.5, 1.2, 3.0, 8.0, 20.0])
            base["selection"] = "cc"
            base["s_term"] = dict(
                mode="grid_cc",
                grid=dict(
                    E=e_g.tolist(),
                    Delta=[0.5, 1.0, 2.0, 5.0, 10.0],
                    log_sigma_grid_1e38=np.log((19.0 + idx) * e_g).tolist(),
                    support=[0.5, 20.0],
                ),
            )
        elif kind_tag == "cal_sigma":
            n_g = 9 + (idx % 4)
            e_g = np.geomspace(0.35 + 0.03 * idx, 38.0 + 0.5 * idx, n_g)
            base["s_term"] = dict(
                mode="flux_tilt",
                cal_sigma_bins=dict(
                    e_gev=e_g.tolist(),
                    log_sigma_1e38=np.log((22.0 + idx) * e_g).tolist(),
                    weights=rng.uniform(0.5, 2.0, size=n_g).tolist(),
                    process_coverage="inclusive",
                ),
            )
        elif kind_tag == "cal_sigma_cc":
            n_g = 7 + (idx % 3)
            e_g = np.geomspace(0.45 + 0.02 * idx, 25.0 + 0.4 * idx, n_g)
            base["selection"] = "cc"
            base["s_term"] = dict(
                mode="off",
                cal_sigma_bins=dict(
                    e_gev=e_g.tolist(),
                    log_sigma_1e38=np.log((18.0 + idx) * e_g).tolist(),
                    weights=rng.uniform(0.5, 2.0, size=n_g).tolist(),
                    process_coverage="CC_only",
                ),
            )
        elif kind_tag in ("integral_solo", "integral_overdet"):
            base["s_term"] = dict(mode="stock", support=[0.20, 8.5])
            base["rate_total_1e38"] = 950.0 + 15.0 * idx
        else:
            raise AssertionError(kind_tag)
        worlds.append(base)

    # Append strictly non-calibrated / excluded worlds that MUST NEVER enter all_worlds_loss!
    proj0, tgt0 = CHANNELS[chans[0]]
    worlds.extend(
        [
            dict(
                tag="norm_only_world",
                channel=chans[0],
                projectile=proj0,
                target=tgt0,
                name="GENIE",
                release="pitt",
                tune="G18_02a",
                share=0.05,
                selection="incl",
                normalized_only=True,
                s_term=dict(mode="stock", support=[0.2, 8.0]),
                rate_total_1e38=500.0,
            ),
            dict(
                tag="uncal_flux_tilt",
                channel=chans[0],
                projectile=proj0,
                target=tgt0,
                name="NEUT",
                release="5.8.0",
                tune="uncal",
                share=0.05,
                selection="incl",
                s_term=dict(mode="flux_tilt", support=[0.2, 8.0]),
            ),
            dict(
                tag="dial_excluded",
                channel=chans[0],
                projectile=proj0,
                target=tgt0,
                name="GENIE",
                release="3.4.0",
                tune="T1",
                share=0.05,
                selection="incl",
                dial_world=True,
                has_abs_rate=True,
                rate_total_1e38=500.0,
                s_term=dict(mode="stock", support=[0.2, 8.0]),
            ),
            dict(
                tag="held_out_excluded",
                channel=chans[0],
                projectile=proj0,
                target=tgt0,
                name="GENIE",
                release="3.4.0",
                tune="HO",
                share=0.0,
                selection="incl",
                held_out=True,
                has_abs_rate=True,
                rate_total_1e38=500.0,
                s_term=dict(mode="stock", support=[0.2, 8.0]),
            ),
        ]
    )

    reg = dict(
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
        zdim=16,
        ndial=4,
        channels={ch: dict(channel_weight=1.0 / len(chans)) for ch in chans},
        worlds=worlds,
    )
    return chans, reg


def _collect_grads(modules: list[nn.Module]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for mi, mod in enumerate(modules):
        for name, p in mod.named_parameters():
            key = f"m{mi}.{name}"
            if p.grad is None:
                out[key] = torch.zeros_like(p, dtype=torch.float64)
            else:
                out[key] = p.grad.detach().double().clone()
    return out


def _reference_all_worlds_loss(
    rm: ChannelRateManager,
    c_model: nn.Module,
    *,
    lpc_map: dict[int, torch.Tensor | None],
    step: int,
    pcc_warmup: int,
) -> tuple[torch.Tensor, float, int]:
    """Independent per-channel reference implementation using ``_eval_world_subset``."""
    allow_cc = (int(step) > int(pcc_warmup)) and (lpc_map is not None)
    ch_losses = []
    ch_weights = []
    raw_sum = 0.0
    n_tot = 0
    for ch, w_indices in rm.worlds_by_channel.items():
        if ch not in c_model.reactions:
            continue
        active_w = [
            wi
            for wi in w_indices
            if (not rm.specs[wi].get("is_cc", False))
            or (allow_cc and lpc_map.get(wi) is not None)
        ]
        if not active_w:
            continue
        l_ch, r_ch, n_ch = rm._eval_world_subset(
            c_model, ch, active_w, lpc_map=lpc_map, equal_world_weights=True, want_stats=True
        )
        ch_losses.append(l_ch * float(n_ch))
        ch_weights.append(float(n_ch))
        raw_sum += r_ch
        n_tot += n_ch
    return torch.stack(ch_losses).sum() / float(sum(ch_weights)), raw_sum, n_tot


def _reference_t1_compute_loss(
    t1: RateHeadTheoryRegularizer,
    c_model: nn.Module,
    zmap: nn.Module,
    *,
    step: int,
    return_by_region: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Independent per-channel reference T1 implementation matching pre-optimization loop."""
    dev = next(c_model.parameters()).device
    probes = sample_theory_z_probes(
        zmap,
        t1.vertex_worlds,
        n_interior=t1.cfg.t1_n_z_interior,
        n_extrap=t1.cfg.t1_n_z_extrap,
        extrap_scale=t1.cfg.t1_extrap_scale,
        detach_anchors=t1.cfg.t1_detach_z,
        step=step,
        seed=t1.cfg.seed + 101,
        device=dev,
    )
    z_all = probes["z_all"]
    eval_ch = list(t1.active_channels)
    log_sig_by_ch = {
        ch: t1._eval_channel_log_sigma(c_model, ch, z_all, use_rate_head=bool(t1.ch_has_abs_rate.get(ch, False)))
        for ch in eval_ch
    }
    n_z_tot = int(z_all.shape[0])
    v_slice = probes["slices"].get("vertex", slice(0, 0))
    unsup_by_ch = {ch: t1._channel_unsupervised_mask(ch, n_z_tot, v_slice, dev) for ch in eval_ch}

    curv_terms = []
    max_neg_slope = 0.0
    max_abs_d2 = 0.0
    for ch in eval_ch:
        if not bool(t1.ch_has_abs_rate.get(ch, False)):
            continue
        lc, st = t1._curvature_loss(log_sig_by_ch[ch], e_mask=unsup_by_ch.get(ch))
        curv_terms.append(lc)
        max_neg_slope = max(max_neg_slope, st["max_neg_slope"])
        max_abs_d2 = max(max_abs_d2, st["max_abs_d2"])
    loss_curv = torch.stack(curv_terms).mean() if curv_terms else torch.zeros((), dtype=torch.float64, device=dev)

    lfu_terms = []
    lfu_max_exc = 0.0
    for ch_mu, ch_e, _ in t1.lfu_pairs:
        if ch_mu in log_sig_by_ch and ch_e in log_sig_by_ch:
            both_abs = bool(t1.ch_has_abs_rate.get(ch_mu, False) and t1.ch_has_abs_rate.get(ch_e, False))
            m_mu, m_e = unsup_by_ch.get(ch_mu), unsup_by_ch.get(ch_e)
            m_pair = (m_mu | m_e) if (m_mu is not None and m_e is not None) else None
            ll, st = t1._lfu_loss(log_sig_by_ch[ch_mu], log_sig_by_ch[ch_e], has_abs=both_abs, e_mask=m_pair)
            lfu_terms.append(ll)
            lfu_max_exc = max(lfu_max_exc, st["lfu_max_exc"])
    loss_lfu = torch.stack(lfu_terms).mean() if lfu_terms else torch.zeros((), dtype=torch.float64, device=dev)

    nubar_terms = []
    nubar_max_exc = 0.0
    for ch_nu, ch_nb, _, iso_asym in t1.nubar_pairs:
        if ch_nu in log_sig_by_ch and ch_nb in log_sig_by_ch:
            both_abs = bool(t1.ch_has_abs_rate.get(ch_nu, False) and t1.ch_has_abs_rate.get(ch_nb, False))
            m_nu, m_nb = unsup_by_ch.get(ch_nu), unsup_by_ch.get(ch_nb)
            m_pair = (m_nu | m_nb) if (m_nu is not None and m_nb is not None) else None
            ln, st = t1._nubar_loss(
                log_sig_by_ch[ch_nu],
                log_sig_by_ch[ch_nb],
                isospin_asym=iso_asym,
                has_abs=both_abs,
                e_mask=m_pair,
            )
            nubar_terms.append(ln)
            nubar_max_exc = max(nubar_max_exc, st["nubar_max_exc"])
    loss_nubar = torch.stack(nubar_terms).mean() if nubar_terms else torch.zeros((), dtype=torch.float64, device=dev)

    total = (
        float(t1.cfg.t1_curv_weight) * loss_curv
        + float(t1.cfg.t1_lfu_weight) * loss_lfu
        + float(t1.cfg.t1_nubar_weight) * loss_nubar
    )
    metrics = dict(
        t1_total=float(total.detach().item()),
        t1_curv=float(loss_curv.detach().item()),
        t1_lfu=float(loss_lfu.detach().item()),
        t1_nubar=float(loss_nubar.detach().item()),
        t1_max_neg_slope=max_neg_slope,
        t1_max_abs_d2=max_abs_d2,
        t1_lfu_max_exc=lfu_max_exc,
        t1_nubar_max_exc=nubar_max_exc,
    )
    if return_by_region:
        with torch.no_grad():
            for rname, rsl in probes["slices"].items():
                if rsl.stop <= rsl.start:
                    continue
                r_curv = [
                    t1._curvature_loss(log_sig_by_ch[ch][rsl])[0].item()
                    for ch in eval_ch
                    if bool(t1.ch_has_abs_rate.get(ch, False))
                ]
                r_lfu = [
                    t1._lfu_loss(
                        log_sig_by_ch[ch_mu][rsl],
                        log_sig_by_ch[ch_e][rsl],
                        has_abs=bool(t1.ch_has_abs_rate.get(ch_mu, False) and t1.ch_has_abs_rate.get(ch_e, False)),
                    )[0].item()
                    for ch_mu, ch_e, _ in t1.lfu_pairs
                    if ch_mu in log_sig_by_ch and ch_e in log_sig_by_ch
                ]
                r_nb = [
                    t1._nubar_loss(
                        log_sig_by_ch[ch_nu][rsl],
                        log_sig_by_ch[ch_nb][rsl],
                        isospin_asym=iso_asym,
                        has_abs=bool(t1.ch_has_abs_rate.get(ch_nu, False) and t1.ch_has_abs_rate.get(ch_nb, False)),
                    )[0].item()
                    for ch_nu, ch_nb, _, iso_asym in t1.nubar_pairs
                    if ch_nu in log_sig_by_ch and ch_nb in log_sig_by_ch
                ]
                metrics[f"t1_curv_{rname}"] = float(np.mean(r_curv)) if r_curv else 0.0
                metrics[f"t1_lfu_{rname}"] = float(np.mean(r_lfu)) if r_lfu else 0.0
                metrics[f"t1_nubar_{rname}"] = float(np.mean(r_nb)) if r_nb else 0.0
    return total, metrics


def test_vectorized_bspline_matches_numpy_reference():
    """Verify vectorized Cox-de Boor torch evaluation matches numpy reference to ~1e-13 including endpoints."""
    u_np = np.concatenate([[0.0], np.linspace(0.0, 1.0, 41), [1.0 - 1e-16, 1.0]])
    u_t = torch.from_numpy(u_np)
    for k_tot in (1, 2, 4, 5, 8, 16):
        deg = min(3, k_tot - 1) if k_tot > 1 else 0
        if k_tot == 1:
            rh = RateHeadM2(8, rate_knots=1, e_lo=0.11, e_hi=50.0)
            bp = rh.eval_b_perp(torch.tensor([0.2, 1.0, 40.0], dtype=torch.float64))
            assert bp.shape == (3, 0)
            continue
        ref_np, knots = _eval_clamped_bspline_np(u_np, k_tot, deg)
        kt = torch.as_tensor(knots, dtype=torch.float64)
        got = _eval_clamped_bspline_torch(u_t, tuple(float(x) for x in knots.tolist()), k_tot, deg, knots_t=kt)
        assert torch.allclose(got, torch.from_numpy(ref_np), atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("rate_mode,rate_knots", [("direct_log_sigma_over_e", 16), ("s_head_residual", 8)])
def test_all_worlds_loss_exact_equivalence_and_ddp_sharding(monkeypatch, rate_mode: str, rate_knots: int):
    """Exact loss & gradient equivalence (float64 atol=1e-11 + float32 atol=1e-5) across reference, 1-rank, DDP (W=2,3,8), and empty shards."""
    ucat, _ = install_cpu_m2_env(monkeypatch)
    ucat = _extend_ucat_with_c12_o16(ucat)
    chans, reg = _make_mixed_kind_registry()
    zmap = _TestZMap(n_worlds=len(reg["worlds"]), zdim=16, ndial=4, seed=314)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=chans,
        device="cpu",
        seed=27,
        small=True,
        rate_head=True,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
    )
    with torch.no_grad():
        torch.manual_seed(123)
        for p in c.rate_head.parameters():
            nn.init.normal_(p, 0.0, 0.25)
        nn.init.normal_(c.s_head.weight, 0.0, 0.2)

    rm = ChannelRateManager(reg, device="cpu", world_balance="equal", e_lo=0.11, e_hi=50.0)
    # 13 calibrated worlds (4 normalized/excluded worlds MUST be excluded from rm.specs!)
    assert len(rm.specs) == 13
    for wi_ex in range(13, len(reg["worlds"])):
        assert wi_ex not in rm.specs

    lpc_map = {
        wi: torch.full_like(sp["e_grid"], -0.32 - 0.03 * (wi % 4))
        for wi, sp in rm.specs.items()
        if sp.get("is_cc", False)
    }

    # Verify float32 production parity first (accounts for float32 SGEMM batching ULP)
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    ref_l32, _, _ = _reference_all_worlds_loss(rm, c, lpc_map=lpc_map, step=500, pcc_warmup=300)
    ref_l32.backward()
    g_ref32 = _collect_grads([c, zmap])

    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    opt_l32, _ = rm.all_worlds_loss(c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=True, rank=0, world_size=1)
    opt_l32.backward()
    g_opt32 = _collect_grads([c, zmap])
    assert abs(float(opt_l32.item()) - float(ref_l32.item())) < 1e-5
    for k_g in g_ref32:
        assert torch.allclose(g_opt32[k_g], g_ref32[k_g], atol=1e-5, rtol=1e-4), f"f32 grad mismatch on {k_g}"

    # Switch to float64 to verify EXACT mathematical identity (atol=1e-11, well tighter than 1e-6!)
    c.double()
    zmap.double()

    # 1) Reference per-channel _eval_world_subset
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    ref_loss, ref_sum, ref_n = _reference_all_worlds_loss(rm, c, lpc_map=lpc_map, step=500, pcc_warmup=300)
    ref_loss.backward()
    ref_grads = _collect_grads([c, zmap])
    assert ref_n == 13 and float(ref_loss.item()) > 0.0

    # 2) Optimized 1-rank all_worlds_loss (want_stats=True and want_stats=False)
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    opt_loss, opt_st = rm.all_worlds_loss(c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=True, rank=0, world_size=1)
    opt_loss.backward()
    opt_grads = _collect_grads([c, zmap])

    assert abs(float(opt_loss.item()) - float(ref_loss.item())) < 1e-11
    assert abs(opt_st["loss_sum"] - ref_sum) < 1e-11
    assert opt_st["n_worlds"] == 13 and opt_st["n_local_worlds"] == 13
    assert abs(opt_st["mean_loss"] - ref_sum / 13.0) < 1e-11
    for k_g in ref_grads:
        assert torch.allclose(opt_grads[k_g], ref_grads[k_g], atol=1e-11, rtol=1e-10), f"1-rank grad mismatch on {k_g}"

    # Verify want_stats=False matches loss/grads identically
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    ns_loss, ns_st = rm.all_worlds_loss(c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=False, rank=0, world_size=1)
    ns_loss.backward()
    ns_grads = _collect_grads([c, zmap])
    assert abs(float(ns_loss.item()) - float(opt_loss.item())) < 1e-12
    assert ns_st["loss_sum"] == 0.0 and math.isnan(ns_st["mean_loss"]) and ns_st["n_worlds"] == 13
    for k_g in opt_grads:
        assert torch.allclose(ns_grads[k_g], opt_grads[k_g], atol=1e-12)

    # 3) Simulated multi-rank DDP sharding for W in (2, 3, 8) (13 is prime -> ALWAYS uneven shards!)
    for ws in (2, 3, 8):
        loss_acc = 0.0
        sum_acc = 0.0
        local_cnt_acc = 0
        grad_acc = {k: torch.zeros_like(v) for k, v in opt_grads.items()}
        for rk in range(ws):
            c.zero_grad(set_to_none=True)
            zmap.zero_grad(set_to_none=True)
            l_r, st_r = rm.all_worlds_loss(
                c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=True, rank=rk, world_size=ws, ddp=False
            )
            assert st_r["n_worlds"] == 13
            local_cnt_acc += st_r["n_local_worlds"]
            sum_acc += st_r["loss_sum"]
            loss_acc += float(l_r.item())
            if st_r["n_local_worlds"] > 0:
                l_r.backward()
                g_r = _collect_grads([c, zmap])
                for k_g in grad_acc:
                    grad_acc[k_g] += g_r[k_g]
        assert local_cnt_acc == 13
        assert abs(loss_acc / ws - float(opt_loss.item())) < 1e-11
        assert abs(sum_acc - opt_st["loss_sum"]) < 1e-11
        for k_g in opt_grads:
            assert torch.allclose(grad_acc[k_g] / ws, opt_grads[k_g], atol=1e-11, rtol=1e-10), (
                f"DDP W={ws} grad mismatch on {k_g}: max_diff={(grad_acc[k_g]/ws - opt_grads[k_g]).abs().max()}"
            )

    # 4) Empty rank shards (n_total = 3 < world_size = 8 -> ranks 3..7 receive 0 worlds!)
    small_reg = dict(reg, worlds=reg["worlds"][:3])
    rm_small = ChannelRateManager(small_reg, device="cpu", world_balance="equal", e_lo=0.11, e_hi=50.0)
    assert len(rm_small.specs) == 3
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    l_s1, st_s1 = rm_small.all_worlds_loss(c, lpc_map=lpc_map, step=500, pcc_warmup=300, rank=0, world_size=1)
    l_s1.backward()
    g_s1 = _collect_grads([c, zmap])

    ws_empty = 8
    loss_acc_e = 0.0
    grad_acc_e = {k: torch.zeros_like(v) for k, v in g_s1.items()}
    empty_ranks = 0
    for rk in range(ws_empty):
        c.zero_grad(set_to_none=True)
        zmap.zero_grad(set_to_none=True)
        l_r, st_r = rm_small.all_worlds_loss(
            c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=True, rank=rk, world_size=ws_empty
        )
        assert st_r["n_worlds"] == 3
        loss_acc_e += float(l_r.item())
        if st_r["n_local_worlds"] == 0:
            empty_ranks += 1
            assert not l_r.requires_grad and float(l_r.item()) == 0.0
            assert st_r["loss_sum"] == 0.0 and math.isnan(st_r["mean_loss"])
        else:
            # Verify trainer.py exact scaling: ((1/W) * l_r).backward() summed across ranks == g_s1!
            (l_r / float(ws_empty)).backward()
            g_r = _collect_grads([c, zmap])
            for k_g in grad_acc_e:
                grad_acc_e[k_g] += g_r[k_g]
    assert empty_ranks == 5
    assert abs(loss_acc_e / ws_empty - float(l_s1.item())) < 1e-11
    for k_g in g_s1:
        assert torch.allclose(grad_acc_e[k_g], g_s1[k_g], atol=1e-11, rtol=1e-10), f"Empty-shard grad mismatch on {k_g}"

    # 5) Verify ddp=True stats all_reduce path handles empty shards without hanging and reports global mean
    reduced_calls: list[torch.Tensor] = []

    def _fake_all_reduce(t: torch.Tensor, op=None):
        reduced_calls.append(t.clone())
        # Simulate summing [loss_sum, n_local] across all 8 ranks -> [st_s1["loss_sum"], 3.0]
        t[0] = st_s1["loss_sum"]
        t[1] = 3.0

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)
    _, st_ddp_empty = rm_small.all_worlds_loss(
        c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=True, rank=7, world_size=8, ddp=True
    )
    assert len(reduced_calls) == 1
    assert st_ddp_empty["n_local_worlds"] == 0 and st_ddp_empty["n_worlds"] == 3
    assert abs(st_ddp_empty["loss_sum"] - st_s1["loss_sum"]) < 1e-12
    assert abs(st_ddp_empty["mean_loss"] - st_s1["mean_loss"]) < 1e-12

    # When want_stats=False, ddp=True MUST NOT invoke dist.all_reduce!
    reduced_calls.clear()
    _, st_ddp_nostat = rm_small.all_worlds_loss(
        c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=False, rank=0, world_size=8, ddp=True
    )
    assert len(reduced_calls) == 0 and st_ddp_nostat["n_worlds"] == 3


def test_all_worlds_loss_stub_fallback_and_zero_leak_normalized(monkeypatch):
    """Verify non-native stub models get exact DDP sharding and normalized-only worlds NEVER leak into rate_head."""
    chans, reg = _make_mixed_kind_registry(["nu14_Ar40", "nu14_C12", "nu12_Ar40"])

    class _StubMultiC(nn.Module):
        def __init__(self, rate_mode: str):
            super().__init__()
            self.s_head = nn.Linear(16, 8)
            self.rate_head = RateHeadM2(16, rate_knots=8, e_lo=0.11, e_hi=50.0, rate_mode=rate_mode)
            self.reactions = {ch: object() for ch in chans}
            self.h1_tbl = nn.Parameter(torch.randn(len(reg["worlds"]), 16))
            self.ch_bias = nn.Parameter(torch.randn(len(chans), 16))

        def prefix_h1(self, ch, u):
            return self.h1_tbl[u] + self.ch_bias[chans.index(ch)][None, :]

        def _log_sigma_from_h1(self, ch, h1_in, e_gev_t, *, detach_s_head=False, b_perp=None, precomputed_head=None):
            e_d = e_gev_t.double().clamp_min(1e-12)
            if self.rate_head.rate_mode == "direct_log_sigma_over_e":
                ls = torch.log(e_d) + self.rate_head.delta_log_sigma(
                    h1_in, e_d, b_perp=b_perp, precomputed_head=precomputed_head
                )
                return ls, torch.exp(ls)
            h1_s = h1_in.detach() if detach_s_head else h1_in
            with torch.no_grad() if detach_s_head else torch.enable_grad():
                base = self.s_head(h1_s).double().mean(dim=-1, keepdim=True).expand(h1_in.shape[0], e_d.shape[-1])
            ls = base + self.rate_head.delta_log_sigma(h1_in, e_d, b_perp=b_perp, precomputed_head=precomputed_head)
            return ls, torch.exp(ls)

    torch.manual_seed(55)
    c_stub = _StubMultiC("direct_log_sigma_over_e")
    with torch.no_grad():
        for p in c_stub.rate_head.parameters():
            nn.init.normal_(p, 0.0, 0.25)

    rm = ChannelRateManager(reg, device="cpu", world_balance="equal", e_lo=0.11, e_hi=50.0)
    lpc_map = {wi: torch.full_like(sp["e_grid"], -0.3) for wi, sp in rm.specs.items() if sp.get("is_cc", False)}

    c_stub.zero_grad(set_to_none=True)
    l1, st1 = rm.all_worlds_loss(c_stub, lpc_map=lpc_map, step=500, pcc_warmup=300, rank=0, world_size=1)
    l1.backward()
    g1 = _collect_grads([c_stub])

    # Normalized/excluded worlds (indices 13..16) MUST have exact 0.0 gradient on h1_tbl AND s_head!
    assert float(c_stub.h1_tbl.grad[13:].abs().max().item()) == 0.0
    assert c_stub.s_head.weight.grad is None

    # Stub fallback DDP sharding W=3 matches 1-rank to atol=1e-6!
    grad_acc = {k: torch.zeros_like(v) for k, v in g1.items()}
    loss_acc = 0.0
    for rk in range(3):
        c_stub.zero_grad(set_to_none=True)
        lr, _ = rm.all_worlds_loss(c_stub, lpc_map=lpc_map, step=500, pcc_warmup=300, rank=rk, world_size=3)
        loss_acc += float(lr.item())
        lr.backward()
        gr = _collect_grads([c_stub])
        for k in grad_acc:
            grad_acc[k] += gr[k]
    assert abs(loss_acc / 3.0 - float(l1.item())) < 1e-6
    for k in g1:
        assert torch.allclose(grad_acc[k] / 3.0, g1[k], atol=1e-6, rtol=1e-5)

    # Purely normalized-only registry -> exact 0.0 loss, n_worlds=0, no autograd graph into rate_head!
    norm_reg = dict(reg, worlds=reg["worlds"][13:])
    rm_norm = ChannelRateManager(norm_reg, device="cpu", world_balance="equal", e_lo=0.11, e_hi=50.0)
    assert len(rm_norm.specs) == 0
    l0, st0 = rm_norm.all_worlds_loss(c_stub, lpc_map={}, step=500, pcc_warmup=300, rank=0, world_size=8)
    assert float(l0.item()) == 0.0 and not l0.requires_grad and st0["n_worlds"] == 0 and st0["n_local_worlds"] == 0


@pytest.mark.parametrize("rate_mode,rate_knots", [("direct_log_sigma_over_e", 16), ("s_head_residual", 8)])
@pytest.mark.parametrize("t1_vertex_mode", ["all", "unsupervised_only"])
@pytest.mark.parametrize("t1_detach_z", [True, False])
def test_t1_batched_cached_exact_equivalence(
    monkeypatch, rate_mode: str, rate_knots: int, t1_vertex_mode: str, t1_detach_z: bool
):
    """Exact numerical, telemetry, and gradient equivalence (atol=1e-6) between per-channel reference T1 and batched/cached T1."""
    ucat, _ = install_cpu_m2_env(monkeypatch)
    ucat = _extend_ucat_with_c12_o16(ucat)
    chans, reg = _make_mixed_kind_registry()
    # Add a low-E-only vertex so unsupervised_only exercises partial energy masking across channels!
    reg["worlds"][2]["s_term"]["grid"]["E"] = [0.4, 0.9, 2.0, 4.9]
    reg["worlds"][2]["s_term"]["grid"]["Delta"] = [0.4, 0.7, 1.5, 2.5]
    reg["worlds"][2]["s_term"]["grid"]["log_sigma_grid_1e38"] = [math.log(10.0), math.log(22.0), math.log(50.0), math.log(115.0)]
    reg["worlds"][2]["s_term"]["grid"]["support"] = [0.4, 4.9]

    zmap = _TestZMap(n_worlds=len(reg["worlds"]), zdim=16, ndial=4, seed=404)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=chans,
        device="cpu",
        seed=33,
        small=True,
        rate_head=True,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
    )
    with torch.no_grad():
        torch.manual_seed(777)
        for p in c.rate_head.parameters():
            nn.init.normal_(p, 0.0, 0.45)
        nn.init.normal_(c.s_head.weight, 0.0, 0.30)

    cfg = TheoryRegularizerConfig(
        mode="t1",
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
        t1_vertex_mode=t1_vertex_mode,
        t1_detach_z=t1_detach_z,
        t1_n_z_interior=4,
        t1_n_z_extrap=3,
    )
    t1 = RateHeadTheoryRegularizer(cfg, reg, chans, c_model=c, device="cpu")
    assert len(t1.lfu_pairs) > 0 and len(t1.nubar_pairs) > 0

    # First check standard float32 production parity (within float32 SGEMM batching ULP)
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    rl32, _ = _reference_t1_compute_loss(t1, c, zmap, step=17, return_by_region=False)
    rl32.backward()
    gr32 = _collect_grads([c, zmap])
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    ol32, _ = t1.compute_loss(c, zmap, step=17, return_by_region=False, want_stats=True)
    ol32.backward()
    go32 = _collect_grads([c, zmap])
    assert abs(float(ol32.item()) - float(rl32.item())) < 2e-4
    for kg in gr32:
        g_scale = max(float(gr32[kg].abs().max().item()), 1.0)
        assert torch.allclose(go32[kg], gr32[kg], atol=5e-4 * g_scale, rtol=1e-3), f"T1 f32 grad mismatch on {kg}"

    # Switch to float64 to verify EXACT mathematical identity (atol=1e-10 << 1e-6!)
    c.double()
    zmap.double()

    # 1) Reference per-channel T1
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    ref_loss, ref_m = _reference_t1_compute_loss(t1, c, zmap, step=17, return_by_region=True)
    ref_loss.backward()
    ref_grads = _collect_grads([c, zmap])
    assert float(ref_loss.item()) > 0.0

    # 2) New batched/cached T1 (want_stats=True, return_by_region=True)
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    opt_loss, opt_m = t1.compute_loss(c, zmap, step=17, return_by_region=True, want_stats=True)
    opt_loss.backward()
    opt_grads = _collect_grads([c, zmap])

    assert abs(float(opt_loss.item()) - float(ref_loss.item())) < 1e-11
    assert set(opt_m.keys()) == set(ref_m.keys())
    for mk in ref_m:
        assert abs(opt_m[mk] - ref_m[mk]) < 1e-11, f"Metric mismatch on {mk}: opt={opt_m[mk]} vs ref={ref_m[mk]}"
    for kg in ref_grads:
        assert torch.allclose(opt_grads[kg], ref_grads[kg], atol=1e-10, rtol=1e-10), (
            f"T1 grad mismatch on {kg}: max_diff={(opt_grads[kg] - ref_grads[kg]).abs().max()}"
        )
    if t1_detach_z:
        assert all(float(p.grad.abs().max().item()) == 0.0 for p in zmap.parameters() if p.grad is not None)

    # 3) Verify B_perp cache is hit (0 calls to rate_head.eval_b_perp on subsequent compute_loss!)
    #    AND want_stats=False returns empty {} metrics with exact same loss and gradients!
    orig_eval_bp = c.rate_head.eval_b_perp
    bp_calls = [0]

    def _spy_eval_bp(*args, **kwargs):
        bp_calls[0] += 1
        return orig_eval_bp(*args, **kwargs)

    monkeypatch.setattr(c.rate_head, "eval_b_perp", _spy_eval_bp)
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    ns_loss, ns_m = t1.compute_loss(c, zmap, step=17, return_by_region=False, want_stats=False)
    ns_loss.backward()
    ns_grads = _collect_grads([c, zmap])
    assert bp_calls[0] == 0, f"Expected 0 eval_b_perp calls after cache warmup, got {bp_calls[0]}"
    assert ns_m == {}
    assert abs(float(ns_loss.item()) - float(opt_loss.item())) < 1e-12
    for kg in opt_grads:
        assert torch.allclose(ns_grads[kg], opt_grads[kg], atol=1e-12)


def test_t1_mixed_abs_and_normalized_channels_zero_leak(monkeypatch):
    """When only a subset of channels have has_abs_rate=True, normalized channels MUST NOT leak grad into rate_head."""
    ucat, _ = install_cpu_m2_env(monkeypatch)
    ucat = _extend_ucat_with_c12_o16(ucat)
    chans = ["nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu12_C12"]
    worlds = []
    # Only Ar40 channels have has_abs_rate=True; C12 channels are normalized-only!
    for wi, ch in enumerate(chans):
        proj, tgt = CHANNELS[ch]
        is_ar = ch.endswith("Ar40")
        w = dict(
            tag=f"{ch}_w{wi}",
            channel=ch,
            projectile=proj,
            target=tgt,
            name="GENIE",
            release="3.4.0",
            tune=f"T{wi % 2}",
            share=0.25,
            selection="incl",
            held_out=False,
            dial_world=False,
            s_term=dict(mode="stock", support=[0.2, 8.5]),
        )
        if is_ar:
            w["has_abs_rate"] = True
            w["rate_total_1e38"] = 800.0
        else:
            w["normalized_only"] = True
        worlds.append(w)
    reg = dict(e_lo=0.11, e_hi=9.0, zdim=16, ndial=4, channels={ch: dict(channel_weight=0.25) for ch in chans}, worlds=worlds)
    zmap = _TestZMap(n_worlds=len(worlds), zdim=16, ndial=4, seed=91)

    for rate_mode in ("direct_log_sigma_over_e", "s_head_residual"):
        c = make_multichan_composition(
            ucat,
            zmap,
            channels=chans,
            device="cpu",
            seed=19,
            small=True,
            rate_head=True,
            rate_knots=8,
            rate_mode=rate_mode,
            e_lo=0.11,
            e_hi=9.0,
        )
        with torch.no_grad():
            for p in c.rate_head.parameters():
                nn.init.normal_(p, 0.0, 0.35)
            nn.init.normal_(c.s_head.weight, 0.0, 0.25)
        cfg = TheoryRegularizerConfig(mode="t1", e_lo=0.11, e_hi=9.0, t1_n_z_interior=3, t1_n_z_extrap=2)
        t1 = RateHeadTheoryRegularizer(cfg, reg, chans, c_model=c, device="cpu")
        assert t1.ch_has_abs_rate == {"nu14_Ar40": True, "nu12_Ar40": True, "nu14_C12": False, "nu12_C12": False}

        # Mixed full-channel batched matches reference to machine precision in float64!
        c.double()
        zmap.double()
        c.zero_grad(set_to_none=True)
        l_ref, m_ref = _reference_t1_compute_loss(t1, c, zmap, step=5)
        l_ref.backward()
        g_ref = _collect_grads([c])

        c.zero_grad(set_to_none=True)
        l_opt, m_opt = t1.compute_loss(c, zmap, step=5)
        l_opt.backward()
        g_opt = _collect_grads([c])
        assert abs(float(l_opt.item()) - float(l_ref.item())) < 1e-11
        for kg in g_ref:
            assert torch.allclose(g_opt[kg], g_ref[kg], atol=1e-11, rtol=1e-10)

        # Subset containing ONLY normalized C12 channels -> exact 0.0 gradient on rate_head!
        c.zero_grad(set_to_none=True)
        l_c12, m_c12 = t1.compute_loss(c, zmap, step=5, channels_subset=["nu14_C12", "nu12_C12"])
        assert m_c12["t1_curv"] == 0.0
        if l_c12.requires_grad:
            l_c12.backward()
        rh_gn = sum(float(p.grad.abs().sum().item()) for p in c.rate_head.parameters() if p.grad is not None)
        assert rh_gn == 0.0


def test_t1_every_schedule_window_coverage_and_sync_free_cap_and_nan_revert(monkeypatch):
    """Verify theory_step_want_stats for t1_every >= 1, inactive-step zero dilution, sync-free cap, and NaN revert."""
    # 1) Every 50-step logging window gets >= 1 T1 stats capture for any t1_every (including non-divisors like 3, 4, 8)
    for t1_every in (1, 3, 4, 8, 60):
        for w_start in (1, 51, 101, 151):
            w_end = w_start + 49
            t1_steps = [s for s in range(w_start, w_end + 1) if s % t1_every == 0]
            if not t1_steps:
                continue
            captured = [
                s
                for s in t1_steps
                if theory_step_want_stats(
                    s,
                    t1_every=t1_every,
                    log_every=50,
                    goal_step=200,
                    is_log_step=(s == 1 or s % 50 == 0 or s == 200),
                    has_t1=True,
                )
            ]
            assert len(captured) >= 1, f"Window [{w_start},{w_end}] missed T1 stats for t1_every={t1_every}"
            if t1_every == 1 and w_start >= 101:
                assert captured == [w_end], f"Expected only 1 sync per 50-step window for t1_every=1, got {captured}"

    # Inactive non-T1 step MUST return False
    assert not theory_step_want_stats(10, t1_every=4, log_every=50, goal_step=200, is_log_step=False, has_t1=True)

    # 2) M2TheoryRegularizerManager.step_backward with t1_every=4: inactive step returns {} (no 'total': 0.0 dilution!),
    #    active step with want_stats=False still enforces grad cap AND safely reverts NaN theory gradients!
    ucat, _ = install_cpu_m2_env(monkeypatch)
    chans = ["nu14_Ar40", "nu12_Ar40"]
    worlds = [
        dict(
            tag=f"{ch}_w{i}",
            channel=ch,
            projectile=CHANNELS[ch][0],
            target=CHANNELS[ch][1],
            name="GENIE",
            release="3.4.0",
            tune=f"T{i}",
            share=0.25,
            selection="incl",
            has_abs_rate=True,
            rate_total_1e38=800.0,
            s_term=dict(mode="stock", support=[0.2, 8.5]),
        )
        for i in range(2)
        for ch in chans
    ]
    reg = dict(e_lo=0.11, e_hi=9.0, zdim=16, ndial=4, channels={ch: dict(channel_weight=0.5) for ch in chans}, worlds=worlds)
    zmap = _TestZMap(n_worlds=len(worlds), zdim=16, ndial=4, seed=77)
    c = make_multichan_composition(
        ucat, zmap, channels=chans, device="cpu", seed=11, small=True, rate_head=True, rate_knots=8, rate_mode="direct_log_sigma_over_e", e_lo=0.11, e_hi=9.0
    )
    with torch.no_grad():
        for p in c.rate_head.parameters():
            nn.init.normal_(p, 0.0, 2.5)  # large weights -> strong T1 grad that triggers cap!

    class _DummyFlat:
        def __init__(self, params):
            total = sum(p.numel() for p in params)
            self.flat = torch.zeros(total, dtype=torch.float32)
            o = 0
            for p in params:
                p.grad = self.flat[o : o + p.numel()].view_as(p)
                o += p.numel()
            self.k_only_end = total
            self._async_work = None
            self._async_mode = None

    k_dummy = nn.Linear(4, 4)
    net = nn.ModuleDict({"composition": c, "kinematics": k_dummy, "context": nn.Identity(), "zmap": zmap})
    c_params = [p for p in c.parameters() if id(p) not in {id(z) for z in zmap.parameters()}]
    k_flat = _DummyFlat(list(k_dummy.parameters()) + list(zmap.parameters()))
    k_flat.k_only_end = sum(p.numel() for p in k_dummy.parameters())
    c_flat = _DummyFlat(c_params)

    cfg = TheoryRegularizerConfig(mode="t1", t1_every=4, t1_weight=20.0, t1_detach_z=True, t2_max_grad_ratio=0.10, e_lo=0.11, e_hi=9.0)
    mgr = M2TheoryRegularizerManager(cfg, reg, chans, c_model=c, device="cpu")

    # Inactive step 2 -> returns {} cleanly without touching c_flat!
    c_flat.flat.fill_(1.0)
    c_pre = c_flat.flat.clone()
    m_inact = mgr.step_backward(2, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), k_flat=k_flat, c_flat=c_flat, want_stats=False)
    assert m_inact == {}
    assert torch.equal(c_flat.flat, c_pre)

    # Active step 4 with want_stats=False -> returns {}, STILL enforces exact <= 0.10 * ||g_nll|| cap!
    c_flat.flat.fill_(1.0)
    pre_norm = float(torch.linalg.vector_norm(c_flat.flat).item())
    m_nostat = mgr.step_backward(4, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), k_flat=k_flat, c_flat=c_flat, want_stats=False)
    assert m_nostat == {}
    delta_norm = float(torch.linalg.vector_norm(c_flat.flat - 1.0).item())
    assert 0.0 < delta_norm <= 0.1001 * pre_norm

    # Active step 4 with want_stats=True -> exact same capped c_flat AND populated t1_* + total + grad_ratio_c!
    c_flat_ref = c_flat.flat.clone()
    c_flat.flat.fill_(1.0)
    m_stat = mgr.step_backward(4, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), k_flat=k_flat, c_flat=c_flat, want_stats=True)
    assert torch.allclose(c_flat.flat, c_flat_ref, atol=1e-6)
    assert "t1_total" in m_stat and "total" in m_stat and "grad_ratio_c" in m_stat
    assert m_stat["grad_ratio_c"] <= 0.1001

    # Sync-free NaN revert: if T1 backward injects NaN into c_flat while want_stats=False, c_flat reverts to pre_c!
    def _nan_t1(*args, **kwargs):
        p0 = next(c.rate_head.parameters())
        return (p0.sum() * float("nan")).double(), {}

    monkeypatch.setattr(mgr.t1, "compute_loss", _nan_t1)
    c_flat.flat.fill_(2.5)
    c_before_nan = c_flat.flat.clone()
    mgr.step_backward(8, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), k_flat=k_flat, c_flat=c_flat, want_stats=False)
    assert torch.equal(c_flat.flat, c_before_nan)


@pytest.mark.parametrize("rate_mode", ["direct_log_sigma_over_e", "s_head_residual"])
def test_zero_host_syncs_on_non_log_steps(monkeypatch, rate_mode: str):
    """Machine-verify ZERO tensor->host syncs (.item / .tolist / bool(tensor)) in steady-state hot paths when want_stats=False."""
    from torch.overrides import TorchFunctionMode

    class _SyncTrap(TorchFunctionMode):
        def __init__(self):
            self.hits: list[str] = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            name = getattr(func, "__name__", "")
            if name in ("item", "tolist", "__bool__"):
                self.hits.append(name)
            return func(*args, **(kwargs or {}))

    ucat, _ = install_cpu_m2_env(monkeypatch)
    ucat = _extend_ucat_with_c12_o16(ucat)
    chans, reg = _make_mixed_kind_registry()
    zmap = _TestZMap(n_worlds=len(reg["worlds"]), zdim=16, ndial=4, seed=505)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=chans,
        device="cpu",
        seed=41,
        small=True,
        rate_head=True,
        rate_knots=16 if rate_mode == "direct_log_sigma_over_e" else 8,
        rate_mode=rate_mode,
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
    )
    with torch.no_grad():
        for p in c.rate_head.parameters():
            nn.init.normal_(p, 0.0, 0.35)
        nn.init.normal_(c.s_head.weight, 0.0, 0.20)

    rm = ChannelRateManager(reg, device="cpu", world_balance="equal", e_lo=0.11, e_hi=50.0)
    lpc_map = {wi: torch.full_like(sp["e_grid"], -0.3) for wi, sp in rm.specs.items() if sp.get("is_cc", False)}
    cfg = TheoryRegularizerConfig(
        mode="t1",
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
        t1_every=1,
        t1_vertex_mode="unsupervised_only",
        t1_detach_z=True,
        t2_max_grad_ratio=0.20,
    )
    mgr = M2TheoryRegularizerManager(cfg, reg, chans, c_model=c, device="cpu")
    assert mgr.t1 is not None

    class _DummyFlat:
        def __init__(self, params):
            total = sum(p.numel() for p in params)
            self.flat = torch.ones(total, dtype=torch.float32)
            o = 0
            for p in params:
                p.grad = self.flat[o : o + p.numel()].view_as(p)
                o += p.numel()
            self.k_only_end = total
            self._async_work = None
            self._async_mode = None

    k_dummy = nn.Linear(4, 4)
    net = nn.ModuleDict({"composition": c, "kinematics": k_dummy, "context": nn.Identity(), "zmap": zmap})
    c_params = [p for p in c.parameters() if id(p) not in {id(z) for z in zmap.parameters()}]
    k_flat = _DummyFlat(list(k_dummy.parameters()) + list(zmap.parameters()))
    k_flat.k_only_end = sum(p.numel() for p in k_dummy.parameters())
    c_flat = _DummyFlat(c_params)

    # Warmup 1 step so static B_perp & shard plans are cached
    l0, _ = rm.all_worlds_loss(c, lpc_map=lpc_map, step=500, pcc_warmup=300, want_stats=False, rank=0, world_size=8)
    l0.backward()
    mgr.step_backward(2, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), k_flat=k_flat, c_flat=c_flat, want_stats=False)

    # Steady-state step: ZERO .item() / .tolist() / bool(tensor) syncs allowed!
    c_flat.flat.fill_(1.0)
    with _SyncTrap() as trap_aw:
        l_aw, _ = rm.all_worlds_loss(c, lpc_map=lpc_map, step=501, pcc_warmup=300, want_stats=False, rank=0, world_size=8)
        l_aw.backward()
    assert trap_aw.hits == [], f"Unexpected host syncs in all_worlds_loss(want_stats=False): {trap_aw.hits}"

    c_flat.flat.fill_(1.0)
    with _SyncTrap() as trap_t1:
        l_t1, m_t1 = mgr.t1.compute_loss(c, zmap, step=501, want_stats=False)
        l_t1.backward()
    assert m_t1 == {}
    assert trap_t1.hits == [], f"Unexpected host syncs in T1.compute_loss(want_stats=False): {trap_t1.hits}"

    c_flat.flat.fill_(1.0)
    with _SyncTrap() as trap_mgr:
        m_sb = mgr.step_backward(
            3, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), k_flat=k_flat, c_flat=c_flat, want_stats=False
        )
    assert m_sb == {}
    assert trap_mgr.hits == [], f"Unexpected host syncs in step_backward(want_stats=False): {trap_mgr.hits}"

