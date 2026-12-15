"""Exact-parity tests for ``nutmeg.adapt.theory``, hoisted continuous-energy ``RateHeadM2`` backprop, and ``nutmeg.theory`` delegation."""
from __future__ import annotations

import argparse
import ast
import math
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from nutmeg.adapt import _theory_ops as ops
from nutmeg.adapt.theory import (
    FluxSpec,
    Stage23RuntimeTheoryHook,
    add_theory_adaptation_cli_args,
    build_born_cell_geometry,
    compose_pool_event_weights,
    evaluate_azimuthal_n3_penalty,
    extract_multichan_kinematics,
    get_recipe,
    resolve_adaptation_theory_recipe,
)
from nutmeg.m2.composition import RateHeadM2
from nutmeg.m2.fast_inference import (
    ensure_geo_chunk_on_device,
    partition_sorted_k_buckets,
    sample_k_bucketed_multichan,
    take_geo_chunks_up_to_events,
)
from nutmeg.theory.born_basis import compose_born_weights, energy_floor, legendre_poly
from nutmeg.theory.multichan_priors import q_frame_azimuth
from nutmeg.theory.positivity_cone import (
    cba_to_helicity,
    cone_violation_zscores,
    exact_cone_envelope,
)


class _FakeCompModel(nn.Module):
    """Minimal differentiable composition stand-in with real ``RateHeadM2``."""

    def __init__(self, rate_mode: str = "s_head_residual", d_hid: int = 24, zdim: int = 8) -> None:
        super().__init__()
        self.d_hid = int(d_hid)
        self.zdim = int(zdim)
        self.z_proj = nn.Linear(zdim, d_hid)
        self.e_slope = nn.Linear(d_hid, 1)
        self.evt_proj = nn.Linear(zdim, 1)
        self.rate_head = RateHeadM2(
            d_hid,
            rate_knots=5,
            e_lo=0.11,
            e_hi=9.0,
            log_i_ref=0.0,
            rate_mode=rate_mode,
            device="cpu",
        )
        with torch.no_grad():
            if self.rate_head.rate_mode == "direct_log_sigma_over_e":
                nn.init.normal_(self.rate_head.fc1.weight, std=0.1)
                nn.init.normal_(self.rate_head.fc2.weight, std=0.1)
                nn.init.normal_(self.rate_head.out_proj.weight, std=0.15)
                nn.init.uniform_(self.rate_head.out_proj.bias, -0.05, 0.05)
            else:
                nn.init.normal_(self.rate_head.net[0].weight, std=0.1)
                nn.init.normal_(self.rate_head.net[2].weight, std=0.15)
                nn.init.uniform_(self.rate_head.net[2].bias, -0.05, 0.05)
        self.reactions = {"nu14_Ar40": object(), "nu12_Ar40": object(), "nu14_C12": object()}

    def prefix_h1(self, channel: str, z: torch.Tensor) -> torch.Tensor:
        z_b = z.view(1, self.zdim) if z.ndim == 1 else z
        shift = 0.07 if "C12" in channel else (-0.04 if "nu12" in channel else 0.0)
        return torch.tanh(self.z_proj(z_b.float()) + shift)

    def _log_sigma_from_h1(
        self, channel: str, h1: torch.Tensor, e_gev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ls_ref = torch.log(e_gev.double().clamp_min(1e-6)) + 0.1 * self.e_slope(h1).double()
        delta = self.rate_head.delta_log_sigma(h1, e_gev)
        return ls_ref + delta, delta

    def predict_log_sigma_tot(self, channel: str, e_gev: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = self.prefix_h1(channel, z)
        ls, _ = self._log_sigma_from_h1(channel, h1, e_gev)
        return ls, torch.exp(ls)

    def fast_score_channel(
        self,
        channel: str,
        rows_d: dict[str, torch.Tensor],
        *,
        node_worlds=None,
        want_mds_cache: bool = False,
        include_s_loss: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz = int(rows_d["W"].shape[0])
        z_f = rows_d["zp_free"].view(bsz, self.zdim)
        e_ev = rows_d["initial_p4"][:, 0, 0].double()
        s_term = (0.05 * torch.log(e_ev.clamp_min(1e-6))) if include_s_loss else torch.zeros_like(e_ev)
        cnll = self.evt_proj(z_f).squeeze(-1).double() + s_term
        return cnll, {"masked_truth": torch.zeros(bsz, dtype=torch.bool)}


class _FakeKModel(nn.Module):
    def __init__(self, zdim: int = 8) -> None:
        super().__init__()
        self.k_lin = nn.Linear(zdim, 1)

    def nll(self, enc: dict[str, torch.Tensor], geo: dict[str, torch.Tensor], aux: float = 0.0):
        nll = self.k_lin(enc["zp"]).squeeze(-1).double() + 0.02 * geo["scale"].double()
        return nll, {"nll59": nll}


class _FakeHook(Stage23RuntimeTheoryHook):
    def __init__(self) -> None:
        super().__init__(
            recipe="R10_full",
            lam_scale=0.5,
            channels=("nu14_Ar40", "nu12_Ar40"),
            flux_mode="broadband",
            n_data_dof=10,
        )


@pytest.mark.parametrize("rate_mode", ["s_head_residual", "direct_log_sigma_over_e"])
def test_5pass_rate_head_jacobian_matches_per_bin_autograd(rate_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(17)
    from nutmeg.m2 import kinematics as mc_kin

    def _pack_fake(ctx_val, rows_d, zmap):
        return {"zp": rows_d["zp_free"].view(-1, int(zmap.zdim))}

    monkeypatch.setattr(mc_kin, "set_lepton_chart", lambda *a, **kw: None)
    monkeypatch.setattr(mc_kin, "pack_k_encoded", _pack_fake)

    comp = _FakeCompModel(rate_mode=rate_mode, d_hid=20, zdim=6)
    k_mod = _FakeKModel(zdim=6)
    rt = SimpleNamespace(
        c=comp,
        k=k_mod,
        ucat={},
        context=lambda ch, tbl, phys: phys,
        zmap=SimpleNamespace(zdim=6),
        device=torch.device("cpu"),
        zdim=6,
        ndial=1,
    )
    hook = _FakeHook()

    z_cur = np.linspace(-0.3, 0.4, 6, dtype=np.float64)
    z_g = torch.as_tensor(z_cur, dtype=torch.float32).clone().detach().requires_grad_(True)
    edges = np.linspace(0.15, 6.0, 118, dtype=np.float64)
    e_lo, e_hi = edges[:-1], edges[1:]

    r_info = hook._channel_flat_rate_info_torch(rt, "nu12_Ar40", z_g, e_lo_b=e_lo, e_hi_b=e_hi)
    assert r_info["h1"] is not None and r_info["e_mid_t"] is not None

    delta_b = r_info["delta_b"]
    n_b = int(delta_b.shape[0])
    ref = np.zeros((n_b, 6), dtype=np.float64)
    for bi in range(n_b):
        gb = torch.autograd.grad(delta_b[bi], z_g, retain_graph=True)[0]
        ref[bi] = gb.detach().cpu().double().numpy()

    rh = rt.c.rate_head
    di_g, th_g = rh(r_info["h1"])
    rh_raw = torch.cat([di_g.unsqueeze(-1), th_g], dim=-1).double()[0]
    d_rh_raw_dz = np.zeros((int(rh_raw.numel()), 6), dtype=np.float64)
    for j in range(int(rh_raw.numel())):
        gj = torch.autograd.grad(rh_raw[j], z_g, retain_graph=(j + 1 < int(rh_raw.numel())))[0]
        d_rh_raw_dz[j] = gj.detach().cpu().double().numpy()
    b_perp_np = rh.eval_b_perp(r_info["e_mid_t"]).detach().cpu().double().numpy()
    b_full_rh = np.concatenate([np.ones((n_b, 1), dtype=np.float64), b_perp_np], axis=1)
    fast = b_full_rh @ d_rh_raw_dz
    assert np.max(np.abs(fast - ref)) < 1e-6

    e_events = np.linspace(0.25, 5.75, 16, dtype=np.float64)
    init_p4 = torch.zeros((16, 2, 4), dtype=torch.float64)
    init_p4[:, 0, 0] = torch.as_tensor(e_events, dtype=torch.float64)
    r_sub = {"W": torch.full((16,), 2.0, dtype=torch.float64), "initial_p4": init_p4}
    geo = {"row_ok": torch.ones(16, dtype=torch.bool), "scale": torch.arange(16, dtype=torch.float64)}
    hook._round_state = {
        "nu12_Ar40": {
            "source": "broadband",
            "mode": "generic_rate_head",
            "geo": [(r_sub, {}, geo)],
            "e_lo_b": e_lo,
            "e_hi_b": e_hi,
            "ok0": np.ones(16, dtype=bool),
        }
    }
    ev_out = hook._eval_all_channels(rt, z_cur, want_scores=True, d_xi=6)
    sc_fast = ev_out["scores_by_ch"]["nu12_Ar40"]

    z_ref = torch.as_tensor(z_cur, dtype=torch.float32).clone().detach().requires_grad_(True)
    r_ref = hook._channel_flat_rate_info_torch(rt, "nu12_Ar40", z_ref, e_lo_b=e_lo, e_hi_b=e_hi)
    g_ls_ref = torch.autograd.grad(r_ref["log_sigma_flat"], z_ref)[0].detach().cpu().double().numpy()

    z_ev_r = torch.as_tensor(z_cur, dtype=torch.float32).view(1, 1, 6).expand(16, 1, 6).clone().detach().requires_grad_(True)
    rows_r = dict(r_sub, zp_free=z_ev_r)
    _, k_out_r = k_mod.nll(_pack_fake({}, rows_r, rt.zmap), geo)
    is_direct = rate_mode == "direct_log_sigma_over_e"
    cnll_r, _ = comp.fast_score_channel("nu12_Ar40", rows_r, include_s_loss=(not is_direct))
    lp_raw_r = -(k_out_r["nll59"].double() + cnll_r.double())
    e_ev_r = rows_r["initial_p4"][:, 0, 0].double()
    if is_direct:
        lp_raw_r = lp_raw_r + torch.log(e_ev_r.clamp_min(1e-12))
    g_ev_ref = torch.autograd.grad(lp_raw_r.sum(), z_ev_r)[0].squeeze(1).detach().cpu().double().numpy()
    b_ix_np = np.clip(np.searchsorted(e_hi, e_events, side="left"), 0, n_b - 1)
    sc_ref = g_ev_ref + ref[b_ix_np] - g_ls_ref[None, :]
    assert np.max(np.abs(sc_fast - sc_ref)) < 2e-6


@pytest.mark.parametrize("rate_mode", ["s_head_residual", "direct_log_sigma_over_e"])
def test_hoisted_rate_head_backward_matches_per_chunk_autograd(rate_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(23)
    from nutmeg.m2 import kinematics as mc_kin

    def _pack_fake(ctx_val, rows_d, zmap):
        return {"zp": rows_d["zp_free"].view(-1, int(zmap.zdim))}

    monkeypatch.setattr(mc_kin, "set_lepton_chart", lambda *a, **kw: None)
    monkeypatch.setattr(mc_kin, "pack_k_encoded", _pack_fake)

    comp = _FakeCompModel(rate_mode=rate_mode, d_hid=20, zdim=6)
    k_mod = _FakeKModel(zdim=6)
    rt = SimpleNamespace(
        c=comp,
        k=k_mod,
        ucat={},
        context=lambda ch, tbl, phys: phys,
        zmap=SimpleNamespace(zdim=6),
        device=torch.device("cpu"),
        zdim=6,
        ndial=1,
    )

    rng = np.random.default_rng(7)
    chunks = []
    for m_len in (5, 7, 4):
        e_vec = rng.uniform(0.2, 5.5, size=m_len)
        init_p4 = torch.zeros((m_len, 2, 4), dtype=torch.float64)
        init_p4[:, 0, 0] = torch.as_tensor(e_vec, dtype=torch.float64)
        r_sub = {"W": torch.full((m_len,), 2.0, dtype=torch.float64), "initial_p4": init_p4}
        geo = {"row_ok": torch.ones(m_len, dtype=torch.bool), "scale": torch.arange(m_len, dtype=torch.float64)}
        chunks.append((r_sub, {}, geo))

    c_ev = rng.normal(size=16)
    # Also test exact zero-sum c_ev (matching Stage23TheoryAdapter's zero-sum event weights!)
    c_ev_zero_sum = c_ev - float(np.mean(c_ev))
    z_cur = rng.normal(scale=0.3, size=6)
    z_t = torch.as_tensor(z_cur, dtype=torch.float32)
    edges = np.linspace(0.15, 6.0, 21, dtype=np.float64)
    e_lo, e_hi = edges[:-1], edges[1:]

    for c_vec in (c_ev, c_ev_zero_sum):

        class _StubAdapter:
            def __init__(self, cv: np.ndarray) -> None:
                self.pools = {}
                self.al_state = {}
                self._cv = cv

            def evaluate_penalty_and_event_weights(self, logp_by_ch, ok_by_ch, sigma_tot_by_ch, want_grad: bool = True):
                return {
                    "penalty_total": 1.25,
                    "c_log_sigma_by_ch": {"nu12_Ar40": 0.4},
                    "c_events_neural_by_ch": {"nu12_Ar40": self._cv},
                    "neural_backprop_modules": {"composition", "kinematics"},
                    "diagnostics": {},
                }

        hook = _FakeHook()
        hook.adapter = _StubAdapter(c_vec)  # type: ignore[assignment]
        hook._round_state = {
            "nu12_Ar40": {
                "source": "broadband",
                "mode": "generic_rate_head",
                "geo": chunks,
                "e_lo_b": e_lo,
                "e_hi_b": e_hi,
                "ok0": np.ones(16, dtype=bool),
            }
        }

        # Note: Stage23RuntimeTheoryHook.backward_neural intentionally freezes rt.c.rate_head
        # while propagating rate_head's derivative w.r.t. h1 into composition prefix weights!
        rh_param_ids = {id(p) for p in comp.rate_head.parameters()}
        neural_params = [p for p in comp.parameters() if id(p) not in rh_param_ids] + list(k_mod.parameters())
        for p in comp.parameters():
            p.grad = None
        for p in k_mod.parameters():
            p.grad = None
        hook.backward_neural(rt, neural_params, z_cur)
        for p in comp.rate_head.parameters():
            assert p.grad is None
        fast_grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in neural_params]

        for p in comp.parameters():
            p.grad = None
        for p in k_mod.parameters():
            p.grad = None
        r_live = hook._channel_flat_rate_info_torch(rt, "nu12_Ar40", z_t, e_lo_b=e_lo, e_hi_b=e_hi)
        (0.4 * r_live["log_sigma_flat"]).backward()
        is_direct = rate_mode == "direct_log_sigma_over_e"
        off = 0
        for r_sub, phys, geo in chunks:
            bsz = int(r_sub["W"].shape[0])
            c_ck = torch.as_tensor(c_vec[off : off + bsz], dtype=torch.float64)
            off += bsz
            rows_d = dict(r_sub)
            rows_d["zp_free"] = z_t.view(1, 1, 6).expand(bsz, 1, 6)
            _, k_out = k_mod.nll(_pack_fake(phys, rows_d, rt.zmap), geo)
            cnll, _ = comp.fast_score_channel("nu12_Ar40", rows_d, include_s_loss=(not is_direct))
            lp = -(k_out["nll59"].double() + cnll.double())
            e_ev = rows_d["initial_p4"][:, 0, 0].double()
            if is_direct:
                lp = lp + torch.log(e_ev.clamp_min(1e-12))
            h1_l = comp.prefix_h1("nu12_Ar40", z_t[None, :])
            lp = lp + comp.rate_head.delta_log_sigma(h1_l, e_ev[None, :])[0].double()
            (c_ck * lp).sum().backward()
        ref_grads = [torch.zeros_like(p) if p.grad is None else p.grad.detach().clone() for p in neural_params]

        for fg, rg in zip(fast_grads, ref_grads):
            assert torch.max(torch.abs(fg - rg)).item() < 2e-6


def test_ensure_geo_chunk_on_device_isolation_and_zero_copy() -> None:
    w_cpu = torch.ones(4, dtype=torch.float64)
    r_sub = {"W": w_cpu, "slot_mask": torch.ones((4, 3), dtype=torch.bool)}
    phys = {"P": torch.zeros((4, 4), dtype=torch.float64)}
    geo = {"row_ok": torch.ones(4, dtype=torch.bool)}

    r_out, p_out, g_out = ensure_geo_chunk_on_device(r_sub, phys, geo, torch.device("cpu"))
    assert r_out["W"].data_ptr() == w_cpu.data_ptr()
    assert p_out is phys and g_out is geo

    r_out["zp_free"] = torch.zeros((4, 1, 16), requires_grad=True)
    assert "zp_free" not in r_sub

    r_meta, p_meta, g_meta = ensure_geo_chunk_on_device(r_sub, phys, geo, torch.device("meta"))
    assert r_meta["W"].device.type == "meta"
    assert p_meta["P"].device.type == "meta"
    assert g_meta["row_ok"].device.type == "meta"
    assert r_sub["W"].device.type == "cpu"


def test_take_geo_chunks_up_to_events_and_adaptive_slot_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks_512 = [({"W": torch.ones(512)}, {}, {}) for _ in range(12)]
    chunks_2048 = [({"W": torch.ones(2048)}, {}, {}) for _ in range(3)]
    sel_512 = take_geo_chunks_up_to_events(chunks_512, 4096)
    sel_2048 = take_geo_chunks_up_to_events(chunks_2048, 4096)
    assert sum(int(c[0]["W"].shape[0]) for c in sel_512) == 4096
    assert sum(int(c[0]["W"].shape[0]) for c in sel_2048) == 4096
    assert len(sel_512) == 8 and len(sel_2048) == 2

    n_tot = 25
    slot_counts = torch.tensor([2] * 10 + [15] * 15, dtype=torch.long)
    sm = torch.arange(20)[None, :] < slot_counts[:, None]
    rows_dict = {
        "W": torch.arange(n_tot, dtype=torch.float64),
        "slot_mask": sm,
        "classes": torch.ones((n_tot, 20), dtype=torch.long),
        "lep_slot": torch.zeros(n_tot, dtype=torch.long),
        "c63_perm": torch.arange(20, dtype=torch.long)[None, :].expand(n_tot, 20).clone(),
        "p_c63": torch.zeros((n_tot, 20, 4), dtype=torch.float64),
    }

    class _DummyGF:
        @staticmethod
        def geometry(pr, mb, rule, switch):
            return {"row_ok": torch.ones(len(pr["W"]), dtype=torch.bool), "mb": torch.full((len(pr["W"]),), mb)}

    rt_stub = SimpleNamespace(
        ucat={"proxy_class": torch.arange(32, dtype=torch.long), "chart": {}, "lepton": {}},
        k_trainer=SimpleNamespace(GF=_DummyGF(), C=SimpleNamespace(rule_of=lambda x: None, switch_of=lambda x: None)),
        geo_on_gpu=False,
        device="cpu",
    )

    from nutmeg.m2 import kinematics as mc_kin

    monkeypatch.setattr(mc_kin, "set_lepton_chart", lambda *a, **kw: None)
    geo_chunks = Stage23RuntimeTheoryHook._build_generic_geo_chunks(
        rt_stub, "nu14_C12", rows_dict, chunk=20, max_score_slots=60
    )

    w_cat = torch.cat([c[0]["W"] for c in geo_chunks], dim=0)
    assert torch.equal(w_cat, rows_dict["W"])
    for r_sub, _, _ in geo_chunks:
        b = int(r_sub["W"].shape[0])
        m_sub = int(r_sub["slot_mask"].sum(1).max().item())
        if b > 1:
            assert b * m_sub <= 60


def test_sample_k_bucketed_multichan_multi_bucket_scatter_and_roster(monkeypatch: pytest.MonkeyPatch) -> None:
    from nutmeg.m2 import kinematics as mc_kin

    monkeypatch.setattr(mc_kin, "pack_k_encoded", lambda ctx, phys, zmap: {"row_id": phys["row_id"], "m": phys["classes"].shape[1]})
    ctx_stats = {"enters": 0, "exits": 0}

    @contextmanager
    def _non_reentrant_ctx():
        ctx_stats["enters"] += 1
        try:
            yield
        finally:
            ctx_stats["exits"] += 1

    rng = np.random.default_rng(123)
    bsz = 64
    n_slots_np = rng.integers(2, 26, size=bsz)
    n_slots = torch.as_tensor(n_slots_np, dtype=torch.long)
    buckets = partition_sorted_k_buckets(n_slots, max_slots=60)
    assert len(buckets) >= 3

    max_raw_m = 33
    classes = torch.zeros((bsz, max_raw_m), dtype=torch.long)
    slot_mask = torch.arange(max_raw_m)[None, :] < n_slots[:, None]
    for i in range(bsz):
        classes[i, : int(n_slots_np[i])] = torch.arange(1, int(n_slots_np[i]) + 1)

    phys_d = {
        "row_id": torch.arange(bsz, dtype=torch.long),
        "classes": classes,
        "slot_mask": slot_mask,
        "fixed_mass": torch.ones((bsz, max_raw_m), dtype=torch.float32),
    }

    class _MockK:
        @staticmethod
        def sample(enc, chart, g0, g1, *, gen_c63):
            rid = enc["row_id"]
            m_b = int(enc["m"])
            b_cur = int(rid.shape[0])
            p_cm = rid[:, None, None].double().expand(b_cur, m_b, 4).clone()
            p_cm[..., 1] = torch.arange(m_b, dtype=torch.float64)[None, :]
            perm = torch.arange(m_b, dtype=torch.long)[None, :].expand(b_cur, m_b).clone()
            cls_c63 = torch.arange(m_b, dtype=torch.long)[None, :].expand(b_cur, m_b) * 10
            return p_cm, {
                "c63_perm": perm,
                "c63_cls": cls_c63,
                "fail": (rid % 17 == 0),
                "vm_exhausted": (rid == 5).long(),
            }

    k_tr = SimpleNamespace(C=SimpleNamespace(chart=lambda bt, m: {"dummy": torch.zeros(len(bt["W"]) if "W" in bt else len(bt["row_id"]), m)}))
    proxy_tbl = torch.arange(100, dtype=torch.long)

    _, p_cm, st, m_chunk = sample_k_bucketed_multichan(
        _MockK(),
        k_tr,
        lambda ch, tbl, ph: ph,
        SimpleNamespace(zdim=16),
        "nu14_C12",
        SimpleNamespace(pdg=torch.tensor([0, 13, 2212, 2112, 111], dtype=torch.long)),
        phys_d,
        n_slots,
        proxy_tbl,
        device="cpu",
        seed_base=100,
        slot_keys=("classes", "slot_mask", "fixed_mass"),
        max_slots=60,
        nan_safe_ctx=_non_reentrant_ctx,
    )

    assert ctx_stats["enters"] == 1 and ctx_stats["exits"] == 1
    assert m_chunk == int(n_slots.max().item())
    assert p_cm.shape == (bsz, m_chunk, 4)
    assert torch.equal(p_cm[:, 0, 0].long(), torch.arange(bsz, dtype=torch.long))
    perm = st["c63_perm"]
    placed = torch.arange(m_chunk)[None, :].expand(bsz, m_chunk)
    assert bool((perm.sort(1).values == placed).all())
    assert torch.equal(st["fail"], (torch.arange(bsz) % 17 == 0))
    assert torch.equal(st["vm_exhausted"], (torch.arange(bsz) == 5).long())


def test_exact_fp32_matmul_and_scoped_tf32_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    from nutmeg.m2 import fast_inference as fi

    class _FakeFlagObj:
        def __init__(self, val: bool) -> None:
            self.allow_tf32 = val

    fake_matmul = _FakeFlagObj(True)
    fake_cudnn = _FakeFlagObj(True)
    mha_state = {"enabled": True}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "matmul", fake_matmul)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", fake_cudnn.allow_tf32, raising=False)

    class _FakeCudnn:
        @property
        def allow_tf32(self) -> bool:
            return fake_cudnn.allow_tf32

        @allow_tf32.setter
        def allow_tf32(self, v: bool) -> None:
            fake_cudnn.allow_tf32 = bool(v)

    monkeypatch.setattr(torch.backends, "cudnn", _FakeCudnn())
    if hasattr(torch.backends, "mha"):
        monkeypatch.setattr(torch.backends.mha, "get_fastpath_enabled", lambda: mha_state["enabled"])
        monkeypatch.setattr(
            torch.backends.mha, "set_fastpath_enabled", lambda v: mha_state.__setitem__("enabled", bool(v))
        )

    with fi.exact_fp32_matmul_ctx():
        assert fake_matmul.allow_tf32 is False
        assert fake_cudnn.allow_tf32 is False
        if hasattr(torch.backends, "mha"):
            assert mha_state["enabled"] is False
    assert fake_matmul.allow_tf32 is True
    assert fake_cudnn.allow_tf32 is True

    fake_matmul.allow_tf32 = False
    fake_cudnn.allow_tf32 = False
    mha_state["enabled"] = False
    with pytest.raises(RuntimeError, match="boom"):
        with fi.tf32_sampling_ctx():
            assert fake_matmul.allow_tf32 is True
            assert fake_cudnn.allow_tf32 is True
            raise RuntimeError("boom")
    assert fake_matmul.allow_tf32 is False
    assert fake_cudnn.allow_tf32 is False

    adapt_dir = Path(ops.__file__).resolve().parent
    src_theory = (adapt_dir / "theory.py").read_text(encoding="utf-8")
    src_ops = (adapt_dir / "_theory_ops.py").read_text(encoding="utf-8")
    assert "allow_tf32 = True" not in src_theory and "allow_tf32 = True" not in src_ops
    assert "exact_fp32_matmul_ctx" in src_theory
    assert "tf32_sampling_ctx" in src_ops


def test_nutmeg_theory_delegation_parity() -> None:
    """Verify delegated primitives in ``nutmeg.adapt.theory`` / ``_theory_ops`` match ``nutmeg.theory`` identically."""
    rng = np.random.default_rng(20261215)
    u = rng.uniform(-1.0, 1.0, size=64)
    np.testing.assert_allclose(ops._legendre_poly_np(u, 6), legendre_poly(torch.as_tensor(u), 6).numpy(), atol=1e-15)

    q_arr = np.array([0.45, 0.80, 1.30, 1.90], dtype=np.float64)
    w_arr = np.array([0.10, 0.25, 0.55, 0.90], dtype=np.float64)
    ef = np.asarray(energy_floor(q_arr, w_arr, ops.M_MUON_GEV, p_cut=0.0, e_bank_min=0.11, allow_invalid=True))
    ef_analytic = np.maximum(0.5 * (q_arr + w_arr) + 0.5 * (ops.M_MUON_GEV ** 2) / (q_arr - w_arr), 0.11)
    np.testing.assert_allclose(ef, ef_analytic, rtol=1e-12, atol=1e-12)

    # Helicity mapping & cone violation z-scores parity
    eye3 = torch.eye(3, dtype=torch.float64)
    for is_anti in (False, True):
        eta = -1.0 if is_anti else 1.0
        H_new = cba_to_helicity(eye3, 0.85, 0.32, m_l=0.0, eta=eta).T.numpy()
        q, w = 0.85, 0.32
        u0, v0 = ((q - w), -(q + w)) if not is_anti else (-(q + w), (q - w))
        M_legacy = np.array([[1.0, 1.0, 2.0], [u0, v0, u0 + v0], [0.25 * u0 * u0, 0.25 * v0 * v0, 0.5 * u0 * v0]])
        np.testing.assert_allclose(H_new, np.linalg.inv(M_legacy), rtol=1e-12, atol=1e-12)

    cba = np.array([[1.2, -0.35, 0.40], [0.9, -0.20, 0.02]], dtype=np.float64)
    cov = np.broadcast_to(np.diag([0.05 ** 2, 0.06 ** 2, 0.04 ** 2]), (2, 3, 3)).copy()
    qm = np.array([0.80, 0.65], dtype=np.float64)
    wm = np.array([0.30, 0.22], dtype=np.float64)
    ml = np.array([ops.M_MUON_GEV, 0.0], dtype=np.float64)
    cz, n3s, min_z = ops._batch_cone_diagnostic_zscores(cba, cov, qm, wm, ml)
    ref_info = cone_violation_zscores(torch.as_tensor(cba), torch.as_tensor(cov), torch.as_tensor(qm), torch.as_tensor(wm), m_l=torch.as_tensor(ml))
    np.testing.assert_allclose(cz[:, 0], -ref_info["z_C"].numpy(), atol=1e-13)
    np.testing.assert_allclose(cz[:, 1], -ref_info["z_env"].numpy(), atol=1e-13)
    assert math.isinf(cz[0, 2]) and math.isfinite(cz[1, 2])
    assert n3s == 0 and min_z > 0.0

    # Envelope & Born weight composition parity
    x_t = torch.linspace(-1.2, 1.2, 17, dtype=torch.float64)
    y1, dy1, _ = exact_cone_envelope(x_t, 0.75, 0.25, ops.M_MUON_GEV)
    assert torch.all(torch.isfinite(y1)) and torch.all(torch.isfinite(dy1))

    lp = rng.normal(0.0, 0.2, size=128)
    lq = rng.normal(0.0, 0.2, size=128)
    phi = rng.uniform(0.5, 2.0, size=128)
    w_pool, _, _ = compose_pool_event_weights("native_free_s", logp_cur=lp, logp_anchor=lq, ok=np.ones(128, dtype=bool), flux_vals=phi, sigma_tot_anchor=1.4)
    dl = np.clip(lp - lq, -8.0, 8.0)
    w_tc = compose_born_weights(log_r_cond=torch.as_tensor(dl - np.max(dl)), base_measure_weight=torch.as_tensor(phi), mode="shape_only", clip_logw=None).numpy()
    w_tc /= np.sum(w_tc)
    np.testing.assert_allclose(w_pool, w_tc, rtol=1e-13, atol=1e-13)

    # q_frame_azimuth delegation inside extract_multichan_kinematics
    n_ev = 64
    e_nu = rng.uniform(0.8, 3.0, size=n_ev)
    pdg = np.tile(np.array([[13, 2212]], dtype=np.int64), (n_ev, 1))
    sm = np.ones((n_ev, 2), dtype=bool)
    p4 = np.zeros((n_ev, 2, 4), dtype=np.float64)
    p4[:, 0, 0] = 0.6 * e_nu
    p4[:, 0, 1] = 0.15 * e_nu
    p4[:, 0, 3] = np.sqrt(np.maximum((0.6 * e_nu) ** 2 - ops.M_MUON_GEV ** 2 - (0.15 * e_nu) ** 2, 1e-4))
    p4[:, 1, 0] = 1.25
    p4[:, 1, 1] = -0.10 * e_nu
    p4[:, 1, 2] = rng.uniform(-0.25, 0.25, size=n_ev)
    p4[:, 1, 3] = 0.45
    kin_default = extract_multichan_kinematics(pdg, p4, sm, e_nu, "nu14_C12")
    kin_zbeam = extract_multichan_kinematics(pdg, p4, sm, e_nu, "nu14_C12", beam_dir=np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(kin_default["phi_q"], kin_zbeam["phi_q"], rtol=1e-11, atol=1e-11)
    cos1, sin1, _ = q_frame_azimuth(torch.as_tensor(e_nu), torch.as_tensor(p4[:, 0]), torch.as_tensor(p4[:, 1:2]), torch.ones((n_ev, 1), dtype=torch.bool))
    np.testing.assert_allclose(kin_default["phi_q"], np.arctan2(sin1[:, 0].numpy(), cos1[:, 0].numpy()), rtol=1e-12, atol=1e-12)

    az = evaluate_azimuthal_n3_penalty(kin_default, np.full(n_ev, 1.0 / n_ev), lam_az=0.5)
    assert az["dof"] == 4 and math.isfinite(az["penalty"]) and az["dP_dw"].shape == (n_ev,)


def test_standalone_ragged_shard_and_kinematic_helpers(tmp_path: Path) -> None:
    """Verify ``_gather_ragged_row0`` + ``weights_only=True`` shard load, ``_rows_with_s``, ``_cm_to_lab``, and CLI/recipe helpers."""
    ragged = {
        "n": torch.tensor([3, 2], dtype=torch.long),
        "off": torch.tensor([0, 3], dtype=torch.long),
        "W": torch.tensor([2.5, 1.9], dtype=torch.float64),
        "initial_species_id": torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
        "props_ids": torch.tensor([1, 2], dtype=torch.long),
        "props": torch.tensor([[0.0, 1.0], [37.2, 18.0]], dtype=torch.float32),
        "classes": torch.tensor([4, 7, 9, 4, 8], dtype=torch.long),
        "p": torch.arange(20, dtype=torch.float64).reshape(5, 4),
    }
    shard_p = tmp_path / "ar_mix_nu14_C12_000.pt"
    torch.save(ragged, shard_p)

    hook = Stage23RuntimeTheoryHook(
        recipe="R10_full",
        channels=("nu14_C12",),
        template_shards={"nu14_C12": shard_p},
    )
    row0 = hook._load_template_row("nu14_C12", SimpleNamespace(c=SimpleNamespace(reactions={"nu14_C12": SimpleNamespace(slot_cap=6)})))
    assert row0 is not None
    assert row0["slot_mask"].shape == (1, 6)
    assert torch.equal(row0["slot_mask"][0], torch.tensor([True, True, True, False, False, False]))
    assert torch.equal(row0["classes"][0, :3], torch.tensor([4, 7, 9]))
    assert row0["initial_properties"].shape == (1, 2, 2)

    # _rows_with_s & _cm_to_lab Lorentz invariant preservation
    init_p4 = torch.tensor([[[1.0, 0.0, 0.0, 1.0], [0.93891875, 0.0, 0.0, 0.0]]], dtype=torch.float64)
    base_rows = {
        "initial_p4": init_p4,
        "projectile_index": torch.tensor([0], dtype=torch.long),
        "beam": init_p4[:, 0],
        "P": init_p4.sum(1),
        "W": torch.tensor([1.6], dtype=torch.float64),
        "kmag": torch.tensor([0.5], dtype=torch.float64),
        "scalars": torch.zeros((1, 2), dtype=torch.float32),
    }
    s_target = torch.tensor([0.93891875 ** 2 + 2.0 * 0.93891875 * 2.5], dtype=torch.float64)
    updated = ops._rows_with_s(base_rows, s_target)
    assert math.isclose(float(updated["initial_p4"][0, 0, 0].item()), 2.5, rel_tol=1e-12)
    assert math.isclose(float(updated["W"][0].item() ** 2), float(s_target[0].item()), rel_tol=1e-12)

    p_cm = torch.tensor([[[0.8, 0.1, -0.2, 0.3], [float(updated["W"][0].item()) - 0.8, -0.1, 0.2, -0.3]]], dtype=torch.float64)
    p_lab = ops._cm_to_lab(p_cm, updated["P"], torch.eye(3, dtype=torch.float64).unsqueeze(0))
    np.testing.assert_allclose(p_lab.sum(1).numpy(), updated["P"].numpy(), rtol=1e-12, atol=1e-12)
    m2_cm = p_cm[..., 0] ** 2 - (p_cm[..., 1:] ** 2).sum(-1)
    m2_lab = p_lab[..., 0] ** 2 - (p_lab[..., 1:] ** 2).sum(-1)
    np.testing.assert_allclose(m2_lab.numpy(), m2_cm.numpy(), rtol=1e-12, atol=1e-12)

    margin = ops._signed_mass_margin(torch.tensor([[2.0, 0.3, 0.4, 1.2]], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))
    assert math.isclose(float(margin[0].item()), 4.0 - (0.09 + 0.16 + 1.44 + 1.0), rel_tol=1e-13)

    # BornCellGeometry no longer carries dead tc_born_op attribute
    fl = FluxSpec.flat(0.2, 6.0)
    geom = build_born_cell_geometry(
        {"e_nu": np.linspace(0.5, 5.0, 300), "q_mag": np.full(300, 0.8), "omega": np.full(300, 0.3), "has_cc": np.ones(300, dtype=bool)},
        "nu14_C12",
        fl,
        min_cell_events=50,
    )
    assert not hasattr(geom, "tc_born_op")

    # resolve_adaptation_theory_recipe & CLI helper
    assert resolve_adaptation_theory_recipe("R0", lam_scale=0.5) is None
    az_only = get_recipe("R0").with_overrides(short_id="R_az", use_az_n3=True, lam_az=1.2)
    from nutmeg.adapt import theory as th_mod

    th_mod.RECIPE_REGISTRY["_tmp_az"] = az_only
    try:
        resolved_az = resolve_adaptation_theory_recipe("_tmp_az", lam_scale=0.5)
        assert resolved_az is not None and math.isclose(resolved_az.lam_az, 0.6)
    finally:
        th_mod.RECIPE_REGISTRY.pop("_tmp_az", None)

    ap = argparse.ArgumentParser()
    add_theory_adaptation_cli_args(ap)
    ns = ap.parse_args([])
    assert ns.theory_recipe == "R10_full" and math.isclose(ns.theory_lam_scale, 0.5)


def test_adapt_theory_import_allowlist_and_weights_only_safety() -> None:
    """Enforce zero forbidden imports (``scripts.*``, ``fastsc``, ``bld63``, ``nutmeg.physics``, ``nutmeg._runtime``, deleted UQ modules) and zero ``weights_only=False``."""
    adapt_dir = Path(ops.__file__).resolve().parent
    allowed_m2 = {"nutmeg.m2", "nutmeg.m2.fast_inference", "nutmeg.m2.kinematics", "nutmeg.m2.composition"}
    forbidden_prefixes = ("scripts", "fastsc", "bld63", "nutmeg.physics", "nutmeg._runtime")
    forbidden_uq = ("microboone", "external_ch", "theory_" + "adaptation")

    for fname in ("theory.py", "_theory_ops.py"):
        src = (adapt_dir / fname).read_text(encoding="utf-8")
        assert "weights_only=False" not in src, f"Forbidden weights_only=False in {fname}"
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), f"Forbidden import {alias.name} in {fname}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mod = node.module or ""
                assert not mod.startswith(forbidden_prefixes), f"Forbidden from-import {mod} in {fname}"
                if mod.startswith("nutmeg.m2"):
                    assert mod in allowed_m2, f"Disallowed nutmeg.m2 import {mod} in {fname}"
                if mod.startswith("nutmeg.uq"):
                    assert not any(bad in mod for bad in forbidden_uq), f"Deleted nutmeg.uq import {mod} in {fname}"
                if mod.startswith("nutmeg.") and not mod.startswith(("nutmeg.adapt", "nutmeg.uq", "nutmeg.m2", "nutmeg.theory")):
                    raise AssertionError(f"Unexpected external nutmeg subpackage import {mod} in {fname}")
