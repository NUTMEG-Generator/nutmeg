"""Comprehensive CPU unit and integration tests for M2 multi-channel slot_cap in {33, 64, 120}."""
from __future__ import annotations

import glob
import json
import math
import os
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn

from nutmeg.m2.builder import (
    _EXT_ENV_CACHE,
    _filter_rows_for_channel_and_forbidden,
    encode_h5_window_multichan,
    open_env_multichan,
)
from nutmeg.m2.channels import ARGON, CARBON, PROTON, TARGET_INFO
from nutmeg.m2.composition import (
    load_multichan_c_state_dict,
    load_multichan_network_state_dict,
    make_multichan_composition,
    targets_from_rows_multichan,
)
from nutmeg.m2.kinematics import (
    MultiKinematicsContext,
    TargetedLargeTrunk90,
    build_sampled_rows_multichan,
)
from nutmeg.m2.slot_cap import (
    DEFAULT_SLOT_CAP,
    K128V2,
    SUPPORTED_SLOT_CAPS,
    K64SafeMask,
    TwoLevelCompletionTable,
    bit64,
    build_two_level_completion_dict,
    configure_c_slot_cap,
    count_cap_out_of_scope,
    dense_completion_layers,
    extend_c_capacity,
    extend_k_capacity,
    get_two_level_completion_table,
    install_k_data_slot_cap,
    install_k_model_slot_cap,
    length_edges_for_slot_cap,
    lmax76_for_slot_cap,
    lmax_for_slot_cap,
    low_mask64,
    mask128,
    pad_event_slots_to_cap,
    patch_fastsc_stream,
    popcount64,
    range_mask64,
    residual_window_for_slot_cap,
    resolve_slot_cap,
    s_max_for_slot_cap,
    span_gaps64,
    upcast_ema_state_dict,
    upcast_slot_cap_state_dict,
    uses_mask128,
    validate_slot_cap,
)
from nutmeg.m2.trainer import ParameterEMA
from tests.test_m2_multichan_rate_head import (
    _build_compact_test_catalog,
    _TestZMap,
    install_cpu_m2_env,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
S65_DIR = (
    REPO_ROOT
    / "outputs/full_event_cm_lowq2_experiment_20261021/chart_tests_20261023/test65_free_chooser_prob_groups/source65"
)


# --------------------------------------------------------------------------- Relativistic BRC & K91 V2 CPU harness
def _lorentz_boost_from_rest(parent_p4: torch.Tensor, q_rest: torch.Tensor) -> torch.Tensor:
    """Exact FP64 Lorentz boost of 4-vector ``q_rest`` from ``parent_p4`` rest frame to parent's frame."""
    E = parent_p4[..., 0]
    p = parent_p4[..., 1:]
    M = (E * E - (p * p).sum(dim=-1)).clamp_min(1e-30).sqrt()
    gamma = E / M
    beta = p / E.unsqueeze(-1)
    q0 = q_rest[..., 0]
    qv = q_rest[..., 1:]
    b_dot_q = (beta * qv).sum(dim=-1)
    e_out = gamma * (q0 + b_dot_q)
    # Numerically stable collinear term: gamma^2 / (gamma + 1) = (gamma - 1) / beta^2
    coef = (gamma * gamma) / (gamma + 1.0)
    p_out = qv + (coef * b_dot_q + gamma * q0).unsqueeze(-1) * beta
    return torch.cat((e_out.unsqueeze(-1), p_out), dim=-1)


def _two_body_split_fp64(
    parent_p4: torch.Tensor,
    m_a: torch.Tensor,
    m_b: torch.Tensor,
    cos_theta: torch.Tensor,
    phi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 relativistic two-body decay ``parent_p4 -> (p_a, p_b)`` conserving 4-momentum to < 1e-13 GeV."""
    M2 = (parent_p4[..., 0].square() - parent_p4[..., 1:].square().sum(dim=-1)).clamp_min(1e-30)
    M = M2.sqrt()
    ea = (M2 + m_a * m_a - m_b * m_b) / (2.0 * M)
    eb = M - ea
    ps = (ea * ea - m_a * m_a).clamp_min(0.0).sqrt()
    st = (1.0 - cos_theta * cos_theta).clamp_min(0.0).sqrt()
    u_vec = torch.stack((st * torch.cos(phi), st * torch.sin(phi), cos_theta), dim=-1)
    qa = torch.cat((ea.unsqueeze(-1), ps.unsqueeze(-1) * u_vec), dim=-1)
    qb = torch.cat((eb.unsqueeze(-1), -ps.unsqueeze(-1) * u_vec), dim=-1)
    pa = _lorentz_boost_from_rest(parent_p4, qa)
    pb = _lorentz_boost_from_rest(parent_p4, qb)
    return pa, pb


class _SyntheticK91V2Model(nn.Module):
    """Minimal faithful K91 V2 + PRET63 kinematics model for CPU cap-33/64/120 forward/backward/sampling tests.

    Holds the exact slot-capacity embeddings (`step`, `encoder.rank`), causal trunk, composite
    `role59`/`xs_head`, K91 V2 `chart91_scales`, and exact sequential + composite BRC two-body
    kinematics sampler closing 4-momentum to machine precision (< 1e-12 GeV).
    """

    def __init__(self, capacity: int = 33, ctx_width: int = 64, hidden: int = 64, zdim: int = 16):
        super().__init__()
        self.capacity = int(capacity)
        self.dt = torch.float32
        self.cmp_on = True
        self.ch62_on = False
        self.clusters = False
        self.free65 = False
        self.xscls_on = False
        self._spc = None
        self.chart91_tag = "k91-v2-test"
        self.chart91_scales = {"xs0": 0.15}

        # Exact slot-capacity embeddings upcast by extend_k_capacity / upcast_slot_cap_state_dict!
        self.step = nn.Embedding(self.capacity, hidden)
        self.encoder = nn.Module()
        self.encoder.rank = nn.Embedding(self.capacity, ctx_width)
        self.encoder.proj = nn.Linear(ctx_width, hidden)

        self.gru = TargetedLargeTrunk90(
            input_size=hidden,
            hidden_size=hidden,
            d_trunk=hidden,
            s_cols=(0, 8),
            s_width=8,
            mem_width=ctx_width,
            n_mem=2,
            layers=2,
            heads=4,
            ff_mult=2,
            zdim=zdim,
            z_hidden=32,
        )
        # Predict (u_z_raw, u_cos_raw, phi_raw) per split + composite excess logit
        self.split_head = nn.Linear(hidden, 3)
        self.comp_head = nn.Linear(hidden * 2, 1)

    def _sigmean(self, sig, b, bitsN, M):
        ar = torch.arange(M, device=sig.device)
        mk = ((bitsN[:, None] & bit64(ar, sig.device)[None]) != 0).to(sig.dtype)
        return torch.einsum("nm,nmw->nw", mk, sig[b, :M]) / mk.sum(1, keepdim=True).clamp_min(1)

    def _radial_draw91(self, *a, **kw):
        return None

    def _c59_init(self, B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep):
        ar = torch.arange(M, device=dev)[None]
        elig = ar < (n - 1)[:, None]
        eb = (elig.to(torch.int64) * bit64(ar, dev)).sum(1)
        NS = 6
        z64 = lambda: torch.zeros(B, NS, dtype=torch.int64, device=dev)  # noqa: E731
        self._c59 = dict(
            M=M,
            act=torch.zeros(B, NS, dtype=torch.bool, device=dev),
            bits=z64(),
            R=z64(),
            depth=z64(),
            top=z64() - 1,
            ns=z64(),
            P=torch.zeros(B, NS, 4, dtype=torch.float64, device=dev),
            Mc=torch.zeros(B, NS, dtype=torch.float64, device=dev),
            eb=eb,
            ebl=eb.tolist(),
            gen=gen_ch,
            sig=sig,
            adep=adep,
            md=m.double(),
            n=n,
            var_dep91=var_dep,
            sp=torch.zeros(B, M, dtype=torch.int64, device=dev),
        )

    def forward_nll(
        self,
        identity: torch.Tensor,
        slot_mask: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        *,
        group_rows: torch.Tensor | None = None,
        group_bits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable forward pass reading `step`, `encoder.rank`, trunk, and `_sigmean` on `group_bits`."""
        B, M, _ = identity.shape
        dev = identity.device
        pos = torch.arange(M, device=dev)
        sig = self.encoder.proj(identity + self.encoder.rank(pos)[None])
        x_in = sig + self.step(pos)[None]
        g, _ = self.gru(x_in, mem=memory, mem_mask=memory_mask)
        pred = self.split_head(g)
        sm = slot_mask.float()
        loss = (pred.pow(2).sum(dim=-1) * sm).sum(dim=1) / sm.sum(dim=1).clamp_min(1.0)
        if group_rows is not None and group_bits is not None and len(group_rows) > 0:
            gm = self._sigmean(sig, group_rows, group_bits, M)
            h_g = torch.cat((g[group_rows, 0], gm), dim=-1)
            comp_pen = self.comp_head(h_g).squeeze(-1).pow(2)
            loss = loss.index_add(0, group_rows, comp_pen)
        return loss

    @torch.no_grad()
    def sample_events_exact_closure(
        self,
        identity: torch.Tensor,
        slot_mask: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        masses: torch.Tensor,
        W: torch.Tensor,
        *,
        groups: list[tuple[int, int, int]] | None = None,
        seed: int = 123,
    ) -> dict[str, torch.Tensor]:
        """Run sequential + composite-group relativistic 2-body BRC sampling with exact 4-momentum closure.

        ``groups`` is an optional list of ``(row_idx, start_slot, length)`` composite clusters
        (supporting slots up to ``M - 2``, including slot 62 for cap=64 and slots straddling 63/64
        or >100 for cap=120!).
        """
        B, M, _ = identity.shape
        dev = identity.device
        pos = torch.arange(M, device=dev)
        sig = self.encoder.proj(identity + self.encoder.rank(pos)[None])
        x_in = sig + self.step(pos)[None]
        g, _ = self.gru(x_in, mem=memory, mem_mask=memory_mask)
        raw = self.split_head(g).double()

        gen = torch.Generator(device=dev).manual_seed(int(seed))
        m_d = masses.double()
        n = slot_mask.long().sum(dim=1)
        p_out = torch.zeros((B, M, 4), dtype=torch.float64, device=dev)
        # Initial CM total 4-momentum P_init = (W, 0, 0, 0)
        P_init = torch.zeros((B, 4), dtype=torch.float64, device=dev)
        P_init[:, 0] = W.double()

        # Map composite groups by (row, start_slot) -> length
        grp_map: dict[tuple[int, int], int] = {}
        for rb, j0, ln in groups or []:
            grp_map[(int(rb), int(j0))] = int(ln)

        for b in range(B):
            nb = int(n[b].item())
            if nb < 2:
                continue
            R4 = P_init[b : b + 1].clone()
            j = 0
            while j < nb - 1:
                if (b, j) in grp_map:
                    ln = grp_map[(b, j)]
                    assert j + ln <= nb - 1
                    # Build exact mask (64-bit or mask128 depending on model.slot_cap) and exercise _sigmean!
                    if getattr(self, "k128", False):
                        g_mask = mask128.range_mask(torch.tensor([j], device=dev), torch.tensor([j + ln], device=dev), dev)
                    else:
                        g_mask = range_mask64(torch.tensor([j], device=dev), torch.tensor([j + ln], device=dev), dev)
                    _ = self._sigmean(sig, torch.tensor([b], device=dev), g_mask, M)

                    m_grp_min = m_d[b, j : j + ln].sum()
                    m_rest_min = m_d[b, j + ln : nb].sum()
                    M_cur = (R4[0, 0].square() - R4[0, 1:].square().sum()).clamp_min(1e-30).sqrt()
                    kap = M_cur - m_grp_min - m_rest_min
                    assert float(kap.item()) > 0.0, f"Insufficient phase space at row {b} slot {j}: kap={kap}"
                    # Split available kinetic energy cleanly between group internal excess and recoil
                    frac_grp = 0.25 + 0.20 * torch.rand(1, generator=gen, device=dev, dtype=torch.float64)[0]
                    frac_rec = 0.25 + 0.20 * torch.rand(1, generator=gen, device=dev, dtype=torch.float64)[0]
                    m_grp = m_grp_min + frac_grp * kap
                    m_rec = m_rest_min + (1.0 - frac_grp) * frac_rec * kap if (j + ln < nb - 1) else m_rest_min
                    c_th = torch.tanh(raw[b, j, 1] + 0.3 * torch.randn(1, generator=gen, device=dev, dtype=torch.float64)[0]).clamp(-0.98, 0.98)
                    ph = (raw[b, j, 2] + 2.0 * math.pi * torch.rand(1, generator=gen, device=dev, dtype=torch.float64)[0]) % (2.0 * math.pi)
                    P_grp, R4 = _two_body_split_fp64(R4, m_grp.unsqueeze(0), m_rec.unsqueeze(0), c_th.unsqueeze(0), ph.unsqueeze(0))

                    # Emit internal members of the composite group by recursive 2-body decays!
                    R_sub = P_grp
                    for k_sub in range(ln - 1):
                        sj = j + k_sub
                        m_s = m_d[b, sj]
                        m_sub_rest = m_d[b, sj + 1 : j + ln].sum()
                        M_sub = (R_sub[0, 0].square() - R_sub[0, 1:].square().sum()).clamp_min(1e-30).sqrt()
                        kap_sub = M_sub - m_s - m_sub_rest
                        assert float(kap_sub.item()) > 0.0
                        if sj + 1 == j + ln - 1:
                            m_next = m_sub_rest
                        else:
                            f_s = 0.35 + 0.30 * torch.rand(1, generator=gen, device=dev, dtype=torch.float64)[0]
                            m_next = m_sub_rest + f_s * kap_sub
                        c_s = torch.tanh(raw[b, sj, 1]).clamp(-0.98, 0.98)
                        ph_s = raw[b, sj, 2] % (2.0 * math.pi)
                        p_mem, R_sub = _two_body_split_fp64(R_sub, m_s.unsqueeze(0), m_next.unsqueeze(0), c_s.unsqueeze(0), ph_s.unsqueeze(0))
                        p_out[b, sj] = p_mem[0]
                    p_out[b, j + ln - 1] = R_sub[0]
                    j += ln
                    continue

                m_j = m_d[b, j]
                m_rest_min = m_d[b, j + 1 : nb].sum()
                M_cur = (R4[0, 0].square() - R4[0, 1:].square().sum()).clamp_min(1e-30).sqrt()
                kap = M_cur - m_j - m_rest_min
                assert float(kap.item()) > 0.0, f"Insufficient phase space at row {b} slot {j}: kap={kap}"
                if j == nb - 2:
                    m_rec = m_rest_min
                else:
                    # Smooth sigmoid fraction scaled by remaining steps so mass stays well-conditioned for n=115!
                    rem_steps = float(nb - 1 - j)
                    z_u = torch.sigmoid(0.25 * raw[b, j, 0]).item()
                    frac = 1.0 - (0.35 + 0.30 * z_u) / max(rem_steps, 1.0)
                    m_rec = m_rest_min + frac * kap
                c_th = torch.tanh(raw[b, j, 1]).clamp(-0.98, 0.98)
                ph = raw[b, j, 2] % (2.0 * math.pi)
                pj, R4 = _two_body_split_fp64(R4, m_j.unsqueeze(0), m_rec.unsqueeze(0), c_th.unsqueeze(0), ph.unsqueeze(0))
                p_out[b, j] = pj[0]
                j += 1
            # Dependent closure slot nb - 1 absorbs exact residual 4-momentum R4!
            p_out[b, nb - 1] = R4[0]

        p_sum = (p_out * slot_mask.double().unsqueeze(-1)).sum(dim=1)
        closure_err = (p_sum - P_init).abs().amax(dim=-1)
        # Exact dispersion error |E - sqrt(|p|^2 + m^2)| in GeV (accurate for both m > 0 and massless m = 0)
        e_expected = (p_out[..., 1:].square().sum(dim=-1) + m_d.square()).sqrt()
        on_shell_err = ((p_out[..., 0] - e_expected).abs() * slot_mask.double()).amax(dim=-1)
        return dict(p=p_out, closure_err=closure_err, on_shell_err=on_shell_err, P_init=P_init)


def _make_high_mult_c_rows(ucat: dict, tbl, counts: list[int], slot_cap: int, *, include_nue: bool = False) -> dict[str, torch.Tensor]:
    """Construct physical Ar40 rows with ``counts`` ordinary particles + Ar39/Ar40 remnant inside [0.11, 9.0) GeV."""
    B = len(counts)
    M = int(slot_cap)
    pdg_list = ucat["pdg"].tolist()
    i_muminus = pdg_list.index(13)
    i_nue = pdg_list.index(12)
    i_proton = pdg_list.index(2212)
    i_pi0 = pdg_list.index(111)
    i_gamma = pdg_list.index(22)
    i_ar39 = int(tbl.azcls[39, 18].item()) if int(tbl.azcls[39, 18].item()) >= 0 else int(tbl.azcls[40, 18].item())
    i_ar40 = int(tbl.azcls[40, 18].item())
    mt = float(tbl.target_mass)

    classes = torch.zeros((B, M), dtype=torch.long)
    slot_mask = torch.zeros((B, M), dtype=torch.bool)
    variable = torch.zeros((B, M), dtype=torch.bool)
    # Use E_nu = 7.5 GeV (inside [0.11, 9.0)) with photons/pi0s so M_tot + m_rem < W cleanly even at n = 115!
    e_nu = torch.full((B,), 7.5, dtype=torch.float64)
    s_val = mt * mt + 2.0 * mt * e_nu
    W_val = s_val.sqrt()

    for b, n_ord in enumerate(counts):
        assert n_ord <= slot_cap - 1
        if include_nue and b == B - 1:
            # nu_e NC on Ar40: nu_e(12) + (n_ord - 1) gammas + Ar40 ground remnant (exact ledger!)
            seq = [i_nue] + [i_gamma] * (n_ord - 1) + [i_ar40]
        else:
            # numu CC on Ar40: mu-(13) + p(2212) -> Q=+0, B=+1, Lmu=+1; rest gammas + pi0s; remnant = Ar39(Z=18, A=39)?
            # Wait: initial (Q=18, B=40, Le=0, Lm=1). mu-(Q=-1,B=0,Lm=1) + p(Q=1,B=1) -> rem=(Q=18,B=39,0,0) = Ar39!
            n_pi0 = min(10, max(0, n_ord - 2))
            n_gam = max(0, n_ord - 2 - n_pi0)
            seq = [i_muminus, i_proton] + [i_pi0] * n_pi0 + [i_gamma] * n_gam + [i_ar39]
        n_tot = len(seq)
        classes[b, :n_tot] = torch.tensor(seq, dtype=torch.long)
        slot_mask[b, :n_tot] = True

    ip4 = torch.zeros((B, 2, 4), dtype=torch.float64)
    ip4[:, 0, 0] = e_nu
    ip4[:, 0, 3] = e_nu
    ip4[:, 1, 0] = mt
    imass = torch.tensor([0.0, mt], dtype=torch.float64)[None].expand(B, 2).contiguous()
    init_sid = tbl.initial_classes.long()[None].expand(B, 2).contiguous()
    return dict(
        classes=classes,
        slot_mask=slot_mask,
        variable=variable,
        initial_species_id=init_sid,
        initial_p4=ip4,
        initial_masses=imass,
        initial_mask=torch.ones((B, 2), dtype=torch.bool),
        W=W_val,
        s=s_val,
        zp_world=torch.zeros(B, dtype=torch.long),
        zp_dial=torch.zeros((B, 1, 4), dtype=torch.float32),
        zp_free=torch.zeros((B, 1, 16), dtype=torch.float32),
        zp_sfac=torch.ones(B, dtype=torch.float64),
    )


# ================================================================================================
# Bucket 1: Contract & slot_cap = 33 bit-identical default
# ================================================================================================
def test_slot_cap_contract_constants_and_validation():
    assert SUPPORTED_SLOT_CAPS == (33, 64, 120)
    assert DEFAULT_SLOT_CAP == 33
    assert s_max_for_slot_cap(33) == 32
    assert s_max_for_slot_cap(64) == 63
    assert s_max_for_slot_cap(120) == 119
    assert (lmax_for_slot_cap(33), lmax_for_slot_cap(64), lmax_for_slot_cap(120)) == (34, 65, 121)
    assert (lmax76_for_slot_cap(33), lmax76_for_slot_cap(64), lmax76_for_slot_cap(120)) == (36, 67, 123)
    assert not uses_mask128(33)
    assert not uses_mask128(64)
    assert uses_mask128(120)

    assert length_edges_for_slot_cap(33) == (4, 6, 9, 14, 21, 33)
    assert length_edges_for_slot_cap(64) == (4, 6, 9, 14, 21, 33, 48, 64)
    assert length_edges_for_slot_cap(120) == (4, 6, 9, 14, 21, 33, 48, 64, 90, 120)

    b64, q64, l64, wa64, wz64 = residual_window_for_slot_cap(64)
    assert b64 == (-8, 63) and q64 == (-16, 72) and l64 == (-3, 3)
    assert wa64 == (126, 71) and wz64 == (198, 142)

    b120, q120, l120, wa120, wz120 = residual_window_for_slot_cap(120)
    assert b120 == (-8, 119) and q120 == (-16, 72) and l120 == (-3, 3)
    assert wa120 == (238, 127) and wz120 == (310, 254)

    assert resolve_slot_cap(None) == 33
    assert resolve_slot_cap({}) == 33
    assert resolve_slot_cap({"slot_cap": 64}) == 64
    assert resolve_slot_cap({"slot_cap": 120}) == 120
    for bad in (0, 32, 65, 128):
        with pytest.raises(ValueError):
            validate_slot_cap(bad)


def test_slot_cap_33_bit_identical_c_tables_forward_and_sampling(monkeypatch):
    ucat, _ = install_cpu_m2_env(monkeypatch)
    zmap1 = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=11)
    zmap2 = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=11)

    c_default = make_multichan_composition(
        ucat, zmap1, channels=["nu14_Ar40", "nu12_Ar40", "nu14_p"], device="cpu", seed=7, small=True, rate_head=True
    )
    c_explicit = make_multichan_composition(
        ucat,
        zmap2,
        channels=["nu14_Ar40", "nu12_Ar40", "nu14_p"],
        device="cpu",
        seed=7,
        small=True,
        rate_head=True,
        slot_cap=33,
    )
    assert c_default.slot_cap == 33 and c_explicit.slot_cap == 33
    for ch in ("nu14_Ar40", "nu12_Ar40", "nu14_p"):
        assert c_default.reactions[ch].two_level is None
        assert c_explicit.reactions[ch].two_level is None
        assert c_default.reactions[ch].hadron is not None
        assert torch.equal(c_default.reactions[ch].hadron, c_explicit.reactions[ch].hadron)

    for k, v in c_default.state_dict().items():
        assert torch.equal(v, c_explicit.state_dict()[k]), f"state_dict mismatch at {k}"

    rows = _make_high_mult_c_rows(ucat, c_default.reactions["nu14_Ar40"], [2, 4, 5], slot_cap=33)
    nll1, info1 = c_default.fast_score_channel("nu14_Ar40", rows)
    nll2, info2 = c_explicit.fast_score_channel("nu14_Ar40", rows)
    assert torch.equal(nll1, nll2)
    assert torch.equal(info1["nll_tok"], info2["nll_tok"])
    assert torch.equal(info1["nll_mode"], info2["nll_mode"])
    assert torch.equal(info1["nll_s"], info2["nll_s"])
    assert not bool(info1["masked_truth"].any())

    import topo76

    init = topo76.init_features(rows)
    for k in ("zp_world", "zp_dial", "zp_free"):
        init[k] = rows[k]
    g1 = torch.Generator(device="cpu").manual_seed(999)
    g2 = torch.Generator(device="cpu").manual_seed(999)
    with c_default.reaction("nu14_Ar40"):
        s1 = c_default.sample(init, g1, free_s=False)
    with c_explicit.reaction("nu14_Ar40"):
        s2 = c_explicit.sample(init, g2, free_s=False)
    assert torch.equal(s1["classes"], s2["classes"])
    assert torch.equal(s1["n"], s2["n"])
    assert torch.equal(s1["mode"], s2["mode"])


# ================================================================================================
# Bucket 2: slot_cap = 64 (S_MAX = 63, native 64-bit masks)
# ================================================================================================
def test_cap64_safe_64bit_masks_and_slot62_boundary():
    # Exhaustive check of bit64, low_mask64, popcount64 over 0..64 (incl. sign bit 63!)
    for k in range(64):
        b = int(bit64(k).item()) & ((1 << 64) - 1)
        assert b == (1 << k)
        assert int(popcount64(bit64(k)).item()) == 1
    assert int(bit64(-1).item()) == 0
    assert int(bit64(64).item()) == 0

    for k in range(65):
        lm = int(low_mask64(k).item()) & ((1 << 64) - 1)
        assert lm == ((1 << k) - 1)
        assert int(popcount64(low_mask64(k)).item()) == k

    # Range masks hitting slot 62 and n = 64 (n - 1 = 63 -> UB in stock (1 << 63) - 1!)
    r = range_mask64(torch.tensor([0, 58, 60, 62]), torch.tensor([63, 63, 63, 63]))
    expected = [((1 << 63) - 1) & ~((1 << a) - 1) for a in (0, 58, 60, 62)]
    for got, exp in zip(r.tolist(), expected):
        assert (got & ((1 << 64) - 1)) == exp

    # span_gaps64 with slot 62 active in a 64-slot event (stock geo59.span_gaps clamps to 62 and drops bit 62!)
    m_edge = (1 << 58) | (1 << 60) | (1 << 62)
    m_zero = 0
    f_, l_, g_ = span_gaps64(torch.tensor([m_edge, m_zero], dtype=torch.int64), M=64)
    assert f_.tolist() == [58, 0]
    assert l_.tolist() == [62, 0]
    assert g_.tolist() == [(1 << 59) | (1 << 61), 0]


def test_cap64_two_level_completion_exact_parity_with_dense_and_nue():
    native_dict, _ = _build_compact_test_catalog()
    # Full 32-token particle grammar including nu_e (PDG=12, Q=0, B=0, Le=+1, Lm=0, m=0.0) at token 31!
    q32 = torch.cat((native_dict["q"][native_dict["part"]], torch.tensor([[0, 0, 1, 0]], dtype=torch.long)), dim=0)
    m32 = torch.cat((native_dict["ref"][native_dict["part"]], torch.tensor([0.0], dtype=torch.float64)), dim=0)
    assert q32.shape == (32, 4) and m32.shape == (32,)

    # Verify exact float64 parity against dense_completion_layers on a sub-grid at S_MAX=63 (fast exact check)
    b_rng, q_rng, l_rng = (-4, 24), (-8, 24), (-2, 2)
    dense = dense_completion_layers(q32, m32, 63, b_rng, q_rng, l_rng)
    tl_dict = build_two_level_completion_dict(
        q32, m32, 63, b_range=b_rng, q_range=q_rng, l_range=l_rng, dtype=torch.float64, build_sparse=True
    )
    tl = TwoLevelCompletionTable(tl_dict, device="cpu")

    rng = random.Random(20261204)
    js, ss, ys = [], [], []
    # Include boundary zero-state, nu_e (Le=+1) state, high-budget s=63, and random transition states
    fixed_cases = [
        (0, 0, (0, 0, 0, 0)),
        (32, 0, (0, 0, 0, 0)),
        (31, 1, (0, 0, 1, 0)),  # nu_e token 31!
        (32, 1, (0, 0, 1, 0)),  # unreachable without token 31
        (0, 63, (20, 20, 1, 0)),
        (10, 40, (12, 10, 0, 1)),
    ]
    for j_, s_, y_ in fixed_cases:
        js.append(j_)
        ss.append(s_)
        ys.append(y_)
    for _ in range(500):
        js.append(rng.randint(0, 32))
        ss.append(rng.randint(0, 63))
        ys.append((rng.randint(*b_rng), rng.randint(*q_rng), rng.randint(*l_rng), rng.randint(*l_rng)))

    j_t = torch.tensor(js, dtype=torch.long)
    s_t = torch.tensor(ss, dtype=torch.long)
    y_t = torch.tensor(ys, dtype=torch.long)
    got = tl.value(j_t, s_t, y_t)
    ref = dense[j_t, s_t, y_t[:, 0] - b_rng[0], y_t[:, 1] - q_rng[0], y_t[:, 2] - l_rng[0], y_t[:, 3] - l_rng[0]]
    assert torch.equal(torch.isfinite(got), torch.isfinite(ref))
    fin = torch.isfinite(ref)
    assert bool(fin.any())
    assert float((got[fin] - ref[fin]).abs().max().item()) == 0.0
    # Confirm nu_e token 31 gives exact 0.0 mass for Le=+1, while suffix 32 gives +inf
    assert got[2].item() == 0.0 and math.isinf(got[3].item())

    # Verify 7-level Q-axis sparse range-min + exact transition-band fallback parity!
    iq_js, iq_ss, iq_bs, iq_les, iq_lms, iq_lo, iq_hi = [], [], [], [], [], [], []
    ref_mins = []
    for _ in range(250):
        j_ = rng.randint(0, 32)
        s_ = rng.randint(0, 63)
        b_ = rng.randint(*b_rng)
        le_ = rng.randint(*l_rng)
        lm_ = rng.randint(*l_rng)
        a_q = rng.randint(*q_rng)
        b_q = rng.randint(a_q, q_rng[1])
        iq_js.append(j_)
        iq_ss.append(s_)
        iq_bs.append(b_)
        iq_les.append(le_)
        iq_lms.append(lm_)
        iq_lo.append(a_q)
        iq_hi.append(b_q)
        ref_mins.append(
            float(
                dense[j_, s_, b_ - b_rng[0], a_q - q_rng[0] : b_q - q_rng[0] + 1, le_ - l_rng[0], lm_ - l_rng[0]]
                .min()
                .item()
            )
        )
    got_min = tl.query_interval_min(
        torch.tensor(iq_js),
        torch.tensor(iq_ss),
        torch.tensor(iq_bs),
        torch.tensor(iq_les),
        torch.tensor(iq_lms),
        torch.tensor(iq_lo),
        torch.tensor(iq_hi),
    )
    ref_min_t = torch.tensor(ref_mins, dtype=torch.float64)
    assert torch.equal(torch.isfinite(got_min), torch.isfinite(ref_min_t))
    fin_m = torch.isfinite(ref_min_t)
    assert float((got_min[fin_m] - ref_min_t[fin_m]).abs().max().item()) == 0.0


def test_cap64_c_forward_backward_sampling_on_40_to_58_particle_events(monkeypatch):
    ucat, _ = install_cpu_m2_env(monkeypatch)
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=21)
    c64 = make_multichan_composition(
        ucat,
        zmap,
        channels=["nu14_Ar40", "nu12_Ar40"],
        device="cpu",
        seed=13,
        small=True,
        rate_head=True,
        slot_cap=64,
    )
    assert c64.slot_cap == 64
    assert c64.pos.num_embeddings == 67
    assert c64.reactions["nu14_Ar40"].slots == 63
    assert c64.reactions["nu14_Ar40"].two_level is c64.reactions["nu12_Ar40"].two_level  # shared across channels!

    # Score & backprop on heavy 40, 48, 55, 58-particle events!
    rows = _make_high_mult_c_rows(ucat, c64.reactions["nu14_Ar40"], [40, 48, 55, 58], slot_cap=64)
    lists, n, mode, rem = targets_from_rows_multichan(rows, c64.reactions["nu14_Ar40"])
    assert lists.shape == (4, 63)
    assert n.tolist() == [40, 48, 55, 58]

    c64.zero_grad(set_to_none=True)
    nll, info = c64.fast_score_channel("nu14_Ar40", rows)
    assert not bool(info["masked_truth"].any()), "Heavy 40-58 particle events should be 100% valid at cap=64"
    assert bool(torch.isfinite(nll).all())
    nll.mean().backward()
    assert c64.pos.weight.grad is not None
    # Positions 40..60 must receive live gradients!
    assert float(c64.pos.weight.grad[40:60].abs().sum().item()) > 0.0

    # Sample nu_e-Ar40 & numu-Ar40 events and check exact ledger conservation!
    import topo76

    init = topo76.init_features({k: v[:2] for k, v in rows.items()})
    for k in ("zp_world", "zp_dial", "zp_free"):
        init[k] = rows[k][:2]
    gen = torch.Generator(device="cpu").manual_seed(6401)
    with c64.reaction("nu14_Ar40") as tbl:
        samp = c64.sample(init, gen, free_s=False)
        assert not bool(samp["dead"].any())
        assert samp["classes"].shape[1] == 64
        for b in range(2):
            nb = int(samp["n"][b].item())
            assert 2 <= nb <= 64
            q_sum = ucat["q"][samp["classes"][b, :nb]].sum(dim=0)
            assert q_sum.tolist() == list(tbl.INIT)
    # Restore default globals cleanly
    configure_c_slot_cap(DEFAULT_SLOT_CAP)


def test_cap64_k91_v2_forward_backward_sampling_and_4momentum_closure_40_to_58_particles():
    _, ucat = _build_compact_test_catalog()
    ctx = MultiKinematicsContext(ucat, width=64, heads=4, layers=2)
    k_mod = _SyntheticK91V2Model(capacity=33, ctx_width=64, hidden=64, zdim=16)
    install_k_model_slot_cap(k_mod, 64)
    assert isinstance(k_mod, K64SafeMask)
    assert k_mod.step.num_embeddings == 64
    assert k_mod.encoder.rank.num_embeddings == 64

    # Build 4 synthetic heavy events with 40, 48, 55, 63 ordinary particles + remnant (41..64 total slots!)
    counts = [40, 48, 55, 63]
    B, M = len(counts), 64
    pdg_list = ucat["pdg"].tolist()
    i_mu, i_p, i_pi0, i_gam = pdg_list.index(13), pdg_list.index(2212), pdg_list.index(111), pdg_list.index(22)
    i_ar39 = int(ucat["azcls"][39, 18].item())
    mt = float(TARGET_INFO[ARGON].mass)
    e_nu = torch.full((B,), 18.0, dtype=torch.float64)
    W = (mt * mt + 2.0 * mt * e_nu).sqrt()

    classes = torch.zeros((B, M), dtype=torch.long)
    slot_mask = torch.zeros((B, M), dtype=torch.bool)
    masses = torch.zeros((B, M), dtype=torch.float64)
    for b, n_ord in enumerate(counts):
        seq = [i_mu, i_p] + [i_pi0] * 12 + [i_gam] * (n_ord - 14) + [i_ar39]
        nt = len(seq)
        classes[b, :nt] = torch.tensor(seq, dtype=torch.long)
        slot_mask[b, :nt] = True
        masses[b, :nt] = ucat["ref"][classes[b, :nt]]

    ip4 = torch.zeros((B, 2, 4), dtype=torch.float64)
    ip4[:, 0, 0] = e_nu
    ip4[:, 0, 3] = e_nu
    ip4[:, 1, 0] = mt
    rows = dict(
        initial_pdg=torch.tensor([[14, ARGON]] * B, dtype=torch.long),
        initial_p4=ip4,
        initial_masses=torch.tensor([[0.0, mt]] * B, dtype=torch.float32),
        initial_mask=torch.ones((B, 2), dtype=torch.bool),
        classes=classes,
        slot_mask=slot_mask,
        modes=torch.zeros((B, M), dtype=torch.long),
        fixed_mass=masses.float(),
        variable=torch.zeros((B, M), dtype=torch.bool),
        scalars=torch.zeros((B, 8), dtype=torch.float32),
    )
    tbl_stub = SimpleNamespace(initial_classes=torch.tensor([pdg_list.index(14), int(ucat["azcls"][40, 18].item())]))
    ident, _, sm, mem, mem_mask, _ = ctx("nu14_Ar40", tbl_stub, rows)

    # Composite group spanning slots 60..62 in the n=64 event (tests bit-62/63 safety in forward & sampling!)
    grp_rows = torch.tensor([0, 3], dtype=torch.long)
    grp_bits = range_mask64(torch.tensor([36, 60]), torch.tensor([39, 63]))
    k_mod.zero_grad(set_to_none=True)
    ctx.zero_grad(set_to_none=True)
    loss = k_mod.forward_nll(ident, sm, mem, mem_mask, group_rows=grp_rows, group_bits=grp_bits)
    assert bool(torch.isfinite(loss).all())
    loss.mean().backward()
    assert float(k_mod.step.weight.grad[40:64].abs().sum().item()) > 0.0
    assert float(k_mod.encoder.rank.weight.grad[40:64].abs().sum().item()) > 0.0

    # Sample with composite groups including slot 62 and verify < 1e-12 GeV 4-momentum closure!
    out = k_mod.sample_events_exact_closure(
        ident.detach(),
        sm,
        mem.detach(),
        mem_mask,
        masses,
        W,
        groups=[(0, 35, 3), (2, 50, 3), (3, 60, 3)],
        seed=6402,
    )
    assert float(out["closure_err"].max().item()) < 1e-12, f"4-momentum closure error: {out['closure_err']}"
    assert float(out["on_shell_err"].max().item()) < 1e-12, f"on-shell error: {out['on_shell_err']}"


def test_cap64_legacy_32slot_autopad_and_cap33_to_cap64_upcast_parity(monkeypatch):
    # 1. Legacy 32-slot H5 auto-padding to 63
    B = 5
    h5_32 = dict(
        final_p4=np.random.default_rng(1).normal(size=(B, 32, 4)).astype(np.float32),
        final_pdg=np.full((B, 32), 211, dtype=np.int32),
        final_mask=np.zeros((B, 32), dtype=bool),
        remnant_present=np.ones(B, dtype=bool),
    )
    h5_32["final_mask"][:, :10] = True
    h5_63, stats = pad_event_slots_to_cap(h5_32, 63, return_stats=True)
    assert stats["cap_out_of_scope"] == 0 and stats["src_slots"] == 32 and stats["target_slots"] == 63
    assert h5_63["final_p4"].shape == (B, 63, 4)
    assert np.array_equal(h5_63["final_p4"][:, :32], h5_32["final_p4"])
    assert np.all(h5_63["final_p4"][:, 32:] == 0.0)
    assert np.all(~h5_63["final_mask"][:, 32:])

    # 2. cap33 -> cap64 state-dict & EMA upcast parity (zero RNG draw, bitwise identical on short events!)
    ucat, _ = install_cpu_m2_env(monkeypatch)
    z33 = _TestZMap(n_worlds=2, zdim=16, ndial=4, seed=33)
    z64 = _TestZMap(n_worlds=2, zdim=16, ndial=4, seed=33)
    c33 = make_multichan_composition(ucat, z33, channels=["nu14_Ar40"], device="cpu", seed=5, small=True, slot_cap=33)
    k33 = _SyntheticK91V2Model(capacity=33)
    torch.manual_seed(55)
    c64 = make_multichan_composition(ucat, z64, channels=["nu14_Ar40"], device="cpu", seed=999, small=True, slot_cap=64)
    k64 = _SyntheticK91V2Model(capacity=33)
    install_k_model_slot_cap(k64, 64)

    # Load cap33 C state_dict into cap64 C with zero RNG consumption
    n0 = int(c33.pos.num_embeddings)
    rng_before = torch.get_rng_state()
    load_multichan_c_state_dict(c64, c33.state_dict())
    assert torch.equal(rng_before, torch.get_rng_state()), "Upcast must not draw from RNG"
    assert torch.equal(c64.pos.weight[:n0], c33.pos.weight)
    assert bool((c64.pos.weight[n0:] == 0).all())
    for name, p33 in c33.state_dict().items():
        if name != "pos.weight":
            assert torch.equal(c64.state_dict()[name], p33)

    # Also verify exact production-size 36 -> 67 -> 123 C pos.weight upcast chain
    pos36 = torch.randn(36, 16)
    up67 = upcast_slot_cap_state_dict({"pos.weight": pos36}, {"pos.weight": torch.zeros(67, 16)})["pos.weight"]
    assert torch.equal(up67[:36], pos36) and bool((up67[36:] == 0).all())
    up123 = upcast_slot_cap_state_dict({"pos.weight": up67}, {"pos.weight": torch.zeros(123, 16)})["pos.weight"]
    assert torch.equal(up123[:36], pos36) and bool((up123[36:] == 0).all())

    # Load cap33 K state_dict into cap64 K and verify BIT-IDENTICAL forward output on short events (M=12 <= 33)!
    k64_sd = upcast_slot_cap_state_dict(k33.state_dict(), k64.state_dict())
    k64.load_state_dict(k64_sd, strict=True)
    assert torch.equal(k64.step.weight[:33], k33.step.weight)
    assert bool((k64.step.weight[33:] == 0).all())
    assert torch.equal(k64.encoder.rank.weight[:33], k33.encoder.rank.weight)
    assert bool((k64.encoder.rank.weight[33:] == 0).all())

    ident = torch.randn(3, 12, 64)
    sm = torch.ones(3, 12, dtype=torch.bool)
    mem = torch.randn(3, 2, 64)
    mm = torch.ones(3, 2, dtype=torch.bool)
    l33 = k33.forward_nll(ident, sm, mem, mm)
    l64 = k64.forward_nll(ident, sm, mem, mm)
    assert torch.equal(l33, l64)

    # EMA shadow upcast parity
    net33 = nn.ModuleDict({"composition": c33, "kinematics": k33})
    net64 = nn.ModuleDict({"composition": c64, "kinematics": k64})
    ema33 = ParameterEMA(net33)
    ema64 = ParameterEMA(net64)
    ema64.load_state_dict(ema33.state_dict(), torch.device("cpu"))
    assert torch.equal(ema64.shadow["kinematics.step.weight"][:33], ema33.shadow["kinematics.step.weight"])
    assert bool((ema64.shadow["kinematics.step.weight"][33:] == 0).all())
    configure_c_slot_cap(DEFAULT_SLOT_CAP)


# ================================================================================================
# Bucket 3: slot_cap = 120 (S_MAX = 119, two-word 128-bit masks)
# ================================================================================================
def test_mask128_exact_parity_vs_python_ints_and_64bit_path():
    rng = random.Random(120001)
    # 1. Exact bit / low / range_mask / from_ints / to_ints / test / unpack / pack / popcount / lowest / shl
    test_bits = [0, 1, 31, 32, 61, 62, 63, 64, 65, 90, 118, 119, 126, 127]
    for b in test_bits:
        mb = mask128.bit(b)
        assert mask128.to_ints(mb) == (1 << b)
        assert int(mask128.popcount(mb).item()) == 1
        assert int(mask128.lowest(mb, 128).item()) == b
        assert bool(mask128.test(mb, b).item())
        assert not bool(mask128.test(mb, (b + 1) % 128).item())

    for k in (0, 1, 32, 62, 63, 64, 65, 119, 120, 127, 128):
        ml = mask128.low(k)
        assert mask128.to_ints(ml) == ((1 << k) - 1)
        assert int(mask128.popcount(ml).item()) == k

    # Vectorized random 128-bit ints (including bit 63 & bit 127 sign bits!)
    py_ints = [
        0,
        1 << 63,
        (1 << 64) - 1,
        (1 << 63) | (1 << 64),
        (1 << 119) | (1 << 63) | 1,
        (1 << 127) | (1 << 63),
        (1 << 128) - 1,
    ] + [rng.getrandbits(128) for _ in range(128)]
    m = mask128.from_ints(py_ints)
    assert mask128.to_ints(m) == py_ints
    assert mask128.any_(m).tolist() == [x != 0 for x in py_ints]
    assert mask128.popcount(m).tolist() == [x.bit_count() for x in py_ints]

    bm = mask128.unpack(m, 128)
    assert torch.equal(mask128.pack(bm), m)
    for idx, x in enumerate(py_ints[:20]):
        exp_low = (x & -x).bit_length() - 1 if x else 128
        assert int(mask128.lowest(m[idx], 128).item()) == exp_low

    # Left shift parity (scalar & tensor shifts across bit-63 carry boundary!)
    for sh in (0, 1, 7, 31, 63, 64, 65, 119, 127):
        shifted = mask128.shl(m, sh)
        exp = [(x << sh) & ((1 << 128) - 1) for x in py_ints]
        assert mask128.to_ints(shifted) == exp, f"shl failed for scalar shift={sh}"
    sh_vec = torch.tensor([rng.randint(0, 127) for _ in py_ints], dtype=torch.int64)
    shifted_v = mask128.shl(m, sh_vec)
    exp_v = [(x << int(s)) & ((1 << 128) - 1) for x, s in zip(py_ints, sh_vec.tolist())]
    assert mask128.to_ints(shifted_v) == exp_v

    # span_gaps parity across bit 63/64 boundary
    g_ints = [0, (1 << 62) | (1 << 65), (1 << 110) | (1 << 115) | (1 << 118), (1 << 5) | (1 << 119)]
    gm = mask128.from_ints(g_ints)
    f_, l_, gbits = mask128.span_gaps(gm, 120)
    assert f_.tolist() == [0, 62, 110, 5]
    assert l_.tolist() == [0, 65, 118, 119]
    assert mask128.to_ints(gbits) == [
        0,
        (1 << 63) | (1 << 64),
        ((1 << 119) - 1) & ~((1 << 110) - 1) & ~g_ints[2],
        ((1 << 120) - 1) & ~((1 << 5) - 1) & ~g_ints[3],
    ]

    # Bitwise parity with 64-bit path for n <= 62 (hi == 0)
    short_ints = [rng.getrandbits(62) for _ in range(64)]
    m64 = torch.tensor(short_ints, dtype=torch.int64)
    m128 = mask128.from_ints(short_ints)
    assert bool((m128[:, 1] == 0).all())
    assert torch.equal(m128[:, 0], m64)
    assert torch.equal(mask128.popcount(m128), popcount64(m64))
    f64, l64, g64 = span_gaps64(m64, 62)
    f128, l128, g128 = mask128.span_gaps(m128, 62)
    assert torch.equal(f64, f128) and torch.equal(l64, l128) and torch.equal(g64, g128[:, 0]) and bool((g128[:, 1] == 0).all())


def test_parse65_mask128_high_slot_and_legacy_64bit_parity(monkeypatch, tmp_path: Path):
    if str(S65_DIR) not in sys.path:
        monkeypatch.syspath_prepend(str(S65_DIR))
    import bld65
    import parse65

    try:
        # 1. Legacy 64-bit sidecar parity: 64-bit parse65 vs 128-bit parse65 (hi == 0)
        cand64 = dict(
            c_n=np.array([3, 2], dtype=np.int64),
            c_mask=np.array([[0b110, 0b1100, 0b110000], [0b11, 0b1100, 0]], dtype=np.int64),
            c_pi=np.array([[0.9, 0.9, 0.9], [0.8, 0.8, 0.0]], dtype=np.float32),
            c_s=np.array([[2.0, 3.0, 1.5], [1.0, 2.0, 0.0]], dtype=np.float64),
            c_level=np.array([[1, 1, 1], [1, 1, 0]], dtype=np.int8),
            c_inner=np.full((2, 3, 3), -1, dtype=np.int16),
        )
        seeds = np.array([12345, 67890], dtype=np.int64)
        install_k_data_slot_cap(33)
        t64, s64 = parse65.sample_groups(cand64, seeds)

        install_k_data_slot_cap(120)
        t128, s128 = parse65.sample_groups(cand64, seeds)
        assert t128.shape == (2, 6, 2) and s128.shape == (2, 6, 3, 2)
        assert np.array_equal(t128[..., 0], t64) and np.all(t128[..., 1] == 0)
        assert np.array_equal(s128[..., 0], s64) and np.all(s128[..., 1] == 0)

        # 2. High-slot candidates straddling slot 63/64 and slots 110..118!
        m_a = (1 << 62) | (1 << 63) | (1 << 64)
        m_b = (1 << 64) | (1 << 65)  # overlaps m_a at bit 64!
        m_c = (1 << 115) | (1 << 116) | (1 << 117)
        c_hi = mask128.from_ints([m_a, m_b, m_c]).numpy()[None]  # [1, 3, 2]
        cand128 = dict(
            c_n=np.array([3], dtype=np.int64),
            c_mask=c_hi,
            c_pi=np.array([[1.0, 1.0, 1.0]], dtype=np.float32),
            c_s=np.array([[5.0, 2.0, 4.0]], dtype=np.float64),
            c_level=np.array([[1, 1, 1]], dtype=np.int8),
            c_inner=np.full((1, 3, 3), -1, dtype=np.int16),
        )
        tops, _ = parse65.sample_groups(cand128, np.array([42], dtype=np.int64))
        got_ints = [mask128.to_int_np(tops[0, k]) for k in range(6) if mask128.to_int_np(tops[0, k])]
        # Must pick non-overlapping max-weight {m_a, m_c} ordered by first slot (62 < 115)!
        assert got_ints == [m_a, m_c]

        # 3. End-to-end bld65.Cand + bld65.with_parse on BOTH legacy 64-bit & 128-bit .npz sidecars!
        npz_leg = tmp_path / "legacy64.npz"
        np.savez(
            npz_leg,
            c_ptr=np.array([0, 2, 2], dtype=np.int64),
            c_mask=np.array([0b110, 0b11000], dtype=np.uint64),
            c_pi=np.array([1.0, 1.0], dtype=np.float32),
            c_s=np.array([2.0, 3.0], dtype=np.float32),
            c_level=np.array([1, 1], dtype=np.int8),
            c_inner=np.full((2, 3), -1, dtype=np.int16),
            row_H=np.array([0.2, 0.0], dtype=np.float32),
        )
        cand_obj = bld65.Cand(str(npz_leg), nrows=2, dev="cpu", base=100)
        assert not cand_obj.hi and cand_obj.H.shape == (2,)
        rows_g = cand_obj.gather(torch.tensor([0, 1], dtype=torch.long), width=4)
        assert rows_g["c65_mask"].shape == (2, 4, 2)
        parsed = bld65.with_parse(rows_g, code=7)
        assert parsed["g61_top"].shape == (2, 6, 2) and parsed["g61_sub"].shape == (2, 6, 3, 2)
        assert mask128.to_int_np(parsed["g61_top"][0, 0].numpy()) == 0b110
        assert mask128.to_int_np(parsed["g61_top"][0, 1].numpy()) == 0b11000

        npz_128 = tmp_path / "side128.npz"
        u_hi = mask128.from_ints([m_a, m_c]).numpy().view(np.uint64)
        np.savez(
            npz_128,
            c_ptr=np.array([0, 2], dtype=np.int64),
            c_mask=u_hi[:, 0],
            c_mask_hi=u_hi[:, 1],
            c_pi=np.array([1.0, 1.0], dtype=np.float32),
            c_s=np.array([5.0, 4.0], dtype=np.float32),
            c_level=np.array([1, 1], dtype=np.int8),
            c_inner=np.full((2, 3), -1, dtype=np.int16),
        )
        cand_obj_hi = bld65.Cand(str(npz_128), nrows=1, dev="cpu", base=200)
        assert cand_obj_hi.hi
        rows_hi = cand_obj_hi.gather(torch.tensor([0], dtype=torch.long), width=4)
        parsed_hi = bld65.with_parse(rows_hi, code=9)
        got_hi = [
            mask128.to_int_np(parsed_hi["g61_top"][0, k].numpy())
            for k in range(6)
            if mask128.to_int_np(parsed_hi["g61_top"][0, k].numpy())
        ]
        assert got_hi == [m_a, m_c]
    finally:
        install_k_data_slot_cap(33)


def test_cap120_two_level_completion_exact_parity_and_memory():
    native_dict, _ = _build_compact_test_catalog()
    q32 = torch.cat((native_dict["q"][native_dict["part"]], torch.tensor([[0, 0, 1, 0]], dtype=torch.long)), dim=0)
    m32 = torch.cat((native_dict["ref"][native_dict["part"]], torch.tensor([0.0], dtype=torch.float64)), dim=0)

    # 1. Exact bitwise FP64 parity against dense_completion_layers at S_MAX = 119 (default dtype=torch.float64!)
    b_rng, q_rng, l_rng = (-4, 119), (-8, 24), (-1, 1)
    dense = dense_completion_layers(q32, m32, 119, b_rng, q_rng, l_rng)
    tl_dict = build_two_level_completion_dict(
        q32, m32, 119, b_range=b_rng, q_range=q_rng, l_range=l_rng, build_sparse=True
    )
    assert tl_dict["Pinf"].dtype == torch.float64 and tl_dict["band"].dtype == torch.float64
    tl = TwoLevelCompletionTable(tl_dict, device="cpu")
    rng = random.Random(120119)
    js = [0, 31, 32, 0, 15] + [rng.randint(0, 32) for _ in range(400)]
    ss = [0, 1, 1, 119, 100] + [rng.randint(0, 119) for _ in range(400)]
    ys = [
        (0, 0, 0, 0),
        (0, 0, 1, 0),  # nu_e
        (0, 0, 1, 0),  # unreachable at j=32
        (95, 20, 0, 1),
        (80, 12, 0, 0),
    ] + [(rng.randint(*b_rng), rng.randint(*q_rng), rng.randint(*l_rng), rng.randint(*l_rng)) for _ in range(400)]
    j_t, s_t, y_t = torch.tensor(js), torch.tensor(ss), torch.tensor(ys)
    got = tl.value(j_t, s_t, y_t)
    ref = dense[j_t, s_t, y_t[:, 0] - b_rng[0], y_t[:, 1] - q_rng[0], y_t[:, 2] - l_rng[0], y_t[:, 3] - l_rng[0]]
    assert torch.equal(torch.isfinite(got), torch.isfinite(ref))
    fin = torch.isfinite(ref)
    assert float((got[fin] - ref[fin]).abs().max().item()) == 0.0
    assert torch.equal(got, ref)

    # 2. Full production cap-120 FP64 table (B [-8, 119], Q [-16, 72], L [-3, 3]) exact dtype & memory check (< 700 MB!)
    prod_tl = get_two_level_completion_table(q32, m32, slot_cap=120, device="cpu")
    assert prod_tl.Pinf.dtype == torch.float64 and prod_tl.band.dtype == torch.float64
    assert prod_tl.s_max == 119 and prod_tl.b_range == (-8, 119) and prod_tl.q_range == (-16, 72)
    mem_mb = prod_tl.memory_bytes(include_sparse=False) / 1e6
    assert mem_mb < 700.0, f"TwoLevelCompletionTable cap-120 FP64 memory too large: {mem_mb:.1f} MB"
    # Verify exact lookup for 115-particle high-baryon / nu_e states
    assert float(prod_tl.value(torch.tensor([31]), torch.tensor([1]), torch.tensor([[0, 0, 1, 0]])).item()) == 0.0
    assert math.isfinite(float(prod_tl.value(torch.tensor([0]), torch.tensor([115]), torch.tensor([[100, 50, 0, 1]])).item()))


def test_cap120_c_forward_backward_sampling_on_65_to_115_particle_events(monkeypatch):
    ucat, _ = install_cpu_m2_env(monkeypatch)
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=120)
    c120 = make_multichan_composition(
        ucat,
        zmap,
        channels=["nu14_Ar40", "nu12_Ar40"],
        device="cpu",
        seed=19,
        small=True,
        rate_head=True,
        slot_cap=120,
    )
    assert c120.slot_cap == 120
    assert c120.pos.num_embeddings == 123
    assert c120.reactions["nu14_Ar40"].slots == 119
    assert c120.reactions["nu14_Ar40"].two_level is c120.reactions["nu12_Ar40"].two_level

    # 65, 85, 100, 115 final particles (including a 115-particle event!)
    rows = _make_high_mult_c_rows(ucat, c120.reactions["nu14_Ar40"], [65, 85, 100, 115], slot_cap=120)
    lists, n, _, _ = targets_from_rows_multichan(rows, c120.reactions["nu14_Ar40"])
    assert lists.shape == (4, 119)
    assert n.tolist() == [65, 85, 100, 115]

    c120.zero_grad(set_to_none=True)
    nll, info = c120.fast_score_channel("nu14_Ar40", rows)
    assert not bool(info["masked_truth"].any()), "65-115 particle events should be 100% valid at cap=120"
    assert bool(torch.isfinite(nll).all())
    nll.mean().backward()
    assert c120.pos.weight.grad is not None
    assert float(c120.pos.weight.grad[65:118].abs().sum().item()) > 0.0

    # Sample at cap=120 and check exact ledger conservation!
    import topo76

    init = topo76.init_features({k: v[:2] for k, v in rows.items()})
    for k in ("zp_world", "zp_dial", "zp_free"):
        init[k] = rows[k][:2]
    gen = torch.Generator(device="cpu").manual_seed(12001)
    with c120.reaction("nu14_Ar40") as tbl:
        samp = c120.sample(init, gen, free_s=False)
        assert not bool(samp["dead"].any())
        assert samp["classes"].shape[1] == 120
        for b in range(2):
            nb = int(samp["n"][b].item())
            assert 2 <= nb <= 120
            assert ucat["q"][samp["classes"][b, :nb]].sum(dim=0).tolist() == list(tbl.INIT)
    configure_c_slot_cap(DEFAULT_SLOT_CAP)


def test_cap120_k91_v2_forward_backward_sampling_and_4momentum_closure_65_to_115_particles(monkeypatch):
    _, ucat = _build_compact_test_catalog()
    ctx = MultiKinematicsContext(ucat, width=64, heads=4, layers=2)
    k_mod = _SyntheticK91V2Model(capacity=33, ctx_width=64, hidden=64, zdim=16)
    install_k_model_slot_cap(k_mod, 120)
    assert isinstance(k_mod, K128V2)
    assert k_mod.step.num_embeddings == 120
    assert k_mod.encoder.rank.num_embeddings == 120

    # Verify fail-closed guards on unsupported 64-bit-only features at cap=120
    with pytest.raises(NotImplementedError):
        k_mod._draw_pattern()
    bad_ch62 = _SyntheticK91V2Model(capacity=33)
    bad_ch62.ch62_on = True
    with pytest.raises(NotImplementedError):
        install_k_model_slot_cap(bad_ch62, 120)
    bad_cl = _SyntheticK91V2Model(capacity=33)
    bad_cl.clusters = True
    with pytest.raises(NotImplementedError):
        install_k_model_slot_cap(bad_cl, 120)

    # Verify K128V2._group_rest91 exact parity against Python arbitrary-precision int across bit 63/64 & slot 115!
    fake_geo59 = types.ModuleType("geo59")
    fake_geo59.bits_to_mask = mask128.bits_to_mask
    fake_gg91 = types.ModuleType("groupgeom91")
    fake_gg91.bit_counts = lambda m, rows, bits, M, GO: (
        ((m[rows, :M] > 0) & GO.bits_to_mask(bits, M)).sum(1),
        ((m[rows, :M] == 0) & GO.bits_to_mask(bits, M)).sum(1),
    )
    monkeypatch.setitem(sys.modules, "geo59", fake_geo59)
    monkeypatch.setitem(sys.modules, "groupgeom91", fake_gg91)

    B_g, M_g = 2, 120
    md_g = torch.zeros((B_g, M_g), dtype=torch.float64)
    md_g[:, ::2] = 0.14  # even slots massive, odd slots massless
    R_g = mask128.zeros((B_g, 6), "cpu")
    R_g[0, 0] = mask128.from_ints((1 << 62) | (1 << 63) | (1 << 64) | (1 << 65))
    R_g[1, 0] = mask128.from_ints((1 << 108) | (1 << 109) | (1 << 110) | (1 << 111))
    act_g = torch.zeros((B_g, 6), dtype=torch.bool)
    act_g[:, 0] = True
    k_mod._c59 = dict(
        M=M_g,
        md=md_g,
        R=R_g,
        act=act_g,
        n=torch.tensor([116, 120], dtype=torch.long),
        var_dep91=torch.tensor([True, False], dtype=torch.bool),
    )
    rows_g = torch.tensor([0, 1], dtype=torch.long)
    # Row 0: dep=True (rest = suffix(63..114) & ~claimed & ~used), Row 1: dep=False (inside group 108..111 at j=108)
    km, k0, vd = k_mod._group_rest91(
        rows_g,
        j=62,
        xbits=mask128.from_ints([(1 << 62) | (1 << 63), 0]),
        dep=torch.tensor([True, False]),
        m_dep=torch.tensor([36.0, 0.0], dtype=torch.float64),
    )
    # Exact Python int check for row 0:
    suf0 = ((1 << 115) - 1) & ~((1 << 63) - 1)
    clm0 = (1 << 62) | (1 << 63) | (1 << 64) | (1 << 65)
    used0 = (1 << 62) | (1 << 63)
    rest0 = (suf0 & ~clm0) & ~used0
    exp_km0 = sum(1 for i in range(M_g) if ((rest0 >> i) & 1) and (i % 2 == 0)) + 1  # +1 for m_dep > 0
    exp_k00 = sum(1 for i in range(M_g) if ((rest0 >> i) & 1) and (i % 2 == 1))
    assert int(km[0].item()) == exp_km0 and int(k0[0].item()) == exp_k00 and bool(vd[0].item())
    # Regression test: len(rows) == 2 with 1-D int64 xbits = zeros_like(rows) (as passed by Sampler91._c59_draw_split).
    z_xb = torch.zeros_like(rows_g)
    assert mask128.w2(z_xb, batch_ndim=1).shape == (2, 2)
    km_z, k0_z, vd_z = k_mod._group_rest91(
        rows_g,
        j=62,
        xbits=z_xb,
        dep=torch.tensor([True, False]),
        m_dep=torch.tensor([36.0, 0.0], dtype=torch.float64),
    )
    assert km_z.shape == (2,) and k0_z.shape == (2,) and vd_z.shape == (2,)

    # Full forward/backward + exact 4-momentum closure sampling on 65, 85, 105, 115-particle DIS/heavy-nucleus events!
    counts = [65, 85, 105, 115]
    B, M = len(counts), 120
    pdg_list = ucat["pdg"].tolist()
    i_mu, i_p, i_pi0, i_gam = pdg_list.index(13), pdg_list.index(2212), pdg_list.index(111), pdg_list.index(22)
    i_ar39 = int(ucat["azcls"][39, 18].item())
    mt = float(TARGET_INFO[ARGON].mass)
    e_nu = torch.full((B,), 45.0, dtype=torch.float64)
    W = (mt * mt + 2.0 * mt * e_nu).sqrt()

    classes = torch.zeros((B, M), dtype=torch.long)
    slot_mask = torch.zeros((B, M), dtype=torch.bool)
    masses = torch.zeros((B, M), dtype=torch.float64)
    for b, n_ord in enumerate(counts):
        seq = [i_mu, i_p] + [i_pi0] * 25 + [i_gam] * (n_ord - 27) + [i_ar39]
        nt = len(seq)
        classes[b, :nt] = torch.tensor(seq, dtype=torch.long)
        slot_mask[b, :nt] = True
        masses[b, :nt] = ucat["ref"][classes[b, :nt]]

    ip4 = torch.zeros((B, 2, 4), dtype=torch.float64)
    ip4[:, 0, 0] = e_nu
    ip4[:, 0, 3] = e_nu
    ip4[:, 1, 0] = mt
    rows = dict(
        initial_pdg=torch.tensor([[14, ARGON]] * B, dtype=torch.long),
        initial_p4=ip4,
        initial_masses=torch.tensor([[0.0, mt]] * B, dtype=torch.float32),
        initial_mask=torch.ones((B, 2), dtype=torch.bool),
        classes=classes,
        slot_mask=slot_mask,
        modes=torch.zeros((B, M), dtype=torch.long),
        fixed_mass=masses.float(),
        variable=torch.zeros((B, M), dtype=torch.bool),
        scalars=torch.zeros((B, 8), dtype=torch.float32),
    )
    tbl_stub = SimpleNamespace(initial_classes=torch.tensor([pdg_list.index(14), int(ucat["azcls"][40, 18].item())]))
    ident, _, sm, mem, mem_mask, _ = ctx("nu14_Ar40", tbl_stub, rows)

    # Groups straddling bit 63/64 AND above slot 100!
    grp_rows = torch.tensor([0, 2, 3], dtype=torch.long)
    grp_bits = mask128.range_mask(torch.tensor([61, 80, 108]), torch.tensor([65, 84, 113]))
    k_mod.zero_grad(set_to_none=True)
    ctx.zero_grad(set_to_none=True)
    loss = k_mod.forward_nll(ident, sm, mem, mem_mask, group_rows=grp_rows, group_bits=grp_bits)
    assert bool(torch.isfinite(loss).all())
    loss.mean().backward()
    assert float(k_mod.step.weight.grad[65:116].abs().sum().item()) > 0.0
    assert float(k_mod.encoder.rank.weight.grad[65:116].abs().sum().item()) > 0.0

    out = k_mod.sample_events_exact_closure(
        ident.detach(),
        sm,
        mem.detach(),
        mem_mask,
        masses,
        W,
        groups=[(0, 61, 4), (1, 70, 3), (2, 95, 4), (3, 108, 5)],
        seed=12002,
    )
    assert float(out["closure_err"].max().item()) < 1e-12, f"cap-120 4-momentum closure err: {out['closure_err']}"
    assert float(out["on_shell_err"].max().item()) < 1e-12, f"cap-120 on-shell err: {out['on_shell_err']}"


def test_cap120_legacy_autopad_upcast_chains_and_cap_out_of_scope(tmp_path: Path):
    # 1. Legacy 32-slot H5 auto-padding to 119
    B = 4
    h5_32 = dict(
        final_p4=np.ones((B, 32, 4), dtype=np.float32),
        final_pdg=np.full((B, 32), 22, dtype=np.int32),
        final_mask=np.zeros((B, 32), dtype=bool),
        remnant_present=np.ones(B, dtype=bool),
    )
    h5_32["final_mask"][:, :15] = True
    h5_119, st119 = pad_event_slots_to_cap(h5_32, 119, return_stats=True)
    assert st119["cap_out_of_scope"] == 0 and h5_119["final_p4"].shape == (B, 119, 4)
    assert np.array_equal(h5_119["final_p4"][:, :32], h5_32["final_p4"])
    assert np.all(h5_119["final_p4"][:, 32:] == 0.0)

    # 2. cap33 -> cap120 AND cap64 -> cap120 upcast chains + fail-closed downcast!
    k33 = _SyntheticK91V2Model(capacity=33)
    k64 = _SyntheticK91V2Model(capacity=33)
    install_k_model_slot_cap(k64, 64)
    k120_from33 = _SyntheticK91V2Model(capacity=33)
    install_k_model_slot_cap(k120_from33, 120)
    k120_from64 = _SyntheticK91V2Model(capacity=33)
    install_k_model_slot_cap(k120_from64, 120)

    k64.load_state_dict(upcast_slot_cap_state_dict(k33.state_dict(), k64.state_dict()), strict=True)
    k120_from33.load_state_dict(upcast_slot_cap_state_dict(k33.state_dict(), k120_from33.state_dict()), strict=True)
    k120_from64.load_state_dict(upcast_slot_cap_state_dict(k64.state_dict(), k120_from64.state_dict()), strict=True)

    # Transitivity: (33 -> 120) == (33 -> 64 -> 120) bit-for-bit!
    for key, v in k120_from33.state_dict().items():
        assert torch.equal(v, k120_from64.state_dict()[key]), f"Transitivity mismatch at {key}"
    # Bitwise parity on short events (M=16) across cap 33, 64, 120!
    ident, sm, mem, mm = torch.randn(3, 16, 64), torch.ones(3, 16, dtype=torch.bool), torch.randn(3, 2, 64), torch.ones(3, 2, dtype=torch.bool)
    l33 = k33.forward_nll(ident, sm, mem, mm)
    l64 = k64.forward_nll(ident, sm, mem, mm)
    l120 = k120_from33.forward_nll(ident, sm, mem, mm)
    assert torch.equal(l33, l64) and torch.equal(l33, l120)

    # Fail-closed on downcast (120 -> 64 and 64 -> 33)!
    with pytest.raises(ValueError, match="Cannot downcast"):
        upcast_slot_cap_state_dict(k120_from33.state_dict(), k64.state_dict())
    with pytest.raises(ValueError, match="Cannot downcast"):
        upcast_slot_cap_state_dict(k64.state_dict(), k33.state_dict())

    # 3. cap_out_of_scope accounting on a real 120-slot HDF5 v2 shard (mixed multiplicities)!
    # Multiplicities: 10, 32 (ok cap33), 33 (+rem=34 -> OOS cap33), 63 (+rem=64 -> ok cap64),
    #                 64 (+rem=65 -> OOS cap64), 95, 119 (+rem=120 -> ok cap120), 120 (+rem=121 -> OOS cap120!)
    mults = [10, 32, 33, 63, 64, 95, 119, 120]
    N = len(mults)
    h5_path = tmp_path / "high_e_120slot.h5"
    fmask = np.zeros((N, 120), dtype=bool)
    fpdg = np.zeros((N, 120), dtype=np.int32)
    for i, m_i in enumerate(mults):
        fmask[i, :m_i] = True
        fpdg[i, :m_i] = 211
    with h5py.File(h5_path, "w") as f:
        g = f.create_group("train")
        g.create_dataset("initial_pdg", data=np.tile(np.array([14, ARGON], dtype=np.int32), (N, 1)))
        ip4 = np.zeros((N, 2, 4), dtype=np.float32)
        ip4[:, 0, 0] = 25.0
        ip4[:, 0, 3] = 25.0
        g.create_dataset("initial_p4", data=ip4)
        g.create_dataset("final_pdg", data=fpdg)
        g.create_dataset("final_mask", data=fmask)
        g.create_dataset("remnant_present", data=np.ones(N, dtype=bool))
        g.create_dataset("remnant_Z", data=np.full(N, 18, dtype=np.int32))

    # Direct count_cap_out_of_scope checks
    _, oos33 = count_cap_out_of_scope({"final_mask": fmask, "remnant_present": np.ones(N, dtype=bool)}, 33)
    _, oos64 = count_cap_out_of_scope({"final_mask": fmask, "remnant_present": np.ones(N, dtype=bool)}, 64)
    _, oos120 = count_cap_out_of_scope({"final_mask": fmask, "remnant_present": np.ones(N, dtype=bool)}, 120)
    assert oos33 == 6  # mults 33, 63, 64, 95, 119, 120
    assert oos64 == 4  # mults 64, 95, 119, 120
    assert oos120 == 1  # mult 120 (+ remnant = 121 > 120)

    # _filter_rows_for_channel_and_forbidden direct HDF5 verification!
    idx33, forb33, c_oos33 = _filter_rows_for_channel_and_forbidden(
        str(h5_path), "train", 0, N, 14, ARGON, e_lo=0.11, e_hi=50.0, slot_cap=33, allow_high_e_beyond_9_gev=True, return_cap_stats=True
    )
    idx64, forb64, c_oos64 = _filter_rows_for_channel_and_forbidden(
        str(h5_path), "train", 0, N, 14, ARGON, e_lo=0.11, e_hi=50.0, slot_cap=64, allow_high_e_beyond_9_gev=True, return_cap_stats=True
    )
    idx120, forb120, c_oos120 = _filter_rows_for_channel_and_forbidden(
        str(h5_path), "train", 0, N, 14, ARGON, e_lo=0.11, e_hi=50.0, slot_cap=120, allow_high_e_beyond_9_gev=True, return_cap_stats=True
    )
    assert forb33 == forb64 == forb120 == 0
    assert idx33.tolist() == [0, 1] and c_oos33 == 6
    assert idx64.tolist() == [0, 1, 2, 3] and c_oos64 == 4
    assert idx120.tolist() == [0, 1, 2, 3, 4, 5, 6] and c_oos120 == 1

    # pad_event_slots_to_cap on 120-slot shard trimmed to 63 (drop_out_of_scope=True)
    h5_120_dict = dict(final_mask=fmask, final_pdg=fpdg, remnant_present=np.ones(N, dtype=bool))
    trimmed, st_tr = pad_event_slots_to_cap(h5_120_dict, 63, drop_out_of_scope=True, return_stats=True)
    assert st_tr["cap_out_of_scope"] == 4 and st_tr["rows_out"] == 4 and trimmed["final_mask"].shape == (4, 63)
    with pytest.raises(ValueError, match="exceeding target_slots=63"):
        pad_event_slots_to_cap(h5_120_dict, 63, drop_out_of_scope=False)


def test_ragged_table_edges_and_trainer_validation_contracts():
    # 1. patch_fastsc_stream length edges & RaggedTable M width enforcement
    class _MiniRagged:
        def __init__(self, d, dev, M=33, props=None):
            self.M = M
            self.dev = dev
            self.n = d["n"].long()

    fs_stub = SimpleNamespace(EDGES=(4, 6, 9, 14, 21, 33), RaggedTable=_MiniRagged)
    patch_fastsc_stream(fs_stub, 64)
    assert fs_stub.EDGES == (4, 6, 9, 14, 21, 33, 48, 64)
    t64 = fs_stub.RaggedTable({"n": torch.tensor([10, 58])}, "cpu")
    assert t64.M == 64
    with pytest.raises(ValueError, match="slot_cap=64"):
        fs_stub.RaggedTable({"n": torch.tensor([10, 70])}, "cpu")

    patch_fastsc_stream(fs_stub, 120)
    assert fs_stub.EDGES == (4, 6, 9, 14, 21, 33, 48, 64, 90, 120)
    t120 = fs_stub.RaggedTable({"n": torch.tensor([10, 115])}, "cpu")
    assert t120.M == 120

    patch_fastsc_stream(fs_stub, 33)
    assert fs_stub.EDGES == (4, 6, 9, 14, 21, 33)
    t33 = fs_stub.RaggedTable({"n": torch.tensor([10, 32])}, "cpu")
    assert t33.M == 33

    # 2. build_sampled_rows_multichan respects tbl.slot_cap cleanly
    _, ucat = _build_compact_test_catalog()
    pdg_l = ucat["pdg"].tolist()
    tbl64 = SimpleNamespace(
        slot_cap=64,
        free=False,
        allow_null_residual=False,
        dev=torch.device("cpu"),
        energy=lambda w: torch.full_like(w, 2.0),
        continuum_floor=lambda c, e: torch.zeros(c.shape, dtype=torch.float64),
    )
    before = dict(
        W=torch.tensor([39.0], dtype=torch.float64),
        classes=torch.zeros((1, 64), dtype=torch.long),
        modes=torch.zeros((1, 64), dtype=torch.long),
        p=torch.zeros((1, 64, 4), dtype=torch.float32),
    )
    top_out = dict(
        classes=torch.tensor([[pdg_l.index(13), pdg_l.index(2212)] + [pdg_l.index(22)] * 42 + [int(ucat["azcls"][39, 18].item())] + [-1] * 19]),
        n=torch.tensor([45], dtype=torch.long),
        mode=torch.tensor([0], dtype=torch.long),
    )
    sampled_rows = build_sampled_rows_multichan(tbl64, ucat, "nu14_Ar40", before, top_out)
    assert sampled_rows["slot_mask"].shape == (1, 64)
    assert int(sampled_rows["slot_mask"].sum().item()) == 45

    # 3. resolve_validation_contract reads contract.slot_cap (defaulting legacy checkpoints to 33)
    import importlib.util

    spec = importlib.util.spec_from_file_location("val_m2_mod", REPO_ROOT / "scripts/validate_m2_multichan_physics.py")
    assert spec is not None and spec.loader is not None
    val_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(val_mod)
    reg = {"e_lo": 0.11, "e_hi": 9.0}
    assert val_mod.resolve_validation_contract({"contract": {}, "model": {}}, reg)["slot_cap"] == 33
    assert val_mod.resolve_validation_contract({"contract": {"slot_cap": 64}, "model": {}}, reg)["slot_cap"] == 64
    assert val_mod.resolve_validation_contract({"contract": {"slot_cap": 120}, "model": {}}, reg)["slot_cap"] == 120

    # 4. load_multichan_network_state_dict upcasts cap33 -> cap120 cleanly + zero-RNG _extend_embedding_zero_pad
    c_s = nn.Module()
    c_s.pos = nn.Embedding(36, 16)
    c_t = nn.Module()
    c_t.pos = nn.Embedding(123, 16)
    k_s = _SyntheticK91V2Model(capacity=33)
    k_t = _SyntheticK91V2Model(capacity=33)
    install_k_model_slot_cap(k_t, 120)
    net_s = nn.ModuleDict({"composition": c_s, "kinematics": k_s})
    net_t = nn.ModuleDict({"composition": c_t, "kinematics": k_t})
    load_multichan_network_state_dict(net_t, net_s.state_dict())
    assert torch.equal(c_t.pos.weight[:36], c_s.pos.weight) and bool((c_t.pos.weight[36:] == 0).all())
    assert torch.equal(k_t.step.weight[:33], k_s.step.weight) and bool((k_t.step.weight[33:] == 0).all())

    # Verify extend_c_capacity / extend_k_capacity never call nn.Embedding.reset_parameters (0 CPU/CUDA RNG draw!)
    from nutmeg.m2.slot_cap import _extend_embedding_zero_pad

    orig_reset = nn.Embedding.reset_parameters

    def _forbid_reset(self):
        raise AssertionError("reset_parameters must never be called during zero-pad capacity extension")

    nn.Embedding.reset_parameters = _forbid_reset  # type: ignore[method-assign]
    try:
        emb0 = nn.Embedding(33, 8, padding_idx=0, _weight=torch.randn(33, 8))
        emb0.weight.requires_grad_(True)
        emb1 = _extend_embedding_zero_pad(emb0, 120)
        assert emb1.num_embeddings == 120 and emb1.padding_idx == 0 and emb1.weight.requires_grad
        assert torch.equal(emb1.weight[:33], emb0.weight) and bool((emb1.weight[33:] == 0).all())
    finally:
        nn.Embedding.reset_parameters = orig_reset  # type: ignore[method-assign]

    # Unused imports check guard
    _ = (CARBON, PROTON, extend_c_capacity, extend_k_capacity, upcast_ema_state_dict)


def _make_stub_zp_modules(monkeypatch):
    """Build lightweight zp.build_world & zp.build_open stubs matching real stock-catalog / E_MAX=9.0 contracts."""

    class _FakeTable:
        def encode_pdg(self, pdg: int) -> int:
            return int(abs(pdg)) + 100

    class _FakeSupport:
        projectile_pdg = 14
        target_pdg = ARGON
        A = 40
        mass = float(TARGET_INFO[ARGON].mass)

        def validate_initial(self, raw):
            return None

    class _FakeCatalog:
        """Stock FullEventCMCatalog intentionally WITHOUT ``open_legacy_count``."""

        def __init__(self, pdgs, roles, *, with_open_legacy_count: int | None = None):
            n = len(pdgs)
            self.pdg = torch.tensor(pdgs, dtype=torch.long)
            self.role = torch.tensor(roles, dtype=torch.long)
            self.reference_mass = torch.zeros(n, dtype=torch.float64)
            self.properties = torch.zeros((n, 6), dtype=torch.float32)
            self.species_id = torch.arange(n, dtype=torch.long)
            self.quantum = torch.zeros((n, 5), dtype=torch.long)
            self.mode_value = torch.zeros((n, 2), dtype=torch.float64)
            self.mode_variable = torch.zeros((n, 2), dtype=torch.bool)
            self.mode_valid = torch.ones((n, 2), dtype=torch.bool)
            self.identity_key = torch.arange(n, dtype=torch.long)
            self.index = {(int(p), int(r)): i for i, (p, r) in enumerate(zip(pdgs, roles)) if i > 0}
            self.entries = [dict(pdg=int(p), role=int(r)) for p, r in zip(pdgs, roles)]
            self.mode_kinds = [["fixed"] for _ in pdgs]
            self.table = _FakeTable()
            self.nuclear_support = _FakeSupport()
            if with_open_legacy_count is not None:
                self.open_legacy_count = int(with_open_legacy_count)

    class _FakeTargetPreparer:
        def __init__(self, catalog, capacity, factorization, device="cpu"):
            self.catalog = catalog
            self.capacity = int(capacity)
            self.factorization = factorization
            self.device = device

    class _FakeTrackingPreparer:
        """Mirrors zp/build_open.py:196 — unconditionally reads ``catalog.open_legacy_count``."""

        def __init__(self, catalog, capacity, factorization, device="cpu"):
            self._tp = _FakeTargetPreparer(catalog, capacity, factorization, device=device)
            self.catalog = catalog
            self.capacity = int(capacity)
            self.L = catalog.open_legacy_count  # raises AttributeError on stock FullEventCMCatalog!

    class _FakeModelView:
        def __init__(self, m, catalog):
            self._m = m
            self.catalog = catalog

        def __getattr__(self, k):
            return getattr(self._m, k)

    # Stock catalog: 0=pad, 1=mu-(13), 2=p(2212), 3=nu_ebar(-12), 4=Ar39(1000180390, role=2)
    stock_pdgs = [0, 13, 2212, -12, 1000180390]
    stock_roles = [0, 0, 0, 0, 2]
    stock_cat = _FakeCatalog(stock_pdgs, stock_roles)
    assert not hasattr(stock_cat, "open_legacy_count")
    stock_cat.properties[3, 4] = -1.0
    stock_cat.quantum[3, 2] = -3

    fake_model = SimpleNamespace(
        catalog=stock_cat,
        capacity=33,
        topology_factorization="stock_fact",
        energy_bounds=(0.2, 8.999999),
    )

    class _FakeBank:
        def __init__(self, path, split, weight_dataset="metadata/wght"):
            self.path = path
            self.split = split
            self.weight_dataset = weight_dataset
            with h5py.File(path, "r") as f:
                self.rows = int(len(f[split]["initial_p4"]))

        def read(self, ids):
            ids_np = np.asarray(ids, dtype=np.int64)
            with h5py.File(self.path, "r") as f:
                g = f[self.split]
                n_sel = len(ids_np)
                imask = (
                    torch.from_numpy(g["initial_mask"][:][ids_np]).bool()
                    if "initial_mask" in g
                    else torch.ones((n_sel, 2), dtype=torch.bool)
                )
                return dict(
                    initial_pdg=torch.from_numpy(g["initial_pdg"][:][ids_np]).long(),
                    initial_p4=torch.from_numpy(g["initial_p4"][:][ids_np]).double(),
                    initial_mask=imask,
                    projectile_index=torch.zeros(n_sel, dtype=torch.long),
                    final_pdg=torch.from_numpy(g["final_pdg"][:][ids_np]).long(),
                    slot_mask=torch.from_numpy(g["final_mask"][:][ids_np]).bool(),
                    remnant_A=torch.from_numpy(g["remnant_A"][:][ids_np]).long(),
                    remnant_Z=torch.from_numpy(g["remnant_Z"][:][ids_np]).long(),
                    remnant_present=torch.from_numpy(g["remnant_present"][:][ids_np]).bool(),
                    source_row_id=torch.from_numpy(ids_np).long(),
                )

    def _convert_rows(E, raw, stats):
        # Mirror real Pass 1 vs Pass 2: stock catalog (no open_legacy_count) drops open remnant Cl38 (A=38, Z=17)!
        is_ext = hasattr(E["tp"].catalog, "open_legacy_count")
        if not is_ext:
            is_open_cl38 = (raw["remnant_A"] == 38) & (raw["remnant_Z"] == 17) & raw["remnant_present"]
            keep_mask = ~is_open_cl38
            if not bool(keep_mask.any()):
                return None
            raw = {k: (v[keep_mask] if torch.is_tensor(v) and v.ndim > 0 and len(v) == len(keep_mask) else v) for k, v in raw.items()}
        cap = int(E["tp"].capacity)
        B = int(len(raw["initial_p4"]))
        n_f = raw["slot_mask"].sum(1).long()
        n_tot = (n_f + raw["remnant_present"].long()).clamp_max(cap)
        ar = torch.arange(cap)[None]
        sm = ar < n_tot[:, None]
        cls = torch.zeros((B, cap), dtype=torch.int16)
        cls[:, 0] = 1
        return dict(
            initial_p4=raw["initial_p4"].clone(),
            classes=cls,
            modes=torch.zeros((B, cap), dtype=torch.int16),
            fixed_mass=torch.zeros((B, cap), dtype=torch.float32),
            fixed_mass64=torch.zeros((B, cap), dtype=torch.float64),
            mass_lower=torch.zeros((B, cap), dtype=torch.float64),
            reference=torch.zeros((B, cap), dtype=torch.float64),
            variable=torch.zeros((B, cap), dtype=torch.bool),
            slot_mask=sm,
            scalars=torch.zeros((B, 8), dtype=torch.float32),
            weight=torch.ones(B, dtype=torch.float32),
            p=torch.zeros((B, cap, 4), dtype=torch.float32),
            W=torch.full((B,), 40.0, dtype=torch.float64),
            source_row_id=raw["source_row_id"].clone(),
        )

    E_base = dict(
        m=fake_model,
        tp=_FakeTargetPreparer(stock_cat, 33, "stock_fact"),
        Bank=_FakeBank,
        banks={},
    )
    A_mod = SimpleNamespace(
        E_MAX=9.0,
        env=lambda dev="cpu": E_base,
        _build_targets_safe=lambda E, raw: (None, np.arange(0), 0),
        convert_rows=_convert_rows,
    )

    def _extend_catalog(stock, open_cat):
        # Appends one open remnant Cl38 (1000170380, role=2) at index 5 and sets open_legacy_count=5.
        pdgs = stock.pdg.tolist() + [1000170380]
        roles = stock.role.tolist() + [2]
        return _FakeCatalog(pdgs, roles, with_open_legacy_count=len(stock.pdg))

    def _open_env(open_cat=None):
        ext_c = _extend_catalog(stock_cat, open_cat)
        tp_e = _FakeTrackingPreparer(ext_c, fake_model.capacity, fake_model.topology_factorization)
        return E_base, dict(E_base, tp=tp_e, m=_FakeModelView(fake_model, ext_c))

    def _bw_make_rows(
        path,
        world_tag,
        weight_col="metadata/wght",
        start=0,
        stop=None,
        rows_idx=None,
        harmonise=(),
        split="train",
        e0_col=False,
        **kw,
    ):
        """Mirrors zp/build_world.py:93,142: filters energy < A.E_MAX (9.0) and asserts max_E0 < 9.0."""
        E = A_mod.env("cpu")
        key = (path, weight_col, split)
        if key not in E["banks"]:
            E["banks"][key] = E["Bank"](path, split, weight_dataset=weight_col)
        bank = E["banks"][key]
        idx_all = np.arange(start, bank.rows if stop is None else stop) if rows_idx is None else np.asarray(rows_idx)
        with h5py.File(path, "r") as f:
            g = f[split]
            energy = g["initial_p4"][:, 0, 0][idx_all]
            wraw = g[weight_col][:][idx_all] if weight_col else np.ones(len(idx_all))
        lo, hi = E["m"].energy_bounds
        keep = np.isfinite(energy) & (energy >= lo) & (energy <= hi) & (energy < A_mod.E_MAX)
        stats = dict(rows_in=int(len(idx_all)), energy_kept=int(keep.sum()), used_bw_make_rows=True)
        sel = idx_all[keep]
        if not len(sel):
            stats.update(rows_out=0)
            return None, stats
        raw = bank.read(sel)
        E["m"].catalog.nuclear_support.validate_initial(raw)
        t = A_mod.convert_rows(E, raw, stats)
        if t is None:
            stats.update(rows_out=0)
            return None, stats
        pos = {int(r): i for i, r in enumerate(sel.tolist())}
        wsel = wraw[keep]
        esel = energy[keep]
        t["zp_raw_weight"] = torch.tensor([float(wsel[pos[int(r)]]) for r in t["source_row_id"].tolist()], dtype=torch.float64)
        if e0_col:
            t["zp_E0"] = torch.tensor([float(esel[pos[int(r)]]) for r in t["source_row_id"].tolist()], dtype=torch.float64)
        e0 = t["initial_p4"][:, 0, 0]
        stats.update(rows_out=len(e0), max_E0=float(e0.max()), rows_9_10=int(((e0 >= 9.0) & (e0 < 10.0)).sum()))
        assert stats["rows_9_10"] == 0 and stats["max_E0"] < 9.0, "energy exclusion violated"
        return t, stats

    bw_mod = types.ModuleType("zp.build_world")
    bw_mod._ar = lambda: A_mod
    bw_mod.catalog_pdgs = lambda E: set(int(x) for x in E["m"].catalog.pdg.tolist())
    bw_mod._targets_skip = lambda A, stats: A._build_targets_safe
    bw_mod._harmonise = lambda raw, rules, seed, stats, E: raw
    bw_mod._skip_unknown = lambda raw, known, stats: raw
    bw_mod.make_rows = _bw_make_rows

    bo_mod = types.ModuleType("zp.build_open")
    bo_mod._preparer_cls = lambda: _FakeTargetPreparer
    bo_mod._TrackingPreparer = _FakeTrackingPreparer
    bo_mod.ModelView = _FakeModelView
    bo_mod.extend_catalog = _extend_catalog
    bo_mod.open_env = _open_env

    zp_pkg = types.ModuleType("zp")
    zp_pkg.build_world = bw_mod
    zp_pkg.build_open = bo_mod

    monkeypatch.setitem(sys.modules, "zp", zp_pkg)
    monkeypatch.setitem(sys.modules, "zp.build_world", bw_mod)
    monkeypatch.setitem(sys.modules, "zp.build_open", bo_mod)
    _EXT_ENV_CACHE.clear()
    return stock_cat, _FakeTargetPreparer, _FakeTrackingPreparer


def test_open_env_multichan_cap64_and_cap120_without_open_legacy_count(monkeypatch):
    """Regression test: stock FullEventCMCatalog lacks ``open_legacy_count``; cap>33 must not crash."""
    stock_cat, fake_tp_cls, fake_tracking_cls = _make_stub_zp_modules(monkeypatch)
    assert not hasattr(stock_cat, "open_legacy_count")

    # Case A: unified catalog WITH nu_e (PDG=12) at index 6
    ucat_with_nue = dict(
        pdg=torch.tensor([0, 13, 2212, -12, 1000180390, 1000170380, 12], dtype=torch.long),
        nuc=torch.tensor([False, False, False, False, True, True, False], dtype=torch.bool),
        nue_class=6,
    )
    # Case B: unified catalog WITHOUT nu_e (delegates to build_open.open_env)
    ucat_no_nue = dict(
        pdg=torch.tensor([0, 13, 2212, -12, 1000180390, 1000170380], dtype=torch.long),
        nuc=torch.tensor([False, False, False, False, True, True], dtype=torch.bool),
    )
    try:
        for cap in (64, 120):
            E_s, E_e = open_env_multichan(ucat_with_nue, slot_cap=cap)
            assert isinstance(E_s["tp"], fake_tp_cls) and E_s["tp"].capacity == cap
            assert isinstance(E_e["tp"], fake_tracking_cls) and E_e["tp"].capacity == cap
            assert len(E_e["tp"].catalog.pdg) == 7 and (12, 0) in E_e["tp"].catalog.index

            E_s2, E_e2 = open_env_multichan(ucat_no_nue, slot_cap=cap)
            assert isinstance(E_s2["tp"], fake_tp_cls) and E_s2["tp"].capacity == cap
            assert isinstance(E_e2["tp"], fake_tracking_cls) and E_e2["tp"].capacity == cap
    finally:
        _EXT_ENV_CACHE.clear()


def test_encode_h5_window_multichan_high_e_beyond_9_gev_vs_default_exclusion(monkeypatch, tmp_path: Path):
    """Verify allow_high_e_beyond_9_gev=True converts E>10 GeV stock+open rows while False rejects them."""
    _make_stub_zp_modules(monkeypatch)
    import nutmeg.data.full_event_cm_preparation as prep_mod

    monkeypatch.setattr(prep_mod, "pack_order", lambda classes, catalog: torch.arange(classes.shape[1])[None].expand_as(classes), raising=False)

    ucat = dict(
        pdg=torch.tensor([0, 13, 2212, -12, 1000180390, 1000170380, 12], dtype=torch.long),
        nuc=torch.tensor([False, False, False, False, True, True, False], dtype=torch.bool),
        nue_class=6,
    )

    # 4 events on Ar40:
    #   row 0: E=4.0 GeV  (stock remnant Ar39, inside [0.11, 9.0))
    #   row 1: E=15.0 GeV (stock remnant Ar39, > 10 GeV)
    #   row 2: E=35.0 GeV (open remnant Cl38 A=38 Z=17, > 10 GeV, 75 final particles -> tests cap=120!)
    #   row 3: E=9.5 GeV  (in 9-10 GeV band; rejected under default False, kept under explicit [0.11, 50.0) True)
    N = 4
    energies = np.array([4.0, 15.0, 35.0, 9.5], dtype=np.float32)
    weights = np.array([1.25, 2.5, 3.75, 0.5], dtype=np.float64)
    h5_path = tmp_path / "high_e_window.h5"
    with h5py.File(h5_path, "w") as f:
        g = f.create_group("train")
        g.create_dataset("initial_pdg", data=np.tile(np.array([14, ARGON], dtype=np.int32), (N, 1)))
        ip4 = np.zeros((N, 2, 4), dtype=np.float32)
        ip4[:, 0, 0] = energies
        ip4[:, 0, 3] = energies
        ip4[:, 1, 0] = float(TARGET_INFO[ARGON].mass)
        g.create_dataset("initial_p4", data=ip4)
        g.create_dataset("initial_masses", data=np.tile(np.array([0.0, float(TARGET_INFO[ARGON].mass)], dtype=np.float32), (N, 1)))
        g.create_dataset("initial_mask", data=np.ones((N, 2), dtype=bool))
        fpdg = np.zeros((N, 120), dtype=np.int32)
        fmask = np.zeros((N, 120), dtype=bool)
        for i, mult in enumerate((5, 45, 75, 10)):
            fpdg[i, 0] = 13
            fpdg[i, 1:mult] = 2212
            fmask[i, :mult] = True
        g.create_dataset("final_pdg", data=fpdg)
        g.create_dataset("final_mask", data=fmask)
        g.create_dataset("remnant_present", data=np.ones(N, dtype=bool))
        g.create_dataset("remnant_A", data=np.array([39, 39, 38, 39], dtype=np.int32))
        g.create_dataset("remnant_Z", data=np.array([18, 18, 17, 18], dtype=np.int32))
        mg = g.create_group("metadata")
        mg.create_dataset("wght", data=weights)

    try:
        # 1. allow_high_e_beyond_9_gev=False with e_hi=50.0 MUST fail closed!
        with pytest.raises(ValueError):
            encode_h5_window_multichan(
                str(h5_path),
                "w_test",
                projectile=14,
                target=ARGON,
                unified_catalog=ucat,
                e_lo=0.11,
                e_hi=50.0,
                slot_cap=120,
                allow_high_e_beyond_9_gev=False,
            )

        # 2. allow_high_e_beyond_9_gev=False with default e_hi=9.0 strictly keeps ONLY row 0 (E=4.0 GeV) via BW.make_rows!
        tab_lo, st_lo = encode_h5_window_multichan(
            str(h5_path),
            "w_test",
            projectile=14,
            target=ARGON,
            unified_catalog=ucat,
            e_lo=0.11,
            e_hi=9.0,
            slot_cap=120,
            allow_high_e_beyond_9_gev=False,
        )
        assert tab_lo is not None
        assert tab_lo["source_row_id"].tolist() == [0]
        assert st_lo["stock"]["used_bw_make_rows"] is True
        assert float(tab_lo["zp_E0"].max().item()) < 9.0

        # 3. allow_high_e_beyond_9_gev=True converts ALL E in [0.11, 50.0) rows (including 15 GeV stock & 35 GeV open)!
        tab_hi, st_hi = encode_h5_window_multichan(
            str(h5_path),
            "w_test",
            projectile=14,
            target=ARGON,
            unified_catalog=ucat,
            e_lo=0.11,
            e_hi=50.0,
            slot_cap=120,
            allow_high_e_beyond_9_gev=True,
        )
        assert tab_hi is not None
        assert tab_hi["source_row_id"].tolist() == [0, 1, 2, 3]
        assert tab_hi["slot_mask"].shape == (4, 120)
        assert np.allclose(tab_hi["zp_E0"].numpy(), energies, atol=1e-6)
        assert np.allclose(tab_hi["zp_raw_weight"].numpy(), weights, atol=1e-6)
        assert st_hi["stock"]["allow_high_e_beyond_9_gev"] is True
        assert st_hi["stock"]["rows_out"] == 3  # rows 0, 1, 3 (stock Ar39)
        assert st_hi["open"] is not None and st_hi["open"]["allow_high_e_beyond_9_gev"] is True
        assert st_hi["open"]["rows_out"] == 1  # row 2 (open Cl38 at E=35 GeV, 75 particles!)
        assert st_hi["open"]["max_E0"] == pytest.approx(35.0, abs=1e-5)
        assert st_hi["cap_out_of_scope"] == 0

        # 4. Running slot_cap=64 on the same 120-slot high-E shard keeps rows [0, 1, 3] and counts row 2 (75+1>64) as cap_out_of_scope=1!
        tab_hi64, st_hi64 = encode_h5_window_multichan(
            str(h5_path),
            "w_test",
            projectile=14,
            target=ARGON,
            unified_catalog=ucat,
            e_lo=0.11,
            e_hi=50.0,
            slot_cap=64,
            allow_high_e_beyond_9_gev=True,
        )
        assert tab_hi64 is not None
        assert tab_hi64["source_row_id"].tolist() == [0, 1, 3]
        assert tab_hi64["slot_mask"].shape == (3, 64)
        assert st_hi64["cap_out_of_scope"] == 1
    finally:
        _EXT_ENV_CACHE.clear()


# ================================================================================================
# Bucket 4: Warm-start --init-from-ckpt, parse_sidecars (cap 33/64/120), CLI plan/finalize, Slurm
# ================================================================================================
class _VocabZMap(nn.Module):
    """Minimal ZMap matching zp.zmap.ZMap's exact persistent world_parts + vocab contract."""

    def __init__(self, names, releases, tunes, world_parts, ndial=4, zdim=16, seed=1):
        super().__init__()
        self.vocab = dict(name=list(names), release=list(releases), tune=list(tunes))
        self.zdim = int(zdim)
        self.ndial = int(ndial)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.e_name = nn.Embedding(len(names), zdim)
            self.e_release = nn.Embedding(len(releases), zdim)
            self.e_tune = nn.Embedding(len(tunes), zdim)
            self.dial = nn.Sequential(nn.Linear(ndial, 32), nn.GELU(), nn.Linear(32, zdim))
        self.register_buffer("world_parts", torch.as_tensor(world_parts, dtype=torch.long), persistent=True)

    def label_z(self, world: torch.Tensor) -> torch.Tensor:
        p = self.world_parts[world.long()]
        return self.e_name(p[:, 0]) + self.e_release(p[:, 1]) + self.e_tune(p[:, 2])

    def dial_z(self, dial: torch.Tensor) -> torch.Tensor:
        out = self.dial(dial) - self.dial(torch.zeros_like(dial[:1]))
        return torch.where((dial != 0).any(-1, keepdim=True), out, torch.zeros_like(out))

    def forward(self, world: torch.Tensor, dial: torch.Tensor, free=None) -> torch.Tensor:
        d = dial.reshape(len(world), self.ndial).to(self.e_name.weight)
        z = self.label_z(world.clamp_min(0)) + self.dial_z(d)
        if free is not None:
            z = torch.where((world >= 0)[:, None], z, free.reshape(len(world), self.zdim).to(z))
        return z


def test_warm_start_init_from_ckpt_cap33_k5_to_cap64_cap120_k8_and_resume_precedence(monkeypatch, tmp_path: Path):
    """Verify warm_start_multichan_network (cap33 K=5 [0.11,9] -> cap64/120 K=8 [0.11,50]), EMA init, step=0,
    zmap.world_parts expansion & vocab remapping, downcast rejection, and CLI resume precedence."""
    from nutmeg.m2.trainer import warm_start_multichan_network

    ucat, _ = install_cpu_m2_env(monkeypatch)

    # Build source cap=33, K=5, [0.11, 9.0] network with distinct raw vs EMA weights
    z_src = _VocabZMap(
        names=["GENIE", "NEUT"],
        releases=["3.4.0", "ours-G18_10a_02_11a-bank"],
        tunes=["AR23_20i_00_000", "G18_10a_02_11a"],
        world_parts=[[0, 1, 1], [0, 0, 0], [1, 0, 0]],
        seed=11,
    )
    c_src = make_multichan_composition(
        ucat,
        z_src,
        channels=("nu14_Ar40",),
        device="cpu",
        seed=17,
        small=True,
        rate_head=True,
        rate_knots=5,
        e_lo=0.11,
        e_hi=9.0,
        slot_cap=33,
    )
    k_src = _SyntheticK91V2Model(capacity=33)
    k_src.zp_map = z_src  # mirror real Perlmutter zp.install.install_k shared zmap alias!
    ctx_src = nn.Linear(8, 8)
    with torch.no_grad():
        torch.manual_seed(123)
        c_src.s_head.weight.normal_(0.0, 0.08)
        c_src.rate_head.net[0].weight.normal_(0.0, 0.12)
        c_src.rate_head.net[2].weight.normal_(0.0, 0.06)
        c_src.rate_head.net[2].bias.copy_(torch.tensor([3.4, 0.15, -0.08, 0.03, -0.02]))
    net_src = nn.ModuleDict({"composition": c_src, "kinematics": k_src, "context": ctx_src, "zmap": z_src})

    # Make EMA weights distinctly different (+0.25 shift on a probe tensor) from raw model weights!
    # Note: composition.label_map IS z_src, so PyTorch named_parameters() stores zmap EMA under composition.label_map.*!
    ema_src = ParameterEMA(net_src)
    with torch.no_grad():
        ema_src.shadow["kinematics.step.weight"].add_(0.25)
        ema_src.shadow["context.weight"].add_(0.125)
        ema_src.shadow["composition.label_map.e_tune.weight"].add_(0.05)
    ema_src.updates = 50000

    src_ckpt_path = tmp_path / "stream_a_step_0100000.pt"
    src_payload = dict(
        contract=dict(
            version="m2_multichan_trainer_v1",
            e_lo=0.11,
            e_hi=9.0,
            slot_cap=33,
            rate_head=True,
            rate_knots=5,
        ),
        step=100000,
        model=net_src.state_dict(),
        ema=ema_src.state_dict(),
        zmap_vocab=z_src.vocab,
    )
    torch.save(src_payload, src_ckpt_path)

    # Probe source EMA prefix_h1 and rate_head.delta_log_sigma over [0.11, 9.0] overlap
    backup_src = ema_src.swap_into(net_src)
    e_ov = torch.exp(torch.linspace(math.log(0.11), math.log(9.0), 96, dtype=torch.float64))
    e_tail = torch.exp(torch.linspace(math.log(9.0), math.log(50.0), 48, dtype=torch.float64))
    with torch.no_grad():
        src_ema_h1 = c_src.prefix_h1("nu14_Ar40", torch.tensor([0, 1], dtype=torch.long)).clone()
        src_ema_delta = c_src.rate_head.delta_log_sigma(src_ema_h1, e_ov.unsqueeze(0)).clone()
    ema_src.restore_from(net_src, backup_src)

    for dst_cap in (64, 120):
        # Target has expanded worlds (6 worlds instead of 3) AND an extra tune label ("G21_11a_00_000")!
        z_dst = _VocabZMap(
            names=["GENIE", "NEUT"],
            releases=["3.4.0", "ours-G18_10a_02_11a-bank"],
            tunes=["AR23_20i_00_000", "G18_10a_02_11a", "G21_11a_00_000"],
            world_parts=[[0, 1, 1], [0, 0, 0], [1, 0, 0], [0, 1, 1], [0, 0, 2], [0, 1, 1]],
            seed=99,
        )
        dst_world_parts_orig = z_dst.world_parts.clone()
        new_tune_init = z_dst.e_tune.weight[2].clone()
        c_dst = make_multichan_composition(
            ucat,
            z_dst,
            channels=("nu14_Ar40",),
            device="cpu",
            seed=777,
            small=True,
            rate_head=True,
            rate_knots=8,
            e_lo=0.11,
            e_hi=50.0,
            slot_cap=dst_cap,
            allow_high_e_beyond_9_gev=True,
        )
        k_dst = _SyntheticK91V2Model(capacity=33)
        k_dst.zp_map = z_dst  # mirror real Perlmutter zp.install.install_k shared zmap alias!
        install_k_model_slot_cap(k_dst, dst_cap)
        ctx_dst = nn.Linear(8, 8)
        net_dst = nn.ModuleDict({"composition": c_dst, "kinematics": k_dst, "context": ctx_dst, "zmap": z_dst})
        ema_dst = ParameterEMA(net_dst)
        ema_dst.updates = 777

        rec = warm_start_multichan_network(
            net_dst,
            ema_dst,
            src_ckpt_path,
            target_slot_cap=dst_cap,
            target_e_lo=0.11,
            target_e_hi=50.0,
            weights_mode="ema",
        )
        assert rec["stage"] == "WARM_START"
        assert rec["start_step"] == 0
        assert rec["src_slot_cap"] == 33 and rec["dst_slot_cap"] == dst_cap
        assert rec["src_rate_knots"] == 5 and rec["dst_rate_knots"] == 8
        assert rec["rate_head_action"] == "galerkin_projected"
        assert rec["src_n_worlds"] == 3 and rec["dst_n_worlds"] == 6
        assert rec["zmap_vocab_remapped"] is True

        # 1. EMA weights (NOT raw) were loaded + zero-padded above cap 33
        assert torch.equal(k_dst.step.weight[:33], ema_src.shadow["kinematics.step.weight"])
        assert bool((k_dst.step.weight[33:] == 0).all())
        assert torch.equal(ctx_dst.weight, ema_src.shadow["context.weight"])
        n0_pos = int(c_src.pos.num_embeddings)
        assert torch.equal(c_dst.pos.weight[:n0_pos], ema_src.shadow["composition.pos.weight"])
        assert bool((c_dst.pos.weight[n0_pos:] == 0).all())

        # 2. Target zmap.world_parts preserved across ALL aliases + matched EMA tune embeddings copied + new tune kept initialized
        assert torch.equal(z_dst.world_parts, dst_world_parts_orig)
        assert torch.equal(c_dst.label_map.world_parts, dst_world_parts_orig)
        assert torch.equal(k_dst.zp_map.world_parts, dst_world_parts_orig)
        assert torch.equal(z_dst.e_tune.weight[:2], ema_src.shadow["composition.label_map.e_tune.weight"][:2])
        assert torch.equal(z_dst.e_tune.weight[2], new_tune_init)

        # 3. EMA re-initialized cleanly at updates == 0 matching loaded weights bitwise
        assert ema_dst.updates == 0
        for name, p in net_dst.named_parameters():
            assert torch.equal(ema_dst.shadow[name], p.detach().float())

        # 4. Prefix h1 matches source EMA bitwise, RateHeadM2 Galerkin projection preserves delta_log_sigma
        #    over [0.11, 9.0] overlap, and predict_log_sigma_tot extends smoothly/finitely to 50 GeV!
        with torch.no_grad():
            dst_h1 = c_dst.prefix_h1("nu14_Ar40", torch.tensor([0, 1], dtype=torch.long))
            assert torch.allclose(dst_h1, src_ema_h1, atol=1e-6, rtol=0.0)
            dst_delta_ov = c_dst.rate_head.delta_log_sigma(dst_h1, e_ov.unsqueeze(0))
            rms_ov = float((dst_delta_ov - src_ema_delta).pow(2).mean().sqrt().item())
            assert rms_ov < 0.025, f"cap={dst_cap} RateHeadM2 overlap RMS drifted: {rms_ov:.4f}"
            dst_delta_tail = c_dst.rate_head.delta_log_sigma(dst_h1, e_tail.unsqueeze(0))
            assert bool(torch.isfinite(dst_delta_tail).all())
            # Smooth natural-spline continuation (bounded second differences, zero boundary blow-up!)
            d2_tail = dst_delta_tail[:, 2:] - 2.0 * dst_delta_tail[:, 1:-1] + dst_delta_tail[:, :-2]
            assert float(d2_tail.abs().max().item()) < 0.05
            assert float((dst_delta_tail - src_ema_delta[:, -1:]).abs().max().item()) < 12.0
            for wi in (0, 1):
                dst_ls_tail, _ = c_dst.predict_log_sigma_tot("nu14_Ar40", e_tail, wi)
                assert bool(torch.isfinite(dst_ls_tail).all())

    # 5. weights_mode="raw" loads raw weights (NOT EMA shadow)
    z_raw = _VocabZMap(
        names=["GENIE", "NEUT"],
        releases=["3.4.0", "ours-G18_10a_02_11a-bank"],
        tunes=["AR23_20i_00_000", "G18_10a_02_11a"],
        world_parts=[[0, 1, 1], [0, 0, 0], [1, 0, 0]],
        seed=5,
    )
    c_raw = make_multichan_composition(
        ucat, z_raw, channels=("nu14_Ar40",), device="cpu", seed=21, small=True, rate_head=True, rate_knots=8, e_lo=0.11, e_hi=50.0, slot_cap=64, allow_high_e_beyond_9_gev=True
    )
    k_raw = _SyntheticK91V2Model(capacity=33)
    k_raw.zp_map = z_raw
    install_k_model_slot_cap(k_raw, 64)
    ctx_raw = nn.Linear(8, 8)
    net_raw = nn.ModuleDict({"composition": c_raw, "kinematics": k_raw, "context": ctx_raw, "zmap": z_raw})
    ema_raw = ParameterEMA(net_raw)
    warm_start_multichan_network(
        net_raw, ema_raw, src_ckpt_path, target_slot_cap=64, target_e_lo=0.11, target_e_hi=50.0, weights_mode="raw"
    )
    assert torch.equal(k_raw.step.weight[:33], k_src.step.weight)
    assert not torch.equal(k_raw.step.weight[:33], ema_src.shadow["kinematics.step.weight"])

    # 6. Pre-rate-head checkpoint warm-starts with exact zero-offset rate_head init
    pre_rate_payload = dict(
        contract=dict(e_lo=0.2, e_hi=9.0, slot_cap=33),
        step=100000,
        model={k: v for k, v in net_src.state_dict().items() if not k.startswith("composition.rate_head.")},
        ema=dict(
            decay=0.999,
            updates=50000,
            shadow={k: v for k, v in ema_src.shadow.items() if not k.startswith("composition.rate_head.")},
        ),
    )
    rec_pr = warm_start_multichan_network(
        net_raw, ema_raw, pre_rate_payload, target_slot_cap=64, target_e_lo=0.11, target_e_hi=50.0, weights_mode="ema"
    )
    assert rec_pr["src_rate_knots"] == 0 and rec_pr["dst_rate_knots"] == 8
    assert rec_pr["rate_head_action"] == "zero_offset_init_from_pre_rate_ckpt"
    assert bool((c_raw.rate_head.net[2].weight == 0).all()) and bool((c_raw.rate_head.net[2].bias == 0).all())

    # 7. Fail-closed on slot_cap downcast (120 -> 64)
    hi_ckpt = dict(contract=dict(e_lo=0.11, e_hi=50.0, slot_cap=120, allow_high_e_beyond_9_gev=True), step=10, model=net_raw.state_dict(), ema=ema_raw.state_dict())
    with pytest.raises(ValueError, match="downcast"):
        warm_start_multichan_network(
            net_raw, ema_raw, hi_ckpt, target_slot_cap=64, target_e_lo=0.11, target_e_hi=50.0, weights_mode="ema"
        )

    # 8. Verify trainer.py CLI registers --init-from-ckpt/--init-from-weights, gives checkpoint.pt resume precedence,
    #    and fails closed when --slot-cap < worlds.json slot_cap!
    from nutmeg.m2.trainer import validate_trainer_slot_cap_against_registry

    assert validate_trainer_slot_cap_against_registry(33, {}) == 33
    assert validate_trainer_slot_cap_against_registry(64, {}) == 33
    assert validate_trainer_slot_cap_against_registry(120, {}) == 33
    assert validate_trainer_slot_cap_against_registry(120, {"slot_cap": 64}) == 64
    assert validate_trainer_slot_cap_against_registry(120, {"slot_cap": 120}) == 120
    with pytest.raises(ValueError, match="worlds.json slot_cap=120"):
        validate_trainer_slot_cap_against_registry(33, {"slot_cap": 120})
    with pytest.raises(ValueError, match="worlds.json slot_cap=120"):
        validate_trainer_slot_cap_against_registry(64, {"slot_cap": 120})
    with pytest.raises(ValueError, match="worlds.json slot_cap=64"):
        validate_trainer_slot_cap_against_registry(33, {"slot_cap": 64})

    trainer_src = (REPO_ROOT / "nutmeg" / "m2" / "trainer.py").read_text()
    assert '"--init-from-ckpt"' in trainer_src and '"--init-from-weights"' in trainer_src
    assert "validate_trainer_slot_cap_against_registry(args.slot_cap, registry)" in trainer_src
    idx_resume = trainer_src.index("if ckpt_path.exists():")
    idx_warm = trainer_src.index("elif args.init_from_ckpt:")
    assert idx_resume < idx_warm, "Existing $RUN/checkpoint.pt resume MUST take precedence over --init-from-ckpt"
    configure_c_slot_cap(DEFAULT_SLOT_CAP)


def test_parse_sidecars_cap33_cap64_and_cap120_end_to_end(monkeypatch, tmp_path: Path):
    """End-to-end test of m2_multichan.parse_sidecars for slot_cap=33 (untouched delegation),
    slot_cap=64 (40-60p native 64-bit), and slot_cap=120 (70-110p two-word 128-bit S0P128 + parse61 safety)."""
    from nutmeg.m2 import parse_sidecars as ps
    from nutmeg.m2.slot_cap import mask128_sidecar_words_np, mask128_to_ints

    # ---- Helper: build synthetic ragged parser_inputs/*.pt with controlled resonance pairs & triples
    # Species codes (t61core.SP): 2212 (p) -> 8, 211 (pi+) -> 3, -211 (pi-) -> 4, 13 (mu-) -> 21, Ar40 -> 24
    # Catalog map: cls 0 -> 13 (mu-), cls 1 -> 2212 (p), cls 2 -> 211 (pi+), cls 3 -> -211 (pi-), cls 4 -> 1000180400 (Ar40)
    cat_pdg = np.array([13, 2212, 211, -211, 1000180400], dtype=np.int64)
    sp_map = {13: 21, 2212: 8, 211: 3, -211: 4, 1000180400: 24}

    def _p4_with_mass(m: float, px: float, py: float, pz: float) -> np.ndarray:
        return np.array([math.sqrt(m * m + px * px + py * py + pz * pz), px, py, pz], dtype=np.float64)

    def _make_parser_input(path: Path, row_specs: list[tuple[int, list[tuple[int, int, int]]]]):
        """row_specs: list of (n_slots, [(s1, s2, optional_s3_or_-1), ...]) placing low-Q (p, pi+) pairs + optional pi-."""
        offs = [0]
        p_list, cls_list, lep_list = [], [], []
        for n_slots, pairs in row_specs:
            # Slot 0: lead muon (ineligible), slot n_slots-1: Ar40 remnant (ineligible), interior: high-pT background pi-
            row_cls = np.full(n_slots, 3, dtype=np.int64)
            row_cls[0] = 0
            row_cls[-1] = 4
            row_p = np.zeros((n_slots, 4), dtype=np.float64)
            row_p[0] = _p4_with_mass(0.10566, 0.0, 0.0, 4.0)
            row_p[-1] = _p4_with_mass(37.215, 0.0, 0.0, 0.1)
            for s in range(1, n_slots - 1):
                ang = 0.7 * s
                # Spread background momenta far apart so random pairs have large Q (> 0.5 GeV)
                row_p[s] = _p4_with_mass(0.13957, 2.5 * math.cos(ang), 2.5 * math.sin(ang), 0.3 * ((s % 7) - 3))
            for s1, s2, s3 in pairs:
                # Place a tight low-Q (p, pi+) pair with Q ~ 0.02 GeV (nearly collinear!)
                row_cls[s1] = 1  # p (code 8)
                row_cls[s2] = 2  # pi+ (code 3)
                row_p[s1] = _p4_with_mass(0.93827, 0.0, 0.0, 1.50)
                row_p[s2] = _p4_with_mass(0.13957, 0.05, 0.0, 0.23)
                if s3 >= 0:
                    # Place a companion pi- (code 4) with small Q relative to the (p, pi+) composite (level-2!)
                    row_cls[s3] = 3
                    row_p[s3] = _p4_with_mass(0.13957, -0.04, 0.02, 0.22)
            p_list.append(row_p)
            cls_list.append(row_cls)
            lep_list.append(0)
            offs.append(offs[-1] + n_slots)
        R = len(row_specs)
        payload = dict(
            off=torch.tensor(offs, dtype=torch.int64),
            p=torch.tensor(np.concatenate(p_list, axis=0), dtype=torch.float32),
            classes=torch.tensor(np.concatenate(cls_list, axis=0), dtype=torch.int64),
            lep_slot=torch.tensor(lep_list, dtype=torch.int64),
            initial_p4=torch.full((R, 2, 4), 25.0, dtype=torch.float32),
            W=torch.full((R,), 4.0, dtype=torch.float64),
            kmag=torch.full((R,), 2.0, dtype=torch.float64),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    # Minimal synthetic S0P table activating:
    #   - row 0: pair (code 3=pi+, code 8=p) -> bump 0 (level-1 composite token b_tok=25)
    #   - row 1: pair (code 4=pi-, token 25) -> bump 1 (level-2 composite, b_tok=-1)
    row2 = np.full(ps.T * ps.T, -1, dtype=np.int64)
    row3 = np.full(ps.T * ps.T * ps.T, -1, dtype=np.int64)
    row2[3 * ps.T + 8] = 0
    row2[4 * ps.T + 25] = 1
    n_qbins = 20000  # covers Q in [0, 0.05] GeV at 2.5 keV bins
    bump_of = np.full((2, n_qbins), -1, dtype=np.int64)
    bump_of[0, 100:16000] = 0
    bump_of[1, 100:18000] = 1
    ptab = np.zeros((2, n_qbins), dtype=np.float32)
    pline = np.zeros((2, n_qbins), dtype=np.float32)
    ptab[0, 100:16000] = 0.85
    pline[0, 100:16000] = 0.75
    ptab[1, 100:18000] = 0.90
    pline[1, 100:18000] = 0.80
    syn_tab = dict(
        row2=row2,
        row3=row3,
        bump_of=bump_of,
        ptab=ptab,
        b_sig=np.array([0.0001, 0.0001], dtype=np.float64),
        b_tok=np.array([25, -1], dtype=np.int64),
        b_row=np.array([0, 1], dtype=np.int64),
        b_qhi=np.array([0.04, 0.045], dtype=np.float64),
    )

    # ---- Install lightweight in-process zp.prod65_mixed + prod61 + prod65 harnesses matching Perlmutter's exact API
    stock_calls: list[list[str]] = []
    prod61_seen_max_bit: list[int] = []

    def _k_prep(d, seed=0):
        off = d["off"]
        p = d["p"]
        pdg = d["pdg"]
        code = np.array([sp_map.get(int(x), 24) for x in pdg], dtype=np.int8)
        m2 = p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)
        msl = np.sqrt(np.clip(m2, 0.0, None))
        elig = np.ones(len(p), dtype=np.bool_)
        for r in range(len(off) - 1):
            a0, b0 = int(off[r]), int(off[r + 1])
            elig[a0 + int(d["lep"][r])] = False
            elig[b0 - 1] = False  # remnant last slot ineligible
        return dict(p=p, code=code, msl=msl, off=off, elig=elig)

    def _load_src(kind, path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        off = d["off"].numpy().astype(np.int64)
        p = d["p"].numpy().astype(np.float64)
        pdg = cat_pdg[d["classes"].long().numpy()].astype(np.int32)
        assert (np.abs(pdg[off[1:] - 1]) >= 1_000_000_000).all()
        return dict(p=p, pdg=pdg, off=off, lep=d["lep_slot"].numpy().astype(np.int64), E0=d["initial_p4"][:, 0, 0].double().numpy()), None

    def _install_fake_prod_modules(monkeypatch_obj):
        t61_dir = tmp_path / "fake_t61"
        s0p_dir = tmp_path / "fake_s0p"
        (t61_dir / "parse").mkdir(parents=True, exist_ok=True)
        (s0p_dir / "parse").mkdir(parents=True, exist_ok=True)

        fake_prod61 = types.ModuleType("prod61")
        fake_prod61.TABLE = ""
        fake_prod61.K = types.SimpleNamespace(prep=_k_prep)
        fake_prod61.sources = lambda: [("train", p) for p in sorted(glob.glob(os.path.join(fake_prod61.TABLE, "ar_*.pt")))]

        def _p61_main():
            outdir = sys.argv[3]
            os.makedirs(outdir, exist_ok=True)
            for kind, path in fake_prod61.sources():
                d, _ = _load_src(kind, path)
                E = fake_prod61.K.prep(d, seed=0)
                off = d["off"]
                nrow = np.diff(off)
                local = np.arange(len(d["p"]), dtype=np.int64) - np.repeat(off[:-1], nrow)
                elig_locals = local[E["elig"]]
                if elig_locals.size > 0:
                    prod61_seen_max_bit.append(int(elig_locals.max()))
                    assert int(elig_locals.max()) < 64, f"prod61 saw eligible slot >= 64 (would alias!): {elig_locals.max()}"
                name = f"{kind}__{os.path.basename(path)[:-3]}.npz"
                np.savez_compressed(
                    os.path.join(outdir, name),
                    rows=np.int64(len(off) - 1),
                    row_ptr=np.zeros(len(off), dtype=np.int64),
                    g_mask=np.zeros(0, dtype=np.uint64),
                )

        fake_prod61.main = _p61_main

        fake_prod65 = types.ModuleType("prod65")
        fake_prod65.TABLE = ""
        fake_prod65.S0C_PARSE = ""
        fake_prod65.K = types.SimpleNamespace(prep=_k_prep)

        def _stock_64bit_cand_warmup(r0, r1, p, code, msl, off, elig, *rest):
            nrow = np.diff(off[r0 : r1 + 1])
            if nrow.size > 0 and int(nrow.max()) > 64:
                raise AssertionError(
                    f"Unpatched 64-bit TC.cand_range warmup invoked on >64-slot rows (max={int(nrow.max())})!"
                )
            return 0

        def _stock_64bit_enum_warmup(*args, **kwargs):
            return 0

        fake_prod65.TC = types.SimpleNamespace(
            NCC=ps.NCC,
            MAXITEM=ps.MAXITEM,
            cand_range=_stock_64bit_cand_warmup,
            enum_rows=_stock_64bit_enum_warmup,
        )
        fake_prod65.load_source = _load_src
        fake_prod65.G = dict(
            tab=syn_tab,
            pline=pline,
            on=np.array([True, True], dtype=np.bool_),
            row_qhi=np.array([0.04, 0.045], dtype=np.float64),
            seedmax=np.full(ps.T * ps.T, -1.0, dtype=np.float64),
            pmin=0.0,
            pobj=0.5,
            use_pi=True,
            s0c_flags=False,
            voc=None,
        )
        fake_prod65.sources = lambda: [("train", p) for p in sorted(glob.glob(os.path.join(fake_prod65.TABLE, "ar_*.pt")))]

        def _p65_job_64(args):
            kind, path, outdir = args
            d, _ = fake_prod65.load_source(kind, path)
            R = len(d["off"]) - 1
            E = fake_prod65.K.prep(d, seed=0)
            CC = np.zeros((R, ps.NCC), np.int64)
            cap_buf = max(2 * R, 256) + ps.MAXITEM
            C_int = np.zeros((cap_buf, 3), np.int64)
            C_mask = np.zeros(cap_buf, np.uint64)
            C_maskH = np.zeros(cap_buf, np.uint64)
            C_f = np.zeros((cap_buf, 5), np.float64)
            C_inn = np.zeros((cap_buf, 3), np.int64)
            nc = ps.cand_range128(
                0, R, E["p"], E["code"], E["msl"], E["off"], E["elig"],
                syn_tab["row2"], syn_tab["row3"], syn_tab["bump_of"], syn_tab["ptab"],
                pline, fake_prod65.G["on"], syn_tab["b_tok"], fake_prod65.G["row_qhi"],
                fake_prod65.G["seedmax"], 0.0, 0.5, True, CC, C_int, C_mask, C_maskH, C_f, C_inn,
            )
            C_int, C_mask, C_maskH, C_f, C_inn = C_int[:nc], C_mask[:nc], C_maskH[:nc], C_f[:nc], C_inn[:nc]
            assert bool((C_maskH == 0).all())
            c_row = C_int[:, 0]
            c_ptr = np.searchsorted(c_row, np.arange(R + 1)).astype(np.int64)
            qtop, qin, H, Hex = np.zeros(nc), np.zeros(nc), np.zeros(R), np.zeros(R, np.int8)
            cnt = np.zeros(ps.NCC, np.int64)
            ps.enum_rows128(R, c_ptr, C_mask, C_maskH, C_int[:, 1].copy(), C_inn, C_f[:, 2].copy(), C_f[:, 3].copy(), qtop, qin, H, Hex, cnt)
            sig, _ = ps.signatures128(c_row, C_mask, C_inn, c_ptr, E["code"], d["off"], c_mask_hi=None)
            name = f"{kind}__{os.path.basename(path)[:-3]}.npz"
            np.savez_compressed(
                os.path.join(outdir, name),
                rows=np.int64(R),
                c_ptr=c_ptr,
                c_row=c_row.astype(np.int32),
                c_mask=C_mask,
                c_level=C_int[:, 1].astype(np.int8),
                c_inner=C_inn.astype(np.int16),
                c_sig=sig,
                c_qtop=qtop.astype(np.float32),
                c_qin=qin.astype(np.float32),
                row_H=H.astype(np.float32),
            )
            return dict(kind=kind, source=path, sidecar=name, cand=int(nc))

        fake_prod65._job = _p65_job_64

        def _p65_main():
            outdir = sys.argv[2]
            os.makedirs(outdir, exist_ok=True)
            srcs = fake_prod65.sources()
            # Mirror real Perlmutter prod65.py pre-fork warmup of TC.cand_range / TC.enum_rows on srcs[0]!
            if srcs:
                d0, _ = fake_prod65.load_source(*srcs[0])
                E0 = fake_prod65.K.prep(d0, seed=0)
                R0 = min(200, len(d0["off"]) - 1)
                fake_prod65.TC.cand_range(0, R0, E0["p"], E0["code"], E0["msl"], E0["off"], E0["elig"])
                fake_prod65.TC.enum_rows(1, np.array([0, 0]))
            for kind, path in srcs:
                fake_prod65._job((kind, path, outdir))

        fake_prod65.main = _p65_main

        fake_zp = types.ModuleType("zp")
        fake_p65m = types.ModuleType("zp.prod65_mixed")
        fake_p65m.T61 = str(t61_dir)
        fake_p65m.S0P = str(s0p_dir)
        fake_p65m.link_all = lambda src, dst, skip_prefix="train__": os.makedirs(dst, exist_ok=True)
        fake_p65m.proxy_tables = lambda mixed, out: (mixed, 0)
        fake_p65m.main = lambda: stock_calls.append(list(sys.argv))
        fake_zp.prod65_mixed = fake_p65m

        monkeypatch_obj.setitem(sys.modules, "zp", fake_zp)
        monkeypatch_obj.setitem(sys.modules, "zp.prod65_mixed", fake_p65m)
        monkeypatch_obj.setitem(sys.modules, "prod61", fake_prod61)
        monkeypatch_obj.setitem(sys.modules, "prod65", fake_prod65)

    # ---- 1. slot_cap=33 delegates untouched to zp.prod65_mixed.main()
    _install_fake_prod_modules(monkeypatch)
    res33 = ps.run_parse_sidecars(tmp_path / "in33", tmp_path / "out33", 4, slot_cap=33)
    assert res33["mode"] == "stock_prod65_mixed"
    assert len(stock_calls) == 1 and stock_calls[0][1:] == [str(tmp_path / "in33"), str(tmp_path / "out33"), "4"]

    # ---- 2. slot_cap=64 on 40..60-particle rows (resonance pair at slots 52, 53)
    in64 = tmp_path / "in64"
    _make_parser_input(in64 / "ar_mix_nu14_Ar40_train_0000.pt", [(45, [(10, 11, -1)]), (60, [(52, 53, 54)])])
    _install_fake_prod_modules(monkeypatch)
    res64 = ps.run_parse_sidecars(in64, tmp_path / "out64", 2, slot_cap=64)
    assert res64["mode"] == "native64"
    z64 = np.load(tmp_path / "out64" / "s0p" / "parse" / "train__ar_mix_nu14_Ar40_train_0000.npz")
    assert "c_mask_hi" not in z64
    r0_masks = set(int(m) for m in z64["c_mask"][z64["c_ptr"][0] : z64["c_ptr"][1]])
    r1_masks = set(int(m) for m in z64["c_mask"][z64["c_ptr"][1] : z64["c_ptr"][2]])
    assert ((1 << 10) | (1 << 11)) in r0_masks
    assert ((1 << 52) | (1 << 53)) in r1_masks
    assert ((1 << 52) | (1 << 53) | (1 << 54)) in r1_masks

    # ---- 3. slot_cap=64 rejects a >64-slot row cleanly (fail-closed!)
    in64_bad = tmp_path / "in64_bad"
    _make_parser_input(in64_bad / "ar_mix_nu14_Ar40_train_0000.pt", [(72, [(10, 11, -1)])])
    _install_fake_prod_modules(monkeypatch)
    with pytest.raises(ValueError, match="max_slots=64"):
        ps.run_parse_sidecars(in64_bad, tmp_path / "out64_bad", 1, slot_cap=64)

    # ---- 4. slot_cap=120 on 45p + 60p + 110p rows (resonances at slots (10,11), (52,53,54), AND (88,89,90) >= 64!)
    in120 = tmp_path / "in120"
    _make_parser_input(
        in120 / "ar_mix_nu14_Ar40_train_0000.pt",
        [
            (45, [(10, 11, -1)]),
            (60, [(52, 53, 54)]),
            (110, [(10, 11, -1), (88, 89, 90)]),
        ],
    )
    prod61_seen_max_bit.clear()
    _install_fake_prod_modules(monkeypatch)
    res120 = ps.run_parse_sidecars(in120, tmp_path / "out120", 2, slot_cap=120)
    assert res120["mode"] == "s0p128"
    # parse61 guard masked local >= 64 ineligible -> zero slot-64 wraparound aliasing!
    assert prod61_seen_max_bit and max(prod61_seen_max_bit) < 64

    z120 = np.load(tmp_path / "out120" / "s0p" / "parse" / "train__ar_mix_nu14_Ar40_train_0000.npz")
    assert "c_mask_hi" in z120
    # Bitwise parity with 64-bit writer on rows 0 and 1 (<= 64 slots)
    for row_i in (0, 1):
        a64, b64 = int(z64["c_ptr"][row_i]), int(z64["c_ptr"][row_i + 1])
        a120, b120 = int(z120["c_ptr"][row_i]), int(z120["c_ptr"][row_i + 1])
        assert (b120 - a120) == (b64 - a64)
        assert np.array_equal(z120["c_mask"][a120:b120], z64["c_mask"][a64:b64])
        assert np.all(z120["c_mask_hi"][a120:b120] == 0)
        assert np.array_equal(z120["c_sig"][a120:b120], z64["c_sig"][a64:b64])
        assert np.allclose(z120["c_qtop"][a120:b120], z64["c_qtop"][a64:b64], atol=0.0, rtol=0.0)
        assert np.allclose(z120["row_H"][row_i], z64["row_H"][row_i], atol=0.0, rtol=0.0)

    # Row 2 (110 slots): high-slot pair (88, 89) and level-2 triple (88, 89, 90) captured in c_mask_hi!
    a2, b2 = int(z120["c_ptr"][2]), int(z120["c_ptr"][3])
    words2 = mask128_sidecar_words_np(z120)[a2:b2]
    ints2 = set(mask128_to_ints(torch.from_numpy(words2)))
    assert ((1 << 10) | (1 << 11)) in ints2
    assert ((1 << 88) | (1 << 89)) in ints2
    assert ((1 << 88) | (1 << 89) | (1 << 90)) in ints2
    assert bool((z120["c_mask_hi"][a2:b2] != 0).any())
    # Exact 128-bit signature of (88, 89) equals signature of (10, 11) (both are p + pi+!)
    sig_lo = int(z120["c_sig"][a2 + list(mask128_to_ints(torch.from_numpy(words2))).index((1 << 10) | (1 << 11))])
    sig_hi = int(z120["c_sig"][a2 + list(mask128_to_ints(torch.from_numpy(words2))).index((1 << 88) | (1 << 89))])
    assert sig_lo == sig_hi

    # ---- 5. row_enum128 dense high-E connected component with m = 70 > 64 (zero shift UB, zero RuntimeWarning, H > 0!)
    import warnings

    m_dense = 70
    # Star-shaped conflict component: all 70 candidates share slot 0 (bit 0) plus distinct high slots (1..70)
    d_mask = np.zeros(m_dense, dtype=np.uint64)
    d_maskH = np.zeros(m_dense, dtype=np.uint64)
    for ci in range(m_dense):
        slot_b = ci + 1
        d_mask[ci] = np.uint64(1)
        if slot_b < 64:
            d_mask[ci] |= np.uint64(1) << np.uint64(slot_b)
        else:
            d_maskH[ci] |= np.uint64(1) << np.uint64(slot_b - 64)
    d_level = np.ones(m_dense, dtype=np.int64)
    d_inn = np.full((m_dense, 3), -1, dtype=np.int64)
    # Give the highest-index items (a >= 64) slightly higher weights so MC draws frequently select a >= 64!
    d_s = np.linspace(0.5, 2.5, m_dense, dtype=np.float64)
    d_pi = np.full(m_dense, 0.25, dtype=np.float64)
    d_qtop = np.zeros(m_dense, dtype=np.float64)
    d_qin = np.zeros(m_dense, dtype=np.float64)
    d_cnt = np.zeros(ps.NCC, dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        H_dense, ex_dense = ps.row_enum128(
            m_dense, d_mask, d_maskH, d_level, d_inn, d_s, d_pi, d_qtop, d_qin, np.zeros(1), d_cnt
        )
    assert ex_dense is False
    assert math.isfinite(H_dense) and H_dense > 0.5
    assert float(d_qtop[64:].sum()) > 0.5, "Expected high-index (a >= 64) items to win MC draws with distinct keys"


def test_build_m2_multichan_shards_plan_cli_and_finalize_50gev_receipt(monkeypatch, tmp_path: Path, capsys):
    """Verify scripts/build_m2_multichan_shards.py plan CLI (--slot-cap 120 --legacy-e-hi-cap 8.0 --e-hi 50.0
    --allow-high-e-beyond-9-gev), h5v2_cap120_1M discovery, no_res weighting/has_abs_rate, ChannelSTerms/Rate
    construction on [0.11, 50.0], and finalize_cell_weights_and_receipt PASS/FAIL auditing."""
    from nutmeg.m2.builder import (
        finalize_cell_weights_and_receipt,
        make_registry_from_plan,
    )
    from nutmeg.m2.composition import ChannelRateManager
    from nutmeg.m2.zprime_upgrades import ChannelSTermsManager
    from scripts import build_m2_multichan_shards as cli

    install_cpu_m2_env(monkeypatch)

    def _write_flat_h5(
        path: Path,
        proj: int,
        tgt: int,
        e_lo: float,
        e_hi: float,
        int_target_gev2: float,
        *,
        inv_e_calibrated: bool = False,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        n = 4000 if inv_e_calibrated else 40
        e = (
            np.exp(np.linspace(math.log(e_lo + 0.01), math.log(e_hi - 0.01), n)).astype(np.float32)
            if inv_e_calibrated
            else np.linspace(e_lo + 0.01, e_hi - 0.01, n, dtype=np.float32)
        )
        p4 = np.zeros((n, 2, 4), dtype=np.float32)
        p4[:, 0, 0] = e
        with h5py.File(path, "w") as f:
            for sp in ("train", "val"):
                g = f.create_group(sp)
                g.create_dataset("initial_p4", data=p4)
                g.create_dataset("initial_pdg", data=np.tile([proj, tgt], (n, 1)).astype(np.int64))
                g.create_group("rate").create_dataset("rate_event_weight", data=np.ones(n, dtype=np.float64))
                g.create_group("metadata").create_dataset("wght", data=np.linspace(0.5, 1.5, n, dtype=np.float64))
            gn = f.create_group("rate").create_group("normalization")
            gn.create_dataset("integral_target", data=np.array([int_target_gev2], dtype=np.float64))
            if inv_e_calibrated:
                gn.create_dataset("absolute_calibrated", data=np.array([True], dtype=bool))
                gn.create_dataset("exposure", data=np.array([e_lo * math.log(e_hi / e_lo)], dtype=np.float64))
                src_s = f"spline_flux_integral; power_law: {{'power': -1.0, 'reference_GeV': {e_lo}}}"
                gn.create_dataset("source", data=np.array([src_s.encode("utf-8")], dtype="S"))

    genie_ar = tmp_path / "genie_ar"
    genie_c = tmp_path / "genie_c"
    ar_recoil = "h5_shards_1M_v2_coherent_recoil_fix_20260724"
    _write_flat_h5(genie_ar / "G18_10a_02_11a/lane" / ar_recoil / "train/s0.h5", 14, ARGON, 0.20, 9.0, 1.0e-8)
    _write_flat_h5(genie_ar / "G18_10a_no_res/lane" / ar_recoil / "train/s0.h5", 14, ARGON, 0.20, 9.0, 0.8e-8)
    _write_flat_h5(genie_c / "train/s0.h5", 14, CARBON, 0.20, 9.0, 0.3e-8)

    stream_a_ar = tmp_path / "ar40_stream_a"
    _write_flat_h5(stream_a_ar / "AR23_20i_00_000/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 0.11, 9.0, 1.1e-8)
    _write_flat_h5(stream_a_ar / "G21_11a_00_000/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 0.11, 9.0, 1.05e-8)

    # High-E supplements using the new h5v2_cap120_1M/{train,val} layout!
    sup_root = tmp_path / "high_e_50gev"
    _write_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_02_11a_8to10GeV_flat/h5v2_cap120_1M/train/s0.h5", 14, ARGON, 8.0, 10.0, 4.0e-9)
    _write_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_02_11a_10to50GeV_invE/h5v2_cap120_1M/train/s0.h5", 14, ARGON, 10.0, 50.0, 1.5e-8)
    _write_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_no_res_8to10GeV_flat/h5v2_cap120_1M/train/s0.h5", 14, ARGON, 8.0, 10.0, 3.0e-9)
    _write_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_no_res_10to50GeV_invE/h5v2_cap120_1M/train/s0.h5", 14, ARGON, 10.0, 50.0, 1.1e-8)
    _write_flat_h5(sup_root / "p2_numu_C12_AR23_20i_00_000_8to10GeV_flat/h5v2_cap120_1M/train/s0.h5", 14, CARBON, 8.0, 10.0, 1.2e-9)
    _write_flat_h5(sup_root / "p2_numu_C12_AR23_20i_00_000_10to50GeV_invE/h5v2_cap120_1M/train/s0.h5", 14, CARBON, 10.0, 50.0, 4.2e-9)

    plan_path = tmp_path / "plan_50gev.json"
    base_plan_argv = [
        "plan",
        "--out", str(plan_path),
        "--campaign-profile", "stream_a_v2",
        "--e-lo", "0.11",
        "--e-hi", "50.0",
        "--slot-cap", "120",
        "--legacy-e-hi-cap", "8.0",
        "--allow-high-e-beyond-9-gev",
        "--high-e-supplement-root", str(sup_root),
        "--nuis-root", str(tmp_path / "empty_nuis"),
        "--genie-ar-root", str(genie_ar),
        "--genie-c-root", str(genie_c),
        "--dial-root", str(tmp_path / "no_dial"),
        "--dial-table", str(tmp_path / "no_dial.npz"),
        "--stream-a-ar40-root", str(stream_a_ar),
        "--stream-a-nuisance-root", str(tmp_path / "empty_unseen"),
        "--channels", "nu14_Ar40,nu14_C12",
        "--scale", "0.01",
    ]
    # Fail-closed guard: uncalibrated >10 GeV invE banks MUST be rejected unless explicit opt-out is passed!
    with pytest.raises(ValueError, match="High-E rate coverage audit FAILED"):
        cli.main(base_plan_argv)
    # Explicit opt-out keeps uncalibrated invE banks strictly has_abs_rate=False
    cli.main([*base_plan_argv, "--allow-unsupervised-high-e-rate"])
    plan_uncal = json.loads(plan_path.read_text())
    by_tag_uncal = {w["tag"]: w for w in plan_uncal["worlds"]}
    assert by_tag_uncal["nu14_Ar40__tuneA_highe_invE"]["has_abs_rate"] is False
    assert by_tag_uncal["nu14_Ar40__no_res_highe_invE"]["has_abs_rate"] is False
    capsys.readouterr()

    # Now upgrade the 10to50GeV_invE H5s to spline-calibrated banks -> CLI passes fail-closed audit automatically!
    _write_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_02_11a_10to50GeV_invE/h5v2_cap120_1M/train/s0.h5", 14, ARGON, 10.0, 50.0, 1.5e-8, inv_e_calibrated=True)
    _write_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_no_res_10to50GeV_invE/h5v2_cap120_1M/train/s0.h5", 14, ARGON, 10.0, 50.0, 1.1e-8, inv_e_calibrated=True)
    _write_flat_h5(sup_root / "p2_numu_C12_AR23_20i_00_000_10to50GeV_invE/h5v2_cap120_1M/train/s0.h5", 14, CARBON, 10.0, 50.0, 4.2e-9, inv_e_calibrated=True)
    cli.main(base_plan_argv)
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["stage"] == "PLAN_READY"
    assert out_json["slot_cap"] == 120
    assert out_json["e_lo"] == 0.11 and out_json["e_hi"] == 50.0
    assert out_json["legacy_e_hi_cap"] == 8.0
    assert out_json["allow_high_e_beyond_9_gev"] is True
    assert out_json["high_e_supplement_root"] == str(sup_root)
    assert out_json["high_e_rate_coverage"]["ok"] is True
    assert out_json["high_e_rate_coverage"]["n_high_e_abs_rate_worlds"] == 3

    plan = json.loads(plan_path.read_text())
    by_tag = {w["tag"]: w for w in plan["worlds"]}
    assert "h5v2_cap120_1M/train/*.h5" in by_tag["nu14_Ar40__tuneA_highe_8to10"]["source"]["glob"]
    assert "h5v2_cap120_1M/train/*.h5" in by_tag["nu14_Ar40__tuneA_highe_invE"]["source"]["glob"]
    # Weighting + calibrated flux_rate_bins checks:
    assert by_tag["nu14_Ar40__no_res_highe_8to10"]["s_mode"] == "weighted"
    assert by_tag["nu14_Ar40__no_res_highe_8to10"]["weights"] == "unit"  # avoids quadratic double-weighting!
    assert by_tag["nu14_Ar40__no_res_highe_8to10"]["has_abs_rate"] is True
    assert by_tag["nu14_Ar40__no_res_highe_invE"]["s_mode"] == "flux_tilt"
    assert by_tag["nu14_Ar40__no_res_highe_invE"]["weights"] == "raw"  # applies metadata/wght under 1/E flux_tilt!
    assert by_tag["nu14_Ar40__no_res_highe_invE"]["has_abs_rate"] is True
    assert by_tag["nu14_Ar40__tuneA_highe_8to10"]["has_abs_rate"] is True
    assert by_tag["nu14_Ar40__tuneA_highe_invE"]["has_abs_rate"] is True
    assert "flux_rate_bins" in by_tag["nu14_Ar40__tuneA_highe_invE"]["s_term"]

    # ChannelSTermsManager & ChannelRateManager instantiate cleanly on [0.11, 50.0] registry
    reg = make_registry_from_plan(plan)
    assert reg["allow_high_e_beyond_9_gev"] is True and reg["slot_cap"] == 120
    sterms = ChannelSTermsManager(reg, device="cpu")
    rate_mgr = ChannelRateManager(reg, device="cpu")
    assert (sterms.e_lo, sterms.e_hi) == (0.11, 50.0)
    assert (rate_mgr.e_lo, rate_mgr.e_hi) == (0.11, 50.0)

    # finalize_cell_weights_and_receipt: PASS on clean 50 GeV shards, FAIL on legacy >=9 or >8 leak, strict on default <9
    idx_by_tag = {w["tag"]: i for i, w in enumerate(plan["worlds"])}

    def _write_train_shard(outdir: Path, ch: str, world_ids: list[int], energies: list[float]):
        sh_dir = outdir / "shards"
        sh_dir.mkdir(parents=True, exist_ok=True)
        n = len(world_ids)
        ip4 = torch.zeros((n, 2, 4), dtype=torch.float32)
        ip4[:, 0, 0] = torch.tensor(energies, dtype=torch.float32)
        torch.save(
            dict(
                zp_world=torch.tensor(world_ids, dtype=torch.int64),
                zp_w=torch.ones(n, dtype=torch.float64),
                zp_scell=torch.full((n,), -1, dtype=torch.int64),
                initial_p4=ip4,
                meta=dict(forbidden_cut=0, cap_out_of_scope=0),
            ),
            sh_dir / f"ar_mix_{ch}_train_0000.pt",
        )

    out_ok = tmp_path / "ds_50gev_ok"
    _write_train_shard(
        out_ok,
        "nu14_Ar40",
        [
            idx_by_tag["nu14_Ar40__tuneA"],
            idx_by_tag["nu14_Ar40__ar23_20i"],
            idx_by_tag["nu14_Ar40__tuneA_highe_8to10"],
            idx_by_tag["nu14_Ar40__tuneA_highe_invE"],
        ],
        [4.5, 8.6, 9.4, 48.2],
    )
    _write_train_shard(
        out_ok,
        "nu14_C12",
        [idx_by_tag["nu14_C12__tuneA"], idx_by_tag["nu14_C12__ar23_20i_highe_invE"]],
        [6.0, 42.0],
    )
    rec_ok = finalize_cell_weights_and_receipt(out_ok, plan)
    assert rec_ok["status"] == "PASS"
    assert rec_ok["slot_cap"] == 120
    assert rec_ok["allow_high_e_beyond_9_gev"] is True
    assert rec_ok["legacy_rows_9_10_gev"] == 0
    assert rec_ok["legacy_rows_above_world_cap"] == 0
    assert rec_ok["rows_below_e_lo"] == 0 and rec_ok["rows_above_e_hi"] == 0
    assert rec_ok["max_e_gev"] > 48.0

    # Leak a 9.2 GeV row into a legacy world -> FAIL_ENERGY_SUPPORT with legacy_rows_9_10_gev == 1
    out_leak9 = tmp_path / "ds_50gev_leak9"
    _write_train_shard(out_leak9, "nu14_Ar40", [idx_by_tag["nu14_Ar40__ar23_20i"]], [9.2])
    rec_leak9 = finalize_cell_weights_and_receipt(out_leak9, plan)
    assert rec_leak9["status"] == "FAIL_ENERGY_SUPPORT"
    assert rec_leak9["legacy_rows_9_10_gev"] == 1

    # Leak an 8.4 GeV row into an 8.0-capped legacy GENIE world -> FAIL_ENERGY_SUPPORT with legacy_rows_above_world_cap == 1
    out_leak8 = tmp_path / "ds_50gev_leak8"
    _write_train_shard(out_leak8, "nu14_Ar40", [idx_by_tag["nu14_Ar40__tuneA"]], [8.4])
    rec_leak8 = finalize_cell_weights_and_receipt(out_leak8, plan)
    assert rec_leak8["status"] == "FAIL_ENERGY_SUPPORT"
    assert rec_leak8["legacy_rows_above_world_cap"] == 1

    # Default allow_high_e_beyond_9_gev=False plan remains strictly < 9.0
    plan_std = dict(plan)
    plan_std.pop("allow_high_e_beyond_9_gev", None)
    plan_std.pop("legacy_e_hi_cap", None)
    plan_std["e_hi"] = 9.0
    plan_std["energy_support"] = dict(e_lo=0.11, e_hi=9.0)
    plan_std["worlds"] = [dict(w, e_hi_w=min(float(w["e_hi_w"]), 9.0)) for w in plan["worlds"]]
    out_std_bad = tmp_path / "ds_std_bad"
    _write_train_shard(out_std_bad, "nu14_Ar40", [idx_by_tag["nu14_Ar40__tuneA"]], [9.2])
    rec_std_bad = finalize_cell_weights_and_receipt(out_std_bad, plan_std)
    assert rec_std_bad["status"] == "FAIL_ENERGY_SUPPORT"
    assert rec_std_bad["rows_9_10_gev"] == 1




def test_cap120_fd_free_numpy_ipc_max_resident_auto_and_vectorized_k8_rate_manager(monkeypatch):
    """Verify master's FD-free NumPy prefetch IPC (with cap120 mask128/c_mask_hi), RAM-auto MAX_RESIDENT
    for cap=64/120, and vectorized ChannelRateManager (cached B_perp) at rate_knots=8 & [0.11, 50.0] GeV."""
    import pickle

    from nutmeg.m2.composition import ChannelRateManager
    from nutmeg.m2.slot_cap import (
        mask128_from_ints,
        mask128_sidecar_words_np,
        mask128_to_ints,
    )
    from nutmeg.m2.trainer import (
        _from_np_tree,
        _to_np_tree,
        resolve_max_resident,
    )

    # 1. MAX_RESIDENT=auto scales safely for cap<=64 (96/48) and cap=120 (72/36)
    assert resolve_max_resident("auto", slot_cap=33, mem_gib=503) == 96
    assert resolve_max_resident("auto", slot_cap=64, mem_gib=503) == 96
    assert resolve_max_resident("auto", slot_cap=33, mem_gib=251) == 48
    assert resolve_max_resident("auto", slot_cap=64, mem_gib=251) == 48
    assert resolve_max_resident("auto", slot_cap=120, mem_gib=503) == 72
    assert resolve_max_resident("auto", slot_cap=120, mem_gib=251) == 36
    assert resolve_max_resident("64", slot_cap=120, mem_gib=251) == 64
    with pytest.raises(ValueError):
        resolve_max_resident("0", slot_cap=120)

    # 2. FD-free NumPy IPC preserves cap=120 two-word mask128 [..., 2] int64 (incl. bit-63/119 sign bits),
    #    c_mask_hi raw uint64 sidecar words, bfloat16, bool, and float64 with ZERO torch.Tensor in IPC payload!
    hi_ints = [
        (1 << 0) | (1 << 63),
        (1 << 64) | (1 << 119),
        (1 << 10) | (1 << 63) | (1 << 88) | (1 << 118),
        0,
    ]
    m128 = mask128_from_ints(hi_ints)  # [4, 2] int64 (bit 63 is negative int64!)
    side_words = mask128_sidecar_words_np(
        {
            "c_mask": np.array([(1 << 10) | (1 << 63), 0], dtype=np.uint64),
            "c_mask_hi": np.array([0, (1 << 24) | (1 << 55)], dtype=np.uint64),
        }
    )
    payload = (
        "nu14_Ar40",
        {"slot_mask": torch.ones(4, 120, dtype=torch.bool), "zp_world": torch.tensor([0, 1, 2, 3], dtype=torch.long)},
        {"bf16_feat": torch.randn(4, 120, 8, dtype=torch.bfloat16), "W": torch.full((4,), 6.5, dtype=torch.float64)},
        {
            "t_mask128": m128,
            "c_words": torch.from_numpy(side_words.copy()),
            "raw_c_mask_hi": np.array([0, (1 << 24) | (1 << 55)], dtype=np.uint64),
            "row_ok": torch.ones(4, dtype=torch.bool),
        },
    )
    packed = _to_np_tree(payload)

    def _assert_no_torch_tensors(node):
        assert not torch.is_tensor(node), f"Found raw torch.Tensor in FD-free IPC tree: {type(node)}"
        if isinstance(node, dict):
            for v in node.values():
                _assert_no_torch_tensors(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                _assert_no_torch_tensors(v)

    _assert_no_torch_tensors(packed)
    unpacked = _from_np_tree(pickle.loads(pickle.dumps(packed)))
    assert unpacked[0] == "nu14_Ar40"
    assert unpacked[1]["slot_mask"].shape == (4, 120) and unpacked[1]["slot_mask"].dtype == torch.bool
    assert unpacked[2]["bf16_feat"].dtype == torch.bfloat16 and torch.equal(unpacked[2]["bf16_feat"], payload[2]["bf16_feat"])
    assert torch.equal(unpacked[3]["t_mask128"], m128)
    assert mask128_to_ints(unpacked[3]["t_mask128"]) == hi_ints
    assert torch.equal(unpacked[3]["c_words"], payload[3]["c_words"])
    assert isinstance(unpacked[3]["raw_c_mask_hi"], np.ndarray)
    assert np.array_equal(unpacked[3]["raw_c_mask_hi"], payload[3]["raw_c_mask_hi"])

    # 3. Vectorized ChannelRateManager (cached B_perp) at slot_cap=120, rate_knots=8, [0.11, 50.0] GeV
    ucat, _ = install_cpu_m2_env(monkeypatch)
    zmap = _VocabZMap(
        names=["GENIE"],
        releases=["ours", "3.4.0", "3.0.6"],
        tunes=["G18_10a", "AR23", "G18_02a"],
        world_parts=[[0, 0, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0], [0, 2, 2]],
        seed=42,
    )
    c_mod = make_multichan_composition(
        ucat,
        zmap,
        channels=("nu14_Ar40",),
        device="cpu",
        seed=42,
        small=True,
        rate_head=True,
        rate_knots=8,
        e_lo=0.11,
        e_hi=50.0,
        slot_cap=120,
        allow_high_e_beyond_9_gev=True,
    )
    with torch.no_grad():
        torch.manual_seed(7)
        c_mod.rate_head.net[0].weight.normal_(0.0, 0.10)
        c_mod.rate_head.net[2].weight.normal_(0.0, 0.05)
        c_mod.rate_head.net[2].bias.normal_(0.0, 0.2)

    reg_50 = dict(
        e_lo=0.11,
        e_hi=50.0,
        legacy_e_hi_cap=8.0,
        allow_high_e_beyond_9_gev=True,
        slot_cap=120,
        worlds=[
            dict(tag="w0_cap8", channel="nu14_Ar40", s_mode="stock", s_term=dict(mode="stock", support=[0.20, 8.0]), e_lo_w=0.20, e_hi_w=8.0, has_abs_rate=True, rate_total_1e38=12.0, log_rate_total_1e38=math.log(12.0)),
            dict(tag="w1_ar23", channel="nu14_Ar40", s_mode="stock", s_term=dict(mode="stock", support=[0.11, 9.0]), e_lo_w=0.11, e_hi_w=9.0, has_abs_rate=True, rate_total_1e38=15.0, log_rate_total_1e38=math.log(15.0)),
            dict(tag="w2_highe_8to10", channel="nu14_Ar40", s_mode="stock", s_term=dict(mode="stock", support=[8.0, 10.0]), e_lo_w=8.0, e_hi_w=10.0, has_abs_rate=True, rate_total_1e38=5.5, log_rate_total_1e38=math.log(5.5)),
            dict(tag="w3_highe_invE", channel="nu14_Ar40", s_mode="flux_tilt", s_term=dict(mode="flux_tilt"), e_lo_w=10.0, e_hi_w=50.0, has_abs_rate=False, normalized_only=True),
            dict(tag="w4_pitt_cc", channel="nu14_Ar40", s_mode="off", selection="cc", s_term=dict(mode="off"), e_lo_w=0.11, e_hi_w=9.0, has_abs_rate=False, normalized_only=True),
        ],
    )
    mgr = ChannelRateManager(reg_50, device="cpu")
    assert (mgr.e_lo, mgr.e_hi) == (0.11, 50.0)

    # Batch with ALL 5 worlds -> only w0, w1, w2 contribute; cached B_perp has width K-1 = 7!
    rows_mix = dict(
        zp_world=torch.tensor([0, 1, 2, 3, 4], dtype=torch.long),
        zp_smode=torch.tensor([1, 1, 1, 3, 0], dtype=torch.long),
        zp_w=torch.ones(5, dtype=torch.float64),
    )
    loss_vec, st_vec = mgr.loss_and_stats(c_mod, "nu14_Ar40", rows_mix, global_batch=5, want_stats=True)
    assert st_vec["n_rows"] == 3 and math.isfinite(float(loss_vec.item())) and float(loss_vec.item()) > 0.0
    assert len(mgr._b_perp_cache) == 3
    for bp in mgr._b_perp_cache.values():
        assert bp.shape == (1, 64, 7)  # rate_knots=8 -> n_shape=7

    # Exact parity against unbatched per-world evaluation (< 1e-6 FP32 GEMM batch-size tiling)
    # AND exact < 1e-13 FP64 parity when evaluated on identical h1!
    ref_sum = 0.0
    for wi_r in (0, 1, 2):
        r_one = dict(
            zp_world=torch.tensor([wi_r], dtype=torch.long),
            zp_smode=torch.tensor([1], dtype=torch.long),
            zp_w=torch.ones(1, dtype=torch.float64),
        )
        l_one, _ = mgr.loss_and_stats(c_mod, "nu14_Ar40", r_one, global_batch=5, want_stats=False)
        ref_sum += float(l_one.item())
    assert abs(float(loss_vec.item()) - ref_sum) < 1e-6

    with torch.no_grad():
        h1_shared = c_mod.prefix_h1("nu14_Ar40", torch.tensor([0, 1, 2], dtype=torch.long))
        d_sh, th_sh = c_mod.rate_head(h1_shared)
        exact_ref = 0.0
        for idx_r, wi_r in enumerate((0, 1, 2)):
            sp = mgr.specs[wi_r]
            h1_i = h1_shared[idx_r : idx_r + 1]
            d_i = d_sh[idx_r : idx_r + 1]
            th_i = th_sh[idx_r : idx_r + 1]
            ls_q, _ = c_mod._log_sigma_from_h1(
                "nu14_Ar40", h1_i, sp["e_quad"][None, :], detach_s_head=True, precomputed_head=(d_i, th_i)
            )
            log_int = torch.logsumexp(ls_q[0] + sp["log_w_quad"], dim=0)
            res_i = log_int - sp["log_rate_total"]
            abs_r = res_i.abs()
            hub = res_i * res_i if float(abs_r) <= mgr.huber_delta else mgr.huber_delta * (2.0 * abs_r - mgr.huber_delta)
            ell_i = hub + mgr.smooth_weight * c_mod.rate_head.smoothness_penalty(th_i[0]) + mgr.integral_shape_l2 * th_i[0].pow(2).sum()
            exact_ref += float(ell_i.item()) / 5.0
    assert abs(float(loss_vec.item()) - exact_ref) < 1e-13

    # Normalized / CC-only rows ONLY -> exact 0.0 loss & ZERO autograd connection!
    rows_norm = dict(
        zp_world=torch.tensor([3, 4, 3, 4], dtype=torch.long),
        zp_smode=torch.tensor([3, 0, 3, 0], dtype=torch.long),
        zp_w=torch.ones(4, dtype=torch.float64),
    )
    loss_zero, st_zero = mgr.loss_and_stats(c_mod, "nu14_Ar40", rows_norm, global_batch=4, want_stats=True)
    assert st_zero["n_rows"] == 0 and float(loss_zero.item()) == 0.0 and not loss_zero.requires_grad
    configure_c_slot_cap(DEFAULT_SLOT_CAP)


def test_stream_a_section8_pittsburgh_hygiene_at_50gev_cap120(monkeypatch, tmp_path: Path):
    """Verify Stream A §8 Pittsburgh roster hygiene on a 50 GeV cap=120 plan:
    - Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a tagged selection='cc' (s_mode='off', has_abs_rate=False, never 'incl').
    - Flux-corrupted Pittsburgh_Tensions2019/NuWro (NUWRO_Pittsburgh2019) permanently skipped (0 worlds).
    - Clean NEUT_Pittsburgh2019 & NUWRO_SF preserved as selection='incl', s_mode='flux_tilt', has_abs_rate=False.
    """
    from nutmeg.m2.builder import make_multichan_plan

    install_cpu_m2_env(monkeypatch)

    def _write_exp_h5(path: Path, proj: int, tgts: list[int]):
        path.parent.mkdir(parents=True, exist_ok=True)
        n = 40
        p4 = np.zeros((n, 2, 4), dtype=np.float32)
        p4[:, 0, 0] = np.linspace(0.25, 5.0, n, dtype=np.float32)
        ipdg = np.array([[proj, tgts[i % len(tgts)]] for i in range(n)], dtype=np.int64)
        edges = np.linspace(0.0, 10.0, 21, dtype=np.float64)
        vals = np.ones(20, dtype=np.float64)
        with h5py.File(path, "w") as f:
            for sp in ("train", "val"):
                g = f.create_group(sp)
                g.create_dataset("initial_p4", data=p4)
                g.create_dataset("initial_pdg", data=ipdg)
                g.create_group("metadata").create_dataset("wght", data=np.ones(n, dtype=np.float64))
            sf = f.create_group("source_files")
            sf.create_dataset("flux_hist_edges_len", data=np.array([len(edges)], dtype=np.int64))
            sf.create_dataset("flux_hist_edges", data=edges[None, :])
            sf.create_dataset("flux_hist_values", data=vals[None, :])

    unseen = tmp_path / "nuis_unseen"
    _write_exp_h5(unseen / "GENIEv3_G18_02a_02_11a/experiment/MicroBooNE_FHC_numu_Ar40/h5_shards_1M_v2/train/s0.h5", 14, [ARGON])
    _write_exp_h5(unseen / "GENIEv3_G18_02a_02_11a/experiment/MINERvA_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_exp_h5(unseen / "NUWRO_Pittsburgh2019/experiment/MicroBooNE_FHC_numu_Ar40/h5_shards_1M_v2/train/s0.h5", 14, [ARGON])
    _write_exp_h5(unseen / "NUWRO_Pittsburgh2019/experiment/MINERvA_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_exp_h5(unseen / "NEUT_Pittsburgh2019/experiment/MicroBooNE_FHC_numu_Ar40/h5_shards_1M_v2/train/s0.h5", 14, [ARGON])
    _write_exp_h5(unseen / "NUWRO_SF/experiment/T2KND_FHC_NC1pi_postfit_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])

    plan = make_multichan_plan(
        str(tmp_path / "plan_pitt_hygiene.json"),
        nuis_root=str(tmp_path / "empty_nuis"),
        genie_ar_root=str(tmp_path / "empty_genie_ar"),
        genie_c_root=str(tmp_path / "empty_genie_c"),
        dial_root=str(tmp_path / "no_dial"),
        dial_table=str(tmp_path / "no_dial.npz"),
        stream_a_ar40_root=str(tmp_path / "empty_ar40"),
        stream_a_nuisance_root=str(unseen),
        campaign_profile="stream_a_v2",
        e_lo=0.11,
        e_hi=50.0,
        legacy_e_hi_cap=8.0,
        allow_high_e_beyond_9_gev=True,
        slot_cap=120,
        channels=["nu14_Ar40", "nu14_C12"],
    )
    by_tag = {w["tag"]: w for w in plan["worlds"]}
    # 1. NUWRO_Pittsburgh2019 permanently excluded
    assert not any("pitt_nuwro" in tag or "NUWRO_Pittsburgh2019" in w["source"]["glob"] for tag, w in by_tag.items())
    # 2. Pittsburgh G18_02a strictly selection="cc", s_mode="off", has_abs_rate=False, e_hi_w=50.0 (no artificial 9 GeV cap on exp banks)
    for tag in ("nu14_Ar40__pitt_g18_02a_exp", "nu14_C12__pitt_g18_02a_exp"):
        assert tag in by_tag
        w = by_tag[tag]
        assert w["selection"] == "cc"
        assert w["s_mode"] == "off"
        assert w["has_abs_rate"] is False
        assert w["normalized_only"] is True
        assert w["e_hi_w"] == 50.0
    # 3. Clean NEUT_Pittsburgh2019 & NUWRO_SF kept as selection="incl", flux_tilt
    assert by_tag["nu14_Ar40__pitt_neut_exp"]["selection"] == "incl"
    assert by_tag["nu14_Ar40__pitt_neut_exp"]["s_mode"] == "flux_tilt"
    assert by_tag["nu14_C12__nuwro_sf_exp"]["selection"] == "incl"
    assert by_tag["nu14_C12__nuwro_sf_exp"]["s_mode"] == "flux_tilt"


def test_encode_h5_window_multichan_nuclear_support_50gev_and_low_e_restore(monkeypatch, tmp_path: Path):
    """Regression test for Perlmutter Job 62679788 (#216/#217):
    - Real NuclearRemovalSupport (energy_max=10.0, no energy_min) on stock catalog AND a distinct
      strict support (energy_min=0.2, energy_max=10.0) on ext catalog genuinely validate
      energy_min <= E <= energy_max and raise ValueError('initial state outside qualified nuclear support')
      if not temporarily overridden.
    - Pass 1 (stock) + Pass 2 (open) both succeed across [0.11, 0.20) AND [10.0, 50.0) GeV
      (including boundary row 49.99995 GeV and 75-particle cap=120 open event).
    - Original energy_min, energy_max, projectile_pdg, target_pdg, A, mass, and energy_bounds are
      restored on BOTH supports after normal return AND after an exception inside convert_rows.
    - allow_high_e_beyond_9_gev=False lowers energy_min for [0.11, 0.20) GeV while NEVER raising
      energy_max (strict < 9.0 GeV contract unchanged).
    """
    import nutmeg.data.full_event_cm_preparation as prep_mod
    from nutmeg.data.full_event_cm_nuclear_support import NuclearRemovalSupport

    _make_stub_zp_modules(monkeypatch)
    monkeypatch.setattr(
        prep_mod,
        "pack_order",
        lambda classes, catalog: torch.arange(classes.shape[1])[None].expand_as(classes),
        raising=False,
    )

    class _StrictRangeSupport:
        """Distinct mock support enforcing energy_min <= E <= energy_max + (proj, tgt, mass)."""

        def __init__(self, *, energy_min: float = 0.2, energy_max: float = 10.0):
            self.projectile_pdg = 14
            self.target_pdg = ARGON
            self.A = 40
            self.mass = float(TARGET_INFO[ARGON].mass)
            self.energy_min = float(energy_min)
            self.energy_max = float(energy_max)
            self.calls: list[dict[str, float]] = []

        def validate_initial(self, batch):
            p = batch["initial_p4"].double()
            pdg = batch["initial_pdg"].long()
            e = p[:, 0, 0]
            self.calls.append(
                dict(
                    n=float(len(e)),
                    e_min_seen=float(e.min().item()),
                    e_max_seen=float(e.max().item()),
                    sup_emin=float(self.energy_min),
                    sup_emax=float(self.energy_max),
                )
            )
            valid = (pdg[:, 0] == self.projectile_pdg) & (pdg[:, 1] == self.target_pdg)
            valid &= (p[:, 1, 0] - self.mass).abs() <= 5e-5
            valid &= (e >= self.energy_min) & (e <= self.energy_max)
            if not bool(valid.all()):
                raise ValueError("initial state outside qualified nuclear support")

    # Real production NuclearRemovalSupport (energy_max=10.0, no energy_min attr)
    real_stock_sup = NuclearRemovalSupport(
        dict(
            kind="genie_target_rest_removal_v1",
            target_pdg=ARGON,
            projectile_pdg=14,
            fermi_domain_max_GeV=1.0,
            energy_max_GeV=10.0,
            provenance="unit_test_high_e_regression",
        )
    )
    assert real_stock_sup.energy_max == 10.0 and not hasattr(real_stock_sup, "energy_min")
    orig_stock_mass = float(real_stock_sup.mass)

    stock_calls: list[dict[str, float]] = []
    orig_real_validate = real_stock_sup.validate_initial

    def _recording_real_validate(batch):
        e = batch["initial_p4"][:, 0, 0].double()
        stock_calls.append(
            dict(
                n=float(len(e)),
                e_min_seen=float(e.min().item()),
                e_max_seen=float(e.max().item()),
                sup_emax=float(real_stock_sup.energy_max),
            )
        )
        return orig_real_validate(batch)

    real_stock_sup.validate_initial = _recording_real_validate  # type: ignore[method-assign]
    ext_sup = _StrictRangeSupport(energy_min=0.2, energy_max=10.0)

    ucat = dict(
        pdg=torch.tensor([0, 13, 2212, -12, 1000180390, 1000170380, 12], dtype=torch.long),
        nuc=torch.tensor([False, False, False, False, True, True, False], dtype=torch.bool),
        nue_class=6,
    )

    # Pre-populate env with real NuclearRemovalSupport on stock and distinct _StrictRangeSupport on ext!
    E_stock, E_ext = open_env_multichan(ucat, slot_cap=120)
    E_stock["m"].catalog.nuclear_support = real_stock_sup
    E_stock["tp"].catalog.nuclear_support = real_stock_sup
    E_ext["m"].catalog.nuclear_support = ext_sup
    E_ext["tp"].catalog.nuclear_support = ext_sup
    assert E_stock["m"].catalog.nuclear_support is not E_ext["m"].catalog.nuclear_support

    # 6 Ar40 events spanning [0.11, 0.20), [0.20, 9.0), and [10.0, 50.0) across BOTH Pass 1 (stock) & Pass 2 (open):
    #   row 0: E=0.14 GeV     (stock Ar39, < 0.20)
    #   row 1: E=0.15 GeV     (open Cl38,  < 0.20)
    #   row 2: E=4.00 GeV     (stock Ar39, in [0.20, 9.0))
    #   row 3: E=15.00 GeV    (stock Ar39, > 10.0)
    #   row 4: E=35.00 GeV    (open Cl38,  > 10.0, 75 final particles -> cap=120)
    #   row 5: E=49.99995 GeV (open Cl38,  > 50.0 - 1e-4, proves support.energy_max == 50.0 not 50 - 1e-6!)
    energies = np.array([0.14, 0.15, 4.0, 15.0, 35.0, 49.99995], dtype=np.float64)
    N = len(energies)
    h5_path = tmp_path / "strict_support_50gev.h5"
    with h5py.File(h5_path, "w") as f:
        g = f.create_group("train")
        g.create_dataset("initial_pdg", data=np.tile(np.array([14, ARGON], dtype=np.int32), (N, 1)))
        ip4 = np.zeros((N, 2, 4), dtype=np.float64)
        ip4[:, 0, 0] = energies
        ip4[:, 0, 3] = energies
        ip4[:, 1, 0] = float(TARGET_INFO[ARGON].mass)
        g.create_dataset("initial_p4", data=ip4)
        g.create_dataset("initial_mask", data=np.ones((N, 2), dtype=bool))
        fpdg = np.zeros((N, 120), dtype=np.int32)
        fmask = np.zeros((N, 120), dtype=bool)
        for i, mult in enumerate((4, 4, 6, 40, 75, 50)):
            fpdg[i, 0] = 13
            fpdg[i, 1:mult] = 2212
            fmask[i, :mult] = True
        g.create_dataset("final_pdg", data=fpdg)
        g.create_dataset("final_mask", data=fmask)
        g.create_dataset("remnant_present", data=np.ones(N, dtype=bool))
        g.create_dataset("remnant_A", data=np.array([39, 38, 39, 39, 38, 38], dtype=np.int32))
        g.create_dataset("remnant_Z", data=np.array([18, 17, 18, 18, 17, 17], dtype=np.int32))
        g.create_group("metadata").create_dataset("wght", data=np.ones(N, dtype=np.float64))

    try:
        # Sanity check: BEFORE override, real_stock_sup rejects 15 GeV and ext_sup rejects both 0.14 GeV & 35 GeV!
        sample_15 = dict(
            initial_pdg=torch.tensor([[14, ARGON]], dtype=torch.long),
            initial_p4=torch.tensor([[[15.0, 0.0, 0.0, 15.0], [float(TARGET_INFO[ARGON].mass), 0.0, 0.0, 0.0]]], dtype=torch.float64),
            initial_mask=torch.ones((1, 2), dtype=torch.bool),
            projectile_index=torch.zeros(1, dtype=torch.long),
        )
        sample_014 = dict(
            sample_15,
            initial_p4=torch.tensor([[[0.14, 0.0, 0.0, 0.14], [float(TARGET_INFO[ARGON].mass), 0.0, 0.0, 0.0]]], dtype=torch.float64),
        )
        with pytest.raises(ValueError, match="initial state outside qualified nuclear support"):
            orig_real_validate(sample_15)
        with pytest.raises(ValueError, match="initial state outside qualified nuclear support"):
            ext_sup.validate_initial(sample_15)
        with pytest.raises(ValueError, match="initial state outside qualified nuclear support"):
            ext_sup.validate_initial(sample_014)
        stock_calls.clear()
        ext_sup.calls.clear()

        # 1. allow_high_e_beyond_9_gev=True, [0.11, 50.0) GeV: BOTH stock & open passes succeed!
        tab_hi, st_hi = encode_h5_window_multichan(
            str(h5_path),
            "w_high_e_50",
            projectile=14,
            target=ARGON,
            unified_catalog=ucat,
            e_lo=0.11,
            e_hi=50.0,
            slot_cap=120,
            allow_high_e_beyond_9_gev=True,
        )
        assert tab_hi is not None
        assert tab_hi["source_row_id"].tolist() == [0, 1, 2, 3, 4, 5]
        assert st_hi["stock"]["rows_out"] == 3  # rows 0 (0.14), 2 (4.0), 3 (15.0)
        assert st_hi["open"]["rows_out"] == 3  # rows 1 (0.15), 4 (35.0), 5 (49.99995)
        assert len(stock_calls) == 1 and stock_calls[0]["e_max_seen"] == pytest.approx(49.99995, abs=1e-5)
        assert stock_calls[0]["sup_emax"] == 50.0
        assert len(ext_sup.calls) == 1 and ext_sup.calls[0]["e_min_seen"] == pytest.approx(0.15, abs=1e-6)
        assert ext_sup.calls[0]["e_max_seen"] == pytest.approx(49.99995, abs=1e-5)
        assert ext_sup.calls[0]["sup_emin"] == pytest.approx(0.11, abs=1e-9)
        assert ext_sup.calls[0]["sup_emax"] == 50.0

        # Original bounds MUST be restored on BOTH supports after return!
        assert real_stock_sup.energy_max == 10.0 and not hasattr(real_stock_sup, "energy_min")
        assert ext_sup.energy_min == 0.2 and ext_sup.energy_max == 10.0
        assert E_stock["m"].energy_bounds == (0.2, 8.999999)
        with pytest.raises(ValueError, match="initial state outside qualified nuclear support"):
            orig_real_validate(sample_15)
        with pytest.raises(ValueError, match="initial state outside qualified nuclear support"):
            ext_sup.validate_initial(sample_15)
        with pytest.raises(ValueError, match="initial state outside qualified nuclear support"):
            ext_sup.validate_initial(sample_014)

        # 2. allow_high_e_beyond_9_gev=False: lowers energy_min for [0.11, 0.20) GeV, NEVER raises energy_max!
        ext_sup.energy_max = 8.5
        stock_calls.clear()
        ext_sup.calls.clear()
        tab_lo, st_lo = encode_h5_window_multichan(
            str(h5_path),
            "w_default_9",
            projectile=14,
            target=ARGON,
            unified_catalog=ucat,
            e_lo=0.11,
            e_hi=9.0,
            slot_cap=120,
            allow_high_e_beyond_9_gev=False,
        )
        assert tab_lo is not None
        assert tab_lo["source_row_id"].tolist() == [0, 1, 2]
        assert st_lo["stock"]["used_bw_make_rows"] is True
        assert st_lo["open"]["used_bw_make_rows"] is True
        assert len(stock_calls) == 1 and stock_calls[0]["sup_emax"] == 10.0
        assert len(ext_sup.calls) == 1 and ext_sup.calls[0]["sup_emin"] == pytest.approx(0.11, abs=1e-9)
        assert ext_sup.calls[0]["sup_emax"] == 8.5  # NEVER raised under allow_high_e_beyond_9_gev=False!
        assert real_stock_sup.energy_max == 10.0
        assert ext_sup.energy_min == 0.2 and ext_sup.energy_max == 8.5
        ext_sup.energy_max = 10.0

        # 3. Exception safety (finally:): force convert_rows to raise on a different channel (nu-14_C12) -> ALL fields restored!
        h5_c12 = tmp_path / "strict_support_c12_boom.h5"
        with h5py.File(h5_c12, "w") as f:
            g = f.create_group("train")
            g.create_dataset("initial_pdg", data=np.array([[-14, CARBON]], dtype=np.int32))
            ip4_c = np.zeros((1, 2, 4), dtype=np.float64)
            ip4_c[0, 0, 0] = 25.0
            ip4_c[0, 0, 3] = 25.0
            ip4_c[0, 1, 0] = float(TARGET_INFO[CARBON].mass)
            g.create_dataset("initial_p4", data=ip4_c)
            g.create_dataset("initial_mask", data=np.ones((1, 2), dtype=bool))
            fpdg_c = np.zeros((1, 120), dtype=np.int32)
            fmask_c = np.zeros((1, 120), dtype=bool)
            fpdg_c[0, :3] = [13, 2212, 2212]
            fmask_c[0, :3] = True
            g.create_dataset("final_pdg", data=fpdg_c)
            g.create_dataset("final_mask", data=fmask_c)
            g.create_dataset("remnant_present", data=np.array([True], dtype=bool))
            g.create_dataset("remnant_A", data=np.array([11], dtype=np.int32))
            g.create_dataset("remnant_Z", data=np.array([6], dtype=np.int32))
            g.create_group("metadata").create_dataset("wght", data=np.array([1.0], dtype=np.float64))

        A_stub = sys.modules["zp.build_world"]._ar()
        orig_convert = A_stub.convert_rows

        def _boom(E, raw, stats):
            raise RuntimeError("synthetic mid-window failure")

        A_stub.convert_rows = _boom
        try:
            with pytest.raises(RuntimeError, match="synthetic mid-window failure"):
                encode_h5_window_multichan(
                    str(h5_c12),
                    "w_boom",
                    projectile=-14,
                    target=CARBON,
                    unified_catalog=ucat,
                    e_lo=0.11,
                    e_hi=50.0,
                    slot_cap=120,
                    allow_high_e_beyond_9_gev=True,
                )
        finally:
            A_stub.convert_rows = orig_convert

        for sup, orig_m in ((real_stock_sup, orig_stock_mass), (ext_sup, float(TARGET_INFO[ARGON].mass))):
            assert sup.projectile_pdg == 14
            assert sup.target_pdg == ARGON
            assert sup.A == 40
            assert sup.mass == orig_m
            assert sup.energy_max == 10.0
        assert ext_sup.energy_min == 0.2
        assert not hasattr(real_stock_sup, "energy_min")
        assert E_stock["m"].energy_bounds == (0.2, 8.999999)
    finally:
        _EXT_ENV_CACHE.clear()


def test_warm_start_pre_zmap_vocab_10_to_9_release_remap_and_fail_closed(monkeypatch, tmp_path: Path):
    """Regression test for Perlmutter Job 62703431 (#239/#240):
    Warm-starting from a pre-zmap_vocab Stream A checkpoint (10 releases with '19.02.1' at index 0,
    245 worlds, cap=33, K=5 [0.11, 9.0]) into a clean §8-hygiene High-E target (9 releases with
    '19.02.1' removed so indices shift by -1, 259 worlds, cap=120, K=8 [0.11, 50.0]):
      1. Fails closed with an actionable '--init-from-worlds' ValueError when src_vocab is absent.
      2. Fails closed when a mismatched worlds.json (9 releases vs 10 ckpt rows) is supplied.
      3. Succeeds via explicit init_from_worlds (--init-from-worlds) AND via saved['args']['data_dir']/worlds.json
         auto-discovery, asserting exact dst_emb[i] == src_ema_emb[i + 1] on C (label_map), K (zp_map), zmap, & EMA.
    """
    from nutmeg.m2.trainer import (
        _extract_zmap_vocab_from_worlds_json,
        extract_zmap_vocab_from_registry,
        warm_start_multichan_network,
    )

    ucat, _ = install_cpu_m2_env(monkeypatch)

    names_4 = ["GENIE", "GiBUU", "NEUT", "NuWro"]
    releases_10 = [
        "19.02.1",  # dropped Pittsburgh NuWro release at index 0!
        "19.02.2",
        "2025p1",
        "25.3.1",
        "3.0.6",
        "3.2.0",
        "3.4.0",
        "5.4.0",
        "5.8.0",
        "ours-G18_10a_02_11a-bank",
    ]
    releases_9 = releases_10[1:]
    tunes_14 = [f"tune_{i:02d}" for i in range(14)]

    def _make_registry(releases_list: list[str], n_worlds: int) -> dict:
        worlds = []
        for idx in range(n_worlds):
            worlds.append(
                dict(
                    tag=f"w_{idx:03d}",
                    name=names_4[idx % len(names_4)],
                    release=releases_list[idx % len(releases_list)],
                    tune=tunes_14[idx % len(tunes_14)],
                )
            )
        return dict(zdim=16, ndial=4, worlds=worlds)

    src_reg = _make_registry(releases_10, 245)
    dst_reg = _make_registry(releases_9, 259)
    assert extract_zmap_vocab_from_registry(src_reg) == dict(name=names_4, release=releases_10, tune=tunes_14)
    assert extract_zmap_vocab_from_registry(dst_reg) == dict(name=names_4, release=releases_9, tune=tunes_14)

    src_data_dir = tmp_path / "data_stream_a_v2"
    dst_data_dir = tmp_path / "data_high_e_50gev_cap120"
    src_data_dir.mkdir(parents=True)
    dst_data_dir.mkdir(parents=True)
    src_worlds_path = src_data_dir / "worlds.json"
    dst_worlds_path = dst_data_dir / "worlds.json"
    src_worlds_path.write_text(json.dumps(src_reg))
    dst_worlds_path.write_text(json.dumps(dst_reg))
    assert _extract_zmap_vocab_from_worlds_json(src_worlds_path)["release"] == releases_10

    src_parts = [
        [names_4.index(w["name"]), releases_10.index(w["release"]), tunes_14.index(w["tune"])]
        for w in src_reg["worlds"]
    ]
    dst_parts = [
        [names_4.index(w["name"]), releases_9.index(w["release"]), tunes_14.index(w["tune"])]
        for w in dst_reg["worlds"]
    ]

    z_src = _VocabZMap(names_4, releases_10, tunes_14, src_parts, ndial=4, zdim=16, seed=101)
    c_src = make_multichan_composition(
        ucat,
        z_src,
        channels=("nu14_Ar40",),
        device="cpu",
        seed=102,
        small=True,
        rate_head=True,
        rate_knots=5,
        e_lo=0.11,
        e_hi=9.0,
        slot_cap=33,
    )
    k_src = _SyntheticK91V2Model(capacity=33)
    k_src.zp_map = z_src
    ctx_src = nn.Linear(8, 8)
    net_src = nn.ModuleDict({"composition": c_src, "kinematics": k_src, "context": ctx_src, "zmap": z_src})
    ema_src = ParameterEMA(net_src)
    with torch.no_grad():
        # Distinct per-row signature + EMA offset so we verify EMA (not raw) is copied with exact -1 shift!
        for r_idx in range(10):
            z_src.e_release.weight[r_idx].fill_(float(r_idx) * 10.0)
        ema_src.shadow["composition.label_map.e_release.weight"].copy_(z_src.e_release.weight + 0.33)
        ema_src.shadow["composition.label_map.e_name.weight"].add_(0.17)
        ema_src.shadow["composition.label_map.e_tune.weight"].add_(0.29)
    ema_src.updates = 100000
    expected_src_ema_rel = ema_src.shadow["composition.label_map.e_release.weight"].detach().clone()
    expected_src_ema_name = ema_src.shadow["composition.label_map.e_name.weight"].detach().clone()
    expected_src_ema_tune = ema_src.shadow["composition.label_map.e_tune.weight"].detach().clone()

    # Pre-zmap_vocab checkpoint (NO zmap_vocab key anywhere!)
    ckpt_no_vocab = dict(
        contract=dict(
            version="m2_multichan_trainer_v1",
            e_lo=0.11,
            e_hi=9.0,
            slot_cap=33,
            rate_head=True,
            rate_knots=5,
        ),
        step=100000,
        model=net_src.state_dict(),
        ema=ema_src.state_dict(),
    )
    assert "zmap_vocab" not in ckpt_no_vocab and "zmap_vocab" not in ckpt_no_vocab["contract"]

    def _make_target_net():
        z_dst = _VocabZMap(names_4, releases_9, tunes_14, dst_parts, ndial=4, zdim=16, seed=202)
        c_dst = make_multichan_composition(
            ucat,
            z_dst,
            channels=("nu14_Ar40",),
            device="cpu",
            seed=203,
            small=True,
            rate_head=True,
            rate_knots=8,
            e_lo=0.11,
            e_hi=50.0,
            slot_cap=120,
            allow_high_e_beyond_9_gev=True,
        )
        k_dst = _SyntheticK91V2Model(capacity=33)
        k_dst.zp_map = z_dst
        install_k_model_slot_cap(k_dst, 120)
        ctx_dst = nn.Linear(8, 8)
        net_dst = nn.ModuleDict({"composition": c_dst, "kinematics": k_dst, "context": ctx_dst, "zmap": z_dst})
        ema_dst = ParameterEMA(net_dst)
        return net_dst, ema_dst, c_dst, k_dst, z_dst

    # 1. Fail-closed with actionable --init-from-worlds message when src_vocab is completely missing!
    net_fail, ema_fail, _, _, _ = _make_target_net()
    with pytest.raises(ValueError, match="--init-from-worlds"):
        warm_start_multichan_network(
            net_fail,
            ema_fail,
            ckpt_no_vocab,
            target_slot_cap=120,
            target_e_lo=0.11,
            target_e_hi=50.0,
            weights_mode="ema",
        )

    # 2. Fail-closed if caller passes wrong worlds.json (9-release target file vs 10-release ckpt tensor)!
    with pytest.raises(ValueError, match=r"length \(9\) does not match checkpoint e_release\.weight rows \(10\)"):
        warm_start_multichan_network(
            net_fail,
            ema_fail,
            ckpt_no_vocab,
            target_slot_cap=120,
            target_e_lo=0.11,
            target_e_hi=50.0,
            weights_mode="ema",
            init_from_worlds=dst_worlds_path,
        )

    # 3. Explicit --init-from-worlds path remaps 10 -> 9 releases with exact dst_emb[i] == src_ema_emb[i + 1]!
    net_w, ema_w, c_w, k_w, z_w = _make_target_net()
    orig_wp_w = z_w.world_parts.clone()
    rec_w = warm_start_multichan_network(
        net_w,
        ema_w,
        ckpt_no_vocab,
        target_slot_cap=120,
        target_e_lo=0.11,
        target_e_hi=50.0,
        weights_mode="ema",
        init_from_worlds=src_worlds_path,
    )
    assert rec_w["zmap_vocab_remapped"] is True
    assert rec_w["zmap_remapped_fields"] == ["release"]
    assert rec_w["zmap_vocab_source"] == str(src_worlds_path)
    assert rec_w["src_n_worlds"] == 245 and rec_w["dst_n_worlds"] == 259
    assert rec_w["slot_cap_transition"] == "33 -> 120"
    assert rec_w["rate_knots_transition"] == "5 -> 8"
    for emb_t in (
        c_w.label_map.e_release.weight,
        k_w.zp_map.e_release.weight,
        z_w.e_release.weight,
        ema_w.shadow["composition.label_map.e_release.weight"],
    ):
        assert emb_t.shape == (9, 16)
        for i in range(9):
            assert torch.equal(emb_t[i], expected_src_ema_rel[i + 1]), f"Release row {i} mismatch"
    assert torch.equal(z_w.e_name.weight, expected_src_ema_name)
    assert torch.equal(z_w.e_tune.weight, expected_src_ema_tune)
    assert torch.equal(z_w.world_parts, orig_wp_w) and torch.equal(c_w.label_map.world_parts, orig_wp_w) and torch.equal(k_w.zp_map.world_parts, orig_wp_w)

    # 4. Auto-discovery fallback via saved["args"]["data_dir"] / "worlds.json" (init_from_worlds=None)!
    ckpt_with_args = dict(ckpt_no_vocab, args=dict(data_dir=str(src_data_dir)))
    net_auto, ema_auto, c_auto, k_auto, z_auto = _make_target_net()
    rec_auto = warm_start_multichan_network(
        net_auto,
        ema_auto,
        ckpt_with_args,
        target_slot_cap=120,
        target_e_lo=0.11,
        target_e_hi=50.0,
        weights_mode="ema",
    )
    assert rec_auto["zmap_vocab_remapped"] is True
    assert rec_auto["zmap_remapped_fields"] == ["release"]
    assert rec_auto["zmap_vocab_source"] == str(src_worlds_path)
    for emb_t in (
        c_auto.label_map.e_release.weight,
        k_auto.zp_map.e_release.weight,
        z_auto.e_release.weight,
        ema_auto.shadow["composition.label_map.e_release.weight"],
    ):
        assert emb_t.shape == (9, 16)
        for i in range(9):
            assert torch.equal(emb_t[i], expected_src_ema_rel[i + 1])

    # 5. CLI parser registers --init-from-worlds cleanly!
    trainer_src = (REPO_ROOT / "nutmeg" / "m2" / "trainer.py").read_text()
    assert "--init-from-worlds" in trainer_src
    configure_c_slot_cap(DEFAULT_SLOT_CAP)


def test_exploding_and_nonfinite_gradient_skip_guard_and_contract_compat(monkeypatch):
    """Regression test for Perlmutter Leg 1 step 27,600 (gn_k=1,172,274.375 -> NaN blow-up, #257/#258):
    - Finite exploding grad norms (gn_k > skip_grad_norm_k or gn_c > skip_grad_norm_c) return
      (False, 'skip_exploding'), leave clip rings/weights/EMA untouched, and clear FastFlatGrad buffers.
    - Non-finite grad norms (NaN/Inf) return (False, 'skip_nonfinite') even if thresholds <= 0.
    - Normal grad norms (gn_k=39.0, gn_c=0.5) return (True, 'step') and step cleanly.
    - DDP reduction synchronizes both finiteness and exploding flags across ranks in one all_reduce(MIN).
    - --skip-grad-norm-k / --skip-grad-norm-c are strictly excluded from checkpoint contract for seamless resume.
    """
    import ast

    import torch.distributed as dist

    from nutmeg.m2.fast.trainer_fast import FastFlatGrad
    from nutmeg.m2.trainer import should_step_gradients

    # 1. Exact Perlmutter step-27,600 exploding K spike -> skip_exploding
    ok, status = should_step_gradients(
        torch.tensor(1_172_274.375),
        torch.tensor(0.25),
        skip_grad_norm_k=500.0,
        skip_grad_norm_c=100.0,
    )
    assert (ok, status) == (False, "skip_exploding")

    # Exploding C spike -> skip_exploding
    assert should_step_gradients(torch.tensor(20.0), torch.tensor(250.0), skip_grad_norm_k=500.0, skip_grad_norm_c=100.0) == (
        False,
        "skip_exploding",
    )

    # 2. Non-finite K or C -> skip_nonfinite (always, even when thresholds <= 0)
    assert should_step_gradients(torch.tensor(float("nan")), torch.tensor(0.5)) == (False, "skip_nonfinite")
    assert should_step_gradients(torch.tensor(39.0), torch.tensor(float("inf"))) == (False, "skip_nonfinite")
    assert should_step_gradients(
        torch.tensor(float("nan")), torch.tensor(0.5), skip_grad_norm_k=0.0, skip_grad_norm_c=0.0
    ) == (False, "skip_nonfinite")

    # 3. Normal norms & exact boundary -> step; thresholds <= 0 disable exploding guard cleanly
    assert should_step_gradients(torch.tensor(39.0), torch.tensor(0.5), skip_grad_norm_k=500.0, skip_grad_norm_c=100.0) == (
        True,
        "step",
    )
    assert should_step_gradients(torch.tensor(500.0), torch.tensor(100.0), skip_grad_norm_k=500.0, skip_grad_norm_c=100.0) == (
        True,
        "step",
    )
    assert should_step_gradients(
        torch.tensor(1_172_274.375), torch.tensor(250.0), skip_grad_norm_k=0.0, skip_grad_norm_c=0.0
    ) == (True, "step")

    # 4. DDP single all_reduce(MIN) synchronization across ranks
    seen_ops = []

    def _fake_all_reduce_exploding(tensor, op=None):
        seen_ops.append(op)
        # Simulate another rank being finite (1) but exploding (0) while local rank is (1, 1)
        tensor[0] = torch.minimum(tensor[0], torch.tensor(1, dtype=tensor.dtype))
        tensor[1] = torch.minimum(tensor[1], torch.tensor(0, dtype=tensor.dtype))

    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce_exploding)
    assert should_step_gradients(torch.tensor(39.0), torch.tensor(0.5), ddp=True) == (False, "skip_exploding")
    assert seen_ops == [dist.ReduceOp.MIN]

    def _fake_all_reduce_nonfinite(tensor, op=None):
        # Simulate another rank seeing NaN (0, 0) while local rank is exploding (1, 0)
        tensor.zero_()

    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce_nonfinite)
    assert should_step_gradients(torch.tensor(1_172_274.375), torch.tensor(0.25), ddp=True) == (False, "skip_nonfinite")

    # 5. FastFlatGrad + Adam + clip_ring + ParameterEMA skip-vs-step state invariants
    mod_k = nn.Linear(4, 2, bias=False)
    mod_c = nn.Linear(4, 2, bias=False)
    net = nn.ModuleDict({"k": mod_k, "c": mod_c})
    k_flat = FastFlatGrad(list(mod_k.parameters()), world=1, compute_noise=False)
    c_flat = FastFlatGrad(list(mod_c.parameters()), world=1, compute_noise=False)
    opt = torch.optim.Adam([{"params": list(mod_k.parameters()), "lr": 1e-2}, {"params": list(mod_c.parameters()), "lr": 1e-2}])
    ema = ParameterEMA(net, decay=0.999)
    clip_k_ring = torch.zeros(256, dtype=torch.float32)
    clip_c_ring = torch.zeros(256, dtype=torch.float32)
    clip_k_n = 0
    clip_c_n = 0

    w_k_init = mod_k.weight.detach().clone()
    w_c_init = mod_c.weight.detach().clone()
    ema_k_init = ema.shadow["k.weight"].detach().clone()

    # Inject exact 1,172,274.375 norm on K and 0.5 on C
    k_flat.zero()
    c_flat.zero()
    with torch.no_grad():
        k_flat.flat[0] = 1_172_274.375
        c_flat.flat[0] = 0.5
    gn_k = torch.linalg.vector_norm(k_flat.flat)
    gn_c = torch.linalg.vector_norm(c_flat.flat)
    step_ok, grad_status = should_step_gradients(gn_k, gn_c, skip_grad_norm_k=500.0, skip_grad_norm_c=100.0)
    assert (step_ok, grad_status) == (False, "skip_exploding")
    if not step_ok:
        k_flat.zero()
        c_flat.zero()
    assert clip_k_n == 0 and clip_c_n == 0 and bool((clip_k_ring == 0).all())
    assert torch.equal(mod_k.weight, w_k_init) and torch.equal(mod_c.weight, w_c_init)
    assert ema.updates == 0 and torch.equal(ema.shadow["k.weight"], ema_k_init)
    assert mod_k.weight.grad is not None and float(mod_k.weight.grad.abs().max().item()) == 0.0
    assert mod_c.weight.grad is not None and float(mod_c.weight.grad.abs().max().item()) == 0.0

    # Normal gradient (39.0, 0.5) steps cleanly and updates clip rings, weights, and EMA
    with torch.no_grad():
        k_flat.flat[0] = 39.0
        c_flat.flat[0] = 0.5
    gn_k = torch.linalg.vector_norm(k_flat.flat)
    gn_c = torch.linalg.vector_norm(c_flat.flat)
    step_ok, grad_status = should_step_gradients(gn_k, gn_c, skip_grad_norm_k=500.0, skip_grad_norm_c=100.0)
    assert (step_ok, grad_status) == (True, "step")
    clip_k_ring[clip_k_n % 256] = gn_k.float()
    clip_k_n += 1
    clip_c_ring[clip_c_n % 256] = gn_c.float()
    clip_c_n += 1
    opt.step()
    ema.update(net)
    assert clip_k_n == 1 and clip_c_n == 1 and float(clip_k_ring[0].item()) == pytest.approx(39.0, abs=1e-4)
    assert not torch.equal(mod_k.weight, w_k_init) and ema.updates == 1

    # 6. Verify CLI flags exist with defaults (500.0 / 100.0) and are strictly ABSENT from checkpoint contract!
    trainer_src = (REPO_ROOT / "nutmeg" / "m2" / "trainer.py").read_text()
    assert "--skip-grad-norm-k" in trainer_src and "--skip-grad-norm-c" in trainer_src
    assert "SKIP_EXPLODING_GRAD_STEP" in trainer_src and "SKIP_NONFINITE_STEP" in trainer_src
    tree = ast.parse(trainer_src)
    contract_keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "contract" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "dict"
        ):
            contract_keys.update(kw.arg for kw in node.value.keywords if kw.arg is not None)
    assert "slot_cap" in contract_keys and "lr_k" in contract_keys
    assert "skip_grad_norm_k" not in contract_keys and "skip_grad_norm_c" not in contract_keys


def test_wd_k_other_ema_recovery_k_weight_norms_and_contract_compat(monkeypatch):
    """Unit tests for #269 K stability & recovery upgrade:
    - collect_wd_k_other_params excludes role59/xin59/xs_head (no double-decay), zmap, and nn.Embedding,
      separating normalization .weight (LayerNorm, _RMSNorm, custom trunk90.RMSNorm -> decay toward 1.0)
      from all other weights/biases (phi_head, psi_head, norm2.bias, etc. -> decay toward 0.0).
    - recover_from_ema_and_reset_optimizer copies EMA -> RAW, broadcasts rank 0 + re-syncs EMA under DDP,
      and clears ONLY K Adam state while leaving C Adam moments untouched.
    - compute_k_weight_norms extracts k_phi_max, k_psi_max, k_enc_norm2_max, k_max_param accurately.
    - Contract backward-compatibility: wd_k_other=0.0 & aux_lambda=0.3 omitted from base contract,
      recovery & skip-norm flags strictly excluded from contract.
    """
    import ast

    import torch.distributed as dist

    from nutmeg.m2.kinematics import _RMSNorm
    from nutmeg.m2.trainer import (
        collect_wd_k_other_params,
        compute_k_weight_norms,
        recover_from_ema_and_reset_optimizer,
    )

    class RMSNorm(nn.Module):
        """Mirrors trunk90.RMSNorm (custom RMSNorm class outside torch.nn and kinematics._RMSNorm)."""

        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))

    class _MiniK(nn.Module):
        def __init__(self, zmap_mod: nn.Module):
            super().__init__()
            self.step = nn.Embedding(120, 8)
            self.role59 = nn.Linear(8, 8)
            self.xin59 = nn.Linear(8, 8)
            self.xs_head = nn.Linear(8, 4)
            self.phi_head = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 4))
            self.psi_head = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 4))
            self.encoder = nn.Module()
            self.encoder.decoder = nn.Module()
            layer0 = nn.Module()
            layer1 = nn.Module()
            layer1.norm2 = nn.LayerNorm(8)
            layer1.in_proj_bias = nn.Parameter(torch.full((8,), 12.0))
            self.encoder.decoder.layers = nn.ModuleList([layer0, layer1])
            self.trunk_rms = RMSNorm(8)
            self.film_rms = _RMSNorm(8)
            self.zp_map = zmap_mod  # shared zmap attached inside K (as zp.install.install_k does!)

    class _MiniCtx(nn.Module):
        def __init__(self):
            super().__init__()
            self.identity = nn.Embedding(32, 8)
            self.proj = nn.Linear(8, 8)
            self.norm = nn.LayerNorm(8)

    zmap_mod = nn.Module()
    zmap_mod.e_name = nn.Embedding(4, 16)
    zmap_mod.dial = nn.Linear(4, 16)

    k_mod = _MiniK(zmap_mod)
    ctx_mod = _MiniCtx()
    c_mod = nn.Linear(8, 4)
    net = nn.ModuleDict({"composition": c_mod, "kinematics": k_mod, "context": ctx_mod, "zmap": zmap_mod})

    # 1. collect_wd_k_other_params partition & exact exclusions
    stock_decay_tuples = [
        (nm, p)
        for nm, p in k_mod.named_parameters()
        if any(nm.startswith(pref) for pref in ("role59.", "xin59.", "xs_head."))
    ]
    zmap_params = list(zmap_mod.parameters())
    zero_p, norm_one_p = collect_wd_k_other_params(
        k_mod,
        ctx_mod,
        exclude_params=stock_decay_tuples,
        zmap_params=zmap_params,
    )
    zero_ids = {id(p) for p in zero_p}
    norm_one_ids = {id(p) for p in norm_one_p}
    assert zero_ids.isdisjoint(norm_one_ids)
    # Exclusions: role59/xin59/xs_head, zmap (both Embedding & Linear!), and all Embeddings
    for _, p in stock_decay_tuples:
        assert id(p) not in zero_ids and id(p) not in norm_one_ids
    for p in zmap_params:
        assert id(p) not in zero_ids and id(p) not in norm_one_ids
    for emb_w in (k_mod.step.weight, ctx_mod.identity.weight):
        assert id(emb_w) not in zero_ids and id(emb_w) not in norm_one_ids
    # Normalization .weight -> norm_one_decay (LayerNorm, _RMSNorm, custom trunk90.RMSNorm)
    for nw in (
        k_mod.encoder.decoder.layers[1].norm2.weight,
        k_mod.trunk_rms.weight,
        k_mod.film_rms.weight,
        ctx_mod.norm.weight,
    ):
        assert id(nw) in norm_one_ids
    # Norm biases & all non-excluded linear/custom weights/biases -> zero_decay
    for zp in (
        k_mod.encoder.decoder.layers[1].norm2.bias,
        k_mod.encoder.decoder.layers[1].in_proj_bias,
        k_mod.phi_head[4].weight,
        k_mod.psi_head[4].weight,
        ctx_mod.proj.weight,
        ctx_mod.norm.bias,
    ):
        assert id(zp) in zero_ids

    # Apply one decoupled decay step (lr=1e-3, wd=0.03): norm .weight decays toward 1.0, zero_p toward 0.0!
    with torch.no_grad():
        k_mod.encoder.decoder.layers[1].norm2.weight.fill_(25.0)
        k_mod.trunk_rms.weight.fill_(1.0)
        k_mod.encoder.decoder.layers[1].norm2.bias.fill_(20.0)
        k_mod.role59.weight.fill_(7.0)
        zmap_mod.dial.weight.fill_(5.0)
        factor = 1.0 - 1e-3 * 0.03
        torch._foreach_mul_(zero_p, factor)
        torch._foreach_mul_(norm_one_p, factor)
        torch._foreach_add_(norm_one_p, 1.0 - factor)
    assert float(k_mod.encoder.decoder.layers[1].norm2.weight[0].item()) == pytest.approx(25.0 * factor + (1.0 - factor), abs=5e-6)
    assert float(k_mod.trunk_rms.weight[0].item()) == pytest.approx(1.0, abs=1e-6)  # exact fixed point at 1.0!
    assert float(k_mod.encoder.decoder.layers[1].norm2.bias[0].item()) == pytest.approx(20.0 * factor, abs=5e-6)
    assert float(k_mod.role59.weight[0, 0].item()) == 7.0  # untouched (no double-decay)
    assert float(zmap_mod.dial.weight[0, 0].item()) == 5.0  # untouched (zmap excluded)

    # 2. compute_k_weight_norms telemetry
    with torch.no_grad():
        for p in k_mod.parameters():
            p.fill_(0.5)
        k_mod.phi_head[4].weight[0, 0] = -138.04
        k_mod.psi_head[4].weight[0, 0] = 48.29
        k_mod.encoder.decoder.layers[1].norm2.weight[0] = 26.83
        k_mod.encoder.decoder.layers[1].norm2.bias[0] = -23.59
        k_mod.role59.weight[0, 0] = 150.25
    kn = compute_k_weight_norms(k_mod)
    assert kn == dict(k_phi_max=138.04, k_psi_max=48.29, k_enc_norm2_max=26.83, k_max_param=150.25)

    # 3. recover_from_ema_and_reset_optimizer: EMA -> RAW, clears ONLY K Adam state, keeps C Adam intact!
    k_group_params = [p for p in list(k_mod.parameters()) + list(ctx_mod.parameters()) if id(p) not in {id(z) for z in zmap_params}] + zmap_params
    c_params = list(c_mod.parameters())
    opt = torch.optim.Adam(
        [
            {"params": k_group_params, "lr": 1e-3, "base_lr": 1e-3},
            {"params": c_params, "lr": 1e-3, "base_lr": 1e-3},
        ]
    )
    ema = ParameterEMA(net, decay=0.999)
    # Run 2 steps so BOTH K and C have non-empty Adam moment buffers
    for _ in range(2):
        opt.zero_grad()
        loss = sum(p.square().sum() for p in k_group_params) + sum(p.square().sum() for p in c_params)
        loss.backward()
        opt.step()
    assert all(p in opt.state for p in k_group_params) and all(p in opt.state for p in c_params)
    c_state_before = {id(p): opt.state[p]["exp_avg"].detach().clone() for p in c_params}
    clean_phi_ema = ema.shadow["kinematics.phi_head.4.weight"].detach().clone()

    # Corrupt RAW K weights severely
    with torch.no_grad():
        k_mod.phi_head[4].weight.add_(500.0)
    assert not torch.equal(k_mod.phi_head[4].weight, clean_phi_ema)

    cleared = recover_from_ema_and_reset_optimizer(net, ema, opt, k_group_idx=0, ddp=False)
    assert cleared == len(k_group_params)
    assert torch.equal(k_mod.phi_head[4].weight, clean_phi_ema)
    assert all(p not in opt.state for p in k_group_params)
    assert all(p in opt.state and torch.equal(opt.state[p]["exp_avg"], c_state_before[id(p)]) for p in c_params)

    # DDP broadcast sync check: rank 0 broadcast updates BOTH raw weights AND ema.shadow!
    bcast_calls = 0

    def _fake_broadcast(tensor, src=0):
        nonlocal bcast_calls
        assert src == 0
        bcast_calls += 1
        tensor.fill_(3.25)

    monkeypatch.setattr(dist, "broadcast", _fake_broadcast)
    recover_from_ema_and_reset_optimizer(net, ema, opt, k_group_idx=0, ddp=True)
    assert bcast_calls == sum(1 for _ in net.parameters())
    assert bool((k_mod.phi_head[4].weight == 3.25).all())
    assert bool((ema.shadow["kinematics.phi_head.4.weight"] == 3.25).all())

    # 4. Contract backward-compat & telemetry tag presence in trainer.py
    trainer_src = (REPO_ROOT / "nutmeg" / "m2" / "trainer.py").read_text()
    for token in (
        "--wd-k-other",
        "--aux-lambda",
        "--recover-after-skips",
        "--max-recovers",
        "--recover-lr-damp",
        "AUTO_RECOVER_EMA_TO_RAW",
        "ABORT_CONSEC_SKIPS_EXHAUSTED",
        "diag/k_phi_max",
        "diag/k_psi_max",
        "diag/k_enc_norm2_max",
        "diag/k_max_param",
        "diag/consec_skips",
        "diag/recover_count",
        "diag/k_lr_damp",
    ):
        assert token in trainer_src, f"Missing expected trainer token: {token}"

    tree = ast.parse(trainer_src)
    base_contract_keys: set[str] = set()
    assigned_contract_keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "contract" for t in node.targets)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "dict"
        ):
            base_contract_keys.update(kw.arg for kw in node.value.keywords if kw.arg is not None)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if (
                    isinstance(t, ast.Subscript)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "contract"
                    and isinstance(t.slice, ast.Constant)
                    and isinstance(t.slice.value, str)
                ):
                    assigned_contract_keys.add(t.slice.value)
    # Default wd_k_other=0.0 & aux_lambda=0.3 omitted from base contract dict, stamped only conditionally
    assert "wd_k_other" not in base_contract_keys and "aux_lambda" not in base_contract_keys
    assert "wd_k_other" in assigned_contract_keys and "aux_lambda" in assigned_contract_keys
    # Recovery & skip-norm flags MUST NEVER enter contract
    all_contract_keys = base_contract_keys | assigned_contract_keys
    for excluded in ("skip_grad_norm_k", "skip_grad_norm_c", "recover_after_skips", "max_recovers", "recover_lr_damp"):
        assert excluded not in all_contract_keys, f"{excluded} must remain outside checkpoint contract"


def _load_script_module(mod_name: str, rel_path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validators_high_e_cap120_contract_and_wiring() -> None:
    """Verify both M2 validation scripts resolve and wire high-E (50 GeV, cap=120, rate_knots=8) contracts."""
    import ast

    val_phys = _load_script_module("val_m2_phys_highe_test", "scripts/validate_m2_multichan_physics.py")
    val_full = _load_script_module("val_m2_full_highe_test", "scripts/validate_m2_multichan_full_matrix.py")

    reg_legacy = {"e_lo": 0.11, "e_hi": 9.0}
    reg_high_e = {
        "e_lo": 0.11,
        "e_hi": 50.0,
        "allow_high_e_beyond_9_gev": True,
        "legacy_e_hi_cap": 8.0,
        "slot_cap": 120,
    }
    ckpt_legacy = {
        "contract": {"e_lo": 0.11, "e_hi": 9.0, "slot_cap": 33, "rate_head": True, "rate_knots": 5},
        "model": {},
    }
    ckpt_high_e = {
        "contract": {
            "e_lo": 0.11,
            "e_hi": 50.0,
            "allow_high_e_beyond_9_gev": True,
            "legacy_e_hi_cap": 8.0,
            "slot_cap": 120,
            "rate_head": True,
            "rate_knots": 8,
            "k_backbone": "base",
        },
        "model": {},
    }

    for mod in (val_phys, val_full):
        c_leg = mod.resolve_validation_contract(ckpt_legacy, reg_legacy)
        assert c_leg["e_lo"] == pytest.approx(0.11)
        assert c_leg["e_hi"] == pytest.approx(9.0)
        assert c_leg["allow_high_e_beyond_9_gev"] is False
        assert c_leg["slot_cap"] == 33
        assert c_leg["rate_head"] is True
        assert c_leg["rate_knots"] == 5

        c_hi = mod.resolve_validation_contract(ckpt_high_e, reg_high_e)
        assert c_hi["e_lo"] == pytest.approx(0.11)
        assert c_hi["e_hi"] == pytest.approx(50.0)
        assert c_hi["allow_high_e_beyond_9_gev"] is True
        assert c_hi["slot_cap"] == 120
        assert c_hi["rate_head"] is True
        assert c_hi["rate_knots"] == 8

        # Inheriting high-E support from registry when ckpt contract omits energy bounds
        c_inh = mod.resolve_validation_contract({"contract": {}, "model": {}}, reg_high_e)
        assert c_inh["e_hi"] == pytest.approx(50.0)
        assert c_inh["allow_high_e_beyond_9_gev"] is True
        assert c_inh["slot_cap"] == 120

        # Checkpoint opting in via legacy_e_hi_cap even against legacy registry
        c_cap = mod.resolve_validation_contract(
            {"contract": {"e_lo": 0.11, "e_hi": 50.0, "legacy_e_hi_cap": 8.0, "slot_cap": 120}, "model": {}},
            reg_legacy,
        )
        assert c_cap["e_hi"] == pytest.approx(50.0)
        assert c_cap["allow_high_e_beyond_9_gev"] is True
        assert c_cap["slot_cap"] == 120

        # Fail-closed when neither checkpoint nor registry opts into >9 GeV
        with pytest.raises(ValueError, match="9-10 GeV"):
            mod.resolve_validation_contract({"contract": {"e_lo": 0.11, "e_hi": 50.0}, "model": {}}, reg_legacy)

    # AST call-site verification across BOTH validator scripts
    for rel_path in ("scripts/validate_m2_multichan_physics.py", "scripts/validate_m2_multichan_full_matrix.py"):
        src = (REPO_ROOT / rel_path).read_text()
        tree = ast.parse(src)
        comp_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "make_multichan_composition"
        ]
        assert len(comp_calls) == 1, f"Expected 1 make_multichan_composition call in {rel_path}"
        comp_kw = {kw.arg for kw in comp_calls[0].keywords if kw.arg is not None}
        for req_kw in ("rate_head", "rate_knots", "e_lo", "e_hi", "slot_cap", "allow_high_e_beyond_9_gev"):
            assert req_kw in comp_kw, f"{rel_path} make_multichan_composition missing kwarg {req_kw}"

        k_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "build_multichan_k"
        ]
        assert len(k_calls) == 1, f"Expected 1 build_multichan_k call in {rel_path}"
        k_kw = {kw.arg for kw in k_calls[0].keywords if kw.arg is not None}
        assert "slot_cap" in k_kw and "k_backbone" in k_kw

        load_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "load_multichan_network_state_dict"
        ]
        assert len(load_calls) == 1, f"Expected load_multichan_network_state_dict in {rel_path}"

        raw_net_loads = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "load_state_dict"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "network"
        ]
        assert not raw_net_loads, f"{rel_path} must not call bare network.load_state_dict"

    phys_src = (REPO_ROOT / "scripts/validate_m2_multichan_physics.py").read_text()
    for token in ("high_e_ge_10gev", "slot_cap=val_contract", "rate_knots=val_contract", "allow_high_e_beyond_9_gev=val_contract"):
        assert token in phys_src


def test_validate_physics_high_e_slice_specs_errorbars_and_scorecard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify High-E (>=10 GeV) slice specs, filtering/invariants, truth+gen error bars, and scorecard metadata."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.axes
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    val_phys = _load_script_module("val_m2_phys_slice_test", "scripts/validate_m2_multichan_physics.py")

    expected_ranges = {
        "E_nu": (10.0, 50.0),
        "E_lep": (0.0, 45.0),
        "cos_lep": (-1.0, 1.0),
        "Q2": (0.0, 30.0),
        "omega": (0.0, 40.0),
        "W_had": (0.8, 9.0),
        "E_avail": (0.0, 30.0),
        "p_p1": (0.0, 8.0),
        "p_pi1": (0.0, 8.0),
        "n_vis": (1, 35),
        "n_p": (0, 15),
        "n_n": (0, 15),
    }
    spec_ranges = {k: rng for k, _lbl, rng, _nb, _is_int in val_phys.HIGH_E_GE_10GEV_SPECS}
    assert spec_ranges == expected_ranges

    rng = np.random.default_rng(20261206)

    def _make_obs(e_nu: np.ndarray, cc_flag: np.ndarray, topo: np.ndarray) -> dict[str, np.ndarray]:
        n = len(e_nu)
        return dict(
            E_nu=e_nu,
            has_cc=cc_flag.astype(np.int32),
            E_lep=np.clip(0.55 * e_nu, 0.2, 44.0),
            cos_lep=rng.uniform(-0.8, 0.99, size=n),
            Q2=rng.uniform(0.1, 25.0, size=n),
            omega=np.clip(0.45 * e_nu, 0.1, 38.0),
            W_had=rng.uniform(0.95, 8.5, size=n),
            E_avail=rng.uniform(0.2, 26.0, size=n),
            p_p1=rng.uniform(0.1, 7.5, size=n),
            p_pi1=rng.uniform(0.1, 7.0, size=n),
            n_vis=rng.integers(2, 34, size=n).astype(np.float64),
            n_p=rng.integers(0, 14, size=n).astype(np.float64),
            n_n=rng.integers(0, 14, size=n).astype(np.float64),
            topo=topo.astype(np.int32),
        )

    # 1. Fewer than 50 inclusive E_nu >= 10 GeV rows -> returns None even with extra zsel==1 CC-only high-E rows
    n_few_inc, n_few_cc = 49, 30
    e_few = np.concatenate([rng.uniform(10.5, 49.0, n_few_inc), rng.uniform(12.0, 48.0, n_few_cc)])
    zsel_few = np.concatenate([np.zeros(n_few_inc, dtype=np.int64), np.ones(n_few_cc, dtype=np.int64)])
    obs_few = _make_obs(e_few, np.ones_like(zsel_few), np.zeros_like(zsel_few))
    assert (
        val_phys.extract_high_e_slice(
            obs_few,
            obs_few,
            zsel_few,
            n_slots_truth=np.full(len(e_few), 40, dtype=np.int64),
            n_slots_gen=np.full(len(e_few), 38, dtype=np.int64),
            lab_closure=np.full(len(e_few), 1e-13),
            ledger_ok=np.ones(len(e_few), dtype=bool),
        )
        is None
    )

    # 2. Mixed dataset: 40 low-E (zsel=0), 80 high-E inclusive (zsel=0), 20 high-E CC-only (zsel=1)
    n_lo, n_hi_inc, n_hi_cc = 40, 80, 20
    e_mix = np.concatenate([
        rng.uniform(0.5, 8.5, n_lo),
        rng.uniform(10.0, 49.5, n_hi_inc),
        rng.uniform(15.0, 49.0, n_hi_cc),
    ])
    zsel_mix = np.concatenate([
        np.zeros(n_lo, dtype=np.int64),
        np.zeros(n_hi_inc, dtype=np.int64),
        np.ones(n_hi_cc, dtype=np.int64),
    ])
    cc_t = np.concatenate([np.ones(n_lo), np.array([1] * 60 + [0] * 20), np.ones(n_hi_cc)])
    cc_g = np.concatenate([np.ones(n_lo), np.array([1] * 56 + [0] * 24), np.ones(n_hi_cc)])
    topo_t = np.where(cc_t == 1, 5, 6)
    topo_g = np.where(cc_g == 1, 5, 6)
    obs_t = _make_obs(e_mix, cc_t, topo_t)
    obs_g = _make_obs(e_mix, cc_g, topo_g)

    # Plant sentinel maxima outside the qualifying inclusive high-E slice to verify exact masking!
    ns_t = np.concatenate([np.full(n_lo, 95), np.linspace(12, 74, n_hi_inc, dtype=np.int64), np.full(n_hi_cc, 111)])
    ns_g = np.concatenate([np.full(n_lo, 98), np.linspace(10, 68, n_hi_inc, dtype=np.int64), np.full(n_hi_cc, 115)])
    lc = np.concatenate([np.full(n_lo, 9.9e-7), np.linspace(1e-14, 3.5e-13, n_hi_inc), np.full(n_hi_cc, 8.8e-7)])
    lg = np.concatenate([np.zeros(n_lo, dtype=bool), np.array([True] * 79 + [False]), np.zeros(n_hi_cc, dtype=bool)])

    res = val_phys.extract_high_e_slice(
        obs_t, obs_g, zsel_mix, n_slots_truth=ns_t, n_slots_gen=ns_g, lab_closure=lc, ledger_ok=lg
    )
    assert res is not None
    ot_hi, og_hi, entry = res
    assert len(ot_hi["E_nu"]) == n_hi_inc and len(og_hi["E_nu"]) == n_hi_inc
    assert entry["n_valid"] == n_hi_inc
    assert entry["max_n_slots_truth"] == 74
    assert entry["max_n_slots_gen"] == 68
    assert entry["max_lab_closure_GeV"] == pytest.approx(3.5e-13)
    assert entry["ledger_exact_frac"] == pytest.approx(79.0 / 80.0)
    assert entry["cc_frac_truth"] == pytest.approx(0.75)
    assert entry["cc_frac_gen"] == pytest.approx(0.70)
    assert entry["topo_tvd"] == pytest.approx(0.05)

    # 3. Verify _plot_panel_grid draws BOTH truth (#1f77b4) & gen (#d62728) error bars + writes CSVs/manifest
    ebar_colors: list[str] = []
    orig_errorbar = matplotlib.axes.Axes.errorbar

    def _spy_errorbar(self, *args, **kwargs):
        ebar_colors.append(str(kwargs.get("ecolor", "")))
        return orig_errorbar(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "errorbar", _spy_errorbar)

    plots_dir = tmp_path / "plots"
    pdata_dir = tmp_path / "plot_data"
    plots_dir.mkdir()
    pdata_dir.mkdir()
    manifest_rows: list[dict] = []
    pdf_path = tmp_path / "master_plots.pdf"
    captured_suptitles: list[str] = []
    orig_suptitle = plt.Figure.suptitle

    def _spy_suptitle(self, t, *args, **kwargs):
        captured_suptitles.append(str(t))
        return orig_suptitle(self, t, *args, **kwargs)

    monkeypatch.setattr(plt.Figure, "suptitle", _spy_suptitle)

    with PdfPages(pdf_path) as pdf:
        metrics = val_phys._plot_panel_grid(
            "nu14_Ar40 High-E Test",
            ot_hi,
            og_hi,
            val_phys.HIGH_E_GE_10GEV_SPECS,
            plots_dir / "30_nu14_Ar40_high_e_ge10gev.png",
            pdata_dir,
            "nu14_Ar40_high_e_ge10gev",
            manifest_rows,
            pdf,
            gen_label="M2 step-100,000 EMA",
        )
        val_phys._plot_scorecard_page(
            100000,
            "/tmp/step_0100000.pt",
            {
                "nu14_Ar40": dict(
                    n_valid=80,
                    valid_frac=1.0,
                    max_lab_closure_GeV=3.5e-13,
                    ledger_exact_frac=1.0,
                    cc_frac_truth=0.75,
                    cc_frac_gen=0.70,
                    topo_tvd=0.05,
                    metrics=metrics,
                )
            },
            {
                "GENIE/G18_10a_02_11a": dict(
                    mode="Inclusive",
                    n_truth=80,
                    n_gen=80,
                    cc_frac_truth=0.75,
                    cc_frac_gen=0.70,
                    topo_tvd=0.05,
                    metrics=metrics,
                )
            },
            plots_dir / "00_scorecard.png",
            pdf,
            val_contract={"slot_cap": 120, "e_lo": 0.11, "e_hi": 50.0},
            weight_tag="EMA",
        )

    assert len(metrics) == 12
    assert ebar_colors.count("#1f77b4") == 12, f"Expected 12 truth errorbar calls, got {ebar_colors}"
    assert ebar_colors.count("#d62728") == 12, f"Expected 12 gen errorbar calls, got {ebar_colors}"
    assert len(manifest_rows) == 12
    for row in manifest_rows:
        assert (tmp_path / row["csv_file"]).exists()
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
    assert any("slot_cap=120" in s and "[0.11, 50) GeV" in s for s in captured_suptitles), captured_suptitles







