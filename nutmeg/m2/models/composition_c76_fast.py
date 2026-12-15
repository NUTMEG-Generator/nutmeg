"""Fast compiled bucketed scoring, rate-head evaluation, and feature prep for CompositionGeneratorC76."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .composition_c76 import CompositionGeneratorC76

import math
from collections.abc import Mapping
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channels import DEFAULT_E_HI, DEFAULT_E_LO
from .rate_head import log_s_interval_mass
from .reaction_tables import (
    targets_from_rows_multichan,
)
from .zmap import pack_z_payload, z_of_payload

NF: int = 8
NMIX: int = 16
LOGS_MIN: float = -7.0
LOGS_MAX: float = 3.0
U_EPS: float = 1e-12
S_INIT_LOGS: float = -1.0

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _mass_prefix_kernel(
        masses,
        lengths,
        out,
        rows,
        mass_row,
        mass_column,
        length_row,
        out_row,
        out_column,
        SLOTS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        active = row < rows
        length = tl.load(lengths + row * length_row, mask=active, other=0)
        cumulative = tl.full((BLOCK,), 0.0, tl.float64)
        for slot in range(SLOTS):
            mass = tl.load(masses + row * mass_row + slot * mass_column, mask=active, other=0.0)
            cumulative = tl.where(slot < length, cumulative + mass, cumulative)
            tl.store(out + row * out_row + (slot + 1) * out_column, cumulative, mask=active)


def _eager_mass_prefix(masses: torch.Tensor, n: torch.Tensor, mc: torch.Tensor) -> None:
    use = torch.arange(masses.size(1), device=masses.device)[None] < n[:, None]
    cumulative = torch.zeros_like(mc[:, 0])
    for index in range(masses.size(1)):
        cumulative = torch.where(use[:, index], cumulative + masses[:, index], cumulative)
        mc[:, index + 1] = cumulative


def _serial_mass_prefix(masses: torch.Tensor, n: torch.Tensor, mc: torch.Tensor) -> None:
    rows, slots = masses.shape
    if not rows:
        return
    if (
        not _HAS_TRITON
        or not mc.is_cuda
        or masses.dtype != torch.float64
        or mc.dtype != torch.float64
        or n.dtype not in (torch.int32, torch.int64)
        or masses.requires_grad
        or mc.requires_grad
    ):
        _eager_mass_prefix(masses, n, mc)
        return
    block = 32
    _mass_prefix_kernel[(triton.cdiv(rows, block),)](
        masses,
        n,
        mc,
        rows,
        *masses.stride(),
        n.stride(0),
        *mc.stride(),
        slots,
        block,
        num_warps=1,
        enable_fp_fusion=False,
    )


def support_record(m1: float, m2: float, e_lo: float = DEFAULT_E_LO, e_hi: float = DEFAULT_E_HI) -> dict[str, Any]:
    s_lo = m1 * m1 + m2 * m2 + 2.0 * e_lo * m2
    s_hi = m1 * m1 + m2 * m2 + 2.0 * e_hi * m2
    return dict(
        E_lo=float(e_lo),
        E_hi=float(e_hi),
        m1=float(m1),
        m2=float(m2),
        s_lo=float(s_lo),
        s_hi=float(s_hi),
        frame="second initial particle at rest; first along +z",
    )


def s_of_rows(rows: Mapping[str, Any]) -> torch.Tensor:
    p = rows["initial_p4"].double()
    m = rows["initial_mask"].bool() if "initial_mask" in rows else torch.ones(p.shape[:2], dtype=torch.bool, device=p.device)
    p_tot = (p * m[..., None]).sum(1)
    return p_tot[:, 0].square() - p_tot[:, 1:].square().sum(-1)


def init_features_from_rows(rows: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    p = rows["initial_p4"].double()
    m2 = (p[..., 0].square() - p[..., 1:].square().sum(-1)).clamp_min(0.0)
    out: dict[str, torch.Tensor] = dict(
        sid=rows["initial_species_id"].long() if "initial_species_id" in rows else torch.zeros(len(p), 2, dtype=torch.long, device=p.device),
        mass=m2.sqrt(),
        s=s_of_rows(rows),
        W=rows["W"].double(),
    )
    for k in ("zp_world", "zp_dial", "zp_free", "zp_sfac"):
        if k in rows and rows[k] is not None:
            out[k] = rows[k]
    return out


init_features = init_features_from_rows


def rows_with_s(
    rows: Mapping[str, Any],
    s: torch.Tensor,
    kmag_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    scalar_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> dict[str, Any]:
    """Rebuild initial-state fields for a new CM squared energy ``s``."""
    r = dict(rows)
    p = rows["initial_p4"].double().clone()
    pi = rows["projectile_index"].long()
    ar = torch.arange(len(p), device=p.device)
    tgt = 1 - pi
    m2 = (p[ar, tgt, 0].square() - p[ar, tgt, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    assert float(p[ar, tgt, 1:].abs().max()) == 0.0, "free s needs the second particle at rest"
    m1 = (p[ar, pi, 0].square() - p[ar, pi, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    s_d = s.double().to(p.device)
    e_beam = (s_d - m1.square() - m2.square()) / (2.0 * m2)
    k_mag = (e_beam.square() - m1.square()).clamp_min(0.0).sqrt()
    direction = p[ar, pi, 1:] / p[ar, pi, 1:].norm(dim=-1, keepdim=True).clamp_min(1e-300)
    p[ar, pi, 0] = e_beam
    p[ar, pi, 1:] = k_mag[:, None] * direction
    r["initial_p4"] = p.to(rows["initial_p4"].dtype)
    pf = r["initial_p4"].double()
    beam = pf[ar, pi]
    p_tot = pf.sum(1)
    w = (p_tot[:, 0].square() - p_tot[:, 1:].square().sum(-1)).sqrt()
    r["beam"] = beam.to(rows["beam"].dtype)
    r["P"] = p_tot.to(rows["P"].dtype)
    r["W"] = w.to(rows["W"].dtype)
    r["kmag"] = kmag_fn(beam, p_tot, w).to(rows["kmag"].dtype)
    r["scalars"] = scalar_fn(pf[ar, pi, 0], w).to(rows["scalars"].dtype)
    return r


def init_s_head(lin: nn.Linear) -> nn.Linear:
    """Symmetry-breaking spread-v1 initialization for the logistic mixture s-head."""
    with torch.no_grad():
        lin.weight.zero_()
        k = torch.arange(NMIX, dtype=torch.float64)
        u = (k + 0.5) / NMIX
        b = torch.cat((torch.zeros(NMIX, dtype=torch.float64), torch.log(u) - torch.log1p(-u), torch.full((NMIX,), S_INIT_LOGS, dtype=torch.float64)))
        lin.bias.copy_(b.to(lin.bias.dtype))
    return lin


class _FastCPrepFeats(nn.Module):
    """Compiled no_grad post-masks state_features + feats + x_tok + y builder."""

    def __init__(self, ntok: int, eos: int, s_max: int):
        super().__init__()
        self.ntok = int(ntok)
        self.eos = int(eos)
        self.s_max = int(s_max)

    def forward(
        self,
        xc_t: torch.Tensor,
        sl_t: torch.Tensor,
        mc_t: torch.Tensor,
        w: torch.Tensor,
        lcs_f: torch.Tensor,
        x0: torch.Tensor,
        lists_t: torch.Tensor,
        n: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_size, t_len = mc_t.shape
        dev = mc_t.device
        slack = w[:, None] - mc_t - lcs_f
        fin = torch.isfinite(slack)
        sl_cl = torch.where(fin, slack, torch.zeros_like(slack)).clamp_min(0.0)
        xd = xc_t.double()
        i0 = x0.double()[:, None, :]
        f0 = torch.stack(
            (
                (xd[..., 0] - i0[..., 0]) / 8.0,
                (xd[..., 1] - i0[..., 1]) / 8.0,
                xd[..., 2],
                xd[..., 3] - i0[..., 3],
                sl_t.double() / float(self.s_max),
                mc_t.double() / 10.0,
                torch.log1p(sl_cl) / 2.0,
                (~fin | (slack <= 0.0)).double(),
            ),
            dim=-1,
        ).float()
        ar = torch.arange(b_size, device=dev)
        feats = torch.zeros(b_size, t_len + 1, f0.shape[-1], dtype=f0.dtype, device=dev)
        feats[:, :t_len] = f0
        feats[ar, n + 1] = f0[ar, n]
        mask_f = torch.arange(t_len + 1, device=dev)[None, :, None] <= (n + 1)[:, None, None]
        feats = torch.where(mask_f, feats, torch.zeros_like(feats))
        pos = torch.arange(t_len, device=dev)[None]
        lt_n = pos < n[:, None]
        l_cl = lists_t.clamp_min(0)
        x_tok = torch.where(lt_n, l_cl, torch.full((b_size, t_len), self.ntok, dtype=torch.long, device=dev))
        y = torch.where(lt_n, l_cl, torch.full((b_size, t_len), self.eos, dtype=torch.long, device=dev))
        return feats, x_tok, y


class _FastMultiCBucketForward(nn.Module):
    """Parameter-sharing compiled C76 causal SDPA forward with dynamic per-channel (s_lo, s_hi)."""

    def __init__(self, model: "CompositionGeneratorC76", *, ntok: int, u_eps: float, part: torch.Tensor):
        super().__init__()
        self.cls = model.cls
        self.role = model.role
        self.eos = model.eos
        self.pos = model.pos
        self.cond = model.cond
        self.s_in = model.s_in
        self.feat = model.feat
        self.layers = model.tr.layers
        self.norm = model.norm
        self.nfreq = int(model.nfreq)
        self.ntok = int(ntok)
        self.u_eps = float(u_eps)
        dev = model.cls.weight.device
        self.register_buffer("part", part.to(dev), persistent=False)
        self.register_buffer(
            "freq_k",
            torch.arange(1, self.nfreq + 1, device=dev, dtype=torch.float32) * (math.pi / 2.5),
            persistent=False,
        )

    def _cond_features(self, s: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor, s_lo: torch.Tensor, s_hi: torch.Tensor) -> torch.Tensor:
        w = s.double().clamp_min(0.0).sqrt()
        tcm = (w - m1.double() - m2.double()).clamp_min(1e-4)
        lt = torch.log(tcm).float()
        u = ((s.double() - s_lo) / (s_hi - s_lo)).clamp(self.u_eps, 1.0 - self.u_eps)
        y = torch.log(u) - torch.log1p(-u)
        ang = lt[:, None] * self.freq_k[None]
        return torch.cat(
            (lt[:, None], (tcm.float() / 8.0)[:, None], (y.float().clamp(-12.0, 12.0) / 4.0)[:, None], torch.sin(ang), torch.cos(ang)),
            dim=1,
        )

    def forward(
        self,
        cls_i: torch.Tensor,
        s: torch.Tensor,
        m: torch.Tensor,
        zc: torch.Tensor,
        x_tok: torch.Tensor,
        feats: torch.Tensor,
        s_lo: torch.Tensor,
        s_hi: torch.Tensor,
    ) -> torch.Tensor:
        e = self.cls(cls_i) + self.role.weight[0]
        cf = self._cond_features(s, m[:, 0], m[:, 1], s_lo, s_hi)
        prefix = torch.cat((e, self.s_in(cf)[:, None]), dim=1) + zc[:, None].to(e.dtype)
        b_size, lt_len = x_tok.shape
        is_eos = x_tok >= self.ntok
        cl = self.part[x_tok.clamp_max(self.ntok - 1)]
        et = torch.where(is_eos[..., None], self.eos.weight[0].expand(b_size, lt_len, -1), self.cls(cl)) + self.role.weight[1]
        h = torch.cat((prefix, et), dim=1)
        seq_len = h.shape[1]
        h = h + self.pos.weight[None, :seq_len]
        add = self.cond(cf)[:, None] + self.feat(feats[:, : seq_len - 2])
        h = torch.cat((h[:, :2], h[:, 2:] + add), dim=1)
        x = h
        for layer in self.layers:
            nx = layer.norm1(x)
            mha = layer.self_attn
            b_, l_, d_ = nx.shape
            n_h = mha.num_heads
            dh = d_ // n_h
            qkv = F.linear(nx, mha.in_proj_weight, mha.in_proj_bias)
            q, k, v = qkv.view(b_, l_, 3, n_h, dh).unbind(dim=2)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
            x = x + mha.out_proj(a.transpose(1, 2).reshape(b_, l_, d_))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        return self.norm(x)


class _FastMultiCPostHead(nn.Module):
    """Parameter-sharing compiled C head + mode_head + dynamic-support s_logpdf."""

    def __init__(self, model: "CompositionGeneratorC76"):
        super().__init__()
        self.head = model.head
        self.mode_head = model.mode_head
        self.s_head = model.s_head
        self.s_loss = bool(model.s_loss)
        self.nmix = int(model.nmix)
        self.u_eps = float(model.u_eps)
        self.logs_min = float(model.logs_min)
        self.logs_max = float(model.logs_max)

    def forward(
        self,
        h: torch.Tensor,
        n: torch.Tensor,
        y: torch.Tensor,
        mode: torch.Tensor,
        allowed: torch.Tensor,
        live_t: torch.Tensor,
        mm: torch.Tensor,
        s: torch.Tensor,
        zp_sfac: torch.Tensor,
        s_lo: torch.Tensor,
        s_hi: torch.Tensor,
        log_s_span: torch.Tensor,
    ):
        b_size, t_len = y.shape
        ar = torch.arange(b_size, device=h.device)
        logits = self.head(h[:, 2 : 2 + t_len])
        mlog = self.mode_head(h[ar, n + 3])
        tgt_ok = allowed.gather(2, y[..., None])[..., 0] | ~live_t
        mode_ok = mm.gather(1, mode[:, None])[:, 0]
        u = (s.double() - s_lo) / (s_hi - s_lo)
        inside = (u > 0.0) & (u < 1.0)
        u_cl = u.clamp(self.u_eps, 1.0 - self.u_eps)
        y_s = torch.log(u_cl) - torch.log1p(-u_cl)
        a_s, mu_s, ls_s = self.s_head(h[:, 1]).double().split(self.nmix, -1)
        ls_s = ls_s.clamp(self.logs_min, self.logs_max)
        z_s = (y_s[:, None] - mu_s) * torch.exp(-ls_s)
        lpk_s = -z_s - ls_s - 2.0 * F.softplus(-z_s)
        lp_y = torch.logsumexp(torch.log_softmax(a_s, -1) + lpk_s, -1)
        lps = (lp_y - torch.log(u_cl) - torch.log1p(-u_cl) - log_s_span) * zp_sfac.double()
        masked_truth = ~tgt_ok.all(1) | ~mode_ok | ~inside
        al_eff = allowed | ~live_t[..., None] | ~tgt_ok[..., None]
        mm_eff = mm | ~mode_ok[:, None]
        lg = logits.float().masked_fill(~al_eff, float("-inf"))
        lp = torch.log_softmax(lg, -1).gather(2, y[..., None])[..., 0]
        lp = torch.where(live_t, lp, torch.zeros_like(lp))
        ml = mlog.float().masked_fill(~mm_eff, float("-inf"))
        lpm = torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0]
        ntok = -lp.double().sum(1)
        nmode = -lpm.double()
        nll_list = ntok + nmode
        nll_s = -lps
        nll = nll_list + (nll_s if self.s_loss else torch.zeros_like(nll_s))
        nll = torch.where(masked_truth, torch.full_like(nll, math.inf), nll)
        return nll, masked_truth, nll_s, nll_list, inside, ntok, nmode, lp, mode_ok



class _CompositionRateAndFastMixin:
    """Rate-head evaluation, s-head density helpers, and compiled bucketed scoring for C76."""

    def _prefix_h1_from_cls_and_zc(self, cls_i: torch.Tensor, zc: torch.Tensor) -> torch.Tensor:
        dev = self.cls.weight.device
        n_b = int(zc.shape[0])
        if n_b == 0:
            return torch.empty((0, int(self.cls.embedding_dim)), dtype=self.cls.weight.dtype, device=dev)
        e_tok = self.cls(cls_i) + self.role.weight[0]
        x = e_tok + zc[:, None].to(e_tok.dtype) + self.pos.weight[None, :2]
        for layer in self.tr.layers:
            nx = layer.norm1(x)
            mha = layer.self_attn
            b_, l_, d_ = nx.shape
            n_h = mha.num_heads
            dh = d_ // n_h
            qkv = F.linear(nx, mha.in_proj_weight, mha.in_proj_bias)
            q, kk, vv = qkv.view(b_, l_, 3, n_h, dh).unbind(dim=2)
            a = F.scaled_dot_product_attention(q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), is_causal=True)
            x = x + mha.out_proj(a.transpose(1, 2).reshape(b_, l_, d_))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        return self.norm(x)[:, 1, :]

    def _prefix_h1_from_zc(self, channel: str, zc: torch.Tensor) -> torch.Tensor:
        tbl = self.reactions[channel]
        n_b = int(zc.shape[0])
        dev = self.cls.weight.device
        if n_b == 0:
            return torch.empty((0, int(self.cls.embedding_dim)), dtype=self.cls.weight.dtype, device=dev)
        cls_i = tbl.initial_classes.to(dev)[None].expand(n_b, 2).contiguous()
        return self._prefix_h1_from_cls_and_zc(cls_i, zc)

    def prefix_h1(self, channel: str, z_or_rows: Any = None) -> torch.Tensor:
        zc, _, _ = self._resolve_zc(z_or_rows)
        return self._prefix_h1_from_zc(channel, zc)

    def prefix_h1_multi(self, channels_or_cls_i: Any, z_or_rows: Any) -> torch.Tensor:
        dev = self.cls.weight.device
        zc, _, _ = self._resolve_zc(z_or_rows)
        if int(zc.shape[0]) == 0:
            return torch.empty((0, int(self.cls.embedding_dim)), dtype=self.cls.weight.dtype, device=dev)
        if torch.is_tensor(channels_or_cls_i):
            cls_i = channels_or_cls_i.to(device=dev, dtype=torch.long)
        else:
            cls_i = torch.stack([self.reactions[ch].initial_classes for ch in channels_or_cls_i], dim=0).to(device=dev, dtype=torch.long)
        return self._prefix_h1_from_cls_and_zc(cls_i, zc)

    def prefix_h1_channels_shared_z(self, channels_or_cls_ch: Any, z_batch: Any) -> torch.Tensor:
        dev = self.cls.weight.device
        zc, _, _ = self._resolve_zc(z_batch)
        if torch.is_tensor(channels_or_cls_ch):
            cls_ch = channels_or_cls_ch.to(device=dev, dtype=torch.long)
        else:
            cls_ch = torch.stack([self.reactions[ch].initial_classes for ch in channels_or_cls_ch], dim=0).to(device=dev, dtype=torch.long)
        n_ch, n_z = int(cls_ch.shape[0]), int(zc.shape[0])
        if n_ch == 0 or n_z == 0:
            return torch.empty((n_ch, n_z, int(self.cls.embedding_dim)), dtype=self.cls.weight.dtype, device=dev)
        cls_flat = cls_ch[:, None, :].expand(n_ch, n_z, 2).reshape(n_ch * n_z, 2).contiguous()
        zc_flat = zc[None, :, :].expand(n_ch, n_z, -1).reshape(n_ch * n_z, -1).contiguous()
        return self._prefix_h1_from_cls_and_zc(cls_flat, zc_flat).view(n_ch, n_z, -1)

    def _precompute_s_head_geom(self, channel: str, e_gev_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.cls.weight.device
        tbl = self.reactions[channel]
        e_d = e_gev_t.to(device=dev, dtype=torch.float64)
        mt = float(tbl.target_mass)
        s = mt * mt + 2.0 * mt * e_d
        u = ((s - float(tbl.s_lo)) / float(tbl.s_hi - tbl.s_lo)).clamp(self.u_eps, 1.0 - self.u_eps)
        y_s = torch.log(u) - torch.log1p(-u)
        const_jac = -torch.log(u) - torch.log1p(-u) - float(tbl.log_s_span) + math.log(2.0 * mt)
        return y_s, const_jac

    def _s_head_log_2mt_ps_flat(
        self, h1: torch.Tensor, y_s_flat: torch.Tensor, const_jac_flat: torch.Tensor, pt_to_w: torch.Tensor, *, detach_s_head: bool = False
    ) -> torch.Tensor:
        h1_s = h1.detach() if detach_s_head else h1
        with torch.no_grad() if detach_s_head else torch.enable_grad():
            a_s, mu_s, ls_s = self.s_head(h1_s).double().split(self.nmix, -1)
            ls_s = ls_s.clamp(self.logs_min, self.logs_max)
            lsm_a = torch.log_softmax(a_s, -1)
            z_s = (y_s_flat[:, None] - mu_s[pt_to_w]) * torch.exp(-ls_s)[pt_to_w]
            lpk_s = -z_s - ls_s[pt_to_w] - 2.0 * F.softplus(-z_s)
            return torch.logsumexp(lsm_a[pt_to_w] + lpk_s, dim=-1) + const_jac_flat

    def _s_head_log_2mt_ps_2d(
        self, h1: torch.Tensor, y_s_2d: torch.Tensor, const_jac_2d: torch.Tensor, *, detach_s_head: bool = False
    ) -> torch.Tensor:
        h1_s = h1.detach() if detach_s_head else h1
        with torch.no_grad() if detach_s_head else torch.enable_grad():
            a_s, mu_s, ls_s = self.s_head(h1_s).double().split(self.nmix, -1)
            ls_s = ls_s.clamp(self.logs_min, self.logs_max)
            lsm_a = torch.log_softmax(a_s, -1)
            z_s = (y_s_2d[:, :, None] - mu_s[:, None, :]) * torch.exp(-ls_s)[:, None, :]
            lpk_s = -z_s - ls_s[:, None, :] - 2.0 * F.softplus(-z_s)
            return torch.logsumexp(lsm_a[:, None, :] + lpk_s, dim=-1) + const_jac_2d

    def _s_head_log_2mt_ps_3d(self, h1_3d: torch.Tensor, y_s_ch: torch.Tensor, const_jac_ch: torch.Tensor) -> torch.Tensor:
        a_s, mu_s, ls_s = self.s_head(h1_3d).double().split(self.nmix, -1)
        ls_s = ls_s.clamp(self.logs_min, self.logs_max)
        lsm_a = torch.log_softmax(a_s, -1)
        z_s = (y_s_ch[:, None, :, None] - mu_s[:, :, None, :]) * torch.exp(-ls_s)[:, :, None, :]
        lpk_s = -z_s - ls_s[:, :, None, :] - 2.0 * F.softplus(-z_s)
        return torch.logsumexp(lsm_a[:, :, None, :] + lpk_s, dim=-1) + const_jac_ch[:, None, :]

    def _log_sigma_from_h1(
        self,
        channel: str,
        h1: torch.Tensor,
        e_gev_t: torch.Tensor,
        *,
        detach_s_head: bool = False,
        b_perp: torch.Tensor | None = None,
        precomputed_head: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_rate_head: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.cls.weight.device
        e_d = e_gev_t.to(device=dev, dtype=torch.float64)
        rh = self.rate_head if use_rate_head else None
        if rh is not None and getattr(rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e":
            log_sig = torch.log(e_d.clamp_min(1e-12)) + rh.delta_log_sigma(h1, e_d, b_perp=b_perp, precomputed_head=precomputed_head)
            return log_sig, torch.exp(log_sig)
        tbl = self.reactions[channel]
        mt = float(tbl.target_mass)
        s = mt * mt + 2.0 * mt * e_d
        u = ((s - float(tbl.s_lo)) / float(tbl.s_hi - tbl.s_lo)).clamp(self.u_eps, 1.0 - self.u_eps)
        y_s = torch.log(u) - torch.log1p(-u)
        h1_s = h1.detach() if detach_s_head else h1
        with torch.no_grad() if detach_s_head else torch.enable_grad():
            a_s, mu_s, ls_s = self.s_head(h1_s).double().split(self.nmix, -1)
            ls_s = ls_s.clamp(self.logs_min, self.logs_max)
            lsm_a = torch.log_softmax(a_s, -1)
            if e_d.ndim == 2:
                z_s = (y_s[:, :, None] - mu_s[:, None, :]) * torch.exp(-ls_s[:, None, :])
                lpk_s = -z_s - ls_s[:, None, :] - 2.0 * F.softplus(-z_s)
                lp_y = torch.logsumexp(lsm_a[:, None, :] + lpk_s, dim=-1)
            elif e_d.ndim == 1:
                z_s = (y_s[:, None] - mu_s) * torch.exp(-ls_s)
                lpk_s = -z_s - ls_s - 2.0 * F.softplus(-z_s)
                lp_y = torch.logsumexp(lsm_a + lpk_s, dim=-1)
            else:
                raise ValueError(f"Expected 1-D or 2-D energy tensor, got shape {tuple(e_d.shape)}")
            log_2mt_ps = lp_y - torch.log(u) - torch.log1p(-u) - float(tbl.log_s_span) + math.log(2.0 * mt)
        log_sig = log_2mt_ps + rh.delta_log_sigma(h1, e_d, b_perp=b_perp, precomputed_head=precomputed_head) if rh is not None else log_2mt_ps
        return log_sig, torch.exp(log_sig)

    def predict_log_sigma_tot(
        self,
        channel: str,
        e_gev: Any = None,
        z_or_rows: Any = None,
        *,
        use_rate_head: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict ``(log_sigma_tot, sigma_tot)`` in ``10^-38 cm^2 / target`` (zero module mutation)."""
        dev = self.cls.weight.device
        tbl = self.reactions[channel]
        zc, single_z, is_rows_dict = self._resolve_zc(z_or_rows)
        h1 = self._prefix_h1_from_zc(channel, zc)
        n_b = int(h1.shape[0])
        if e_gev is None:
            if is_rows_dict and isinstance(z_or_rows, Mapping):
                if "initial_p4" in z_or_rows:
                    e_gev = z_or_rows["initial_p4"][:, 0, 0]
                elif "W" in z_or_rows:
                    e_gev = tbl.energy(z_or_rows["W"].to(dev))
                elif "s" in z_or_rows:
                    e_gev = tbl.energy(z_or_rows["s"].to(dev).double().clamp_min(0.0).sqrt())
            if e_gev is None:
                raise ValueError("e_gev must be provided when z_or_rows does not contain initial_p4/W/s")
        e_t = e_gev.to(device=dev, dtype=torch.float64) if torch.is_tensor(e_gev) else torch.as_tensor(e_gev, dtype=torch.float64, device=dev)
        if single_z:
            if e_t.ndim == 0:
                lsig, sig = self._log_sigma_from_h1(channel, h1, e_t.reshape(1, 1), use_rate_head=use_rate_head)
                return lsig.reshape(()), sig.reshape(())
            if e_t.ndim == 1:
                lsig, sig = self._log_sigma_from_h1(channel, h1, e_t.unsqueeze(0), use_rate_head=use_rate_head)
                return lsig[0], sig[0]
            if e_t.ndim == 2:
                return self._log_sigma_from_h1(channel, h1, e_t, use_rate_head=use_rate_head)
            raise ValueError(f"Unsupported e_gev shape {tuple(e_t.shape)}")
        if e_t.ndim == 0:
            return self._log_sigma_from_h1(channel, h1, e_t.expand(n_b), use_rate_head=use_rate_head)
        if e_t.ndim == 1:
            if is_rows_dict or int(e_t.shape[0]) == n_b:
                if int(e_t.shape[0]) != n_b:
                    raise ValueError(f"Row batch size {n_b} != e_gev length {int(e_t.shape[0])}")
                return self._log_sigma_from_h1(channel, h1, e_t, use_rate_head=use_rate_head)
            return self._log_sigma_from_h1(channel, h1, e_t.unsqueeze(0), use_rate_head=use_rate_head)
        if e_t.ndim == 2:
            return self._log_sigma_from_h1(channel, h1, e_t, use_rate_head=use_rate_head)
        raise ValueError(f"Unsupported e_gev shape {tuple(e_t.shape)}")

    def s_log_interval_mass(self, h1: torch.Tensor, channel: str, e_lo_w: float, e_hi_w: float) -> torch.Tensor:
        tbl = self.reactions[channel]
        s_a, s_b = tbl.target_spec.support_s(e_lo=float(e_lo_w), e_hi=float(e_hi_w), proj_mass=0.0)
        span = float(tbl.s_hi - tbl.s_lo)
        u_a = (s_a - float(tbl.s_lo)) / span
        u_b = (s_b - float(tbl.s_lo)) / span
        if u_a <= 1e-12 and u_b >= 1.0 - 1e-12:
            return torch.zeros(h1.shape[:-1], dtype=torch.float64, device=h1.device)
        a_s, mu_s, ls_s = self.s_head(h1).double().split(self.nmix, -1)
        return log_s_interval_mass(a_s, mu_s, ls_s, u_a, u_b, u_eps=self.u_eps, logs_min=self.logs_min, logs_max=self.logs_max)

    # ------------------------------------------------------------------ Fast bucketed channel scoring & MDS
    def _run_bucketed(
        self,
        cls_i: torch.Tensor,
        s: torch.Tensor,
        m: torch.Tensor,
        zc: torch.Tensor,
        x_tok: torch.Tensor,
        feats: torch.Tensor,
        s_lo_t: torch.Tensor,
        s_hi_t: torch.Tensor,
        *,
        short_max: int = 12,
        node_prefix: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        eager: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens = x_tok.size(1)
        short_tokens = short_max + 1
        b_fn = self.__dict__["_m2_fast_bucket_mod"] if eager else self.__dict__["_m2_fast_bucket_exec"]

        def _call(cls_a, s_a, m_a, zc_a, x_a, f_a):
            if node_prefix is None:
                return b_fn(cls_a, s_a, m_a, zc_a, x_a, f_a, s_lo_t, s_hi_t), None
            cls_g, s_g, m_g, zc_g = node_prefix
            lg = cls_g.shape[0]
            h_cat = b_fn(
                torch.cat((cls_a, cls_g), dim=0),
                torch.cat((s_a, s_g), dim=0),
                torch.cat((m_a, m_g), dim=0),
                torch.cat((zc_a, zc_g), dim=0),
                torch.cat((x_a, x_a.new_full((lg, x_a.shape[1]), self.ntok)), dim=0),
                torch.cat((f_a, f_a.new_zeros((lg, f_a.shape[1], f_a.shape[2]))), dim=0),
                s_lo_t,
                s_hi_t,
            )
            return h_cat[:-lg], h_cat[-lg:, 1]
        if tokens <= short_tokens or x_tok.size(0) == 0:
            return _call(cls_i, s, m, zc, x_tok, feats)
        is_long = x_tok[:, short_max] < self.ntok
        short_count = int((~is_long).sum())
        if short_count == 0:
            return _call(cls_i, s, m, zc, x_tok, feats)
        pad = (0, 0, 0, tokens - short_tokens)
        if short_count == x_tok.size(0):
            sh, hs_nodes = _call(cls_i, s, m, zc, x_tok[:, :short_tokens], feats[:, : short_tokens + 1])
            return F.pad(sh, pad), hs_nodes
        order = is_long.to(torch.int32).argsort(stable=True)
        short_idx, long_idx = order.split((short_count, len(order) - short_count))
        sh, hs_nodes = _call(cls_i[short_idx], s[short_idx], m[short_idx], zc[short_idx], x_tok[short_idx, :short_tokens], feats[short_idx, : short_tokens + 1])
        lh = b_fn(cls_i[long_idx], s[long_idx], m[long_idx], zc[long_idx], x_tok[long_idx], feats[long_idx], s_lo_t, s_hi_t)
        hidden = torch.cat((F.pad(sh, pad), lh), dim=0)
        return torch.empty_like(hidden).index_copy_(0, order, hidden), hs_nodes

    def fast_score_channel(
        self,
        channel: str,
        rows: Mapping[str, Any],
        *,
        node_worlds: torch.Tensor | None = None,
        want_mds_cache: bool = False,
        eager: bool = False,
        include_s_loss: bool = True,
        c_prep: dict[str, Any] | None = None,
        want_c_prep: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        dev = self.cls.weight.device
        prep_cached = c_prep if c_prep is not None else rows.get("_c_prep")
        with self.reaction(channel) as tbl:
            s_lo_t, s_hi_t, log_span_t = self.__dict__["_m2_s_tensors"][channel]
            zm = self.__dict__["_zp_map"]
            if prep_cached is not None and prep_cached.get("channel") == channel:
                cls_i, m, s, n, mode = prep_cached["cls_i"], prep_cached["m"], prep_cached["s"], prep_cached["n"], prep_cached["mode"]
                allowed, live_t, mm = prep_cached["allowed"], prep_cached["live_T"], prep_cached["mm"]
                feats, x_tok, y = prep_cached["feats"], prep_cached["x_tok"], prep_cached["y"]
                b_size = int(n.shape[0])
            else:
                lists, n, mode, _ = targets_from_rows_multichan(rows, tbl)
                init = init_features_from_rows(rows)
                b_size = int(lists.shape[0])
                cls_i, m, x0 = self.initial(init)
                s = init["s"].to(dev).double()
                xc, mc, jl, sl, live, w, e = self._prefix_states(lists, n, init)
                lists_p = F.pad(lists, (0, 1), value=-1)
                t_len = int(n.max()) + 1
                live_t = live[:, :t_len]
                r_, t_ = live_t.nonzero(as_tuple=True)
                with torch.no_grad():
                    al, lcs = tbl.masks(jl[r_, t_], sl[r_, t_], xc[r_, t_], mc[r_, t_], w[r_], e[r_])
                    allowed = torch.zeros(b_size, t_len, self.ntok + 1, dtype=torch.bool, device=dev)
                    allowed[r_, t_] = al
                    lcs_f = torch.full((b_size, t_len), math.inf, dtype=torch.float64, device=dev)
                    lcs_f[r_, t_] = lcs
                    ar = torch.arange(b_size, device=dev)
                    mm = tbl.mode_masks(xc[ar, n], mc[ar, n], w, e)
                    p_fn = self.__dict__["_m2_fast_prep_mod"] if eager else self.__dict__["_m2_fast_prep_exec"]
                    feats, x_tok, y = p_fn(xc[:, :t_len], sl[:, :t_len], mc[:, :t_len], w, lcs_f, x0, lists_p[:, :t_len], n)
            if "zp_world" in rows:
                p_z = pack_z_payload(rows, zm).to(dev)
                zc_v = self.zp_inj(z_of_payload(zm, p_z).to(self.cls.weight))
            else:
                zc_v = torch.zeros(b_size, self.cls.embedding_dim, dtype=self.cls.weight.dtype, device=dev)
            sfac = rows["zp_sfac"].to(dev).double() if "zp_sfac" in rows else torch.ones(b_size, dtype=torch.float64, device=dev)
            node_prefix = None
            if node_worlds is not None and len(node_worlds) > 0 and b_size > 0:
                lg = len(node_worlds)
                zc_g = self.zp_inj(zm.label_z(node_worlds.to(dev)).to(self.cls.weight))
                node_prefix = (cls_i[:1].expand(lg, -1).contiguous(), s[:1].expand(lg).contiguous(), m[:1].expand(lg, -1).contiguous(), zc_g)
            h, hs_nodes = self._run_bucketed(cls_i, s, m, zc_v, x_tok, feats, s_lo_t, s_hi_t, node_prefix=node_prefix, eager=eager)
            post_fn = self.__dict__["_m2_fast_post_mod"] if eager else self.__dict__["_m2_fast_post_exec"]
            nll, masked_truth, nll_s, nll_list, inside, ntok_v, nmode_v, lp, mode_ok = post_fn(
                h, n, y, mode, allowed, live_t, mm, s, sfac, s_lo_t, s_hi_t, log_span_t
            )
            if not include_s_loss:
                nll = torch.where(masked_truth, torch.full_like(nll_list, math.inf), nll_list)
            info: dict[str, Any] = dict(
                masked_truth=masked_truth, n=n, nll_s=nll_s.detach(), nll_list=nll_list.detach(),
                s_inside=inside, nll_tok=ntok_v.detach(), nll_mode=nmode_v.detach(),
                lp_tok=lp.detach(), y_tok=y, mode_ok=mode_ok, _hs_nodes=hs_nodes, _h1=h[:, 1],
            )
            if want_mds_cache or want_c_prep:
                prep_out = dict(
                    channel=channel, cls_i=cls_i, m=m, s=s, n=n, mode=mode,
                    allowed=allowed, live_T=live_t, mm=mm, feats=feats, x_tok=x_tok, y=y,
                )
                if want_mds_cache:
                    info["_mds_c_cache"] = prep_out
                if want_c_prep:
                    info["_c_prep"] = prep_out
            return nll, info

    @torch.no_grad()
    def fast_mds_c_nll_tok(self, cache: dict[str, Any], rdev_: torch.Tensor, wj_: torch.Tensor) -> torch.Tensor:
        dev = self.cls.weight.device
        if len(rdev_) == 0:
            return torch.empty(0, dtype=torch.float64, device=dev)
        channel = cache["channel"]
        s_lo_t, s_hi_t, log_span_t = self.__dict__["_m2_s_tensors"][channel]
        zm = self.__dict__["_zp_map"]
        n_s = cache["n"][rdev_]
        t_s = int(n_s.max()) + 1
        zc_sw = self.zp_inj(zm.label_z(wj_.to(dev)).to(self.cls.weight))
        h_s, _ = self._run_bucketed(
            cache["cls_i"][rdev_], cache["s"][rdev_], cache["m"][rdev_], zc_sw,
            cache["x_tok"][rdev_, :t_s], cache["feats"][rdev_, : t_s + 1], s_lo_t, s_hi_t,
        )
        zeros = torch.zeros(len(rdev_), dtype=torch.float64, device=dev)
        _, _, _, _, _, ntok_s, _, _, _ = self.__dict__["_m2_fast_post_exec"](
            h_s, n_s, cache["y"][rdev_, :t_s], cache["mode"][rdev_], cache["allowed"][rdev_, :t_s],
            cache["live_T"][rdev_, :t_s], cache["mm"][rdev_], cache["s"][rdev_], zeros, s_lo_t, s_hi_t, log_span_t,
        )
        return ntok_s


