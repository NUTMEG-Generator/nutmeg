"""Native flat CompositionGeneratorC76 (C76 + ZTopoM2 + RateHeadM2 + FastMultiC).

Eliminates all legacy dynamic monkey-patching, source-exec patches,
dynamic class swaps, global ``S_MAX``/``LMAX76`` singletons,
and forward-time ``_zp_now`` / ``rate_head = None`` mutations while preserving exact
FP64 NLL/sampling parity and exact live parameter names for v0.0/v0.1 checkpoints.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channels import CHANNELS, DEFAULT_E_HI, DEFAULT_E_LO, TARGET_INFO, resolve_energy_support
from ..geometry.masks import DEFAULT_SLOT_CAP, s_max_for_slot_cap, validate_slot_cap
from .composition_kv import sample_composition_kv
from .rate_head import RateHeadM2, log_s_interval_mass  # noqa: F401
from .reaction_tables import (
    MultiChannelFusedSupport,
    MultiChannelTables,
    _MultiGPUParticleGridCache,
    targets_from_rows_multichan,
)
from .two_level_dp import MultiChannelTwoLevelFusedSupport, TwoLevelCompletionTable
from .zmap import Injection, pack_z_payload, z_of_payload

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



from .composition_c76_fast import (  # noqa: E402
    _CompositionRateAndFastMixin,
    _eager_mass_prefix,  # noqa: F401
    _FastCPrepFeats,
    _FastMultiCBucketForward,
    _FastMultiCPostHead,
    _serial_mass_prefix,
    init_features,  # noqa: F401
    init_features_from_rows,
    init_s_head,
    rows_with_s,
    s_of_rows,
    support_record,
)


class CompositionGeneratorC76(_CompositionRateAndFastMixin, nn.Module):
    """Flat, standalone multi-channel composition generator C76 with ZTopoM2 & RateHeadM2.

    Stores ``zmap`` in ``self.__dict__["_zp_map"]`` (exposed via ``@property def label_map``)
    so ``label_map.*`` is never registered as a duplicate child submodule in ``state_dict()``.
    """

    nmix = NMIX
    logs_min = LOGS_MIN
    logs_max = LOGS_MAX
    u_eps = U_EPS
    _m2_native_rate_ops = True
    zp = True
    zp_m2 = True

    def __init__(
        self,
        *,
        unified_catalog: dict[str, Any],
        zmap: nn.Module,
        d: int = 256,
        L: int = 6,
        H: int = 8,
        ff: int = 4,
        nfreq: int = 8,
        s_loss: bool = True,
        slot_cap: int = DEFAULT_SLOT_CAP,
        e_lo: float = DEFAULT_E_LO,
        e_hi: float = DEFAULT_E_HI,
        rate_head: bool = True,
        rate_knots: int = 5,
        rate_mode: str = "s_head_residual",
        channels: tuple[str, ...] | list[str] | None = None,
        joint_support: bool = True,
        compile_fast: bool = False,
        seed: int = 1,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        cap = validate_slot_cap(slot_cap)
        dev = torch.device(device)
        self.cfg = dict(d=int(d), L=int(L), H=int(H), ff=int(ff), nfreq=int(nfreq))
        self.nfreq = int(nfreq)
        self.s_loss = bool(s_loss)
        self.slot_cap = cap
        self.s_max = s_max_for_slot_cap(cap)
        self.lmax76 = self.s_max + 4
        self.e_lo = float(e_lo)
        self.e_hi = float(e_hi)
        self.support = support_record(0.0, TARGET_INFO[1000180400].mass, self.e_lo, self.e_hi)
        self.s_lo = float(self.support["s_lo"])
        self.s_hi = float(self.support["s_hi"])
        self._c_mode_drop = False
        self._c_film = False

        has_nue = bool(((unified_catalog["pdg"] == 12) & ~unified_catalog["nuc"]).any())
        self.ntok = 32 if has_nue else 31
        self.eos_token = self.ntok

        stock_size = int(unified_catalog.get("stock_size", len(unified_catalog["pdg"])))
        expanded_size = int(len(unified_catalog["pdg"]))
        self.ncls = expanded_size

        # Match legacy v0.0 initialization RNG stream (cap=33 -> extend -> expand cls -> zp_inj -> rate_head).
        base_lmax76 = s_max_for_slot_cap(DEFAULT_SLOT_CAP) + 4
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(6700 + int(seed))
            self.cls = nn.Embedding(stock_size, d)
            self.role = nn.Embedding(2, d)
            self.eos = nn.Embedding(1, d)
            self.pos = nn.Embedding(base_lmax76, d)
            nc = 3 + 2 * self.nfreq
            self.cond = nn.Sequential(nn.Linear(nc, d), nn.GELU(), nn.Linear(d, d))
            self.s_in = nn.Linear(nc, d)
            self.feat = nn.Linear(NF, d)
            nn.init.zeros_(self.feat.weight)
            nn.init.zeros_(self.feat.bias)
            layer = nn.TransformerEncoderLayer(d, H, ff * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
            self.tr = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, self.ntok + 1)
            self.mode_head = nn.Linear(d, 2)
            self.s_head = nn.Linear(d, 3 * NMIX)
            init_s_head(self.s_head)
            self.to(dev)

        if self.lmax76 > base_lmax76:
            new_pos = nn.Embedding(self.lmax76, d, device=dev, dtype=self.pos.weight.dtype)
            with torch.no_grad():
                new_pos.weight.zero_()
                new_pos.weight[:base_lmax76].copy_(self.pos.weight)
            self.pos = new_pos

        if expanded_size > stock_size:
            new_cls = nn.Embedding(expanded_size, d, device=dev, dtype=self.cls.weight.dtype)
            with torch.no_grad():
                new_cls.weight[:stock_size].copy_(self.cls.weight)
                proxy = unified_catalog["proxy_class"][stock_size:].long().to(dev)
                new_cls.weight[stock_size:].copy_(self.cls.weight[proxy])
            self.cls = new_cls

        self.register_buffer("causal", torch.triu(torch.full((self.lmax76, self.lmax76), float("-inf"), device=dev), 1), persistent=False)
        self.register_buffer("init_cls", torch.full((8,), -1, dtype=torch.long, device=dev), persistent=False)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(72000 + int(seed))
            self.zp_inj = Injection(int(zmap.zdim), d).to(dev)

        # Store zmap outside _modules so state_dict() NEVER duplicates zmap keys under composition.label_map.*!
        self.__dict__["_zp_map"] = zmap

        if rate_head:
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
                torch.manual_seed(73000 + int(seed))
                self.rate_head: RateHeadM2 | None = RateHeadM2(
                    d,
                    rate_knots=int(rate_knots),
                    e_lo=self.e_lo,
                    e_hi=self.e_hi,
                    log_i_ref=0.0,
                    rate_mode=str(rate_mode),
                    device=dev,
                )
        else:
            self.rate_head = None

        # Per-channel exact open-remnant completion tables + CUDA Triton fused support.
        chan_list = list(channels) if channels is not None else list(CHANNELS.keys())
        self.unified_catalog = unified_catalog
        self.reactions: dict[str, MultiChannelTables] = {}
        self.fused_support: dict[str, Any] = {}
        shared_grid_cache: _MultiGPUParticleGridCache | None = None
        shared_two_level: TwoLevelCompletionTable | None = None
        for ch in chan_list:
            proj, tgt = CHANNELS[ch]
            tbl = MultiChannelTables(
                unified_catalog,
                proj,
                tgt,
                e_lo=self.e_lo,
                e_hi=self.e_hi,
                joint_support=joint_support,
                slot_cap=cap,
                two_level_table=shared_two_level,
                device=dev,
            )
            if cap > DEFAULT_SLOT_CAP and shared_two_level is None:
                shared_two_level = tbl.two_level
            self.reactions[ch] = tbl
            if dev.type == "cuda":
                if cap == DEFAULT_SLOT_CAP:
                    if shared_grid_cache is None:
                        shared_grid_cache = _MultiGPUParticleGridCache(tbl)
                    fs: Any = MultiChannelFusedSupport(tbl, shared_cache=shared_grid_cache)
                else:
                    assert shared_two_level is not None
                    fs = MultiChannelTwoLevelFusedSupport(tbl, shared_two_level)
                tbl._orig_masks = tbl.masks
                tbl._orig_completion = tbl.completion
                tbl.masks = fs.masks
                tbl.completion = fs.completion
                self.fused_support[ch] = fs

        self.active: MultiChannelTables | None = None
        self._init_fast_exec(compile_fast=compile_fast)
        self._register_compat_hooks()

    def _init_fast_exec(self, *, compile_fast: bool) -> None:
        dev = self.cls.weight.device
        part_table = next(iter(self.reactions.values())).part
        prep_mod = _FastCPrepFeats(self.ntok, self.eos_token, self.s_max)
        bucket_mod = _FastMultiCBucketForward(self, ntok=self.ntok, u_eps=self.u_eps, part=part_table)
        post_mod = _FastMultiCPostHead(self)
        if compile_fast and dev.type == "cuda":
            prep_exec: Any = torch.compile(prep_mod, dynamic=True)
            bucket_exec: Any = torch.compile(bucket_mod, dynamic=True)
            post_exec: Any = torch.compile(post_mod, dynamic=True)
        else:
            prep_exec, bucket_exec, post_exec = prep_mod, bucket_mod, post_mod
        self.__dict__["_m2_fast_prep_mod"] = prep_mod
        self.__dict__["_m2_fast_bucket_mod"] = bucket_mod
        self.__dict__["_m2_fast_post_mod"] = post_mod
        self.__dict__["_m2_fast_prep_exec"] = prep_exec
        self.__dict__["_m2_fast_bucket_exec"] = bucket_exec
        self.__dict__["_m2_fast_post_exec"] = post_exec
        self.__dict__["_m2_s_tensors"] = {
            ch: (
                torch.tensor(tbl.s_lo, dtype=torch.float64, device=dev),
                torch.tensor(tbl.s_hi, dtype=torch.float64, device=dev),
                torch.tensor(tbl.log_s_span, dtype=torch.float64, device=dev),
            )
            for ch, tbl in self.reactions.items()
        }

    def _register_compat_hooks(self) -> None:
        def _c_v0_pre_load(
            mod: "CompositionGeneratorC76",
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: Any,
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            if not state_dict:
                return
            # Strip legacy v0.0 duplicate label_map.* keys transparently.
            lm_pref = prefix + "label_map."
            for k in [k for k in state_dict if k.startswith(lm_pref)]:
                state_dict.pop(k, None)
            # Zero-init rate_head.* if absent as a group on pre-rate-head checkpoints.
            rh_mod = getattr(mod, "rate_head", None)
            if rh_mod is not None:
                rh_pref = prefix + "rate_head."
                if not any(k.startswith(rh_pref) for k in state_dict):
                    rh_mod.reset_zero_offset_init()
                    for k_rh, v_rh in rh_mod.state_dict().items():
                        state_dict[rh_pref + k_rh] = v_rh.detach().clone()

        self._register_load_state_dict_pre_hook(_c_v0_pre_load, with_module=True)

    @property
    def label_map(self) -> nn.Module:
        return self.__dict__["_zp_map"]

    @label_map.setter
    def label_map(self, value: nn.Module) -> None:
        self.__dict__["_zp_map"] = value

    def tables(self) -> MultiChannelTables:
        if self.active is None:
            raise RuntimeError("Call `with c.reaction(channel):` before scoring or sampling")
        return self.active

    @contextmanager
    def reaction(self, channel: str):
        prev = self.active
        prev_s = (self.s_lo, self.s_hi)
        tbl = self.reactions[channel]
        self.active = tbl
        self.s_lo = tbl.s_lo
        self.s_hi = tbl.s_hi
        try:
            yield tbl
        finally:
            self.active = prev
            self.s_lo, self.s_hi = prev_s

    def chart(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u = (s.double() - self.s_lo) / (self.s_hi - self.s_lo)
        inside = (u > 0.0) & (u < 1.0)
        u_cl = u.clamp(self.u_eps, 1.0 - self.u_eps)
        return torch.log(u_cl) - torch.log1p(-u_cl), u_cl, inside

    def s_logpdf(
        self,
        hs: torch.Tensor,
        s: torch.Tensor,
        *,
        sfac: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, u, inside = self.chart(s)
        a, mu, ls = self.s_head(hs).double().split(self.nmix, -1)
        ls = ls.clamp(self.logs_min, self.logs_max)
        z = (y[:, None] - mu) * torch.exp(-ls)
        lpk = -z - ls - 2.0 * F.softplus(-z)
        lp_y = torch.logsumexp(torch.log_softmax(a, -1) + lpk, -1)
        lps = lp_y - torch.log(u) - torch.log1p(-u) - math.log(self.s_hi - self.s_lo)
        if sfac is not None:
            lps = lps * sfac.to(lps)
        return lps, inside

    @torch.no_grad()
    def s_sample(self, hs: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        a, mu, ls = self.s_head(hs).double().split(self.nmix, -1)
        ls = ls.clamp(self.logs_min, self.logs_max)
        k = torch.multinomial(torch.softmax(a, -1).float(), 1, generator=generator)[:, 0]
        v = torch.rand(len(k), generator=generator, device=hs.device, dtype=torch.float64).clamp(1e-15, 1.0 - 1e-15)
        ar = torch.arange(len(k), device=hs.device)
        y = mu[ar, k] + torch.exp(ls[ar, k]) * (torch.log(v) - torch.log1p(-v))
        u = torch.sigmoid(y).clamp(self.u_eps, 1.0 - self.u_eps)
        return self.s_lo + u * (self.s_hi - self.s_lo)

    def cond_features(self, s: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
        w = s.double().clamp_min(0.0).sqrt()
        tcm = (w - m1.double() - m2.double()).clamp_min(1e-4)
        lt = torch.log(tcm).float()
        y, _, _ = self.chart(s)
        k = torch.arange(1, self.nfreq + 1, device=lt.device, dtype=torch.float32)
        ang = lt[:, None] * k[None] * math.pi / 2.5
        return torch.cat(
            (lt[:, None], (tcm.float() / 8.0)[:, None], (y.float().clamp(-12.0, 12.0) / 4.0)[:, None], torch.sin(ang), torch.cos(ang)),
            dim=1,
        )

    def state_features(
        self,
        x: torch.Tensor,
        s_rem: torch.Tensor,
        m_cur: torch.Tensor,
        w: torch.Tensor,
        lcs: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        slack = w - m_cur - lcs
        fin = torch.isfinite(slack)
        sl = torch.where(fin, slack, torch.zeros_like(slack)).clamp_min(0.0)
        xd = x.double()
        i0 = x0.double()
        while i0.dim() < xd.dim():
            i0 = i0[:, None]
        return torch.stack(
            (
                (xd[..., 0] - i0[..., 0]) / 8.0,
                (xd[..., 1] - i0[..., 1]) / 8.0,
                xd[..., 2],
                xd[..., 3] - i0[..., 3],
                s_rem.double().expand_as(m_cur) / float(self.s_max),
                m_cur.double() / 10.0,
                torch.log1p(sl) / 2.0,
                (~fin | (slack <= 0.0)).double(),
            ),
            dim=-1,
        ).float()

    def initial(self, init: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tbl = self.tables()
        dev = torch.device(tbl.dev)
        b_size = int(init["s"].shape[0])
        cls_i = tbl.initial_classes[None].expand(b_size, 2).contiguous()
        m = init["mass"].to(dev).double()
        x0 = tbl.init_tensor[None].expand(b_size, 4).contiguous()
        return cls_i, m, x0

    def embed_prefix(
        self,
        cls_i: torch.Tensor,
        s: torch.Tensor,
        m: torch.Tensor,
        *,
        zc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.cls(cls_i) + self.role.weight[0]
        cf = self.cond_features(s, m[:, 0], m[:, 1])
        prefix = torch.cat((e, self.s_in(cf)[:, None]), dim=1)
        if zc is not None:
            prefix = prefix + zc[:, None].to(prefix.dtype)
        return prefix, cf

    def forward(
        self,
        prefix: torch.Tensor,
        cf: torch.Tensor,
        x_tok: torch.Tensor,
        feats: torch.Tensor,
    ) -> torch.Tensor:
        b_size, lt_len = x_tok.shape
        if lt_len:
            tbl = self.tables()
            is_eos = x_tok >= self.ntok
            cl = tbl.part.to(x_tok.device)[x_tok.clamp_max(self.ntok - 1)]
            et = torch.where(is_eos[..., None], self.eos.weight[0].expand(b_size, lt_len, -1), self.cls(cl)) + self.role.weight[1]
            h = torch.cat((prefix, et), dim=1)
        else:
            h = prefix
        seq_len = h.shape[1]
        h = h + self.pos.weight[None, :seq_len]
        add = self.cond(cf)[:, None] + self.feat(feats[:, : seq_len - 2])
        h = torch.cat((h[:, :2], h[:, 2:] + add), dim=1)
        h = self.tr(h, mask=self.causal[:seq_len, :seq_len], is_causal=True)
        return self.norm(h)

    def _prefix_states(
        self,
        lists: torch.Tensor,
        n: torch.Tensor,
        init: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tbl = self.tables()
        dev = torch.device(tbl.dev)
        b_size = int(lists.shape[0])
        s_max = self.s_max
        t_cap = s_max + 1
        tk = lists.clamp_min(0)
        valid = torch.arange(s_max, device=dev)[None] < n[:, None]
        dq = torch.where(valid[..., None], tbl.qtok[tk], torch.zeros_like(tbl.qtok[tk]))
        x0 = tbl.init_tensor
        xc = x0[None, None] - torch.cat((torch.zeros_like(dq[:, :1]), dq.cumsum(1)), dim=1)
        mc = torch.zeros((b_size, t_cap), dtype=torch.float64, device=dev)
        masses = tbl.mtok[tk]
        _serial_mass_prefix(masses, n, mc)
        jl = torch.cat((torch.zeros_like(tk[:, :1]), torch.where(valid, tk, torch.zeros_like(tk))), dim=1)
        sl = s_max - torch.arange(t_cap, device=dev)[None].expand(b_size, t_cap)
        live = torch.arange(t_cap, device=dev)[None] <= n[:, None]
        w = init["W"].double().to(dev)
        e = tbl.energy(w)
        return xc, mc, jl, sl, live, w, e

    def _resolve_zc(self, z_or_rows: Any = None) -> tuple[torch.Tensor, bool, bool]:
        zm = self.__dict__["_zp_map"]
        dev = self.cls.weight.device
        dt = self.cls.weight.dtype
        d_emb = int(self.cls.embedding_dim)
        if z_or_rows is None:
            return torch.zeros(1, d_emb, dtype=dt, device=dev), True, False
        if isinstance(z_or_rows, Mapping):
            if "zp_world" in z_or_rows:
                p_z = pack_z_payload(z_or_rows, zm).to(dev)
                return self.zp_inj(z_of_payload(zm, p_z).to(dt)), False, True
            for k_b in ("initial_p4", "s", "W", "classes"):
                if k_b in z_or_rows and z_or_rows[k_b] is not None:
                    return torch.zeros(int(len(z_or_rows[k_b])), d_emb, dtype=dt, device=dev), False, True
            return torch.zeros(1, d_emb, dtype=dt, device=dev), False, True
        if isinstance(z_or_rows, (int, np.integer)):
            w_t = torch.tensor([int(z_or_rows)], dtype=torch.long, device=dev)
            return self.zp_inj(zm.label_z(w_t).to(dt)), True, False
        t_in = z_or_rows.to(dev) if torch.is_tensor(z_or_rows) else torch.as_tensor(z_or_rows, device=dev)
        if not torch.is_floating_point(t_in):
            if t_in.ndim == 0:
                return self.zp_inj(zm.label_z(t_in.reshape(1).long()).to(dt)), True, False
            if t_in.ndim == 1:
                return self.zp_inj(zm.label_z(t_in.long()).to(dt)), False, False
            raise ValueError(f"Expected 0-D or 1-D integer world index tensor, got shape {tuple(t_in.shape)}")
        if t_in.ndim == 1:
            return self.zp_inj(t_in.unsqueeze(0).to(dt)), True, False
        if t_in.ndim == 3 and t_in.shape[1] == 1:
            t_in = t_in[:, 0, :]
        if t_in.ndim == 2:
            return self.zp_inj(t_in.to(dt)), False, False
        raise ValueError(f"Unsupported z' tensor shape for rate prediction: {tuple(t_in.shape)}")

    def nll(
        self,
        init: Mapping[str, Any],
        lists: torch.Tensor,
        mode: torch.Tensor,
        n: torch.Tensor | None = None,
        return_info: bool = False,
    ):
        tbl = self.tables()
        dev = torch.device(tbl.dev)
        lists = lists.to(dev).long()
        lists = torch.where(lists >= 0, lists, torch.full_like(lists, 99)).sort(1)[0]
        lists = torch.where(lists < 99, lists, torch.full_like(lists, -1))
        if n is None:
            n = (lists >= 0).sum(1)
        init_d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in init.items()}
        b_size = int(lists.shape[0])
        cls_i, m, x0 = self.initial(init_d)
        s = init_d["s"].double()
        xc, mc, jl, sl, live, w, e = self._prefix_states(lists, n, init_d)
        lists_p = F.pad(lists, (0, 1), value=-1)
        t_len = int(n.max()) + 1
        r_, t_ = live[:, :t_len].nonzero(as_tuple=True)
        with torch.no_grad():
            al, lcs = tbl.masks(jl[r_, t_], sl[r_, t_], xc[r_, t_], mc[r_, t_], w[r_], e[r_])
            allowed = torch.zeros(b_size, t_len, self.ntok + 1, dtype=torch.bool, device=dev)
            allowed[r_, t_] = al
            lcs_f = torch.full((b_size, t_len), math.inf, dtype=torch.float64, device=dev)
            lcs_f[r_, t_] = lcs
            ar = torch.arange(b_size, device=dev)
            mm = tbl.mode_masks(xc[ar, n], mc[ar, n], w, e)
            f0 = self.state_features(xc[:, :t_len], sl[:, :t_len], mc[:, :t_len], w[:, None], lcs_f, x0)
            feats = torch.zeros(b_size, t_len + 1, NF, device=dev)
            feats[:, :t_len] = f0
            feats[ar, n + 1] = f0[ar, n]
            feats = torch.where(torch.arange(t_len + 1, device=dev)[None, :, None] <= (n + 1)[:, None, None], feats, torch.zeros_like(feats))
        pos = torch.arange(t_len, device=dev)[None]
        x_tok = torch.where(pos < n[:, None], lists_p[:, :t_len].clamp_min(0), torch.full((b_size, t_len), self.ntok, device=dev))
        zc = self._resolve_zc(init_d)[0] if "zp_world" in init_d else None
        prefix, cf = self.embed_prefix(cls_i, s, m, zc=zc)
        h = self.forward(prefix, cf, x_tok, feats)
        y = torch.where(pos < n[:, None], lists_p[:, :t_len].clamp_min(0), torch.full((b_size, t_len), self.eos_token, device=dev))
        logits = self.head(h[:, 2 : 2 + t_len])
        mlog = self.mode_head(h[ar, n + 3])
        mode_l = mode.to(dev).long()
        tgt_ok = allowed.gather(2, y[..., None])[..., 0] | ~live[:, :t_len]
        mode_ok = mm.gather(1, mode_l[:, None])[:, 0]
        sfac = init_d["zp_sfac"].to(dev).double() if "zp_sfac" in init_d else None
        lps, inside = self.s_logpdf(h[:, 1], s, sfac=sfac)
        drop = bool(self._c_mode_drop)
        masked_truth = (~tgt_ok.all(1) | ~inside) if drop else (~tgt_ok.all(1) | ~mode_ok | ~inside)
        al_eff = allowed | ~live[:, :t_len, None] | ~tgt_ok[..., None]
        mm_eff = mm | ~mode_ok[:, None]
        lg = logits.float().masked_fill(~al_eff, float("-inf"))
        lp = torch.log_softmax(lg, -1).gather(2, y[..., None])[..., 0]
        lp = torch.where(live[:, :t_len], lp, torch.zeros_like(lp))
        ml = mlog.float().masked_fill(~mm_eff, float("-inf"))
        lpm = torch.log_softmax(ml, -1).gather(1, mode_l[:, None])[:, 0]
        ntok = -lp.double().sum(1)
        nmode = -lpm.double()
        nll_list = ntok if drop else ntok + nmode
        nll_s = -lps
        nll = nll_list + (nll_s if self.s_loss else torch.zeros_like(nll_s))
        nll = torch.where(masked_truth, torch.full_like(nll, math.inf), nll)
        if not return_info:
            return nll
        return nll, dict(
            masked_truth=masked_truth,
            n=n,
            nll_s=nll_s.detach(),
            nll_list=nll_list.detach(),
            s_inside=inside,
            nll_tok=ntok.detach(),
            nll_mode=nmode.detach(),
            lp_tok=lp.detach(),
            y_tok=y,
            mode_ok=mode_ok,
        )

    def nll_rows(self, rows: Mapping[str, Any]):
        tbl = self.tables()
        lists, n, mode, _ = targets_from_rows_multichan(rows, tbl)
        init = init_features_from_rows(rows)
        return self.nll(init, lists, mode, n=n, return_info=True)

    @torch.no_grad()
    def sample(
        self,
        init: dict[str, Any],
        generator: torch.Generator | None = None,
        free_s: bool = False,
        *,
        row_encoder: Callable[[torch.Tensor], dict[str, Any]] | None = None,
    ) -> dict[str, torch.Tensor]:
        return sample_composition_kv(self, init, generator=generator, free_s=free_s, canonicalize=True, row_encoder=row_encoder)

    # ------------------------------------------------------------------ Prefix h1 & RateHeadM2 helpers
def make_multichan_composition(
    unified_catalog: dict[str, Any],
    zmap: nn.Module,
    *,
    channels: tuple[str, ...] | list[str] | None = None,
    device: str | torch.device = "cpu",
    seed: int = 1,
    s_loss: bool = True,
    joint_support: bool = True,
    compile_fast: bool = False,
    small: bool = False,
    rate_head: bool = True,
    rate_knots: int = 5,
    rate_mode: str = "s_head_residual",
    e_lo: float = DEFAULT_E_LO,
    e_hi: float = DEFAULT_E_HI,
    slot_cap: int = DEFAULT_SLOT_CAP,
    allow_high_e_beyond_9_gev: bool = False,
) -> CompositionGeneratorC76:
    """Build a standalone ``CompositionGeneratorC76`` with per-channel completion tables & ZTopoM2."""
    e_lo_r, e_hi_r = resolve_energy_support(
        None,
        default_e_lo=e_lo,
        default_e_hi=e_hi,
        allow_high_e_beyond_9_gev=bool(allow_high_e_beyond_9_gev),
    )
    arch = dict(d=64, L=2, H=4, ff=2, nfreq=8) if small else dict(d=256, L=6, H=8, ff=4, nfreq=8)
    return CompositionGeneratorC76(
        unified_catalog=unified_catalog,
        zmap=zmap,
        **arch,
        s_loss=s_loss,
        slot_cap=slot_cap,
        e_lo=e_lo_r,
        e_hi=e_hi_r,
        rate_head=rate_head,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        channels=channels,
        joint_support=joint_support,
        compile_fast=compile_fast,
        seed=seed,
        device=device,
    )


__all__ = [
    "CompositionGeneratorC76",
    "LOGS_MAX",
    "LOGS_MIN",
    "NF",
    "NMIX",
    "S_INIT_LOGS",
    "U_EPS",
    "_FastCPrepFeats",
    "_FastMultiCBucketForward",
    "_FastMultiCPostHead",
    "init_features_from_rows",
    "init_s_head",
    "make_multichan_composition",
    "rows_with_s",
    "s_of_rows",
    "support_record",
]
