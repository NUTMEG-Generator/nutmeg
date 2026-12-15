"""K91 encoder, causal transformer trunks (base & large), and species/group chooser.

Materializes ``BRCEncoder``, ``RMSNorm``, ``Block90``, ``CausalTrunk90``, ``FiLMBlock90``,
``TargetedLargeTrunk90``, ``Chooser``, and compiled fast blocks with zero ``_runtime``
dependencies and zero process-global state.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..charts.distributions import RMSInLinear, rms
from .zmap import ZScalar

N_TYPES: int = 277
CHOOSER_SEED: int = 6301
CHOOSER_HIDDEN: int = 256
BIG: int = 1 << 20
K90_VERSION: str = "k90-v1"


class RMSNorm(nn.Module):
    """Parameter-scaled RMSNorm matching CausalTrunk90/TargetedLargeTrunk90 weights."""

    def __init__(self, d: int, gain: float = 1.0, eps: float = 1e-6, learn: bool = True):
        super().__init__()
        self.eps = float(eps)
        if learn:
            self.weight = nn.Parameter(torch.full((int(d),), float(gain)))
        else:
            self.register_buffer("weight", torch.full((int(d),), float(gain)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class BRCEncoder(nn.Module):
    """Per-slot transformer decoder over final-state slots cross-attending to initial memory."""

    def __init__(
        self,
        context_width: int,
        capacity: int,
        n_modes: int,
        *,
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
        scalars: int = 2,
    ):
        super().__init__()
        self.identity_proj = nn.Linear(int(context_width), int(width))
        self.memory_proj = nn.Linear(int(context_width), int(width))
        self.rank = nn.Embedding(int(capacity), int(width))
        self.mode = nn.Embedding(int(n_modes), int(width))
        self.dependent_role = nn.Parameter(torch.zeros(int(width)))
        self.scalar = ZScalar(nn.Linear(int(scalars), int(width)), nn.SiLU(), nn.Linear(int(width), int(width)))
        layer = nn.TransformerDecoderLayer(
            int(width),
            int(heads),
            4 * int(width),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, int(layers))
        self.norm = nn.LayerNorm(int(width))

    def forward(
        self,
        identity: torch.Tensor,
        modes: torch.Tensor,
        slot: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor,
        scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_size, m_slots = modes.shape
        count = slot.sum(1)
        dep = torch.arange(m_slots, device=modes.device)[None] == (count - 1)[:, None]
        rank = self.rank(torch.arange(m_slots, device=modes.device))[None].expand(b_size, -1, -1)
        role = torch.where(dep[..., None], self.dependent_role[None, None], rank)
        s = self.scalar(scalars.to(identity))
        query = self.identity_proj(identity) + role + self.mode(modes) + s[:, None]
        h = self.decoder(
            query,
            self.memory_proj(memory),
            tgt_key_padding_mask=~slot,
            memory_key_padding_mask=~memory_mask,
        )
        return self.norm(h), s


class Block90(nn.Module):
    """Pre-norm causal attention block with QK-RMSNorm and zero-initialized residual projections."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        assert d % heads == 0
        self.h = int(heads)
        self.dh = int(d) // int(heads)
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(self.dh)
        self.kn = RMSNorm(self.dh)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.f1 = nn.Linear(d, ff)
        self.f2 = nn.Linear(ff, d)
        with torch.no_grad():
            self.o.weight.zero_()
            self.f2.weight.zero_()
            self.f2.bias.zero_()

    def qkv_heads(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_size, t_len, _ = h.shape
        q, k, v = self.qkv(self.n1(h)).view(b_size, t_len, 3, self.h, self.dh).unbind(2)
        return self.qn(q).transpose(1, 2), self.kn(k).transpose(1, 2), v.transpose(1, 2)

    def finish(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        b_size, n_h, t_len, dh = a.shape
        h = h + self.o(a.transpose(1, 2).reshape(b_size, t_len, n_h * dh))
        return h + self.f2(F.gelu(self.f1(self.n2(h))))

    def forward(
        self,
        h: torch.Tensor,
        allow: torch.Tensor | None,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        q, k, v = self.qkv_heads(h)
        if kv is not None:
            k = torch.cat((kv[0], k), dim=2)
            v = torch.cat((kv[1], v), dim=2)
        if allow is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        return self.finish(h, a), (k, v)


class _FastTrunk90Blocks(nn.Module):
    """Parameter-sharing compiled block stack for CausalTrunk90 (single sequence dim L)."""

    def __init__(self, trunk: "CausalTrunk90", use_bf16: bool = False):
        super().__init__()
        self.blocks = trunk.blocks
        self.out_norm = trunk.out_norm
        self.use_bf16 = bool(use_bf16)

    @staticmethod
    def _rms(x: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), norm.weight.to(x.dtype), norm.eps)

    def forward(self, h: torch.Tensor, allow: torch.Tensor | None) -> torch.Tensor:
        out_dtype = h.dtype
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and h.is_cuda) else nullcontext()
        with ctx:
            for blk in self.blocks:
                nx = self._rms(h, blk.n1)
                b_size, seq_len, d_emb = nx.shape
                q, k, v = blk.qkv(nx).view(b_size, seq_len, 3, blk.h, blk.dh).unbind(dim=2)
                q = self._rms(q, blk.qn).transpose(1, 2)
                k = self._rms(k, blk.kn).transpose(1, 2)
                v = v.transpose(1, 2)
                if allow is None:
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
                h = h + blk.o(a.transpose(1, 2).reshape(b_size, seq_len, d_emb))
                h = h + blk.f2(F.gelu(blk.f1(self._rms(h, blk.n2))))
            h = self._rms(h, self.out_norm)
        return h.to(out_dtype) if self.use_bf16 else h


class CausalTrunk90(nn.Module):
    """Non-recurrent causal transformer trunk with KV-cached sampling & fast compiled TF."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        s_cols: tuple[int, int],
        s_width: int,
        mem_width: int = 128,
        n_mem: int = 3,
        layers: int = 4,
        heads: int = 8,
        ff_mult: int = 4,
        out_gain: float = 0.35,
        learn_gain: bool = True,
    ):
        super().__init__()
        d = int(hidden_size)
        self.input_size = int(input_size)
        self.hidden_size = d
        self.num_layers = int(layers)
        self.batch_first = True
        self.bidirectional = False
        self.s_cols = (int(s_cols[0]), int(s_cols[1]))
        assert self.s_cols[1] - self.s_cols[0] == int(s_width) and self.s_cols[1] <= self.input_size
        self.n_mem = int(n_mem)
        self.in_proj = nn.Linear(self.input_size, d)
        self.s_proj = nn.Linear(int(s_width), d)
        self.mem_proj = nn.Linear(int(mem_width), d)
        self.type_emb = nn.Embedding(2 + self.n_mem, d)
        with torch.no_grad():
            self.type_emb.weight.mul_(0.02)
        self.blocks = nn.ModuleList(Block90(d, int(heads), int(ff_mult) * d) for _ in range(self.num_layers))
        self.out_norm = RMSNorm(d, gain=out_gain, learn=bool(learn_gain))
        self.cfg = dict(
            version=K90_VERSION,
            input_size=self.input_size,
            hidden=d,
            layers=self.num_layers,
            heads=int(heads),
            ff_mult=int(ff_mult),
            s_cols=list(self.s_cols),
            mem_width=int(mem_width),
            n_mem=self.n_mem,
            out_gain=float(out_gain),
            learn_gain=bool(learn_gain),
        )
        self._fast_use_bf16 = False

    def enable_fast_blocks(self, *, compile_trunk: bool = False, use_bf16: bool = False) -> None:
        core = _FastTrunk90Blocks(self, use_bf16=use_bf16)
        self._fast_use_bf16 = bool(use_bf16)
        self.__dict__["_m2_fast_core"] = core
        self.__dict__["_m2_fast_core_exec"] = (
            torch.compile(core, dynamic=True) if (compile_trunk and self.in_proj.weight.is_cuda) else core
        )

    def prefix(
        self,
        x0: torch.Tensor,
        mem: torch.Tensor | None,
        mem_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_size = x0.shape[0]
        dev = x0.device
        s = x0[:, self.s_cols[0] : self.s_cols[1]]
        toks = [self.s_proj(s)[:, None] + self.type_emb.weight[1]]
        ok = [torch.ones(b_size, 1, dtype=torch.bool, device=dev)]
        if mem is not None:
            k_len = mem.shape[1]
            assert k_len <= self.n_mem, (k_len, self.n_mem)
            toks.append(self.mem_proj(mem.to(x0.dtype)) + self.type_emb.weight[2 : 2 + k_len][None])
            ok.append(torch.ones(b_size, k_len, dtype=torch.bool, device=dev) if mem_mask is None else mem_mask.bool())
        return torch.cat(toks, dim=1), torch.cat(ok, dim=1)

    def slots(self, x: torch.Tensor) -> torch.Tensor:
        return self.in_proj(x) + self.type_emb.weight[0]

    @torch.compiler.disable
    def forward(
        self,
        x: torch.Tensor,
        hx: dict[str, Any] | None = None,
        mem: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        assert x.dim() == 3, "batch_first [B, T, D_in]"
        b_size, t_len, _ = x.shape
        core_exec = self.__dict__.get("_m2_fast_core_exec")
        if core_exec is not None and hx is None and t_len > 1:
            use_bf16 = bool(self._fast_use_bf16 and x.is_cuda)
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with ctx:
                s = x[:, 0, self.s_cols[0] : self.s_cols[1]]
                s_tok = self.s_proj(s)[:, None] + self.type_emb.weight[1]
                if mem is not None:
                    k_len = mem.shape[1]
                    m_tok = self.mem_proj(mem.to(x.dtype)) + self.type_emb.weight[2 : 2 + k_len][None]
                    pre = torch.cat((s_tok, m_tok), dim=1)
                else:
                    pre = s_tok
                p_len = int(pre.shape[1])
                h = torch.cat((pre, self.in_proj(x) + self.type_emb.weight[0]), dim=1)
            if use_bf16 and h.dtype != x.dtype:
                h = h.to(x.dtype)
            allow = None
            if mem is not None and mem_mask is not None and not bool(mem_mask.all()):
                seq_len = p_len + t_len
                i = torch.arange(seq_len, device=x.device)
                causal = (i[None, :] <= i[:, None]) & ((i[:, None] >= p_len) | (i[None, :] < p_len))
                pok = torch.cat((torch.ones(b_size, 1, dtype=torch.bool, device=x.device), mem_mask.bool()), dim=1)
                keyok = torch.cat((pok, torch.ones(b_size, t_len, dtype=torch.bool, device=x.device)), dim=1)
                allow = (causal[None] & keyok[:, None, :])[:, None]
            return core_exec(h, allow)[:, p_len:], None

        if hx is None:
            pre, pok = self.prefix(x[:, 0], mem, mem_mask)
            p_len = pre.shape[1]
            h = torch.cat((pre, self.slots(x)), dim=1)
            seq_len = p_len + t_len
            i = torch.arange(seq_len, device=x.device)
            causal = (i[None, :] <= i[:, None]) & ((i[:, None] >= p_len) | (i[None, :] < p_len))
            keyok = torch.cat((pok, torch.ones(b_size, t_len, dtype=torch.bool, device=x.device)), dim=1)
            allow = (causal[None] & keyok[:, None, :])[:, None]
            cache = [] if t_len == 1 else None
            for blk in self.blocks:
                h, kv = blk(h, allow)
                if cache is not None:
                    cache.append(kv)
            g = self.out_norm(h[:, p_len:])
            return g, (None if cache is None else dict(kv=cache, keyok=keyok, P=p_len, n=t_len))

        assert t_len == 1, "cached steps take one slot"
        keyok = torch.cat((hx["keyok"], torch.ones(b_size, 1, dtype=torch.bool, device=x.device)), dim=1)
        allow = keyok[:, None, None, :]
        h = self.slots(x)
        new_kv = []
        for blk, kv in zip(self.blocks, hx["kv"]):
            h, kv2 = blk(h, allow, kv=kv)
            new_kv.append(kv2)
        return self.out_norm(h), dict(kv=new_kv, keyok=keyok, P=hx["P"], n=hx["n"] + 1)


class FiLMBlock90(nn.Module):
    """Pre-norm causal transformer block with per-layer zero-init z' AdaLN/FiLM."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        assert d % heads == 0
        self.h = int(heads)
        self.dh = int(d) // int(heads)
        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = RMSNorm(self.dh)
        self.kn = RMSNorm(self.dh)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.f1 = nn.Linear(d, ff)
        self.f2 = nn.Linear(ff, d)
        with torch.no_grad():
            self.o.weight.zero_()
            self.f2.weight.zero_()
            self.f2.bias.zero_()

    def forward(
        self,
        h: torch.Tensor,
        allow: torch.Tensor | None,
        film_blk: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        s1, b1, s2, b2 = film_blk[:, 0:1, :], film_blk[:, 1:2, :], film_blk[:, 2:3, :], film_blk[:, 3:4, :]
        nx = self.n1(h) * (1.0 + s1) + b1
        b_size, t_len, d_emb = nx.shape
        q, k, v = self.qkv(nx).view(b_size, t_len, 3, self.h, self.dh).unbind(2)
        q = self.qn(q).transpose(1, 2)
        k = self.kn(k).transpose(1, 2)
        v = v.transpose(1, 2)
        if kv is not None:
            k = torch.cat((kv[0], k), dim=2)
            v = torch.cat((kv[1], v), dim=2)
        if allow is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        h = h + self.o(a.transpose(1, 2).reshape(b_size, t_len, d_emb))
        ny = self.n2(h) * (1.0 + s2) + b2
        h = h + self.f2(F.gelu(self.f1(ny)))
        return h, (k, v)


class _FastLargeTrunk90Blocks(nn.Module):
    """Parameter-sharing compiled block stack for TargetedLargeTrunk90."""

    def __init__(self, trunk: "TargetedLargeTrunk90", use_bf16: bool = False):
        super().__init__()
        self.blocks = trunk.blocks
        self.out_norm_in = trunk.out_norm_in
        self.out_proj = trunk.out_proj
        self.out_norm = trunk.out_norm
        self.use_bf16 = bool(use_bf16)

    @staticmethod
    def _rms(x: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), norm.weight.to(x.dtype), norm.eps)

    def forward(self, h: torch.Tensor, allow: torch.Tensor | None, film: torch.Tensor) -> torch.Tensor:
        out_dtype = h.dtype
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and h.is_cuda) else nullcontext()
        with ctx:
            film_t = film.to(h.dtype)
            for li, blk in enumerate(self.blocks):
                fb = film_t[:, li]
                nx = self._rms(h, blk.n1) * (1.0 + fb[:, 0:1, :]) + fb[:, 1:2, :]
                b_size, seq_len, d_emb = nx.shape
                q, k, v = blk.qkv(nx).view(b_size, seq_len, 3, blk.h, blk.dh).unbind(dim=2)
                q = self._rms(q, blk.qn).transpose(1, 2)
                k = self._rms(k, blk.kn).transpose(1, 2)
                v = v.transpose(1, 2)
                if allow is None:
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
                h = h + blk.o(a.transpose(1, 2).reshape(b_size, seq_len, d_emb))
                ny = self._rms(h, blk.n2) * (1.0 + fb[:, 2:3, :]) + fb[:, 3:4, :]
                h = h + blk.f2(F.gelu(blk.f1(ny)))
            h = self._rms(self.out_proj(self._rms(h, self.out_norm_in)), self.out_norm)
        return h.to(out_dtype) if self.use_bf16 else h


class TargetedLargeTrunk90(nn.Module):
    """Wider/deeper CausalTrunk90 with per-block z' FiLM (keeps 256D output contract)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        d_trunk: int = 512,
        s_cols: tuple[int, int],
        s_width: int,
        mem_width: int = 256,
        n_mem: int = 3,
        layers: int = 6,
        heads: int = 8,
        ff_mult: int = 4,
        zdim: int = 16,
        z_hidden: int = 128,
        out_gain: float = 0.35,
        learn_gain: bool = True,
    ):
        super().__init__()
        d = int(d_trunk)
        h_out = int(hidden_size)
        self.input_size = int(input_size)
        self.hidden_size = h_out
        self.d_trunk = d
        self.num_layers = int(layers)
        self.zdim = int(zdim)
        self.batch_first = True
        self.bidirectional = False
        self.s_cols = (int(s_cols[0]), int(s_cols[1]))
        assert self.s_cols[1] - self.s_cols[0] == int(s_width) and self.s_cols[1] <= self.input_size
        self.n_mem = int(n_mem)
        self.in_proj = nn.Linear(self.input_size, d)
        self.s_proj = nn.Linear(int(s_width), d)
        self.mem_proj = nn.Linear(int(mem_width), d)
        self.type_emb = nn.Embedding(2 + self.n_mem, d)
        with torch.no_grad():
            self.type_emb.weight.mul_(0.02)
        self.z_mlp = nn.Sequential(
            nn.Linear(self.zdim, int(z_hidden)),
            nn.GELU(),
            nn.Linear(int(z_hidden), int(z_hidden)),
            nn.GELU(),
        )
        self.z_film = nn.Linear(int(z_hidden), self.num_layers * 4 * d)
        with torch.no_grad():
            self.z_film.weight.zero_()
            self.z_film.bias.zero_()
        self.blocks = nn.ModuleList(FiLMBlock90(d, int(heads), int(ff_mult) * d) for _ in range(self.num_layers))
        self.out_norm_in = RMSNorm(d)
        self.out_proj = nn.Linear(d, h_out, bias=False)
        self.out_norm = RMSNorm(h_out, gain=out_gain, learn=bool(learn_gain))
        self._fast_use_bf16 = False

    def enable_fast_blocks(self, *, compile_trunk: bool = False, use_bf16: bool = False) -> None:
        core = _FastLargeTrunk90Blocks(self, use_bf16=use_bf16)
        self._fast_use_bf16 = bool(use_bf16)
        self.__dict__["_m2_fast_core"] = core
        self.__dict__["_m2_fast_core_exec"] = (
            torch.compile(core, dynamic=True) if (compile_trunk and self.in_proj.weight.is_cuda) else core
        )

    def _compute_film(
        self,
        b_size: int,
        dtype: torch.dtype,
        device: torch.device,
        z_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_in = z_vec if z_vec is not None else self.__dict__.get("_active_z")
        if z_in is None:
            return torch.zeros(b_size, self.num_layers, 4, self.d_trunk, dtype=dtype, device=device)
        z_t = z_in.to(device=device, dtype=self.z_mlp[0].weight.dtype)
        return self.z_film(self.z_mlp(z_t)).view(b_size, self.num_layers, 4, self.d_trunk).to(dtype)

    def prefix(
        self,
        x0: torch.Tensor,
        mem: torch.Tensor | None,
        mem_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_size = x0.shape[0]
        dev = x0.device
        s = x0[:, self.s_cols[0] : self.s_cols[1]]
        toks = [self.s_proj(s)[:, None] + self.type_emb.weight[1]]
        ok = [torch.ones(b_size, 1, dtype=torch.bool, device=dev)]
        if mem is not None:
            k_len = mem.shape[1]
            assert k_len <= self.n_mem, (k_len, self.n_mem)
            toks.append(self.mem_proj(mem.to(x0.dtype)) + self.type_emb.weight[2 : 2 + k_len][None])
            ok.append(torch.ones(b_size, k_len, dtype=torch.bool, device=dev) if mem_mask is None else mem_mask.bool())
        return torch.cat(toks, dim=1), torch.cat(ok, dim=1)

    def slots(self, x: torch.Tensor) -> torch.Tensor:
        return self.in_proj(x) + self.type_emb.weight[0]

    def project_out(self, h: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.out_proj(self.out_norm_in(h)))

    @torch.compiler.disable
    def forward(
        self,
        x: torch.Tensor,
        hx: dict[str, Any] | None = None,
        mem: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,
        *,
        z_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        assert x.dim() == 3, "batch_first [B, T, D_in]"
        b_size, t_len, _ = x.shape
        core_exec = self.__dict__.get("_m2_fast_core_exec")
        if core_exec is not None and hx is None and t_len > 1:
            use_bf16 = bool(self._fast_use_bf16 and x.is_cuda)
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
            with ctx:
                s = x[:, 0, self.s_cols[0] : self.s_cols[1]]
                s_tok = self.s_proj(s)[:, None] + self.type_emb.weight[1]
                if mem is not None:
                    k_len = mem.shape[1]
                    m_tok = self.mem_proj(mem.to(x.dtype)) + self.type_emb.weight[2 : 2 + k_len][None]
                    pre = torch.cat((s_tok, m_tok), dim=1)
                else:
                    pre = s_tok
                p_len = int(pre.shape[1])
                h = torch.cat((pre, self.in_proj(x) + self.type_emb.weight[0]), dim=1)
                film = self._compute_film(b_size, h.dtype, x.device, z_vec=z_vec)
            if use_bf16 and h.dtype != x.dtype:
                h = h.to(x.dtype)
                film = film.to(x.dtype)
            allow = None
            if mem is not None and mem_mask is not None and not bool(mem_mask.all()):
                seq_len = p_len + t_len
                i = torch.arange(seq_len, device=x.device)
                causal = (i[None, :] <= i[:, None]) & ((i[:, None] >= p_len) | (i[None, :] < p_len))
                pok = torch.cat((torch.ones(b_size, 1, dtype=torch.bool, device=x.device), mem_mask.bool()), dim=1)
                keyok = torch.cat((pok, torch.ones(b_size, t_len, dtype=torch.bool, device=x.device)), dim=1)
                allow = (causal[None] & keyok[:, None, :])[:, None]
            return core_exec(h, allow, film)[:, p_len:], None

        if hx is None:
            film = self._compute_film(b_size, x.dtype, x.device, z_vec=z_vec)
            pre, pok = self.prefix(x[:, 0], mem, mem_mask)
            p_len = pre.shape[1]
            h = torch.cat((pre, self.slots(x)), dim=1)
            seq_len = p_len + t_len
            i = torch.arange(seq_len, device=x.device)
            causal = (i[None, :] <= i[:, None]) & ((i[:, None] >= p_len) | (i[None, :] < p_len))
            keyok = torch.cat((pok, torch.ones(b_size, t_len, dtype=torch.bool, device=x.device)), dim=1)
            allow = (causal[None] & keyok[:, None, :])[:, None]
            cache = [] if t_len == 1 else None
            for li, blk in enumerate(self.blocks):
                h, kv = blk(h, allow, film[:, li])
                if cache is not None:
                    cache.append(kv)
            g = self.project_out(h[:, p_len:])
            return g, (None if cache is None else dict(kv=cache, keyok=keyok, P=p_len, n=t_len, film=film))

        assert t_len == 1, "cached steps take one slot"
        film = hx["film"]
        keyok = torch.cat((hx["keyok"], torch.ones(b_size, 1, dtype=torch.bool, device=x.device)), dim=1)
        allow = keyok[:, None, None, :]
        h = self.slots(x)
        new_kv = []
        for li, (blk, kv) in enumerate(zip(self.blocks, hx["kv"])):
            h, kv2 = blk(h, allow, film[:, li], kv=kv)
            new_kv.append(kv2)
        return self.project_out(h), dict(kv=new_kv, keyok=keyok, P=hx["P"], n=hx["n"] + 1, film=film)

from .chooser63 import (  # noqa: E402
    Chooser,
    _FastChooserLogp,
    canon_perm,
    canonicalize_enc_chart,
    chooser_draw,
    chooser_features,
    chooser_n_inputs,
    count_encode,
    free_mask,
    masked_log_softmax,
    remaining_counts,
    remnant_mask,
    slot_map,
    tf_chooser_logits,
    to_standard,
)

__all__ = [
    "BIG",
    "BRCEncoder",
    "Block90",
    "CHOOSER_HIDDEN",
    "CHOOSER_SEED",
    "CausalTrunk90",
    "Chooser",
    "FiLMBlock90",
    "K90_VERSION",
    "N_TYPES",
    "RMSInLinear",
    "RMSNorm",
    "TargetedLargeTrunk90",
    "_FastChooserLogp",
    "_FastLargeTrunk90Blocks",
    "_FastTrunk90Blocks",
    "canon_perm",
    "canonicalize_enc_chart",
    "chooser_draw",
    "chooser_features",
    "chooser_n_inputs",
    "count_encode",
    "free_mask",
    "masked_log_softmax",
    "remaining_counts",
    "remnant_mask",
    "rms",
    "slot_map",
    "tf_chooser_logits",
    "to_standard",
]
