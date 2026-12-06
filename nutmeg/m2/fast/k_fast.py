"""K-model (CausalTrunk90 + PRET65BK90K91 + C2F/Grid91 + Chooser/Terms61) speed optimizations.

Tier 1 (exact FP32+TF32 parity):
  1. FastCausalTrunk90: fused F.rms_norm, algebraically exact is_causal=True (no [B,1,L,L]
     bool mask when mem_mask is all-True), and standalone torch.compile (eliminating the
     eager 78ms/step trunk bottleneck without Inductor CantSplit).
  2. Clean K graphs:
     - pre-primes absent() before torch.compile (eliminating graph break #0);
     - batched pre-check for ultra-narrow c2f91 windows / tiny partner log-widths before
       _nll51c so partner.score_grid and c2f91.log_prob_xi do not emit ~12 host-sync
       graph breaks inside the compiled likelihood graph (exact fallback whenever any
       tiny/narrow row exists in the batch);
     - SC_C2F52=1 context-once projection in C2F heads (-25% C2F MLP FLOPs);
     - async assert in _xcls_tf + compiled _split_logf + cached chooser cls65_model for
       live65 (eliminating live65's redundant second CH.tf_logits MLP pass).

Tier 2 (selective BF16):
  - Optional torch.autocast('cuda', dtype=torch.bfloat16) on:
    * CausalTrunk90 (unlocks BF16 FlashAttention-2 + BF16 Tensor Cores);
    * BRCEncoder (mdl.encoder);
    * K head MLP projections (head_z, head_c, xi_head/q_head/xs_head MLP, phi_head,
      pair_net, y_head, psi_head, role59, xin59, xcls62, ch63), casting outputs back
      to FP32 before chart91 / tmol91 / vm91 / c2f91 / log_softmax / FP64 reductions.
"""
from __future__ import annotations

import math
import os
from contextlib import nullcontext
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- 1. FastCausalTrunk90
class _FastTrunk90Blocks(nn.Module):
    """Parameter-sharing compiled block stack for CausalTrunk90 taking a single [B, L, d] tensor.

    Keeping prefix+slot concatenation outside the compiled graph prevents Inductor 2.13's
    mix_order_reduction CantSplit bug (`s27*s77 + s77*s98 + s77 not divisible by s77`)
    because the compiled graph only sees ONE symbolic sequence dimension L.
    """

    def __init__(self, trunk, use_bf16: bool = False):
        super().__init__()
        self.blocks = trunk.blocks
        self.out_norm = trunk.out_norm
        self.use_bf16 = bool(use_bf16)

    @staticmethod
    def _rms(x: torch.Tensor, norm) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), norm.weight.to(x.dtype), norm.eps)

    def forward(self, h: torch.Tensor, allow: torch.Tensor | None) -> torch.Tensor:
        out_dtype = h.dtype
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and h.is_cuda) else nullcontext()
        with ctx:
            for blk in self.blocks:
                nx = self._rms(h, blk.n1)
                B, L, D = nx.shape
                qkv = blk.qkv(nx).view(B, L, 3, blk.h, blk.dh)
                q, k, v = qkv.unbind(dim=2)
                q = self._rms(q, blk.qn).transpose(1, 2)
                k = self._rms(k, blk.kn).transpose(1, 2)
                v = v.transpose(1, 2)
                if allow is None:
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
                h = h + blk.o(a.transpose(1, 2).reshape(B, L, D))
                h = h + blk.f2(F.gelu(blk.f1(self._rms(h, blk.n2))))
            h = self._rms(h, self.out_norm)
        return h.to(out_dtype) if self.use_bf16 else h


class _FastLargeTrunk90Blocks(nn.Module):
    """Parameter-sharing compiled block stack for TargetedLargeTrunk90 with per-layer z' FiLM."""

    def __init__(self, trunk, use_bf16: bool = False):
        super().__init__()
        self.blocks = trunk.blocks
        self.out_norm_in = trunk.out_norm_in
        self.out_proj = trunk.out_proj
        self.out_norm = trunk.out_norm
        self.use_bf16 = bool(use_bf16)

    @staticmethod
    def _rms(x: torch.Tensor, norm) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), norm.weight.to(x.dtype), norm.eps)

    def forward(self, h: torch.Tensor, allow: torch.Tensor | None, film: torch.Tensor) -> torch.Tensor:
        out_dtype = h.dtype
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (self.use_bf16 and h.is_cuda) else nullcontext()
        with ctx:
            film_t = film.to(h.dtype)
            for li, blk in enumerate(self.blocks):
                fb = film_t[:, li]
                s1 = fb[:, 0:1, :]
                b1 = fb[:, 1:2, :]
                s2 = fb[:, 2:3, :]
                b2 = fb[:, 3:4, :]
                nx = self._rms(h, blk.n1) * (1.0 + s1) + b1
                B, L, D = nx.shape
                qkv = blk.qkv(nx).view(B, L, 3, blk.h, blk.dh)
                q, k, v = qkv.unbind(dim=2)
                q = self._rms(q, blk.qn).transpose(1, 2)
                k = self._rms(k, blk.kn).transpose(1, 2)
                v = v.transpose(1, 2)
                if allow is None:
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                else:
                    a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
                h = h + blk.o(a.transpose(1, 2).reshape(B, L, D))
                ny = self._rms(h, blk.n2) * (1.0 + s2) + b2
                h = h + blk.f2(F.gelu(blk.f1(ny)))
            h = self._rms(self.out_proj(self._rms(h, self.out_norm_in)), self.out_norm)
        return h.to(out_dtype) if self.use_bf16 else h


def install_fast_trunk90(mdl, *, compile_trunk: bool = True, use_bf16: bool = False):
    """Replace CausalTrunk90 or TargetedLargeTrunk90 eager path with fused RMSNorm + causal SDPA + compile."""
    trunk = getattr(mdl, "gru", None)
    tname = type(trunk).__name__ if trunk is not None else ""
    if trunk is None or tname not in ("CausalTrunk90", "TargetedLargeTrunk90"):
        return mdl
    if getattr(trunk, "_m2_fast_installed", False):
        return mdl

    is_large = tname == "TargetedLargeTrunk90"
    orig_forward = trunk.forward
    core = _FastLargeTrunk90Blocks(trunk, use_bf16=use_bf16) if is_large else _FastTrunk90Blocks(trunk, use_bf16=use_bf16)
    is_cuda = trunk.in_proj.weight.is_cuda
    if compile_trunk and is_cuda:
        core_exec = torch.compile(core, dynamic=True)
    else:
        core_exec = core

    @torch.compiler.disable
    def fast_forward(self_tr, x, hx=None, mem=None, mem_mask=None):
        # Cached sampling or single-slot calls fall back to stock code verbatim.
        if hx is not None or x.shape[1] <= 1:
            return orig_forward(x, hx=hx, mem=mem, mem_mask=mem_mask)

        # Build prefix + slot embeddings eagerly (fast single-GEMM ops) so core_exec sees one L dim.
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and x.is_cuda) else nullcontext()
        with ctx:
            s = x[:, 0, self_tr.s_cols[0]:self_tr.s_cols[1]]
            s_tok = self_tr.s_proj(s)[:, None] + self_tr.type_emb.weight[1]
            if mem is not None:
                K = mem.shape[1]
                m_tok = self_tr.mem_proj(mem.to(x.dtype)) + self_tr.type_emb.weight[2:2 + K][None]
                pre = torch.cat((s_tok, m_tok), dim=1)
            else:
                pre = s_tok
            P = int(pre.shape[1])
            slots = self_tr.in_proj(x) + self_tr.type_emb.weight[0]
            h = torch.cat((pre, slots), dim=1)
            film = self_tr._compute_film(x.shape[0], h.dtype, x.device) if is_large else None
        if use_bf16 and h.dtype != x.dtype:
            h = h.to(x.dtype)
            if film is not None:
                film = film.to(x.dtype)

        allow = None
        if mem is not None and mem_mask is not None:
            if not bool(mem_mask.all()):
                B, T, _ = x.shape
                L = P + T
                i = torch.arange(L, device=x.device)
                causal = i[None, :] <= i[:, None]
                pok = torch.cat((torch.ones(B, 1, dtype=torch.bool, device=x.device), mem_mask.bool()), dim=1)
                keyok = torch.cat((pok, torch.ones(B, T, dtype=torch.bool, device=x.device)), dim=1)
                allow = (causal[None] & keyok[:, None, :])[:, None]
        if is_large:
            g = core_exec(h, allow, film)[:, P:]
        else:
            g = core_exec(h, allow)[:, P:]
        return g, None

    trunk.forward = MethodType(fast_forward, trunk)
    trunk.__dict__["_m2_fast_core"] = core
    trunk.__dict__["_m2_fast_core_exec"] = core_exec
    trunk.__dict__["_m2_fast_installed"] = True
    return mdl


# --------------------------------------------------------------------------- 2. Clean K Graphs & C2F52
@torch.no_grad()
def _batch_has_special_c2f(mdl, geo: dict) -> bool:
    """Single ultra-cheap GPU check whether ANY C2F window in geo might trigger tiny (<0) or narrow (<=3.7e-9).

    Uses the mathematically guaranteed sufficient bound:
      span = asinh(hi/s) - asinh((hi-w)/s) >= w / (|hi| + w + s).
    Whenever w >= 1e-6 * (|hi| + w + s), span >= 1e-6 >> threshold (~3.7e-9 * max(|asinh(hi/s)|, 1)),
    so narrow is mathematically impossible — avoiding all expensive FP64 asinh/atanh/hypot calls!
    If any entry violates this conservative bound (or has w < 0), falls back to exact orig_grid91.
    """
    flags = []
    checks = (
        ("xi_head", "xwidth", "xhi"),
        ("q_head", "pQwidth", "pQhi"),
        ("q_head", "sQwidth", "sQhi"),
        ("q_head", "cQwidth", "cQhi"),
    )
    for h_attr, wk, hk in checks:
        w = geo.get(wk)
        hi = geo.get(hk)
        head = getattr(mdl, h_attr, None)
        if w is None or hi is None or head is None or w.numel() == 0:
            continue
        s_val = float(head.s)
        flags.append(((w < 0) | ((w > 0) & (w < 1e-6 * (hi.abs() + w + s_val)))).any())

    c62 = geo.get("c62")
    if isinstance(c62, dict):
        for h_attr, wk, hk in (
            ("xi_head", "t_xwidth", "t_xhi"),
            ("xs_head", "t_xs2width", "t_xshi2"),
            ("xs_head", "t_xswidth", "t_xshi"),
        ):
            w = c62.get(wk)
            hi = c62.get(hk)
            head = getattr(mdl, h_attr, None)
            if w is None or hi is None or head is None or w.numel() == 0:
                continue
            s_val = float(head.s)
            flags.append(((w < 0) | ((w > 0) & (w < 1e-6 * (hi.abs() + w + s_val)))).any())

    if not flags:
        return False
    return bool(torch.stack(flags).any().item())


def _wrap_bf16_module_out_fp32(mod: nn.Module):
    """Wrap a linear/MLP module's forward in BF16 autocast while casting outputs back to FP32."""
    if getattr(mod, "_m2_bf16_wrapped", False):
        return
    orig = mod.forward

    def bf16_fwd(self_m, *args, **kwargs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = orig(*args, **kwargs)
        if torch.is_tensor(out):
            return out.float() if out.is_floating_point() else out
        if isinstance(out, tuple):
            return tuple(x.float() if (torch.is_tensor(x) and x.is_floating_point()) else x for x in out)
        return out

    mod.forward = MethodType(bf16_fwd, mod)
    mod._m2_bf16_wrapped = True


def _rms70_context(g_in: torch.Tensor, lin0: nn.Module) -> torch.Tensor | None:
    """Apply stab70.RMSInLinear normalization to context g once (before split F.linear).

    Returns normalized g_in when n_norm70 <= ctx (or None if n_norm70 > ctx, requiring
    full lin0([g, feat]) fallback). Exact match to stab70.rms(x, eps=1e-6).
    """
    n_norm = getattr(lin0, "n_norm70", None)
    if n_norm is None:
        return g_in
    ctx = g_in.shape[-1]
    if n_norm > ctx:
        return None
    if n_norm == ctx:
        return g_in * torch.rsqrt(g_in.pow(2).mean(-1, keepdim=True) + 1e-6)
    head = g_in[..., :n_norm]
    head = head * torch.rsqrt(head.pow(2).mean(-1, keepdim=True) + 1e-6)
    return torch.cat((head, g_in[..., n_norm:]), -1)


def _install_rms_aware_c2f52(mdl) -> int:
    """Upgrade c2f30.C2FHead instances to context-once c2f52 while preserving stab70.RMSInLinear.

    Stock c2f52.py (Test 52) predates stab70.RMSInLinear (Test 70) and calls
    F.linear(g, lin0.weight[:, :ctx]) directly, silently bypassing RMS normalization
    on xi_head.mlp[0]. Applying stab70.rms(g, eps=1e-6) ONCE per entry before the
    split linear is both mathematically identical to RMSInLinear and faster (1x RMS
    instead of 3x across C2F levels).
    """
    try:
        import c2f30
        import c2f52
    except ImportError:
        return 0

    class C2FHead(c2f52.C2FHead):
        def _path_logp(self, g, j, ulo, uhi):
            lin0 = self.mlp[0]
            dt = lin0.weight.dtype
            g_in = _rms70_context(g.to(dt), lin0)
            # Fall back to full module-call path whenever n_norm70 > ctx or lin0 carries LoRA / forward hooks
            # so hooks on xi_head.mlp.0, q_head.mlp.0, and xs_head.mlp.0 NEVER get silently bypassed by F.linear!
            if g_in is None or hasattr(lin0, "lora_ad") or len(lin0._forward_hooks) > 0:
                return c2f30.C2FHead._path_logp(self, g, j, ulo, uhi)
            P = len(j)
            feats, masks, digits, offs = [], [], [], []
            k = torch.arange(self.K, device=j.device)
            ctx = g_in.shape[-1]
            for l in range(self.D):
                parent = j // (self.K ** (self.D - l))
                digits.append((j // (self.K ** (self.D - 1 - l))) % self.K)
                feats.append(self._features_rest(ulo, uhi, parent, l, dt))
                span = self.K ** (self.D - 1 - l)
                start = (parent[:, None] * self.K + k[None]) * span
                e0, e1 = self.edge(start), self.edge(start + span)
                mm = torch.minimum(e1, uhi[:, None]) - torch.maximum(e0, ulo[:, None])
                masks.append(mm > 0)
                offs.append(torch.log(torch.where(mm > 0, mm, torch.ones_like(mm)) / (e1 - e0)))
            hg = F.linear(g_in, lin0.weight[:, :ctx])
            hf = F.linear(torch.cat(feats, 0), lin0.weight[:, ctx:], lin0.bias)
            x = (hf.view(self.D, P, -1) + hg[None]).view(self.D * P, -1)
            logits = self.mlp[1:](x).view(self.D, P, self.K)
            mask = torch.stack(masks, 0)
            if self.overlap_offset:
                logits = logits + torch.stack(offs, 0).to(logits.dtype)
            lsm = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
            d = torch.stack(digits, 0)
            lp = lsm.gather(-1, d[..., None])[..., 0].double().sum(0)
            return lp, mask.gather(-1, d[..., None])[..., 0].all(0)

    n = 0
    for mod in mdl.modules():
        if type(mod) in (c2f30.C2FHead, c2f52.C2FHead):
            mod.__class__ = C2FHead
            n += 1
    return n


def _wrap_c2f_mlp_bf16(head):
    """Run only the C2F head's linear/MLP trunk in BF16; keep edge/overlap/log_softmax in FP32/FP64."""
    if getattr(head, "_m2_bf16_c2f_wrapped", False):
        return
    # Works for both stock c2f30.C2FHead (head.mlp) and c2f52.C2FHead (_path_logp)
    if hasattr(head, "mlp"):
        _wrap_bf16_module_out_fp32(head.mlp)
        # If c2f52 is active, _path_logp calls F.linear(g, lin0.weight[:, :ctx]) + mlp[1:]
        if hasattr(head, "_features_rest"):
            orig_path = head._path_logp

            def _bf16_path_logp(self_h, g, j, ulo, uhi):
                # Keep all geometry/mask/log_softmax in FP64; run the two linear projections & mlp[1:] in BF16
                P = len(j)
                feats, masks, digits, offs = [], [], [], []
                k = torch.arange(self_h.K, device=j.device)
                lin0 = self_h.mlp[0]
                dt = lin0.weight.dtype
                g_in = _rms70_context(g.to(dt), lin0)
                if g_in is None or hasattr(lin0, "lora_ad") or len(lin0._forward_hooks) > 0:
                    return orig_path(g, j, ulo, uhi)
                ctx_dim = g_in.shape[-1]
                for l in range(self_h.D):
                    parent = j // (self_h.K ** (self_h.D - l))
                    digits.append((j // (self_h.K ** (self_h.D - 1 - l))) % self_h.K)
                    feats.append(self_h._features_rest(ulo, uhi, parent, l, dt))
                    span = self_h.K ** (self_h.D - 1 - l)
                    start = (parent[:, None] * self_h.K + k[None]) * span
                    e0, e1 = self_h.edge(start), self_h.edge(start + span)
                    mm = torch.minimum(e1, uhi[:, None]) - torch.maximum(e0, ulo[:, None])
                    masks.append(mm > 0)
                    offs.append(torch.log(torch.where(mm > 0, mm, torch.ones_like(mm)) / (e1 - e0)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hg = F.linear(g_in, lin0.weight[:, :ctx_dim])
                    hf = F.linear(torch.cat(feats, 0), lin0.weight[:, ctx_dim:], lin0.bias)
                    x = (hf.view(self_h.D, P, -1) + hg[None]).view(self_h.D * P, -1)
                    logits = self_h.mlp[1:](x).float().view(self_h.D, P, self_h.K)
                mask = torch.stack(masks, 0)
                if self_h.overlap_offset:
                    logits = logits + torch.stack(offs, 0).to(logits.dtype)
                lsm = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
                d = torch.stack(digits, 0)
                lp = lsm.gather(-1, d[..., None])[..., 0].double().sum(0)
                return lp, mask.gather(-1, d[..., None])[..., 0].all(0)

            head._path_logp = MethodType(_bf16_path_logp, head)
    head._m2_bf16_c2f_wrapped = True


class _FastChooserLogp(nn.Module):
    """Parameter-sharing compiled replacement for chooser_logp (exact FP32+TF32 -> FP64 logits).

    Fuses remaining_counts + prev4/budget features + ch63 MLP + _class_adm + masked_log_softmax
    + gather + index_add + live65 cls65_model into a single Inductor graph without altering
    mdl._modules or state_dict.
    """

    def __init__(
        self,
        ch63: nn.Module,
        *,
        n_types: int,
        n_extra: int,
        mask_classes: bool,
        dt: torch.dtype,
        b_scalar_fn,
        b_fourier_fn,
    ):
        super().__init__()
        self.ch63 = ch63
        self.n_types = int(n_types)
        self.n_extra = int(n_extra)
        self.mask_classes = bool(mask_classes)
        self.dt = dt
        self.b_scalar_fn = b_scalar_fn
        self.b_fourier_fn = b_fourier_fn

    def forward(
        self,
        g: torch.Tensor,
        tok: torch.Tensor,
        s: torch.Tensor,
        slot: torch.Tensor,
        zs: torch.Tensor,
        cs: torch.Tensor,
        zpres: torch.Tensor,
        act: torch.Tensor,
        c63cls_M: torch.Tensor,
        rec: torch.Tensor,
        frame2: torch.Tensor,
        Mj: torch.Tensor,
        m_geo: torch.Tensor,
        A_geo: torch.Tensor,
        o_b: torch.Tensor,
        o_j: torch.Tensor,
        o_cnt: torch.Tensor,
        o_tgt: torch.Tensor,
        top_tbl: torch.Tensor,
    ):
        B, M, _ = g.shape
        dev = g.device
        n_slot = slot.sum(1)
        rem_mask = torch.arange(M, device=dev)[None] == (n_slot - 1)[:, None]
        fm = slot.bool() & ~rem_mask
        oh = torch.zeros(c63cls_M.shape + (self.n_types,), dtype=torch.float32, device=dev)
        oh.scatter_(-1, c63cls_M.long().clamp(0, self.n_types - 1)[..., None], fm[..., None].float())
        cnt_all = oh.flip(1).cumsum(1).flip(1)

        cnt = cnt_all[o_b, o_j]
        tm = (o_j - 1).clamp_min(0)
        first = (o_j == 0)[:, None]
        g_prev = torch.where(first, torch.zeros_like(g[o_b, tm]), g[o_b, tm])
        prev = torch.stack((zs, cs, zpres.to(zs), act.to(zs)), -1)[o_b, tm]
        prev = torch.where(first, torch.zeros_like(prev), prev)
        budget = Mj.double()[o_b, o_j] - m_geo.double()[o_b, o_j] - A_geo.double()[o_b, o_j]
        nrem = cnt.sum(-1)
        tok_dep = tok[o_b, n_slot[o_b] - 1]
        s_b = s[o_b]

        dt = self.dt
        feat = torch.cat(
            (
                g_prev.detach().to(dt),
                prev.detach().to(dt),
                rec[o_b, o_j].detach().to(dt),
                frame2[o_b, o_j].detach().to(dt)[:, None],
                self.b_scalar_fn(budget).detach().to(dt)[:, None],
                self.b_fourier_fn(budget).detach().to(dt),
                torch.log1p(cnt.to(dt)),
                (o_j.to(dt) / 10.0)[:, None],
                (nrem.to(dt) / 10.0)[:, None],
                tok_dep.detach().to(dt),
                s_b.detach().to(dt),
            ),
            dim=-1,
        )
        logits = self.ch63(feat)
        cls_adm = (top_tbl[None] <= o_cnt[:, None, :]).all(-1)
        if self.mask_classes:
            cls_adm = torch.zeros_like(cls_adm)
        adm = torch.cat((cnt > 0, cls_adm), dim=1)
        L = torch.where(adm, logits.double(), torch.full_like(logits, -math.inf, dtype=torch.float64))
        lsm = L - torch.logsumexp(L, -1, keepdim=True)
        lp = lsm.gather(1, o_tgt[:, None])[:, 0]
        row = torch.zeros(B, dtype=torch.float64, device=dev).index_add(0, o_b, lp)
        if self.n_extra > 0:
            pr = torch.exp(lsm.detach())[:, self.n_types :]
            cls65_model = torch.nan_to_num(pr, nan=0.0).sum(0)
        else:
            cls65_model = torch.zeros(0, dtype=torch.float64, device=dev)
        return lp, row, cls65_model


def install_clean_k_graphs(
    mdl,
    *,
    enable_c2f52: bool = True,
    clean_grid: bool = True,
    fast_terms61: bool = True,
    compile_terms61: bool = False,
    cache_live65_chooser: bool = True,
    compile_chooser: bool = False,
    bf16_encoder: bool = False,
    bf16_heads: bool = False,
):
    """Install Tier-1 graph-break cleanup + optional Tier-2 selective BF16 on K BEFORE torch.compile."""
    # 1. Pre-prime absent() cache BEFORE torch.compile so call 0 never triggers a graph break!
    if hasattr(mdl, "absent"):
        with torch.no_grad():
            mdl.absent()

    # 2. Context-once C2F projection (RMSInLinear-aware c2f52)
    if enable_c2f52:
        _install_rms_aware_c2f52(mdl)

    # 3. Clean _grid91: avoid ~12 host-sync graph breaks when batch has no tiny/narrow C2F windows
    if clean_grid and "_grid91" in mdl.__dict__ and not getattr(mdl, "_m2_clean_grid_installed", False):
        orig_grid91 = mdl.__dict__["_grid91"]
        mdl.__dict__["_m2_fast_grid_ok"] = False

        def fast_grid91(head, g, x, lo, hi, left, right, width):
            if mdl.__dict__["_m2_fast_grid_ok"]:
                if x.numel() > 1 and x.is_cuda and g.is_cuda and mdl.__dict__.get("_m2_in_terms61", False):
                    t61_c2f = mdl.__dict__.get("_m2_terms61_c2f")
                    if t61_c2f is not None:
                        fn = t61_c2f.get(id(head))
                        if fn is not None:
                            lo_d = lo.to(x.device) if torch.is_tensor(lo) and lo.device != x.device else lo
                            hi_d = hi.to(x.device) if torch.is_tensor(hi) and hi.device != x.device else hi
                            return fn(g, x, lo_d, hi_d)
                return head.log_prob_xi(g, x, lo, hi)
            return orig_grid91(head, g, x, lo, hi, left, right, width)

        mdl.__dict__["_grid91"] = fast_grid91
        mdl.__dict__["_orig_grid91_m2"] = orig_grid91
        mdl.__dict__["_m2_clean_grid_installed"] = True

        # Wrap mdl.nll (or _nll51c dispatch) to set _m2_fast_grid_ok once per batch right before _nll51c
        orig_nll = mdl.nll

        def nll_with_grid_flag(self_m, enc, geo, aux=0.0, diag=False):
            # Only use fast path during training/compiled calls (never alter validation _val59)
            if not self_m.__dict__.get("_val59", False):
                self_m.__dict__["_m2_fast_grid_ok"] = not _batch_has_special_c2f(self_m, geo)
            else:
                self_m.__dict__["_m2_fast_grid_ok"] = False
            try:
                return orig_nll(enc, geo, aux=aux, diag=diag)
            finally:
                self_m.__dict__["_m2_fast_grid_ok"] = False

        mdl.nll = MethodType(nll_with_grid_flag, mdl)

    # 4. Async assert in _xcls_tf + optional compiled _terms61 sub-kernels (-15 ms/step, exact!)
    if fast_terms61 and hasattr(mdl, "_xcls_tf") and not getattr(mdl, "_m2_fast_terms61_installed", False):
        def fast_xcls_tf(self_m, c, key, k_):
            if not self_m.xscls_on:
                return {}
            if key not in c:
                raise KeyError(f"Test 62 xcls62: geometry lacks {key} (build it with SC_XSCLS62=1)")
            cl = c[key][k_]
            if cl.is_cuda:
                torch._assert_async((cl >= 0).all(), f"Test 62 xcls62: composite term without a class ({key})")
            else:
                assert bool((cl >= 0).all()), ("Test 62 xcls62: composite term without a class", key)
            return dict(cls=cl)

        mdl._xcls_tf = MethodType(fast_xcls_tf, mdl)

        if compile_terms61 and hasattr(mdl, "_terms61") and hasattr(mdl, "_split_logf") and mdl.role59[0].weight.is_cuda:
            orig_terms61 = mdl._terms61
            orig_split = mdl._split_logf
            orig_hx = mdl._hX
            c_split = torch.compile(orig_split, dynamic=True)
            c_hx = torch.compile(orig_hx, dynamic=True)

            # Separate compiled _grole core that returns (g + tanh(off), rms) so _h70 health signal
            # appends outside the compiled graph with zero graph breaks.
            role59_mod = mdl.role59
            dt_val = mdl.dt
            use_tanh = bool(getattr(mdl, "t70_tanh", False))

            if use_tanh:
                def _grole_core(g_in, role_in):
                    off = role59_mod(torch.cat((g_in, role_in.to(dt_val)), -1))
                    rms = off.detach().float().pow(2).mean(-1).sqrt()
                    return g_in + torch.tanh(off), rms

                c_grole_core = torch.compile(_grole_core, dynamic=True)

                def fast_grole(self_m, g_in, role_in):
                    out_g, rms = c_grole_core(g_in, role_in)
                    h = self_m.__dict__.get("_h70")
                    if h is not None:
                        h.append(rms)
                    return out_g
            else:
                def _grole_plain(g_in, role_in):
                    return g_in + role59_mod(torch.cat((g_in, role_in.to(dt_val)), -1))

                c_grole_plain = torch.compile(_grole_plain, dynamic=True)

                def fast_grole(self_m, g_in, role_in):
                    return c_grole_plain(g_in, role_in)

            # Dedicated compiled C2F scorers used ONLY inside _terms61 (never touching _nll51c!)
            t61_c2f: dict[int, object] = {}
            if os.environ.get("M2_FAST_K_TERMS61_C2F", "1") == "1":
                if hasattr(mdl, "xi_head"):
                    t61_c2f[id(mdl.xi_head)] = torch.compile(mdl.xi_head.log_prob_xi, dynamic=True)
                if hasattr(mdl, "xs_head"):
                    t61_c2f[id(mdl.xs_head)] = torch.compile(mdl.xs_head.log_prob_xi, dynamic=True)
            mdl.__dict__["_m2_terms61_c2f"] = t61_c2f
            bound_grole = MethodType(fast_grole, mdl)
            _missing = object()

            def compiled_terms61(self_m, enc, geo, out, c):
                if self_m.__dict__.get("_val59", False):
                    return orig_terms61(enc, geo, out, c)
                d = self_m.__dict__
                prev = {k: d.get(k, _missing) for k in ("_split_logf", "_grole", "_hX")}
                d["_m2_in_terms61"] = True
                d["_split_logf"] = c_split
                d["_grole"] = bound_grole
                d["_hX"] = c_hx
                try:
                    return orig_terms61(enc, geo, out, c)
                finally:
                    d["_m2_in_terms61"] = False
                    for k, v in prev.items():
                        if v is _missing:
                            d.pop(k, None)
                        else:
                            d[k] = v

            mdl._terms61 = MethodType(compiled_terms61, mdl)

        mdl.__dict__["_m2_fast_terms61_installed"] = True

    # 5. Cache cls65_model in chooser_logp (and optionally compile into 1 fused Inductor graph)
    if cache_live65_chooser and hasattr(mdl, "chooser_logp") and not getattr(mdl, "_m2_chooser_cache_installed", False):
        import chooser63 as CH

        chooser_exec = None
        bl62_mod = None
        init_mask_cls = bool(getattr(mdl, "mask_classes", False))
        if compile_chooser and hasattr(mdl, "ch63") and mdl.ch63.species.weight.is_cuda:
            import bld62 as BL62
            import en50

            bl62_mod = BL62
            chooser_mod = _FastChooserLogp(
                mdl.ch63,
                n_types=mdl.ch63.n_types,
                n_extra=getattr(mdl.ch63, "n_extra", 0),
                mask_classes=init_mask_cls,
                dt=mdl.dt,
                b_scalar_fn=en50.b_scalar,
                b_fourier_fn=en50.b_fourier,
            )
            chooser_exec = torch.compile(chooser_mod, dynamic=True)
            mdl.__dict__["_m2_fast_chooser_exec"] = chooser_exec

        def fast_chooser_logp(self_m, out, geo, o):
            B = out["lp_split"].shape[0]
            dev = out["lp_split"].device
            if o["o_n"] == 0:
                return torch.zeros(0, dtype=torch.float64, device=dev), torch.zeros(B, dtype=torch.float64, device=dev)
            assert int(o["ncat"]) == self_m.ch63.n_types
            if (
                chooser_exec is not None
                and not self_m.__dict__.get("_val59", False)
                and bool(getattr(self_m, "mask_classes", False)) == init_mask_cls
            ):
                c = out["c63"]
                M = c["g"].shape[1]
                lp, row, cls65_model = chooser_exec(
                    c["g"],
                    c["tokens"],
                    c["s"],
                    c["slot"],
                    c["zs"],
                    c["cs"],
                    c["zpres"],
                    c["act"],
                    geo["c63cls"][:, :M],
                    geo["rec"],
                    geo["frame"][:, :, 2],
                    geo["Mj"],
                    geo["m"],
                    geo["A"],
                    o["o_b"],
                    o["o_j"],
                    o["o_cnt"],
                    o["o_tgt"],
                    bl62_mod._t("top", dev),
                )
                if getattr(self_m.ch63, "n_extra", 0) > 0:
                    out["cls65_model"] = cls65_model
                return lp, row
            logits, cnt = CH.tf_logits(self_m, out, geo, o["o_b"], o["o_j"])
            adm = torch.cat((cnt > 0, self_m._class_adm(o["o_cnt"])), 1)
            lsm = CH.masked_log_softmax(logits, adm)
            lp = lsm.gather(1, o["o_tgt"][:, None])[:, 0]
            row = torch.zeros(B, dtype=torch.float64, device=dev).index_add(0, o["o_b"], lp)
            # Reuse lsm for live65.py:56 (`out.get('cls65_model')`) — zero duplicate MLP pass!
            if getattr(self_m.ch63, "n_extra", 0) > 0:
                with torch.no_grad():
                    pr = torch.exp(lsm.detach())[:, self_m.ch63.n_types:]
                    out["cls65_model"] = torch.nan_to_num(pr, nan=0.0).sum(0)
            return lp, row

        mdl.chooser_logp = MethodType(fast_chooser_logp, mdl)
        mdl.__dict__["_m2_chooser_cache_installed"] = True

    # 6. Tier-2 selective BF16 on K encoder and head MLPs (leaving charts/densities/losses in FP32/FP64)
    if bf16_encoder and hasattr(mdl, "encoder"):
        _wrap_bf16_module_out_fp32(mdl.encoder)

    if bf16_heads:
        for attr in (
            "head_z",
            "head_c",
            "phi_head",
            "pair_in",
            "pair_net",
            "y_head",
            "psi_head",
            "role59",
            "xin59",
            "xcls62",
            "ch63",
        ):
            sub = getattr(mdl, attr, None)
            if sub is not None and isinstance(sub, nn.Module):
                _wrap_bf16_module_out_fp32(sub)
        for c2f_attr in ("xi_head", "q_head", "xs_head"):
            head = getattr(mdl, c2f_attr, None)
            if head is not None:
                _wrap_c2f_mlp_bf16(head)

    return mdl
