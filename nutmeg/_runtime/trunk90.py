"""Test 90 (18 Nov 2026): CausalTrunk90, a non-recurrent replacement for K's GRU trunk with the nn.GRU call protocol.

K computes one state g_j per split j from the split's input vector x_j (the GRU input of G2: slot token + role, step
embedding, the per-event vector s, the previous split's chart values, frame, reference, recoil, budget and lepton-W columns;
461 columns in G2) and returns it to ~20 heads. In G2, g_j = GRU(x_1 .. x_j). Here g_j = a pre-norm causal transformer over
[prefix tokens | x_1 .. x_j]:
  prefix   P tokens that every slot attends to: tok(s) = s_proj(s) (s = columns [2W, 3W) of x, the per-event vector, the same
           at every position) and one token per context-memory row (the frozen V12 memory of the initial particles in G2 /
           G3; K88's genuine memory tokens slot in here), mem_proj(memory_k) + a type embedding; invalid memory rows masked.
           Prefix tokens attend to the prefix only, so they are computed once per event (KV cache in sampling).
  slots    h_j = in_proj(x_j) + a slot-type embedding; position comes from x_j's own step embedding (learned, as in G2).
  blocks   L x [RMSNorm -> causal multi-head attention with QK-RMSNorm -> residual; RMSNorm -> GELU MLP -> residual];
           attention and MLP output projections start at zero (every block starts as the identity).
  output   g_j = RMSNorm(h_j) * gain (gain starts at 0.35 = the trained RMS of G2's g), so every head reads a normalised
           residual stream of fixed initial scale.
No recurrent state: g_j depends on x_<=j through L attention layers, not through a j-step state recursion, so the
sensitivity of g_j to the shared weights does not compound with j.

Call protocol (the sites in pret50 / pret59 / pret63c call self.gru(...) exactly so):
  teacher forcing  forward(x [B, T, D_in], None, mem, mem_mask) -> (g [B, T, d], None)
  sampling         forward(x [B, 1, D_in], cache or None, mem, mem_mask) -> (g [B, 1, d], cache); the first call (cache None)
                   computes the prefix's keys / values, every call appends one slot.
The sampler steps every row at every split (finished rows included), exactly as it stepped the GRU, so the cache grows by one
slot per call for all rows. Teacher forcing and the cached path compute the same function (float rounding apart; checked in
check90.py)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VERSION = 'k90-v1'


class RMSNorm(nn.Module):
    def __init__(self, d, gain=1.0, eps=1e-6, learn=True):
        super().__init__()
        self.eps = float(eps)
        if learn:
            self.weight = nn.Parameter(torch.full((d,), float(gain)))
        else:
            self.register_buffer('weight', torch.full((d,), float(gain)))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block90(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = int(heads), d // int(heads)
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
            self.f2.weight.zero_(); self.f2.bias.zero_()

    def qkv_heads(self, h):
        B, T, d = h.shape
        q, k, v = self.qkv(self.n1(h)).view(B, T, 3, self.h, self.dh).unbind(2)
        return self.qn(q).transpose(1, 2), self.kn(k).transpose(1, 2), v.transpose(1, 2)      # [B, H, T, dh]

    def finish(self, h, a):
        B, H, T, dh = a.shape
        h = h + self.o(a.transpose(1, 2).reshape(B, T, H * dh))
        return h + self.f2(F.gelu(self.f1(self.n2(h))))

    def forward(self, h, allow, kv=None):
        """h [B, T, d]; allow [B, 1, T or 1, K] bool (True = attend); kv: (k_prev, v_prev) [B, H, K - T, dh] to prepend.
        Returns (h, (k, v)) with k, v the full key / value tensors used."""
        q, k, v = self.qkv_heads(h)
        if kv is not None:
            k = torch.cat((kv[0], k), 2); v = torch.cat((kv[1], v), 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        return self.finish(h, a), (k, v)


class CausalTrunk90(nn.Module):
    """Drop-in for nn.GRU(input_size, hidden_size, batch_first=True) in K (see the module docstring)."""

    def __init__(self, input_size, hidden_size, *, s_cols, s_width, mem_width=128, n_mem=3, layers=4, heads=8, ff_mult=4,
                 out_gain=0.35, learn_gain=True):
        super().__init__()
        d = int(hidden_size)
        self.input_size, self.hidden_size, self.num_layers = int(input_size), d, int(layers)
        self.batch_first, self.bidirectional = True, False
        self.s_cols = (int(s_cols[0]), int(s_cols[1]))
        assert self.s_cols[1] - self.s_cols[0] == int(s_width) and self.s_cols[1] <= self.input_size
        self.n_mem = int(n_mem)
        self.in_proj = nn.Linear(self.input_size, d)
        self.s_proj = nn.Linear(int(s_width), d)
        self.mem_proj = nn.Linear(int(mem_width), d)
        self.type_emb = nn.Embedding(2 + self.n_mem, d)          # 0 slot, 1 s-token, 2.. memory rows
        with torch.no_grad():
            self.type_emb.weight.mul_(0.02)
        self.blocks = nn.ModuleList(Block90(d, heads, int(ff_mult) * d) for _ in range(self.num_layers))
        self.out_norm = RMSNorm(d, gain=out_gain, learn=bool(learn_gain))
        self.cfg = dict(version=VERSION, input_size=self.input_size, hidden=d, layers=self.num_layers, heads=int(heads),
                        ff_mult=int(ff_mult), s_cols=list(self.s_cols), mem_width=int(mem_width), n_mem=self.n_mem,
                        out_gain=float(out_gain), learn_gain=bool(learn_gain))

    # ------------------------------------------------------------------------------------------------ prefix
    def prefix(self, x0, mem, mem_mask):
        """x0 [B, D_in] (any slot's input: s is the same at every position), mem [B, K, W] or None -> tokens [B, P, d],
        key mask [B, P] bool."""
        B = x0.shape[0]
        dev = x0.device
        s = x0[:, self.s_cols[0]:self.s_cols[1]]
        toks = [self.s_proj(s)[:, None] + self.type_emb.weight[1]]
        ok = [torch.ones(B, 1, dtype=torch.bool, device=dev)]
        if mem is not None:
            K = mem.shape[1]
            assert K <= self.n_mem, (K, self.n_mem)
            toks.append(self.mem_proj(mem.to(x0.dtype)) + self.type_emb.weight[2:2 + K][None])
            ok.append(torch.ones(B, K, dtype=torch.bool, device=dev) if mem_mask is None else mem_mask.bool())
        return torch.cat(toks, 1), torch.cat(ok, 1)

    def slots(self, x):
        return self.in_proj(x) + self.type_emb.weight[0]

    # ------------------------------------------------------------------------------------------------ forward
    # Excluded from torch.compile (the trainer compiles the T51 likelihood with dynamic=True, graph breaks allowed): inductor
    # 2.13 failed on the trunk's backward with dynamic (prefix + slot) lengths (CantSplit, GPU smoke 18 Nov). Eager SDPA / GEMMs.
    @torch.compiler.disable
    def forward(self, x, hx=None, mem=None, mem_mask=None):
        assert x.dim() == 3, 'batch_first [B, T, D_in]'
        B, T, _ = x.shape
        if hx is None:
            pre, pok = self.prefix(x[:, 0], mem, mem_mask)
            P = pre.shape[1]
            h = torch.cat((pre, self.slots(x)), 1)
            L = P + T
            i = torch.arange(L, device=x.device)
            causal = (i[None, :] <= i[:, None]) & ((i[:, None] >= P) | (i[None, :] < P))   # slots: prefix + earlier slots
            keyok = torch.cat((pok, torch.ones(B, T, dtype=torch.bool, device=x.device)), 1)
            allow = (causal[None] & keyok[:, None, :])[:, None]                             # [B, 1, L, L]
            cache = [] if T == 1 else None
            for blk in self.blocks:
                h, kv = blk(h, allow)
                if cache is not None:
                    cache.append(kv)
            g = self.out_norm(h[:, P:])
            return g, (None if cache is None else dict(kv=cache, keyok=keyok, P=P, n=T))
        assert T == 1, 'cached steps take one slot'
        keyok = torch.cat((hx['keyok'], torch.ones(B, 1, dtype=torch.bool, device=x.device)), 1)
        allow = keyok[:, None, None, :]
        h = self.slots(x)
        new = []
        for blk, kv in zip(self.blocks, hx['kv']):
            h, kv2 = blk(h, allow, kv=kv)
            new.append(kv2)
        return self.out_norm(h), dict(kv=new, keyok=keyok, P=hx['P'], n=hx['n'] + 1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
