"""SPEED52: c2f30.C2FHead with the context half of the first layer computed once per entry instead of once per level.

C2FHead._path_logp evaluates its MLP on [g, level features] for each of the D = 3 levels of every entry: the first Linear
multiplies the same context g (ctx = 256-512 columns, of n_in = ctx + 44) three times. Here
    W [g; f_l] + b = (W_g g) + (W_f f_l + b)
with W_g g computed once per entry and broadcast over the levels: the same function, ~25 % fewer MLP FLOPs in the q heads
(ctx 512, hidden 768 at width 2) in the forward and the backward, and the [D * P, n_in] input concat is never formed. The
only numerical difference is float32 summation order inside the first layer (TF32 input rounding is per element, so
identical); everything else (features, masks, offsets, log-softmax, gather, float64 sum) is c2f30's code.

Class name kept as 'C2FHead' (compilefix finds heads by name); parameters / buffers / state_dict unchanged. Install on a built
model with to_fast(model): every c2f30.C2FHead instance's class becomes this subclass (in place, no copy). sample_xi /
leaf_probs / _child_logits (the sampler) are inherited unchanged."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import c2f30


class C2FHead(c2f30.C2FHead):
    def _features_rest(self, ulo, uhi, parent, level, dt):
        """c2f30._features without the context g (the same parts, same order, same dtype casts)."""
        span = self.K ** (self.D - level)
        a = self.edge(parent * span); b = self.edge((parent + 1) * span)
        half = 0.5 * (self.u1 - self.u0); mid = 0.5 * (self.u1 + self.u0)
        v = ((0.5 * (a + b) - mid) / half)
        ang = v[:, None] * self.freqs
        lw = torch.log((b - a) / (self.u1 - self.u0)) / math.log(self.N)
        win = torch.stack(((ulo - mid) / half, (uhi - mid) / half), -1)
        lev = self.level(torch.full_like(parent, level))
        parts = [win.to(dt), v[:, None].to(dt), torch.sin(ang).to(dt), torch.cos(ang).to(dt), lw[:, None].to(dt), lev.to(dt)]
        if self.edge_features:
            wc = (b - a) / self.K
            rel = torch.stack((((ulo - a) / wc).clamp(-1, self.K + 1), ((uhi - a) / wc).clamp(-1, self.K + 1)), -1) / self.K
            parts.append(rel.to(dt))
        return torch.cat(parts, -1)

    def _path_logp(self, g, j, ulo, uhi):
        """c2f30._path_logp with the first layer split into its context and level parts (module docstring)."""
        P = len(j)
        feats, masks, digits, offs = [], [], [], []
        k = torch.arange(self.K, device=j.device)
        lin0 = self.mlp[0]
        dt = lin0.weight.dtype
        ctx = g.shape[-1]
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
        hg = F.linear(g.to(dt), lin0.weight[:, :ctx])                                   # [P, hidden], once per entry
        hf = F.linear(torch.cat(feats, 0), lin0.weight[:, ctx:], lin0.bias)            # [D * P, hidden]
        x = (hf.view(self.D, P, -1) + hg[None]).view(self.D * P, -1)
        logits = self.mlp[1:](x).view(self.D, P, self.K)
        mask = torch.stack(masks, 0)
        if self.overlap_offset:
            logits = logits + torch.stack(offs, 0).to(logits.dtype)
        lsm = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
        d = torch.stack(digits, 0)
        lp = lsm.gather(-1, d[..., None])[..., 0].double().sum(0)
        return lp, mask.gather(-1, d[..., None])[..., 0].all(0)


def to_fast(model):
    """Switch every c2f30.C2FHead in model to this subclass (in place). Returns the number of heads switched."""
    n = 0
    for mod in model.modules():
        if type(mod) is c2f30.C2FHead:
            mod.__class__ = C2FHead
            n += 1
    return n
