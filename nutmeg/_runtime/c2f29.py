"""Test 29 COPY of the test26 coarse-to-fine head (C2FHead, verbatim from test26_coarse_to_fine_head/c2f_stage_a.py,
whose CPU checks passed: results/check26.json normalisation_pass_1e-6, FD gradients) plus test26's exact chart maps
eps_to_z / z_to_eps / xi_window (test25 copies). Used for every mass coordinate in test 29: the recoil-mass excess
xi = M_{j+1} - A_{j+1} (grid [-40, 10] GeV) and pair / composite excesses Q = m - threshold (grid [0, 10] GeV)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from nutmeg._runtime._brc import full_event_cm_brc as brc
from nutmeg._runtime._brc.full_event_cm_invariants_first import _mlp

def suffix_masses(fixed, lower, variable, reference, slot_mask):
    slot_mask = slot_mask.bool()
    variable = variable.bool() & slot_mask
    m_min, m_anchor = brc.anchor_masses(fixed.double(), lower.double(), variable, reference.double(), slot_mask)
    return brc.suffix_mass(m_min, slot_mask), brc.suffix_mass(m_anchor, slot_mask)


def eps_to_z(eps, w, lo, A):
    """Exact chart map (float64): z of the recoil mass A + eps in window w, its Jacobian dz/deps and validity."""
    M = A + eps
    above = M.square() - lo.square()
    up = w['span'] - above
    z, ok = brc.above_up_to_coord(above, up, w, torch.ones_like(up, dtype=torch.bool))
    x = above - w['S']
    main = (x >= 0) | ~w['tail']
    safe = lambda v: torch.where(v > 0, v, torch.ones_like(v))
    g_main = 2 * M / safe(x + w['d']) + 2 * M / safe(up)
    kap = w['S'] * (1 / safe(w['d']) + 1 / safe(w['Wm']))
    g_tail = kap * 2 * M / safe(above)
    dz = torch.where(main, g_main, g_tail)
    ok = ok & torch.isfinite(z) & torch.isfinite(dz) & (dz > 0)
    return z, dz, ok


def z_to_eps(z, w, A):
    above, _ = brc.coord_to_above_up(z.double(), w)
    return (w['lo2'] + above.clamp_min(0)).sqrt() - A


def xi_window(kappa, lo, A):
    """Physical window of xi = M - A for M in [lo, lo + kappa] (float64) and the chart window dict."""
    w = brc.mass_window(kappa.double().clamp_min(0), lo.double(), A.double())
    return lo.double() - A.double(), lo.double() + kappa.double().clamp_min(0) - A.double(), w


# --------------------------------------------------------------------------------------------------- the grid / head
class C2FHead(nn.Module):
    """Hierarchical categorical density on a fixed asinh grid in xi (see module docstring)."""

    def __init__(self, ctx, *, K=32, D=3, s=1e-3, xi_min=-40.0, xi_max=10.0, hidden=512, level_dim=16, n_freq=None):
        super().__init__()
        self.K, self.D, self.s = int(K), int(D), float(s)
        self.u0, self.u1 = math.asinh(xi_min / s), math.asinh(xi_max / s)
        self.N = self.K ** self.D
        self.du = (self.u1 - self.u0) / self.N
        nf = int(n_freq) if n_freq is not None else int(round(math.log2(self.K))) * (self.D - 1) + 1
        self.register_buffer('freqs', math.pi * 2.0 ** torch.arange(nf, dtype=torch.float64), persistent=False)
        self.level = nn.Embedding(self.D, level_dim)
        self.n_in = ctx + 2 + 1 + 2 * nf + 1 + level_dim
        self.mlp = _mlp(self.n_in, hidden, self.K)
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.zero_()

    # ---- geometry (float64, integer leaf indices)
    def edge(self, m):
        m = m.double()
        return torch.where(m >= self.N, torch.full_like(m, self.u1), self.u0 + m * self.du)

    def leaf_of(self, u):
        """Leaf index of u (float64) with exact edge comparison; valid = u inside the grid."""
        j = torch.floor((u - self.u0) / self.du).clamp(0, self.N - 1).long()
        j = torch.where(u < self.edge(j), j - 1, j).clamp(0, self.N - 1)
        j = torch.where(u >= self.edge(j + 1), j + 1, j).clamp(0, self.N - 1)
        valid = (u >= self.u0) & (u <= self.u1) & torch.isfinite(u)
        return j, valid

    def u_window(self, xlo, xhi):
        ulo = torch.asinh(xlo / self.s).clamp(self.u0, self.u1)
        uhi = torch.asinh(xhi / self.s).clamp(self.u0, self.u1)
        return ulo, uhi

    def _features(self, g, ulo, uhi, parent, level):
        """g [P, C]; ulo/uhi [P] float64; parent [P] long (index at `level`); level int -> [P, n_in] float32."""
        span = self.K ** (self.D - level)                     # leaves per parent bin at this level
        a = self.edge(parent * span); b = self.edge((parent + 1) * span)
        half = 0.5 * (self.u1 - self.u0); mid = 0.5 * (self.u1 + self.u0)
        v = ((0.5 * (a + b) - mid) / half)
        ang = v[:, None] * self.freqs
        lw = torch.log((b - a) / (self.u1 - self.u0)) / math.log(self.N)
        win = torch.stack(((ulo - mid) / half, (uhi - mid) / half), -1)
        lev = self.level(torch.full_like(parent, level))
        dt = self.mlp[0].weight.dtype
        x = torch.cat((g.to(dt), win.to(dt), v[:, None].to(dt), torch.sin(ang).to(dt), torch.cos(ang).to(dt),
                       lw[:, None].to(dt), lev.to(dt)), -1)
        return x

    def _child_mask(self, parent, level, ulo, uhi):
        span = self.K ** (self.D - 1 - level)                 # leaves per child bin
        k = torch.arange(self.K, device=parent.device)
        start = (parent[:, None] * self.K + k[None]) * span
        return (self.edge(start) < uhi[:, None]) & (self.edge(start + span) > ulo[:, None])

    def log_prob_u(self, g, u, ulo, uhi):
        """log p(u) [P] (float64) for data u in the window; valid [P] (inside the grid with a positive leaf overlap)."""
        P = len(u)
        j, valid = self.leaf_of(u)
        feats, masks, digits = [], [], []
        for l in range(self.D):
            parent = j // (self.K ** (self.D - l))
            digits.append((j // (self.K ** (self.D - 1 - l))) % self.K)
            feats.append(self._features(g, ulo, uhi, parent, l))
            masks.append(self._child_mask(parent, l, ulo, uhi))
        logits = self.mlp(torch.cat(feats, 0)).view(self.D, P, self.K)
        mask = torch.stack(masks, 0)
        lsm = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)        # masked children: probability exactly 0
        d = torch.stack(digits, 0)
        lp = lsm.gather(-1, d[..., None])[..., 0].double().sum(0)
        ov = torch.minimum(self.edge(j + 1), uhi) - torch.maximum(self.edge(j), ulo)
        valid = valid & (ov > 0) & mask.gather(-1, d[..., None])[..., 0].all(0)
        lp = lp - torch.log(torch.where(ov > 0, ov, torch.ones_like(ov)))
        return torch.where(valid, lp, torch.full_like(lp, float('-inf'))), valid

    def log_prob_xi(self, g, xi, xlo, xhi):
        ulo, uhi = self.u_window(xlo, xhi)
        u = torch.asinh(xi / self.s)
        lp, valid = self.log_prob_u(g, u, ulo, uhi)
        return lp - torch.log(torch.hypot(torch.full_like(xi, self.s), xi)), valid

    @torch.no_grad()
    def leaf_probs(self, g, xlo, xhi):
        """Full leaf distribution [P, K^D] (float64) by enumeration -- for checks only (small P)."""
        ulo, uhi = self.u_window(xlo, xhi)
        P = len(xlo)
        lp = torch.zeros(P, 1, dtype=torch.float64, device=g.device)
        for l in range(self.D):
            n = self.K ** l
            parent = torch.arange(n, device=g.device)[None].expand(P, n).reshape(-1)
            gg = g[:, None].expand(P, n, g.shape[-1]).reshape(P * n, -1)
            lo_, hi_ = ulo[:, None].expand(P, n).reshape(-1), uhi[:, None].expand(P, n).reshape(-1)
            logits = self.mlp(self._features(gg, lo_, hi_, parent, l))
            mask = self._child_mask(parent, l, lo_, hi_)
            ls = torch.log_softmax(logits.masked_fill(~mask, float('-inf')), -1).double().view(P, n, self.K)
            # parents without overlap: whole row -inf -> nan; they carry zero mass already
            ls = torch.nan_to_num(ls, nan=float('-inf'))
            lp = (lp[..., None] + ls).reshape(P, n * self.K)
        return torch.exp(lp)

    @torch.no_grad()
    def sample_xi(self, g, xlo, xhi, generator=None):
        """D categorical draws, then uniform in u on the leaf's overlap with the window. Returns xi (float64), u, leaf,
        ok (False = fail-closed: window outside the grid or a degenerate draw; never clamped)."""
        ulo, uhi = self.u_window(xlo, xhi)
        P = len(xlo)
        parent = torch.zeros(P, dtype=torch.long, device=g.device)
        ok = uhi > ulo
        for l in range(self.D):
            logits = self.mlp(self._features(g, ulo, uhi, parent, l))
            mask = self._child_mask(parent, l, ulo, uhi)
            mask = torch.where(ok[:, None], mask, torch.ones_like(mask))     # keep multinomial defined on bad rows
            pr = torch.softmax(logits.double().masked_fill(~mask, float('-inf')), -1)
            d = torch.multinomial(pr.float(), 1, generator=generator)[:, 0]
            ok = ok & mask.gather(-1, d[:, None])[:, 0]
            parent = parent * self.K + d
        a = torch.maximum(self.edge(parent), ulo); b = torch.minimum(self.edge(parent + 1), uhi)
        U = torch.rand(P, dtype=torch.float64, device=g.device, generator=generator)
        u = a + U * (b - a)
        ok = ok & (b > a) & (u > ulo) & (u < uhi)
        return self.s * torch.sinh(u), u, parent, ok


