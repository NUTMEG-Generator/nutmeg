"""Test 33' (2026-10-29): pret31 (the M0f model: PRE-T partners + nn2X cluster partners + spline-flow azimuth) + per-particle
beam invariants (inv33), with no tail switch.

Two additions, both prefix-only, both the same function for every particle (no species rule, no slot selection, no line or
step locations; species enter only through the existing learned tokens):
 1. GRU inputs (zero-initialised columns, the N_EXTRA warm-start pattern): at step j, particle j-1's own features
    [W_{j-1}, Q2_{j-1}, NPE_{j-1}] (zeros at j = 0) and the cumulative prefix invariants [Wc_j, Q2c_j].
 2. Head inputs at EVERY split (RO32 readout C: a GRU-only input fades ~0.03 GeV per emission): an attention pool over all
    earlier particles l < j, query = GRU state, keys = (token_l, features_l), values = features_l (4 heads x 16), plus the
    cumulative features, added to the GRU state through a zero-initialised projection:  g_j <- g_j + O([pool_j, Fc_j]).
    Every head that reads g (plain xi / z / c / azimuth, ptr0, partner and cluster heads, tail heads) sees it.
Exact likelihood unchanged (features are functions of the realised prefix). With O = 0 and the new GRU columns = 0 the
model is pret31 bitwise (check33 I1).
Implementation: nll and sample are pret31's own methods with exactly one line patched each (patch33):
  nll:    g, _ = self.gru(x)                      -> g, _ = self._inv_gru_seq(x, geo, tokens)
  sample: h_, hidden = self.gru(x[:, None], hidden) -> h_, hidden = self._inv_gru_step(x, hidden, p, j, mask, n, W, kmag, tokens, chart)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

import pret31 as P31
import inv33
from patch33 import patched

N_INV = inv33.D_PART + inv33.D_CUM
NH, DH = 4, 16


class PRET(P31.PRET):
    def __init__(self, context_width, capacity, n_modes, *, inv=True, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        self.inv = True
        gru, width = self.gru.hidden_size, self.step.embedding_dim
        n_in = self.gru.input_size
        self.gru = nn.GRU(n_in + N_INV, gru, batch_first=True)
        with torch.no_grad():
            self.gru.weight_ih_l0[:, n_in:].zero_()
        self.inv_q = nn.Linear(gru, NH * DH)
        self.inv_k = nn.Linear(width + inv33.D_PART, NH * DH)
        self.inv_v = nn.Linear(inv33.D_PART, NH * DH)
        self.inv_o = nn.Linear(NH * DH + inv33.D_CUM, gru)
        with torch.no_grad():
            self.inv_o.weight.zero_(); self.inv_o.bias.zero_()
        self._inv_dbg = None

    # ------------------------------------------------------------------------------------------- shared pieces
    def _inv_attend(self, g, tok_l, F_l, valid):
        """g [N, H]; tok_l [N, L, W]; F_l [N, L, D]; valid [N, L] -> [N, NH*DH] (zeros when nothing is valid)."""
        N, L = valid.shape
        q = self.inv_q(g).view(N, NH, DH)
        k = self.inv_k(torch.cat((tok_l, F_l.to(self.dt)), -1)).view(N, L, NH, DH)
        v = self.inv_v(F_l.to(self.dt)).view(N, L, NH, DH)
        a = torch.einsum('nhd,nlhd->nhl', q, k) / math.sqrt(DH)
        a = a.masked_fill(~valid[:, None, :], -1e9)
        w = torch.softmax(a, -1) * valid.any(-1)[:, None, None].to(a)
        return torch.einsum('nhl,nlhd->nhd', w, v).reshape(N, NH * DH)

    def _inv_head(self, g, pooled, Fc):
        return g + self.inv_o(torch.cat((pooled, Fc.to(self.dt)), -1))

    # ------------------------------------------------------------------------------------------- teacher forcing
    def _inv_gru_seq(self, x, geo, tokens):
        Fp, Fc, im = geo['inv_part'], geo['inv_cum'], geo['inv_mask']
        B, M, _ = Fp.shape
        Fprev = torch.cat((torch.zeros_like(Fp[:, :1]), Fp[:, :-1]), 1)
        g, hN = self.gru(torch.cat((x, Fprev.to(self.dt), Fc.to(self.dt)), -1))
        jj = torch.arange(M, device=g.device)
        valid = (jj[None, None, :] < jj[None, :, None]) & im[:, None, :]           # [B, j, l]
        tok = tokens.masked_fill(~im[..., None], 0)
        pooled = self._inv_attend(g.reshape(B * M, -1), tok[:, None].expand(B, M, M, -1).reshape(B * M, M, -1),
                                  Fp[:, None].expand(B, M, M, -1).reshape(B * M, M, -1), valid.reshape(B * M, M)).view(B, M, -1)
        if self._inv_dbg is not None:
            self._inv_dbg['tf'] = (Fprev.detach().clone(), Fc.detach().clone())
        return self._inv_head(g, pooled, Fc), hN

    # ------------------------------------------------------------------------------------------- sampling
    def _inv_gru_step(self, x, hidden, p, j, mask, n, W, kmag, tokens, chart):
        B, M = mask.shape
        jj = torch.arange(M, device=mask.device)
        indep = mask & (jj[None] <= (n - 2)[:, None])
        if j == 0:
            self._inv_F = torch.zeros(B, M, inv33.D_PART, dtype=torch.float64, device=mask.device)
        else:
            Fp, _ = inv33.particle_features(p[:, :j], indep[:, :j], W, kmag, chart['fixed'][:, :j], chart['variable'][:, :j])
            self._inv_F[:, j - 1] = Fp[:, j - 1]
        pm = (p[:, :j].double() * indep[:, :j, None]) if j > 0 else torch.zeros(B, 0, 4, dtype=torch.float64, device=mask.device)
        S = torch.cumsum(pm, 1)[:, -1] if j > 0 else torch.zeros(B, 4, dtype=torch.float64, device=mask.device)
        k_, pN = inv33.beam_target(W, kmag)
        Q2c, Wc = inv33.invariants(S, k_, pN)
        Fc = torch.cat((inv33.enc_W(Wc), inv33.enc_Q2(Q2c)), -1)
        Fprev = self._inv_F[:, j - 1] if j > 0 else torch.zeros(B, inv33.D_PART, dtype=torch.float64, device=mask.device)
        h_, hidden = self.gru(torch.cat((x, Fprev.to(self.dt), Fc.to(self.dt)), -1)[:, None], hidden)
        valid = (jj[None] < j) & indep
        tok = tokens.masked_fill(~indep[..., None], 0)
        pooled = self._inv_attend(h_[:, 0], tok, self._inv_F, valid)
        if self._inv_dbg is not None:
            self._inv_dbg.setdefault('smp', []).append((Fprev.clone(), Fc.clone()))
        return self._inv_head(h_[:, 0], pooled, Fc)[:, None], hidden


PRET.nll = patched(P31, P31.PRET, 'nll', [('g, _ = self.gru(x)', 'g, _ = self._inv_gru_seq(x, geo, tokens)')])
PRET.sample = torch.no_grad()(patched(P31, P31.PRET, 'sample',
                                      [('h_, hidden = self.gru(x[:, None], hidden)',
                                        'h_, hidden = self._inv_gru_step(x, hidden, p, j, mask, n, W, kmag, tokens, chart)')]))
