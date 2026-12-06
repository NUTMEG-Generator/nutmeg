"""Test 49 (4 Nov 2026): the M0f model (pret31: PRE-T partners + nn2X cluster partners + spline-flow azimuth, no switch) + the
RUNNING-RECOIL input (rec49): at every split j, the lab momentum of the remaining system R_j = P - sum_{l<j} p_l
(longitudinal, transverse, magnitude, polar cosine; fixed encodings).

Two entry points, both prefix-only and identical for every particle (no species rule, line or location):
 1. GRU input at step j: rec49 features of R_j (zero-initialised columns, the pret33i pattern).
 2. Head input at every split: g_j <- g_j + O(F_j), O a zero-initialised linear map, so every head that reads g (plain
    xi / z / c / azimuth, ptr0, partner and cluster heads, tail heads) sees the current recoil directly, not only through
    one GRU update.
rec_head=False (config M0fRg, Test 49 rerun after the M0fR collapse): entry 1 only -- the heads see the recoil only through
the bounded GRU output.
Exact likelihood unchanged (features are functions of the realised prefix). With O = 0 and the new GRU columns = 0 the model
is pret31 bitwise. Implementation: pret31's own nll / sample with one line patched each (patch33):
  nll:    g, _ = self.gru(x)                       -> g, _ = self._rec_gru_seq(x, geo)
  sample: h_, hidden = self.gru(x[:, None], hidden) -> h_, hidden = self._rec_gru_step(x, hidden, p, j, mask, n, W, kmag)
"""
from __future__ import annotations

import torch
import torch.nn as nn

import pret31 as P31
import rec49
from patch33 import patched


class PRET(P31.PRET):
    def __init__(self, context_width, capacity, n_modes, *, rec=True, rec_head=True, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        self.rec = True
        self.rec_head = bool(rec_head)
        gru = self.gru.hidden_size
        n_in = self.gru.input_size
        self.gru = nn.GRU(n_in + rec49.D_REC, gru, batch_first=True)
        with torch.no_grad():
            self.gru.weight_ih_l0[:, n_in:].zero_()
        if self.rec_head:                                 # entry 2 (M0fR); M0fRg (Test 49 rerun) has the GRU input only
            self.rec_o = nn.Linear(rec49.D_REC, gru)
            with torch.no_grad():
                self.rec_o.weight.zero_(); self.rec_o.bias.zero_()
        self._rec_dbg = None

    def _rec_gru_seq(self, x, geo):
        F = geo['rec'].to(self.dt)
        g, hN = self.gru(torch.cat((x, F), -1))
        if self._rec_dbg is not None:
            self._rec_dbg['tf'] = geo['rec'].detach().clone()
        return (g + self.rec_o(F) if self.rec_head else g), hN

    def _rec_gru_step(self, x, hidden, p, j, mask, n, W, kmag):
        F64 = rec49.step_rec(p, j, mask, n, W, kmag)
        F = F64.to(self.dt)
        h_, hidden = self.gru(torch.cat((x, F), -1)[:, None], hidden)
        if self._rec_dbg is not None:
            self._rec_dbg.setdefault('smp', []).append(F64.clone())
        return ((h_[:, 0] + self.rec_o(F)) if self.rec_head else h_[:, 0])[:, None], hidden


PRET.nll = patched(P31, P31.PRET, 'nll', [('g, _ = self.gru(x)', 'g, _ = self._rec_gru_seq(x, geo)')])
PRET.sample = torch.no_grad()(patched(P31, P31.PRET, 'sample',
                                      [('h_, hidden = self.gru(x[:, None], hidden)',
                                        'h_, hidden = self._rec_gru_step(x, hidden, p, j, mask, n, W, kmag)')]))
