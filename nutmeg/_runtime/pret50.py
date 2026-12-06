"""Test 50 (4 Nov 2026): the M0fRg model (pret49r with rec_head=False: M0f + the running-recoil GRU input) + one of two
prefix-only inputs (en50), GRU input only (no direct head path):

  e50 (config M0fRgE): the frame input log kappa_j -> a(b_j), b_j = M_j - m_j - sum of later ANCHOR masses (signed
       physical budget), plus 6 sin / cos octaves of a(b_j) in new zero-initialised GRU columns. Supports, windows,
       coordinates and Jacobians unchanged (they keep the floor).
  w50 (config M0fRgW): new zero-initialised GRU columns carrying [lepton emitted, enc_W(W_l)], zeros before the lepton.
  e50 + w50 (config M0fRgEW, 4 Nov 21:40 CET, Test 51 base): both; new columns ordered [E octaves | W features].

Exact likelihood unchanged (all inputs are functions of the realised prefix). With the new columns zero, w50 is M0fRg
bitwise; e50 differs from M0fRg only in the frame column. Implementation: pret31's own nll / sample with lines patched
(patch33):
  nll:    g, _ = self.gru(x)                       -> g, _ = self._rec_gru_seq(x, geo)        (rec + Test 50 columns)
          gru_inputs(..., geo['frame'], ...)       -> gru_inputs(..., self._frame_tf(geo), ...)
  sample: h_, hidden = self.gru(x[:, None], hidden) -> self._g50_step(x, hidden, p, j, mask, n, W, kmag, Mu - mj - Aj, chart)
          frame = torch.stack(...)                  -> frame = self._frame_smp(torch.stack(...), Mu - mj - Aj)
"""
from __future__ import annotations

import torch
import torch.nn as nn

import pret31 as P31
import pret49r
import rec49
import en50
from patch33 import patched

FRAME_SMP = ('frame = torch.stack((torch.log(kap.clamp_min(1e-9)), torch.log(Ek.clamp_min(1e-9)), '
             'torch.log(Mu.clamp_min(1e-9))), -1)')


class PRET(pret49r.PRET):
    def __init__(self, context_width, capacity, n_modes, *, e50=False, w50=False, **kw):
        kw['rec_head'] = False
        super().__init__(context_width, capacity, n_modes, **kw)
        assert bool(e50) or bool(w50), 'Test 50: at least one of e50 / w50'
        self.e50, self.w50 = bool(e50), bool(w50)
        self.n_x50 = (en50.D_E if self.e50 else 0) + (en50.D_W if self.w50 else 0)
        gru = self.gru.hidden_size
        n_in = self.gru.input_size - rec49.D_REC                     # the base (v3 + N_EXTRA) input width
        self.gru = nn.GRU(n_in + rec49.D_REC + self.n_x50, gru, batch_first=True)
        with torch.no_grad():
            self.gru.weight_ih_l0[:, n_in:].zero_()
        self.n_gru_extra = rec49.D_REC + self.n_x50                  # trainsc48.build_model: zero columns at depth != 1
        self._x50_dbg = None
        self._lep_smp = None

    # ------------------------------------------------------------------------------------------- teacher forcing
    def _frame_tf(self, geo):
        if not self.e50:
            return geo['frame']
        f = geo['frame'].double().clone()
        f[..., 0] = en50.b_scalar(en50.tf_budget(geo))
        return f

    def _x50_tf(self, geo):
        F = []
        if self.e50:
            Fe = en50.b_fourier(en50.tf_budget(geo))
            F.append(torch.where(geo['act'][..., None], Fe, torch.zeros_like(Fe)))
        if self.w50:
            assert 'wl50' in geo, "Test 50 W arm: the geometry lacks 'wl50' (en50.install_geometry(GF) / cfg33.geometry)"
            F.append(geo['wl50'].double())
        return torch.cat(F, -1)

    def _rec_gru_seq(self, x, geo):
        F = torch.cat((geo['rec'].double(), self._x50_tf(geo).double()), -1)
        if self._x50_dbg is not None:
            self._x50_dbg['tf'] = F.detach().clone()
            self._x50_dbg['frame_tf'] = self._frame_tf(geo).detach().clone()
        return self.gru(torch.cat((x, F.to(self.dt)), -1))

    # ------------------------------------------------------------------------------------------- sampler
    def _frame_smp(self, frame, b):
        if not self.e50:
            return frame
        f = frame.clone()
        f[:, 0] = en50.b_scalar(b.double())
        if self._x50_dbg is not None:
            self._x50_dbg.setdefault('frame_smp', []).append(f.clone())
        return f

    def _g50_step(self, x, hidden, p, j, mask, n, W, kmag, b, chart):
        F = [rec49.step_rec(p, j, mask, n, W, kmag)]
        if self.e50:
            F.append(en50.b_fourier(b.double()))
        if self.w50:
            ls, ok = self._lep_smp
            F.append(en50.step_wl(p, j, W, kmag, ls, ok))
        F64 = torch.cat(F, -1)
        if self._x50_dbg is not None:
            self._x50_dbg.setdefault('smp', []).append(F64.clone())
        return self.gru(torch.cat((x, F64.to(self.dt)), -1)[:, None], hidden)

    def sample(self, enc, chart, *args, **kwargs):
        if self.w50:
            assert 'classes' in chart, 'Test 50 W arm: the chart lacks the species classes (cfg33.chart)'
            self._lep_smp = en50.lepton_slot(chart['classes'], chart['slot_mask'])
        try:
            return self._sample50(enc, chart, *args, **kwargs)
        finally:
            self._lep_smp = None


PRET.nll = patched(P31, P31.PRET, 'nll', [
    ('g, _ = self.gru(x)', 'g, _ = self._rec_gru_seq(x, geo)'),
    ("x = self.gru_inputs(tokens, s, zs, cs, zpres, act, geo['frame'], refw, geo['ref_rho'], phirel)",
     "x = self.gru_inputs(tokens, s, zs, cs, zpres, act, self._frame_tf(geo), refw, geo['ref_rho'], phirel)")])
PRET._sample50 = torch.no_grad()(patched(P31, P31.PRET, 'sample', [
    ('h_, hidden = self.gru(x[:, None], hidden)',
     'h_, hidden = self._g50_step(x, hidden, p, j, mask, n, W, kmag, Mu - mj - Aj, chart)'),
    (FRAME_SMP, 'frame = self._frame_smp(' + FRAME_SMP[len('frame = '):] + ', Mu - mj - Aj)')]))
