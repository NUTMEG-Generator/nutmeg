"""Test 33 switch fine-tune model (2026-10-29; ARCH_REVIEW_33.md section 4.1 items 1-4): pret32's S1-T tail switch with an
UNTANGLED, EM-FITTED gate.

Same exact model as pret32,
  p(x) = prod_j (1-h_j) q_j + sum_s [prod_{j<s} (1-h_j) q_j] h_s g_s prod_{j>=s} q^T_j,
but the hazard comes from its own network a_psi, which shares nothing with the switch density g_s or the T heads:
  h_s = eps + (1 - 2 eps) sigmoid(a_psi(u_s)),  u_s = [GRU state at s, SUM of the tail's tokens, tail size, sw_F] (detached).
pret32's 'hz' layer is removed; sw_in / sw_net now feed the switch density only (they train from step 1, never frozen).
 - The NLL never reaches psi (log h uses a detached logit; the inputs are detached anyway).
 - The gate is fitted by an EM M-step on stop-gradient responsibilities (train33):
     L_gate = -sum_s w_s [rho_s log sig(a_s) + (1 - rho_s) log(1 - sig(a_s))],
     w_s = P(S >= s | x) (reach s without an earlier switch), rho_s = P(S = s | x) / w_s, both under the floored model.
 - eps (self.eps_floor) is a training device: 2e-3 to 0.9U, linear to 0 at U. The evaluated model has eps = 0, where the
   hazard is exactly sigmoid(a) (no floor).
nll returns the extra entries gate_logit [B, M] (NaN off the switch points; carries psi's gradient), em_w, em_rho
(detached) and auxT [B] (the complete-component T-path NLL over the switch density and every T-split channel at all
teacher-forced switch points; train33 adds lambda_T * auxT, lambda_T = 0.05 to 0.9U then 0).
Implementation: pret32's nll / sample with only these patched lines (patch33):
  nll:    eta = self.hz(hsw)... + the two logsigmoid lines -> the floored gate on a_psi(u_s) (detached)
          out.update(lp_switch_total=...)               -> + gate_logit, em_w, em_rho, auxT
  sample: hz = torch.sigmoid(self.hz(hsw)[:, 0].double()) -> hz = self._gate_h(g[ic], tsuf[ic, j], tcnt[ic, j], Fsw)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import pret32 as P32
import geom32 as G32
from patch33 import patched


class PRET(P32.PRET):
    def __init__(self, context_width, capacity, n_modes, *, gate='em', gate_hidden=256, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        assert self.switch, 'pret33s needs switch=True'
        del self.hz
        gru, width = self.gru.hidden_size, self.step.embedding_dim
        self.gate_net = nn.Sequential(nn.Linear(gru + width + 2 + G32.N_SW, gate_hidden), nn.SiLU(),
                                      nn.Linear(gate_hidden, gate_hidden), nn.SiLU(), nn.Linear(gate_hidden, 1))
        with torch.no_grad():
            self.gate_net[-1].weight.zero_(); self.gate_net[-1].bias.fill_(self.switch_init)
        self.eps_floor = 0.0

    def _gate_logit(self, g, tok_sum, cnt, F_):
        c = cnt.to(torch.float64).clamp_min(1)
        u = torch.cat((g.detach(), tok_sum.detach(), (c / 10).to(self.dt)[:, None], torch.log(c).to(self.dt)[:, None],
                       F_.detach().to(self.dt)), -1)
        return self.gate_net(self._safe(u))[:, 0].double()

    def _floored_logh(self, a):
        e = float(self.eps_floor)
        if e == 0.0:
            return F.logsigmoid(a), F.logsigmoid(-a)
        s = torch.sigmoid(a)
        return torch.log(e + (1 - 2 * e) * s), torch.log(e + (1 - 2 * e) * (1 - s))

    def _gate_h(self, g, tok_sum, cnt, F_):
        lh, _ = self._floored_logh(self._gate_logit(g, tok_sum, cnt, F_))
        return torch.exp(lh)


_NLL_OLD_HZ = """            eta = self.hz(hsw)[:, 0].double()
            logh = logh.index_put((bs, ss), F.logsigmoid(eta))
            log1mh = log1mh.index_put((bs, ss), F.logsigmoid(-eta))
"""
_NLL_NEW_HZ = """            a_gate = self._gate_logit(g[bs, ss], suf[bs, ss], cntT[bs, ss], geo['sw_F'])
            lh_, l1h_ = self._floored_logh(a_gate.detach())
            logh = logh.index_put((bs, ss), lh_)
            log1mh = log1mh.index_put((bs, ss), l1h_)
            gate_logit = gate_logit.index_put((bs, ss), a_gate)
"""
_NLL_OLD_INIT = """        lgsw = torch.full((B, M), NINF, dtype=dd, device=dev)
        if len(bs):
"""
_NLL_NEW_INIT = """        lgsw = torch.full((B, M), NINF, dtype=dd, device=dev)
        gate_logit = torch.full((B, M), math.nan, dtype=dd, device=dev)
        if len(bs):
"""
_NLL_OLD_OUT = """        out.update(lp_switch_total=logp, plain_total=plain_total, sw_logh=logh, sw_log1mh=log1mh, sw_lg=lgsw, T_lp=lpT,
                   lq1h=lq1h, A=A, Bsuf=Bsuf, sw_term=term)
"""
_NLL_NEW_OUT = """        out.update(lp_switch_total=logp, plain_total=plain_total, sw_logh=logh, sw_log1mh=log1mh, sw_lg=lgsw, T_lp=lpT,
                   lq1h=lq1h, A=A, Bsuf=Bsuf, sw_term=term)
        with torch.no_grad():
            post_ = torch.exp(allt - torch.where(torch.isfinite(logp), logp, torch.zeros_like(logp))[:, None])
            post_ = torch.where(torch.isfinite(logp)[:, None], post_, torch.zeros_like(post_))
            ps_ = post_[:, 1:]
            em_w = (post_[:, :1] + ps_.flip(1).cumsum(1).flip(1)).clamp(0, 1)
            em_rho = (ps_ / em_w.clamp_min(1e-300)).clamp(0, 1)
        out.update(gate_logit=gate_logit, em_w=em_w, em_rho=em_rho, auxT=auxT)
"""

PRET.nll = patched(P32, P32.PRET, 'nll', [(_NLL_OLD_INIT, _NLL_NEW_INIT), (_NLL_OLD_HZ, _NLL_NEW_HZ), (_NLL_OLD_OUT, _NLL_NEW_OUT)],
                   super_cls=P32.PRET)
PRET.sample = patched(P32, P32.PRET, 'sample',
                      [('hz = torch.sigmoid(self.hz(hsw)[:, 0].double())', 'hz = self._gate_h(g[ic], tsuf[ic, j], tcnt[ic, j], Fsw)')],
                      super_cls=P32.PRET)


def gate_loss(out, geo):
    """EM M-step loss for the gate (per row, summed over valid switch points). Only psi receives gradient."""
    a = out['gate_logit']
    v = geo['sw_win'] & torch.isfinite(a)
    a0 = torch.where(v, a, torch.zeros_like(a))
    w, rho = out['em_w'], out['em_rho']
    l = -w * (rho * F.logsigmoid(a0) + (1 - rho) * F.logsigmoid(-a0))
    return torch.where(v, l, torch.zeros_like(l)).sum(1)
