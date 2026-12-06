"""Test 32 (2026-10-28): pret31 (Test 31 cluster partners, unchanged copy in this directory) + the S1-T TAIL SWITCH.

switch=False: this class IS pret31 (no new module is created; nll and sample are pret31's own methods).
switch=True:  at every split 1 <= s <= n-3 a hazard h_s (GRU state, pooled encoder tokens of the remaining slots and of the
    dependent, prefix-only chart features; species enter only as learned inputs) may SWITCH. A switch draws
      xi_T = M_T - S_T (location-free coarse-to-fine head t_head, v2 edge fix), the dependent's mass if it is variable
      (dep_head_T), and T's direction in R_s's BRC frame (t-code polar MoL, vM12 or spline-flow azimuth: the Test 30 choice
      of the config), then decays T = {s..n-2} by a BRC cascade in T's rest frame (geom32). Every T split j has an
      exact per-split mixture over {plain-T, partner i < j, cluster C} (and at the last T split also partner / cluster
      channels of the LAST member b, a being its recoil), in the SAME common measure as the plain split j.
    Exact likelihood (O(n) forward recursion over switch points; T-split factors are shared by every s <= j because they
    depend only on (p_<j, p_dep)):
      log p = logsumexp( sum_j log[(1-h_j) q_j],  { A_s + log h_s + log g_sw(s) + sum_{j=s}^{n-3} log q^T_j : s } ),
      A_s = sum_{j<s} log[(1-h_j) q_j],  q_j = pret31's per-split (or 5-dof tail) mixture.
    The GRU consumes realised particles only (every emission re-encoded to plain (z, c, phi)); the switch latent is never
    fed. No species rules, line lists, masses or locations.
The hazard can be forced off (no_switch=True: h = 0 exactly) -- the zero-switch reduction must then equal pret31 BITWISE,
for the NLL and for samples (switch draws use their own generator stream).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nutmeg._runtime._brc.full_event_cm_invariants_first import _mlp, fourier, mol_log_prob, mol_sample, mol_split
import geom29 as G
import geom31 as G31
import geom32 as G32
import pdc29 as pdc
from pdc29 import brc, direction_from_mercator, mercator_from_direction
from c2f30 import C2FHead
import flow30
import pret31 as P31
from pret31 import log_vm_mix, vm_mix_sample, equivariant_vm, ref_vec, qfeat, N_QF

FZ = 1 + 2 * 6
NINF = -math.inf


def lse(x, dim=-1):
    """logsumexp that is -inf (with zero, never NaN, gradients) when every entry is -inf."""
    ok = torch.isfinite(x).any(dim)
    xx = torch.where(ok.unsqueeze(dim), x, torch.zeros_like(x))
    return torch.where(ok, torch.logsumexp(xx, dim), torch.full(ok.shape, NINF, dtype=x.dtype, device=x.device))


class PRET(P31.PRET):
    def __init__(self, context_width, capacity, n_modes, *, switch=False, switch_init=-3.0, b_side=True, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        self.switch = bool(switch) and self.partners
        self.b_side = bool(b_side)
        self.switch_init = float(switch_init)
        if not self.switch:
            return
        gru, width, H = self.gru.hidden_size, self.step.embedding_dim, self.ptr.in_features
        qh = self.q_head.mlp[0].out_features
        v2 = self.c2f_v2
        self.sw_in = nn.Linear(gru + 2 * width + G32.N_SW, H)
        self.sw_net = nn.Sequential(nn.SiLU(), nn.Linear(H, H), nn.SiLU())
        self.hz = nn.Linear(H, 1)
        self.sw_d = _mlp(H + N_QF, 256, H)
        self.tp_in = nn.Linear(gru + width + G32.N_TP, H)
        self.tp_net = nn.Sequential(nn.SiLU(), nn.Linear(H, H), nn.SiLU())
        self.ptr0_T = nn.Linear(H, 1)
        self.t_head = C2FHead(H, K=32, D=3, s=1e-3, xi_min=0.0, xi_max=G.QMAX, hidden=qh, edge_features=v2, overlap_offset=v2)
        self.dep_head_T = C2FHead(H, K=32, D=3, s=1e-3, xi_min=-40.0, xi_max=10.0, hidden=qh, edge_features=v2, overlap_offset=v2)
        self.t_role = nn.Embedding(3, 16)
        nb = H + 16 + 2 + 3
        self.t_c = _mlp(nb, 256, 3 * self.dir_comp)
        if self.phi_flow_on:
            self.t_flow = _mlp(nb + FZ, 256, 6 + flow30.n_params(self.flow_K, self.flow_L))
        else:
            self.t_phi = _mlp(nb + FZ, 256, self.vm * 8)
        self.pair_in_T = nn.Linear(gru + 3 * width + G.N_G + G32.N_TX, H)
        if self.clusters:
            self.pair_in_clT = nn.Linear(gru + 3 * width + G.N_G + G31.N_CL + G32.N_TX, H)
        with torch.no_grad():
            self.hz.weight.mul_(0.01); self.hz.bias.fill_(self.switch_init)
            self.ptr0_T.weight.mul_(0.01); self.ptr0_T.bias.zero_()
            k = self.dir_comp
            self.t_c[-1].weight.mul_(0.01); self.t_c[-1].bias.zero_()
            self.t_c[-1].bias[k:2 * k] = torch.linspace(-3.0, 3.0, k)
            self.t_c[-1].bias[2 * k:] = math.log(0.5)
            if self.phi_flow_on:
                self.t_flow[-1].weight.mul_(0.01); self.t_flow[-1].bias.zero_(); self.t_flow[-1].bias[4] = 1.0
            else:
                self.t_phi[-1].weight.mul_(0.1)

    # ------------------------------------------------------------------------------------------- T direction heads
    def _tbase(self, h, role, logY, refw, extra):
        r = self.t_role(role)
        # nan_to_num: identity on finite inputs (teacher forcing unchanged); a fail-closed sampler row with a degenerate T
        # state (counted as chart-infeasible) must not feed NaN into the heads of the other rows' draws
        return torch.nan_to_num(torch.cat((h, r, (logY / 5).to(self.dt)[..., None], refw.to(self.dt)[..., None], extra.to(self.dt)), -1),
                                nan=0.0, posinf=50.0, neginf=-50.0)

    def _tphi_logp(self, base, cs, ref, pool, phi):
        x = torch.cat((base, fourier(cs.to(self.dt))), -1)
        if self.phi_flow_on:
            raw, alpha = self._tflow_raw(x, ref, pool)
            return flow30.log_prob(phi.reshape(-1), raw.reshape(-1, raw.shape[-1]), alpha.reshape(-1), self.flow_K, self.flow_L).view(phi.shape)
        o = self.t_phi(x)
        return log_vm_mix(phi.to(self.dt), *equivariant_vm(o.unflatten(-1, (self.vm, 8)), ref.to(self.dt), pool.to(self.dt))).double()

    def _tflow_raw(self, x, ref, pool):
        o = self.t_flow(x)
        c = o[..., :6]
        e1, e2 = ref.to(self.dt), pool.to(self.dt)
        re = c[..., 0] * e1[..., 0] - c[..., 1] * e1[..., 1] + c[..., 2] * e2[..., 0] - c[..., 3] * e2[..., 1] + c[..., 4]
        im = c[..., 0] * e1[..., 1] + c[..., 1] * e1[..., 0] + c[..., 2] * e2[..., 1] + c[..., 3] * e2[..., 0] + c[..., 5]
        return o[..., 6:], torch.atan2(im, re)

    def _tdir_logf(self, h, role, u, phi, c, logY, refp, refr, extra, pool):
        ref, refw = ref_vec(refp, refr)
        base = self._tbase(h, role, logY, refw, extra)
        cs = self.std_c(c)
        lc = mol_log_prob(cs.to(self.dt), *mol_split(self.t_c(base), self.dir_comp)).double() - torch.log(self.scale[1].double())
        return lc + self._tphi_logp(base, cs, ref, pool, phi)

    def _tdir_draw(self, h, role, logY, refp, refr, extra, pool, gen):
        ref, refw = ref_vec(refp, refr)
        ref, refw, pool, logY = self._safe(ref), self._safe(refw), self._safe(pool), self._safe(logY)
        base = self._tbase(h, role, logY, refw, extra)
        cs = mol_sample(*mol_split(self.t_c(base), self.dir_comp), generator=gen).double()
        x = torch.cat((base, fourier(cs.to(self.dt))), -1)
        if self.phi_flow_on:
            raw, alpha = self._tflow_raw(x, ref, pool)
            ph = flow30.sample(raw, alpha, self.flow_K, self.flow_L, gen)
            exh = torch.zeros(len(h), dtype=torch.bool, device=h.device)
        else:
            o = self.t_phi(x)
            ph, exh = vm_mix_sample(*equivariant_vm(o.unflatten(-1, (self.vm, 8)), ref.to(self.dt), pool.to(self.dt)), gen)
        u = brc.u_from_tlin(cs * self.scale[1].double() + self.loc[1].double(), torch.exp(logY))
        return u, ph, cs, exh

    @staticmethod
    def _safe(x):
        return torch.nan_to_num(x, nan=0.0, posinf=50.0, neginf=-50.0)

    def _pair_h_T(self, g, sig_i, sig_k, Gf):
        return self.pair_net(self.pair_in_T(self._safe(torch.cat((g, sig_i, sig_k, sig_i * sig_k, Gf.to(self.dt)), -1))))

    def _pair_h_clT(self, g, sig_c, sig_k, Gf):
        return self.pair_net(self.pair_in_clT(self._safe(torch.cat((g, sig_c, sig_k, sig_c * sig_k, Gf.to(self.dt)), -1))))

    def _sw_h(self, g, tokT, tokD, F_):
        return self.sw_net(self.sw_in(self._safe(torch.cat((g, tokT, tokD, F_.to(self.dt)), -1))))

    def _tp_h(self, g, tok, F_):
        return self.tp_net(self.tp_in(self._safe(torch.cat((g, tok, F_.to(self.dt)), -1))))

    def _pool_dense(self, g_rows, tokens, rows, js, ib, ij, ii, feats, tphi, trho, M):
        """Attention pool for flat (row, split) items from flat earlier-particle entries (ib, ij, ii) in the item's frame."""
        N = len(rows)
        if N == 0:
            return torch.zeros(0, 2, device=tokens.device, dtype=self.dt)
        pos = torch.full((tokens.shape[0], M), -1, dtype=torch.long, device=tokens.device)
        pos[rows, js] = torch.arange(N, device=tokens.device)
        k = pos[ib, ij]
        sel = k >= 0
        k, ib_, ii_ = k[sel], ib[sel], ii[sel]
        tok_d = torch.zeros(N, M, tokens.shape[-1], device=tokens.device, dtype=tokens.dtype)
        f_d = torch.zeros(N, M, 3, device=tokens.device, dtype=torch.float64)
        dir_d = torch.zeros(N, M, 2, device=tokens.device, dtype=torch.float64)
        v_d = torch.zeros(N, M, dtype=torch.bool, device=tokens.device)
        tok_d[k, ii_] = tokens[ib_, ii_]
        f_d[k, ii_] = feats[sel]
        dir_d[k, ii_] = torch.stack((torch.cos(tphi[sel]), torch.sin(tphi[sel])), -1)
        v_d[k, ii_] = trho[sel] > 1e-9
        return self.pool(g_rows, tok_d, f_d, dir_d, v_d)

    # ============================================================================================== training NLL
    def nll(self, enc, geo, aux=0.0, diag=False, no_switch=False):
        if not self.switch or 'sw_win' not in geo:
            return super().nll(enc, geo, aux, diag)
        cap = {}
        hooks = [self.encoder.register_forward_hook(lambda mod, i, o: cap.__setitem__('enc', o)),
                 self.gru.register_forward_hook(lambda mod, i, o: cap.__setitem__('gru', o))]
        try:
            total0, out = super().nll(enc, geo, aux, diag=diag)
        finally:
            for h_ in hooks:
                h_.remove()
        tokens, g = cap['enc'][0], cap['gru'][0]
        lp = out['lp_split']
        B, M = lp.shape
        dev, dd = lp.device, torch.float64
        aux_plain = (total0 + lp.sum(1)) if aux else 0.0
        auxT = torch.zeros(B, dtype=dd, device=dev)
        sig = self.sig(enc[0])
        n = geo['n']
        dep = (n - 1).clamp_min(0)
        act = geo['act']
        # ---------------- R-frame pool (the switch azimuth's second reference, as pret31's plain azimuth)
        pb, pj, pi_ = geo['pb'], geo['pj'], geo['pi']
        featsR = torch.stack((geo['pG'][:, 0], geo['pG'][:, 2], geo['pG'][:, 1]), -1)
        # ---------------- hazard and switch densities at prefix-valid switch points
        bs, ss = geo['sw_b'], geo['sw_s']
        logh = torch.full((B, M), NINF, dtype=dd, device=dev)
        log1mh = torch.zeros(B, M, dtype=dd, device=dev)
        lgsw = torch.full((B, M), NINF, dtype=dd, device=dev)
        if len(bs):
            tk = tokens.masked_fill(~act[..., None], 0)
            suf = tk.flip(1).cumsum(1).flip(1)
            cntT = act.long().flip(1).cumsum(1).flip(1)
            tokT = suf[bs, ss] / cntT[bs, ss].clamp_min(1)[:, None].to(tokens.dtype)
            hsw = self._sw_h(g[bs, ss], tokT, tokens[bs, dep[bs]], geo['sw_F'])
            eta = self.hz(hsw)[:, 0].double()
            logh = logh.index_put((bs, ss), F.logsigmoid(eta))
            log1mh = log1mh.index_put((bs, ss), F.logsigmoid(-eta))
            kap = geo['sw_kap']
            lxi, v1 = self.t_head.log_prob_xi(hsw, geo['sw_xi'], torch.zeros_like(kap), kap.clamp_max(G.QMAX))
            ld = torch.zeros_like(lxi)
            vd = geo['sw_vd']
            v2 = torch.ones_like(v1)
            if bool(vd.any()):
                qf = qfeat(geo['sw_xi'][vd], torch.zeros_like(kap[vd]), kap[vd])
                hd = self.sw_d(torch.cat((hsw[vd], qf.to(self.dt)), -1))
                l_, ok_ = self.dep_head_T.log_prob_xi(hd, geo['sw_xd'][vd], geo['sw_xdlo'][vd], geo['sw_xdhi'][vd])
                ld = ld.index_put((vd.nonzero().flatten(),), l_)
                v2 = v2.index_put((vd.nonzero().flatten(),), ok_)
            poolS = self._pool_dense(g[bs, ss], tokens, bs, ss, pb, pj, pi_, featsR, geo['ptphi'], geo['ptrho'], M)
            ex = torch.stack((qfeat(geo['sw_xi'], torch.zeros_like(kap), kap)[:, 0],
                              (geo['sw_xi'] / kap.clamp_min(1e-12)).clamp(0, 1), geo['sw_drel']), -1)
            ldir = self._tdir_logf(hsw, torch.zeros_like(bs), geo['sw_u'], geo['sw_phi'], geo['sw_c'], geo['sw_logY'],
                                   geo['ref_phi'][bs, ss], geo['ref_rho'][bs, ss], ex, poolS)
            okv = geo['sw_data'] & v1 & v2
            lg = torch.where(okv, lxi + ld + ldir - geo['sw_logrho'], torch.full_like(lxi, NINF))
            lgsw = lgsw.index_put((bs, ss), lg)
            auxT = auxT.index_add(0, bs, torch.where(torch.isfinite(lg), -lg, torch.zeros_like(lg)))
        # ---------------- T-split mixtures (every j that lies inside some switch path)
        Tb, Tj = geo['T_b'], geo['T_j']
        NT = len(Tb)
        lpT = torch.zeros(B, M, dtype=dd, device=dev)
        Tdiag = {}
        if NT:
            Kc = int(geo.get('tkK', 0)) if (self.clusters and 'tkb' in geo) else 0
            C = 1 + 2 * M + 2 * Kc
            LT = torch.full((NT, C), NINF, dtype=dd, device=dev); GT = LT.clone()
            hT = self._tp_h(g[Tb, Tj], tokens[Tb, Tj], geo['T_F'])
            last = geo['T_lastf']
            lxi = torch.zeros(NT, dtype=dd, device=dev)
            vx = torch.ones(NT, dtype=torch.bool, device=dev)
            fr = ~last
            if bool(fr.any()):
                l_, ok_ = self.t_head.log_prob_xi(hT[fr], geo['T_xi'][fr], torch.zeros_like(geo['T_xi'][fr]),
                                                  geo['T_xhi'][fr].clamp_max(G.QMAX))
                ii = fr.nonzero().flatten()
                lxi = lxi.index_put((ii,), l_); vx = vx.index_put((ii,), ok_)
            qfT = qfeat(geo['T_xi'], torch.zeros_like(geo['T_xhi']), geo['T_xhi'])
            ex = torch.stack((torch.where(last, torch.zeros_like(qfT[:, 0]), qfT[:, 0]),
                              torch.where(last, torch.zeros_like(qfT[:, 0]), (geo['T_xi'] / geo['T_xhi'].clamp_min(1e-12)).clamp(0, 1)),
                              last.to(dd)), -1)
            A_ = geo['tp_A']
            featsT = torch.stack((geo['tpG'][:, 0], geo['tpG'][:, 2], geo['tpG'][:, 1]), -1)
            poolT = self._pool_dense(g[Tb, Tj], tokens, Tb, Tj, geo['tpb'][A_], geo['tpj'][A_], geo['tpi'][A_], featsT[A_],
                                     geo['tptphi'][A_], geo['tptrho'][A_], M)
            ldir = self._tdir_logf(hT, torch.where(last, 2, 1), geo['T_u'], geo['T_phi'], geo['T_c'], geo['T_logY'],
                                   geo['T_refp'], geo['T_refr'], ex, poolT)
            LT[:, 0] = torch.where(geo['T_win'], self.ptr0_T(hT)[:, 0].double(), torch.full_like(lxi, NINF))
            g0 = torch.where(geo['T_data'] & vx, lxi + ldir - geo['T_logrho'], torch.full_like(lxi, NINF))
            GT[:, 0] = g0
            auxT = auxT.index_add(0, Tb, torch.where(torch.isfinite(g0), -g0, torch.zeros_like(g0)))
            # partners (a-side at every T split; b-side at the last, when enabled)
            sel = geo['tpwin_ok'] & (A_ | self.b_side)
            if bool(sel.any()):
                b_, j_, i_, sd = geo['tpb'][sel], geo['tpj'][sel], geo['tpi'][sel], geo['tpside'][sel]
                e_ = torch.where(sd, n[b_] - 2, j_)
                pos = geo['T_pos'][b_, j_]
                h = self._pair_h_T(g[b_, j_], sig[b_, i_], sig[b_, e_], geo['tpG'][sel])
                lgf, _ = self._pair_logf(h, geo['tpQ'][sel], geo['tpQlo'][sel], geo['tpQhi'][sel], geo['tpyE'][sel], geo['tppsi'][sel],
                                         geo['tpfixed'][sel])
                lgg = torch.where(geo['tpdata_ok'][sel], lgf - geo['tplogrho'][sel], torch.full_like(lgf, NINF))
                col = 1 + i_ + torch.where(sd, M, 0)
                LT = LT.index_put((pos, col), self.ptr(h)[:, 0].double()); GT = GT.index_put((pos, col), lgg)
                auxT = auxT.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            if Kc:
                sel = geo['tkwin_ok'] & (~geo['tkside'] | self.b_side)
                if bool(sel.any()):
                    b_, j_, c_, sd = geo['tkb'][sel], geo['tkj'][sel], geo['tkc'][sel], geo['tkside'][sel]
                    e_ = torch.where(sd, n[b_] - 2, j_)
                    pos = geo['T_pos'][b_, j_]
                    h = self._pair_h_clT(g[b_, j_], self.sig_cluster(sig[b_], geo['tkbits'][sel]), sig[b_, e_], geo['tkG'][sel])
                    lgf, _ = self._pair_logf(h, geo['tkQ'][sel], geo['tkQlo'][sel], geo['tkQhi'][sel], geo['tkyE'][sel],
                                             geo['tkpsi'][sel], geo['tkfixed'][sel])
                    lgg = torch.where(geo['tkdata_ok'][sel], lgf - geo['tklogrho'][sel], torch.full_like(lgf, NINF))
                    col = 1 + 2 * M + c_ + torch.where(sd, Kc, 0)
                    LT = LT.index_put((pos, col), self.ptr(h)[:, 0].double()); GT = GT.index_put((pos, col), lgg)
                    auxT = auxT.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            lL = lse(LT, 1)
            lpt = torch.where(torch.isfinite(lL), lse(LT + GT, 1) - torch.where(torch.isfinite(lL), lL, torch.zeros_like(lL)),
                              torch.full_like(lL, NINF))
            lpT = lpT.index_put((Tb, Tj), lpt)
            if diag:
                Tdiag = dict(T_L=LT, T_G=GT)
        # ---------------- exact forward recursion over switch points
        swin = geo['sw_win']
        if no_switch:
            logh = torch.full_like(logh, NINF); log1mh = torch.zeros_like(log1mh)
        lq1h = lp + log1mh
        A = torch.cumsum(lq1h, 1) - lq1h
        plain_total = lq1h.sum(1)
        Bsuf = lpT.flip(1).cumsum(1).flip(1)
        term = torch.where(swin, A + logh + lgsw + Bsuf, torch.full_like(A, NINF))
        allt = torch.cat((plain_total[:, None], term), 1)
        logp = lse(allt, 1)
        total = -logp
        if aux:
            total = total + aux_plain + aux * auxT
        out.update(lp_switch_total=logp, plain_total=plain_total, sw_logh=logh, sw_log1mh=log1mh, sw_lg=lgsw, T_lp=lpT,
                   lq1h=lq1h, A=A, Bsuf=Bsuf, sw_term=term)
        if diag:
            out.update(sw_post=torch.exp(allt - torch.where(torch.isfinite(logp), logp, torch.zeros_like(logp))[:, None]), **Tdiag)
        return total, out

    # ================================================================================================ sampling
    @torch.no_grad()
    def sample(self, enc, chart, gen_ch, gen_x, prefix_p=None, prefix_J=None, force_ch=None, stop_after=False,
               switch_at=None, gen_sw=None, no_switch=False):
        """pret31's ancestral sampler + the tail switch. switch_at [B] (optional, checks): force the switch at exactly that
        split (-1: never); no_switch: hazard 0 (reduces to pret31 bitwise). Switch Bernoulli draws use gen_sw (default: a
        stream seeded from gen_ch.initial_seed(), so the plain streams are untouched when no row switches).
        stats adds: switch (split or -1), T channel codes 5 plain-T, 6 T-partner, 7 T-cluster, 8 T-partner of b,
        9 T-cluster of b; fail kinds 13-20 (switch xi, switch dep mass, switch decode, T xi, T plain decode, T partner,
        T cluster, T b-side)."""
        if not self.switch:
            return super().sample(enc, chart, gen_ch, gen_x, prefix_p, prefix_J, force_ch, stop_after)
        tokens, s = self.encoder(*enc)
        dev = tokens.device
        B, M, _ = tokens.shape
        dd = torch.float64
        mask = chart['slot_mask'].bool()
        n = mask.sum(1)
        r = torch.arange(B, device=dev)
        dep = (n - 1).clamp_min(0)
        st = pdc.setup(chart['fixed'].double(), chart['lower'].double(), chart['variable'].bool(), chart['reference'].double(), mask)
        m, lo, an, var = st['m'], st['lo'], st['an'], st['variable']
        var_dep = var[r, dep] & (n > 1)
        jjM = torch.arange(M, device=dev)
        indep = mask & (jjM[None] <= (n - 2)[:, None])
        var_suffix = (var & indep).flip(1).cumsum(1).flip(1) > 0
        Sm = m.masked_fill(~indep, 0).flip(1).cumsum(1).flip(1)          # S_j = sum_{l=j}^{n-2} m_l
        mdmin, Ad = st['m_min'][r, dep], st['m_anchor'][r, dep]
        W, kmag = chart['W'].double(), chart['kmag'].double()
        Ptot = torch.zeros(B, 4, dtype=dd, device=dev); Ptot[:, 0] = W
        p = torch.zeros(B, M, 4, dtype=dd, device=dev)
        p[:, 0] = torch.where((n == 1)[:, None], Ptot, p[:, 0])
        R = Ptot.clone(); Mc = W.clone()
        done = n <= 1
        PJ = torch.full((B,), -1, dtype=torch.long, device=dev) if prefix_J is None else prefix_J.to(dev)
        sig = self.sig(enc[0]) if self.partners else None
        az, ac = self.absent()
        prev = torch.zeros(B, 4, device=dev, dtype=self.dt)
        prevphi = torch.zeros(B, device=dev, dtype=dd)
        hidden = None
        Qmat = torch.full((B, M, M), math.inf, dtype=dd, device=dev)
        stats = dict(channel=torch.full((B, M), -1, dtype=torch.long, device=dev),
                     partner=torch.full((B, M), -1, dtype=torch.long, device=dev),
                     win_lo=torch.full((B, M), math.nan, dtype=dd, device=dev),
                     win_hi=torch.full((B, M), math.nan, dtype=dd, device=dev),
                     fail=torch.zeros(B, dtype=torch.bool, device=dev),
                     vm_exhausted=torch.zeros(B, dtype=torch.long, device=dev),
                     tail=torch.full((B,), -1, dtype=torch.long, device=dev),
                     fail_split=torch.full((B,), -1, dtype=torch.long, device=dev),
                     fail_kind=torch.zeros(B, dtype=torch.long, device=dev),
                     cluster_bits=torch.zeros(B, M, dtype=torch.int64, device=dev),
                     switch=torch.full((B,), -1, dtype=torch.long, device=dev),
                     hazard=torch.full((B, M), math.nan, dtype=dd, device=dev),
                     T_xi=torch.full((B,), math.nan, dtype=dd, device=dev))
        onodes = torch.zeros(B, M, dtype=torch.int64, device=dev)
        jj = torch.arange(M, device=dev)
        if gen_sw is None:
            gen_sw = torch.Generator(device=dev).manual_seed((int(gen_ch.initial_seed()) * 7919 + 104729) % (2 ** 62))
        # T state (rows that switched): T_j (CM), M_Tj, X_j
        TT = torch.zeros(B, 4, dtype=dd, device=dev); TT[:, 0] = 1.0
        MTT = torch.ones(B, dtype=dd, device=dev)
        XT = torch.zeros(B, dtype=dd, device=dev)
        swat = torch.full((B,), -1, dtype=torch.long, device=dev)
        tk_act = tokens.masked_fill(~indep[..., None], 0)
        tsuf = tk_act.flip(1).cumsum(1).flip(1)
        tcnt = indep.long().flip(1).cumsum(1).flip(1)

        def note(mask_, kind_, j_):
            new = mask_ & (stats['fail_split'] < 0)
            stats['fail_split'] = torch.where(new, torch.full_like(stats['fail_split'], j_), stats['fail_split'])
            stats['fail_kind'] = torch.where(new, torch.full_like(stats['fail_kind'], kind_), stats['fail_kind'])
        stats['_note'] = note
        for j in range(max(int((n - 1).max()), 0)):
            act = (j <= n - 2) & ~done
            if not bool(act.any()):
                break
            last = j == n - 2
            fixedE = last & ~var_dep
            zpres = act & ~fixedE
            forced = act & (j < PJ)
            drawn = act & ~forced
            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]
            Ru = torch.where(act[:, None], R, Ptot)
            Mu = torch.where(act, Mc, W)
            Lj = brc.inverse_boost_matrix(Ru, Mu); Bj = brc.frame(Ru, Mu); Lb = brc.boost_matrix(Ru, Mu)
            kap = Mu - mj - loj
            Ek = G.kdot(kmag, Ru) / Mu
            frame = torch.stack((torch.log(kap.clamp_min(1e-9)), torch.log(Ek.clamp_min(1e-9)), torch.log(Mu.clamp_min(1e-9))), -1)
            refp, refr = G.ref_dir(Lj, Bj, Ptot)
            ref, refw = ref_vec(refp, refr)
            extra = torch.cat((refw[:, None], (torch.log(refr + 1e-6) / 5)[:, None],
                               torch.stack((torch.cos(prevphi), torch.sin(prevphi)), -1) * (j > 0)), -1).to(self.dt)
            x = torch.cat((tokens[:, j] + self.role.weight[0], self.step.weight[j].expand(B, -1), s, prev,
                           frame.to(self.dt), extra), -1)
            h_, hidden = self.gru(x[:, None], hidden)
            g = h_[:, 0]
            # ======== tail switch: decision for rows that have not switched (prefix-only hazard)
            inT = drawn & (swat >= 0)
            cand = drawn & (swat < 0) & (j >= 1) & (j <= n - 3) & (n >= 4) & ~var_suffix[:, j] & \
                (kap > 1e-9 * (1 + kap.abs()))
            sw_now = torch.zeros_like(cand)
            if bool(cand.any()) and not no_switch:
                ic = cand.nonzero().flatten()
                ell = n[ic] - 1 - j
                tokT = tsuf[ic, j] / tcnt[ic, j].clamp_min(1)[:, None].to(tokens.dtype)
                ST = Sm[ic, j]
                zero_cnt = ((m[ic] <= 0) & indep[ic] & (jj[None] >= j)).sum(1)
                Fsw = G32.sw_features(kap[ic], Mu[ic], Ek[ic], ell, var_dep[ic], zero_cnt.to(dd) / ell.clamp_min(1).to(dd), ST)
                hsw = self._sw_h(g[ic], tokT, tokens[ic, dep[ic]], Fsw)
                hz = torch.sigmoid(self.hz(hsw)[:, 0].double())
                stats['hazard'][ic, j] = hz
                if switch_at is not None:
                    go = switch_at.to(dev)[ic] == j
                else:
                    go = torch.rand(len(ic), dtype=dd, device=dev, generator=gen_sw) < hz
                if bool(go.any()):
                    iw = ic[go]
                    hw = hsw[go]
                    kw_ = kap[iw]
                    xiT, _, _, okx = self.t_head.sample_xi(hw, torch.zeros_like(kw_), kw_.clamp_max(G.QMAX), generator=gen_x)
                    md = mdmin[iw].clone()
                    dmw = torch.zeros_like(md)
                    okd = torch.ones_like(okx)
                    vdw = var_dep[iw]
                    if bool(vdw.any()):
                        iv = vdw.nonzero().flatten()
                        qf = qfeat(xiT[iv], torch.zeros_like(kw_[iv]), kw_[iv])
                        hd = self.sw_d(torch.cat((hw[iv], qf.to(self.dt)), -1))
                        xlo = mdmin[iw][iv] - Ad[iw][iv]
                        xhi = mdmin[iw][iv] + (kw_[iv] - xiT[iv]) - Ad[iw][iv]
                        xd, _, _, okv = self.dep_head_T.sample_xi(hd, xlo, xhi, generator=gen_x)
                        md[iv] = Ad[iw][iv] + xd; okd[iv] = okv
                        dmw[iv] = xd - xlo                     # m_d - m_dmin, anchor-relative (cancellation-free)
                    MTv = ST[go] + xiT
                    room = (kw_ - xiT) - dmw
                    psS = G32.pstar_room(Mu[iw], MTv, md, room)
                    YT = (4 * Ek[iw] * psS / G.LAM).clamp_min(G.TINY)
                    drel = torch.where(vdw, (dmw / (kw_ - xiT).clamp_min(1e-12)).clamp(0, 1), torch.zeros_like(md))
                    exS = torch.stack((qfeat(xiT, torch.zeros_like(kw_), kw_)[:, 0], (xiT / kw_.clamp_min(1e-12)).clamp(0, 1), drel), -1)
                    poolS = self._safe(self._pool_sample(g[iw], tokens[iw], p[iw], Lj[iw], Bj[iw], j, mask[iw]))
                    uT, phT, _, exh = self._tdir_draw(hw, torch.zeros(len(iw), dtype=torch.long, device=dev), torch.log(YT),
                                                     refp[iw], refr[iw], exS, poolS, gen_x)
                    stats['vm_exhausted'][iw] += exh.long()
                    PT, pdep, MTd, _, okdec = G32.switch_decode(Ru[iw], Mu[iw], ST[go], xiT, mdmin[iw], md, vdw, kw_, uT, phT, dm=dmw)
                    okall = okx & okd & okdec & torch.isfinite(uT)
                    for kind_, bad_ in ((13, ~okx), (14, ~okd), (15, ~okdec | ~torch.isfinite(uT))):
                        mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[iw] = bad_; note(mk, kind_, j)
                    TT[iw] = PT; MTT[iw] = MTv; XT[iw] = xiT
                    p[iw, dep[iw]] = pdep
                    swat[iw] = j
                    stats['switch'][iw] = j; stats['T_xi'][iw] = xiT
                    badw = torch.zeros(B, dtype=torch.bool, device=dev); badw[iw] = ~okall
                    stats['fail'] |= badw
                    done = done | badw
                    sw_now[iw] = okall
            inT = inT | sw_now
            drawn_p = drawn & ~inT & ~stats['fail']
            E = torch.zeros(B, dtype=dd, device=dev); ps = torch.zeros_like(E)
            nb = torch.zeros(B, 3, dtype=dd, device=dev); nb[:, 2] = 1
            Mnext = torch.where(fixedE, m[r, dep], torch.ones_like(E))
            fail = torch.zeros(B, dtype=torch.bool, device=dev)
            # ---- forced (prefix) emissions: copy the given momenta; chart recoil mass as in teacher forcing
            if bool(forced.any()):
                fq = forced.nonzero().flatten()
                q = torch.einsum('nxy,ny->nx', Lj[fq], prefix_p[fq, j].double())
                v = torch.einsum('nyx,ny->nx', Bj[fq], q[:, 1:])
                pn = v.norm(dim=-1)
                E[fq] = q[:, 0]; ps[fq] = pn; nb[fq] = v / pn.clamp_min(G.TINY)[:, None]
                span = (kap[fq] * (kap[fq] + 2 * loj[fq])).clamp_min(0)
                up = 2 * Mu[fq] * pn.square() / (q[:, 0] + mj[fq]).clamp_min(G.TINY)
                Mnext[fq] = torch.where(zpres[fq], (loj[fq].square() + (span - up).clamp_min(0)).sqrt(), m[fq, dep[fq]])
                stats['channel'][fq, j] = -2
            # ---- candidate channels for plain-drawn rows (pret31, with drawn -> drawn_p)
            I = j
            cand_l = [self.ptr0(g).double() if self.partners else torch.zeros(B, 1, dtype=dd, device=dev)]
            pairs = swaps = comp = None
            if self.partners and I > 0:
                pr = (jj[None, :I] < j) & mask[:, :I] & drawn_p[:, None]
                bi, ii = pr.nonzero(as_tuple=True)
                gm = pdc.partner_geometry(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi], fixedE[bi])
                thr = m[bi, ii] + mj[bi]
                Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)
                Qmin = Qmat[bi, ii, :I].masked_fill(jj[None, :I] == ii[:, None], math.inf).amin(1)
                Gf = G.pair_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], mj[bi], Mu[bi],
                                     kap[bi], fixedE[bi], 0.0, 0.0, (j - ii).to(dd), Qmin, m[bi, ii] > 0, mj[bi] > 0)
                win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
                h = self.pair_h(g[bi], sig[bi, ii], sig[bi, j], Gf)
                lp_ = torch.full((B, I), -math.inf, dtype=dd, device=dev)
                lp_[bi, ii] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                cand_l.append(lp_)
                pairs = dict(bi=bi, ii=ii, Qlo=Qlo, Qhi=Qhi, h=h)
            else:
                cand_l.append(torch.full((B, I), -math.inf, dtype=dd, device=dev))
            tailrow = drawn_p & (~var_dep) & (n >= 3) & (j == n - 3)
            if self.partners and bool(tailrow.any()):
                a = j
                Ls = torch.full((B, a), -math.inf, dtype=dd, device=dev)
                if a > 0:
                    pr = (jj[None, :a] < a) & mask[:, :a] & tailrow[:, None]
                    bi, ii = pr.nonzero(as_tuple=True)
                    if len(bi):
                        b_, d_ = n[bi] - 2, n[bi] - 1
                        mb, md_, ma = m[bi, b_], m[bi, d_], m[bi, a]
                        gm = pdc.partner_geometry(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mb, ma + md_, torch.zeros_like(mb, dtype=torch.bool))
                        thr = m[bi, ii] + mb
                        Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)
                        Qmin = Qmat[bi, ii, :a].masked_fill(jj[None, :a] == ii[:, None], math.inf).amin(1)
                        Gf = G.pair_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], mb, Mu[bi],
                                             kap[bi], torch.zeros_like(mb, dtype=torch.bool), 1.0, 0.0, (b_ - ii).to(dd), Qmin,
                                             m[bi, ii] > 0, mb > 0)
                        win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
                        h = self.pair_h(g[bi], sig[bi, ii], sig[bi, b_], Gf)
                        Ls[bi, ii] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                        swaps = dict(bi=bi, ii=ii, Qlo=Qlo, Qhi=Qhi, h=h)
                cand_l.append(Ls)
                tb = tailrow.nonzero().flatten()
                b_, d_ = n[tb] - 2, n[tb] - 1
                ma, mb = m[tb, j], m[tb, b_]
                kapa = kap[tb]
                h = self.pair_h(g[tb], sig[tb, j], sig[tb, b_], G.comp_features(Mu[tb], kapa, ma, mb))
                Lc = torch.full((B, 1), -math.inf, dtype=dd, device=dev)
                Lc[tb, 0] = torch.where((kapa > 0) & (kapa < G.QMAX), self.ptr(h)[:, 0].double(), torch.full_like(kapa, -math.inf))
                cand_l.append(Lc)
                comp = dict(tb=tb, h=h, kapa=kapa)
            clus = None
            if self.clusters and j >= 2:
                off_cl = sum(c_.shape[1] for c_ in cand_l)
                if self.cluster_rule in ('online', 'onlineX'):
                    cbits = onodes[:, 1:j]
                else:
                    cbits = G31.candidates_at(p, m, mask, j, self.cluster_rule)
                Kc = cbits.shape[1]
                Lk = torch.full((B, Kc), -math.inf, dtype=dd, device=dev)
                bi, ci = (drawn_p[:, None] & (cbits != 0)).nonzero(as_tuple=True)
                if len(bi):
                    bb = cbits[bi, ci]
                    PC, MC, xiC = G31.cluster_state(p[bi], m[bi], bb[:, None])
                    PC, MC, xiC = PC[:, 0], MC[:, 0], xiC[:, 0]
                    wnd = G31.cluster_window(Ru[bi], Mu[bi], PC, MC, xiC, mj[bi], loj[bi], fixedE[bi])
                    gm = wnd['g']
                    Qlo, Qhi = wnd['xi_lo'], wnd['xi_hi']
                    size = G31.popcount(bb, M)
                    top = torch.where(G31.bits_to_mask(bb, M), jj[None], torch.full((len(bb), M), -1, device=dev)).amax(1)
                    Gf = G31.cluster_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], mj[bi],
                                              Mu[bi], kap[bi], fixedE[bi], (j - top).to(dd), size, xiC, MC)
                    win = G31.window_valid(gm['w'], Qlo, Qhi)
                    h = self.pair_h_cl(g[bi], self.sig_cluster(sig[bi], bb), sig[bi, j], Gf)
                    Lk[bi, ci] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                    clus = dict(bi=bi, ci=ci, bits=bb, PC=PC, MC=MC, xiC=xiC, Qlo=Qlo, Qhi=Qhi, h=h, off=off_cl)
                cand_l.append(Lk)
            else:
                cbits = None
            Lall = torch.cat(cand_l, 1)
            nch = Lall.shape[1]
            idx = torch.arange(nch, device=dev)[None]
            if force_ch is not None:
                Lall = torch.where(idx == force_ch[:, None].to(dev), torch.zeros_like(Lall), torch.full_like(Lall, -math.inf))
            Lall = torch.where(drawn_p[:, None], Lall, torch.where(idx == 0, 0.0, -math.inf).to(dd))
            if not bool(torch.isfinite(torch.softmax(Lall, -1)).all()):
                bad = (~torch.isfinite(torch.softmax(Lall, -1)).all(1)).nonzero().flatten()
                raise RuntimeError(f'nonfinite channel logits split {j} rows {bad[:8].tolist()} {Lall[bad[:2]].tolist()}')
            ch = torch.multinomial(torch.softmax(Lall, -1), 1, generator=gen_ch)[:, 0]
            is_plain = drawn_p & (ch == 0)
            is_pair = drawn_p & (ch >= 1) & (ch <= I)
            if comp is not None:
                is_swap = drawn_p & (ch > I) & (ch <= 2 * I)
                is_comp = drawn_p & (ch == 2 * I + 1)
            else:
                is_swap = torch.zeros_like(act); is_comp = torch.zeros_like(act)
            if clus is not None:
                is_cl = drawn_p & (ch >= clus['off'])
                is_swap = is_swap & ~is_cl; is_comp = is_comp & ~is_cl
            else:
                is_cl = torch.zeros_like(act)
            code = torch.where(is_plain, 0, torch.where(is_pair, 1, torch.where(is_swap, 2, torch.where(is_cl, 4, 3))))
            stats['channel'][:, j] = torch.where(drawn_p, code, stats['channel'][:, j])
            # ---- plain draws (pret31)
            if bool(is_plain.any()):
                ip = is_plain.nonzero().flatten()
                zp = zpres[ip]
                hpm = zp if self.z_mode == 'c2f_all' else (zp & (last & var_dep)[ip])
                mpm = zp & ~hpm
                okx = torch.ones(len(ip), dtype=torch.bool, device=dev)
                span = (kap[ip] * (kap[ip] + 2 * loj[ip])).clamp_min(0)
                w_ = brc.mass_window(kap[ip].clamp_min(0), loj[ip], Aj[ip])
                above = torch.zeros(len(ip), dtype=dd, device=dev)
                up = torch.where(zp, torch.zeros_like(span), kap[ip] * (kap[ip] + 2 * m[ip, dep[ip]]))
                zmol = torch.zeros(len(ip), dtype=dd, device=dev)
                if bool(hpm.any()):
                    iz = ip[hpm]
                    xs, _, _, okk = self.xi_head.sample_xi(g[iz], loj[iz] - Aj[iz], loj[iz] + kap[iz].clamp_min(0) - Aj[iz], generator=gen_x)
                    Mh = Aj[iz] + xs
                    ab = (Mh - loj[iz]) * (Mh + loj[iz])
                    above[hpm] = ab; up[hpm] = span[hpm] - ab; okx[hpm] = okk
                if bool(mpm.any()):
                    im_ = ip[mpm]
                    zsd = mol_sample(*mol_split(self.head_z(g[im_]), self.components), generator=gen_x).double()
                    zraw = zsd * self.scale[0].double() + self.loc[0].double()
                    ab, upm = brc.coord_to_above_up(zraw, {k_: v_[mpm] for k_, v_ in w_.items()})
                    above[mpm] = ab; up[mpm] = upm; zmol[mpm] = zraw
                    okx[mpm] = w_['feasible'][mpm] & torch.isfinite(ab) & (ab > 0) & (upm > 0)
                Mn = torch.where(zp, (loj[ip].square() + above.clamp_min(0)).sqrt(), m[ip, dep[ip]])
                Es, pss = brc.two_body(Mu[ip], mj[ip], up.clamp_min(0))
                zc, zok = brc.above_up_to_coord(above, up, w_, hpm)
                zc = torch.where(mpm, zmol, zc); zok = torch.where(mpm, torch.ones_like(zok), zok)
                zsj = torch.where(zp, self.std_z(zc), torch.full_like(zc, az))
                Y = (4 * Ek[ip] * pss / G.LAM).clamp_min(G.TINY)
                csj = mol_sample(*mol_split(self.head_c(self.c_input(g[ip], zsj, torch.log(Y))), self.components), generator=gen_x).double()
                u = brc.u_from_tlin(csj * self.scale[1].double() + self.loc[1].double(), Y)
                pool = self._pool_sample(g[ip], tokens[ip], p[ip], Lj[ip], Bj[ip], j, mask[ip])
                if self.phi_flow_on:
                    raw_, alpha_ = self.flow_raw(g[ip], zsj, csj, ref[ip], refw[ip], pool)
                    ph = flow30.sample(raw_, alpha_, self.flow_K, self.flow_L, gen_x)
                    exh = torch.zeros(len(ip), dtype=torch.bool, device=dev)
                else:
                    ph, exh = vm_mix_sample(*self.phi_params(g[ip], zsj, csj, ref[ip], refw[ip], pool), gen_x)
                stats['vm_exhausted'][ip] += exh.long()
                E[ip] = Es; ps[ip] = pss; nb[ip] = direction_from_mercator(u, ph); Mnext[ip] = Mn
                fail[ip] = ~okx | (zp & ~zok) | ~(pss > 0) | ~torch.isfinite(u)
                for kind_, bad_ in ((1, ~okx), (2, zp & ~zok), (3, ~(pss > 0)), (4, ~torch.isfinite(u))):
                    mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[ip] = bad_; note(mk, kind_, j)
            # ---- partner draws
            if bool(is_pair.any()):
                sel = (is_pair[pairs['bi']] & (ch[pairs['bi']] - 1 == pairs['ii'])).nonzero().flatten()
                bi, ii = pairs['bi'][sel], pairs['ii'][sel]
                Q, yE, psi, exh, okq = self._draw_pair(pairs['h'][sel], pairs['Qlo'][sel], pairs['Qhi'][sel], fixedE[bi], gen_x)
                stats['vm_exhausted'][bi] += exh.long()
                dec = pdc.partner_decode(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi], fixedE[bi], Q + m[bi, ii] + mj[bi], yE, psi)
                q = torch.einsum('nxy,ny->nx', Lj[bi], dec['pj'])
                v = torch.einsum('nyx,ny->nx', Bj[bi], q[:, 1:])
                E[bi] = dec['E']; ps[bi] = dec['p']; nb[bi] = v / v.norm(dim=-1).clamp_min(G.TINY)[:, None]
                Mnext[bi] = torch.where(fixedE[bi], m[bi, dep[bi]], (loj[bi].square() + dec['above'].clamp_min(0)).sqrt())
                fail[bi] = ~dec['ok'] | ~okq
                for kind_, bad_ in ((5, ~dec['ok']), (6, ~okq)):
                    mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[bi] = bad_; note(mk, kind_, j)
                stats['partner'][bi, j] = ii
                stats['win_lo'][bi, j] = dec['m_lo']; stats['win_hi'][bi, j] = dec['m_hi']
            # ---- cluster-partner draws
            if bool(is_cl.any()):
                sel = (is_cl[clus['bi']] & (ch[clus['bi']] - clus['off'] == clus['ci'])).nonzero().flatten()
                bi = clus['bi'][sel]
                Q, yE, psi, exh, okq = self._draw_pair(clus['h'][sel], clus['Qlo'][sel], clus['Qhi'][sel], fixedE[bi], gen_x)
                stats['vm_exhausted'][bi] += exh.long()
                dec = G31.cluster_decode(Ru[bi], Mu[bi], clus['PC'][sel], clus['MC'][sel], clus['xiC'][sel], mj[bi], loj[bi], fixedE[bi],
                                         Q, yE, psi)
                q = torch.einsum('nxy,ny->nx', Lj[bi], dec['pj'])
                v = torch.einsum('nyx,ny->nx', Bj[bi], q[:, 1:])
                E[bi] = dec['E']; ps[bi] = dec['p']; nb[bi] = v / v.norm(dim=-1).clamp_min(G.TINY)[:, None]
                Mnext[bi] = torch.where(fixedE[bi], m[bi, dep[bi]], (loj[bi].square() + dec['above'].clamp_min(0)).sqrt())
                fail[bi] = ~dec['ok'] | ~okq
                for kind_, bad_ in ((11, ~dec['ok']), (12, ~okq)):
                    mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[bi] = bad_; note(mk, kind_, j)
                stats['partner'][bi, j] = -3
                stats['cluster_bits'][bi, j] = clus['bits'][sel]
                stats['win_lo'][bi, j] = dec['m_lo']; stats['win_hi'][bi, j] = dec['m_hi']
            # ---- emit slot j and the recoil (plain, partner and forced rows)
            em = forced | is_plain | is_pair | is_cl
            if bool(em.any()):
                pj, rec = G.emit(Lb, Bj, Mu, mj, Mnext, E, ps, nb)
                p[:, j] = torch.where(em[:, None], pj, p[:, j])
                p[r, dep] = torch.where((em & last)[:, None], rec, p[r, dep])
                above = (Mnext - loj) * (Mnext + loj)
                span = (kap * (kap + 2 * loj)).clamp_min(0)
                zc, _ = brc.above_up_to_coord(above, span - above, brc.mass_window(kap.clamp_min(0), loj, Aj), zpres)
                u_, ph_ = mercator_from_direction(nb)
                Y = (4 * Ek * ps / G.LAM).clamp_min(G.TINY)
                feat = torch.stack((torch.where(zpres, self.std_z(zc), torch.full_like(zc, az)), self.std_c(G.tcode(u_, Y)),
                                    zpres.to(dd), torch.ones_like(zc)), -1).to(self.dt)
                prev = torch.where(em[:, None], feat, prev)
                prevphi = torch.where(em, ph_ - refp, prevphi)
                bad = em & (fail | ~torch.isfinite(pj).all(1) | ~torch.isfinite(rec).all(1) | (~last & ~(Mnext > 1e-9)))
                note(em & (~torch.isfinite(pj).all(1) | ~torch.isfinite(rec).all(1)), 7, j)
                note(em & ~last & ~(Mnext > 1e-9), 8, j)
                R = torch.where((em & ~bad)[:, None], rec, R)
                Mc = torch.where(em & ~bad, Mnext, Mc)
                stats['fail'] |= bad
                done = done | bad
                if j > 0:
                    Qn, _ = G.pair_excess(p[:, j:j + 1], p[:, :j], m[:, j:j + 1], m[:, :j])
                    upd = em[:, None] & mask[:, :j]
                    Qmat[:, j, :j] = torch.where(upd, Qn, Qmat[:, j, :j])
                    Qmat[:, :j, j] = torch.where(upd, Qn, Qmat[:, :j, j])
                if self.clusters and self.cluster_rule in ('online', 'onlineX') and j >= 1:
                    cb_ = torch.cat((torch.ones(B, j, dtype=torch.int64, device=dev) << jj[:j], onodes[:, 1:j]), 1)
                    cv_ = torch.cat((mask[:, :j], onodes[:, 1:j] != 0), 1)
                    PC_ = G31.cluster_p4(p, cb_)
                    SC_ = torch.einsum('bkm,bm->bk', G31.bits_to_mask(cb_, M).to(dd), m)
                    d_ = G31.merge_distance(PC_, pdc.mass_of(PC_), SC_, p[:, j:j + 1], m[:, j:j + 1], m[:, j:j + 1],
                                            'merge' if self.cluster_rule == 'online' else 'excess')
                    d_ = torch.where(cv_, d_, torch.full_like(d_, math.inf))
                    kk_ = d_.argmin(1)
                    okn = em & mask[:, j] & torch.isfinite(d_.min(1).values)
                    nb_ = cb_[r, kk_] | (torch.ones(B, dtype=torch.int64, device=dev) << j)
                    onodes[:, j] = torch.where(okn, nb_, onodes[:, j])
            # ---- tail channels complete the event
            if comp is not None and bool((is_swap | is_comp).any()):
                self._emit_tail(is_swap, is_comp, ch, I, swaps, comp, g, p, Ru, Mu, Ek, refp, refr, m, n, kmag, Ptot, stats, gen_x, j)
                done = done | is_swap | is_comp
            # ======== T split j for switched rows
            inT = inT & ~stats['fail']
            if bool(inT.any()):
                iT = inT.nonzero().flatten()
                o = self._T_split(iT, j, g, tokens, sig, p, m, mask, n, Sm, TT, MTT, XT, Mu, Ek, kmag, Ptot, Qmat, cbits, gen_x, gen_ch, stats, note)
                lastT = o['last']
                p[iT, j] = o['pj']
                if bool(lastT.any()):
                    il = iT[lastT]
                    p[il, n[il] - 2] = o['pb'][lastT]
                nl = ~lastT & o['ok']
                if bool(nl.any()):
                    i2 = iT[nl]
                    TT[i2] = o['Tn'][nl]; MTT[i2] = o['MTn'][nl]; XT[i2] = o['Xn'][nl]
                    # GRU bookkeeping: re-encode p_j in the PLAIN chart of split j (teacher-forcing formulas)
                    q = torch.einsum('nxy,ny->nx', Lj[i2], p[i2, j])
                    v = torch.einsum('nyx,ny->nx', Bj[i2], q[:, 1:])
                    pn = v.norm(dim=-1)
                    span = (kap[i2] * (kap[i2] + 2 * loj[i2])).clamp_min(0)
                    up = 2 * Mu[i2] * pn.square() / (q[:, 0] + mj[i2]).clamp_min(G.TINY)
                    zc, _ = brc.above_up_to_coord(span - up, up, brc.mass_window(kap[i2].clamp_min(0), loj[i2], Aj[i2]),
                                                  torch.ones_like(pn, dtype=torch.bool))
                    u_, ph_ = mercator_from_direction(v / pn.clamp_min(G.TINY)[:, None])
                    Y = (4 * Ek[i2] * pn / G.LAM).clamp_min(G.TINY)
                    feat = torch.stack((self.std_z(zc), self.std_c(G.tcode(u_, Y)), torch.ones_like(zc), torch.ones_like(zc)), -1).to(self.dt)
                    prev[i2] = feat
                    prevphi[i2] = ph_ - refp[i2]
                    R[i2] = R[i2] - p[i2, j]
                    Mc[i2] = pdc.mass_of(R[i2])
                    Qn, _ = G.pair_excess(p[i2, j:j + 1], p[i2, :j], m[i2, j:j + 1], m[i2, :j])
                    Qmat[i2, j, :j] = torch.where(mask[i2, :j], Qn, Qmat[i2, j, :j])
                    Qmat[i2, :j, j] = torch.where(mask[i2, :j], Qn, Qmat[i2, :j, j])
                badT = torch.zeros(B, dtype=torch.bool, device=dev); badT[iT] = ~o['ok']
                stats['fail'] |= badT
                done = done | badT
                fin = torch.zeros(B, dtype=torch.bool, device=dev); fin[iT] = lastT
                done = done | fin
            if stop_after:
                done = done | (drawn & (j >= PJ) & (PJ >= 0))
        stats.pop('_note')
        p = p.masked_fill(~mask[..., None], 0)
        return p, stats

    # ------------------------------------------------------------------------------------------------ T split draw
    def _T_split(self, iT, j, g, tokens, sig, p, m, mask, n, Sm, TT, MTT, XT, Mu, Ek, kmag, Ptot, Qmat, cbits, gen_x, gen_ch,
                 stats, note):
        """One T split for rows iT at split j: exact per-split mixture over {plain-T, partner i < j, cluster C, (last) partner /
        cluster of b}; returns the emission(s), the next T state and ok (fail-closed, counted)."""
        dev = p.device
        dd = torch.float64
        N = len(iT)
        M = mask.shape[1]
        jj = torch.arange(M, device=dev)
        nT = n[iT]
        last = nT - 3 == j
        b_slot = nT - 2
        Tj, MJ, XJ = TT[iT], MTT[iT], XT[iT]
        mj = m[iT, j]
        mb = m[iT, b_slot]
        S1 = Sm[iT, j + 1]
        loT = torch.where(last, mb, S1)
        LT, BT = brc.inverse_boost_matrix(Tj, MJ), brc.frame(Tj, MJ)
        EkT = G.kdot(kmag[iT], Tj) / MJ
        refpT, refrT = G.ref_dir(LT, BT, Ptot[iT])
        cnt = nT - 1 - j
        gT = g[iT]
        hT = self._tp_h(gT, tokens[iT, j], G32.tp_features(XJ, MJ, EkT, cnt, last, Mu[iT], G32.ref_w(refrT), refrT))
        poolT = self._safe(self._pool_sample(gT, tokens[iT], p[iT], LT, BT, j, mask[iT]))
        cands = [torch.where(XJ > 0, self.ptr0_T(hT)[:, 0].double(), torch.full_like(XJ, -math.inf))[:, None]]
        info = []
        # partners: a-side (emitted j) for every i < j, b-side (emitted b) at the last split
        for side in ((False, True) if self.b_side else (False,)):
            Ls = torch.full((N, j), -math.inf, dtype=dd, device=dev)
            rows_ok = last if side else torch.ones_like(last)
            pr = (jj[None, :j] < j) & mask[iT, :j] & rows_ok[:, None]
            bi, ii = pr.nonzero(as_tuple=True)
            pinfo = None
            if len(bi):
                e_ = torch.where(torch.full_like(bi, side, dtype=torch.bool), b_slot[bi], torch.full_like(bi, j))
                fE = last[bi] | side
                lo_ = torch.where(torch.full_like(bi, side, dtype=torch.bool), mj[bi], loT[bi])
                me = m[iT[bi], e_]
                gm = pdc.partner_geometry(Tj[bi], MJ[bi], p[iT[bi], ii], m[iT[bi], ii], me, lo_, fE)
                thr = m[iT[bi], ii] + me
                Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)
                Qmin = Qmat[iT[bi], ii, :j].masked_fill(jj[None, :j] == ii[:, None], math.inf).amin(1)
                Gf = G.pair_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], me, MJ[bi],
                                     XJ[bi], fE, float(side), 0.0, (e_ - ii).to(dd), Qmin, m[iT[bi], ii] > 0, me > 0)
                Gf = torch.cat((Gf, G32.tx_features(last[bi], torch.full_like(last[bi], side), cnt[bi], XJ[bi], MJ[bi], Mu[iT[bi]])), -1)
                win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
                h = self._pair_h_T(gT[bi], sig[iT[bi], ii], sig[iT[bi], e_], Gf)
                Ls[bi, ii] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                pinfo = dict(bi=bi, ii=ii, e=e_, fE=fE, lo=lo_, me=me, Qlo=Qlo, Qhi=Qhi, h=h, side=side)
            cands.append(Ls)
            info.append(('p', pinfo, j))
        Kc = 0
        if self.clusters and j >= 2 and cbits is not None:
            cb = cbits[iT]
            Kc = cb.shape[1]
            for side in ((False, True) if self.b_side else (False,)):
                Lk = torch.full((N, Kc), -math.inf, dtype=dd, device=dev)
                rows_ok = last if side else torch.ones_like(last)
                bi, ci = (rows_ok[:, None] & (cb != 0)).nonzero(as_tuple=True)
                kinfo = None
                if len(bi):
                    bb = cb[bi, ci]
                    e_ = torch.where(torch.full_like(bi, side, dtype=torch.bool), b_slot[bi], torch.full_like(bi, j))
                    fE = last[bi] | side
                    lo_ = torch.where(torch.full_like(bi, side, dtype=torch.bool), mj[bi], loT[bi])
                    me = m[iT[bi], e_]
                    PC, MC, xiC = (x[:, 0] for x in G31.cluster_state(p[iT[bi]], m[iT[bi]], bb[:, None]))
                    wnd = G31.cluster_window(Tj[bi], MJ[bi], PC, MC, xiC, me, lo_, fE)
                    gm = wnd['g']
                    Qlo, Qhi = wnd['xi_lo'], wnd['xi_hi']
                    size = G31.popcount(bb, M)
                    top = torch.where(G31.bits_to_mask(bb, M), jj[None], torch.full((len(bb), M), -1, device=dev)).amax(1)
                    Gf = G31.cluster_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], me,
                                              MJ[bi], XJ[bi], fE, (e_ - top).to(dd), size, xiC, MC)
                    Gf = torch.cat((Gf, G32.tx_features(last[bi], torch.full_like(last[bi], side), cnt[bi], XJ[bi], MJ[bi], Mu[iT[bi]])), -1)
                    win = G31.window_valid(gm['w'], Qlo, Qhi)
                    h = self._pair_h_clT(gT[bi], self.sig_cluster(sig[iT[bi]], bb), sig[iT[bi], e_], Gf)
                    Lk[bi, ci] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                    kinfo = dict(bi=bi, ci=ci, bits=bb, e=e_, fE=fE, lo=lo_, me=me, PC=PC, MC=MC, xiC=xiC, Qlo=Qlo, Qhi=Qhi, h=h, side=side)
                cands.append(Lk)
                info.append(('k', kinfo, Kc))
        Lall = torch.cat(cands, 1)
        ok_rows = torch.isfinite(Lall).any(1)
        Lall = torch.where(ok_rows[:, None], Lall, torch.where(torch.arange(Lall.shape[1], device=dev)[None] == 0, 0.0, -math.inf).to(dd))
        ch = torch.multinomial(torch.softmax(Lall, -1), 1, generator=gen_ch)[:, 0]
        pj = torch.zeros(N, 4, dtype=dd, device=dev); pb = torch.zeros(N, 4, dtype=dd, device=dev)
        Tn = torch.zeros(N, 4, dtype=dd, device=dev); MTn = torch.ones(N, dtype=dd, device=dev); Xn = torch.zeros(N, dtype=dd, device=dev)
        ok = ok_rows.clone()
        code = torch.full((N,), 5, dtype=torch.long, device=dev)
        # ---- plain-T
        ip = (ch == 0).nonzero().flatten()
        if len(ip):
            lst = last[ip]
            xi = torch.zeros(len(ip), dtype=dd, device=dev)
            okx = torch.ones(len(ip), dtype=torch.bool, device=dev)
            fr = ~lst
            if bool(fr.any()):
                xs, _, _, okk = self.t_head.sample_xi(hT[ip][fr], torch.zeros_like(XJ[ip][fr]), XJ[ip][fr].clamp_max(G.QMAX), generator=gen_x)
                xi[fr] = xs; okx[fr] = okk
            Mn_ = torch.where(lst, mb[ip], loT[ip] + xi)
            up = torch.where(lst, torch.zeros_like(xi), (XJ[ip] - xi).clamp_min(0) * (MJ[ip] - mj[ip] + Mn_))
            Es, pss = brc.two_body(MJ[ip], mj[ip], up)
            psl = G32.pstar_room(MJ[ip], mj[ip], mb[ip], XJ[ip])
            El = ((MJ[ip] - mb[ip]) * (MJ[ip] + mb[ip]) + mj[ip].square()) / (2 * MJ[ip])
            Es = torch.where(lst, El, Es); pss = torch.where(lst, psl, pss)
            Y = (4 * EkT[ip] * pss / G.LAM).clamp_min(G.TINY)
            qf = qfeat(xi, torch.zeros_like(xi), XJ[ip])
            ex = torch.stack((torch.where(lst, torch.zeros_like(xi), qf[:, 0]),
                              torch.where(lst, torch.zeros_like(xi), (xi / XJ[ip].clamp_min(1e-12)).clamp(0, 1)), lst.to(dd)), -1)
            u, ph, _, exh = self._tdir_draw(hT[ip], torch.where(lst, 2, 1), torch.log(Y), refpT[ip], refrT[ip], ex, poolT[ip], gen_x)
            stats['vm_exhausted'][iT[ip]] += exh.long()
            nbv = direction_from_mercator(u, ph)
            a_, rec = G32.emit_T(Tj[ip], MJ[ip], mj[ip], Mn_, Es, pss, nbv)
            pj[ip] = a_
            pb[ip] = torch.where(lst[:, None], rec, pb[ip])
            Tn[ip] = rec; MTn[ip] = Mn_; Xn[ip] = xi
            okd = okx & (pss > 0) & torch.isfinite(u) & torch.isfinite(a_).all(-1) & torch.isfinite(rec).all(-1) & \
                (lst | ~G32.collapsed(Mn_, rec, Mu[iT[ip]]))
            ok[ip] = ok[ip] & okd
            for kind_, bad_ in ((16, ~okx), (17, okx & ~okd)):
                mk = torch.zeros(len(stats['fail']), dtype=torch.bool, device=dev); mk[iT[ip]] = bad_; note(mk, kind_, j)
        # ---- partner / cluster channels
        off = 1
        for kind, inf_, width in info:
            Wd = width if kind == 'p' else width
            sel_rows = (ch >= off) & (ch < off + Wd)
            if inf_ is not None and bool(sel_rows.any()):
                if kind == 'p':
                    s_ = (sel_rows[inf_['bi']] & (ch[inf_['bi']] - off == inf_['ii'])).nonzero().flatten()
                else:
                    s_ = (sel_rows[inf_['bi']] & (ch[inf_['bi']] - off == inf_['ci'])).nonzero().flatten()
                bi = inf_['bi'][s_]
                side = inf_['side']
                Q, yE, psi, exh, okq = self._draw_pair(inf_['h'][s_], inf_['Qlo'][s_], inf_['Qhi'][s_], inf_['fE'][s_], gen_x)
                stats['vm_exhausted'][iT[bi]] += exh.long()
                me, lo_, fE = inf_['me'][s_], inf_['lo'][s_], inf_['fE'][s_]
                if kind == 'p':
                    ii = inf_['ii'][s_]
                    dec = pdc.partner_decode(Tj[bi], MJ[bi], p[iT[bi], ii], m[iT[bi], ii], me, lo_, fE, Q + m[iT[bi], ii] + me, yE, psi)
                    code[bi] = 8 if side else 6
                    stats['partner'][iT[bi], torch.where(torch.full_like(bi, side, dtype=torch.bool), b_slot[bi], torch.full_like(bi, j))] = ii
                else:
                    dec = G31.cluster_decode(Tj[bi], MJ[bi], inf_['PC'][s_], inf_['MC'][s_], inf_['xiC'][s_], me, lo_, fE, Q, yE, psi)
                    code[bi] = 9 if side else 7
                    e_slot = torch.where(torch.full_like(bi, side, dtype=torch.bool), b_slot[bi], torch.full_like(bi, j))
                    stats['partner'][iT[bi], e_slot] = -3
                    stats['cluster_bits'][iT[bi], e_slot] = inf_['bits'][s_]
                q = torch.einsum('nxy,ny->nx', LT[bi], dec['pj'])
                v = torch.einsum('nyx,ny->nx', BT[bi], q[:, 1:])
                nbv = v / v.norm(dim=-1).clamp_min(G.TINY)[:, None]
                lst = last[bi]
                Mn_ = torch.where(lst | torch.full_like(lst, side), torch.where(torch.full_like(lst, side), mj[bi], mb[bi]),
                                  (lo_.square() + dec['above'].clamp_min(0)).sqrt())
                a_, rec = G32.emit_T(Tj[bi], MJ[bi], me, Mn_, dec['E'], dec['p'], nbv)
                if side:            # emitted b; the recoil is a (slot j)
                    pj[bi] = rec; pb[bi] = a_
                else:
                    pj[bi] = a_; pb[bi] = torch.where(lst[:, None], rec, pb[bi])
                    Tn[bi] = rec; MTn[bi] = Mn_
                    Xn[bi] = torch.where(lst, torch.zeros_like(Mn_), dec['above'].clamp_min(0) / (Mn_ + lo_).clamp_min(G.TINY))
                okd = dec['ok'] & okq & torch.isfinite(a_).all(-1) & torch.isfinite(rec).all(-1) & \
                    (lst | torch.full_like(lst, side) | ~G32.collapsed(Mn_, rec, Mu[iT[bi]]))
                ok[bi] = ok[bi] & okd
                kd = 20 if side else (18 if kind == 'p' else 19)
                mk = torch.zeros(len(stats['fail']), dtype=torch.bool, device=dev); mk[iT[bi]] = ~okd; note(mk, kd, j)
                stats['win_lo'][iT[bi], j] = dec['m_lo']; stats['win_hi'][iT[bi], j] = dec['m_hi']
            off += Wd
        stats['channel'][iT, j] = code
        stats['channel'][iT[last], b_slot[last]] = code[last]
        return dict(pj=pj, pb=pb, Tn=Tn, MTn=MTn, Xn=Xn, ok=ok, last=last)
