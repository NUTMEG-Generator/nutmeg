"""Test 51 (4 Nov 2026): the M0fRgEW model (pret50: M0f + recoil + physical-budget frame + lepton-W GRU inputs) + the
two-reference (TR) emission channel (tr51). Config M0fRgEWT.

At every split j >= 2 the channel mixture gains the TR candidates (a, B = a u C) of tr51 (prefix-only, deterministic). A TR
emission draws, in order: the recoil mass M' with the plain channel's own M' density (same heads, so the TR channel adds no
second M' model), xi_in = m(j + a) - m_j - m_a with the shared location-free pair head q_head (the same physics as a
partner's pair line), xi_out = excess of j u B over all constituents with a new head qout_head (same class) conditioned on
xi_in, and a mirror bit. Router logit ptr_tr (new; weight zero, bias TR_BIAS0, so the channel starts nearly switched off).
The conditioning h = pair_net(pair_in_tr([g, sig_a, sig_C, sig_j, tr51.features])) uses prefix-only features; the heads see
the drawn energy through tr_e (zero-initialised) and xi_in through tr_o (zero-initialised).
Exact likelihood: the per-split log-sum-exp over all channels (plain, partners, tails, clusters, TR); every TR channel is a
normalised density of p_j on its chart (tr51 docstring). The complete-component warm-up (aux) term covers TR components.
Implementation: pret31's own nll / sample with the pret50 patches plus three TR patches (patch33, exact anchors).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import pret31 as P31
import pret50 as P50
import geom29 as G
import geom31 as G31
import tr51
from pret31 import qfeat, N_QF, mol_sample, mol_split
from c2f30 import C2FHead
from pdc29 import brc, mass_of
from patch33 import patched

TR_BIAS0 = -7.0


def _members(C, M):
    """Indices of the lowest and highest members of pair bitmasks C [N] -> (u, v) [N]."""
    mk = G31.bits_to_mask(C, M)
    ar = torch.arange(M, device=C.device)
    u = torch.where(mk, ar, torch.full_like(ar, M)).amin(1)
    v = torch.where(mk, ar, torch.full_like(ar, -1)).amax(1)
    return u, v


class PRET(P50.PRET):
    def __init__(self, context_width, capacity, n_modes, *, tr=True, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        assert self.partners and self.clusters, 'Test 51 TR channel needs partners and clusters'
        H = self.pair_in.out_features
        gru = self.gru.hidden_size
        Wd = self.sig.out_features
        self.pair_in_tr = nn.Linear(gru + 3 * Wd + tr51.N_TR, H)
        self.ptr_tr = nn.Linear(H, 1)
        self.tr_e = nn.Linear(4, H)
        self.tr_o = nn.Linear(N_QF, H)
        self.tr_bit = nn.Linear(H, 1)
        self.qout_head = C2FHead(H, K=32, D=3, s=1e-3, xi_min=0.0, xi_max=G.QMAX, hidden=int(kw.get('q_hidden', 384)),
                                 edge_features=self.c2f_v2, overlap_offset=self.c2f_v2)
        with torch.no_grad():
            self.ptr_tr.weight.zero_(); self.ptr_tr.bias.fill_(TR_BIAS0)
            for lin in (self.tr_e, self.tr_o, self.tr_bit):
                lin.weight.zero_(); lin.bias.zero_()
        self.tr = True
        tr51.ENABLED = True

    # ------------------------------------------------------------------------------------------- shared pieces
    def _tr_h(self, g, sig, b, a, C, j_idx, Fe):
        """Conditioning of TR candidates: g [N, H_gru] (the split's GRU state), sig [B, M, W], rows b, inner a, pair C,
        emitted slot j_idx, features Fe [N, N_TR]."""
        u, v = _members(C, sig.shape[1])
        sig_C = 0.5 * (sig[b, u] + sig[b, v])                    # geom31 member mean of a pair
        x = torch.cat((g, sig[b, a], sig_C, sig[b, j_idx], Fe.to(self.dt)), -1)
        return self.pair_net(self.pair_in_tr(x))

    def _tr_fE(self, E, p, ilo, ihi):
        return torch.stack((torch.log(E.clamp_min(1e-9)) / 5, torch.log(p.clamp_min(1e-9)) / 5,
                            torch.log((ihi - ilo).clamp_min(1e-9)) / 5, torch.asinh(ilo.clamp_min(0) / G.S_GRID) / G.U_Q), -1)

    def _tr_logf(self, h, E, p, xi, ilo, ihi, xo, olo, ohi, bit):
        h1 = h + self.tr_e(self._tr_fE(E, p, ilo, ihi).to(self.dt))
        li, v1 = self.q_head.log_prob_xi(h1, xi, ilo, ihi.clamp_max(G.QMAX))
        h2 = h1 + self.tr_o(qfeat(xi, ilo, ihi).to(self.dt))
        lo_, v2 = self.qout_head.log_prob_xi(h2, xo, olo, ohi.clamp_max(G.QMAX))
        z = self.tr_bit(h2)[:, 0].double()
        lb = torch.where(bit == 1, F.logsigmoid(z), F.logsigmoid(-z))
        ok = v1 & v2
        return torch.where(ok, li.double() + lo_.double() + lb, torch.full_like(lb, -math.inf)), ok

    # ------------------------------------------------------------------------------------------- teacher forcing
    def _tr_block(self, Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act):
        if 'r2b' not in geo:
            raise KeyError("Test 51: the geometry lacks the TR entries (tr51.install_geometry(GF) / tr51.ENABLED in cfg33)")
        B, M = act.shape
        Kt = int(geo['r2K'])
        if Kt == 0:
            return Lg, Gg, auxsum
        dd = torch.float64
        Lt = torch.full((B, M, Kt), -math.inf, dtype=dd, device=g.device); Gt = Lt.clone()
        tb, tj = geo['r2b'], geo['r2j']
        v = geo['r2pok'] & ok[tb, tj] & act[tb, tj]
        if bool(v.any()):
            b_, j_, c_ = tb[v], tj[v], geo['r2c'][v]
            h = self._tr_h(g[b_, j_], sig, b_, geo['r2a'][v], geo['r2C'][v], j_, geo['r2G'][v])
            lg_ptr = self.ptr_tr(h)[:, 0].double()
            lt, _ = self._tr_logf(h, geo['r2E'][v], geo['r2p'][v], geo['r2Xi'][v], geo['r2XiLo'][v], geo['r2XiHi'][v],
                                  geo['r2Xo'][v], geo['r2XoLo'][v], geo['r2XoHi'][v], geo['r2bit'][v])
            lM = torch.where(zpres[b_, j_], lxi[b_, j_], torch.zeros_like(lt))
            lgg = torch.where(geo['r2data_ok'][v], lM + lt - geo['r2logrho'][v], torch.full_like(lt, -math.inf))
            lgg = torch.where(torch.isnan(lgg), torch.full_like(lgg, -math.inf), lgg)
            Lt[b_, j_, c_] = lg_ptr
            Gt[b_, j_, c_] = lgg
            auxsum = auxsum.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            if self._x50_dbg is not None:
                self._x50_dbg['tr_tf'] = dict(b=b_, j=j_, a=geo['r2a'][v], C=geo['r2C'][v], logit=lg_ptr.detach(), G=geo['r2G'][v])
        return torch.cat((Lg, Lt), -1), torch.cat((Gg, Gt), -1), auxsum

    # ------------------------------------------------------------------------------------------- sampler
    def _tr_cand_smp(self, cand, g, p, m, mask, j, drawn, act, Ru, Mu, sig, mj, n):
        if j < 2:
            return None
        B, M = mask.shape
        a, C = tr51.candidates_at(p.double(), m.double(), mask, j)
        KT = a.shape[1]
        off = sum(c_.shape[1] for c_ in cand)
        L = torch.full((B, KT), -math.inf, dtype=torch.float64, device=p.device)
        rows = act if self._x50_dbg is not None else drawn          # checks also see prefix-forced rows (logits masked later)
        valid = (a >= 0) & rows[:, None] & (j <= n - 2)[:, None]
        bi, ci = valid.nonzero(as_tuple=True)
        if len(bi) == 0:
            cand.append(L)
            return dict(off=off, KT=KT, bi=bi)
        aa, CC = a[bi, ci], C[bi, ci]
        pa = p[bi, aa].double()
        PB = G31.cluster_p4(p[bi].double(), CC[:, None])[:, 0] + pa
        ma = m[bi, aa].double()
        SB = torch.einsum('nm,nm->n', G31.bits_to_mask(CC, M).to(torch.float64), m[bi].double()) + ma
        MB = mass_of(PB)
        xiB = (MB - SB).clamp_min(0)
        f = tr51.frame(Ru[bi], Mu[bi], pa, PB)
        top = torch.maximum(aa, G31.bits_to_mask(CC, M).to(torch.long).mul(torch.arange(M, device=p.device)).amax(1))
        Fe = tr51.features(f, Mu[bi], mj[bi], ma, MB, xiB, (j - top).to(torch.float64))
        h = self._tr_h(g[bi], sig, bi, aa, CC, torch.full_like(bi, j), Fe)
        logit = self.ptr_tr(h)[:, 0].double()
        pok = tr51.prefix_ok(f)
        L[bi, ci] = torch.where(pok, logit, torch.full_like(logit, -math.inf))
        cand.append(L)
        if self._x50_dbg is not None:
            self._x50_dbg.setdefault('tr_smp', []).append(dict(j=j, b=bi[pok], a=aa[pok], C=CC[pok], logit=logit[pok].detach(), G=Fe[pok]))
        return dict(off=off, KT=KT, bi=bi, ci=ci, a=aa, C=CC, f=f, h=h, ma=ma, MB=MB, xiB=xiB)

    def _draw_Mprime(self, g, idx, zpres, last, var_dep, kap, loj, Aj, m, dep, gen_x):
        """The plain channel's recoil-mass draw (pret31.sample, plain branch) for rows idx; g = GRU states of those rows."""
        dev, dd = g.device, torch.float64
        zp = zpres[idx]
        hpm = zp if self.z_mode == 'c2f_all' else (zp & (last & var_dep)[idx])
        mpm = zp & ~hpm
        okx = torch.ones(len(idx), dtype=torch.bool, device=dev)
        span = (kap[idx] * (kap[idx] + 2 * loj[idx])).clamp_min(0)
        w_ = brc.mass_window(kap[idx].clamp_min(0), loj[idx], Aj[idx])
        above = torch.zeros(len(idx), dtype=dd, device=dev)
        up = torch.where(zp, torch.zeros_like(span), kap[idx] * (kap[idx] + 2 * m[idx, dep[idx]]))
        if bool(hpm.any()):
            iz = idx[hpm]
            xs, _, _, okk = self.xi_head.sample_xi(g[hpm], loj[iz] - Aj[iz], loj[iz] + kap[iz].clamp_min(0) - Aj[iz], generator=gen_x)
            Mh = Aj[iz] + xs
            ab = (Mh - loj[iz]) * (Mh + loj[iz])
            above[hpm] = ab; up[hpm] = span[hpm] - ab; okx[hpm] = okk
        if bool(mpm.any()):
            zsd = mol_sample(*mol_split(self.head_z(g[mpm]), self.components), generator=gen_x).double()
            zraw = zsd * self.scale[0].double() + self.loc[0].double()
            ab, upm = brc.coord_to_above_up(zraw, {k_: v_[mpm] for k_, v_ in w_.items()})
            above[mpm] = ab; up[mpm] = upm
            okx[mpm] = w_['feasible'][mpm] & torch.isfinite(ab) & (ab > 0) & (upm > 0)
        Mn = torch.where(zp, (loj[idx].square() + above.clamp_min(0)).sqrt(), m[idx, dep[idx]])
        return Mn, up, okx

    def _tr_draw_smp(self, trs, is_tr, ch, g, zpres, last, var_dep, kap, loj, Aj, m, dep, Mu, mj, Bj, E, ps, nb, Mnext,
                     fail, note, j, gen_x, stats):
        B = len(is_tr)
        sel = (is_tr[trs['bi']] & (ch[trs['bi']] - trs['off'] == trs['ci'])).nonzero().flatten()
        if len(sel) == 0:
            return
        bi = trs['bi'][sel]
        dev = g.device
        Mn, up, okx = self._draw_Mprime(g[bi], bi, zpres, last, var_dep, kap, loj, Aj, m, dep, gen_x)
        Es, pss = brc.two_body(Mu[bi], mj[bi], up.clamp_min(0))
        f = {k: v[sel] for k, v in trs['f'].items()}
        h = trs['h'][sel]
        ma, MB, xiB = trs['ma'][sel], trs['MB'][sel], trs['xiB'][sel]
        mjb = mj[bi].double()
        ilo, ihi = tr51.windows_in(f, Es, pss, mjb, ma)
        h1 = h + self.tr_e(self._tr_fE(Es, pss, ilo, ihi).to(self.dt))
        xi, _, _, ok1 = self.q_head.sample_xi(h1, ilo, ihi.clamp_max(G.QMAX), generator=gen_x)
        xi = xi.double()
        x, _ = tr51.x_of_xi_in(f, Es, pss, mjb, ma, xi)
        olo, ohi = tr51.window_out(f, Es, pss, x, mjb, MB, xiB)
        h2 = h1 + self.tr_o(qfeat(xi, ilo, ihi).to(self.dt))
        xo, _, _, ok2 = self.qout_head.sample_xi(h2, olo, ohi.clamp_max(G.QMAX), generator=gen_x)
        xo = xo.double()
        z = self.tr_bit(h2)[:, 0].double()
        u = torch.rand(len(bi), generator=gen_x, device=dev, dtype=torch.float64)
        bit = (u < torch.sigmoid(z)).long()
        q, dq = tr51.decode(f, Es, pss, mjb, ma, MB, xiB, xi, xo, bit)
        v = torch.einsum('nyx,ny->nx', Bj[bi], q[:, 1:])
        E[bi] = Es; ps[bi] = pss; nb[bi] = v / v.norm(dim=-1).clamp_min(G.TINY)[:, None]; Mnext[bi] = Mn
        bad = ~okx | ~ok1 | ~ok2 | ~dq['ok'] | ~(pss > 0)
        fail[bi] = bad
        for kind_, bad_ in ((13, ~okx), (14, ~(ok1 & ok2)), (15, ~dq['ok'])):
            mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[bi] = bad_; note(mk, kind_, j)
        stats['partner'][bi, j] = trs['a'][sel]
        stats['cluster_bits'][bi, j] = trs['C'][sel]


FRAME_SMP = P50.FRAME_SMP
PRET.nll = patched(P31, P31.PRET, 'nll', [
    ('g, _ = self.gru(x)', 'g, _ = self._rec_gru_seq(x, geo)'),
    ("x = self.gru_inputs(tokens, s, zs, cs, zpres, act, geo['frame'], refw, geo['ref_rho'], phirel)",
     "x = self.gru_inputs(tokens, s, zs, cs, zpres, act, self._frame_tf(geo), refw, geo['ref_rho'], phirel)"),
    ('        lse_L = torch.logsumexp(Lg, -1)\n',
     '        Lg, Gg, auxsum = self._tr_block(Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act)\n'
     '        lse_L = torch.logsumexp(Lg, -1)\n')])
PRET._sample50 = torch.no_grad()(patched(P31, P31.PRET, 'sample', [
    ('h_, hidden = self.gru(x[:, None], hidden)',
     'h_, hidden = self._g50_step(x, hidden, p, j, mask, n, W, kmag, Mu - mj - Aj, chart)'),
    (FRAME_SMP, 'frame = self._frame_smp(' + FRAME_SMP[len('frame = '):] + ', Mu - mj - Aj)'),
    ('            Lall = torch.cat(cand, 1)\n',
     '            trs = self._tr_cand_smp(cand, g, p, m, mask, j, drawn, act, Ru, Mu, sig, mj, n)\n'
     '            Lall = torch.cat(cand, 1)\n'),
    ('            code = torch.where(is_plain, 0, torch.where(is_pair, 1, torch.where(is_swap, 2, torch.where(is_cl, 4, 3))))\n',
     '            is_tr = (drawn & (ch >= trs["off"])) if trs is not None else torch.zeros_like(act)\n'
     '            is_cl = is_cl & ~is_tr; is_swap = is_swap & ~is_tr; is_comp = is_comp & ~is_tr\n'
     '            code = torch.where(is_tr, 5, torch.where(is_plain, 0, torch.where(is_pair, 1, torch.where(is_swap, 2, torch.where(is_cl, 4, 3)))))\n'),
    ('            em = forced | is_plain | is_pair | is_cl\n',
     '            if trs is not None and bool(is_tr.any()):\n'
     '                self._tr_draw_smp(trs, is_tr, ch, g, zpres, last, var_dep, kap, loj, Aj, m, dep, Mu, mj, Bj, E, ps, nb, Mnext,\n'
     '                                  fail, note, j, gen_x, stats)\n'
     '            em = forced | is_plain | is_pair | is_cl | is_tr\n')]))
