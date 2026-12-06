"""Test 70 shadow copy of test59 source/pret59.py (source70): _grole / flow_raw / _tflow_raw gain the DESIGN70 M2 / M4 branches,
read from model attributes set by stab70.install (absent = the original code path). Original docstring follows.
Test 59 (5 Nov 2026): M0fRgEWTC = the T51 model M0fRgEWT (pret52.PRET51I: index-patched likelihood, TR block by index)
+ recursive committed subsystems (cmp59 structures, bld59 geometry, geo59 charts).

Generative story (DESIGN59): the T51 chain emits slots in momentum order with its GRU on the REALISED particles. At a slot j
owned by the main system, a gate may open a top-level composite C (pattern of later slots), committing its mass first
(location-free C2F excess head xs_head on xi = M_C - sum m); S -> C + S' is a two-body BRC split drawn by the main chain's
own plain heads (recoil mass, direction) with role inputs. C's members are emitted by C's own cascade with the same plain
heads (role inputs: depth, committed mass, remainder); inside a top a gate may open a sub-composite (depth 2) the same way.
The last member of every system is its remainder (closure). With no composite open the main chain is T51 exactly (all
channels); while composites are open the main system emits with the plain channel on its own chart (NOTES59.md 1.3).
Likelihood: exact sum over structures by the factorised DP (cmp59 / bld59). Gates and pattern heads: EM only (their inputs
and log-probabilities detached in the likelihood; floored on the trainer's schedule); every other head by the NLL.
cmp_on = False (or no geo['c59']) gives the T51 likelihood bitwise; the sampler's composite hook then does nothing (no RNG).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import pret31 as P31
import pret50 as P50
import pret51
import pret52
import geom29 as G
import flow30
import stab70                                   # Test 70 (source70)
import en50
from pret31 import mol_sample, mol_split, mol_log_prob, ref_vec, log_vm_mix, vm_mix_sample
from c2f30 import C2FHead, eps_to_z
from pdc29 import brc, mass_of
from patch33 import patched
import cmp59 as CM
import geo59 as GO
import bld59 as BL

GATE_BIAS0 = -6.0
NS_MAX = 24                                   # sampler: open systems per row (tops + subs); bound in NOTES59.md 4


def _segment_logsoftmax(x, seg, nseg):
    m = torch.full((nseg,), -math.inf, dtype=x.dtype, device=x.device).scatter_reduce(0, seg, x.detach(), 'amax')
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    s = torch.zeros(nseg, dtype=x.dtype, device=x.device).index_add(0, seg, torch.exp(x - m[seg]))
    return x - m[seg] - torch.log(s[seg])


def dag_dp(T, n_nodes, init, src, dst, refs, offs):
    """Forward log-sum-exp over a levelled DAG: node value = logsumexp over incoming edges of (value[src] + sum T[refs])."""
    a = torch.full((n_nodes,), -math.inf, dtype=T.dtype, device=T.device)
    if n_nodes == 0:
        return a
    a = a.index_put((init,), torch.zeros(len(init), dtype=T.dtype, device=T.device))
    for L in range(1, len(offs)):
        e0, e1 = offs[L - 1], offs[L]
        if e1 <= e0:
            continue
        s_, d_, r_ = src[e0:e1], dst[e0:e1], refs[e0:e1]
        val = a[s_] + T[r_].sum(1)
        u, inv = torch.unique(d_, return_inverse=True)
        m = torch.full((len(u),), -math.inf, dtype=T.dtype, device=T.device).scatter_reduce(0, inv, val.detach(), 'amax')
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        e = torch.exp(val - m[inv])
        s = torch.zeros(len(u), dtype=T.dtype, device=T.device).index_add(0, inv, e)
        pos = s > 0
        v = torch.where(pos, m + torch.log(torch.where(pos, s, torch.ones_like(s))), torch.full_like(s, -math.inf))
        a = a.index_put((u,), v)
    return a


def dag_dp2(T, n_nodes, init, src, dst, refs, offs, is_open):
    """Amendment 59-prime: the outer DAG doubled into layer 0 (no composite opened yet) and layer 1 (at least one opened).
    Opening edges (is_open) lead into layer 1, every other edge stays in its layer. Node n + i of layer 1 at the end node
    sums exactly the structures z != empty (no subtraction, so no cancellation when they are rare)."""
    n = n_nodes
    a = torch.full((2 * n,), -math.inf, dtype=T.dtype, device=T.device)
    if n == 0:
        return a
    a = a.index_put((init,), torch.zeros(len(init), dtype=T.dtype, device=T.device))
    for L in range(1, len(offs)):
        e0, e1 = offs[L - 1], offs[L]
        if e1 <= e0:
            continue
        s_, d_, r_, op = src[e0:e1], dst[e0:e1], refs[e0:e1], is_open[e0:e1]
        w = T[r_].sum(1)
        S2 = torch.cat((s_[~op], s_[op], s_ + n)); D2 = torch.cat((d_[~op], d_[op] + n, d_ + n)); W2 = torch.cat((w[~op], w[op], w))
        val = a[S2] + W2
        u, inv = torch.unique(D2, return_inverse=True)
        m = torch.full((len(u),), -math.inf, dtype=T.dtype, device=T.device).scatter_reduce(0, inv, val.detach(), 'amax')
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        sm = torch.zeros(len(u), dtype=T.dtype, device=T.device).index_add(0, inv, torch.exp(val - m[inv]))
        pos = sm > 0
        v = torch.where(pos, m + torch.log(torch.where(pos, sm, torch.ones_like(sm))), torch.full_like(sm, -math.inf))
        a = a.index_put((u,), v)
    return a


# the T51 likelihood (pret52 index-patched, pret51 TR anchors) + three outputs for Test 59 (values unchanged)
_P59 = pret52._P51 + [
    ("        tr, ta = geo['trow'], geo['ta']\n", "        _lp_pre59 = lp\n        tr, ta = geo['trow'], geo['ta']\n"),
    ('        out.update(lp_split=lp, Lg=Lg, Gg=Gg, logg_plain=logg_plain)\n',
     '        out.update(lp_split=lp, Lg=Lg, Gg=Gg, logg_plain=logg_plain, lp_pre59=_lp_pre59, g59=g, sig59=sig)\n')]


class PRET(pret52.PRET51I):
    def __init__(self, context_width, capacity, n_modes, *, cmp59=True, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        gru = self.gru.hidden_size
        Wd = self.sig.out_features
        H = self.pair_in.out_features
        self.role59 = nn.Sequential(nn.Linear(gru + BL.N_ROLE, 256), nn.SiLU(), nn.Linear(256, gru))   # g-conditioned role offset
        self.xin59 = nn.Linear(gru + 3 * Wd + BL.N_X, H)
        self.xs_head = C2FHead(H, K=32, D=3, s=1e-3, xi_min=0.0, xi_max=G.QMAX, hidden=int(kw.get('q_hidden', 384)),
                               edge_features=self.c2f_v2, overlap_offset=self.c2f_v2)
        self.gsig59 = nn.Linear(Wd, 16)
        n_gin = gru + CM.LWIN * (16 + 4) + BL.N_GF + en50.D_W
        self.gtrunk59 = nn.Sequential(nn.Linear(n_gin, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
        self.gopen59 = nn.Linear(256, 1)
        self.pat59 = nn.Sequential(nn.Linear(256 + BL.N_PF + CM.LWIN + 16, 256), nn.SiLU(), nn.Linear(256, 1))
        with torch.no_grad():
            self.role59[-1].weight.zero_(); self.role59[-1].bias.zero_()
            self.gopen59.weight.zero_(); self.gopen59.bias.fill_(GATE_BIAS0)
            self.pat59[-1].weight.zero_(); self.pat59[-1].bias.zero_()
        self.cmp_on = bool(cmp59)
        self.cmp_eps = 0.0                    # gate floor (trainer schedule); 0 = the final model (validation, sampling)
        self.cmp_aux = 0.0                    # complete-term warm-up weight on composite densities (trainer schedule)
        self.wpost59 = False                  # amendment 59-prime: warm-up weights = posterior among composite structures
        self._c59 = None

    def _grole(self, g, role):
        """GRU state + role offset (zero at initialisation): the main chain's heads, told which composite split they serve."""
        if not getattr(self, 't70_tanh', False):
            return g + self.role59(torch.cat((g, role.to(self.dt)), -1))
        off = self.role59(torch.cat((g, role.to(self.dt)), -1))          # Test 70 M2: bounded offset, tanh per unit
        h = self.__dict__.get('_h70')
        if h is not None:                                                  # health signal: per-split RMS of the pre-tanh offset
            h.append(off.detach().float().pow(2).mean(-1).sqrt())
        return g + torch.tanh(off)

    def flow_raw(self, g, zs, cs, ref, refw, pool):
        raw, alpha = super().flow_raw(g, zs, cs, ref, refw, pool)
        dm = getattr(self, 't70_dmax', 0.0)
        if dm and dm > 0:                                                  # Test 70 M4: slopes soft-capped to [1e-3, dm]
            raw = stab70.cap_raw(raw, self.flow_K, self.flow_L, dm)
        return raw, alpha

    def _tflow_raw(self, x, ref, pool):
        raw, alpha = super()._tflow_raw(x, ref, pool)
        dm = getattr(self, 't70_dmax', 0.0)
        if dm and dm > 0:
            raw = stab70.cap_raw(raw, self.flow_K, self.flow_L, dm)
        return raw, alpha

    def new59_params(self):
        """The new NLL-trained composite modules (the only receivers of the complete-term warm-up gradient)."""
        return [p for n, p in self.named_parameters() if n.split('.')[0] in ('role59', 'xin59', 'xs_head')]

    def em_params(self):
        return [p for n, p in self.named_parameters() if n.split('.')[0] in ('gsig59', 'gtrunk59', 'gopen59', 'pat59')]

    def warm_from_t51(self):
        """Excess head <- the trained pair head (same C2F grid); called after loading the T51 weights."""
        self.xs_head.load_state_dict(self.q_head.state_dict())

    _nll51 = pret52.index_nll(_P59)

    # ------------------------------------------------------------------------------------------- shared pieces
    def _sigmean(self, sig, b, bitsN, M):
        mk = GO.bits_to_mask(bitsN, M).to(sig.dtype)
        return torch.einsum('nm,nmw->nw', mk, sig[b, :M]) / mk.sum(1, keepdim=True).clamp_min(1)

    def _hX(self, gt, sig, b, j, xbits, gbits, xfeat, M):
        x = torch.cat((gt, self._sigmean(sig, b, xbits, M), self._sigmean(sig, b, gbits, M), sig[b, j], xfeat.to(self.dt)), -1)
        return self.pair_net(self.xin59(x))

    def _split_logf(self, gt, zs, cs, logY, refp, refr, phi):
        """Plain-head log densities (c, phi) with pool 0, as pret31.nll's plain channel."""
        lc = mol_log_prob(cs.to(self.dt), *mol_split(self.head_c(self.c_input(gt, zs, logY)), self.components)).double() \
            - torch.log(self.scale[1].double())
        ref, refw = ref_vec(refp, refr)
        pool = torch.zeros(len(gt), 2, dtype=self.dt, device=gt.device)
        if self.phi_flow_on:
            lphi = self.flow_logp(gt, zs, cs, ref, refw, pool, phi)
        else:
            lv, mu, kap = self.phi_params(gt, zs, cs, ref, refw, pool)
            lphi = log_vm_mix(phi.to(self.dt), lv, mu, kap).double()
        return lc + lphi

    def _gate_ctx(self, g, sig, gb, gj, win0, wflags, feat, M):
        """Gate trunk on detached inputs: [NG, 256]."""
        dev = g.device
        oc = (win0[:, None] + torch.arange(CM.LWIN, device=dev)[None]).clamp_max(M - 1)
        sw = self.gsig59(sig.detach())[gb[:, None], oc] * wflags[..., :1].to(self.dt)
        x = torch.cat((g.detach()[gb, gj], torch.cat((sw, wflags.to(self.dt)), -1).flatten(1), feat.to(self.dt)), -1)
        return self.gtrunk59(x)

    def _pat_logit(self, hctx, sig, gb, ptg, ptbits, ptfeat, M):
        sm = self._sigmean(self.gsig59(sig.detach()), gb[ptg], ptbits, M)
        return self.pat59(torch.cat((hctx[ptg], ptfeat.to(self.dt), sm), -1))[:, 0].double()

    # ============================================================================================ likelihood
    def nll(self, enc, geo, aux=0.0, diag=False):
        f = self.__dict__.get('_nll51c')                  # the trainer's compiled T51 part (validation stays eager)
        c = geo.pop('c59', None)                          # hidden from the T51 part: dynamo would guard on its Python lists
        try:
            if f is not None and not self.__dict__.get('_val59', False):
                total, out = f(enc, geo, aux=aux)
            else:
                total, out = type(self)._nll51(self, enc, geo, aux=aux)
        finally:
            if c is not None:
                geo['c59'] = c
        if not self.cmp_on or c is None:
            return total, out
        logZ, auxc, info = self._cmp(enc, geo, out, c)
        base = -out['lp_split'].sum(1)
        tot = total - base - logZ                    # keeps T51's own aux term (0 in the fine-tune recipe)
        if self.cmp_aux and torch.is_grad_enabled():
            out['aux59'] = self.cmp_aux * auxc        # complete-term warm-up: the trainer sends its gradient to new59_params only
        out.update(info)
        out['nll59'] = -logZ
        return tot, out

    def _cmp(self, enc, geo, out, c):
        g, sig, lp, lpt = out['g59'], out['sig59'], out['lp_split'], out['lp_pre59']
        B, Mb = lp.shape
        dev, dd = g.device, torch.float64
        az, _ = self.absent()
        # ---------------------------------------------------------------- split / object terms
        NT = c['NT']
        ls = torch.full((NT,), -math.inf, dtype=dd, device=dev)
        auxc = torch.zeros(B, dtype=dd, device=dev)
        if NT:
            vi = c['t_ok'].nonzero().flatten()
            tb, tj = c['t_b'][vi], c['t_j'][vi]
            gt = self._grole(g[tb, tj], c['t_role'][vi])
            zpres, hp = c['t_zpres'][vi], c['t_hp'][vi]
            zs = torch.where(zpres, self.std_z(c['t_z'][vi]), torch.full_like(c['t_z'][vi], az))
            cs = self.std_c(c['t_c'][vi])
            lxi = torch.zeros(len(vi), dtype=dd, device=dev)
            ih = hp.nonzero().flatten()
            if len(ih):
                v, valid = self.xi_head.log_prob_xi(gt[ih], c['t_xi'][vi][ih], c['t_xlo'][vi][ih], c['t_xhi'][vi][ih])
                lxi = lxi.index_put((ih,), torch.where(valid, v, torch.full_like(v, -math.inf)))
            im = (zpres & ~hp).nonzero().flatten()
            if len(im):
                k_ = vi[im]
                lzs = mol_log_prob(zs[im].to(self.dt), *mol_split(self.head_z(gt[im]), self.components)).double()
                w_ = brc.mass_window(c['t_kap'][k_].clamp_min(0), c['t_lo'][k_], c['t_A'][k_])
                _, dz, okz = eps_to_z(c['t_xi'][k_], w_, c['t_lo'][k_], c['t_A'][k_])
                v = lzs - torch.log(self.scale[0].double()) + torch.log(torch.where(okz, dz, torch.ones_like(dz)))
                lxi = lxi.index_put((im,), torch.where(okz, v, torch.full_like(v, -math.inf)))
            lf = torch.where(zpres, lxi, torch.zeros_like(lxi)) + self._split_logf(
                gt, zs, cs, c['t_logY'][vi], c['t_refp'][vi], c['t_refr'][vi], c['t_phi'][vi]) - c['t_logrho'][vi]
            icp = c['t_comp'][vi].nonzero().flatten()
            if len(icp):
                k_ = vi[icp]
                gtx = self._grole(g[tb[icp], tj[icp]], c['t_rolex'][k_])
                hX = self._hX(gtx, sig, tb[icp], tj[icp], c['t_xbits'][k_], c['t_gbits'][k_], c['t_xfeat'][k_], Mb)
                lx, vx = self.xs_head.log_prob_xi(hX, c['t_xs'][k_], torch.zeros_like(c['t_xs'][k_]), c['t_xshi'][k_])
                lx = torch.where(vx, lx.double(), torch.full_like(lx.double(), -math.inf)) - torch.log(2 * c['t_Mo'][k_])
                lf = lf.index_put((icp,), lf[icp] + lx)
            lf = torch.where(torch.isnan(lf), torch.full_like(lf, -math.inf), lf)
            ls = ls.index_put((vi,), lf)
            fin = torch.isfinite(lf)
            if not (self.wpost59 and torch.is_grad_enabled()):
                auxc = auxc.index_add(0, tb, torch.where(fin, -lf, torch.zeros_like(lf)))
        # ---------------------------------------------------------------- gates (EM only: detached here)
        ND = c['ND']
        eps = float(self.cmp_eps)
        lde = torch.zeros(ND, dtype=dd, device=dev)
        ldt = torch.zeros(ND, dtype=dd, device=dev)
        info = {}
        if c['g_n']:
            gb = c['g_b']
            hctx = self._gate_ctx(g, sig, gb, c['g_j'], c['g_win0'], c['g_wflags'], c['g_feat'], Mb)
            zo = self.gopen59(hctx)[:, 0].double()
            po = torch.sigmoid(zo)
            l_open_t, l_close_t = F.logsigmoid(zo), F.logsigmoid(-zo)
            l_open_e = torch.log(eps + (1 - 2 * eps) * po)
            l_close_e = torch.log(eps + (1 - 2 * eps) * (1 - po))
            NGt = c['g_n']
            lpat_t = lpat_e = None
            if c['pt_n']:
                ptg = c['pt_g']
                zl = self._pat_logit(hctx, sig, gb, ptg, c['pt_bits'], c['pt_feat'], Mb)
                lpat_t = _segment_logsoftmax(zl, ptg, NGt)
                npat = torch.zeros(NGt, dtype=dd, device=dev).index_add(0, ptg, torch.ones_like(zl))[ptg]
                epc = torch.clamp(0.5 / npat, max=eps) if eps > 0 else torch.zeros_like(npat)
                lpat_e = torch.log(epc + (1 - npat * epc) * torch.exp(lpat_t))
            dg, dp = c['d_g'], c['d_pat']
            isp = dp < 0
            dps = dp.clamp_min(0)
            pat_t = lpat_t[dps] if lpat_t is not None else torch.zeros_like(l_open_t[dg])
            pat_e = lpat_e[dps] if lpat_e is not None else torch.zeros_like(l_open_t[dg])
            ldt = torch.where(isp, l_close_t[dg], l_open_t[dg] + pat_t)
            lde = torch.where(isp, l_close_e[dg], l_open_e[dg] + pat_e)
            info['c59_po'] = po.detach()
        dec_leaf = lde.detach().requires_grad_(torch.is_grad_enabled())
        # ---------------------------------------------------------------- DP: inner (Z_C), then outer
        Tin = torch.cat((torch.zeros(1, dtype=dd, device=dev), lp.double().reshape(-1), lpt.double().reshape(-1), ls, dec_leaf))
        if c['NZ']:
            ain = dag_dp(Tin, c['in_n'], c['in_init'], c['in_src'], c['in_dst'], c['in_refs'], c['in_offs'])
            Z = ain[c['top_end']]
        else:
            Z = torch.zeros(0, dtype=dd, device=dev)
        Tout = torch.cat((Tin, Z))
        aout = dag_dp(Tout, c['out_n'], c['out_init'], c['out_src'], c['out_dst'], c['out_refs'], c['out_offs'])
        logZ = aout[c['out_end']]
        info.update(dec_leaf=dec_leaf, dec_theta=ldt, c59_ls=ls, c59_Z=Z, c59_T=Tout, c59_dec_e=lde)
        if self.wpost59 and torch.is_grad_enabled() and NT:
            wr, _ = self.restricted_post(c, Tin)
            o_t = 1 + 2 * B * Mb
            w = wr[o_t:o_t + NT][vi]
            info['c59_w'] = wr[o_t:o_t + NT]
            auxc = auxc.index_add(0, tb, torch.where(fin, w * (-lf), torch.zeros_like(lf)))
        return logZ, auxc, info

    @staticmethod
    def restricted_post(c, Tin):
        """Amendment 59-prime: stop-gradient posterior marginal of every entry of the term vector Tin among the structures
        that contain at least one composite, P(entry on the path | x, z != empty), under the model that produced Tin (the
        floored one in training). Rows without candidates give 0. Returns (weights [len(Tin)], log Z' per row)."""
        with torch.enable_grad():
            Tl = Tin.detach().clone().requires_grad_(True)
            if c['NZ']:
                ain = dag_dp(Tl, c['in_n'], c['in_init'], c['in_src'], c['in_dst'], c['in_refs'], c['in_offs'])
                Z = ain[c['top_end']]
            else:
                Z = torch.zeros(0, dtype=Tl.dtype, device=Tl.device)
            Tout = torch.cat((Tl, Z))
            is_open = (c['out_refs'] >= len(Tin)).any(1)
            a2 = dag_dp2(Tout, c['out_n'], c['out_init'], c['out_src'], c['out_dst'], c['out_refs'], c['out_offs'], is_open)
            lzp = a2[c['out_end'] + c['out_n']]
            has = torch.isfinite(lzp)
            if bool(has.any()):
                g = torch.autograd.grad(lzp[has].sum(), Tl)[0]
            else:
                g = torch.zeros_like(Tl)
        return g.detach(), lzp.detach()

    @staticmethod
    def em_loss(out):
        """EM M-step loss for the gate / pattern heads (call after the NLL backward): sum_dec grad(NLL) * log p_theta(dec)
        = -(1/B) sum posterior * log p_theta (the trainer's loss scale is in the grad)."""
        leaf = out.get('dec_leaf')
        if leaf is None or leaf.grad is None or leaf.numel() == 0:
            return None
        return (leaf.grad.detach() * out['dec_theta']).sum()

    # ============================================================================================ sampler
    def _c59_init(self, B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep):
        if not self.cmp_on:
            self._c59 = None
            return
        S = NS_MAX
        lsl, lok = en50.lepton_slot(chart['classes'], mask)
        ar = torch.arange(M, device=dev)[None]
        elig = (ar < (n - 1)[:, None]) & ~((ar == lsl[:, None]) & lok[:, None])
        eb = (elig.long() << ar).sum(1)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(gen_ch.initial_seed()) * 7919 + 59)
        z64 = lambda: torch.zeros(B, S, dtype=torch.int64, device=dev)
        self._c59 = dict(act=torch.zeros(B, S, dtype=torch.bool, device=dev), bits=z64(), R=z64(), depth=z64(), top=z64() - 1,
                         ns=z64(), P=torch.zeros(B, S, 4, dtype=torch.float64, device=dev),
                         Mc=torch.zeros(B, S, dtype=torch.float64, device=dev), eb=eb, ebl=eb.tolist(), gen=gen, sig=sig,
                         adep=adep, mlist=m.double().cpu().tolist(), pj=torch.zeros(B, 4, dtype=torch.float64, device=dev),
                         cmask=torch.zeros(B, dtype=torch.bool, device=dev), code=torch.zeros(B, M, dtype=torch.int64, device=dev),
                         topbits=torch.zeros(B, M, dtype=torch.int64, device=dev), subbits=torch.zeros(B, M, dtype=torch.int64, device=dev))

    def _c59_src(self, prefix_p, fq, j):
        st = self._c59
        if st is None:
            return prefix_p[fq, j].double()
        if prefix_p is None:
            return st['pj'][fq]
        return torch.where(st['cmask'][fq][:, None], st['pj'][fq], prefix_p[fq, j].double())

    def _c59_draw_split(self, rows, g, sig, R4, m_o, lo, A, rest_kind, m_rest, kmag, W, role):
        """Sampler counterpart of one split term (bld59.term_fields + PRET._cmp): recoil coordinate (z MoL / xi C2F / fixed),
        then t-code c and azimuth from the plain heads with role inputs (pool 0). Returns (p_object, p_rest, ok)."""
        dev, dd = R4.device, torch.float64
        N = len(rows)
        gen = self._c59['gen']
        ok = torch.ones(N, dtype=torch.bool, device=dev)
        gt = self._grole(g, role)
        fg = torch.isfinite(gt).all(1)                    # non-finite context (degenerate role geometry): failed draw, finite
        if not bool(fg.all()):                            # stand-in so the categorical draws run (rows with finite inputs unchanged)
            gt = torch.where(fg[:, None], gt, torch.zeros_like(gt)); ok &= fg
        wd = GO.window(R4, m_o, lo, A, rest_kind, kmag, W)
        kap = wd['kap']
        span = (kap * (kap + 2 * lo)).clamp_min(0)
        w_ = brc.mass_window(kap.clamp_min(0), lo, A)
        zp = rest_kind != GO.REST_FIXED
        hp = rest_kind == GO.REST_VARDEP
        mp = zp & ~hp
        above = torch.zeros(N, dtype=dd, device=dev)
        up = torch.where(zp, torch.zeros_like(span), kap * (kap + 2 * m_rest))
        zc = torch.zeros(N, dtype=dd, device=dev)
        ih = hp.nonzero().flatten()
        if len(ih):
            xs_, _, _, okk = self.xi_head.sample_xi(gt[ih], lo[ih] - A[ih], lo[ih] + kap[ih].clamp_min(0) - A[ih], generator=gen)
            Mh = A[ih] + xs_
            ab = (Mh - lo[ih]) * (Mh + lo[ih])
            above[ih] = ab; up[ih] = span[ih] - ab; ok[ih] &= okk
            zz, _ = brc.above_up_to_coord(ab, span[ih] - ab, {k: v[ih] for k, v in w_.items()}, torch.ones_like(okk))
            zc[ih] = zz
        im = mp.nonzero().flatten()
        if len(im):
            zsd = mol_sample(*mol_split(self.head_z(gt[im]), self.components), generator=gen).double()
            zraw = zsd * self.scale[0].double() + self.loc[0].double()
            ab, upm = brc.coord_to_above_up(zraw, {k: v[im] for k, v in w_.items()})
            above[im] = ab; up[im] = upm; zc[im] = zraw
            ok[im] &= w_['feasible'][im] & torch.isfinite(ab) & (ab > 0) & (upm > 0)
        az, _ = self.absent()
        zsj = torch.where(zp, self.std_z(zc), torch.full_like(zc, az))
        Es, ps = brc.two_body(wd['M'], m_o, up.clamp_min(0))
        Y = (4 * wd['Ek'] * ps / G.LAM).clamp_min(G.TINY)
        lY = torch.log(Y)
        fc = torch.isfinite(zsj) & torch.isfinite(lY)
        if not bool(fc.all()):                            # same guard for the t-code inputs
            zsj = torch.where(fc, zsj, torch.zeros_like(zsj)); lY = torch.where(fc, lY, torch.zeros_like(lY)); ok &= fc
        csj = mol_sample(*mol_split(self.head_c(self.c_input(gt, zsj, lY)), self.components), generator=gen).double()
        ref, refw = ref_vec(wd['ref_phi'], wd['ref_rho'])
        pool = torch.zeros(N, 2, dtype=self.dt, device=dev)
        if self.phi_flow_on:
            raw_, alpha_ = self.flow_raw(gt, zsj, csj, ref, refw, pool)
            ph = flow30.sample(raw_, alpha_, self.flow_K, self.flow_L, gen)
        else:
            ph, _ = vm_mix_sample(*self.phi_params(gt, zsj, csj, ref, refw, pool), gen)
        cval = csj * self.scale[1].double() + self.loc[1].double()
        po, rec, Mn, ps2, u = GO.emit_object(wd, above, up, cval, ph, m_rest, from_c=True)
        ok = ok & (ps > 0) & torch.isfinite(po).all(1) & torch.isfinite(rec).all(1) & (kap > 0)
        return po, rec, ok

    def _c59_draw_obj(self, rows, g, sig, R4, sx, lo, A, rk, m_rest, kmag, W, j, xbits, code, MS_x, nrest, sizeS, restdep, is_sub):
        """Composite object: the excess xi = M_X - sum m on the location-free C2F head (window [0, min(DELTA, MCAP - sum m,
        M - lo - sum m)], conditioning prefix-only), then the split with object mass M_X. Returns (p_X, p_rest, ok, M_X)."""
        Mb = sig.shape[1]
        M = mass_of(R4)
        xshi = torch.minimum(torch.minimum(torch.full_like(sx, CM.DELTA), CM.MCAP - sx), M - lo - sx)
        f_, l_, gbits = GO.span_gaps(xbits, Mb)
        xfeat = GO.xfeats(GO.popcount(xbits, Mb), sx, xshi, M, torch.full_like(nrest, int(is_sub)), l_ - f_ + 1, GO.popcount(gbits, Mb))
        cd = torch.full_like(nrest, code)
        one = torch.ones_like(nrest, dtype=torch.bool)
        role_x = GO.role_feats(cd, M, MS_x, M - sx - lo, nrest, sizeS, restdep, one)
        jj = torch.full_like(rows, j)
        hX = self._hX(self._grole(g, role_x), sig, rows, jj, xbits, gbits, xfeat, Mb)
        fx = torch.isfinite(hX).all(1)
        if not bool(fx.all()):                            # non-finite excess context: failed draw (see _c59_draw_split)
            hX = torch.where(fx[:, None], hX, torch.zeros_like(hX))
        xs, _, _, okx = self.xs_head.sample_xi(hX, torch.zeros_like(xshi), xshi, generator=self._c59['gen'])
        okx = okx & fx
        m_o = sx + xs.double()
        MS = m_o if code == 1 else MS_x
        role = GO.role_feats(cd, M, MS, M - m_o - lo, nrest, sizeS, restdep, one)
        po, rec, ok = self._c59_draw_split(rows, g, sig, R4, m_o, lo, A, rk, m_rest, kmag, W, role)
        return po, rec, ok & okx & (xshi > 0), m_o

    def _smp_gate_fields(self, gb, gkind, j, KC, Rb, ns, Psys, MC, n, md, mdep, p, M, Mu, mj, Aj, W, kmag):
        """bld59.gate_fields on sampler state (system 4-momentum and committed top mass given)."""
        st = self._c59
        dev = gb.device
        gj = torch.full_like(gb, j)
        nb = n[gb]
        main = gkind == 0
        C = torch.where(main, torch.zeros_like(KC), KC)
        f_, _, _ = GO.span_gaps(torch.where(main, torch.ones_like(C), C), M)
        win0 = torch.where(main, gj, f_)
        offs = win0[:, None] + torch.arange(CM.LWIN, device=dev)[None]
        inb = (offs <= (nb - 2)[:, None]) & (offs < M)
        oc = offs.clamp_max(M - 1)
        bit = lambda X: ((X[:, None] >> oc) & 1).bool() & inb
        K = torch.where(main, KC, torch.zeros_like(KC))
        inC = bit(C)
        wflags = torch.stack((inb, torch.where(main[:, None], bit(st['eb'][gb]), inC), torch.where(main[:, None], bit(K), bit(Rb)),
                              torch.where(main[:, None], (oc == gj[:, None]) & inb, inC & (oc < gj[:, None]))), -1).double()
        suf = ((torch.ones_like(gj) << (nb - 1).clamp_min(0)) - 1) & ~((torch.ones_like(gj) << gj) - 1)
        sysb = torch.where(main, suf & ~K, Rb)
        Ms = mass_of(Psys)
        ms = GO.sum_m(md, gb, sysb, M) + main.to(md.dtype) * mdep[gb]
        budget = en50.b_scalar((Mu - mj - Aj).double()[gb])
        wl = en50.step_wl(p, j, W, kmag, *self._lep_smp)[gb]
        feat = torch.stack((torch.log(Ms.clamp_min(1e-9)) / 5, torch.log((Ms - ms).clamp_min(1e-9)) / 5,
                            torch.where(main, budget, torch.log(MC.clamp_min(1e-9)) / 5), ns.double() / 3,
                            GO.popcount(sysb, M).double() / 10, main.double()), -1)
        return torch.cat((feat, wl.double()), -1), win0, wflags

    def _gate_ctx_s(self, g_rows, sig, gb, win0, wflags, feat, M):
        dev = g_rows.device
        oc = (win0[:, None] + torch.arange(CM.LWIN, device=dev)[None]).clamp_max(M - 1)
        sw = self.gsig59(sig)[gb[:, None], oc] * wflags[..., :1].to(self.dt)
        x = torch.cat((g_rows, torch.cat((sw, wflags.to(self.dt)), -1).flatten(1), feat.to(self.dt)), -1)
        return self.gtrunk59(x)

    def _draw_pattern(self, hctx, sig, orow, lists, win0, M, kind, md):
        """One pattern per row from the pattern head's softmax over the row's allowed list (bld59.pattern_fields)."""
        dev = hctx.device
        ptg = torch.tensor([i for i, al in enumerate(lists) for _ in al], dtype=torch.int64, device=dev)
        ptbits = torch.tensor([x for al in lists for x in al], dtype=torch.int64, device=dev)
        sm = GO.sum_m(md, orow[ptg], ptbits, M)
        offs = win0[ptg][:, None] + torch.arange(CM.LWIN, device=dev)[None]
        oc = offs.clamp_max(M - 1)
        inc = ((ptbits[:, None] >> oc) & 1).bool() & (offs < M)
        size = GO.popcount(ptbits, M)
        z0 = torch.zeros_like(sm)
        pf = torch.cat((torch.stack((size.double() / 6, sm, torch.full_like(sm, float(kind == 1)), z0, z0, z0), -1), inc.double()), -1)
        zl = self.pat59(torch.cat((hctx[ptg], pf.to(self.dt), self._sigmean(self.gsig59(sig), orow[ptg], ptbits, M)), -1))[:, 0].double()
        pr = torch.exp(_segment_logsoftmax(zl, ptg, len(lists)))
        u = torch.rand(len(lists), dtype=torch.float64, device=dev, generator=self._c59['gen'])
        res, start = [], 0
        prl = pr.tolist(); ul = u.tolist()
        for i, al in enumerate(lists):
            acc, tot = 0.0, sum(prl[start:start + len(al)])
            k = len(al) - 1
            for kk in range(len(al)):
                acc += prl[start + kk]
                if ul[i] * tot < acc:
                    k = kk
                    break
            res.append(al[k])
            start += len(al)
        return torch.tensor(res, dtype=torch.int64, device=dev)

    def _c59_close(self, rr, ss):
        st = self._c59
        st['act'][rr, ss] = False
        st['R'][rr, ss] = 0
        sub = st['depth'][rr, ss] == 2
        if bool(sub.any()):
            r2, t2 = rr[sub], st['top'][rr, ss][sub]
            st['ns'][r2, t2] = (st['ns'][r2, t2] - 1).clamp_min(0)

    def _c59_free(self, rows):
        free = ~self._c59['act'][rows]
        assert bool(free.any(1).all()), 'Test 59 sampler: more than NS_MAX open systems'
        return free.float().argmax(1)

    def _c59_hook(self, g, j, act, forced, drawn, p, Rt, m, n, mask, var_dep, W, kmag, Mu, mj, loj, Aj, Ptot, stats):
        st = self._c59
        if st is None:
            return forced, drawn
        dev, dd = g.device, torch.float64
        B, M = mask.shape
        jb = 1 << j
        st['cmask'] = torch.zeros(B, dtype=torch.bool, device=dev)
        rows = act & ~forced
        if not bool(rows.any()):
            return forced, drawn
        sig = st['sig']
        md = m.double()
        r_all = torch.arange(B, device=dev)
        dep = (n - 1).clamp_min(0)
        mdep, adep = md[r_all, dep], st['adep']
        one = torch.ones_like(n)
        suffix = lambda k: ((one << (n - 1).clamp_min(0)) - 1) & ~((one << k) - 1)

        def claimed():
            return torch.where(st['act'], st['R'], torch.zeros_like(st['R'])).sum(1)

        def owner_of():
            own = st['act'] & ((st['R'] >> j) & 1).bool()
            return own.any(1), own.float().argmax(1)

        def P_main():
            return Rt - torch.where(st['act'][..., None], st['P'], torch.zeros_like(st['P'])).sum(1)
        K = claimed()
        has_own, ow = owner_of()
        # ------------------------------------------------------------ main gate (context (j, K))
        main_rows = rows & ~has_own
        eligj = ((st['eb'] >> j) & 1).bool()
        offs = j + 1 + torch.arange(CM.LWIN - 1, device=dev)
        oc = offs.clamp_max(M - 1)
        okw = (offs[None] < (n - 1)[:, None]) & (offs[None] < M) & ((st['eb'][:, None] >> oc) & 1).bool() & ~((K[:, None] >> oc) & 1).bool()
        mw = torch.where(okw, md[:, oc], torch.full_like(md[:, oc], math.inf))
        two = torch.topk(mw, 2, dim=1, largest=False).values.sum(1) if mw.shape[1] >= 2 else torch.full((B,), math.inf, dtype=dd, device=dev)
        gate_rows = main_rows & eligj & ((md[:, j] + two) < CM.MCAP)
        if bool(gate_rows.any()):
            gr = gate_rows.nonzero().flatten()
            z_ = torch.zeros_like(gr)
            feat, win0, wflags = self._smp_gate_fields(gr, z_, j, K[gr], z_, z_, P_main()[gr], torch.zeros(len(gr), dtype=dd, device=dev),
                                                      n, md, mdep, p, M, Mu, mj, Aj, W, kmag)
            hctx = self._gate_ctx_s(g[gr], sig, gr, win0, wflags, feat, M)
            po = torch.sigmoid(self.gopen59(hctx)[:, 0].double())
            op = torch.rand(len(gr), dtype=dd, device=dev, generator=st['gen']) < po
            if bool(op.any()):
                orow = gr[op]
                lists = [CM.allowed_tops(j, int(K[b]), st['ebl'][b], st['mlist'][b], int(n[b]) - 1) for b in orow.tolist()]
                Csel = self._draw_pattern(hctx[op], sig, orow, lists, win0[op], M, 0, md)
                self._c59_open_top(orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M)
                has_own, ow = owner_of()
        # ------------------------------------------------------------ top-level gates (owner a top with |R| >= 2)
        o_R = st['R'][r_all, ow]
        trow = rows & has_own & (st['depth'][r_all, ow] == 1) & (GO.popcount(o_R, M) >= 2)
        if bool(trow.any()):
            keep, lists = [], []
            for b in trow.nonzero().flatten().tolist():
                s_ = int(ow[b]); R_ = int(st['R'][b, s_]); C_ = int(st['bits'][b, s_]); ns_ = int(st['ns'][b, s_])
                MR = float(mass_of(st['P'][b, s_][None])[0])
                sR = sum(st['mlist'][b][k] for k in CM.bits(R_))
                rem_ok = (R_ != C_) and (MR <= CM.MCAP) and (MR - sR <= CM.DELTA)
                al = CM.allowed_subs(j, R_, C_, ns_, st['mlist'][b], rem_ok)
                if al:
                    keep.append(b); lists.append(al)
            if keep:
                kr = torch.tensor(keep, dtype=torch.int64, device=dev)
                sk = ow[kr]
                feat, win0, wflags = self._smp_gate_fields(kr, torch.ones_like(kr), j, st['bits'][kr, sk], st['R'][kr, sk], st['ns'][kr, sk],
                                                          st['P'][kr, sk], st['Mc'][kr, sk], n, md, mdep, p, M, Mu, mj, Aj, W, kmag)
                hctx = self._gate_ctx_s(g[kr], sig, kr, win0, wflags, feat, M)
                po = torch.sigmoid(self.gopen59(hctx)[:, 0].double())
                op = torch.rand(len(kr), dtype=dd, device=dev, generator=st['gen']) < po
                if bool(op.any()):
                    oi = op.nonzero().flatten()
                    orow = kr[oi]
                    Ds = self._draw_pattern(hctx[oi], sig, orow, [lists[i] for i in oi.tolist()], win0[oi], M, 1, md)
                    self._c59_open_sub(orow, ow[orow], Ds, j, g, sig, md, kmag, W, M)
                    has_own, ow = owner_of()
        # ------------------------------------------------------------ emission of slot j
        o_R = st['R'][r_all, ow]
        nR = GO.popcount(o_R, M)
        crow = rows & has_own
        K2 = claimed()
        mrow = rows & ~has_own & (K2 != 0)
        pj = torch.full((B, 4), math.nan, dtype=dd, device=dev)
        cr = (crow & (nR == 1)).nonzero().flatten()
        if len(cr):
            pj[cr] = st['P'][cr, ow[cr]]
            self._c59_close(cr, ow[cr])
        er = (crow & (nR >= 2)).nonzero().flatten()
        if len(er):
            s_ = ow[er]
            rest = st['R'][er, s_] & ~jb
            nrest = GO.popcount(rest, M)
            srest = GO.sum_m(md, er, rest, M)
            rk = torch.where(nrest == 1, torch.full_like(nrest, GO.REST_FIXED), torch.full_like(nrest, GO.REST_FREE))
            Ps = st['P'][er, s_]
            Ms = mass_of(Ps)
            zb = torch.zeros_like(nrest, dtype=torch.bool)
            role = GO.role_feats(torch.where(st['depth'][er, s_] == 2, 3, 2), Ms, st['Mc'][er, s_], Ms - md[er, j] - srest, nrest,
                                 GO.popcount(st['bits'][er, s_], M), zb, zb)
            po_, rec_, ok_ = self._c59_draw_split(er, g[er], sig, Ps, md[er, j], srest, srest, rk, srest, kmag[er], W[er], role)
            pj[er] = torch.where(ok_[:, None], po_, torch.full_like(po_, math.nan))
            st['P'][er, s_] = rec_
            st['R'][er, s_] = rest
        mr = mrow.nonzero().flatten()
        if len(mr):
            Pm = P_main()[mr]
            rest = suffix(j + 1)[mr] & ~K2[mr]
            nrest = GO.popcount(rest, M)
            srest = GO.sum_m(md, mr, rest, M)
            lo, A = srest + mdep[mr], srest + adep[mr]
            rk = torch.where(nrest == 0, torch.where(var_dep[mr], torch.full_like(nrest, GO.REST_VARDEP), torch.full_like(nrest, GO.REST_FIXED)),
                             torch.full_like(nrest, GO.REST_FREE))
            Ms = mass_of(Pm)
            role = GO.role_feats(torch.zeros_like(nrest), Ms, torch.zeros_like(Ms), Ms - md[mr, j] - lo, nrest, torch.zeros_like(nrest),
                                 torch.ones_like(nrest, dtype=torch.bool), torch.zeros_like(nrest, dtype=torch.bool))
            po_, rec_, ok_ = self._c59_draw_split(mr, g[mr], sig, Pm, md[mr, j], lo, A, rk, mdep[mr], kmag[mr], W[mr], role)
            pj[mr] = torch.where(ok_[:, None], po_, torch.full_like(po_, math.nan))
        em = crow | mrow
        st['code'][:, j] |= torch.where(crow, 4, 0) | torch.where(mrow, 8, 0)
        st['cmask'] = em
        st['pj'] = pj
        stats['c59_code'] = st['code']
        stats['c59_top'] = st['topbits']
        stats['c59_sub'] = st['subbits']
        opened = (st['code'] & 1) > 0                     # bookkeeping for the evaluators' usage readout ('switch' = first slot
        stats['switch'] = torch.where(opened.any(1), opened.float().argmax(1), torch.full_like(opened[:, 0], -1, dtype=torch.long))
        if 'hazard' not in stats:                         # the T32 switch readout in eval33 also reads a hazard: none here (NaN)
            stats['hazard'] = torch.full(opened.shape, math.nan, dtype=torch.float64, device=opened.device)
        return forced | em, drawn & ~em

    def _c59_open_top(self, orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M):
        st = self._c59
        Pm = P_main()[orow]
        one = torch.ones_like(Csel)
        suf = ((one << (n[orow] - 1).clamp_min(0)) - 1) & ~((one << (j + 1)) - 1)
        rest = suf & ~K[orow] & ~Csel
        nrest = GO.popcount(rest, M)
        srest = GO.sum_m(md, orow, rest, M)
        lo, A = srest + mdep[orow], srest + adep[orow]
        rk = torch.where(nrest == 0, torch.where(var_dep[orow], torch.full_like(nrest, GO.REST_VARDEP), torch.full_like(nrest, GO.REST_FIXED)),
                         torch.full_like(nrest, GO.REST_FREE))
        sx = GO.sum_m(md, orow, Csel, M)
        po, rec, ok, MX = self._c59_draw_obj(orow, g[orow], sig, Pm, sx, lo, A, rk, mdep[orow], kmag[orow], W[orow], j, Csel, 1,
                                             torch.zeros_like(sx), nrest, GO.popcount(Csel, M), torch.ones_like(nrest, dtype=torch.bool), False)
        s_new = self._c59_free(orow)
        st['act'][orow, s_new] = True
        st['bits'][orow, s_new] = Csel
        st['R'][orow, s_new] = Csel
        st['depth'][orow, s_new] = 1
        st['top'][orow, s_new] = s_new
        st['ns'][orow, s_new] = 0
        st['P'][orow, s_new] = torch.where(ok[:, None], po, torch.full_like(po, math.nan))
        st['Mc'][orow, s_new] = MX
        st['code'][orow, j] |= 1
        st['topbits'][orow, j] = Csel

    def _c59_open_sub(self, orow, s_, Ds, j, g, sig, md, kmag, W, M):
        st = self._c59
        R_ = st['R'][orow, s_]
        PR = st['P'][orow, s_].clone()
        isrem = Ds == R_
        s_new = self._c59_free(orow)
        Psub = PR.clone()
        Msub = mass_of(PR)
        nr = (~isrem).nonzero().flatten()
        if len(nr):
            rr, sr, D = orow[nr], s_[nr], Ds[nr]
            rest = R_[nr] & ~D
            nrest = GO.popcount(rest, M)
            srest = GO.sum_m(md, rr, rest, M)
            rk = torch.where(nrest == 1, torch.full_like(nrest, GO.REST_FIXED), torch.full_like(nrest, GO.REST_FREE))
            sx = GO.sum_m(md, rr, D, M)
            po, rec, ok, MD = self._c59_draw_obj(rr, g[rr], sig, PR[nr], sx, srest, srest, rk, srest, kmag[rr], W[rr], j, D, 4,
                                                 st['Mc'][rr, sr], nrest, GO.popcount(st['bits'][rr, sr], M),
                                                 torch.zeros_like(nrest, dtype=torch.bool), True)
            Psub[nr] = torch.where(ok[:, None], po, torch.full_like(po, math.nan))
            Msub[nr] = MD
            st['P'][rr, sr] = rec
            st['R'][rr, sr] = rest
            st['ns'][rr, sr] += 1
        rm = isrem.nonzero().flatten()
        if len(rm):
            st['act'][orow[rm], s_[rm]] = False
            st['R'][orow[rm], s_[rm]] = 0
        st['act'][orow, s_new] = True
        st['bits'][orow, s_new] = Ds
        st['R'][orow, s_new] = Ds
        st['depth'][orow, s_new] = 2
        st['top'][orow, s_new] = s_
        st['ns'][orow, s_new] = 0
        st['P'][orow, s_new] = Psub
        st['Mc'][orow, s_new] = Msub
        st['code'][orow, j] |= 2
        st['subbits'][orow, j] = Ds

FRAME_SMP = P50.FRAME_SMP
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
     '            em = forced | is_plain | is_pair | is_cl | is_tr\n'),
    # Test 59 hooks
    ('        jj = torch.arange(M, device=dev)\n',
     '        jj = torch.arange(M, device=dev)\n'
     '        self._c59_init(B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, st["m_anchor"].double()[r, dep])\n'),
    ('            g = h_[:, 0]\n',
     '            g = h_[:, 0]\n'
     '            forced, drawn = self._c59_hook(g, j, act, forced, drawn, p, R, m, n, mask, var_dep, W, kmag, Mu, mj, loj, Aj, Ptot, stats)\n'),
    ("q = torch.einsum('nxy,ny->nx', Lj[fq], prefix_p[fq, j].double())",
     "q = torch.einsum('nxy,ny->nx', Lj[fq], self._c59_src(prefix_p, fq, j))")]))


