"""Test 62 Stage 1a (6 Nov 2026): M0fRgEWTP62 = Test 61' (pret61.PRET: T51 + parsed composites, D = 4 excess head, 61'
remainder-mass rule) with CLASS-FIRST structure heads (cmp62 / bld62, DESIGN62 Change 1):
  * gcls62: class gate, one categorical over {none} + NCLS nested classes on the Test 61 gate context (gtrunk59 on the
    detached GRU state, window flags and slot embeddings); unnormalised masking: p(c) = softmax(c) for admissible c,
    p(none) = softmax(none) + sum of the inadmissible softmax(c) (likelihood and sampler: the sampler draws from the full
    softmax and maps an inadmissible class to none, the same distribution);
  * ptr62: member pointer (top and inner), one member at a time in increasing slot order among the slots whose species the
    class (inner multiset) still needs, count test, no STOP, single options forced; inputs = ptr61's + a class embedding;
  * gin62: inner decision at a top member slot (direct member or which pending inner multiset), masked softmax over the
    admissible options, on the inner gate context + class embedding; forced rest = the class's last inner group (61' rule:
    its mass from the excess head), no grem61;
  * gopen59, ptr61, grem61 are removed. Everything kinematic is pret61's, unchanged.
Structure-side functions changed relative to pret61 (for merging Stage 1b's K != 0 channel patch, which lives on the
kinematic side): __init__ (heads), em_params, nll (geo key 'c62'), _cmp62 (= _cmp61's split-term block verbatim in
_terms61 + the class-first structure terms _struct62), _c59_init (class state), _c59_hook (main gate, inner decisions and
the forced remainder; the slot-j emission block is pret61's, with grem61 replaced by the forced rule), _draw_members62,
_rem_set62. Added: states62 (GRU states and slot embeddings without the kinematic densities, Stage 2a), struct_nll."""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

import cmp61 as CM61
import cmp62 as CM62
import bld61 as BL61
import bld62 as BL62
import pret52
import pret59 as P59
import pret61 as P61
import ch62                                                     # Test 62 Change 2 (K != 0 channels, SC_CH62=1)
from pret59 import _segment_logsoftmax, GO, mass_of, mol_log_prob, mol_split, brc, eps_to_z

NEMB = 16
PTR_IN62 = P61.PTR_IN + NEMB
CLS_BIAS0 = -6.0
STRUCT62 = ('gsig59', 'gtrunk59', 'gcls62', 'cemb62', 'ptr62', 'gin62')
NEW62 = ('role59', 'xin59', 'xs_head', 'rtr62', 'xcls62')          # NLL-trained new modules (trainer's new-module LR group)


def xscls_enabled():
    """Stage 2b: the composite excess head gets a zero-initialised class embedding input (SC_XSCLS62=1)."""
    return os.environ.get('SC_XSCLS62', '0') == '1'

# the T51 likelihood's GRU states and slot embeddings only (Stage 2a head training: the structure heads take detached
# inputs, so the kinematic densities are not needed); anchored on the same source as pret59's _nll51 (checked bitwise
# against the full pass's g59 / sig59 in check62 'S')
_PS62 = P59._P59 + [('        g, _ = self._rec_gru_seq(x, geo)\n',
                     "        g, _ = self._rec_gru_seq(x, geo)\n"
                     "        if geo.get('_states62', False):\n"
                     "            return None, dict(g59=g, sig59=self.sig(enc[0]))\n")]


class PRET(P61.PRET):
    def __init__(self, context_width, capacity, n_modes, **kw):
        kw.pop('cmp62', None)
        super().__init__(context_width, capacity, n_modes, **kw)
        CM62.ensure()
        del self.gopen59, self.ptr61, self.grem61
        NC, NI = CM62.NCLS, CM62.NIN
        H = self.gtrunk59[-2].out_features
        self.gcls62 = nn.Linear(H, 1 + NC)
        self.cemb62 = nn.Embedding(NC, NEMB)
        self.ptr62 = nn.Sequential(nn.Linear(PTR_IN62, 256), nn.SiLU(), nn.Linear(256, 1))
        self.gin62 = nn.Sequential(nn.Linear(H + NEMB, 256), nn.SiLU(), nn.Linear(256, 1 + NI))
        with torch.no_grad():
            self.gcls62.weight.zero_(); self.gcls62.bias.zero_()
            self.gcls62.bias[1:] = CLS_BIAS0 - math.log(NC)            # initial open rate ~ e^-6 per gate (Test 59 / 61)
            self.ptr62[-1].weight.zero_(); self.ptr62[-1].bias.zero_()
            self.gin62[-1].weight.zero_(); self.gin62[-1].bias.zero_()
        self.xscls_on = xscls_enabled()                     # Stage 2b: class embedding of the excess head (zero-initialised)
        if self.xscls_on:
            self.xcls62 = nn.Embedding(NC + NI, self.xin59.out_features)    # tops: class c; inner groups: NC + inner multiset
            with torch.no_grad():
                self.xcls62.weight.zero_()
        ch62.attach(self, BL61.N_ROLE)                      # Change 2: rtr62 router offsets (SC_CH62=1), created last

    def em_params(self):
        """The supervised structure heads (own Adam group; Stage 2a: the only trained parameters)."""
        return [p for n, p in self.named_parameters() if n.split('.')[0] in STRUCT62]

    def new59_params(self):
        """The NLL-trained new modules: Test 59's role59 / xin59 / xs_head + Test 62's rtr62 (Change 2) and xcls62 (2b)."""
        return [p for n, p in self.named_parameters() if n.split('.')[0] in NEW62]

    # ------------------------------------------------------------------------------------------- 2b: excess-head class input
    def _hX(self, gt, sig, b, j, xbits, gbits, xfeat, M, cls=None):
        """pret59._hX + (SC_XSCLS62) the class embedding xcls62(cls) added to the excess head's input layer output. cls: the
        object's class index (top: the class drawn by the class gate; inner group: NCLS + its inner multiset). Teacher forcing
        passes it (geo fields t_xcls / t_xcls2); the sampler leaves it None: tops read the class set around _c59_open_top, inner
        groups (sub openings, forced remainders) take their inner multiset from the members' species."""
        if not self.xscls_on:
            return super()._hX(gt, sig, b, j, xbits, gbits, xfeat, M)
        x = torch.cat((gt, self._sigmean(sig, b, xbits, M), self._sigmean(sig, b, gbits, M), sig[b, j], xfeat.to(self.dt)), -1)
        if cls is None:
            cls = self._xcls_smp(b, xbits, M)
        return self.pair_net(self.xin59(x) + self.xcls62(cls))

    def _xcls_smp(self, b, xbits, M):
        ctx = self.__dict__.get('_xcls62ctx')
        dbg = self.__dict__.get('_xcls_dbg')                  # checks: (rows, member bits, class) of every sampler call
        if ctx is not None:                                   # a top opening: the class the gate drew
            out = ctx[b]
        else:
            st = self._c59
            assert st is not None, 'Test 62 xcls62: teacher forcing must pass the class (geo t_xcls / t_xcls2)'
            mk = GO.bits_to_mask(xbits, M).long()
            cnt = (mk[..., None] * torch.nn.functional.one_hot(st['sp'][b, :M].clamp(0, CM62.NSP - 1), CM62.NSP)).sum(1)
            hit = (cnt[:, None, :] == BL62._t('inv', cnt.device)[None]).all(-1)
            assert bool(hit.any(1).all()), 'Test 62 xcls62: sampled inner group is not an inner multiset'
            out = CM62.NCLS + hit.long().argmax(1)
        if dbg is not None:
            dbg.append((b.clone(), xbits.clone(), out.clone()))
        return out

    _states62 = pret52.index_nll(_PS62)

    def states62(self, enc, geo):
        """(g, sig) of the T51 pass without the kinematic densities (eager)."""
        geo['_states62'] = True
        try:
            _, o = type(self)._states62(self, enc, geo, aux=0.0)
        finally:
            geo.pop('_states62', None)
        return o['g59'], o['sig59']

    # ============================================================================================ likelihood
    def nll(self, enc, geo, aux=0.0, diag=False):
        f = self.__dict__.get('_nll51c')
        c = geo.pop('c62', None)
        geo.pop('c61', None)
        try:
            if f is not None and not self.__dict__.get('_val59', False):
                total, out = f(enc, geo, aux=aux)
            else:
                total, out = type(self)._nll51(self, enc, geo, aux=aux)
        finally:
            if c is not None:
                geo['c62'] = c
        if not self.cmp_on or c is None:
            return total, out
        logp, info = self._cmp62(enc, geo, out, c)
        base = -out['lp_split'].sum(1)
        tot = torch.where(c['has_grp'], total - base - logp, total - logp)
        out.update(info)
        out['nll59'] = tot - (total - base)                  # = -log p(x, z) (T51 aux term excluded)
        return tot, out

    def struct_nll(self, enc, geo, g=None, sig=None):
        """Stage 2a: -(structure log-probabilities on z's path) per row [B] (class gate + inner decisions + pointer steps),
        with the GRU states from states62 (no gradient into the trunk; the structure heads detach their inputs anyway)."""
        c = geo['c62']
        if g is None:
            with torch.no_grad():
                g, sig = self.states62(enc, geo)
        Mb = c['Mb']
        ldt, lin, lst, info = self._struct62(g, sig, c, Mb)
        B = c['B']
        Tv = torch.cat((ldt, lin, lst))
        lps = torch.zeros(B, dtype=torch.float64, device=g.device).index_add(0, c['s_row'], Tv[c['s_ref']])
        info.update(ce_cls=-ldt.sum().detach(), ce_inner=-lin.sum().detach(), ce_ptr=-lst.sum().detach())
        return -lps, info

    def _terms61(self, enc, geo, out, c):
        """pret61._cmp61's split / object term block (verbatim): log densities of every path term [NT]."""
        g, sig = out['g59'], out['sig59']
        lp = out['lp_split']
        B, Mb = lp.shape
        self.__dict__['_md61'] = geo['cst']['m'][:, :Mb].double()
        dev, dd = g.device, torch.float64
        az, _ = self.absent()
        NT = c['NT']
        ls = torch.full((NT,), -math.inf, dtype=dd, device=dev)
        info = {}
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
            if 't_xs2' in c:
                ir = c['t_remx'][vi].nonzero().flatten()
                if len(ir):
                    k_ = vi[ir]
                    gtr = self._grole(g[tb[ir], tj[ir]], c['t_rolex2'][k_])
                    hR = self._hX(gtr, sig, tb[ir], tj[ir], c['t_xbits2'][k_], c['t_gbits2'][k_], c['t_xfeat2'][k_], Mb,
                                  **self._xcls_tf(c, 't_xcls2', k_))
                    lr_, vr_ = self.xs_head.log_prob_xi(hR, c['t_xs2'][k_], torch.zeros_like(c['t_xs2'][k_]), c['t_xshi2'][k_])
                    lxi = lxi.index_put((ir,), torch.where(vr_ & zpres[ir] & ~hp[ir], lr_.double(), torch.full_like(lr_.double(), -math.inf)))
            lf = torch.where(zpres, lxi, torch.zeros_like(lxi)) + self._split_logf(
                gt, zs, cs, c['t_logY'][vi], c['t_refp'][vi], c['t_refr'][vi], c['t_phi'][vi]) - c['t_logrho'][vi]
            icp = c['t_comp'][vi].nonzero().flatten()
            if len(icp):
                k_ = vi[icp]
                gtx = self._grole(g[tb[icp], tj[icp]], c['t_rolex'][k_])
                hX = self._hX(gtx, sig, tb[icp], tj[icp], c['t_xbits'][k_], c['t_gbits'][k_], c['t_xfeat'][k_], Mb,
                              **self._xcls_tf(c, 't_xcls', k_))
                lx, vx = self.xs_head.log_prob_xi(hX, c['t_xs'][k_], torch.zeros_like(c['t_xs'][k_]), c['t_xshi'][k_])
                lx = torch.where(vx, lx.double(), torch.full_like(lx.double(), -math.inf)) - torch.log(2 * c['t_Mo'][k_])
                lf = lf.index_put((icp,), lf[icp] + lx)
                info['c61_lx'] = torch.full((NT,), math.nan, dtype=dd, device=dev).index_put((k_,), lx.detach())
            lf = torch.where(torch.isnan(lf), torch.full_like(lf, -math.inf), lf)
            ls = ls.index_put((vi,), lf)
            ls, info62 = ch62.mix(self, c, g, sig, ls, vi, lxi)      # Change 2: K != 0 main terms -> T51's mixture on S'
            info.update(info62)
        return ls, info

    def _xcls_tf(self, c, key, k_):
        if not self.xscls_on:
            return {}
        if key not in c:
            raise KeyError(f'Test 62 xcls62: geometry lacks {key} (build it with SC_XSCLS62=1)')
        cl = c[key][k_]
        assert bool((cl >= 0).all()), ('Test 62 xcls62: composite term without a class', key)
        return dict(cls=cl)

    def _cmp62(self, enc, geo, out, c):
        lp, lpt = out['lp_split'], out['lp_pre59']
        B, Mb = lp.shape
        dev, dd = lp.device, torch.float64
        ls, info = self._terms61(enc, geo, out, c)
        ldt, lin, lst, info2 = self._struct62(out['g59'], out['sig59'], c, Mb)
        info.update(info2)
        Tv = torch.cat((torch.zeros(1, dtype=dd, device=dev), lp.double().reshape(-1), lpt.double().reshape(-1), ls, ldt, lin, lst))
        logp = torch.zeros(B, dtype=dd, device=dev).index_add(0, c['path_row'], Tv[c['path_ref']])
        info.update(c62_ls=ls, c62_ldt=ldt, c62_lin=lin, c62_lst=lst, c62_logp=logp)
        return logp, info

    # ------------------------------------------------------------------------------------------- structure terms
    def _cls_logits(self, hctx):
        return self.gcls62(hctx).double()

    @staticmethod
    def cls_logp(z, adm, ch):
        """log p(choice) of the class gate with unnormalised masking: z [N, 1 + NC] logits, adm [N, NC], ch [N] (-1 = none)."""
        lse = torch.logsumexp(z, -1)
        zc = z[:, 1:]
        lopen = zc.gather(1, ch.clamp_min(0)[:, None])[:, 0] - lse
        zn = torch.cat((z[:, :1], torch.where(adm, torch.full_like(zc, -math.inf), zc)), -1)
        lnone = torch.logsumexp(zn, -1) - lse
        return torch.where(ch < 0, lnone, lopen)

    def _gin_logits(self, hctx, cls):
        return self.gin62(torch.cat((hctx, self.cemb62(cls)), -1)).double()

    def _ptr_scores62(self, hs, stf, sm, opf, cand, ce):
        return self.ptr62(torch.cat((hs, stf.to(self.dt), sm, opf.to(self.dt), cand, ce), -1))[:, 0].double()

    def _struct62(self, g, sig, c, Mb):
        dev, dd = g.device, torch.float64
        info = {}
        ND, NI, NS = c['ND'], c['NI'], c['st_n']
        ldt = torch.zeros(ND, dtype=dd, device=dev)
        lin = torch.zeros(NI, dtype=dd, device=dev)
        lst = torch.zeros(NS, dtype=dd, device=dev)
        hctx = None
        if c['g_n']:
            hctx = self._gate_ctx(g, sig, c['g_b'], c['g_j'], c['g_win0'], c['g_wflags'], c['g_feat'], Mb)
        if ND:
            z = self._cls_logits(hctx[c['d_g']])
            ldt = self.cls_logp(z, c['d_adm'], c['d_cls'])
            lse = torch.logsumexp(z, -1, keepdim=True)
            pc = torch.where(c['d_adm'], torch.exp(z[:, 1:] - lse), torch.zeros_like(z[:, 1:]))
            info['c62_pcls'] = pc.detach()                     # teacher-forced class probabilities per main gate
            info['c62_po'] = pc.sum(1).detach()
            info['c62_n_open'] = (c['d_cls'] >= 0).sum()
        if NI:
            zi = self._gin_logits(hctx[c['id_g']], c['id_cls'])
            zo = zi[c['io_s'], c['io_code']]
            lsm = _segment_logsoftmax(zo, c['io_s'], NI)
            lin = lsm[c['id_ch']]
        if NS:
            st_g = c['st_g']
            gs = self.gsig59(sig.detach())
            sm = self._sigmean(gs, c['g_b'][st_g], c['st_P'], Mb)
            op_s, op_slot = c['op_s'], c['op_slot']
            cand = gs[c['op_b'], op_slot]
            ce = self.cemb62(c['st_cls'])
            zp = self._ptr_scores62(hctx[st_g][op_s], c['st_feat'][op_s], sm[op_s], c['op_feat'], cand, ce[op_s])
            lsm = _segment_logsoftmax(zp, op_s, NS)
            lst = lsm[c['st_ch']]
        return ldt, lin, lst, info

    # ============================================================================================ sampler
    def _c59_init(self, B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep):
        super()._c59_init(B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep)
        if self._c59 is not None:
            st = self._c59
            S = st['act'].shape[1]
            st['cls'] = torch.full((B, S), -1, dtype=torch.int64, device=dev)
            st['pdir'] = torch.zeros(B, S, CM62.NSP, dtype=torch.int64, device=dev)
            st['pinn'] = torch.zeros(B, S, CM62.NIN, dtype=torch.int64, device=dev)
            st['clsj'] = torch.full((B, M), -1, dtype=torch.int64, device=dev)

    def _draw_cat(self, logits, ok=None):
        """One draw per row from softmax(logits) (masked to ok if given), with the structure generator."""
        z = logits if ok is None else torch.where(ok, logits, torch.full_like(logits, -math.inf))
        pr = torch.softmax(z, -1)
        cum = pr.cumsum(-1)
        u = torch.rand(len(z), dtype=torch.float64, device=z.device, generator=self._c59['gen'])
        k = (cum <= (u * cum[:, -1])[:, None]).sum(1).clamp_max(z.shape[1] - 1)
        if ok is not None:                                    # float edge: never land on a masked entry
            bad = ~ok.gather(1, k[:, None])[:, 0]
            if bool(bad.any()):
                k = torch.where(bad, ok.long().argmax(1), k)
        return k

    def _draw_members62(self, hctx, sig, orow, win0, M, md, kind, j, cls, cand, need):
        """Members of the groups opened at slot j (top: kind 0, cand = window bits; inner: kind 1, cand = the top's remaining
        bits), one at a time: options = need_options_t (cmp62.need_options); single options forced; ptr62 otherwise."""
        st = self._c59
        dev = hctx.device
        N = len(orow)
        P = torch.full((N,), 1 << j, dtype=torch.int64, device=dev)
        last = torch.full((N,), j, dtype=torch.int64, device=dev)
        need = need.clone()
        gs = self.gsig59(sig)
        ce = self.cemb62(cls)
        sp = st['sp'][orow]
        L = float(CM61.LWIN)
        one = torch.ones(1, dtype=torch.int64, device=dev)
        for _ in range(CM61.KMAX):
            left = need.sum(1)
            act = left > 0
            if not bool(act.any()):
                break
            ok = BL62.need_options_t(cand & ~P, need, last, sp) & act[:, None]
            nopt = ok.sum(1)
            assert bool((nopt[act] >= 1).all()), 'Test 62 sampler: dead pointer state'
            pick = torch.where(act, ok.long().argmax(1), torch.full_like(last, -1))
            multi = (nopt >= 2).nonzero().flatten()
            if len(multi):
                oa, ok_ = ok[multi].nonzero(as_tuple=True)
                ra = orow[multi]
                Pm = P[multi]
                stf = torch.stack((GO.popcount(Pm, M).double() / CM61.KMAX, GO.sum_m(md, ra, Pm, M), torch.full_like(Pm, kind).double(),
                                   (last[multi] - win0[multi]).double() / L, nopt[multi].double() / L, left[multi].double() / CM61.KMAX), -1)
                sm = self._sigmean(gs, ra, Pm, M)
                ob = ra[oa]
                opf = torch.stack((torch.zeros(len(oa), dtype=torch.float64, device=dev), (ok_ - win0[multi][oa]).double() / L,
                                   (ok_ - last[multi][oa]).double() / L, md[ob, ok_]), -1)
                zs = self._ptr_scores62(hctx[multi][oa], stf[oa], sm[oa], opf, gs[ob, ok_], ce[multi][oa])
                lsm = _segment_logsoftmax(zs, oa, len(multi))
                Z = torch.full((len(multi), M), -math.inf, dtype=torch.float64, device=dev)
                Z[oa, ok_] = lsm
                k = self._draw_cat(Z, ok[multi])
                pick[multi] = k
            pa = pick.clamp_min(0)
            P = torch.where(act, P | (one << pa), P)
            last = torch.where(act, pa, last)
            spk = sp.gather(1, pa[:, None])[:, 0]
            need = need - torch.nn.functional.one_hot(spk, CM62.NSP) * act[:, None].long()
        assert not bool(need.any())
        return P

    def _rem_set62(self, rows, s_, Rr, yes):
        """61' remainder bookkeeping for the coming split draw (self._rx, read by pret61._c59_draw_split): rows where the rest
        Rr is the forced last inner group draw its excess with xs_head. Same fields as pret61._rem_decide."""
        st = self._c59
        dev = rows.device
        B = st['act'].shape[0]
        mask = torch.zeros(B, dtype=torch.bool, device=dev)
        mask[rows[yes]] = True
        bits = torch.zeros(B, dtype=torch.int64, device=dev); bits[rows] = Rr
        MS = torch.zeros(B, dtype=torch.float64, device=dev); MS[rows] = st['Mc'][rows, s_]
        sz = torch.zeros(B, dtype=torch.int64, device=dev); sz[rows] = GO.popcount(st['bits'][rows, s_], st['M'])
        self.__dict__['_rx'] = dict(mask=mask, bits=bits, MS=MS, sizeS=sz)

    def _forced_rem62(self, rows, s_):
        st = self._c59
        return (st['pdir'][rows, s_].sum(-1) == 0) & (st['pinn'][rows, s_].sum(-1) == 1)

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
        st['md'], st['M'], st['j'] = md, M, j
        self.__dict__['_rx'] = None
        self.__dict__['_md61'] = md
        r_all = torch.arange(B, device=dev)
        dep = (n - 1).clamp_min(0)
        mdep, adep = md[r_all, dep], st['adep']
        one = torch.ones_like(n)
        suffix = lambda k: ((one << (n - 1).clamp_min(0)) - 1) & ~((one << k) - 1)  # noqa: E731
        spj = st['sp'][:, j]

        def claimed():
            return torch.where(st['act'], st['R'], torch.zeros_like(st['R'])).sum(1)

        def owner_of():
            own = st['act'] & ((st['R'] >> j) & 1).bool()
            return own.any(1), own.float().argmax(1)

        def P_main():
            return Rt - torch.where(st['act'][..., None], st['P'], torch.zeros_like(st['P'])).sum(1)
        K = claimed()
        has_own, ow = owner_of()
        # ------------------------------------------------------------ class gate (main context (j, K))
        main_rows = rows & ~has_own
        adm = BL62.class_adm_t(st['sp'], st['eb'], K, torch.full_like(n, j), n)
        gate_rows = main_rows & adm.any(1)
        if bool(gate_rows.any()):
            gr = gate_rows.nonzero().flatten()
            z_ = torch.zeros_like(gr)
            feat, win0, wflags = self._smp_gate_fields(gr, z_, j, K[gr], z_, z_, P_main()[gr], torch.zeros(len(gr), dtype=dd, device=dev),
                                                      n, md, mdep, p, M, Mu, mj, Aj, W, kmag)
            hctx = self._gate_ctx_s(g[gr], sig, gr, win0, wflags, feat, M)
            k = self._draw_cat(self._cls_logits(hctx))                  # full softmax; an inadmissible class -> none
            cl = k - 1
            op = (cl >= 0) & adm[gr].gather(1, cl.clamp_min(0)[:, None])[:, 0]
            if bool(op.any()):
                oi = op.nonzero().flatten()
                orow, oc = gr[oi], cl[oi]
                Kr = K[orow]
                cand = suffix(j + 1)[orow] & ~Kr & st['eb'][orow] & ((one[orow] << min(j + CM61.LWIN, 62)) - 1)
                need = BL62._t('top', dev)[oc] - torch.nn.functional.one_hot(spj[orow], CM62.NSP)
                Csel = self._draw_members62(hctx[oi], sig, orow, win0[oi], M, md, 0, j, oc, cand, need)
                s_new = self._c59_free(orow)
                if self.xscls_on:                             # 2b: the excess head of this top sees the drawn class
                    cx = torch.full((B,), -1, dtype=torch.int64, device=dev); cx[orow] = oc
                    self.__dict__['_xcls62ctx'] = cx
                try:
                    self._c59_open_top(orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M)
                finally:
                    self.__dict__['_xcls62ctx'] = None
                assert bool((st['bits'][orow, s_new] == Csel).all())
                st['cls'][orow, s_new] = oc
                st['pdir'][orow, s_new] = BL62._t('dir', dev)[oc]
                st['pinn'][orow, s_new] = BL62._t('cinn', dev)[oc]
                st['clsj'][orow, j] = oc
                has_own, ow = owner_of()
        # ------------------------------------------------------------ inner decisions (owner a top with |R| >= 2)
        o_R = st['R'][r_all, ow]
        trow = rows & has_own & (st['depth'][r_all, ow] == 1) & (GO.popcount(o_R, M) >= 2)
        if bool(trow.any()):
            kr = trow.nonzero().flatten()
            sk = ow[kr]
            x = spj[kr]
            okd = st['pdir'][kr, sk].gather(1, x[:, None])[:, 0] > 0
            oki = (st['pinn'][kr, sk] > 0) & (BL62._t('inv', dev)[:, x].T > 0)
            opt = torch.cat((okd[:, None], oki), 1)
            nopt = opt.sum(1)
            assert bool((nopt >= 1).all()), 'Test 62 sampler: no inner option'
            feat, win0, wflags = self._smp_gate_fields(kr, torch.ones_like(kr), j, st['bits'][kr, sk], st['R'][kr, sk], st['ns'][kr, sk],
                                                      st['P'][kr, sk], st['Mc'][kr, sk], n, md, mdep, p, M, Mu, mj, Aj, W, kmag)
            hctx = self._gate_ctx_s(g[kr], sig, kr, win0, wflags, feat, M)
            choice = opt.long().argmax(1)
            mi = (nopt >= 2).nonzero().flatten()
            if len(mi):
                choice[mi] = self._draw_cat(self._gin_logits(hctx[mi], st['cls'][kr[mi], sk[mi]]), opt[mi])
            inn = (choice >= 1).nonzero().flatten()
            if len(inn):
                orow, sw, s = kr[inn], sk[inn], choice[inn] - 1
                need = BL62._t('inv', dev)[s] - torch.nn.functional.one_hot(x[inn], CM62.NSP)
                Ds = self._draw_members62(hctx[inn], sig, orow, win0[inn], M, md, 1, j, st['cls'][orow, sw], st['R'][orow, sw] & ~jb, need)
                st['pinn'][orow, sw, s] -= 1
                Rb_ = st['R'][orow, sw]
                assert not bool((Ds == Rb_).any()), 'Test 62 sampler: inner group equal to the rest at its first slot'
                rx = self._forced_rem62(orow, sw)
                self._rem_set62(orow, sw, Rb_ & ~Ds, rx)
                self._c59_open_sub(orow, sw, Ds, j, g, sig, md, kmag, W, M)
                self.__dict__['_rx'] = None
                st['pinn'][orow[rx], sw[rx]] = 0
                self._rem_open(orow, sw, rx, Rb_ & ~Ds, j)
                has_own, ow = owner_of()
        # ------------------------------------------------------------ emission of slot j (pret61's block; forced remainder)
        o_R = st['R'][r_all, ow]
        nR = GO.popcount(o_R, M)
        crow = rows & has_own
        K2 = claimed()
        mrow = rows & ~has_own & (K2 != 0)
        pj = torch.full((B, 4), math.nan, dtype=dd, device=dev)
        cr = (crow & (nR == 1)).nonzero().flatten()
        if len(cr):
            pj[cr] = st['P'][cr, ow[cr]]
            d1c = cr[st['depth'][cr, ow[cr]] == 1]
            if len(d1c):                                      # last direct member of a top: class bookkeeping
                st['pdir'][d1c, ow[d1c]] -= torch.nn.functional.one_hot(spj[d1c], CM62.NSP)
                assert bool((st['pdir'][d1c, ow[d1c]] == 0).all() & (st['pinn'][d1c, ow[d1c]] == 0).all())
            self._c59_close(cr, ow[cr])
        er = (crow & (nR >= 2)).nonzero().flatten()
        if len(er):
            s_ = ow[er]
            rest = st['R'][er, s_] & ~jb
            d1 = st['depth'][er, s_] == 1
            rxe = torch.zeros(len(er), dtype=torch.bool, device=dev)
            if bool(d1.any()):
                i1 = d1.nonzero().flatten()
                st['pdir'][er[i1], s_[i1]] -= torch.nn.functional.one_hot(spj[er[i1]], CM62.NSP)
                assert bool((st['pdir'][er[i1], s_[i1]] >= 0).all())
                rxe[i1] = self._forced_rem62(er[i1], s_[i1])
                self._rem_set62(er[i1], s_[i1], rest[i1], rxe[i1])
            nrest = GO.popcount(rest, M)
            srest = GO.sum_m(md, er, rest, M)
            rk = torch.where(nrest == 1, torch.full_like(nrest, GO.REST_FIXED), torch.full_like(nrest, GO.REST_FREE))
            Ps = st['P'][er, s_]
            Ms = mass_of(Ps)
            zb = torch.zeros_like(nrest, dtype=torch.bool)
            role = GO.role_feats(torch.where(st['depth'][er, s_] == 2, 3, 2), Ms, st['Mc'][er, s_], Ms - md[er, j] - srest, nrest,
                                 GO.popcount(st['bits'][er, s_], M), zb, zb)
            po_, rec_, ok_ = self._c59_draw_split(er, g[er], sig, Ps, md[er, j], srest, srest, rk, srest, kmag[er], W[er], role)
            self.__dict__['_rx'] = None
            pj[er] = torch.where(ok_[:, None], po_, torch.full_like(po_, math.nan))
            st['P'][er, s_] = rec_
            st['R'][er, s_] = rest
            if bool(rxe.any()):
                ir = rxe.nonzero().flatten()
                st['pinn'][er[ir], s_[ir]] = 0
                self._rem_open(er, s_, rxe, rest, j)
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
            po_, rec_, ok_ = ch62.draw(self, mr, g[mr], sig, Pm, md[mr, j], lo, A, rk, mdep[mr], kmag[mr], W[mr], role, p, m, mask, j,
                                       stats)                 # Change 2: T51's channels on S' (plain = _c59_draw_split)
            pj[mr] = torch.where(ok_[:, None], po_, torch.full_like(po_, math.nan))
        em = crow | mrow
        st['code'][:, j] |= torch.where(crow, 4, 0) | torch.where(mrow, 8, 0)
        st['cmask'] = em
        st['pj'] = pj
        stats['c59_code'] = st['code']
        stats['c59_top'] = st['topbits']
        stats['c59_sub'] = st['subbits']
        stats['c61_rem'] = st['rembits']
        stats['c62_cls'] = st['clsj']
        opened = (st['code'] & 1) > 0
        stats['switch'] = torch.where(opened.any(1), opened.float().argmax(1), torch.full_like(opened[:, 0], -1, dtype=torch.long))
        if 'hazard' not in stats:
            stats['hazard'] = torch.full(opened.shape, math.nan, dtype=torch.float64, device=opened.device)
        return forced | em, drawn & ~em
