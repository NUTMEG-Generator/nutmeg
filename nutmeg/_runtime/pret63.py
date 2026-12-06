"""Test 63 O1 (DESIGN63): OBJECT-ORDER composites, config M0fRgEWTO63.

The model is pret62.PRET (Test 62 2b kinematics: T51 chain + parsed composites with the 61' term machinery and the xcls62
excess-head class embedding; Change 2 off, SC_CH62=0) with its class-first STRUCTURE heads removed (gsig59, gtrunk59, gcls62,
cemb62, ptr62, gin62), given the species COUNTS (C''s count encoder, pret63c / chooser63, unmodified copies from sourceC), and
with the CHOOSER: at every object step one categorical over the catalog classes still in the remaining counts (free particles;
chooser63's species part, identical in architecture and initialisation to C''s) and the VOC62 nested classes whose top
multiset fits in the remaining species-code counts (the n_extra = 32 appended options, zero-initialised).
Rows arrive in the flattened object order (bld63): every group is contiguous in its canonical internal order, so outside a
group K = 0 always and the member pointer / inner decisions are deterministic (no terms).
log p(x, z) = sum over object steps of log chooser(target)                                 (geo['c63o'], chooser63.tf_logits)
            + T51 terms of the free slots (lp; the tail mixture where the last two independent slots are free)
            + the composite kinematic terms of every group (K_OT opening + excess head with the class embedding, K_SOT inner
              openings, K_MEM member splits, closures; the 61' remainder flag)  (geo['c62'] path refs of kinds lp / lpt / t).
Sampler: pret31.sample with T51's patches, pret59's composite hooks and pret63c's chooser hooks; a class pick places the
class's members (canonical layout, class_plan) at j .. j + L - 1 and the composite hook (_forced_hook: pret62's with the gate,
pointer and inner decisions forced by the plan) expands the group immediately."""
from __future__ import annotations

import math

import torch

import bld61 as BL61
import bld62 as BL62
import cmp62 as CM62
import pret31 as P31
import pret52
import pret59 as P59
import pret62 as P62
import pret63c as PC
import chooser63 as CH
from patch33 import patched
from pret59 import GO, mass_of

STRUCT62 = P62.STRUCT62
NEW63 = ('role59', 'xin59', 'xs_head', 'xcls62', 'ch63')    # new modules at SC_NEW_LR (C': ch63 in its new-module group too)
NL = chr(10)

# T51 likelihood: pret52._P51 + pret59's pre-tail anchor + C''s count encoder + both exports
_P63O = list(P59._P59[:-1]) + [
    ('        tokens, s = self.encoder(*enc)' + NL, '        tokens, s = self._c63_encode(enc, geo)' + NL),
    ('        out.update(lp_split=lp, Lg=Lg, Gg=Gg, logg_plain=logg_plain)' + NL,
     '        out.update(lp_split=lp, Lg=Lg, Gg=Gg, logg_plain=logg_plain, lp_pre59=_lp_pre59, g59=g, sig59=sig,' + NL +
     '                   c63=dict(g=g, tokens=tokens, s=s, zs=zs, cs=cs, zpres=zpres, act=act, slot=enc[2]))' + NL)]
assert P59._P59[:-2] == pret52._P51 and P59._P59[-1][0] == _P63O[-1][0]

# sampler: T51's patches (pret63c._S51 = pret59's first five), C''s encoder / chooser hooks, pret59's composite hooks
_S63O = PC._S51 + [
    ('        tokens, s = self.encoder(*enc)' + NL, '        tokens, s = self._c63_encode_smp(enc, chart)' + NL),
    ('        jj = torch.arange(M, device=dev)' + NL,
     '        jj = torch.arange(M, device=dev)' + NL +
     '        self._c59_init(B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, st["m_anchor"].double()[r, dep])' + NL +
     '        self._c63_init(st, tokens, s, sig, chart, mask, n)' + NL),
    ('            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]' + NL,
     '            self._c63_step(j, act, Mc, W, kmag, p, mask, n, prev, tokens, st)' + NL +
     '            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]' + NL),
    ('            g = h_[:, 0]' + NL,
     '            g = h_[:, 0]' + NL +
     '            self._c63_g = g' + NL +
     '            forced, drawn = self._c59_hook(g, j, act, forced, drawn, p, R, m, n, mask, var_dep, W, kmag, Mu, mj, loj, Aj, Ptot, stats)' + NL),
    ("q = torch.einsum('nxy,ny->nx', Lj[fq], prefix_p[fq, j].double())",
     "q = torch.einsum('nxy,ny->nx', Lj[fq], self._c59_src(prefix_p, fq, j))")]


class PRET(P62.PRET):
    def __init__(self, context_width, capacity, n_modes, **kw):
        kw.pop('o63', None)
        super().__init__(context_width, capacity, n_modes, **kw)
        assert not getattr(self, 'ch62_on', False), 'Test 63 O1: Change 2 is removed (run with SC_CH62=0)'
        assert self.xscls_on, 'Test 63 O1: the excess head takes the class embedding (run with SC_XSCLS62=1)'
        for nm in STRUCT62:                                   # class gate, member pointer, inner decisions: replaced
            delattr(self, nm)
        # the chooser, exactly as pret63c.PRET builds it (own RNG fork), with the 32 class options appended
        self.c63 = True
        n_tok = int(self.encoder.norm.normalized_shape[0])
        self.ch63 = CH.Chooser(self.gru.hidden_size, n_tok, n_tok, n_extra=CM62.NCLS)
        self.count_enc = True
        self.mask_classes = False                             # checks: classes masked to probability 0 (O1 -> C')
        self._c63s = None
        self._c63_g = None
        self._o63plan = None

    def em_params(self):
        return []

    def new59_params(self):
        return [p for n, p in self.named_parameters() if n.split('.')[0] in NEW63]

    def new63_params(self):
        return list(self.ch63.parameters())

    @staticmethod
    def em_loss(out):
        return None

    _c63_encode = PC.PRET._c63_encode
    _c63_encode_smp = PC.PRET._c63_encode_smp
    _nll51 = pret52.index_nll(_P63O)

    # ------------------------------------------------------------------------------------------------ chooser (TF)
    def _class_adm(self, cnt_sp):
        """VOC62 class admissibility from remaining species-code counts [N, NSP] -> bool [N, NCLS]."""
        adm = (BL62._t('top', cnt_sp.device)[None] <= cnt_sp[:, None, :]).all(-1)
        if self.mask_classes:
            adm = torch.zeros_like(adm)
        return adm

    def chooser_logp(self, out, geo, o):
        """log chooser(target) per object step [NO] and the per-row sum [B]."""
        B = out['lp_split'].shape[0]
        dev = out['lp_split'].device
        if o['o_n'] == 0:
            return torch.zeros(0, dtype=torch.float64, device=dev), torch.zeros(B, dtype=torch.float64, device=dev)
        assert int(o['ncat']) == self.ch63.n_types
        logits, cnt = CH.tf_logits(self, out, geo, o['o_b'], o['o_j'])
        adm = torch.cat((cnt > 0, self._class_adm(o['o_cnt'])), 1)
        lp = CH.masked_log_softmax(logits, adm).gather(1, o['o_tgt'][:, None])[:, 0]
        row = torch.zeros(B, dtype=torch.float64, device=dev).index_add(0, o['o_b'], lp)
        return lp, row

    # ------------------------------------------------------------------------------------------------ likelihood
    def nll(self, enc, geo, aux=0.0, diag=False):
        f = self.__dict__.get('_nll51c')
        c = geo.pop('c62', None)
        o = geo.pop('c63o', None)
        geo.pop('c61', None)
        try:
            if f is not None and not self.__dict__.get('_val59', False):
                total, out = f(enc, geo, aux=aux)
            else:
                total, out = type(self)._nll51(self, enc, geo, aux=aux)
        finally:
            if c is not None:
                geo['c62'] = c
            if o is not None:
                geo['c63o'] = o
        assert o is not None, 'Test 63 O1: the geometry lacks the object steps (bld63.install)'
        lpo, lch = self.chooser_logp(out, geo, o)
        out['o63_lp'] = lpo
        out['ce63'] = -lch
        kin = -out['lp_split'].sum(1)
        if c is not None and bool(c['has_grp'].any()):
            lp, lpt = out['lp_split'], out['lp_pre59']
            B, Mb = lp.shape
            dev, dd = lp.device, torch.float64
            ls, info = self._terms61(enc, geo, out, c)
            Tv = torch.cat((torch.zeros(1, dtype=dd, device=dev), lp.double().reshape(-1), lpt.double().reshape(-1), ls))
            kr = c['path_ref'] < Tv.shape[0]                 # kinematic references only (lp, lpt, terms)
            logp = torch.zeros(B, dtype=dd, device=dev).index_add(0, c['path_row'][kr], Tv[c['path_ref'][kr]])
            kin = torch.where(c['has_grp'], -logp, kin)
            total = torch.where(c['has_grp'], total - (-lp.sum(1)) - logp, total)
            out.update(info)
            out.update(c63_ls=ls, c63_logp=logp)
        out['kin63'] = kin
        out['nll59'] = kin - lch
        return total - lch, out

    # ------------------------------------------------------------------------------------------------ sampler
    _sample63 = torch.no_grad()(patched(P31, P31.PRET, 'sample', _S63O))

    def sample(self, enc, chart, *args, **kwargs):
        """pret63c.PRET.sample (C''s wrapper: canonical start, chooser generator, standard format under EVAL_MAP) with the chart's
        classes as int64 (the lane's charts carry int16 classes; pret63c.slot_map builds int keys up to 2^20)."""
        if 'classes' in chart and chart['classes'].dtype != torch.long:
            chart = dict(chart, classes=chart['classes'].long())
        return PC.PRET.sample(self, enc, chart, *args, **kwargs)
    _c63_place = PC.PRET._c63_place
    _c63_step = PC.PRET._c63_step

    def _c63_init(self, st, tokens, s, sig, chart, mask, n):
        PC.PRET._c63_init(self, st, tokens, s, sig, chart, mask, n)
        S = self._c63s
        B, M = mask.shape
        dev = mask.device
        if self._c59 is not None:                             # pret59's per-slot species codes follow the swaps
            S['arrays'].append(self._c59['sp'])
        self._o63plan = dict(cls=torch.full((B, M), -1, dtype=torch.long, device=dev),
                             inner=torch.full((B, M), -1, dtype=torch.long, device=dev),
                             glen=torch.zeros(B, M, dtype=torch.long, device=dev))
        S['gend'] = torch.zeros(B, dtype=torch.long, device=dev)          # first position after the last placed group
        S['spc'] = BL61.spc_table(dev)

    def _c63_skip(self, j, act):
        """Rows whose slot j is inside a group placed earlier, and rows already broken (non-finite GRU state after a failed
        draw: the event is failed; no choice is applied, so no garbage pick reaches _c63_place)."""
        skip = j < self._c63s['gend']
        g = self._c63_g
        if j > 0 and g is not None:
            skip = skip | ~torch.isfinite(g).all(1)
        return skip

    def _c63_logits(self, j, act, Mc, W, kmag, p, mask, n, prev, tokens, st):
        logits, adm = PC.PRET._c63_logits(self, j, act, Mc, W, kmag, p, mask, n, prev, tokens, st)
        S = self._c63s
        NT = self.ch63.n_types
        cnt = S['cnt']                                        # remaining catalog-class counts [B, NT]
        cnt_sp = torch.zeros(cnt.shape[0], CM62.NSP, dtype=cnt.dtype, device=cnt.device).index_add(
            1, S['spc'][:NT].clamp(0, CM62.NSP - 1), cnt)
        adm[:, NT:] = self._class_adm(cnt_sp.long())
        adm[~torch.isfinite(logits).all(1)] = False           # a row broken by an earlier failed draw (NaN features): no choice
        return logits, adm

    def _c63_apply(self, j, rows, k):
        S = self._c63s
        NT = self.ch63.n_types
        S['chosen'][:, j] = torch.where(rows, k, S['chosen'][:, j])
        free = rows & (k < NT)
        if bool(free.any()):
            self._c63_place(free, j, k.clamp_max(NT - 1))
        grp = rows & (k >= NT)
        if not bool(grp.any()):
            return
        plan = self._o63plan
        M = S['cls'].shape[1]
        ar = torch.arange(M, device=rows.device)
        for r_ in grp.nonzero().flatten().tolist():
            c = int(k[r_]) - NT
            seq, start = class_plan(c)
            one = torch.zeros_like(rows)
            one[r_] = True
            for i, (spc, s_in) in enumerate(zip(seq, start)):
                cand = (S['spc'][S['cls'][r_]] == spc) & (ar >= j + i) & S['free'][r_]
                assert bool(cand.any()), ('Test 63 O1 sampler: class member not in the remaining counts', r_, c, spc)
                cl = S['cls'][r_, int(cand.to(torch.int8).argmax())]
                self._c63_place(one, j + i, cl.expand(rows.shape[0]).clone())
                plan['inner'][r_, j + i] = s_in
            plan['cls'][r_, j] = c
            plan['glen'][r_, j] = len(seq)
            S['gend'][r_] = j + len(seq)


# ================================================================================================ sampler: class plans
_PLAN = {}


def class_plan(cls):
    """Canonical slot layout of class cls (obj63 rule): species codes of its slots in order, and for each slot the inner
    multiset index that STARTS there (-1 elsewhere). Inner groups first (ascending inner multiset index; members by species
    code), then the direct members by species code."""
    CM62.ensure()
    if cls in _PLAN:
        return _PLAN[cls]
    c = CM62.CLASSES[cls]
    inn = sorted(int(i) for i in c['inner_idx'])
    seq, start = [], []
    for i in inn:
        ms = sorted(int(x) for x in CM62.INNERS[i])
        start += [i] + [-1] * (len(ms) - 1)
        seq += ms
    d = sorted(int(x) for x in c['direct'])
    seq += d
    start += [-1] * len(d)
    assert sorted(seq) == sorted(int(x) for x in c['top']), (cls, seq, c['top'])
    _PLAN[cls] = (seq, start)
    return _PLAN[cls]


def _forced_hook(self, g, j, act, forced, drawn, p, Rt, m, n, mask, var_dep, W, kmag, Mu, mj, loj, Aj, Ptot, stats):
    """pret62._c59_hook with the structure FORCED by the object plan (self._o63plan: cls [B, M] class opened at slot j or -1,
    inner [B, M] inner multiset starting at j or -1, glen [B, M] group length at its first slot): the top opens at its first
    slot with its members the next contiguous slots, inner groups open at their canonical first slots with contiguous members.
    The emission block (member splits, closures, the 61' forced remainder, opening draws with the excess head and the class
    embedding) is pret62's, unchanged. Main emissions are T51's (K = 0: every group is closed before the next object)."""
    st = self._c59
    if st is None:
        return forced, drawn
    plan = self._o63plan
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
    # ------------------------------------------------------------ forced top opening (the chooser's class pick)
    main_rows = rows & ~has_own
    assert not bool((main_rows & (K != 0)).any()), 'Test 63 O1 sampler: a main emission inside an open group'
    oc_all = plan['cls'][:, j]
    op = main_rows & (oc_all >= 0)
    if bool(op.any()):
        orow = op.nonzero().flatten()
        oc = oc_all[orow]
        L = plan['glen'][orow, j]
        Csel = ((one[orow] << L) - 1) << j
        s_new = self._c59_free(orow)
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
    # ------------------------------------------------------------ forced inner openings (canonical layout)
    o_R = st['R'][r_all, ow]
    trow = rows & has_own & (st['depth'][r_all, ow] == 1) & (GO.popcount(o_R, M) >= 2)
    s_in = plan['inner'][:, j]
    irow = trow & (s_in >= 0)
    if bool(irow.any()):
        orow = irow.nonzero().flatten()
        sw, s = ow[orow], s_in[orow]
        size = BL62._t('inv', dev)[s].sum(1)
        Ds = ((one[orow] << size) - 1) << j
        assert bool(((st['R'][orow, sw] & Ds) == Ds).all()), 'Test 63 O1 sampler: inner group outside its top'
        st['pinn'][orow, sw, s] -= 1
        Rb_ = st['R'][orow, sw]
        assert not bool((Ds == Rb_).any()), 'Test 63 O1 sampler: inner group equal to the rest at its first slot'
        rx = self._forced_rem62(orow, sw)
        self._rem_set62(orow, sw, Rb_ & ~Ds, rx)
        self._c59_open_sub(orow, sw, Ds, j, g, sig, md, kmag, W, M)
        self.__dict__['_rx'] = None
        st['pinn'][orow[rx], sw[rx]] = 0
        self._rem_open(orow, sw, rx, Rb_ & ~Ds, j)
        has_own, ow = owner_of()
    # ------------------------------------------------------------ emission of slot j (pret62's block)
    o_R = st['R'][r_all, ow]
    nR = GO.popcount(o_R, M)
    crow = rows & has_own
    pj = torch.full((B, 4), math.nan, dtype=dd, device=dev)
    cr = (crow & (nR == 1)).nonzero().flatten()
    if len(cr):
        pj[cr] = st['P'][cr, ow[cr]]
        d1c = cr[st['depth'][cr, ow[cr]] == 1]
        if len(d1c):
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
    em = crow
    st['code'][:, j] |= torch.where(crow, 4, 0)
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


PRET._c59_hook = _forced_hook
