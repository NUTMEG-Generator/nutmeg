"""Test 63 arm C' (6 Nov 2026, config M0fRgEWTCp): T51 (pret52.PRET51I, config M0fRgEWT) given the species COUNTS instead
of the |p|-ranked species list, plus the species chooser (chooser63). Kinematics, channels and emission order (descending
CM |p|) are T51's; the species order is generated.

Likelihood: -log p(event) = T51's kinematic NLL (unchanged code, teacher forced on the true |p| order)
                           - sum_t log p_chooser(class_t | realised prefix, remaining counts).
Count conditioning (NOTES63_C.md section 1): T51's slot encoder is run on the multiset (chooser63.count_encode: no rank
embedding, canonical slot order), so a slot's token depends on its own species, the multiset and the initial state only.
Every other T51 input is already a function of the realised prefix and the remaining counts (suffix masses, budget,
lepton-W, recoil, partners, clusters, TR); the tail's slot b (a = n-3) is forced by the counts.

Sampler (pret31.sample with the pret50 / pret51 patches plus four hooks, patch33):
  the encoder line -> count encoder;
  after jj = arange(M): _c63_init (state: current class per position, permutation, remaining counts, lepton slot);
  before 'mj, loj, Aj = ...': _c63_step: one uniform per row, chooser logits + admissibility (_c63_logits), the draw,
      and _c63_apply, which swaps the first remaining slot of the drawn class into position j in every per-slot array
      (tokens, sig, m, m_min, m_anchor, variable, class, permutation and any array in S['extra_arrays']) and recomputes
      the suffix sums lo / an at positions >= j;
  after 'g = h_[:, 0]': keep g for the next step's chooser.
The sampler starts from the canonical (class-sorted) slot order, so it never sees the true order (canon=True). With
canon=False, the legacy encoder (count_enc=False) and force63 = the true classes, every swap is the identity and the sampler
is T51's draw for draw (check63c).
O1 hooks: _c63_logits (append class logits / admissibility), _c63_skip (rows whose slot j is inside a placed group),
_c63_apply / _c63_place (place a list of species at j..j+k-1), S['extra_arrays'] (more per-slot arrays swapped in place).
"""
from __future__ import annotations

import math

import torch

import pret31 as P31
import pret50 as P50
import pret52
import en50
import rec49
import chooser63 as CH
from pdc29 import brc
from patch33 import patched

# ------------------------------------------------------------------------------------------------ likelihood
_P63 = pret52._P51 + [
    ('        tokens, s = self.encoder(*enc)\n', '        tokens, s = self._c63_encode(enc, geo)\n'),
    ('        out.update(lp_split=lp, Lg=Lg, Gg=Gg, logg_plain=logg_plain)\n',
     '        out.update(lp_split=lp, Lg=Lg, Gg=Gg, logg_plain=logg_plain,\n'
     '                   c63=dict(g=g, tokens=tokens, s=s, zs=zs, cs=cs, zpres=zpres, act=act, slot=enc[2]))\n')]

# ------------------------------------------------------------------------------------------------ sampler
FRAME_SMP = P50.FRAME_SMP
_S51 = [   # pret51's exact sampler patches (restated; check63c compares the legacy path with pret52.PRET51I.sample)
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
     '            em = forced | is_plain | is_pair | is_cl | is_tr\n')]
_S63 = _S51 + [
    ('        tokens, s = self.encoder(*enc)\n', '        tokens, s = self._c63_encode_smp(enc, chart)\n'),
    ('        jj = torch.arange(M, device=dev)\n',
     '        jj = torch.arange(M, device=dev)\n'
     '        self._c63_init(st, tokens, s, sig, chart, mask, n)\n'),
    ('            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]\n',
     '            self._c63_step(j, act, Mc, W, kmag, p, mask, n, prev, tokens, st)\n'
     '            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]\n'),
    ('            g = h_[:, 0]\n', '            g = h_[:, 0]\n            self._c63_g = g\n')]

CHART_SLOT_KEYS = ('fixed', 'lower', 'variable', 'reference', 'slot_mask', 'classes')
EVAL_MAP = False          # evaluation wrappers (evalw63c / evalsc63c): sample(enc, chart, gen_ch, gen_x) in the standard format
SEED_C63 = 250000000      # evaluation: the chooser's generator = manual_seed(gen_ch.initial_seed() + SEED_C63)
POS_STATS = ('channel', 'win_lo', 'win_hi')


def slot_map(cls_pos, p, cls_in, slot_mask):
    """Standard-format mapping of a generated event: slot_of_pos [B, M] such that every generated particle goes to an input
    slot of ITS OWN class, the k-th largest generated CM |p| of a class to the k-th input slot of that class (input slots of a
    class are in descending truth |p|); the remnant stays in the remnant slot, padding in padding."""
    B, M = cls_pos.shape
    sm = slot_mask.bool()
    dep = CH.remnant_mask(sm)
    big = CH.BIG

    def key(c):
        k = torch.where(dep, torch.full_like(c, big - 1), c.long())
        return torch.where(sm, k, torch.full_like(k, big))
    pm = p[..., 1:].double().norm(dim=-1)
    o1 = torch.argsort(-pm, dim=1, stable=True)
    kp = key(cls_pos).gather(1, o1)
    o2 = torch.argsort(kp, dim=1, stable=True)
    pos_sorted = o1.gather(1, o2)
    slot_sorted = torch.argsort(key(cls_in), dim=1, stable=True)
    assert torch.equal(key(cls_pos).gather(1, pos_sorted), key(cls_in).gather(1, slot_sorted)), 'class multiset changed'
    slot_of_pos = torch.empty_like(pos_sorted).scatter_(1, pos_sorted, slot_sorted)
    return slot_of_pos


def to_standard(p, stats, cls_in, slot_mask):
    """p [B, M, 4] and the per-position stats of a C' draw -> the input slot order (standard padded format: the slot species
    are the input's), with partner indices and cluster bits remapped. Adds stats['c63_slot_of_pos']."""
    sop = slot_map(stats['c63_cls'], p, cls_in, slot_mask)
    B, M = sop.shape
    out = torch.zeros_like(p).scatter_(1, sop[..., None].expand(-1, -1, p.shape[-1]), p)
    st = dict(stats)
    for k in POS_STATS:
        if k in st and torch.is_tensor(st[k]) and st[k].shape[:2] == (B, M):
            st[k] = torch.empty_like(st[k]).scatter_(1, sop, st[k])
    if 'partner' in st:
        pr = st['partner']
        mapped = torch.where(pr >= 0, sop.gather(1, pr.clamp(0, M - 1)), pr)
        st['partner'] = torch.empty_like(pr).scatter_(1, sop, mapped)
    if 'cluster_bits' in st:
        cb = st['cluster_bits']
        nb = torch.zeros_like(cb)
        one = torch.ones_like(cb)
        for q in range(M):
            hit = ((cb >> q) & 1) == 1
            nb |= torch.where(hit, one << sop[:, q:q + 1], torch.zeros_like(cb))
        st['cluster_bits'] = torch.empty_like(nb).scatter_(1, sop, nb)
    st['c63_slot_of_pos'] = sop
    return out, st


def canonicalize(enc, chart):
    """enc / chart with the slots in the canonical multiset order (chooser63.canon_perm); returns (enc, chart, perm)."""
    perm, _ = CH.canon_perm(chart['classes'], chart['slot_mask'])
    identity, modes, slot, memory, memory_mask, scalars = enc
    M = modes.shape[1]
    pm = perm[:, :M]
    enc2 = (CH._take(identity, pm), CH._take(modes, pm), CH._take(slot, pm), memory, memory_mask, scalars)
    ch2 = dict(chart)
    for k in CHART_SLOT_KEYS:
        if k in ch2:
            ch2[k] = CH._take(ch2[k], pm)
    return enc2, ch2, pm


class PRET(pret52.PRET51I):
    def __init__(self, context_width, capacity, n_modes, *, c63=True, c63_extra=0, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        self.c63 = bool(c63)
        n_tok = int(self.encoder.norm.normalized_shape[0])
        self.ch63 = CH.Chooser(self.gru.hidden_size, n_tok, n_tok, n_extra=int(c63_extra))
        self.count_enc = True             # False = T51's rank encoder (plumbing checks only)
        self._c63s = None
        self._c63_g = None

    def new63_params(self):
        return list(self.ch63.parameters())

    # ------------------------------------------------------------------------------------------- likelihood
    def _c63_encode(self, enc, geo):
        if self.c63 and self.count_enc:
            return CH.count_encode(self.encoder, enc, geo['c63cls'])
        return self.encoder(*enc)

    _nll51 = pret52.index_nll(_P63)

    def nll(self, enc, geo, aux=0.0, diag=False):
        f = self.__dict__.get('_nll51c')                  # the trainer's compiled T51 part (validation stays eager)
        if f is not None and not self.__dict__.get('_val59', False):
            total, out = f(enc, geo, aux=aux)
        else:
            total, out = type(self)._nll51(self, enc, geo, aux=aux)
        kin = -out['lp_split'].sum(1)
        out['kin63'] = kin
        if not self.c63:
            out['nll59'] = kin
            return total, out
        lq, ndec = CH.tf_logq(self, out, geo)
        out['ce63'] = -lq
        out['ndec63'] = ndec
        out['nll59'] = kin - lq                           # trainer loss log: the full NLL without the aux term
        return total - lq, out

    # ------------------------------------------------------------------------------------------- sampler
    def _c63_encode_smp(self, enc, chart):
        if self.c63 and self.count_enc:
            return CH.count_encode(self.encoder, enc, chart['classes'])
        return self.encoder(*enc)

    _sample63 = torch.no_grad()(patched(P31, P31.PRET, 'sample', _S63))

    def sample(self, enc, chart, gen_ch, gen_x, *args, gen_c63=None, force63=None, canon=True, extra_arrays=None, **kwargs):
        """Whole events with the species order generated. force63 [B, M] long: the class to place at each position
        (checks; the uniform is still drawn). Returns p [B, M, 4] in emission order and stats with c63_cls (class per
        position), c63_perm (position -> input slot), c63_lq (sum of the chooser's log q), c63_ndec."""
        if not self.c63:
            return super().sample(enc, chart, gen_ch, gen_x, *args, **kwargs)
        std = EVAL_MAP and gen_c63 is None
        if std:                                           # evaluation call (eval33 / eval33hs / evalsc): standard format
            gen_c63 = torch.Generator(device=gen_ch.device).manual_seed(gen_ch.initial_seed() + SEED_C63)
            canon = True
        assert gen_c63 is not None, 'Test 63: the chooser draws from its own generator (gen_c63)'
        cls_in = chart['classes']
        B, M = enc[1].shape
        perm0 = torch.arange(M, device=enc[1].device)[None].expand(B, M)
        if canon:
            enc, chart, perm0 = canonicalize(enc, chart)
        self._c63s = dict(gen=gen_c63, force=force63, extra_arrays=list(extra_arrays or []))
        try:
            p, stats = self._sample63(enc, chart, gen_ch, gen_x, *args, **kwargs)
            S = self._c63s
        finally:
            self._c63s, self._c63_g, self._lep_smp = None, None, None
        stats['c63_cls'] = S['cls']
        stats['c63_perm'] = perm0.gather(1, S['perm'])
        stats['c63_lq'] = S['lq']
        stats['c63_ndec'] = S['ndec']
        stats['c63_chosen'] = S['chosen']
        stats['c63_lq_alt'] = S['lq_alt']
        if std:
            return to_standard(p, stats, cls_in[:, :p.shape[1]], chart['slot_mask'][:, :p.shape[1]])
        return p, stats

    def _c63_init(self, st, tokens, s, sig, chart, mask, n):
        S = self._c63s
        B, M = mask.shape
        dev = mask.device
        S['cls'] = chart['classes'][:, :M].long().clone()
        S['perm'] = torch.arange(M, device=dev)[None].expand(B, M).clone()
        S['cnt'] = CH.remaining_counts(S['cls'], mask, self.ch63.n_types)[:, 0].clone()
        S['free'] = CH.free_mask(mask)
        S['s'], S['tokens'], S['st'], S['mask'], S['n'] = s, tokens, st, mask, n
        S['lq'] = torch.zeros(B, dtype=torch.float64, device=dev)
        S['ndec'] = torch.zeros(B, dtype=torch.long, device=dev)
        S['lq_alt'] = torch.zeros(B, dtype=torch.float64, device=dev)
        S['chosen'] = torch.full((B, M), -1, dtype=torch.long, device=dev)
        S['arrays'] = [tokens, st['m'], st['m_min'], st['m_anchor'], st['variable'], S['cls'], S['perm']] + \
            ([sig] if sig is not None else []) + S['extra_arrays']
        # Test 50 W: the lepton slot = the first position at which a lepton class is placed (filled in _c63_place)
        self._lep_smp = (torch.zeros(B, dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.bool, device=dev))

    def _c63_skip(self, j, act):
        """Rows that make no choice at step j (O1: slot j inside a group placed earlier). C': none."""
        return torch.zeros_like(act)

    def _c63_logits(self, j, act, Mc, W, kmag, p, mask, n, prev, tokens, st):
        """(logits [B, O], adm [B, O]) for every row at step j (inactive rows are masked by the caller)."""
        S = self._c63s
        B = mask.shape[0]
        r = torch.arange(B, device=mask.device)
        H = self.gru.hidden_size
        g_prev = self._c63_g if (j > 0 and self._c63_g is not None) else torch.zeros(B, H, device=mask.device, dtype=self.dt)
        rec = rec49.step_rec(p, j, mask, n, W, kmag)
        Mu = torch.where(act, Mc, W)
        b = Mu - st['m'][:, j] - st['an'][:, j]           # = M_j - sum of the remaining anchors: order-free
        cnt = S['cnt']
        t = torch.full((B,), j, device=mask.device, dtype=torch.long)
        f = CH.features(g_prev, prev, rec, torch.log(Mu.clamp_min(1e-9)), b, cnt, t, cnt.sum(-1), tokens[r, (n - 1).clamp_min(0)],
                        S['s'], self.dt)
        logits = self.ch63(f)
        if getattr(self, 'ch63_alt', None) is not None:    # checks: a second chooser scored on the same draws (E[p'/q])
            S['logits_alt'] = self.ch63_alt(f)
        adm = torch.zeros(logits.shape, dtype=torch.bool, device=mask.device)
        adm[:, :self.ch63.n_types] = cnt > 0
        return logits, adm

    def _c63_step(self, j, act, Mc, W, kmag, p, mask, n, prev, tokens, st):
        S = self._c63s
        B = mask.shape[0]
        u = torch.rand(B, generator=S['gen'], dtype=torch.float64, device=mask.device)    # one per row per step, always
        rows = act & (j <= n - 2) & ~self._c63_skip(j, act)
        logits, adm = self._c63_logits(j, act, Mc, W, kmag, p, mask, n, prev, tokens, st)
        live = adm.any(1)
        adm_ = adm.clone()
        adm_[:, 0] |= ~live                               # placeholder for rows with nothing to choose (discarded)
        logp = CH.masked_log_softmax(logits, adm_)
        k, lq = CH.draw(logp, u)
        if S['force'] is not None:
            k = torch.where(rows, S['force'][:, j].long(), k)
            lq = logp.gather(1, k[:, None])[:, 0]
        rows = rows & live & torch.isfinite(torch.where(adm, logits, torch.zeros_like(logits))).all(1)   # failed rows (non-finite
        nadm = adm.sum(1)                                                                                    # state) choose nothing
        S['lq'] += torch.where(rows, lq, torch.zeros_like(lq))
        if 'logits_alt' in S:
            la = CH.masked_log_softmax(S.pop('logits_alt'), adm_).gather(1, k[:, None])[:, 0]
            S['lq_alt'] += torch.where(rows, la, torch.zeros_like(la))
        S['ndec'] += (rows & (nadm > 1)).long()
        self._c63_apply(j, rows, k)

    def _c63_apply(self, j, rows, k):
        """C': k is a catalog class; place it at position j."""
        S = self._c63s
        S['chosen'][:, j] = torch.where(rows, k, S['chosen'][:, j])
        self._c63_place(rows, j, k)

    def _c63_place(self, rows, pos, cls):
        """For rows (bool [B]): swap the first free slot at or after pos (int or [B]) holding class cls [B] into pos, in
        every registered per-slot array; then the remaining counts, the lepton slot and the suffix sums."""
        S = self._c63s
        mask, st = S['mask'], S['st']
        B, M = mask.shape
        dev = mask.device
        r = torch.arange(B, device=dev)
        jj = torch.arange(M, device=dev)
        pos_t = torch.as_tensor(pos, device=dev).long().expand(B)
        cand = (S['cls'] == cls[:, None]) & (jj[None] >= pos_t[:, None]) & S['free']
        has = cand.any(1)
        bad = rows & ~has
        if bool(bad.any()):
            raise RuntimeError(f'Test 63 chooser placed class not in the remaining counts: rows {bad.nonzero().flatten()[:8].tolist()}')
        i = torch.where(rows & has, cand.to(torch.int8).argmax(1), pos_t)
        pc = pos_t.clamp(0, M - 1)
        for A in S['arrays']:
            a_j, a_i = A[r, pc].clone(), A[r, i].clone()
            A[r, pc] = a_i
            A[r, i] = a_j
        ok = rows & has
        S['cnt'][r[ok], cls[ok]] -= 1
        ls, lok = self._lep_smp
        isl = ok & en50.lepton_table(dev)[cls.clamp(0, self.ch63.n_types - 1)] & ~lok
        ls.copy_(torch.where(isl, pos_t, ls))
        lok |= isl
        p0 = int(pos_t.min())
        st['lo'][:, p0:] = brc.suffix_mass(st['m_min'], mask)[:, p0:]
        st['an'][:, p0:] = brc.suffix_mass(st['m_anchor'], mask)[:, p0:]
