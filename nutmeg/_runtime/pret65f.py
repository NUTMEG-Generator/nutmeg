"""Test 65 arms C / D: the FREE chooser on O1 (pret63.PRET), DESIGN65 Change 2 with PREREG65 amendment 1 (FREE65_AUDIT.md U1-U12).

No species counts are given. Tokens are prefix-only (T51's BRCEncoder with a diagonal self-attention mask: a slot's token is a
function of its own species, mode and role and of the initial state). At every object step ONE categorical over joint options
(object, k-option), object = a catalog species or a vocabulary class, k-option 0 STOP with a ground-state remnant, 1 STOP with
a continuum remnant, 2 'one non-remnant slot left' (k = 1), 3 'two or more left' (k >= 2). At k = 1 the last species and the
remnant mode are picked at once (look-ahead), before the object's kinematics. Masks are exact conservation laws on catalog
quantum numbers and masses (lb65.Bounds): the option is allowed iff a valid completion still exists (charge, baryon number,
per-flavour lepton numbers, a catalog-nucleus remnant, the 33-slot table, rest mass + lightest completion <= invariant mass
left; after a k >= 2 pick a single species cannot STOP). Kinematic support bounds at k >= 2 splits are the lightest valid
completion LC2 and the chart anchor / Test 50 budget the anchor completion AC2 (free65 builds both for teacher forcing; the
sampler writes the same values). The remnant class is implied by conservation (Ar40: class 271).

Likelihood: -log p(event | E, target) = chooser CE (object, k, look-ahead, mode) + O1's kinematic terms. out keys: nll59, kin63,
ce63 (= ce65_obj + ce65_k + ce65_look + ce65_mode), ndec65, kin65_k [B, 3] (T51 kinematic NLL by the k class of the split;
rows without groups, kin65_rows), clamp65 [B, Mb] (BRC anchor clamped), live65 {name: (num, den)} device 0-d tensors.
Sampler: model.sample(enc, chart, gen_ch, gen_x, gen_c63=g) -> (p, stats) in GENERATED emission order (INTERFACE65_F.md).
Needs attach_identity(model, m, table) once (the slot identity of a picked species, as fastsc.enc_inputs_mb builds it)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

import bld61 as BL61
import chooser63 as CH
import cmp62 as CM62
import en50
import lb65
import pret31 as P31
import pret63 as P63
import pret63c as PC
import rec49
from pdc29 import brc
from patch33 import patched

NT = CH.N_TYPES
KOPT = 4
# Sampler versions (E labels draws with it): v1 = S0-3 (7 Nov 17:00 CET); v2 (7 Nov 19:00 CET) = v1 + fail closed when the
# event's 4-momentum closure is lost (> 1e-6 GeV: near-massless recoils / remnants at a floor of 0, float64 cancellation in
# the boosts): fail True, fail_kind 21, never clamped; stats c65_closure [B] (max |sum p - (W, 0)|) and c65_closure_fail [B].
# Teacher forcing and training are unchanged.
# v3 (7 Nov 19:40 CET) = v2 + fail closed on non-finite chooser logits at admissible options (fail_kind 22; the drawn-recoil
# regime of v2 can make a chooser input non-finite while the GRU state is still finite: the inverse-CDF draw on NaN
# probabilities then returned option 0 = class 0 STOP, the 'STOP without a catalog-nucleus remnant' assertion); the STOP
# guard itself now fails closed too (fail_kind 23, counted, must stay 0). Masks and teacher forcing are unchanged.
SAMPLER_VERSION = 'v3'
FAIL_CLOSURE = 21
FAIL_NONFINITE = 22
FAIL_STOP = 23
CLOSURE_TOL = 1e-6
SEED = 6501
TOLM = 1e-9                     # GeV, mask tolerance (U8)
NSLOT = lb65.S_MAX + 1          # 33 = 32 non-remnant + remnant
FAIL_DEAD = 20                  # stats fail_kind: no admissible option (must never happen)


# ================================================================================================ chooser
def n_inputs(n_g, n_s, n_types=NT):
    return n_g + 4 + rec49.D_REC + 1 + 2 * (1 + en50.D_E) + n_types + 1 + 4 + 1 + 1 + n_s


class Chooser65(nn.Module):
    """Linear(n_in, h) - SiLU - Linear(h, h) - SiLU - Linear(h, (NT + n_extra) * 4); output layer zero (uniform over the
    admissible joint options at init); built under its own RNG fork (global stream untouched)."""

    def __init__(self, n_g, n_s, n_extra, hidden=512, seed=SEED, n_types=NT):
        super().__init__()
        self.n_types, self.n_extra = int(n_types), int(n_extra)
        self.n_obj = self.n_types + self.n_extra
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.trunk = nn.Sequential(nn.Linear(n_inputs(n_g, n_s, n_types), hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
            self.out = nn.Linear(hidden, self.n_obj * KOPT)
        with torch.no_grad():
            self.out.weight.zero_(); self.out.bias.zero_()

    def forward(self, feat):
        return self.out(self.trunk(feat)).double().view(feat.shape[0], self.n_obj, KOPT)


def _fin(x):
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def features(g_prev, prev4, rec, logMu, bA, bL, cnt, t, X, s_left, look, s, dt):
    """All detached; [N, n_in] in dt. bA / bL = invariant mass left minus the anchor / lightest completion of the state."""
    bA, bL = _fin(bA.double()), _fin(bL.double())
    x = (g_prev.detach().to(dt), prev4.detach().to(dt), rec.detach().to(dt), logMu.detach().to(dt)[:, None],
         en50.b_scalar(bA).to(dt)[:, None], en50.b_fourier(bA).to(dt), en50.b_scalar(bL).to(dt)[:, None], en50.b_fourier(bL).to(dt),
         torch.log1p(cnt.to(dt)), (t.to(dt) / 10)[:, None],
         torch.stack((X[:, 0].to(dt) / 20, X[:, 1].to(dt) / 40, X[:, 2].to(dt), X[:, 3].to(dt)), -1),
         (s_left.to(dt) / 32)[:, None], look.to(dt)[:, None], s.detach().to(dt))
    return torch.cat(x, -1)


# ================================================================================================ option table
_OPT = {}


def option_table(dev):
    """Allowed objects (particle species and vocabulary classes): option index, ledger, rest mass, slot count, member classes."""
    k = str(dev)
    if k in _OPT:
        return _OPT[k]
    CM62.ensure()
    BD = lb65.bounds(dev)
    spc = BL61.spc_table(dev)
    part = BD.part.nonzero().flatten().tolist()
    code2cls = {}
    for c in part:
        code2cls.setdefault(int(spc[c]), []).append(c)
    idx, q, m, L, mem = [], [], [], [], []
    for c in part:
        idx.append(c); q.append(BD.q[c]); m.append(BD.ref[c]); L.append(1); mem.append([c])
    for ci in range(CM62.NCLS):
        seq, _ = P63.class_plan(ci)
        cl = []
        for code in seq:
            cands = code2cls.get(int(code), [])
            assert len(cands) == 1, ('Test 65 free chooser: vocabulary class member code maps to several catalog classes', ci, code, cands)
            cl.append(cands[0])
        idx.append(NT + ci); q.append(BD.q[cl].sum(0)); m.append(BD.ref[cl].sum()); L.append(len(cl)); mem.append(cl)
    T = dict(idx=torch.tensor(idx, device=dev), q=torch.stack(q).to(dev), m=torch.stack(m).double().to(dev),
             L=torch.tensor(L, device=dev), species=torch.tensor([i < NT for i in idx], device=dev), members=mem,
             code2cls=code2cls)
    T['pos'] = torch.full((NT + CM62.NCLS,), -1, dtype=torch.long, device=dev)
    T['pos'][T['idx']] = torch.arange(len(idx), device=dev)
    _OPT[k] = T
    return T


def joint_mask(X, Mav, s0, E, kprev, look, n_obj):
    """Admissible joint options [N, n_obj, 4] (FREE65_AUDIT U1, U2, U6, U7, U9). X [N, 4] long ledger before the decision
    (look: after the k = 1 object), Mav [N] invariant mass available, s0 [N] slots available, E [N], kprev [N] long, look [N]."""
    dev = X.device
    BD = lb65.bounds(dev)
    T = option_table(dev)
    N, Oa = X.shape[0], len(T['idx'])
    Xp = X[:, None, :] - T['q'][None]
    sp = s0[:, None] - T['L'][None]
    Mr = Mav.double()[:, None] - T['m'][None] + TOLM
    E2 = E.double()[:, None].expand(N, Oa)
    a0 = (sp >= 0) & (BD.LC0(Xp, E2, torch.ones_like(sp, dtype=torch.bool)) <= Mr)
    a1 = (sp >= 0) & (BD.LC0(Xp, E2, torch.zeros_like(sp, dtype=torch.bool)) <= Mr)
    a2 = (sp >= 1) & (BD.LC1(Xp, E2) <= Mr)
    a3 = (sp >= 2) & (BD.LC2(Xp, sp.clamp(0, lb65.S_MAX), E2) <= Mr)
    single = (T['L'] == 1)[None]
    after2 = (kprev == 3)[:, None]
    lk = look[:, None]
    a0 = a0 & ~(after2 & single) & (~lk | T['species'][None])
    a1 = a1 & ~(after2 & single) & (~lk | T['species'][None])
    a2 = a2 & ~lk
    a3 = a3 & ~lk
    adm = torch.zeros(N, n_obj, KOPT, dtype=torch.bool, device=dev)
    adm[:, T['idx']] = torch.stack((a0, a1, a2, a3), -1)
    return adm


def bounds_state(X, Mav, s0, E, look):
    """(bA, bL) features: Mav minus the anchor / lightest completion (look: exactly one particle left)."""
    BD = lb65.bounds(X.device)
    ac = torch.where(look, BD.AC1(X), BD.AC2(X, s0))
    lc = torch.where(look, BD.LC1(X, E), BD.LC2(X, s0, E))
    return Mav.double() - ac, Mav.double() - lc


def split_terms(lsm, o, kopt, look):
    """lsm [N, n_obj, 4] masked log-softmax; target (o, kopt). -> (lp, lp_obj, lp_k, lp_look, lp_mode) per decision.
    Normal step: lp = lp_obj (marginal over k) + lp_k (k class: STOP / 1 / >= 2) + lp_mode (STOP: ground vs continuum).
    Look-ahead: lp = lp_look (marginal over the mode) + lp_mode."""
    r = torch.arange(len(o), device=o.device)
    row = lsm[r, o]                                                            # [N, 4]
    lp = row[r, kopt]
    lmarg = torch.logsumexp(row, -1)
    stop = torch.logsumexp(row[:, :2], -1)
    kcls = torch.where(kopt <= 1, stop, lp)                                    # log p(o, k class)
    lp_mode = torch.where(kopt <= 1, lp - stop, torch.zeros_like(lp))
    z = torch.zeros_like(lp)
    lp_obj = torch.where(look, z, lmarg)
    lp_k = torch.where(look, z, kcls - lmarg)
    lp_look = torch.where(look, stop, z)
    lp_mode = torch.where(look, lp - stop, lp_mode)
    fz = lambda x: torch.where(torch.isfinite(x), x, torch.zeros_like(x))     # noqa: E731  (a -inf only where lp is -inf)
    return lp, fz(lp_obj), fz(lp_k), fz(lp_look), fz(lp_mode)


# ================================================================================================ encoder
def prefix_encode(encoder, enc, dep):
    """Prefix-only tokens: BRCEncoder query (identity, mode, role = dependent_role at the remnant else 0, s) with a diagonal
    self-attention mask (each slot attends to itself only) and cross-attention to the initial-state memory."""
    identity, modes, slot, memory, memory_mask, scalars = enc
    M = modes.shape[1]
    role = torch.where(dep[..., None], encoder.dependent_role[None, None], torch.zeros_like(encoder.dependent_role)[None, None])
    s = encoder.scalar(scalars.to(identity))
    query = encoder.identity_proj(identity) + role + encoder.mode(modes) + s[:, None]
    diag = ~torch.eye(M, dtype=torch.bool, device=modes.device)
    h = encoder.decoder(query, encoder.memory_proj(memory), tgt_mask=diag, memory_key_padding_mask=~memory_mask)
    return encoder.norm(h), s


def attach_identity(mdl, m, table):
    """The slot identity of a picked species (fastsc.enc_inputs_mb: table[class] + m.support_projection(log1p fixed, variable))."""
    mdl.__dict__['_f65_id'] = (table, m.support_projection)


# ================================================================================================ sampler patches
_S65F = PC._S51 + [
    ('        tokens, s = self.encoder(*enc)\n', '        tokens, s = self._f65_encode_smp(enc, chart)\n'),
    ('        jj = torch.arange(M, device=dev)\n',
     '        jj = torch.arange(M, device=dev)\n'
     '        self._c59_init(B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, st["m_anchor"].double()[r, dep])\n'
     '        self._f65_init(st, tokens, s, sig, chart, mask, n, dep, var_dep, W, kmag, stats)\n'),
    ('        for j in range(max(int((n - 1).max()), 0)):\n',
     '        for j in range(max(int((n - 1).max()), 0)):\n'
     '            self._f65_step(j, done, Mc, W, kmag, p, mask, n, prev, tokens, st, stats)\n'),
    ('            g = h_[:, 0]\n',
     '            g = h_[:, 0]\n'
     '            self._c63_g = g\n'
     '            forced, drawn = self._c59_hook(g, j, act, forced, drawn, p, R, m, n, mask, var_dep, W, kmag, Mu, mj, loj, Aj, Ptot, stats)\n'),
    ("q = torch.einsum('nxy,ny->nx', Lj[fq], prefix_p[fq, j].double())",
     "q = torch.einsum('nxy,ny->nx', Lj[fq], self._c59_src(prefix_p, fq, j))")]


class PRET(P63.PRET):
    def __init__(self, context_width, capacity, n_modes, *, ch_hidden=512, f65=True, **kw):
        super().__init__(context_width, capacity, n_modes, **kw)
        n_extra = int(self.ch63.n_extra)
        del self.ch63                                       # O1's count chooser: replaced
        n_tok = int(self.encoder.norm.normalized_shape[0])
        self.ch65 = Chooser65(self.gru.hidden_size, n_tok, n_extra, hidden=int(ch_hidden))
        self.f65 = bool(f65)
        self.ch_hidden = int(ch_hidden)
        self._f65s = None

    def new63_params(self):
        return list(self.ch65.parameters())

    def new59_params(self):
        """The trainer's new-module group (SC_NEW_LR): O1's (role59, xin59, xs_head, xcls62) plus the free chooser ch65,
        exactly as O1 puts its chooser ch63 there."""
        keep = tuple(P63.NEW63) + ('ch65',)
        return [p for n, p in self.named_parameters() if n.split('.')[0] in keep]

    # ------------------------------------------------------------------------------------------- likelihood
    def _c63_encode(self, enc, geo):
        slot = enc[2].bool()
        return prefix_encode(self.encoder, enc, CH.remnant_mask(slot) & slot)

    def chooser_logp(self, out, geo, o):
        """The free chooser's log p per object step [NO] (a look-ahead step carries its own decision) and per row [B]."""
        B = out['lp_split'].shape[0]
        dev = out['lp_split'].device
        dd = torch.float64
        NO = int(o['o_n'])
        z = lambda: torch.zeros(B, dtype=dd, device=dev)   # noqa: E731
        if NO == 0:
            out.update(ce65_obj=z(), ce65_k=z(), ce65_look=z(), ce65_mode=z(), ndec65=torch.zeros(B, dtype=torch.long, device=dev))
            return torch.zeros(0, dtype=dd, device=dev), z()
        f = o['f65']
        c = out['c63']
        g, s = c['g'], c['s']
        zs = c['zs']
        prev_all = torch.stack((zs, c['cs'], c['zpres'].to(zs), c['act'].to(zs)), -1)
        b, j = o['o_b'], o['o_j']
        look = f['look']
        jd = j.clone()
        if NO > 1:
            jd[1:] = torch.where(look[1:], j[:-1], j[1:])
        first = (jd == 0)[:, None]
        jm = (jd - 1).clamp_min(0)
        g_prev = torch.where(first, torch.zeros_like(g[b, jm]), g[b, jm])
        prev4 = torch.where(first, torch.zeros_like(prev_all[b, jm]), prev_all[b, jm])
        Mav = f['Mj'].clone()
        if NO > 1:
            Mav[1:] = torch.where(look[1:], f['Mj'][:-1] - f['mobj'][:-1], f['Mj'][1:])
        X, E = f['Xb'], f['E']
        s0 = (lb65.S_MAX - j).long()
        bA, bL = bounds_state(X, Mav, s0, E, look)
        feat = features(g_prev, prev4, geo['rec'][b, jd], geo['frame'][b, jd, 2], bA, bL, f['cnt'], jd, X, s0, look, s[b], self.dt)
        logits = self.ch65(feat)
        adm = joint_mask(X, Mav, s0, E, f['kprev'], look, self.ch65.n_obj)
        lsm = CH.masked_log_softmax(logits.flatten(1), adm.flatten(1)).view_as(logits)
        tgt = o['o_tgt'].long()
        kopt = f['kopt']
        lp, lp_obj, lp_k, lp_look, lp_mode = split_terms(lsm, tgt, kopt, look)
        row = lambda x: torch.zeros(B, dtype=dd, device=dev).index_add(0, b, x)   # noqa: E731
        nadm = adm.flatten(1).sum(1)
        hit = ~adm[torch.arange(NO, device=dev), tgt, kopt]
        with torch.no_grad():                               # live log: expected count of every vocabulary class (object steps)
            pr = torch.exp(lsm.detach()).sum(-1)[:, NT:]
            out['cls65_model'] = torch.where(look[:, None], torch.zeros_like(pr), torch.nan_to_num(pr, nan=0.0)).sum(0)
        out.update(ce65_obj=-row(lp_obj), ce65_k=-row(lp_k), ce65_look=-row(lp_look), ce65_mode=-row(lp_mode),
                   ndec65=torch.zeros(B, dtype=torch.long, device=dev).index_add(0, b, (nadm > 1).long()), o65_kopt=kopt)
        one = lambda x: x.double().sum()                    # noqa: E731
        Nd = torch.tensor(float(NO), dtype=dd, device=dev)
        n_opt = torch.tensor(float(NO * len(option_table(dev)['idx']) * KOPT), dtype=dd, device=dev)
        Bt = torch.tensor(float(B), dtype=dd, device=dev)
        kc = torch.where(kopt <= 1, 0, torch.where(kopt == 2, 1, 2))
        out['live65'] = dict(stop=(one(kopt <= 1), Nd), k0=(one(kc == 0), Nd), k1=(one(kc == 1), Nd), k2=(one(kc == 2), Nd),
                             look=(one(look), Bt), ground=(one(kopt == 0), Bt), forced=(one(nadm == 1), Nd),
                             mask_frac=(n_opt - one(nadm), n_opt), mask_hit=(one(hit), Nd))
        return lp, row(lp)

    def nll(self, enc, geo, aux=0.0, diag=False):
        total, out = super().nll(enc, geo, aux=aux, diag=diag)
        self._f65_extras(out, geo)
        return total, out

    @torch.no_grad()
    def _f65_extras(self, out, geo):
        """kin65_k [B, 3]: T51 kinematic NLL of the splits by the k class of their object (rows without groups; kin65_rows);
        clamp65 [B, Mb]: BRC anchor tail clamped (S_raw > ANCHOR_CLAMP span); live65 'clamp' and 'clamp_k2'; f65_inf."""
        lp = out['lp_split'].double()
        B, Mb = lp.shape
        kk = geo['f65_k'][:, :Mb]
        act = geo['act'][:, :Mb]
        o = geo.get('c62')
        rows = torch.ones(B, dtype=torch.bool, device=lp.device)
        if o is not None and 'has_grp' in o:
            rows = ~o['has_grp']
        kin = torch.stack([-(torch.where(act & (kk == c_), lp, torch.zeros_like(lp))).sum(1) for c_ in range(3)], -1)
        out['kin65_k'] = torch.where(rows[:, None], kin, torch.zeros_like(kin))
        out['kin65_rows'] = rows
        kap, lo, A = geo['kap'][:, :Mb].double(), geo['lo'][:, :Mb].double(), geo['A'][:, :Mb].double()
        span = kap.clamp_min(0) * (kap.clamp_min(0) + 2 * lo)
        cl = act & ((A - lo) > brc.TAIL_EPS_GEV) & ((A - lo) * (A + lo) > brc.ANCHOR_CLAMP * span)
        out['clamp65'] = cl
        lv = out.setdefault('live65', {})
        lv['clamp'] = (cl.double().sum(), act.double().sum())
        k2 = act & (kk == 2)
        lv['clamp_k2'] = ((cl & k2).double().sum(), k2.double().sum())
        lv['f65_inf'] = (geo['f65_inf'].double(), torch.ones((), dtype=torch.float64, device=lp.device))

    # ------------------------------------------------------------------------------------------- sampler
    _sample65 = torch.no_grad()(patched(P31, P31.PRET, 'sample', _S65F))

    def sample(self, enc, chart, gen_ch, gen_x, *args, gen_c63=None, **kwargs):
        """Whole events with the composition generated (INTERFACE65_F.md §2). Reads only the initial state of enc / chart."""
        assert self.__dict__.get('_f65_id') is not None, 'Test 65 free sampler: call pret65f.attach_identity(model, m, table)'
        if gen_c63 is None and PC.EVAL_MAP:
            gen_c63 = torch.Generator(device=gen_ch.device).manual_seed(gen_ch.initial_seed() + PC.SEED_C63)
        assert gen_c63 is not None, 'Test 65: the chooser draws from its own generator (gen_c63)'
        identity, modes, slot, memory, memory_mask, scalars = enc
        B, dev = identity.shape[0], identity.device
        M = NSLOT
        enc2 = (torch.zeros(B, M, identity.shape[-1], dtype=identity.dtype, device=dev), torch.zeros(B, M, dtype=torch.long, device=dev),
                torch.ones(B, M, dtype=torch.bool, device=dev), memory, memory_mask, scalars)
        z64 = torch.zeros(B, M, dtype=torch.float64, device=dev)
        chart2 = dict(W=chart['W'], kmag=chart['kmag'], fixed=z64, lower=z64.clone(), reference=z64.clone(),
                      variable=torch.zeros(B, M, dtype=torch.bool, device=dev), slot_mask=torch.ones(B, M, dtype=torch.bool, device=dev),
                      classes=torch.zeros(B, M, dtype=torch.long, device=dev))
        self._f65s = dict(gen=gen_c63, memory=memory, memory_mask=memory_mask)
        try:
            p, stats = self._sample65(enc2, chart2, gen_ch, gen_x, *args, **kwargs)
            S = self._f65s
        finally:
            self._f65s, self._c63_g, self._lep_smp, self._o63plan = None, None, None, None
        n = S['n'].clone()
        stats.update(c65_cls=S['cls'], c65_n=n, c65_variable=S['var_dep'].clone(), c65_mass=S['st']['m'].clone(),
                     c65_lep_slot=S['lep'][0].clone(), c65_lep_ok=S['lep'][1].clone(), c65_lq=S['lq'], c65_lq_obj=S['lq_obj'],
                     c65_lq_k=S['lq_k'], c65_lq_look=S['lq_look'], c65_lq_mode=S['lq_mode'], c65_ndec=S['ndec'],
                     c65_obj=S['obj'], c65_k=S['kc'], c65_stop_j=(n - 2), c65_dead=S['dead'], c65_cap=S['cap'],
                     c65_mask_steps=S['maskstep'], c65_nonfinite=S['nonfin'], c65_stop_bad=S['stopbad'])
        B_, M_ = stats['c65_cls'].shape
        ar_ = torch.arange(M_, device=p.device)[None]
        P_ = (p[:, :M_].double() * (ar_ < n[:, None])[..., None]).sum(1)
        Wt = chart['W'].double().to(p.device)
        clo = torch.maximum((P_[:, 0] - Wt).abs(), P_[:, 1:].abs().amax(1))
        cbad = (clo > CLOSURE_TOL) & ~stats['fail']                  # v2: fail closed (counted, never clamped)
        new_ = cbad & (stats['fail_split'] < 0)
        stats['fail_split'] = torch.where(new_, (n - 2).clamp_min(0), stats['fail_split'])
        stats['fail_kind'] = torch.where(new_, torch.full_like(stats['fail_kind'], FAIL_CLOSURE), stats['fail_kind'])
        stats['fail'] = stats['fail'] | cbad
        stats['c65_closure'] = clo
        stats['c65_closure_fail'] = cbad.long()
        stats['c65_cons_viol'] = self._f65_audit(p, stats)
        return p, stats

    def _f65_encode_smp(self, enc, chart):
        B, M = enc[1].shape
        s = self.encoder.scalar(enc[5].to(enc[0]))
        D = int(self.encoder.norm.normalized_shape[0])
        return torch.zeros(B, M, D, dtype=s.dtype, device=s.device), s

    def _f65_init(self, st, tokens, s, sig, chart, mask, n, dep, var_dep, W, kmag, stats):
        S = self._f65s
        B, M = mask.shape
        dev = mask.device
        BD = lb65.bounds(dev)
        S.update(st=st, tokens=tokens, s=s, sig=sig, mask=mask, n=n, dep=dep, var_dep=var_dep, stats=stats, BD=BD,
                 E=BD.energy(W), X=BD.init[None].expand(B, 4).clone(), cnt=torch.zeros(B, NT, dtype=torch.float32, device=dev),
                 pos=torch.zeros(B, dtype=torch.long, device=dev), stopped=torch.zeros(B, dtype=torch.bool, device=dev),
                 kprev=torch.full((B,), -1, dtype=torch.long, device=dev), cls=torch.full((B, M), -1, dtype=torch.long, device=dev),
                 kopt_at=torch.full((B, M), -1, dtype=torch.long, device=dev),
                 lc_at=torch.full((B, M), math.nan, dtype=torch.float64, device=dev),
                 ac_at=torch.full((B, M), math.nan, dtype=torch.float64, device=dev),
                 obj=torch.full((B, M), -1, dtype=torch.long, device=dev), kc=torch.full((B, M), -1, dtype=torch.long, device=dev),
                 lq=torch.zeros(B, dtype=torch.float64, device=dev), lq_obj=torch.zeros(B, dtype=torch.float64, device=dev),
                 lq_k=torch.zeros(B, dtype=torch.float64, device=dev), lq_look=torch.zeros(B, dtype=torch.float64, device=dev),
                 lq_mode=torch.zeros(B, dtype=torch.float64, device=dev), ndec=torch.zeros(B, dtype=torch.long, device=dev),
                 dead=torch.zeros(B, dtype=torch.long, device=dev), cap=torch.zeros(B, dtype=torch.long, device=dev),
                 maskstep=torch.zeros(B, dtype=torch.long, device=dev), nonfin=torch.zeros(B, dtype=torch.long, device=dev),
                 stopbad=torch.zeros(B, dtype=torch.long, device=dev))
        S['lep'] = (torch.zeros(B, dtype=torch.long, device=dev), torch.zeros(B, dtype=torch.bool, device=dev))
        self._lep_smp = S['lep']
        self._o63plan = dict(cls=torch.full((B, M), -1, dtype=torch.long, device=dev),
                             inner=torch.full((B, M), -1, dtype=torch.long, device=dev),
                             glen=torch.zeros(B, M, dtype=torch.long, device=dev))
        var_dep.zero_()

    def _f65_place(self, rows, pos, cls, remnant=False, ground=None):
        """Write class cls [N] at position pos [N] for rows [N] (index) in every per-slot array."""
        if len(rows) == 0:
            return
        S = self._f65s
        st, BD = S['st'], S['BD']
        ref = BD.ref[cls]
        if remnant:
            var = ~ground
            mm = torch.where(ground, ref, BD.floor(BD.q[cls, 1], S['E'][rows]))
            mode = torch.where(ground, 0, 1)
        else:
            var = torch.zeros_like(cls, dtype=torch.bool)
            mm = ref
            mode = torch.zeros_like(cls)
        st['m'][rows, pos] = mm.to(st['m'].dtype)
        st['m_min'][rows, pos] = mm.to(st['m_min'].dtype)
        st['m_anchor'][rows, pos] = torch.maximum(ref, mm).to(st['m_anchor'].dtype)
        st['variable'][rows, pos] = var
        S['cls'][rows, pos] = cls
        table, sproj = self.__dict__['_f65_id']
        fx = mm.float()
        ident = table[cls] + sproj(torch.stack((torch.log1p(fx), var.to(fx)), -1).to(table))
        enc = self.encoder
        role = torch.where(torch.as_tensor(remnant, device=cls.device).expand(len(cls))[:, None],
                           enc.dependent_role[None], torch.zeros_like(enc.dependent_role)[None])
        q1 = enc.identity_proj(ident) + role + enc.mode(mode) + S['s'][rows]
        h = enc.decoder(q1[:, None], enc.memory_proj(S['memory'][rows]), memory_key_padding_mask=~S['memory_mask'][rows])
        S['tokens'][rows, pos] = enc.norm(h)[:, 0].to(S['tokens'].dtype)
        if S['sig'] is not None:
            S['sig'][rows, pos] = self.sig(ident[:, None])[:, 0].to(S['sig'].dtype)
        if self._c59 is not None:
            self._c59['sp'][rows, pos] = BL61.spc_table(cls.device)[cls]
        if not remnant:
            S['X'][rows] -= BD.q[cls]
            S['cnt'][rows, cls] += 1
            ls, lok = S['lep']
            isl = en50.lepton_table(cls.device)[cls] & ~lok[rows]
            ls[rows[isl]] = pos[isl]
            lok[rows[isl]] = True

    def _f65_stop(self, rows, pos_rem, ground):
        """The remnant (class implied by conservation) at pos_rem; n, dep, var_dep, mask; the known suffix bounds."""
        if len(rows) == 0:
            return
        S = self._f65s
        st, BD = S['st'], S['BD']
        c, ok = BD.remnant(S['X'][rows])
        if not bool(ok.all()):                                # v3: fail closed (counted; must stay 0 with finite logits)
            self._f65_fail(rows[~ok], int(S['pos0'][rows[~ok][0]]), FAIL_STOP)
            S['stopbad'][rows[~ok]] += 1
            rows, pos_rem, ground, c = rows[ok], pos_rem[ok], ground[ok], c[ok]
            if len(rows) == 0:
                return
        self._f65_place(rows, pos_rem, c, remnant=True, ground=ground)
        S['n'][rows] = pos_rem + 1
        S['dep'][rows] = pos_rem
        S['var_dep'][rows] = ~ground
        M = S['mask'].shape[1]
        ar = torch.arange(M, device=rows.device)
        S['mask'][rows] = ar[None] <= pos_rem[:, None]
        S['stopped'][rows] = True
        if self._c59 is not None:
            self._c59['adep'][rows] = st['m_anchor'][rows, pos_rem].double()
        sm = S['mask'][rows]
        st['lo'][rows] = torch.where(ar[None] >= S['pos0'][rows][:, None], brc.suffix_mass(st['m_min'][rows], sm), st['lo'][rows])
        st['an'][rows] = torch.where(ar[None] >= S['pos0'][rows][:, None], brc.suffix_mass(st['m_anchor'][rows], sm), st['an'][rows])

    def _f65_fail(self, rows, j, kind=FAIL_DEAD):
        S = self._f65s
        if kind == FAIL_DEAD:
            S['dead'][rows] += 1
        elif kind == FAIL_NONFINITE:
            S['nonfin'][rows] += 1
        S['n'][rows] = j + 1                                  # inactive from split j on
        stt = S['stats']
        stt['fail'][rows] = True
        new = stt['fail_split'][rows] < 0
        stt['fail_split'][rows[new]] = j
        stt['fail_kind'][rows[new]] = kind
        S['stopped'][rows] = True

    def _f65_step(self, j, done, Mc, W, kmag, p, mask, n, prev, tokens, st, stats):
        S = self._f65s
        B = mask.shape[0]
        dev = mask.device
        BD = S['BD']
        u1 = torch.rand(B, generator=S['gen'], dtype=torch.float64, device=dev)    # always drawn: one per row per call
        u2 = torch.rand(B, generator=S['gen'], dtype=torch.float64, device=dev)
        H = self.gru.hidden_size
        g = self._c63_g if (j > 0 and self._c63_g is not None) else torch.zeros(B, H, device=dev, dtype=self.dt)
        rows = ~done & ~S['stopped'] & (S['pos'] == j) & torch.isfinite(g).all(1)
        if j >= lb65.S_MAX:
            rows = rows & False
        if not bool(rows.any()):
            return
        S['pos0'] = torch.full((B,), j, dtype=torch.long, device=dev)
        Mu = Mc.double()
        rec = rec49.step_rec(p, j, mask, n, W, kmag)
        X = S['X'].clone()
        s0 = torch.full((B,), lb65.S_MAX - j, dtype=torch.long, device=dev)
        E = S['E']
        zb = torch.zeros(B, dtype=torch.bool, device=dev)
        tt = torch.full((B,), j, dtype=torch.long, device=dev)
        bA, bL = bounds_state(X, Mu, s0, E, zb)
        logMu = torch.log(Mu.clamp_min(1e-9))
        feat = features(g, prev, rec, logMu, bA, bL, S['cnt'], tt, X, s0, zb, S['s'], self.dt)
        logits = self.ch65(feat)
        adm = joint_mask(X, Mu, s0, E, S['kprev'], zb, self.ch65.n_obj) & rows[:, None, None]
        live = adm.flatten(1).any(1)
        dead = rows & ~live
        if bool(dead.any()):
            self._f65_fail(dead.nonzero().flatten(), j)
        fin = torch.isfinite(torch.where(adm, logits, torch.zeros_like(logits))).flatten(1).all(1)
        nf = rows & live & ~fin                               # v3: a non-finite chooser input: fail closed, choose nothing
        if bool(nf.any()):
            self._f65_fail(nf.nonzero().flatten(), j, FAIL_NONFINITE)
        rows = rows & live & fin
        if not bool(rows.any()):
            return
        af = adm.flatten(1).clone()
        af[:, 0] |= ~rows                                     # placeholder for rows without a decision (discarded)
        lsm = CH.masked_log_softmax(logits.flatten(1), af)
        k, _ = CH.draw(lsm, u1)
        okd = adm.flatten(1).gather(1, k[:, None])[:, 0]      # v3: the drawn joint option must be admissible
        nd = rows & ~okd
        if bool(nd.any()):
            self._f65_fail(nd.nonzero().flatten(), j, FAIL_NONFINITE)
            rows = rows & okd
            if not bool(rows.any()):
                return
        o, kopt = k // KOPT, k % KOPT
        lp, lp_obj, lp_k, lp_look, lp_mode = split_terms(lsm.view_as(logits), o, kopt, zb)
        w = rows.double()
        S['lq'] += w * lp; S['lq_obj'] += w * lp_obj; S['lq_k'] += w * lp_k; S['lq_mode'] += w * lp_mode
        S['ndec'] += (rows & (adm.flatten(1).sum(1) > 1)).long()
        S['maskstep'] += (rows & (~adm[:, :, :]).flatten(1).any(1)).long()
        S['obj'][rows, j] = o[rows]
        S['kc'][rows, j] = kopt[rows]
        T = option_table(dev)
        L = T['L'][T['pos'][o].clamp_min(0)]
        # ---- place the object (species, or a vocabulary class's members in their canonical plan)
        ri = rows.nonzero().flatten()
        sp = ri[o[ri] < NT]
        self._f65_place(sp, torch.full_like(sp, j), o[sp])
        gr = ri[o[ri] >= NT]
        plan = self._o63plan
        for r_ in gr.tolist():
            ci = int(o[r_]) - NT
            seq, start = P63.class_plan(ci)
            mem = T['members'][int(T['pos'][int(o[r_])])]
            rr = torch.tensor([r_], device=dev)
            for i, (cl, s_in) in enumerate(zip(mem, start)):
                self._f65_place(rr, torch.tensor([j + i], device=dev), torch.tensor([cl], device=dev))
                plan['inner'][r_, j + i] = s_in
            plan['cls'][r_, j] = ci
            plan['glen'][r_, j] = len(mem)
        e = j + L - 1                                         # the object's last slot
        S['pos'][ri] = (e + 1)[ri]
        S['kopt_at'][ri, j] = kopt[ri]
        S['kprev'][ri] = kopt[ri]
        Xo = S['X']
        # ---- k >= 2: free-mode bounds of the object's splits
        r3 = ri[kopt[ri] == 3]
        if len(r3):
            e3 = e[r3]
            s3 = lb65.S_MAX - 1 - e3
            LC = BD.LC2(Xo[r3], s3, E[r3])
            AC = BD.AC2(Xo[r3], s3)
            S['lc_at'][r3, j] = LC
            S['ac_at'][r3, j] = AC
            M = mask.shape[1]
            ar = torch.arange(M, device=dev)
            for i in range(int(L[r3].max())):
                q_ = j + i
                sel = (j + i) <= e3
                if not bool(sel.any()):
                    continue
                rs, es = r3[sel], e3[sel]
                win = ((ar[None] > q_) & (ar[None] <= es[:, None])).to(st['lo'].dtype)
                st['lo'][rs, q_] = (st['m_min'][rs] * win).sum(1) + LC[sel]
                st['an'][rs, q_] = (st['m_anchor'][rs] * win).sum(1) + AC[sel]
        # ---- STOP
        r0 = ri[kopt[ri] <= 1]
        self._f65_stop(r0, (e + 1)[r0], kopt[r0] == 0)
        S['cap'][r0] += ((e + 1)[r0] >= lb65.S_MAX).long()
        # ---- k = 1: the look-ahead pick (the last species and the remnant mode), now
        r2 = ri[kopt[ri] == 2]
        if len(r2):
            m_obj = torch.zeros(B, dtype=torch.float64, device=dev)
            m_obj[ri] = T['m'][T['pos'][o[ri]]]
            Mav = Mu - m_obj
            X2 = S['X'].clone()
            s2 = (lb65.S_MAX - 1 - e).clamp_min(0)
            lk = torch.ones(B, dtype=torch.bool, device=dev)
            bA2, bL2 = bounds_state(X2, Mav, s2, E, lk)
            feat2 = features(g, prev, rec, logMu, bA2, bL2, S['cnt'], tt, X2, s2, lk, S['s'], self.dt)
            logits2 = self.ch65(feat2)
            sel2 = torch.zeros(B, dtype=torch.bool, device=dev); sel2[r2] = True
            adm2 = joint_mask(X2, Mav, s2, E, S['kprev'], lk, self.ch65.n_obj) & sel2[:, None, None]
            live2 = adm2.flatten(1).any(1)
            dead2 = sel2 & ~live2
            if bool(dead2.any()):
                self._f65_fail(dead2.nonzero().flatten(), j)
            fin2 = torch.isfinite(torch.where(adm2, logits2, torch.zeros_like(logits2))).flatten(1).all(1)
            nf2 = sel2 & live2 & ~fin2
            if bool(nf2.any()):
                self._f65_fail(nf2.nonzero().flatten(), j, FAIL_NONFINITE)
            sel2 = sel2 & live2 & fin2
            af2 = adm2.flatten(1).clone()
            af2[:, 0] |= ~sel2
            lsm2 = CH.masked_log_softmax(logits2.flatten(1), af2)
            k2, _ = CH.draw(lsm2, u2)
            okd2 = adm2.flatten(1).gather(1, k2[:, None])[:, 0]
            nd2 = sel2 & ~okd2
            if bool(nd2.any()):
                self._f65_fail(nd2.nonzero().flatten(), j, FAIL_NONFINITE)
                sel2 = sel2 & okd2
            x, md = k2 // KOPT, k2 % KOPT
            lpx, _, _, lpl, lpm = split_terms(lsm2.view_as(logits2), x, md, lk)
            w2 = sel2.double()
            S['lq'] += w2 * lpx; S['lq_look'] += w2 * lpl; S['lq_mode'] += w2 * lpm
            S['ndec'] += (sel2 & (adm2.flatten(1).sum(1) > 1)).long()
            r2 = sel2.nonzero().flatten()
            px = (e + 1)[r2]
            S['obj'][r2, px] = x[r2]
            S['kc'][r2, px] = md[r2]
            self._f65_place(r2, px, x[r2])
            S['pos'][r2] = px + 1
            self._f65_stop(r2, px + 1, md[r2] == 0)
            S['cap'][r2] += ((px + 1) >= lb65.S_MAX).long()

    def _c59_open_top(self, orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M):
        """pret59's top opening; free mode: a group with >= 2 non-remnant slots after it gets lo / A = LC2 / AC2 after the
        group (stored at its pick) and the nrest feature 2 (U5). Other rows: pret59's code (rest known)."""
        S = self._f65s
        if S is None:
            return super()._c59_open_top(orow, Csel, j, g, sig, K, n, md, mdep, adep, var_dep, P_main, kmag, W, M)
        import geo59 as GO
        st = self._c59
        Pm = P_main()[orow]
        one = torch.ones_like(Csel)
        suf = ((one << (n[orow] - 1).clamp_min(0)) - 1) & ~((one << (j + 1)) - 1)
        rest = suf & ~K[orow] & ~Csel
        nrest = GO.popcount(rest, M)
        srest = GO.sum_m(md, orow, rest, M)
        lo, A = srest + mdep[orow], srest + adep[orow]
        k3 = S['kopt_at'][orow, j] == 3
        lo = torch.where(k3, S['lc_at'][orow, j], lo)
        A = torch.where(k3, S['ac_at'][orow, j], A)
        nrest = torch.where(k3, torch.full_like(nrest, 2), nrest)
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

    @torch.no_grad()
    def _f65_audit(self, p, stats):
        """Post-hoc conservation check of every finished, non-failed event [B] long (0 = conserved): Q, B, Le, Lmu, catalog
        nucleus remnant at n - 1, 4-momentum closure."""
        BD = lb65.bounds(p.device)
        cls, n = stats['c65_cls'], stats['c65_n']
        B, M = cls.shape
        ar = torch.arange(M, device=p.device)[None]
        free = (ar < (n - 1)[:, None]) & (cls >= 0)
        q = (BD.q[cls.clamp_min(0)] * free[..., None]).sum(1)
        rc = cls[torch.arange(B, device=p.device), (n - 1).clamp_min(0)]
        X = BD.init[None] - q
        c, ok = BD.remnant(X)
        bad = ~ok | (c != rc)
        P = (p[:, :M] * (ar < n[:, None])[..., None]).sum(1)
        bad = bad | ((P[:, 1:].abs().amax(1)) > 1e-6)
        fin = ~stats['fail']
        return (bad & fin).long()


_MADE = {}


def make(base):
    """The free chooser over a base model class (pret63.PRET for C; any subclass of it, e.g. a B variant, for D)."""
    if base is P63.PRET:
        return PRET
    assert issubclass(base, P63.PRET), base
    if base not in _MADE:
        _MADE[base] = type('PRET65F_' + base.__name__, (PRET, base), {})
    return _MADE[base]


def fingerprint():
    return lb65.fingerprint()
