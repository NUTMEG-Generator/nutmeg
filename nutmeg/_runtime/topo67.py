"""Test 67 (DESIGN67): the topology block T = p(non-remnant species multiset, remnant mode | initial state).

Sequence: inputs [BOS, t_1 .. t_n, EOS] (t = particle tokens in ascending catalog order, lb67.PART), targets [t_1 .. t_n, EOS]
at positions 0..n (32-way: 31 classes + EOS) and the remnant mode (ground 0 / continuum 1) at position n + 1 (2-way).
Because the order is canonical, p(list) = p(multiset). The remnant class follows from exact conservation (lb67.remnant).
Every prediction is masked by lb67's exact feasibility (charge, baryon, Le, Lmu with a catalog-nucleus remnant, slot cap 32,
energy with the bank's remnant floor), identically in teacher forcing and sampling.
Conditioning: an initial-state encoder (log E_nu Fourier features as Test 65's K, W, kmag) added to every position, and the
original factorised model's remaining_v1 features per position (the state after the prefix): signed remaining charge / baryon /
Le / Lmu budgets, slots left, mass so far, the energy slack of the lightest completion; zero-initialised projection.
Test 74 (source74): target-dependent residual (lb67.TARGET). For a free nucleon the list holds EVERY final particle (the
dependent included), the residual is null (EOS iff the ledger is 0) and the mode is ground; INIT and the W offset of the
conditioning come from the tables (Ar40: lb67.INIT and 37.2, i.e. Test 67 exactly). rows_from_sample puts the dependent
(max (reference mass, identity key) = max (reference mass, PDG) among ordinary particles, as canonical_order) last.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import lb67

VERSION = 't67-v1' if lb67.TARGET == 'ar40' else 't74-v1'
NF = 8
LMAX = lb67.S_MAX + 2            # BOS + up to 32 tokens + EOS


def init_features(rows):
    return dict(E0=rows['initial_p4'][:, 0, 0].double(), W=rows['W'].double(), kmag=rows['kmag'].double())


def contract_record(d, L, H, ff, nfreq, lr, clip):
    LB = lb67.tables('cpu')
    return dict(version=VERSION, d=d, L=L, H=H, ff=ff, nfreq=nfreq, order=LB.part.tolist(), s_max=lb67.S_MAX, init=list(LB.INIT),
                target=LB.target, proj=lb67.PROJ, w_off=LB.W_OFF,
                tables=lb67.VERSION, grid=dict(B=list(lb67.B_RANGE), Q=list(lb67.Q_RANGE), L=list(lb67.L_RANGE)), tol=lb67.TOL,
                lr=lr, clip=clip)


def targets_from_rows(rows, LB):
    """Table / batch rows -> token lists [B, 32] (ascending, -1 pad), n [B] particles, mode [B], remnant class [B].
    Asserts the bank's layout: one nucleus, in the last live slot; every other live slot a catalog particle.
    Free nucleon (Test 74): no nucleus anywhere; every live slot is a list particle; remnant = 0 (null), mode = 0."""
    cl = rows['classes'].long().to(LB.dev)
    sm = rows['slot_mask'].bool().to(LB.dev)
    B, M = cl.shape
    ns = sm.sum(1)
    ar = torch.arange(B, device=LB.dev)
    tok = LB.tok_of_class[cl.clamp_min(0)]
    if LB.free:
        live_p = sm
        assert bool((tok[live_p] >= 0).all()), 'a live slot of a free-nucleon row is not a catalog particle'
        rem = torch.zeros(B, dtype=torch.long, device=LB.dev)
        mode = torch.zeros(B, dtype=torch.long, device=LB.dev)
    else:
        rp = (ns - 1).clamp_min(0)
        rem = cl[ar, rp]
        live_p = sm & (torch.arange(M, device=LB.dev)[None] < rp[:, None])
        assert bool(LB.nuc.to(LB.dev)[rem].all()), 'remnant slot is not a nucleus'
        assert bool((tok[live_p] >= 0).all()), 'a non-remnant slot is not a catalog particle'
        mode = rows['variable'].bool().to(LB.dev)[ar, rp].long()
    t = torch.where(live_p, tok, torch.full_like(tok, 99))
    t, _ = t.sort(1)
    n = live_p.sum(1)
    lists = torch.full((B, lb67.S_MAX), -1, dtype=torch.long, device=LB.dev)
    w = min(M, lb67.S_MAX)
    lists[:, :w] = torch.where(t[:, :w] < 99, t[:, :w], torch.full_like(t[:, :w], -1))
    return lists, n, mode, rem


class TopoModel(nn.Module):
    def __init__(self, d=320, L=6, H=8, ff=4, nfreq=8, dev='cpu'):
        super().__init__()
        self.cfg = dict(d=d, L=L, H=H, ff=ff, nfreq=nfreq)
        self.nfreq = nfreq
        self.tok = nn.Embedding(lb67.BOS + 1, d)
        self.pos = nn.Embedding(LMAX, d)
        self.cond = nn.Sequential(nn.Linear(4 + 2 * nfreq, d), nn.GELU(), nn.Linear(d, d))
        self.feat = nn.Linear(NF, d)
        nn.init.zeros_(self.feat.weight); nn.init.zeros_(self.feat.bias)
        layer = nn.TransformerEncoderLayer(d, H, ff * d, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, lb67.NTOK + 1)
        self.mode_head = nn.Linear(d, 2)
        self.register_buffer('causal', torch.triu(torch.full((LMAX, LMAX), float('-inf')), 1), persistent=False)
        self.LB = None
        self.to(dev)

    def tables(self):
        dev = self.tok.weight.device
        if self.LB is None or self.LB.dev != dev:
            self.LB = lb67.tables(dev)
        return self.LB

    # ------------------------------------------------------------------------------------------------ features
    def cond_features(self, init):
        E0 = init['E0'].float()
        le = torch.log(E0.clamp_min(1e-3))
        k = torch.arange(1, self.nfreq + 1, device=E0.device, dtype=torch.float32)
        ang = le[:, None] * k[None] * math.pi / 2.5
        W = init['W'].float()
        return torch.cat((le[:, None], (E0 / 10)[:, None], ((W - self.tables().W_OFF) / 8)[:, None], (init['kmag'].float() / 8)[:, None],
                          torch.sin(ang), torch.cos(ang)), 1)

    def state_features(self, X, s, M, W, lcs):
        slack = W - M - lcs
        fin = torch.isfinite(slack)
        sl = torch.where(fin, slack, torch.zeros_like(slack)).clamp_min(0)
        Xd = X.double()
        I0 = self.tables().INIT
        return torch.stack(((Xd[..., 0] - I0[0]) / 8, (Xd[..., 1] - I0[1]) / 8, Xd[..., 2], Xd[..., 3] - I0[3],
                            s.double().expand_as(M) / lb67.S_MAX, M.double() / 10, torch.log1p(sl) / 2,
                            (~fin | (slack <= 0)).double()), -1).float()

    def forward(self, x_in, feats, cond):
        Lx = x_in.shape[1]
        h = self.tok(x_in) + self.pos.weight[None, :Lx] + self.cond(cond)[:, None] + self.feat(feats)
        h = self.tr(h, mask=self.causal[:Lx, :Lx], is_causal=True)
        h = self.norm(h)
        return self.head(h), self.mode_head(h)

    # ------------------------------------------------------------------------------------------------ teacher forcing
    def prefix_states(self, lists, n, init):
        """States after each prefix t = 0..n of every row (packed): row, t, jl, s, X, M; plus per-row W, E."""
        LB = self.tables()
        dev = LB.dev
        B = lists.shape[0]
        T = lb67.S_MAX + 1
        tk = lists.clamp_min(0)
        valid = torch.arange(lb67.S_MAX, device=dev)[None] < n[:, None]
        dq = torch.where(valid[..., None], LB.qtok[tk], torch.zeros_like(LB.qtok[tk]))
        dm = torch.where(valid, LB.mtok[tk], torch.zeros_like(LB.mtok[tk]))
        X0 = torch.tensor(LB.INIT, device=dev)
        Xc = X0[None, None] - torch.cat((torch.zeros_like(dq[:, :1]), dq.cumsum(1)), 1)          # [B, 33, 4]
        Mc = torch.cat((torch.zeros_like(dm[:, :1]), dm.cumsum(1)), 1)                               # [B, 33]
        jl = torch.cat((torch.zeros_like(tk[:, :1]), torch.where(valid, tk, torch.zeros_like(tk))), 1)   # [B, 33]
        sl = lb67.S_MAX - torch.arange(T, device=dev)[None].expand(B, T)
        live = torch.arange(T, device=dev)[None] <= n[:, None]
        W = init['W'].double().to(dev)
        E = LB.energy(W)
        return Xc, Mc, jl, sl, live, W, E

    def nll(self, init, lists, mode, n=None, return_info=False):
        """-log p_T(multiset, mode | initial state) [B] float64 (lists [B, 32] token indices or -1; any order)."""
        LB = self.tables()
        dev = LB.dev
        lists = lists.to(dev).long()
        lists = torch.where(lists >= 0, lists, torch.full_like(lists, 99)).sort(1)[0]
        lists = torch.where(lists < 99, lists, torch.full_like(lists, -1))
        if n is None:
            n = (lists >= 0).sum(1)
        init = {k: v.to(dev) for k, v in init.items()}
        B = lists.shape[0]
        Xc, Mc, jl, sl, live, W, E = self.prefix_states(lists, n, init)
        lists = F.pad(lists, (0, 1), value=-1)                      # 33 columns (a 32-particle row reads one past its end)
        Lx = int(n.max()) + 2
        T = Lx - 1                                                  # list positions 0..n
        r_, t_ = live[:, :T].nonzero(as_tuple=True)
        with torch.no_grad():
            al, lcs = LB.masks(jl[r_, t_], sl[r_, t_], Xc[r_, t_], Mc[r_, t_], W[r_], E[r_])
            allowed = torch.zeros(B, T, lb67.NTOK + 1, dtype=torch.bool, device=dev)
            allowed[r_, t_] = al
            lcs_f = torch.full((B, T), math.inf, dtype=torch.float64, device=dev)
            lcs_f[r_, t_] = lcs
            ar = torch.arange(B, device=dev)
            mm = LB.mode_masks(Xc[ar, n], Mc[ar, n], W, E)
            f0 = self.state_features(Xc[:, :T], sl[:, :T], Mc[:, :T], W[:, None], lcs_f)
            feats = torch.zeros(B, Lx, NF, device=dev)
            feats[:, :T] = f0
            feats[ar, n + 1] = f0[ar, n]                               # position n + 1 (input EOS): the state after n particles
            feats = torch.where(torch.arange(Lx, device=dev)[None, :, None] <= (n + 1)[:, None, None], feats, torch.zeros_like(feats))
        x_in = torch.full((B, Lx), 0, dtype=torch.long, device=dev)
        x_in[:, 0] = lb67.BOS
        pos = torch.arange(1, Lx, device=dev)[None]
        tok_in = torch.where(pos <= n[:, None], lists[:, :Lx - 1].clamp_min(0), torch.full_like(pos.expand(B, -1), lb67.EOS))
        x_in[:, 1:] = tok_in
        y = torch.where(torch.arange(T, device=dev)[None] < n[:, None], lists[:, :T].clamp_min(0), torch.full((B, T), lb67.EOS, device=dev))
        logits, mlog = self.forward(x_in, feats, self.cond_features(init))
        mode = mode.to(dev).long()
        tgt_ok = allowed.gather(2, y[..., None])[..., 0] | ~live[:, :T]
        mode_ok = mm.gather(1, mode[:, None])[:, 0]
        masked_truth = ~tgt_ok.all(1) | ~mode_ok
        al_eff = allowed | ~live[:, :T, None] | ~tgt_ok[..., None]      # padded positions / masked truth: no -inf rows (NaN-safe)
        mm_eff = mm | ~mode_ok[:, None]
        lg = logits[:, :T].float().masked_fill(~al_eff, float('-inf'))
        lp = torch.log_softmax(lg, -1).gather(2, y[..., None])[..., 0]
        lp = torch.where(live[:, :T], lp, torch.zeros_like(lp))
        ml = mlog[ar, n + 1].float().masked_fill(~mm_eff, float('-inf'))
        lpm = torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0]
        nll = -(lp.double().sum(1) + lpm.double())
        nll = torch.where(masked_truth, torch.full_like(nll, math.inf), nll)
        if not return_info:
            return nll
        return nll, dict(masked_truth=masked_truth, n=n)

    def nll_rows(self, rows):
        LB = self.tables()
        lists, n, mode, _ = targets_from_rows(rows, LB)
        return self.nll(init_features(rows), lists, mode, n=n, return_info=True)

    # ------------------------------------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, init, generator=None):
        LB = self.tables()
        dev = LB.dev
        init = {k: v.to(dev) for k, v in init.items()}
        B = len(init['W'])
        W = init['W'].double()
        E = LB.energy(W)
        cond = self.cond_features(init)
        X = torch.tensor(LB.INIT, device=dev)[None].repeat(B, 1)
        M = torch.zeros(B, dtype=torch.float64, device=dev)
        jl = torch.zeros(B, dtype=torch.long, device=dev)
        s = torch.full((B,), lb67.S_MAX, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        dead = torch.zeros(B, dtype=torch.bool, device=dev)
        n = torch.zeros(B, dtype=torch.long, device=dev)
        lists = torch.full((B, lb67.S_MAX), -1, dtype=torch.long, device=dev)
        lq = torch.zeros(B, dtype=torch.float64, device=dev)        # the sampler's own log q of its draws (fidelity check)
        x_in = torch.zeros(B, LMAX, dtype=torch.long, device=dev)
        x_in[:, 0] = lb67.BOS
        feats = torch.zeros(B, LMAX, NF, device=dev)
        for t in range(lb67.S_MAX + 1):
            act = ~done
            if not bool(act.any()):
                break
            al, lcs = LB.masks(jl, s, X, M, W, E)
            feats[:, t] = self.state_features(X, s, M, W, lcs)
            logits, _ = self.forward(x_in[:, :t + 1], feats[:, :t + 1], cond)
            lg = logits[:, t].float().masked_fill(~al, float('-inf'))
            nd = act & ~al.any(1)
            dead |= nd
            pr = torch.softmax(torch.where(al.any(1, keepdim=True), lg, torch.zeros_like(lg)), -1)
            y = torch.multinomial(pr, 1, generator=generator)[:, 0]
            y = torch.where(act & ~nd, y, torch.full_like(y, lb67.EOS))
            lq += torch.where(act & ~nd, torch.log_softmax(lg, -1).gather(1, y[:, None])[:, 0].double(), torch.zeros_like(lq))
            fin = act & (y == lb67.EOS)
            go = act & (y < lb67.EOS)
            yc = y.clamp_max(lb67.NTOK - 1)
            lists[go, n[go]] = yc[go]
            X = torch.where(go[:, None], X - LB.qtok[yc], X)
            M = torch.where(go, M + LB.mtok[yc], M)
            jl = torch.where(go, yc, jl)
            s = torch.where(go, s - 1, s)
            n = torch.where(go, n + 1, n)
            x_in[:, t + 1] = torch.where(act, y, x_in[:, t + 1])
            if t + 1 < LMAX:
                feats[:, t + 1] = torch.where(fin[:, None], feats[:, t], feats[:, t + 1])
            done |= fin
        dead |= ~done
        # mode at position n + 1 (input EOS)
        logits, mlog = self.forward(x_in[:, :int(n.max()) + 2], feats[:, :int(n.max()) + 2], cond)
        ar = torch.arange(B, device=dev)
        mm = LB.mode_masks(X, M, W, E)
        ml = mlog[ar, n + 1].float().masked_fill(~mm, float('-inf'))
        dead |= ~mm.any(1)
        pm = torch.softmax(torch.where(mm.any(1, keepdim=True), ml, torch.zeros_like(ml)), -1)
        mode = torch.multinomial(pm, 1, generator=generator)[:, 0]
        lq += torch.where(mm.any(1), torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0].double(), torch.zeros_like(lq))
        rem = LB.remnant(X)
        dead |= rem < 0
        classes = torch.full((B, lb67.S_MAX + 1), -1, dtype=torch.long, device=dev)
        live = torch.arange(lb67.S_MAX, device=dev)[None] < n[:, None]
        classes[:, :lb67.S_MAX] = torch.where(live, LB.part[lists.clamp_min(0)], torch.full_like(lists, -1))
        if LB.free:                                     # Test 74: null residual, no residual slot
            return dict(classes=classes, n=n, mode=mode, dead=dead, tokens=lists, X=X, M=M, lq=lq)
        classes[ar, n] = rem
        return dict(classes=classes, n=n + 1, mode=mode, dead=dead, tokens=lists, X=X, M=M, lq=lq)


def build_topo(t67, dev='cpu'):
    assert t67['version'] == VERSION and t67['tables'] == lb67.VERSION, t67
    T = TopoModel(t67['d'], t67['L'], t67['H'], t67['ff'], t67['nfreq'], dev=dev)
    assert T.tables().part.tolist() == list(t67['order'])
    return T


def rows_from_sample(rows, out, Mg=33):
    """Table rows with every slot field rebuilt for a sampled list (INTERFACE67): token order, remnant last."""
    LB = lb67.tables('cpu')
    cls = out['classes'].cpu().long()
    n = out['n'].cpu().long()
    mode = out['mode'].cpu().long()
    B = len(n)
    ar = torch.arange(Mg)[None]
    sm = ar < n[:, None]
    remm = ar == (n - 1)[:, None]
    clc = torch.zeros(B, Mg, dtype=torch.long)
    clc[:, :cls.shape[1]] = cls.clamp_min(0)
    clc = torch.where(sm, clc, torch.zeros_like(clc))
    if LB.free:                                         # Test 74: the dependent (max (reference, PDG)) goes last
        key = torch.where(sm, LB.ref.cpu()[clc] * 1e6 + LB.pdg.cpu()[clc].double() * 1e-6, torch.full((B, Mg), -1e30, dtype=torch.float64))
        dep = key.argmax(1)
        last = (n - 1).clamp_min(0)
        a_ = torch.arange(B)
        cd, cl_ = clc[a_, dep].clone(), clc[a_, last].clone()
        clc[a_, dep] = cl_; clc[a_, last] = cd
        mode = torch.zeros_like(mode)
    var = remm & (mode == 1)[:, None]
    ref = LB.ref.cpu()[clc]
    E = LB.energy(rows['W'].double().cpu())
    lower = torch.where(var, LB.floor(LB.q.cpu()[clc, 1], E[:, None]), ref)
    r = {k: v for k, v in rows.items()}
    r['slot_mask'] = sm
    r['classes'] = clc.to(rows['classes'].dtype)
    r['modes'] = torch.where(var, 1, 0).to(rows['modes'].dtype)
    r['variable'] = var
    r['fixed_mass64'] = torch.where(sm, lower, torch.zeros_like(lower))
    r['fixed_mass'] = r['fixed_mass64'].float()
    r['mass_lower'] = r['fixed_mass64'].clone()
    r['reference'] = torch.where(sm, ref, torch.zeros_like(ref))
    pdg = LB.pdg[clc]
    g_ = 11 + 2 * ((abs(lb67.PROJ) - 11) // 2)                  # Test 74: the projectile's lepton family (numu: 13 / 14)
    fam = (pdg.abs() == g_) | (pdg.abs() == g_ + 1)
    fam &= sm & ~remm
    has = fam.any(1)
    first = torch.where(fam, ar.expand(B, -1), torch.full_like(clc, Mg)).amin(1)
    r['lep_slot'] = torch.where(has, first, torch.zeros_like(first)).to(rows['lep_slot'].dtype)
    r['lep_ok'] = has
    if 'lead' in rows:
        r['lead'] = torch.zeros_like(rows['lead'])
    r['p_true'] = rows['p']
    r['p'] = torch.zeros(B, Mg, 4, dtype=rows['p'].dtype)
    for k in ('g61_top', 'g61_sub'):
        if k in rows:
            r[k] = torch.zeros_like(rows[k])
    return r
