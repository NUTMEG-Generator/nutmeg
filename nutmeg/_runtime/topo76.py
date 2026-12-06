"""Test 76 (DESIGN76): C, the composition block of G2 = p(s, non-remnant species multiset, remnant mode | the two initial particles).

Sequence (inputs):  i1, i2, s, t_1 .. t_n, EOS          (i = initial particles in catalog order, s = the squared CM energy)
Predictions:        position 1 (input i2)      -> s: mixture of NMIX logistics in y = logit(u), u = (s - s_lo) / (s_hi - s_lo)
                    positions 2 .. n + 2       -> t_1 .. t_n, EOS (32-way, masked exactly as Test 67's T)
                    position n + 3 (input EOS) -> the remnant mode (2-way)
Differences from Test 67's T (topo67), everything else identical (tables, masks, state features, canonical order):
  * the initial particles are tokens: a catalog-class embedding shared by initial and final particles + a role embedding;
    which particle is the projectile is not an input;
  * s is generated (p(s | i1, i2)) or given (fixed s); the conditioning vector is built from invariants only:
    T_cm = sqrt(s) - m1 - m2 (log, linear, Fourier) and y; it is added from the s position on;
  * the conservation budgets are the sum of the initial particles' quantum numbers (== lb67.INIT for numu + Ar40: asserted).
The s support [s_lo, s_hi) is dataset metadata (the flux limits E_lo, E_hi with the second particle at rest), stored in the
contract; a logistic in y is uniform in u, so a finite density at the support edges is natural; no draw leaves the support.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import lb67
import topo67
from topo67 import NF, targets_from_rows

VERSION = 't76-v1'
LMAX76 = topo67.LMAX + 2          # i1, i2, s (replaces BOS), up to 32 tokens, EOS
NMIX = 16
LOGS_MIN, LOGS_MAX = -7.0, 3.0
U_EPS = 1e-12
# Start of the s mixture (fixed 9 Nov after run g76_G2): weights equal, centres at y_k = logit((k + 1/2) / NMIX), log-widths
# S_INIT_LOGS. A head started at exactly zero keeps all NMIX components identical forever (they receive identical gradients),
# so it acts as one logistic: run g76_G2 was trained that way (topo76.py.g76_G2_zero_init). S_INIT records which start a run used.
S_INIT = 'spread-v1'
S_INIT_LOGS = -1.0

# numu Ar40 bank (DESIGN76): initial species ids of the AR tables -> PDG; flux limits; the second particle at rest
INIT_PDG = {7: 14, 0: 1000180400}
SUPPORT = dict(E_lo=0.2, E_hi=9.0, frame='second initial particle at rest; first along +z')


def support_record(m1, m2, E_lo=SUPPORT['E_lo'], E_hi=SUPPORT['E_hi']):
    """s = m1^2 + m2^2 + 2 E m2 at the flux limits (E_hi excluded)."""
    s_lo = m1 * m1 + m2 * m2 + 2 * E_lo * m2
    s_hi = m1 * m1 + m2 * m2 + 2 * E_hi * m2
    return dict(E_lo=E_lo, E_hi=E_hi, m1=m1, m2=m2, s_lo=s_lo, s_hi=s_hi, frame=SUPPORT['frame'])


def init_classes(LB):
    """initial species id -> catalog class (particles: the class with that PDG; nuclei: the bank's remnant class)."""
    n_id = max(INIT_PDG) + 1
    out = torch.full((n_id,), -1, dtype=torch.long)
    for sid, p in INIT_PDG.items():
        if p >= 1000000000:
            Z, A = (p // 10000) % 1000, (p // 10) % 1000
            out[sid] = int(LB.azcls[A, Z])
        else:
            c = (LB.pdg == p).nonzero().flatten()
            out[sid] = int(c[0])
        assert out[sid] >= 0 and int(LB.pdg[out[sid]]) == p, (sid, p)
    return out


def s_of_rows(rows):
    p = rows['initial_p4'].double()
    m = rows['initial_mask'].bool() if 'initial_mask' in rows else torch.ones(p.shape[:2], dtype=torch.bool)
    P = (p * m[..., None]).sum(1)
    return P[:, 0].square() - P[:, 1:].square().sum(-1)


def init_features(rows):
    """Rows -> C's inputs: initial species ids [B, 2], initial masses [B, 2], s [B], W [B] (the table's W = sqrt(s) exactly)."""
    p = rows['initial_p4'].double()
    m2 = (p[..., 0].square() - p[..., 1:].square().sum(-1)).clamp_min(0)
    return dict(sid=rows['initial_species_id'].long(), mass=m2.sqrt(), s=s_of_rows(rows), W=rows['W'].double())


def contract_record(d, L, H, ff, nfreq, lr, clip, support, s_loss=True):
    r = topo67.contract_record(d, L, H, ff, nfreq, lr, clip)
    r.update(version=VERSION, nmix=NMIX, support=dict(support), init_pdg={int(k): int(v) for k, v in INIT_PDG.items()},
             s_loss=bool(s_loss), lmax=LMAX76, s_init=S_INIT)
    return r


def init_s_head(lin):
    """Symmetry-breaking start of the s mixture head (nn.Linear(d, 3 NMIX): logits a, centres mu, log-widths ls)."""
    with torch.no_grad():
        lin.weight.zero_()
        k = torch.arange(NMIX, dtype=torch.float64)
        u = (k + 0.5) / NMIX
        b = torch.cat((torch.zeros(NMIX, dtype=torch.float64), torch.log(u) - torch.log1p(-u), torch.full((NMIX,), S_INIT_LOGS, dtype=torch.float64)))
        lin.bias.copy_(b.to(lin.bias.dtype))
    return lin


class TopoModel76(nn.Module):
    def __init__(self, d=256, L=6, H=8, ff=4, nfreq=8, support=None, s_loss=True, dev='cpu'):
        super().__init__()
        assert support is not None, 'the s support is dataset metadata: pass support_record(...)'
        self.cfg = dict(d=d, L=L, H=H, ff=ff, nfreq=nfreq)
        self.nfreq = nfreq
        self.s_loss = bool(s_loss)
        LB0 = lb67.tables('cpu')
        self.ncls = len(LB0.pdg)
        self.cls = nn.Embedding(self.ncls, d)            # catalog-class embedding, shared by initial and final particles
        self.role = nn.Embedding(2, d)                   # 0 initial, 1 final
        self.eos = nn.Embedding(1, d)
        self.pos = nn.Embedding(LMAX76, d)
        nc = 3 + 2 * nfreq
        self.cond = nn.Sequential(nn.Linear(nc, d), nn.GELU(), nn.Linear(d, d))
        self.s_in = nn.Linear(nc, d)
        self.feat = nn.Linear(NF, d)
        nn.init.zeros_(self.feat.weight); nn.init.zeros_(self.feat.bias)
        layer = nn.TransformerEncoderLayer(d, H, ff * d, dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, lb67.NTOK + 1)
        self.mode_head = nn.Linear(d, 2)
        self.s_head = nn.Linear(d, 3 * NMIX)
        init_s_head(self.s_head)        # spread start (S_INIT); an all-zero start never separates the components (run g76_G2)
        self.register_buffer('causal', torch.triu(torch.full((LMAX76, LMAX76), float('-inf')), 1), persistent=False)
        self.register_buffer('init_cls', init_classes(LB0), persistent=False)
        self.support = dict(support)
        self.s_lo, self.s_hi = float(support['s_lo']), float(support['s_hi'])
        self.LB = None
        self.to(dev)

    def tables(self):
        dev = self.cls.weight.device
        if self.LB is None or self.LB.dev != dev:
            self.LB = lb67.tables(dev)
        return self.LB

    # ------------------------------------------------------------------------------------------------ s chart and density
    def chart(self, s):
        u = ((s.double() - self.s_lo) / (self.s_hi - self.s_lo))
        inside = (u > 0) & (u < 1)
        u = u.clamp(U_EPS, 1 - U_EPS)
        return torch.log(u) - torch.log1p(-u), u, inside

    def s_logpdf(self, hs, s):
        """log p(s) per GeV^2 [B] float64 from the hidden state hs [B, d]; also returns 'inside' [B]."""
        y, u, inside = self.chart(s)
        a, mu, ls = self.s_head(hs).double().split(NMIX, -1)
        ls = ls.clamp(LOGS_MIN, LOGS_MAX)
        z = (y[:, None] - mu) * torch.exp(-ls)
        lpk = -z - ls - 2 * F.softplus(-z)
        lp_y = torch.logsumexp(torch.log_softmax(a, -1) + lpk, -1)
        return lp_y - torch.log(u) - torch.log1p(-u) - math.log(self.s_hi - self.s_lo), inside

    @torch.no_grad()
    def s_sample(self, hs, generator=None):
        a, mu, ls = self.s_head(hs).double().split(NMIX, -1)
        ls = ls.clamp(LOGS_MIN, LOGS_MAX)
        k = torch.multinomial(torch.softmax(a, -1).float(), 1, generator=generator)[:, 0]
        v = torch.rand(len(k), generator=generator, device=hs.device, dtype=torch.float64).clamp(1e-15, 1 - 1e-15)
        ar = torch.arange(len(k), device=hs.device)
        y = mu[ar, k] + torch.exp(ls[ar, k]) * (torch.log(v) - torch.log1p(-v))
        u = torch.sigmoid(y).clamp(U_EPS, 1 - U_EPS)
        return self.s_lo + u * (self.s_hi - self.s_lo)

    # ------------------------------------------------------------------------------------------------ features
    def cond_features(self, s, m1, m2):
        """Invariants only: T_cm = sqrt(s) - m1 - m2 (log, linear, Fourier) and the chart coordinate y."""
        W = s.double().clamp_min(0).sqrt()
        tcm = (W - m1.double() - m2.double()).clamp_min(1e-4)
        lt = torch.log(tcm).float()
        y, _, _ = self.chart(s)
        k = torch.arange(1, self.nfreq + 1, device=lt.device, dtype=torch.float32)
        ang = lt[:, None] * k[None] * math.pi / 2.5
        return torch.cat((lt[:, None], (tcm.float() / 8)[:, None], (y.float().clamp(-12, 12) / 4)[:, None],
                          torch.sin(ang), torch.cos(ang)), 1)

    def state_features(self, X, s, M, W, lcs, X0):
        """topo67.TopoModel.state_features with the budgets relative to the row's own initial ledger X0 [B, 4]."""
        slack = W - M - lcs
        fin = torch.isfinite(slack)
        sl = torch.where(fin, slack, torch.zeros_like(slack)).clamp_min(0)
        Xd = X.double()
        I0 = X0.double()
        while I0.dim() < Xd.dim():
            I0 = I0[:, None]
        return torch.stack(((Xd[..., 0] - I0[..., 0]) / 8, (Xd[..., 1] - I0[..., 1]) / 8, Xd[..., 2], Xd[..., 3] - I0[..., 3],
                            s.double().expand_as(M) / lb67.S_MAX, M.double() / 10, torch.log1p(sl) / 2,
                            (~fin | (slack <= 0)).double()), -1).float()

    def initial(self, init):
        """Initial classes [B, 2], masses [B, 2], ledger X0 [B, 4] (asserted == lb67.INIT for the tables in use)."""
        LB = self.tables()
        dev = LB.dev
        sid = init['sid'].to(dev).long()
        cls = self.init_cls.to(dev)[sid]
        assert bool((cls >= 0).all()), 'initial species without a catalog class (INIT_PDG)'
        X0 = LB.q.to(dev)[cls].sum(1)
        assert bool((X0 == torch.tensor(LB.INIT, device=dev)).all()), 'initial ledger != the tables INIT'
        return cls, init['mass'].to(dev).double(), X0

    def embed_prefix(self, cls_i, s, m):
        """Inputs of positions 0, 1 (initial particles) and 2 (s) [B, 3, d]."""
        e = self.cls(cls_i) + self.role.weight[0]
        cf = self.cond_features(s, m[:, 0], m[:, 1])
        return torch.cat((e, self.s_in(cf)[:, None]), 1), cf

    def forward(self, prefix, cf, x_tok, feats):
        """prefix [B, 3, d] (i1, i2, s); x_tok [B, Lt] the token inputs after s (catalog-token index, or NTOK = EOS), all used;
        feats [B, >= 1 + Lt, NF] with feats[:, j] = the state at position 2 + j. Returns hidden states [B, 3 + Lt, d]:
        position 1 predicts s, position 2 + j predicts token j + 1 (or EOS), the input-EOS position predicts the mode."""
        B, Lt = x_tok.shape
        if Lt:
            LB = self.tables()
            is_eos = x_tok >= lb67.NTOK
            cl = LB.part.to(x_tok.device)[x_tok.clamp_max(lb67.NTOK - 1)]
            et = torch.where(is_eos[..., None], self.eos.weight[0].expand(B, Lt, -1), self.cls(cl)) + self.role.weight[1]
            h = torch.cat((prefix, et), 1)
        else:
            h = prefix
        L = h.shape[1]
        h = h + self.pos.weight[None, :L]
        add = self.cond(cf)[:, None] + self.feat(feats[:, :L - 2])
        h = torch.cat((h[:, :2], h[:, 2:] + add), 1)
        h = self.tr(h, mask=self.causal[:L, :L], is_causal=True)
        return self.norm(h)

    # ------------------------------------------------------------------------------------------------ teacher forcing
    def nll(self, init, lists, mode, n=None, return_info=False):
        """-log p_C(s, multiset, mode | i1, i2) [B] float64; info: nll_s, nll_list (list + mode), masked_truth, s_inside."""
        LB = self.tables()
        dev = LB.dev
        lists = lists.to(dev).long()
        lists = torch.where(lists >= 0, lists, torch.full_like(lists, 99)).sort(1)[0]
        lists = torch.where(lists < 99, lists, torch.full_like(lists, -1))
        if n is None:
            n = (lists >= 0).sum(1)
        init = {k: v.to(dev) for k, v in init.items()}
        B = lists.shape[0]
        cls_i, m, X0 = self.initial(init)
        s = init['s'].double()
        Xc, Mc, jl, sl, live, W, E = topo67.TopoModel.prefix_states(self, lists, n, init)
        Xc = X0[:, None] - (torch.tensor(LB.INIT, device=dev)[None, None] - Xc)          # the same ledger, from the row's X0
        lists = F.pad(lists, (0, 1), value=-1)
        T = int(n.max()) + 1                                        # list positions 0..n (targets t_1..t_n, EOS)
        r_, t_ = live[:, :T].nonzero(as_tuple=True)
        with torch.no_grad():
            al, lcs = LB.masks(jl[r_, t_], sl[r_, t_], Xc[r_, t_], Mc[r_, t_], W[r_], E[r_])
            allowed = torch.zeros(B, T, lb67.NTOK + 1, dtype=torch.bool, device=dev)
            allowed[r_, t_] = al
            lcs_f = torch.full((B, T), math.inf, dtype=torch.float64, device=dev)
            lcs_f[r_, t_] = lcs
            ar = torch.arange(B, device=dev)
            mm = LB.mode_masks(Xc[ar, n], Mc[ar, n], W, E)
            f0 = self.state_features(Xc[:, :T], sl[:, :T], Mc[:, :T], W[:, None], lcs_f, X0)
            feats = torch.zeros(B, T + 1, NF, device=dev)
            feats[:, :T] = f0
            feats[ar, n + 1] = f0[ar, n]                               # the input-EOS position: the state after n particles
            feats = torch.where(torch.arange(T + 1, device=dev)[None, :, None] <= (n + 1)[:, None, None], feats, torch.zeros_like(feats))
        # token inputs after s: t_1 .. t_n, EOS (positions 3 .. n + 3); targets of positions 2 .. n + 2; the mode at n + 3
        pos = torch.arange(T, device=dev)[None]
        x_tok = torch.where(pos < n[:, None], lists[:, :T].clamp_min(0), torch.full((B, T), lb67.NTOK, device=dev))
        prefix, cf = self.embed_prefix(cls_i, s, m)
        h = self.forward(prefix, cf, x_tok, feats)                  # length 3 + T (T = max n + 1)
        y = torch.where(torch.arange(T, device=dev)[None] < n[:, None], lists[:, :T].clamp_min(0), torch.full((B, T), lb67.EOS, device=dev))
        logits = self.head(h[:, 2:2 + T])
        mlog = self.mode_head(h[ar, n + 3])
        mode = mode.to(dev).long()
        tgt_ok = allowed.gather(2, y[..., None])[..., 0] | ~live[:, :T]
        mode_ok = mm.gather(1, mode[:, None])[:, 0]
        lps, inside = self.s_logpdf(h[:, 1], s)
        masked_truth = ~tgt_ok.all(1) | ~mode_ok | ~inside
        al_eff = allowed | ~live[:, :T, None] | ~tgt_ok[..., None]
        mm_eff = mm | ~mode_ok[:, None]
        lg = logits.float().masked_fill(~al_eff, float('-inf'))
        lp = torch.log_softmax(lg, -1).gather(2, y[..., None])[..., 0]
        lp = torch.where(live[:, :T], lp, torch.zeros_like(lp))
        ml = mlog.float().masked_fill(~mm_eff, float('-inf'))
        lpm = torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0]
        nll_list = -(lp.double().sum(1) + lpm.double())
        nll_s = -lps
        nll = nll_list + (nll_s if self.s_loss else torch.zeros_like(nll_s))
        nll = torch.where(masked_truth, torch.full_like(nll, math.inf), nll)
        if not return_info:
            return nll
        return nll, dict(masked_truth=masked_truth, n=n, nll_s=nll_s.detach(), nll_list=nll_list.detach(), s_inside=inside)

    def nll_rows(self, rows):
        LB = self.tables()
        lists, n, mode, _ = targets_from_rows(rows, LB)
        return self.nll(init_features(rows), lists, mode, n=n, return_info=True)

    # ------------------------------------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, init, generator=None, free_s=False):
        """free_s: draw s from p(s | i1, i2) (init['s'] ignored); else s = init['s'] (fixed s). Returns topo67's sample dict
        + s [B] float64, W [B] = sqrt(s), lq_s [B] (log density of the drawn / given s)."""
        LB = self.tables()
        dev = LB.dev
        init = {k: v.to(dev) for k, v in init.items()}
        cls_i, m, X0 = self.initial(init)
        B = len(cls_i)
        if free_s:
            e = self.cls(cls_i) + self.role.weight[0]
            h0 = self.tr(e + self.pos.weight[None, :2], mask=self.causal[:2, :2], is_causal=True)
            s = self.s_sample(self.norm(h0)[:, 1], generator)
        else:
            s = init['s'].double()
        W = s.sqrt()
        E = LB.energy(W)
        prefix, cf = self.embed_prefix(cls_i, s, m)
        X = X0.clone()
        M = torch.zeros(B, dtype=torch.float64, device=dev)
        jl = torch.zeros(B, dtype=torch.long, device=dev)
        sl = torch.full((B,), lb67.S_MAX, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        dead = torch.zeros(B, dtype=torch.bool, device=dev)
        n = torch.zeros(B, dtype=torch.long, device=dev)
        lists = torch.full((B, lb67.S_MAX), -1, dtype=torch.long, device=dev)
        lq = torch.zeros(B, dtype=torch.float64, device=dev)
        x_tok = torch.full((B, lb67.S_MAX + 2), lb67.NTOK, dtype=torch.long, device=dev)
        feats = torch.zeros(B, lb67.S_MAX + 2, NF, device=dev)
        lps = None
        for t in range(lb67.S_MAX + 1):
            act = ~done
            if not bool(act.any()):
                break
            al, lcs = LB.masks(jl, sl, X, M, W, E)
            feats[:, t] = self.state_features(X, sl, M, W, lcs, X0)
            h = self.forward(prefix, cf, x_tok[:, :t], feats)                  # positions 0 .. 2 + t
            if lps is None:
                lps, _ = self.s_logpdf(h[:, 1], s)
            lg = self.head(h[:, 2 + t]).float().masked_fill(~al, float('-inf'))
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
            sl = torch.where(go, sl - 1, sl)
            n = torch.where(go, n + 1, n)
            x_tok[:, t] = torch.where(act, torch.where(y == lb67.EOS, torch.full_like(y, lb67.NTOK), y), x_tok[:, t])
            if t + 1 < feats.shape[1]:
                feats[:, t + 1] = torch.where(fin[:, None], feats[:, t], feats[:, t + 1])
            done |= fin
        dead |= ~done
        ar = torch.arange(B, device=dev)
        Lt = int(n.max()) + 1                                       # t_1 .. t_n, EOS of the longest row
        h = self.forward(prefix, cf, x_tok[:, :Lt], feats)
        mm = LB.mode_masks(X, M, W, E)
        ml = self.mode_head(h[ar, n + 3]).float().masked_fill(~mm, float('-inf'))
        dead |= ~mm.any(1)
        pm = torch.softmax(torch.where(mm.any(1, keepdim=True), ml, torch.zeros_like(ml)), -1)
        mode = torch.multinomial(pm, 1, generator=generator)[:, 0]
        lq += torch.where(mm.any(1), torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0].double(), torch.zeros_like(lq))
        rem = LB.remnant(X)
        dead |= rem < 0
        classes = torch.full((B, lb67.S_MAX + 1), -1, dtype=torch.long, device=dev)
        live = torch.arange(lb67.S_MAX, device=dev)[None] < n[:, None]
        classes[:, :lb67.S_MAX] = torch.where(live, LB.part[lists.clamp_min(0)], torch.full_like(lists, -1))
        out = dict(mode=mode, dead=dead, tokens=lists, X=X, M=M, lq=lq, s=s, W=W, lq_s=lps)
        if LB.free:
            out.update(classes=classes, n=n)
            return out
        classes[ar, n] = rem
        out.update(classes=classes, n=n + 1)
        return out


def build_topo(t76, dev='cpu'):
    assert t76['version'] == VERSION and t76['tables'] == lb67.VERSION, t76
    T = TopoModel76(t76['d'], t76['L'], t76['H'], t76['ff'], t76['nfreq'], support=t76['support'], s_loss=t76.get('s_loss', True), dev=dev)
    assert T.tables().part.tolist() == list(t76['order'])
    return T


# ---------------------------------------------------------------------------------------------------- free-s rows
def rows_with_s(rows, s, kmag_fn, scalar_fn):
    """Table rows with every initial-state field rebuilt for a new s (second particle at rest, first along its own direction):
    initial_p4, beam, P, W, kmag, scalars. kmag_fn = brc_kmag(beam, P, W); scalar_fn = scalar_context(E_beam, W) (the table
    builder's own functions, build_ar.convert_rows). basis is built from the beam direction alone and is kept."""
    r = dict(rows)
    p = rows['initial_p4'].double().clone()
    pi = rows['projectile_index'].long()
    ar = torch.arange(len(p))
    tgt = 1 - pi
    m2 = (p[ar, tgt, 0].square() - p[ar, tgt, 1:].square().sum(-1)).clamp_min(0).sqrt()
    assert float(p[ar, tgt, 1:].abs().max()) == 0.0, 'free s needs the second particle at rest'
    m1 = (p[ar, pi, 0].square() - p[ar, pi, 1:].square().sum(-1)).clamp_min(0).sqrt()
    s = s.double().to(p.device)
    E = (s - m1.square() - m2.square()) / (2 * m2)
    k = (E.square() - m1.square()).clamp_min(0).sqrt()
    d = p[ar, pi, 1:] / p[ar, pi, 1:].norm(dim=-1, keepdim=True).clamp_min(1e-300)
    p[ar, pi, 0] = E
    p[ar, pi, 1:] = k[:, None] * d
    r['initial_p4'] = p.to(rows['initial_p4'].dtype)
    pf = r['initial_p4'].double()                                   # what the table stores (float32): the rest follows from it
    beam = pf[ar, pi]
    P = pf.sum(1)
    W = (P[:, 0].square() - P[:, 1:].square().sum(-1)).sqrt()
    r['beam'] = beam.to(rows['beam'].dtype)
    r['P'] = P.to(rows['P'].dtype)
    r['W'] = W.to(rows['W'].dtype)
    r['kmag'] = kmag_fn(beam, P, W).to(rows['kmag'].dtype)
    r['scalars'] = scalar_fn(pf[ar, pi, 0], W).to(rows['scalars'].dtype)
    return r
