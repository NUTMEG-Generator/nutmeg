"""Test 93: Born-type physics rules as SOFT rows of the histogram solver (user's request, 21 Nov 2026: "Born cells as extra rows
with self-generated targets, as in bornloop81 -- implement this").

Rules (definitions agreed 15 Nov 2026, Test 83):
  Born-lite   at fixed x = (|q|, omega, hadrons) the event law's dependence on the beam energy E is the base's:
              m(E | x) = p0(E | x)   <=>   the correction to the base depends on x only, never on E.
  full Born   at fixed (|q|, omega) the density in E stays in span{1, 1/E, 1/E^2} (one-boson exchange: E enters only through the
              lepton factor); the base (GENIE, and G4 on its own draws) is of that form.
Both soft: a first-order allowance of tau = 0.03 per e-fold of E (SC_R93_TAU), not a hard centre with a band.

Rows: CONDITIONAL MOMENTS (Test 83's form), one family = one rule on one cell grid.
  Coarse cells c (the measurements): |q| x omega bins (Test 81's 14 x 13 grid + overflow) x outgoing lepton (charged / neutral =
  the exchanged boson, never mixed) x, for Born-lite, the pion count 0 / 1 / >= 2 (SC_R93_NP=1 adds the proton count).
  Bins: beam-energy bands b (log-spaced, SC_R93_DLNE = 0.5 e-fold by default, 0.2 .. SC_R93_EMAX = 8 GeV); a coarse cell is a
  measurement only with >= SC_R93_NMIN (1000) pool rows (toy: thin rule bins make the step's measured rule response noisy and
  the solve stalls).
  Fine cells j inside each coarse cell: |q| in steps of SC_R93_DQ = 0.05 GeV, omega in steps of SC_R93_DW = 0.025 GeV (the
  coarse edges are multiples of these), same discrete labels.
  Row value of an event i in cell c:  psi_ib = [b_i = b] - P0(b | j_i),  P0(b | j) = the base's band shares in fine cell j.
  Rule row:  M_cb(theta) = E_model[psi_b | c] = m(b | c) - sum_j m(j | c) P0(b | j)  should not move from the base.
Why moments and not plain band shares m(b | c) = p0(b | c): inside a coarse cell the energy distribution varies with x, so ANY
correction that varies with x inside the cell changes m(b | c) although it is E-independent (toy check: the true x-only law
then sits at chi2 / bin 0.8 on ~10^4 rule bins and the solver refuses to move). With the base conditional taken per fine cell
and weighted by the model's own fine-cell content, a correction constant on fine cells gives M = 0 exactly on the pool's rows.
This is bornloop81's 'base x the model's own correction' target written as a fixed linear row: nothing is self-generated or
lags, so no stale pull (what made the first anchor-free Test 90 arm diverge).
Full-Born rows: the same moments on (|q|, omega, boson) cells, with the two directions the rule ALLOWS projected out of the
residual and of the response per coarse cell in the solver's sigma metric: a_t(c, b) = p0(b | c) (<E^-t>_cb - <E^-t>_c), t = 1, 2.
Paired residual: resid = M(theta0; S) - M(theta; S) on the rows S of the current subset (exactly 0 at the base weights).
Variance: delta method with row influence x_i = r_i (psi_i - M) / sum r - (psi_i - M0) / n, plus the slack
    sigma_slack(c, b) = tau * max(|ln E_b - <ln E>_c|, dlnE / 2) * p0(b | c).
Optional family 'nchold' (the user's 14 Nov decision "neutral current held at the base", carried to the solver; off unless
asked): ONE measurement = the neutral-current events below EMAX, bins = (|q|, omega, pion count) coarse cells, psi = indicator,
paired target = base, relative slack SC_R93_NCSLACK (0.03).
Stated approximations: Born-lite is exact for corrections constant on fine cells (0.05 x 0.025 GeV); full Born's allowed
directions are taken per coarse cell; the variance is first order; the projection uses the current sigma."""
import math

import torch

QE = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0, 6.0]       # Test 81's |q| edges (GeV) + overflow
WE = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.05, 1.2, 1.35, 1.5, 2.0, 2.5, 3.0]       # omega edges (GeV) + overflow
FEATS = ('E', 'q', 'w', 'npi', 'np', 'cur')                                           # per-row rule features (gen93)


def bands(emin, emax, dlne):
    nb = max(1, int(math.ceil(math.log(emax / emin) / dlne - 1e-9)))
    return [emin * math.exp(i * math.log(emax / emin) / nb) for i in range(nb + 1)]


def _bin(x, edges):
    """index in [0, len(edges) - 1]: the last index is the overflow (x >= last edge)."""
    e = torch.tensor(edges, dtype=x.dtype, device=x.device)
    return torch.bucketize(x.contiguous(), e[1:], right=True).clamp(0, len(edges) - 1)


class Family:
    def __init__(self, kind, f, cfg, dev, red):
        self.kind, self.dev = kind, dev
        E, q, w, npi, npr, cur = (f[k].to(dev) for k in FEATS)
        self.eb = cfg['bands']
        NB = len(self.eb) - 1
        lE = torch.log(E.double())
        ok = torch.isfinite(lE) & (E >= self.eb[0]) & (E < self.eb[-1])
        q, w = q.double(), w.double()
        iq, iw = _bin(q, QE), _bin(w, WE)
        nq, nw = len(QE), len(WE)
        dq, dw = cfg.get('dq', 0.05), cfg.get('dw', 0.025)
        nfq, nfw = int(round(QE[-1] / dq)) + 1, int(round(WE[-1] / dw)) + 1
        fq = (q / dq).floor().long().clamp(0, nfq - 1)
        fw = (w / dw).floor().long().clamp(0, nfw - 1)
        lab = npi.long().clamp(0, 2) * 2 + cur.long().clamp(0, 1)                    # discrete labels (pions, current)
        nlab = 6
        if cfg.get('np', False) and kind == 'bornlite':
            lab, nlab = lab * 3 + npr.long().clamp(0, 2), nlab * 3
        if kind == 'born':
            lab, nlab = cur.long().clamp(0, 1), 2
        if kind == 'nchold':
            lab, nlab = npi.long().clamp(0, 2), 3
            ok = ok & (cur.long() == 1)
        key = (iq * nw + iw) * nlab + lab
        nkey = nq * nw * nlab
        fkey = (fq * nfw + fw) * nlab + lab
        nfkey = nfq * nfw * nlab
        ib = torch.bucketize(lE.clamp_min(-50).contiguous(), torch.log(torch.tensor(self.eb, dtype=torch.float64, device=dev))[1:-1],
                             right=True).clamp(0, NB - 1)
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=dev)
        cnt = z(nkey).index_add_(0, key[ok], torch.ones(int(ok.sum()), dtype=torch.float64, device=dev)); red(cnt)
        act = cnt > 0 if kind == 'nchold' else cnt >= cfg['nmin']
        remap = torch.full((nkey,), -1, dtype=torch.long, device=dev)
        remap[act] = torch.arange(int(act.sum()), device=dev)
        cell = torch.where(ok, remap[key], torch.full_like(key, -1))
        self.NCELL = int(act.sum())
        if kind == 'nchold':                                  # one measurement, bins = coarse cells
            self.nmeas, self.NB = 1, self.NCELL
            self.m_i, self.b_i = torch.where(cell >= 0, torch.zeros_like(cell), cell), cell
        else:                                                 # measurements = coarse cells, bins = bands
            self.nmeas, self.NB = self.NCELL, NB
            self.m_i, self.b_i = cell, ib
        self.nfeat = self.nmeas * self.NB
        self.meas_loc = torch.arange(self.nfeat, device=dev) // self.NB
        self.idx = (cell >= 0).nonzero().squeeze(1)           # rows of this rank in the family
        self.mi, self.bi = self.m_i[self.idx], self.b_i[self.idx]
        n_f = z(self.nfeat).index_add_(0, self.mi * self.NB + self.bi, torch.ones(len(self.idx), dtype=torch.float64, device=dev))
        red(n_f)
        n_m = z(self.nmeas).index_add_(0, self.meas_loc, n_f)
        self.T = n_f / n_m[self.meas_loc].clamp_min(1e-300)  # base shares on the whole pool (act, slack, report)
        # base band conditional per fine cell -> per-row subtraction vector (Born-type families)
        self.sub, self.fj = None, None
        if kind != 'nchold':
            self.fj = fkey[self.idx]
            self.nfkey = nfkey
            self.sub = self.p0_rows(torch.ones(len(self.idx), dtype=torch.float64, device=dev), red)   # whole pool (record only)
            self.fine_cells = int(torch.unique(self.fj).numel())
        # slack
        sE = z(self.nmeas).index_add_(0, self.mi, lE[self.idx]); red(sE)
        if kind == 'nchold':
            self.slack = cfg['ncslack'] * self.T
        else:
            lEc = sE / n_m.clamp_min(1e-300)
            leb = torch.log(torch.tensor(self.eb, dtype=torch.float64, device=dev))
            lmid = ((leb[1:] + leb[:-1]) / 2).repeat(self.nmeas)
            dl = float(leb[1] - leb[0])
            self.slack = cfg['tau'] * torch.maximum((lmid - lEc[self.meas_loc]).abs(), torch.full_like(lmid, dl / 2)) * self.T
        # full Born: allowed directions per coarse cell [NC, NB, 2]
        self.dirs = None
        if kind == 'born':
            Ei = E.double()[self.idx]
            f_ = self.mi * self.NB + self.bi
            s1 = z(self.nfeat).index_add_(0, f_, 1.0 / Ei); s2 = z(self.nfeat).index_add_(0, f_, Ei.pow(-2))
            red(s1); red(s2)
            ebar = torch.stack((s1, s2), 1) / n_f.clamp_min(1e-300)[:, None]
            Tc = self.T.view(self.nmeas, self.NB)
            eb_ = ebar.view(self.nmeas, self.NB, 2)
            ec = (Tc[..., None] * eb_).sum(1, keepdim=True)
            self.dirs = Tc[..., None] * (eb_ - ec)
        self.rows_in = float(n_m.sum())

    def p0_rows(self, w, red):
        """Per family row: the base band conditional P0(b | fine cell) estimated from the rows with weight w > 0 (weighted by w: the
        base row weights of a stratified pool; for 0 / 1 weights the counts of the earlier runs; ranks
        reduced). Taken from the SAME rows as the moment it enters (22 Nov fix): with P0 from the whole pool, an x-only correction
        is exactly allowed only on the whole pool; on a rotating subset it showed a rule residual 18-50x the pool's (toy path
        check: chi2 614 vs 35 at the truth) and the solve was pushed off the allowed directions."""
        nfb = torch.zeros(self.nfkey * self.NB, dtype=torch.float64, device=self.dev).index_add_(0, self.fj * self.NB + self.bi, torch.where(w > 0, w.double(), torch.zeros_like(w.double())))
        red(nfb)
        nfb = nfb.view(self.nfkey, self.NB)
        return (nfb / nfb.sum(1, keepdim=True).clamp_min(1e-300))[self.fj].to(torch.float32)

    def psi(self, sub):
        """[n, NB] row values (one-hot band minus the fine-cell base conditional sub) for the family rows."""
        oh = torch.zeros(len(self.bi), self.NB, dtype=torch.float32, device=self.dev).scatter_(1, self.bi[:, None], 1.0)
        return oh - sub

    @torch.no_grad()
    def moments(self, r, red, sub=None):
        """r = row weights of this rank [N] (0 = not counted). Returns M [nfeat], den [nmeas], and the raw indicator shares."""
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=self.dev)
        rr = r[self.idx].double()
        f_ = self.mi * self.NB + self.bi
        ind = z(self.nfeat).index_add_(0, f_, rr)
        den = z(self.nmeas).index_add_(0, self.mi, rr)
        red(ind); red(den)
        Hind = ind / den[self.meas_loc].clamp_min(1e-300)
        if self.sub is None:
            return Hind, den, Hind
        sub = self.sub if sub is None else sub
        sm = torch.zeros(self.nmeas, self.NB, dtype=torch.float64, device=self.dev).index_add_(0, self.mi, rr[:, None] * sub.double())
        red(sm)
        return Hind - (sm / den[:, None].clamp_min(1e-300)).reshape(-1), den, Hind

    @torch.no_grad()
    def variance(self, r, valid, M, M0, den, n, red, sub=None, base=None):
        """Delta-method variance of M(r) - M(base) on the same rows (paired). base = the base row weights (None: 1, the earlier
        runs; a stratified pool passes w0, 22 Nov), n = their sum per measurement."""
        z = lambda n_: torch.zeros(n_, dtype=torch.float64, device=self.dev)
        v = valid[self.idx]
        rr = torch.where(v, r[self.idx].double(), torch.zeros_like(r[self.idx].double()))
        vv = v.double() if base is None else torch.where(v, base[self.idx].double(), torch.zeros_like(rr))
        S1, nn = den.clamp_min(1e-300), n.clamp_min(1e-300)
        if self.sub is None:                                   # indicator rows: closed form per bin
            f_ = self.mi * self.NB + self.bi
            q1 = z(self.nfeat).index_add_(0, f_, rr * vv); q2 = z(self.nfeat).index_add_(0, f_, rr.square())
            S2 = z(self.nmeas).index_add_(0, self.mi, rr.square())
            Srb = z(self.nmeas).index_add_(0, self.mi, rr * vv)
            qb2 = z(self.nfeat).index_add_(0, f_, vv.square()); Sb2 = z(self.nmeas).index_add_(0, self.mi, vv.square())
            red(q1); red(q2); red(S2); red(Srb); red(qb2); red(Sb2)
            m_ = self.meas_loc
            t1 = (q2 * (1 - 2 * M) + M.square() * S2[m_]) / S1[m_].square()
            t2 = (q1 * (1 - M - M0) + M * M0 * Srb[m_]) / (S1[m_] * nn[m_])
            t3 = (qb2 * (1 - 2 * M0) + M0.square() * Sb2[m_]) / nn[m_].square()
            return (t1 - 2 * t2 + t3).clamp_min(0)
        P = self.psi(self.sub if sub is None else sub).double()
        Mc, M0c = M.view(self.nmeas, self.NB)[self.mi], M0.view(self.nmeas, self.NB)[self.mi]
        X = rr[:, None] * (P - Mc) / S1[self.mi][:, None] - vv[:, None] * (P - M0c) / nn[self.mi][:, None]
        out = torch.zeros(self.nmeas, self.NB, dtype=torch.float64, device=self.dev).index_add_(0, self.mi, X.square())
        red(out)
        return out.reshape(-1)

    @torch.no_grad()
    def response(self, dl, rw, red, sub=None):
        """B [nfeat, k] = d M / d c for per-row log-density derivatives dl [k, N] under row weights rw [N]."""
        k = dl.shape[0]
        rr = rw[self.idx].double()
        d = dl[:, self.idx].double()                               # [k, n]
        den = torch.zeros(self.nmeas, dtype=torch.float64, device=self.dev).index_add_(0, self.mi, rr); red(den)
        sd = torch.zeros(self.nmeas, k, dtype=torch.float64, device=self.dev).index_add_(0, self.mi, (rr[None] * d).T); red(sd)
        if self.sub is None:
            f_ = self.mi * self.NB + self.bi
            A = torch.zeros(self.nfeat, k, dtype=torch.float64, device=self.dev).index_add_(0, f_, (rr[None] * d).T)
            Mp = torch.zeros(self.nfeat, dtype=torch.float64, device=self.dev).index_add_(0, f_, rr)
            red(A); red(Mp)
            Mp = Mp / den[self.meas_loc].clamp_min(1e-300)
            return (A - Mp[:, None] * sd[self.meas_loc]) / den[self.meas_loc][:, None].clamp_min(1e-300)
        P = self.psi(self.sub if sub is None else sub).double()   # [n, NB]
        Mp = torch.zeros(self.nmeas, self.NB, dtype=torch.float64, device=self.dev).index_add_(0, self.mi, rr[:, None] * P); red(Mp)
        Mp = Mp / den[:, None].clamp_min(1e-300)
        out = torch.zeros(self.nmeas, self.NB, k, dtype=torch.float64, device=self.dev)
        for j in range(k):
            Aj = torch.zeros(self.nmeas, self.NB, dtype=torch.float64, device=self.dev).index_add_(0, self.mi, (rr * d[j])[:, None] * P)
            red(Aj)
            out[..., j] = (Aj - Mp * sd[:, j][:, None]) / den[:, None].clamp_min(1e-300)
        return out.reshape(self.nfeat, k)

    @torch.no_grad()
    def row_weight(self, v, M, den, N, sub=None):
        """Per row i: sum_b v_f (psi_ib - M_f) / den_c  (the rule part of jt's per-row weight; v, M family-local)."""
        out = torch.zeros(N, dtype=torch.float64, device=self.dev)
        Vc = v.view(self.nmeas, self.NB)[self.mi]
        Mc = M.view(self.nmeas, self.NB)[self.mi]
        dc = den[self.mi].clamp_min(1e-300)
        if self.sub is None:
            val = (Vc.gather(1, self.bi[:, None])[:, 0] - (Vc * Mc).sum(1)) / dc
        else:
            val = ((self.psi(self.sub if sub is None else sub).double() - Mc) * Vc).sum(1) / dc
        out[self.idx] = val
        return out


class RuleSet:
    """All rule families of a solve. Feature / measurement ids are global: data features 0 .. FD - 1 and measurements
    0 .. NMD - 1 come first; each family's features and measurements follow. Rule features have NO column in the solver's h
    matrix: GN93 computes their moments, responses and gradient weights here."""

    def __init__(self, feats, kinds, cfg, FD, NMD, dev, red):
        self.fams, self.FD, self.NMD, self.dev, self.red = [], FD, NMD, dev, red
        meas, T, slack, foff, moff = [], [], [], FD, NMD
        for k in kinds:
            fa = Family(k, feats, cfg, dev, red)
            fa.foff, fa.moff = foff, moff
            meas.append(fa.meas_loc + moff); T.append(fa.T); slack.append(fa.slack)
            foff += fa.nfeat; moff += fa.nmeas
            self.fams.append(fa)
        self.meas = torch.cat(meas)
        self.T = torch.cat(T)
        self.slack_rule = torch.cat(slack)
        self.F, self.NM = foff, moff
        self.rmask = torch.zeros(self.F, dtype=torch.bool, device=dev); self.rmask[FD:] = True
        self.slack = torch.cat([torch.zeros(FD, dtype=torch.float64, device=dev), self.slack_rule])

    def record(self):
        return [dict(kind=f.kind, cells=f.nmeas if f.kind != 'nchold' else f.NB, bins=f.NB, features=f.nfeat, measurements=f.nmeas,
                     rows=f.rows_in, fine_cells=getattr(f, 'fine_cells', None), feature_offset=f.foff, meas_offset=f.moff) for f in self.fams]

    @torch.no_grad()
    def state(self, r, valid, red, base=None):
        """Full-length (F) tensors: Hind (raw indicator shares, positive: for the solver's active-bin mask), M and M0 (moments
        under r and under the base on the same valid rows), var (paired, no slack); den per measurement (NM, rule part)."""
        F = self.F
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=self.dev)
        Hind, M, M0, var, den = z(F), z(F), z(F), z(F), z(self.NM)
        rv = torch.where(valid, r, torch.zeros_like(r))
        one = valid.double() if base is None else torch.where(valid, base.double(), torch.zeros_like(r.double()))   # base row weights
        subs = []
        for fa in self.fams:
            s0, s1 = fa.foff, fa.foff + fa.nfeat
            sub = fa.p0_rows(one[fa.idx], red) if fa.sub is not None else None
            subs.append(sub)
            Mf, df, Hf = fa.moments(rv, red, sub)
            M0f, nf, _ = fa.moments(one, red, sub)
            Hind[s0:s1], M[s0:s1], M0[s0:s1] = Hf, Mf, M0f
            den[fa.moff:fa.moff + fa.nmeas] = df
            var[s0:s1] = fa.variance(rv, valid, Mf, M0f, df, nf, red, sub, base=None if base is None else one)
        return dict(Hind=Hind, M=M, M0=M0, var=var, den=den, subs=subs)

    @torch.no_grad()
    def response(self, dl, rw, red, sub=None):
        B = torch.zeros(self.F, dl.shape[0], dtype=torch.float64, device=self.dev)
        for fa in self.fams:
            B[fa.foff:fa.foff + fa.nfeat] = fa.response(dl, rw, red)
        return B

    @torch.no_grad()
    def row_weight(self, v, S, N):
        out = torch.zeros(N, dtype=torch.float64, device=self.dev)
        for i, fa in enumerate(self.fams):
            s0, s1 = fa.foff, fa.foff + fa.nfeat
            out += fa.row_weight(v[s0:s1], S['M'][s0:s1], S['den'][fa.moff:fa.moff + fa.nmeas], N, S['subs'][i] if 'subs' in S else None)
        return out

    def _project(self, y, sig, act):
        """y [F] or [F, k]: per full-Born cell, remove the allowed directions in the sigma-weighted metric (active bins only)."""
        y = y.clone()
        for fa in self.fams:
            if fa.kind != 'born' or fa.nmeas == 0:
                continue
            s0, s1 = fa.foff, fa.foff + fa.nfeat
            vec = y.dim() == 1
            Y = (y[s0:s1, None] if vec else y[s0:s1]).reshape(fa.nmeas, fa.NB, -1)
            w = (act[s0:s1].double() / sig[s0:s1].clamp_min(1e-300)).view(fa.nmeas, fa.NB, 1)
            A = fa.dirs * w
            G = A.transpose(1, 2) @ A
            # pseudo-inverse: a cell whose allowed directions vanish (one populated band, tiny pools) has G = 0 and nothing to remove
            coef = torch.linalg.pinv(G, hermitian=True) @ (A.transpose(1, 2) @ (Y * w))
            Yp = Y * w - A @ coef
            out = torch.where(w > 0, Yp / w.clamp_min(1e-300), torch.zeros_like(Yp))
            y[s0:s1] = out.reshape(-1) if vec else out.reshape(fa.nfeat, -1)
        return y

    def has_born(self):
        return any(f.kind == 'born' and f.nmeas > 0 for f in self.fams)

    @torch.no_grad()
    def report(self, S, sig=None):
        """Per family: mean over its measurements of sum_bins |paired residual| (share units) and chi2 per active bin."""
        out = {}
        for fa in self.fams:
            s0, s1 = fa.foff, fa.foff + fa.nfeat
            res = S['resid_rule'][s0:s1] if 'resid_rule' in S else (S['M0'][s0:s1] - S['M'][s0:s1])
            l1 = torch.zeros(fa.nmeas, dtype=torch.float64, device=res.device).index_add_(0, fa.meas_loc, res.abs())
            rec = dict(l1=float(l1.mean()) if fa.nmeas else 0.0)
            if sig is not None:
                act = (fa.T > 0) & (S['H'][s0:s1] > 0)
                rec['chi2_per_bin'] = float(((res / sig[s0:s1]).square()[act]).sum()) / max(int(act.sum()), 1)
                rec['nact'] = int(act.sum())
            out[fa.kind] = rec
        return out
