"""Test 90: score-feature tilt (user's go 18 Nov 2026). Trainer switches: SC_GN_MODE=sf (the fit) and SC_SF90=<file> (the fine-tune).

Why. The Test 77 loop builds an event law by tilting the bank with one multiplier per histogram bin, exp(sum_m lam[h_m(x)]), and
distils it by weighted likelihood: stable and fast, but a bin multiplier moves only the events inside that bin (no transfer to
what is not measured). The anchor-free solver (gn90) moves the generator's weights instead, which carries a correction to
everything that shares those weights, but each step needs a re-linearisation of the network and nothing anchors the law.
Here the two are joined: to first order a move of the weights along a direction D multiplies the density of every event by
exp(psi(x)), psi(x) = D . grad_theta log p(x) (the "score feature" of the event along D). So the weight directions of the
solver are used as FEATURES OF A TILT:

    q(x)  =  p0(x) exp( s(x) + sum_m lam[h_m(x)] ) / Z ,      s(x) = sum_j c_j psi_j(x) = D_c . grad log p0(x),  D_c = sum_j c_j D_j

and the law is distilled by the ordinary loop. s(x) is defined for every event (measured or not), is a shift for a bell-shaped
peak (exp of the slope of the log-density), and costs one number per direction.

Part 1 (inside the Gauss-Newton host, SC_GN_MODE=sf; class Tilt, stage_a): at the base weights the k directions D_j = M^-1 grad
(share misfit of block j) and their per-row features on the fixed sample come from gn90 unchanged. c is then fitted on that
sample by exact exponential reweighting (no network evaluation):

    min_c  1/2 sum_f ((T_f - H_f(c)) / sig_f)^2 + nu KL(p0 || q_c),     H_f(c) = shares under weights exp(clamp(c . x_i, +-clip))

for the nu at which KL(p0 || q_c) (the "moved" of the solver: minus the mean log ratio on base events) equals each budget of
SC_SF_KL. With one direction per measurement (SC_GN_BASIS=meas) a leave-one-measurement-out table is computed on the same
sample: drop measurement m and its direction, fit the rest, predict m. The same table for the bin tilt (the loop's controller
iterated on the sample) is the reference: it is the transfer a min-KL bin tilt gets from event overlap alone.
Output: results/sf90_<TAG>.pt (c and the flat direction D_c for every budget, the path, the tables, the chosen budget).

Part 2 (class WSF, SC_SF90=<that file> | zero; SC_SF_PICK=auto | budget): the Test 77 loop with per-row weight

    w(x) = exp( clamp( s(x) - sbar + sum_m lam[h_m(x)], +-clip ) ) / norm .

s(x) for the rows of a batch = [log p(x; theta0 + eps D_c) - log p(x; theta0 - eps D_c)] / (2 eps): two forward passes without
gradient, with the readout's own function (eval mode, plain FP32), eps sized so that rows move by about SC_SF_PROBE nats rms.
The same difference on the readout rows gives sbar, the norm, and the start of lam: with SC_SF_PRESOLVE=1 the loop's
controller is iterated on the readout sample until the tilted sample matches the targets inside the deadband (the bins carry
only what the score tilt leaves). After that lam is driven by the unchanged Test 77 controller (SC_W77_START, _EVERY, ...).
SC_SF90=zero: no score part (s = 0), same code path: the bin-only control arm.

Stated approximations: (1) s is the FIRST-ORDER effect of the weight move, extrapolated exponentially (the fit is exact for
the tilt family, not for the network moved by D_c); (2) the features are per (x, z) for the fixed parse of each row, as the
readout; (3) directions and c come from the same 262k rows (the evaluation on fresh draws measures the overfit); (4) as in
Test 77 the tilt is applied to bank rows, which follow GENIE's law, with the norm taken on the model's own rows."""
import json
import os
import time

import torch
import torch.distributed as dist

import w77
import w90

TINY = 1e-300


class Tilt:
    """Exponential tilt of one fixed sample in k per-row features, fitted to bin shares (all sums reduced over ranks by red)."""

    def __init__(self, X, h, meas, T, sig, act, act_all, valid, clip, red=None, bc=None):
        self.dev = X.device
        self.red = red or (lambda x: x)
        self.bc = bc or (lambda x: x)
        self.h, self.meas, self.T, self.sig, self.clip = h, meas, T, sig, float(clip)
        self.actf, self.actall = act.double(), act_all.double()
        self.NM, self.F, self.k = h.shape[1], T.numel(), X.shape[1]
        self.valid = valid
        self.v = valid.double()
        st = torch.cat((self.v.sum()[None], (X * self.v[:, None]).sum(0), (X.square() * self.v[:, None]).sum(0)))
        self.red(st)
        self.N = float(st[0])
        self.mu = st[1:1 + self.k] / self.N
        self.sd = (st[1 + self.k:] / self.N - self.mu.square()).clamp_min(0).sqrt().clamp_min(TINY)
        self.X = torch.where(valid[:, None], (X - self.mu) / self.sd, torch.zeros_like(X))       # standardised features
        self.okh = h >= 0
        self.n_eval = 0

    def z(self, *n):
        return torch.zeros(*n, dtype=torch.float64, device=self.dev)

    def eval(self, c, grad=True):
        self.n_eval += 1
        raw = self.X @ c
        ell = raw.clamp(-self.clip, self.clip)
        w = torch.exp(ell) * self.v
        num = self.z(self.F).index_add_(0, self.h[self.okh], w[:, None].expand_as(self.h)[self.okh])
        st = torch.stack((w.sum(), w.square().sum(), (ell * self.v).sum(), (w * ell).sum(), (self.v * (raw.abs() >= self.clip)).sum(),
                          (raw * self.v).sum(), (raw.square() * self.v).sum()))
        self.red(num); self.red(st)
        den = self.z(self.NM).index_add_(0, self.meas, num)
        dm = den[self.meas].clamp_min(TINY)
        H = num / dm
        y = (self.T - H) * self.actf
        logz = float(torch.log(st[0] / self.N))
        out = dict(H=H, y=y, chi2=float(((y / self.sig) ** 2).sum()), klf=logz - float(st[2]) / self.N, klr=float(st[3] / st[0]) - logz,
                   ess=float(st[0] ** 2 / st[1].clamp_min(TINY)) / self.N, clip=float(st[4]) / self.N,
                   sd_s=float((st[6] / self.N - (st[5] / self.N) ** 2).clamp_min(0).sqrt()),
                   l1m=self.z(self.NM).index_add_(0, self.meas, (H - self.T).abs()),
                   chi2m=self.z(self.NM).index_add_(0, self.meas, ((self.T - H) / self.sig) ** 2 * self.actall))
        out['l1'] = float(out['l1m'].mean())
        if grad:
            live = self.v * (raw.abs() < self.clip)             # rows at the clip do not respond
            xw = self.X * (w * live)[:, None]
            numx = self.z(self.F, self.k)
            for m in range(self.NM):
                o = self.okh[:, m]
                numx.index_add_(0, self.h[o, m], xw[o])
            g = torch.cat((xw.sum(0), (self.X * live[:, None]).sum(0)))
            sxx = xw.T @ self.X
            self.red(numx); self.red(g); self.red(sxx)
            denx = self.z(self.NM, self.k).index_add_(0, self.meas, numx)
            out['B'] = (numx - H[:, None] * denx[self.meas]) / dm[:, None]          # d shares / d c
            muq = g[:self.k] / st[0]
            out['gk'] = muq - g[self.k:] / self.N                                   # grad of KL(p0 || q)
            out['Fq'] = sxx / st[0] - torch.outer(muq, muq)                         # its curvature: Cov_q(x)
        return out

    def solve(self, nu, c0, iters=40, tol=1e-8):
        """Damped Gauss-Newton on Phi = 1/2 chi2 + nu KL(p0 || q) from c0 (a step is taken only if Phi falls)."""
        c = c0.clone()
        e = self.eval(c)
        phi = 0.5 * e['chi2'] + nu * e['klf']
        tau = 1e-3
        eye = torch.eye(self.k, dtype=torch.float64, device=self.dev)
        for _ in range(iters):
            Bw = e['B'] * (self.actf / self.sig)[:, None]
            Hs = Bw.T @ Bw + nu * e['Fq']
            g = -(Bw.T @ (e['y'] / self.sig)) + nu * e['gk']
            dg = Hs.diagonal().clamp_min(TINY)
            taken = False
            for _t in range(14):
                d = torch.linalg.solve(Hs + torch.diag(tau * dg) + 1e-12 * float(dg.mean()) * eye, -g)
                self.bc(d)                                    # every rank continues with rank 0's step (no last-bit branch split)
                e2 = self.eval(c + d)
                phi2 = 0.5 * e2['chi2'] + nu * e2['klf']
                if phi2 == phi2 and phi2 < phi:
                    taken = True
                    break
                tau *= 4
            if not taken:
                break
            rel = (phi - phi2) / max(abs(phi), TINY)
            c, e, phi, tau = c + d, e2, phi2, max(tau / 4, 1e-8)
            if rel < tol:
                break
        e['phi'], e['nu'] = phi, nu
        return c, e

    def fit(self, targets, miness=0.3, shrink=0.5, max_stages=70, bisect=12):
        """Solutions along nu decreasing (warm starts) until the largest KL target, the ESS floor or the unconstrained optimum,
        then one bisection in log nu per target. Returns (stages, picks): lists / dict of (nu, c, eval) in standardised units."""
        targets = sorted(targets)
        c = self.z(self.k)
        e0 = self.eval(c)
        Bw = e0['B'] * (self.actf / self.sig)[:, None]
        nu = float((Bw.T @ Bw).diagonal().sum() / e0['Fq'].diagonal().sum().clamp_min(TINY))
        for _ in range(40):                                   # start where the tilt is still far below the smallest target
            c1, e1 = self.solve(nu, c)
            if e1['klf'] <= 0.25 * targets[0]:
                break
            nu *= 4
        stages = [(nu, c1, e1)]
        while len(stages) < max_stages:
            nu_ = stages[-1][0] * shrink
            c2, e2 = self.solve(nu_, stages[-1][1])
            if e2['ess'] < miness:                             # the sample no longer supports the tilt: the path ends before it
                break
            flat = abs(e2['chi2'] - stages[-1][2]['chi2']) <= 1e-6 * max(e2['chi2'], TINY) and abs(e2['klf'] - stages[-1][2]['klf']) <= 1e-6 * max(e2['klf'], TINY)
            stages.append((nu_, c2, e2))
            if e2['klf'] >= targets[-1] or flat:
                break
        picks = {}
        for t in targets:
            below = [i for i, s_ in enumerate(stages) if s_[2]['klf'] <= t]
            a = max(below) if below else 0
            best = stages[a]
            reached = a + 1 < len(stages)                      # False: the path ended below this budget (optimum or ESS floor)
            if reached:
                nu_a, nu_b = stages[a][0], stages[a + 1][0]
                for _ in range(bisect):
                    mid = (nu_a * nu_b) ** 0.5
                    cm, em = self.solve(mid, best[1])
                    if em['klf'] <= t and em['ess'] >= miness:
                        nu_a, best = mid, (mid, cm, em)
                    else:
                        nu_b = mid
            best[2]['reached'] = bool(reached)
            picks[t] = best
        return stages, picks


@torch.no_grad()
def presolve(s, h, meas, T, valid, lam, act, *, clip, gamma, dmax, dbk, iters=400, tol=1e-3, red=None):
    """The Test 77 controller iterated on a fixed sample with row log-weights s + sum_m lam[h_m] (the model is assumed to follow
    the tilt exactly): lam += gamma clamp(deadbanded(log T - log H), +-dmax) on the bins of `act`, until nothing moves.
    A multiplier is kept inside +-clip: the total log-weight is clipped there, so beyond it a multiplier has no effect, and a
    bin whose target lies outside the reach of the clip would otherwise run away (rehearsal of 18 Nov: one 17-row bin whose
    target share is 37 times below the model's). iters=0 only evaluates. Returns (lam, record)."""
    red = red or (lambda x: x)
    dev = s.device
    F, NM = T.numel(), h.shape[1]
    okh = h >= 0
    hc = h.clamp_min(0)
    z = lambda *n: torch.zeros(*n, dtype=torch.float64, device=dev)
    v = valid.double()
    lam = lam.clone()
    for it in range(iters + 1):
        lw = (s + torch.where(okh, lam[hc], z(1)).sum(1)).clamp(-clip, clip)
        w = torch.exp(lw) * v
        ww = w[:, None].expand_as(h)
        num = z(F).index_add_(0, h[okh], ww[okh])
        num2 = z(F).index_add_(0, h[okh], ww[okh].square())
        st = torch.stack((w.sum(), w.square().sum(), v.sum(), (lw * v).sum(), (w * lw).sum(), (v * (lw.abs() >= clip)).sum()))
        red(num); red(num2); red(st)
        den = z(NM).index_add_(0, meas, num)
        den2 = z(NM).index_add_(0, meas, num2)
        dm = den[meas].clamp_min(TINY)
        H = num / dm
        var = ((num2 * (1 - 2 * H) + H.square() * den2[meas]) / dm.square()).clamp_min(0)
        sig = torch.where(H > 0, var.sqrt() / H.clamp_min(TINY), torch.full_like(H, float('inf')))
        res = T.clamp_min(TINY).log() - H.clamp_min(TINY).log()
        res_db = res.sign() * (res.abs() - dbk * sig).clamp_min(0) if dbk > 0 else res
        delta = torch.where(act & (T > 0) & (H > 0), res_db.clamp(-dmax, dmax), torch.zeros_like(res))
        n = float(st[2])
        logz = float(torch.log(st[0] / n))
        l1m = z(NM).index_add_(0, meas, (H - T).abs())
        new = (lam + gamma * delta).clamp(-clip, clip)
        step = float((new - lam).abs().max())
        rec = dict(iters=it, H=H, l1m=l1m, l1=float(l1m.mean()), max_delta=float(delta.abs().max()), max_step=step, norm=float(st[0]) / n,
                   ess=float(st[0] ** 2 / st[1].clamp_min(TINY)) / n, klf=logz - float(st[3]) / n, klr=float(st[4] / st[0]) - logz,
                   clip=float(st[5]) / n, lam_abs_mean=float(lam.abs().mean()))
        if it == iters or step < gamma * tol:
            break
        lam = new
    return lam, rec


def _stage_rec(nu, e):
    return dict(nu=nu, klf=e['klf'], klr=e['klr'], chi2=e['chi2'], l1=e['l1'], ess=e['ess'], clip=e['clip'], sd_s=e['sd_s'])


@torch.no_grad()
def stage_a(g, MG, S, sig, act, noise, pinfo):
    """Called by gn90.GN.run (SC_GN_MODE=sf) at the base weights, after the directions MG [k, P] and their measured per-row
    features (g._dl [k, rows of this rank], g._okall) exist. Collective over ranks; rank 0 writes results/sf90_<TAG>.pt."""
    W = g.W
    E = lambda k_, d_: os.environ.get(k_, d_)
    t0 = time.time()
    targets = sorted(float(x) for x in E('SC_SF_KL', '0.0125,0.025,0.05,0.1').split(','))
    pickset = sorted(float(x) for x in E('SC_SF_PICKSET', '0.025,0.05').split(','))
    miness = float(E('SC_SF_MINESS', '0.3'))
    X = g._dl.T.contiguous()
    valid = g._okall
    k = X.shape[1]
    bc = (lambda x: dist.broadcast(x, 0)) if g.ddp else None
    mk = lambda cols, a: Tilt(X if cols is None else X[:, cols], W.h, W.meas, W.T, sig, a, act, valid, W.clip, red=g.red, bc=bc)
    full = mk(None, act)
    e0 = full.eval(full.z(k), grad=False)
    stages, picks = full.fit(targets, miness=miness)
    g.log('sf_path', k=k, rows=full.N, base=_stage_rec(0.0, e0), path=[_stage_rec(n_, e_) for n_, _, e_ in stages], evals=full.n_eval,
          seconds=time.time() - t0)
    fits = {}
    for t in targets:
        nu, cs, e = picks[t]
        craw = cs / full.sd                                    # log tilt = sum_j craw_j (x_j - mu_j), x_j = D_j . grad log p
        D = torch.zeros(MG.shape[1], dtype=MG.dtype, device=MG.device)
        for j in range(k):
            D.add_(MG[j], alpha=float(craw[j]))
        fits[repr(t)] = dict(_stage_rec(nu, e), target=t, reached=e['reached'], c=craw.cpu(), c_std=cs.cpu(), D=D.cpu(),
                             l1m=e['l1m'].cpu(), H=e['H'].cpu(), d_rms=float(D.double().square().mean().sqrt()), d_max=float(D.abs().max()))
        g.log('sf_fit', **{k_: v_ for k_, v_ in fits[repr(t)].items() if not torch.is_tensor(v_)},
              c_std_abs_max=float(cs.abs().max()), c_std_norm=float(cs.norm()))
        del D
    # leave one measurement out, on the same sample (needs one direction per measurement)
    loo = None
    blocks = getattr(g, '_blocks', None)
    ft = [t for t in targets if t in pickset] or [targets[-1]]      # budgets of the leave-one-out table = the candidates
    if blocks is not None and all(len(b) == 1 for b in blocks) and k > 2 and E('SC_SF_LOO', '1') == '1':
        tl = time.time()
        col_of = {b[0]: j for j, b in enumerate(blocks)}
        nan = float('nan')
        tab = torch.full((len(ft), W.NM), nan, dtype=torch.float64)
        kls = torch.full((len(ft), W.NM), nan, dtype=torch.float64)
        bins = torch.full((W.NM,), nan, dtype=torch.float64)
        zs = torch.zeros(X.shape[0], dtype=torch.float64, device=X.device)
        for m in range(W.NM):
            a_m = act & (W.meas != m)
            cols = torch.tensor([j for j in range(k) if j != col_of.get(m, -1)], dtype=torch.long, device=X.device)
            _, pk = mk(cols, a_m).fit(ft, miness=miness, bisect=8)
            for i_, t in enumerate(ft):
                tab[i_, m] = float(pk[t][2]['l1m'][m]); kls[i_, m] = pk[t][2]['klf']
            _, rb = presolve(zs, W.h, W.meas, W.T, valid, torch.zeros_like(W.lam), a_m, clip=W.clip, gamma=W.gamma, dmax=W.dmax,
                             dbk=W.dbk, red=g.red)
            bins[m] = float(rb['l1m'][m])
        base = e0['l1m'].cpu()
        loo = dict(targets=ft, score=tab, score_kl=kls, bins=bins, base=base,
                   insample=torch.stack([picks[t][2]['l1m'].cpu() for t in ft]))
        g.log('sf_loo', targets=ft, base_mean=float(base.mean()), bins_mean=float(bins.mean()),
              score_mean=[float(x) for x in tab.mean(1)], insample_mean=[float(x) for x in loo['insample'].mean(1)],
              score_better_than_base=[int((tab[i_] < base).sum()) for i_ in range(len(ft))],
              score_better_than_bins=[int((tab[i_] < bins).sum()) for i_ in range(len(ft))],
              bins_better_than_base=int((bins < base).sum()), n_meas=W.NM, seconds=time.time() - tl)
    cand = ft
    if loo is not None:
        pick = min(cand, key=lambda t: float(loo['score'][ft.index(t)].mean()))
    else:
        pick = max(cand)
    g.log('sf_pick', pick=pick, candidates=cand, rule='smallest leave-one-out error' if loo is not None else 'largest candidate (no table)')
    if g.rank == 0 and g.out_dir is not None:
        out = dict(cfg=g.cfg, P=int(MG.shape[1]), numels=[p.numel() for p in g.ps], targets=targets, fits=fits, pick=repr(pick),
                   path=[_stage_rec(n_, e_) for n_, _, e_ in stages], base=_stage_rec(0.0, e0), loo=loo, blocks=blocks,
                   noise=[float(x) for x in noise], pinfo=pinfo, sd=full.sd.cpu(), mu=full.mu.cpu(), T=W.T.cpu(), H0=e0['H'].cpu(),
                   meas=W.meas.cpu(), rows=full.N)
        pth = os.path.join(g.out_dir, 'results', f'sf90_{g.tag}.pt')
        torch.save(out, pth + '.tmp'); os.replace(pth + '.tmp', pth)
    return fits, loo, pick


class WSF(w90.W90):
    """The Test 77 loop with the score tilt in the row weights (see the module text, Part 2)."""

    def __init__(self, E, **kw):
        super().__init__(E, **kw)             # the w77 loop object + base-weight copies; lam starts at 0 (SC_W90_LAM0=1 keeps the file's)
        self._init_sf(E, out_dir=kw.get('out_dir'), tag=kw.get('tag'))

    def _init_sf(self, E, out_dir=None, tag=None):
        self.sf_src = E('SC_SF90', '')
        self.zero = self.sf_src == 'zero'
        self.pick = E('SC_SF_PICK', 'auto')
        self.probe = float(E('SC_SF_PROBE', '0.03'))
        self.do_presolve = E('SC_SF_PRESOLVE', '1') == '1'
        self.track = True                      # switches on the trainer's per-batch hooks (pre_batch; weights with knll)
        self.ps = [p for name in ('k', 'c') for p in self.groups90.get(name, []) if p.requires_grad]
        self.s_rd, self.s_ok, self._sb, self._sb_bad = None, None, None, 0
        self.s_mean, self.eps, self.nb, self.tfeat = 0.0, 0.0, 0, 0.0
        self.pp, self.pm = {}, {}
        self.hold, self._last_lp = None, None
        if E('SC_HOLD90', ''):                 # holdout histograms on the readout rows: a monitor, never fitted (hold90.py)
            import hold90
            self.hold = hold90.from_env(self, E, self._reduce)
        self.jf = open(os.path.join(out_dir, 'results', f'sf90_{tag}.jsonl'), 'a') if (out_dir is not None and self.rank == 0) else None
        self.rec.update(sf=dict(source=self.sf_src, pick=self.pick, probe=self.probe, presolve=self.do_presolve))

    def jlog(self, kind, **kw):
        rec = dict(kind=kind, **kw)
        if self.jf is not None:
            self.jf.write(json.dumps(rec) + '\n'); self.jf.flush()
        self.say('SF90', json.dumps(rec))

    def _logp(self):
        lp = super()._logp()
        self._last_lp = lp                     # the readout's densities, kept for the holdout monitor
        return lp

    # ------------------------------------------------------------------------------------------------ probes
    def _set(self, store):
        for p in self.ps:
            self._live[id(p)] = p.data
            p.data = store[id(p)]

    def _restore(self):
        for p in self.ps:
            p.data = self._live.pop(id(p))

    @torch.no_grad()
    def _make_probe(self, D, eps):
        o = 0
        for p in self.ps:
            n = p.numel()
            d = D[o:o + n].view_as(p).to(p.dtype)
            o += n
            b = self.p0[id(p)]
            self.pp[id(p)] = b + eps * d
            self.pm[id(p)] = b - eps * d
        assert o == D.numel(), (o, D.numel())
        self.eps = eps

    @torch.no_grad()
    def _features_rd(self):
        self._set(self.pp)
        try:
            lp = self._logp()
        finally:
            self._restore()
        self._set(self.pm)
        try:
            lm = self._logp()
        finally:
            self._restore()
        ok = torch.isfinite(lp) & torch.isfinite(lm)
        return torch.where(ok, (lp - lm) / (2 * self.eps), torch.zeros_like(lp)), ok

    @torch.no_grad()
    def _init_features(self):
        t0 = time.time()
        n = self.n_rows
        valid0 = torch.isfinite(self.lp0)
        info = dict(source=self.sf_src, readout_rows=n)
        if self.zero:
            self.s_rd, self.s_ok = torch.zeros(n, dtype=torch.float64, device=self.dev), valid0
        else:
            d = torch.load(self.sf_src, map_location='cpu', weights_only=False)
            key = d['pick'] if self.pick == 'auto' else min(d['fits'], key=lambda k_: abs(float(k_) - float(self.pick)))
            fit = d['fits'][key]
            assert d['numels'] == [p.numel() for p in self.ps], 'the parameter layout differs from the fit (SC_SF90)'
            D = fit['D'].to(self.dev)
            eps = self.probe / max(fit['sd_s'], 1e-12)
            for trial in range(3):
                self._make_probe(D, eps)
                s, ok = self._features_rd()
                ok = ok & valid0
                st = torch.stack((ok.double().sum(), (s * ok).sum(), (s.square() * ok).sum()))
                self._reduce(st)
                mean = float(st[1] / st[0].clamp_min(1))
                sd = float((st[2] / st[0].clamp_min(1) - mean ** 2).clamp_min(0).sqrt())
                if 0.5 * self.probe <= sd * eps <= 2 * self.probe or trial == 2:
                    break
                eps = self.probe / max(sd, 1e-12)
            self.s_mean = mean
            self.s_rd, self.s_ok = torch.where(ok, s - mean, torch.zeros_like(s)), ok
            info.update(pick=key, eps=eps, trials=trial + 1, sd_s=sd, sd_s_fit=fit['sd_s'], kl_fit=fit['klf'], l1_fit=fit['l1'],
                        ess_fit=fit['ess'], d_rms=fit['d_rms'], rows_valid=float(st[0]))
            del D, d
        act = torch.ones_like(self.T, dtype=torch.bool)
        kw = dict(clip=self.clip, gamma=self.gamma, dmax=self.dmax, dbk=self.dbk, red=self._reduce)
        lam_start = self.lam.clone()
        _, r0 = presolve(self.s_rd, self.h, self.meas, self.T, self.s_ok, torch.zeros_like(self.lam), act, iters=0, **kw)
        info.update(score_only={k_: v_ for k_, v_ in r0.items() if not torch.is_tensor(v_)})
        if self.do_presolve:
            self.lam, r1 = presolve(self.s_rd, self.h, self.meas, self.T, self.s_ok, lam_start, act, **kw)
        else:
            _, r1 = presolve(self.s_rd, self.h, self.meas, self.T, self.s_ok, lam_start, act, iters=0, **kw)
        self.norm = r1['norm']
        info.update(start={k_: v_ for k_, v_ in r1.items() if not torch.is_tensor(v_)}, presolve=self.do_presolve, seconds=time.time() - t0)
        self.jlog('init', **info)

    # ------------------------------------------------------------------------------------------------ per batch
    @torch.no_grad()
    def pre_batch(self, nll, enc, geo, bt, aux):
        """s(x) for the rows of this chunk (called right before the training forward of the same rows)."""
        if self.zero:
            self._sb = None
            return
        t0 = time.time()
        mdl, tmdl = self.mdl, self.tmdl
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        mdl.eval(); tmdl.eval()
        eps_, mdl.__dict__['_val59'] = getattr(mdl, 'cmp_eps', 0.0), True
        if hasattr(mdl, 'cmp_eps'):
            mdl.cmp_eps = 0.0
        h70 = mdl.__dict__.get('_h70', None)
        if h70 is not None:
            mdl.__dict__['_h70'] = []
        lps = []
        try:
            for store in (self.pp, self.pm):
                self._set(store)
                try:
                    a, _ = type(mdl).nll(mdl, enc, geo)
                    c, _ = tmdl.nll_rows(bt)
                finally:
                    self._restore()
                lps.append((-(a.double() + c.double()), geo['row_ok'] & torch.isfinite(a) & torch.isfinite(c)))
        finally:
            mdl.train(); tmdl.train()
            mdl.__dict__['_val59'] = False
            if hasattr(mdl, 'cmp_eps'):
                mdl.cmp_eps = eps_
            if h70 is not None:
                mdl.__dict__['_h70'] = h70
            torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
        ok = lps[0][1] & lps[1][1]
        self._sb = torch.where(ok, (lps[0][0] - lps[1][0]) / (2 * self.eps) - self.s_mean, torch.zeros_like(lps[0][0]))
        self._sb_bad = int((~ok).sum())
        self.tfeat += time.time() - t0

    def weights(self, bt, knll=None, row_ok=None):
        assert 'h77' in bt, 'SC_SF90 needs the row field h77 in the training tables'
        assert self.s_rd is not None, 'SC_SF90: the readout at step 0 must come before the first batch'
        h = bt['h77'].long()
        ok = h >= 0
        v = torch.where(ok, self.lam[h.clamp_min(0)], torch.zeros((), dtype=torch.float64, device=h.device)).sum(1)
        sb = self._sb
        if sb is not None:
            assert sb.shape[0] == h.shape[0], (sb.shape, h.shape)
            v = v + sb
        w = torch.exp(v.clamp(-self.clip, self.clip)) / self.norm
        self.nb += 1
        if self.jf is not None and (self.nb <= 4 or self.nb % 50 == 0):
            rec = dict(chunk=self.nb, rows=int(h.shape[0]), w_mean=float(w.mean()), w_max=float(w.max()), frac_clip=float((v.abs() >= self.clip).double().mean()),
                       feat_seconds_mean=self.tfeat / self.nb)
            if sb is not None:
                rec.update(s_mean=float(sb.mean()), s_sd=float(sb.std()), s_abs_max=float(sb.abs().max()), s_bad=self._sb_bad)
            self.jf.write(json.dumps(dict(kind='batch', **rec)) + '\n'); self.jf.flush()
        self._sb = None
        return w

    # ------------------------------------------------------------------------------------------------ readout + controller
    def update(self, step):
        if self.lp0 is None:
            self.lp0 = self._logp()               # the live weights before any update = theta0
            self._init_features()
        rec = w77.W77.update(self, step)          # readout, deadband, integral controller on lam: unchanged Test 77 code
        ok = self.h >= 0
        lw = (self.s_rd + torch.where(ok, self.lam[self.h.clamp_min(0)], torch.zeros((), dtype=torch.float64, device=self.dev)).sum(1))
        lw = lw.clamp(-self.clip, self.clip)
        sn = torch.stack(((torch.exp(lw) * self.s_ok).sum(), self.s_ok.double().sum(), (self.s_ok & (lw.abs() >= self.clip)).double().sum()))
        self._reduce(sn)
        self.norm = float(sn[0] / sn[1].clamp_min(1))    # mean weight on the model's own rows, score part included
        hrec = {}
        if self.hold is not None and self._last_lp is not None:
            okr = torch.isfinite(self._last_lp) & torch.isfinite(self.lp0)
            r_ = torch.where(okr, torch.exp((self._last_lp - self.lp0).clamp(-self.lrclip, self.lrclip)), torch.zeros_like(self.lp0))
            hm_ = self.hold.l1(r_)
            hrec = dict(hold=sum(hm_) / len(hm_), hold_m=[round(x, 5) for x in hm_])
        self.jlog('readout', step=step, norm=self.norm, frac_clip=float(sn[2] / sn[1].clamp_min(1)), chunks=self.nb, feat_seconds_total=self.tfeat,
                  readout_l1_mean=rec['readout_l1_mean'],
                  mean_log_ratio=rec['mean_log_ratio'], ess_frac=rec['ess_frac'], lam_abs_mean=rec['lam_abs_mean'], updated=rec['updated'],
                  displacement=self.displacement(), **hrec)
        return rec
