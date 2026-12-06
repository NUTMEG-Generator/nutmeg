"""UQ front E, M2 (24 Nov 2026), P7: the label metric of RUNCARD_M2 (b), "training-time mechanism 1" (MDS penalty). New file.

    L_mds = lambda_m x mean over label pairs (i, j) of (|z_i - z_j|^2 / s0 - D_ij)^2

z_i = the z' map's LABEL point of label i (ZMap.label_z of a representative registry entry; the mono and DUNE ND entries of a
generator share one label, so pairs are over DISTINCT labels); D_ij = a DETACHED running estimate of the symmetrised
per-event swap excess between the laws at labels i and j:
    e_ij = mean over rows x of label i of [nll(x | E, z_j) - nll(x | E, z_i)]   (the CONDITIONAL law at the row's energy:
           K's likelihood without the annealed aux terms + C's list term, tokens + mode per c_mode; no s term, so the s-term
           normalisers of zp.sterm do not enter D; zp_w not applied)
    D_ij = 0.5 (E_ij + E_ji), E = an EMA over estimator updates of the directed e (ema decay `ema`); one direction alone is
           used while the other has not been seen.
Rows used by the estimator: rows of TRAINED labels with dial = 0 (dial-universe rows are not label points) whose K row is
geometry-valid and finite and whose C row is finite and unmasked; rows of worlds under a final-state selection (GiBUU, CC)
are NOT used as x (their C term would need log P(CC) at the partner label); pairs with such a label are estimated from the
other label's rows scored at its point (one direction, C + K, inclusive law).
The estimator re-scores at most `rows` rows of one chunk per update (K on the whole chunk: its inputs are not subset; C on the
chosen rows), forward only, under torch.no_grad and torch.random.fork_rng, with partners drawn from a PRIVATE CPU generator
seeded by (74000 + seed + 7919 rank, update step), so it never touches the training RNG streams or the gradients. Each rank adds L_mds / world
(fastsc.GradSync and FlatGrad SUM over ranks). With lambda_m = 0 the penalty is never formed (the estimator may still run);
tests/test_m2.py p7 checks both "off" vs "lambda 0, estimator on" bitwise and that lambda > 0 moves only the z' map.
State (E, counts) goes into the snapshot / resume file (state_dict)."""
from __future__ import annotations

import torch


class MDS:
    def __init__(self, zc, lam=0.0, s0=1.0, ema=0.99, rows=512, every=1, seed=1, rank=0, dev='cpu', estimate=True):
        self.lam, self.s0, self.ema, self.rows, self.every = float(lam), float(s0), float(ema), int(rows), int(every)
        self.estimate = bool(estimate)
        self.dev = torch.device(dev)
        keys, rep, low = [], [], []
        for i, w in enumerate(zc.worlds):
            if w.get('held_out') or float(w.get('share', 0) or 0) <= 0 or w.get('dial_world'):
                low.append(-1)
                continue
            k = (w['name'], w['release'], w['tune'])
            if k not in keys:
                keys.append(k)
                rep.append(i)
            low.append(keys.index(k))
        self.labels = [' / '.join(k) for k in keys]
        self.rep = torch.tensor(rep, dtype=torch.long)
        self.label_of_world = torch.tensor(low, dtype=torch.long)
        self.selected_label = torch.zeros(len(keys), dtype=torch.bool)
        for i, w in enumerate(zc.worlds):
            if low[i] >= 0 and w.get('selection', 'incl') != 'incl':
                self.selected_label[low[i]] = True
        L = len(keys)
        self.L = L
        self.E = torch.zeros(L, L, dtype=torch.float64)
        self.seen = torch.zeros(L, L, dtype=torch.long)
        self.sums = torch.zeros(L, L, dtype=torch.float64, device=self.dev)
        self.cnts = torch.zeros(L, L, dtype=torch.float64, device=self.dev)
        self.seed0 = 74000 + int(seed) + 7919 * int(rank)       # partner draws: a function of (seed, rank, step) only
        self.n_updates = 0

    def record(self):
        return dict(lambda_m=self.lam, s0=self.s0, ema=self.ema, ema_per_estimate=self.ema ** self.every, rows=self.rows,
                    every=self.every, estimate=self.estimate,
                    pairs='distinct labels (mono + DUNE ND share one)', labels=self.labels,
                    rep_worlds=self.rep.tolist(), estimator='conditional swap excess K (nll59) + C list term (no s term), dial = 0 rows, '
                    'selected-world rows excluded as x; detached EMA; symmetrised',
                    unit='s0 nat per unit^2 of z\'', s_term_in_D=False,
                    note='D is the CONDITIONAL swap excess at the row energy (K + C list term): no s term, so GiBUU\'s '
                         'UNVALIDATED s density does not enter D or the penalty')

    @property
    def on(self):
        return self.lam > 0 or self.estimate

    # ------------------------------------------------------------------------------------------ estimator
    def choose(self, bt, ok_k, ok_c, step):
        """Row positions (CPU long) and partner WORLD indices for one chunk; None if no eligible row."""
        w = bt['zp_world'].detach().cpu()
        lab = self.label_of_world[w]
        dial0 = ~(bt['zp_dial'].detach().cpu().reshape(len(w), -1) != 0).any(1)
        elig = (lab >= 0) & dial0 & ok_k.detach().cpu() & ok_c.detach().cpu() & ~self.selected_label[lab.clamp_min(0)]
        idx = elig.nonzero().flatten()[:self.rows]
        if not len(idx) or self.L < 2:
            return None
        li = lab[idx]
        g = torch.Generator().manual_seed(self.seed0 * 1000003 + int(step))
        off = torch.randint(1, self.L, (len(idx),), generator=g)
        lj = (li + off) % self.L
        return idx, li, lj, self.rep[lj]

    @torch.no_grad()
    def add(self, li, lj, excess):
        ex = excess.detach().double().to(self.dev)
        fin = torch.isfinite(ex)
        flat = (li * self.L + lj).to(self.dev)
        self.sums.view(-1).index_add_(0, flat[fin], ex[fin])
        self.cnts.view(-1).index_add_(0, flat[fin], torch.ones_like(ex[fin]))

    @torch.no_grad()
    def update(self, ddp=False):
        """Reduce this update's sums over ranks and fold them into the EMA (every rank: same E afterwards)."""
        a = torch.stack((self.sums, self.cnts))
        if ddp:
            import torch.distributed as dist
            dist.all_reduce(a)
        s, c = a[0].cpu(), a[1].cpu()
        has = c > 0
        e = torch.where(has, s / c.clamp_min(1), torch.zeros_like(s))
        first = has & (self.seen == 0)
        d_ = self.ema ** self.every                      # memory in UPDATES unchanged when the estimator runs every N updates
        self.E = torch.where(first, e, torch.where(has, d_ * self.E + (1 - d_) * e, self.E))
        self.seen += has.long()
        self.sums.zero_(); self.cnts.zero_()
        self.n_updates += 1

    def D(self):
        """[L, L] symmetrised estimate and [L, L] bool known."""
        a, b = self.seen > 0, self.seen.T > 0
        Et = self.E.T
        D = torch.where(a & b, 0.5 * (self.E + Et), torch.where(a, self.E, Et))
        known = (a | b) & ~torch.eye(self.L, dtype=torch.bool)
        return D, known

    # ------------------------------------------------------------------------------------------ penalty
    def penalty(self, zmap):
        """lambda_m x mean_{i<j known} (|z_i - z_j|^2 / s0 - D_ij)^2 (graph into the z' map's label tables only), or None."""
        if self.lam <= 0:
            return None
        D, known = self.D()
        iu = torch.triu_indices(self.L, self.L, 1)
        k = known[iu[0], iu[1]]
        if not bool(k.any()):
            return None
        i, j = iu[0][k], iu[1][k]
        dev = zmap.e_name.weight.device
        z = zmap.label_z(self.rep.to(dev))
        d2 = (z[i.to(dev)] - z[j.to(dev)]).pow(2).sum(-1).double()
        tgt = D[i, j].to(dev)
        return self.lam * (d2 / self.s0 - tgt).pow(2).mean()

    @torch.no_grad()
    def unit_penalty(self, zmap):
        """The penalty at lambda_m = 1 (logged at every lambda, so a lambda-0 smoke can fix lambda_m by D7's 1 % rule)."""
        lam, self.lam = self.lam, 1.0
        try:
            p = self.penalty(zmap)
        finally:
            self.lam = lam
        return None if p is None else float(p)

    def stats(self):
        D, known = self.D()
        return dict(updates=self.n_updates, known_pairs=int(known.triu(1).sum()),
                    D={f'{self.labels[i]} | {self.labels[j]}': round(float(D[i, j]), 5)
                       for i in range(self.L) for j in range(i + 1, self.L) if bool(known[i, j])})

    def state_dict(self):
        return dict(E=self.E.clone(), seen=self.seen.clone(), n_updates=self.n_updates, record=self.record())

    def load_state_dict(self, sd):
        assert sd['record']['labels'] == self.labels, ('MDS labels changed', sd['record']['labels'], self.labels)
        self.E, self.seen = sd['E'].clone(), sd['seen'].clone()
        self.n_updates = sd['n_updates']
