"""Test 93: the Test 90 histogram solver on the G4 (open-remnant) generator, with Born-type rule rows.

Pieces
  gn93core.GN   the Test 90 solver (gn90.py of source90r, md5 9847caf9) with the asserted edits of src/mk93.py
  GN93          model backend for G4: every model call goes through the open-remnant runtime (open_remnant91.integration):
                inputs = _row_identity + _prepare_k + runtime.geometry (built once without autograd, cached: SC_GN_FAST=1);
                log p = -(K NLL + C NLL), K called through the INSTANCE (k.nll, as OpenRemnant91.score), C's NLL set to +inf when the
                residual-nucleus ledger fails (as score). No recurrent layers in G4 (K90 transformer, C76): no cuDNN mode juggling.
  Pool93        the duck-typed 'W' object the solver reads: pool rows of this rank (G4's own draws, gen93.py), data columns h77
                (fitted rows, masked to the data energy window), holdout columns h90 (monitor), rule rows (rule93.RuleSet: moments
                computed by GN93, no column in h),
                targets, measurement map, base weights, weight loading, displacement, and resid() (paired rule residual).
  run93         solve + G4 arms: {state, final_state, step, contract (+t93), topo_model, topo_ema}, the evaluation-arm format
                eval76/mdl65.open_model reads; load them with open_remnant91.integration.load_arm.

Switches (besides the SC_GN_* of the Test 90 solver; validated recipe = SC_GN_MODE=kl SC_GN_BASIS=group:1 SC_GN_NSUB=4 SC_GN_FAST=1
SC_GN_GRAD_TF32=1 SC_GN_PFRAC=4 SC_GN_AVG=8 SC_GN_WATCH=8 SC_GN_PLAT=stop SC_GN_PLAT_X=40 SC_GN_TAU=0 SC_GN_METRIC=fisher, floor abs):
  SC_P93_POOL       glob of pool tables (gen93.py + col93.py: rows, h77, h90, r93_* features)
  SC_D93_TARGET     npz with meas [FD], target [FD] of the fitted (data) rows (inc77 / hold90prep 'spec' format)
  SC_D93_EMIN/EMAX  beam-energy window of the data rows (rows outside get no data column; the target must use the same window)
  SC_H93_EMIN/EMAX  the same for the holdout monitor columns h90
  SC_R93            comma list of rule families: bornlite, born, nchold (empty = no rule rows: the plain Test 90 solve)
  SC_R93_TAU (0.03) SC_R93_DLNE (0.5) SC_R93_EMAX (8.0) SC_R93_NMIN (1000) SC_R93_NP (0) SC_R93_NCSLACK (0.03)
  SC_R93_KRYLOV (3) SC_R93_DQ (0.05) SC_R93_DW (0.025)   [provisional defaults from the toy check, check93; re-tune on G4]
Not supported on G4 (assert): SC_GN_MODE=gram / sf / prof, SC_GN_COMPILED, SC_GN_NANCHECK diagnostics (G2-specific code paths)."""
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import gn93core as core          # noqa: E402
import rule93                    # noqa: E402


class _FS:
    """gn90 asks W.FS.aux_arg for its compiled path only (not used on G4)."""
    @staticmethod
    def aux_arg(x, dev):
        return None


def pad_rows(parts):
    """Concatenate row dicts whose per-slot / per-group widths differ: pad with zeros / False (G4's own fill in masked slots;
    smoke93 checks that padding leaves every score unchanged)."""
    keys = set(parts[0])
    for p in parts[1:]:
        keys &= set(p)
    out = {}
    for k in sorted(keys):
        xs = [p[k] for p in parts]
        if not all(torch.is_tensor(x) for x in xs):
            continue
        if xs[0].ndim >= 2:
            shp = [max(x.shape[d] for x in xs) for d in range(1, xs[0].ndim)]
            ys = []
            for x in xs:
                if list(x.shape[1:]) != shp:
                    y = torch.zeros((x.shape[0], *shp), dtype=x.dtype)
                    y[(slice(None),) + tuple(slice(0, s) for s in x.shape[1:])] = x
                    x = y
                ys.append(x)
            out[k] = torch.cat(ys)
        else:
            out[k] = torch.cat(xs)
    return out


def compile_k(K, ctx):
    """Compile K's likelihood exactly as trainsc91 does (FS.configure_compile = compile_fix_c2f's safe settings; fourier constant
    cache filled first; _nll51 compiled with dynamic shapes, else compilefix.apply(K, 'nll'))."""
    FS = ctx.runtime.FS
    FS.configure_compile()
    if hasattr(K, '_nll51'):
        import pret31
        for dt_ in (torch.float32, torch.float64):
            pret31.fourier(torch.zeros(1, device=ctx.device, dtype=dt_))
        K._nll51c = torch.compile(K._nll51, dynamic=True)
    else:
        import compilefix
        compilefix.apply(K, 'nll')


def k_nll_compiled(K, enc, geo, g=None):
    import time as _t
    d = K.__dict__
    was, v59 = K.training, d.get('_val59', False)
    K.train(); d['_val59'] = False
    t_ = _t.time()
    try:
        a = K.nll(enc, geo, aux=0.0)[0]
    finally:
        d['_val59'] = v59
        K.train(was)
    dt = _t.time() - t_
    if g is not None and dt > 5.0:                       # a call this slow is a (re)compilation
        g._comp_ev = getattr(g, '_comp_ev', 0) + 1; g._comp_s = getattr(g, '_comp_s', 0.0) + dt
    return a


class Pool93:
    def __init__(self, E, ctx, dev, rank, world, ddp, say):
        self.E, self.ctx, self.dev, self.rank, self.world, self.ddp, self.say = E, ctx, dev, rank, world, ddp, say
        files = sorted(glob.glob(E('SC_P93_POOL')))
        assert files, 'SC_P93_POOL matches no file'
        parts = []
        for f in files:
            t = torch.load(f, map_location='cpu', weights_only=False)
            n = len(t['W'])
            mine = torch.arange(n) % world == rank
            parts.append({k: v[mine] for k, v in t.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == n})
            parts[-1]['_file93'] = torch.full((int(mine.sum()),), len(parts) - 1, dtype=torch.long)   # file = piece x stratum x draws
        rows = pad_rows(parts)
        del parts
        self.rows = {k: v.to(dev) for k, v in rows.items()}
        R = self.rows
        n = len(R['W'])
        # distinct-event gate across the WHOLE pool (all ranks): hashes gathered to every rank (8 bytes per row)
        import dup93
        hh = dup93.row_hash(rows['p'], rows['slot_mask'], rows.get('lp0')).to(dev)
        if ddp:
            sizes = [torch.zeros(1, dtype=torch.long, device=dev) for _ in range(world)]
            dist.all_gather(sizes, torch.tensor([len(hh)], device=dev))
            mx = int(max(x.item() for x in sizes))
            buf = [torch.full((mx,), -1, dtype=torch.long, device=dev) for _ in range(world)]
            pad_ = torch.full((mx,), -1, dtype=torch.long, device=dev); pad_[:len(hh)] = hh
            dist.all_gather(buf, pad_)
            hh = torch.cat([b[:int(sz.item())] for b, sz in zip(buf, sizes)])
        self.distinct = dup93.distinct(hh.cpu())
        if self.distinct['fraction'] < dup93.MIN_DISTINCT and E('SC_P93_ALLOW_DUP', '0') != '1':
            raise SystemExit(f'Pool93: only {self.distinct["distinct"]} distinct events of {self.distinct["rows"]} (gate {dup93.MIN_DISTINCT})')
        self.n_rows = n
        Eb = R['r93_E'].double()
        # data (fitted) rows, energy window
        z = np.load(E('SC_D93_TARGET'))
        meas_d = torch.as_tensor(z['meas'], dtype=torch.long, device=dev)
        T_d = torch.as_tensor(z['target'], dtype=torch.float64, device=dev)
        self.FD, self.NMD = int(T_d.numel()), int(meas_d.max()) + 1
        # target covariance (pseudo-experiments: central value + covariance taken as given). npz key 'cov' [FD, FD] of the
        # target SHARES; the misfit is then (T - H)^T (cov + model readout variance)^+ (T - H) on the active bins, with the
        # shape null mode of every measurement projected out (pseudo-inverse, rank cut 1e-10 x max, as Test 83).
        self.cov = torch.as_tensor(z['cov'], dtype=torch.float64, device=dev) if 'cov' in z.files else None
        self.tau_d = float(E('SC_D93_TAU', '0'))         # discrepancy-principle stop: data chi2 <= tau^2 x rank (0 = off)
        # Test 95 (opt-in; off = Test 93's NRq_s0 path, bitwise): data-feature active set without the target's sign.
        # SC_P95_ACT=cov: for a covariance target the data bins are active iff finite(T) & diag(cov) > 0 (nothing dropped on the
        # sign; Test 93's approved rule (c)); for a plain target T > 0 as before. SC_P95_PUB=<npz with 'published' [FD]>: only
        # published bins (>= 5 expected truth events at the mock exposure, pub95.py) are active. H > 0 is applied where it was.
        self.act95 = None
        _a95, _p95 = E('SC_P95_ACT', ''), E('SC_P95_PUB', '')
        if _a95 or _p95:
            m95 = torch.isfinite(T_d) & ((torch.diagonal(self.cov) > 0) if (self.cov is not None and _a95 == 'cov') else (T_d > 0))
            if _p95:
                pm = torch.as_tensor(np.load(_p95)['published'], dtype=torch.bool, device=dev)
                assert pm.numel() == self.FD, ('published mask size', pm.numel(), self.FD)
                m95 = m95 & pm
            self.act95 = m95
            say(f'Test 95 active set: {int(m95.sum())} of {self.FD} data bins (T > 0 would give {int((T_d > 0).sum())}); act={_a95 or "plain"} pub={_p95 or "-"}')
        def win(key, lo_key, hi_key):                     # 'lo:hi[,lo:hi]' (SC_D93_WIN / SC_H93_WIN) or the EMIN / EMAX pair
            s_ = E(key, '')
            ws = [tuple(float(x) for x in w.split(':')) for w in s_.split(',')] if s_ else [(float(E(lo_key, '0')), float(E(hi_key, '8')))]
            m_ = torch.zeros_like(Eb, dtype=torch.bool)
            for lo_, hi_ in ws:
                m_ |= (Eb >= lo_) & (Eb < hi_)
            return m_, ws
        dm, dwin = win('SC_D93_WIN', 'SC_D93_EMIN', 'SC_D93_EMAX')
        dlo, dhi = dwin[0][0], dwin[-1][1]
        h77 = torch.where(dm[:, None], R['h77'].long(), torch.full_like(R['h77'].long(), -1))
        assert int(h77.max()) < self.FD and h77.shape[1] == self.NMD, (int(h77.max()), self.FD, tuple(h77.shape), self.NMD)
        if 'h90' in R:
            hm_, _ = win('SC_H93_WIN', 'SC_H93_EMIN', 'SC_H93_EMAX')
            R['h90'] = torch.where(hm_[:, None], R['h90'].long(), torch.full_like(R['h90'].long(), -1))
        # rule rows (moments computed by rule93, no column in h)
        kinds = [x for x in E('SC_R93', '').split(',') if x]
        self.rules = None
        self.h, self.meas, self.T = h77, meas_d, T_d
        # SC_P93_CLUSTER = cohort (22 Nov, block (a) calibration): bin errors cluster-robust over cohort rows. The pool draws every
        # cohort row (fixed beam energy) many times, so its rows are not independent: per-row variance under-states the readout
        # variance (median x1.29, p90 x3.5, results/chi93.json). Cluster = beam energy value of a data-window row (global ids over
        # ranks); rows outside the data window get -1. Off (default): the per-row variance of the earlier runs.
        self.cid, self.ncl = None, 0
        if E('SC_P93_CLUSTER', 'off') == 'cohort':
            ew = Eb[dm]
            ue = torch.unique(ew)
            if ddp:
                sz = [torch.zeros(1, dtype=torch.long, device=dev) for _ in range(world)]
                dist.all_gather(sz, torch.tensor([len(ue)], device=dev))
                mx = int(max(x.item() for x in sz))
                pad_ = torch.full((mx,), float('nan'), dtype=ue.dtype, device=dev); pad_[:len(ue)] = ue
                buf = [torch.empty_like(pad_) for _ in range(world)]
                dist.all_gather(buf, pad_)
                ue = torch.unique(torch.cat([b[:int(k.item())] for b, k in zip(buf, sz)]))
            cid = torch.full((n,), -1, dtype=torch.long, device=dev)
            cid[dm] = torch.searchsorted(ue, ew)
            self.cid, self.ncl = cid, int(len(ue))
        if kinds:
            cfg = dict(bands=rule93.bands(0.2, float(E('SC_R93_EMAX', '8.0')), float(E('SC_R93_DLNE', '0.5'))),
                       nmin=float(E('SC_R93_NMIN', '1000')), tau=float(E('SC_R93_TAU', '0.03')), np=E('SC_R93_NP', '0') == '1',
                       ncslack=float(E('SC_R93_NCSLACK', '0.03')), dq=float(E('SC_R93_DQ', '0.05')), dw=float(E('SC_R93_DW', '0.025')))
            feats = {k: R['r93_' + k] for k in rule93.FEATS}
            self.rules = rule93.RuleSet(feats, kinds, cfg, self.FD, self.NMD, dev, self.red)
            self.meas = torch.cat([meas_d, self.rules.meas])
            self.T = torch.cat([T_d, self.rules.T])
            self.rule_cfg = dict(cfg, kinds=kinds, families=self.rules.record())
        self.NM = int(self.meas.max()) + 1
        self.lam = torch.zeros(self.T.numel(), dtype=torch.float64, device=dev)
        # energy-stratified pools (gen93 --window --stratum): base weight w0 = P_base(stratum) / (pool share of the stratum), one
        # constant per stratum (inside a window the model's spectrum equals the cohort's within statistics, check of 22 Nov);
        # SC_P93_STRATA = 'code:P_base,...' (P_base from a free-energy base pool). Folded into lp0 by GN93.pool_rule.
        self.w0log = None
        st_ = E('SC_P93_STRATA', '')
        if st_:
            assert 'r93_stratum' in R, 'SC_P93_STRATA needs a stratified pool (r93_stratum)'
            code = R['r93_stratum'].long()
            pb = {int(k): float(v) for k, v in (x.split(':') for x in st_.split(','))}
            cnt = torch.zeros(128, dtype=torch.float64, device=dev).index_add_(0, code.clamp(0, 127), torch.ones(n, dtype=torch.float64, device=dev))
            self.red(cnt)
            tot = float(cnt.sum())
            w0 = torch.zeros(128, dtype=torch.float64, device=dev)
            for k, v in pb.items():
                assert cnt[k] > 0, f'stratum {k} has no pool rows'
                w0[k] = v / (float(cnt[k]) / tot)
            assert bool((code >= 0).all()) and all(int(k) in pb for k in torch.unique(code).tolist()), 'a pool stratum without P_base'
            self.w0log = torch.log(w0[code])
            # SC_P93_STRATA_NORM = state (22 Nov, null NULA_s0): w0 renormalised to the stratum counts of the rows each state reads
            # (a rotating subset is made of 1,024-row blocks that are mostly one stratum, so its stratum mix differs from the pool's
            # by +-20 % and the global w0 gives each subset a different energy mix: two subsets of the SAME base model differed by
            # 4-12x their errors). 'pool' (the default of the earlier runs): the global shares.
            self.strata_norm = E('SC_P93_STRATA_NORM', 'pool')
            assert self.strata_norm in ('pool', 'state'), self.strata_norm
            self.scode = code.to(dev)
            self.pbase = torch.zeros(128, dtype=torch.float64, device=dev)
            for k, v in pb.items():
                self.pbase[k] = v
            self.strata = {k: dict(p_base=pb[k], pool_share=float(cnt[k]) / tot, w0=float(w0[k])) for k in pb}
        # Test 95 (opt-in; off = bitwise the NRq_s0 path): per-row ENERGY weight w_E = f_truth(E) / f_pool(E) inside the data window,
        # f_pool = the pool's charged-current rows under the base row weights (stratum w0), f_truth from SC_P95_WE = npz with 'edges'
        # [B+1] and 'f' [B] (the truth's CC energy histogram, tgt95 feature files). Folded into w0log, which every share, ratio and
        # trust statistic already reads; rows outside the data window keep weight 1. Exact: pool energies are fixed cohort inputs.
        self.p95_we = None
        _we = E('SC_P95_WE', '')
        if _we:
            zw = np.load(_we)
            ed = torch.as_tensor(zw['edges'], dtype=torch.float64, device=dev); ft = torch.as_tensor(zw['f'], dtype=torch.float64, device=dev)
            w0b = torch.exp(self.w0log).double() if self.w0log is not None else torch.ones(n, dtype=torch.float64, device=dev)
            cc_ = (R['r93_cur'] == 0) if 'r93_cur' in R else torch.ones(n, dtype=torch.bool, device=dev)
            kb = (torch.bucketize(Eb, ed, right=True) - 1)
            inb = dm & (kb >= 0) & (kb < ft.numel())
            fp = torch.zeros(ft.numel(), dtype=torch.float64, device=dev).index_add_(0, kb[inb & cc_].clamp(0), w0b[inb & cc_])
            self.red(fp)
            ok_ = fp > 0
            ftn = ft / ft[ok_].sum(); fpn = fp / fp.sum()
            lw = torch.where(ok_ & (ftn > 0), torch.log(ftn.clamp_min(1e-300) / fpn.clamp_min(1e-300)), torch.full_like(fp, -27.6))
            lw = torch.where(ok_, lw, torch.zeros_like(lw))
            lrow = torch.where(inb, lw[kb.clamp(0, ft.numel() - 1)], torch.zeros_like(Eb))
            self.w0log = lrow if self.w0log is None else self.w0log + lrow
            wv = torch.exp(lrow[inb & cc_]) * w0b[inb & cc_]
            st_ = torch.stack((wv.sum(), wv.square().sum(), w0b[inb & cc_].sum(), w0b[inb & cc_].square().sum())); self.red(st_)
            ess_rel = float((st_[0] ** 2 / st_[1]) / (st_[2] ** 2 / st_[3]))
            self.p95_we = dict(file=_we, bins=int(ft.numel()), truth_mass_without_pool=float(ftn[~ok_].sum()), ess_rel=ess_rel)
            say(f'Test 95 energy weights: {self.p95_we}')
        # SC_P93_ORDER = shuffle (22 Nov): rows shuffled (seeded) before the stable size sort, so the 2 x chunk blocks that make the
        # rotating subsets are random mixes of strata, cohort pieces and draws (in file order a block is one piece / stratum /
        # draw range: subsets of the same model differed by 2-13x their errors). 'file' (default): the order of the earlier runs.
        # SC_P93_ORDER = balanced: inside each size class the rows of every pool file (one cohort piece x stratum x draw range) are
        # spread evenly through the class (systematic interleave on (rank in its file + 1/2) / file count, seeded jitter and a
        # seeded shuffle inside each file), so every run of consecutive rows, hence every block and every subset, holds each file
        # in proportion by construction (superintendent's choice of 22 Nov); SC_P93_ORDER_SEED varies the split.
        ord_ = E('SC_P93_ORDER', 'file')
        assert ord_ in ('file', 'shuffle', 'balanced'), ord_
        nsl = R['slot_mask'].sum(1)
        gen_ = torch.Generator(device='cpu').manual_seed(930011 + 7 * rank + 1000003 * int(E('SC_P93_ORDER_SEED', '0')))
        if ord_ == 'shuffle':
            perm = torch.randperm(len(nsl), generator=gen_).to(nsl.device)
            self.order = perm[torch.argsort(nsl[perm], stable=True)]
        elif ord_ == 'balanced':
            fid = R['_file93'].cpu(); ns = nsl.cpu().long()
            perm = torch.randperm(len(ns), generator=gen_)                  # random order inside each (size class, file)
            key = ns[perm] * (int(fid.max()) + 1) + fid[perm]
            o1 = perm[torch.argsort(key, stable=True)]                      # grouped by (size, file), shuffled inside
            k1 = ns[o1] * (int(fid.max()) + 1) + fid[o1]
            first = torch.ones(len(k1), dtype=torch.bool); first[1:] = k1[1:] != k1[:-1]
            gstart = torch.cummax(torch.where(first, torch.arange(len(k1)), torch.zeros(len(k1), dtype=torch.long)), 0).values
            rk = torch.arange(len(k1)) - gstart
            cnt = torch.bincount(torch.cumsum(first.long(), 0) - 1)[torch.cumsum(first.long(), 0) - 1]
            jit = torch.rand(len(k1), generator=gen_) * 1e-6
            frac = (rk.double() + 0.5) / cnt.double() + jit.double()
            o2 = torch.argsort(frac, stable=True)
            o2 = o2[torch.argsort(ns[o1][o2], stable=True)]                 # size classes in order, each interleaved by frac
            self.order = o1[o2].to(nsl.device)
        else:
            self.order = torch.argsort(nsl, stable=True)
        self.order_mode = ord_
        R.pop('_file93', None)
        self.lrclip = float(E('SC_W77_LRCLIP', '2'))
        self.mdl, self.tmdl = ctx.k, ctx.c
        self.groups90 = {'k': [p for p in ctx.k.parameters() if p.requires_grad], 'c': [p for p in ctx.c.parameters() if p.requires_grad]}
        self.p0 = {id(p): p.detach().clone() for ps in self.groups90.values() for p in ps}
        self.loop, self.FS = True, _FS
        self.rec = dict(pool_files=len(files), rows_rank0=n if rank == 0 else None, FD=self.FD, NMD=self.NMD, F=int(self.T.numel()), NM=self.NM,
                        data_window=dwin, rules=getattr(self, 'rule_cfg', None), covariance=self.cov is not None,
                        strata=getattr(self, 'strata', None), distinct=self.distinct, clusters=self.ncl)

    def red(self, x, op=None):
        if self.ddp:
            dist.all_reduce(x) if op is None else dist.all_reduce(x, op=op)
        return x

    def load_k(self, sd):
        self.mdl.load_state_dict(sd, strict=True)

    def load_c(self, sd):
        self.tmdl.load_state_dict(sd, strict=True)

    @torch.no_grad()
    def displacement(self):
        out = {}
        for name, ps in self.groups90.items():
            d2 = sum(((p - self.p0[id(p)]).double().pow(2).sum() for p in ps), torch.zeros((), dtype=torch.float64, device=self.dev))
            n2 = sum((self.p0[id(p)].double().pow(2).sum() for p in ps), torch.zeros((), dtype=torch.float64, device=self.dev))
            mx = max((float((p - self.p0[id(p)]).abs().max()) for p in ps), default=0.0)
            out[name] = dict(rel=float((d2 / n2.clamp_min(1e-300)).sqrt()), max=mx)
        return out

    def tpos(self, T):
        """The target-side activity test: T > 0 (Test 93), or Test 95's act95 mask on the data features when set."""
        a95 = getattr(self, 'act95', None)
        if a95 is None:
            return T > 0
        if T.numel() == self.FD:
            return a95
        return torch.cat([a95, T[self.FD:] > 0])

    def _sig_act(self, T, S):
        return (S['kap'] * S['var']).clamp_min(0).sqrt(), self.tpos(T) & (S['H'] > 0)

    def whitener(self, T, S):
        """(L, active data index) with L^T L = pinv(cov + diag(model readout variance)) on the active data bins, the shape null
        mode of each measurement removed; cached in the state."""
        if 'L93' in S:
            return S['L93']
        FD = self.FD
        act = (self.tpos(T[:FD]) & (S['H'][:FD] > 0)).nonzero().squeeze(1)
        C = self.cov[act][:, act] + torch.diag((S['kap'] * S['var'][:FD][act]).clamp_min(0))   # (state() divided var by kap)
        m = self.meas[:FD][act]
        P = torch.eye(len(act), dtype=torch.float64, device=self.dev)
        for j in torch.unique(m):                          # remove the all-ones direction of each measurement (shape rows)
            e = (m == j).double(); e = e / e.norm()
            P = P - torch.outer(e, e)
        ev, U = torch.linalg.eigh(P @ C @ P)
        keep = ev > 1e-10 * float(ev.max())
        L = (U[:, keep] * ev[keep].rsqrt()) @ U[:, keep].T
        S['L93'] = (L, act, int(keep.sum()))
        return S['L93']

    def resid(self, T, S):
        """Residual seen by the solver: T - H on data features (whitened by the target covariance when given: resid / sigma
        = L (T - H)); M0(rows) - M(rows) on rule features (paired), with the allowed directions of full Born projected out."""
        y = T - S['H']
        if self.cov is not None:
            L, act, _ = self.whitener(T, S)
            sig, _ = self._sig_act(T, S)
            yd = torch.zeros(self.FD, dtype=torch.float64, device=self.dev)
            yd[act] = sig[act] * (L @ y[act])
            y = torch.cat([yd, y[self.FD:]])
        R = self.rules
        if R is None:
            return y
        y = torch.where(R.rmask, S['M0'] - S['M'], y)
        if R.has_born():
            sig, act = self._sig_act(T, S)
            y = R._project(y, sig, act)
        S['resid_rule'] = y
        return y


class GN93(core.GN):
    def __init__(self, W, E, say, out_dir, tag):
        super().__init__(W, E, say, out_dir, tag)
        assert self.mode in ('kl', 'rd', 'gate'), f'SC_GN_MODE={self.mode} is not supported on G4'
        assert self.fast and not self.compiled and not self.nancheck, 'G4 backend: SC_GN_FAST=1, no SC_GN_COMPILED / SC_GN_NANCHECK'
        self.ctx = W.ctx
        self.E93 = E
        self.rebuild = False
        self.comp93 = E('SC_G93_COMPILE', '0') == '1'
        if self.comp93:
            compile_k(W.mdl, W.ctx)
        self.cfg['g93'] = W.rec

    # ---- model calls ---------------------------------------------------------------------------------------------------------
    def inputs_of(self, idx):
        ctx = self.ctx
        with torch.no_grad():
            rows = {k: v[idx] for k, v in self.W.rows.items()}
            src, classes, mask, rem = ctx._row_identity(rows)
            q = ctx.q_table[classes]
            ledger = (q * mask[..., None]).sum(1)
            a = torch.arange(len(rem), device=classes.device)
            dep = classes[a, rem]
            residual = ledger.new_tensor((18, 40, 0, 1)) - (ledger - ctx.q_table[dep])
            ledger_ok = ctx.c.tables().remnant(residual) == dep
            bt, enc, M, _, _ = ctx._prepare_k(src)
            if 'g61_top' in bt and 'g61_sub' in bt:
                from night_chart import generated_groups
                with generated_groups.builder_capacity(bt):
                    geo = ctx.runtime.geometry(bt, M)
            else:
                geo = ctx.runtime.geometry(bt, M)
        return enc, geo, dict(src=src, ledger_ok=ledger_ok)

    def k_nll(self, enc, geo):
        if getattr(self, 'comp93', False):                # the trainer's compiled K likelihood (training mode, aux 0)
            return k_nll_compiled(self.W.mdl, enc, geo, self)
        return self.W.mdl.nll(enc, geo)[0]

    def pool_rule(self):
        """The Test 90 pool rule, plus the stratum weights: called exactly once, right after lp0 = log p of the pool at the base,
        so lp0 <- lp0 - log w0 makes every ratio r = w0 exp(lp - lp0) (shares inside one stratum do not see w0)."""
        # (22 Nov 12:45: folding log w0 into lp0 was WRONG: the ratio at the base was w0 itself, so ESS 0.34 and mean log ratio
        #  -0.76 before any step, every trial failed the trust limits, and the +-clip window shifted per stratum. The weights
        #  are now applied in state(), after the clip, and the trust statistics are base-weighted.)
        out = super().pool_rule()
        f_ = float(self.E93('SC_P93_SUBGATE', '0'))
        if f_ > 0 and self.nsub > 1:
            rej_ = out[0]
            lp0_ = self.lp0 if rej_ is None else torch.where(rej_, torch.full_like(self.lp0, float('-inf')), self.lp0)
            self.subset_gate(lp0_, f_)
        return out

    @torch.no_grad()
    def subset_gate(self, lp0, factor):
        """Gate of record (superintendent, 22 Nov): at the start weights every pair of fitted subsets must agree, sum over the data
        bins active in both of (H_s - H_t)^2 / (var_s + var_t) <= factor x that count (model readout variances; no target
        term). The pair table goes to results/subgate_<tag>.json; a failure stops the solve before any step."""
        W = self.W
        FD = W.FD
        Hs, Vs = {}, {}
        rule_start, seeds = [], []
        for s_ in range(self.nsub):
            S_ = self.state(torch.where(self.submask(s_), lp0, torch.full_like(lp0, float('-inf'))))
            Hs[s_], Vs[s_] = S_['H'][:FD].clone(), S_['var_row'][:FD].clone()   # per-row model variance: the gate's 1.5 was set on it
            if self.W.rules is not None:                   # the rule residual must vanish at the start weights on every subset
                rres = float((S_['M0'] - S_['M'])[self.W.rules.rmask].abs().max())
                rule_start.append(rres)
            if self.E93('SC_D93_ROT', '0') == '1' and self.W.tau_d > 0 and 'clA' in S_:   # seed the rotation: start readings
                seeds.append((s_, self._rot_entry(S_, s_ - self.nsub)))
        self._last_S = None
        T = W.T[:FD]
        tab, worst = [], 0.0
        for a_ in range(self.nsub):
            for b_ in range(a_ + 1, self.nsub):
                act = W.tpos(T) & (Hs[a_] > 0) & (Hs[b_] > 0) & ((Vs[a_] + Vs[b_]) > 0)
                c2 = float(((Hs[a_] - Hs[b_]) ** 2 / (Vs[a_] + Vs[b_]).clamp_min(1e-300))[act].sum())
                n_ = int(act.sum())
                tab.append(dict(a=a_, b=b_, chi2=c2, nact=n_, ratio=c2 / max(n_, 1)))
                worst = max(worst, c2 / max(n_, 1))
        ok = worst <= factor
        if rule_start:                                     # a rule residual at the base is a defect, not a fit signal
            ok = ok and max(rule_start) < 1e-9
        rot0 = None
        if seeds:                                          # subset s read at the start weights = step s - nsub of a rotation
            mem = getattr(self, '_disc_rot', {})
            self._disc_rot = mem
            for s_, e_ in seeds:
                mem[s_] = e_
            if len(seeds) == self.nsub:
                c0, r0 = self.pooled_chi2([e for _, e in seeds])
                rot0 = dict(chi2_pool=c0, rank_pool=r0, ratio=c0 / max(r0, 1))
        rec = dict(tag=self.tag, factor=factor, worst_ratio=worst, passed=ok, pairs=tab, order=getattr(W, 'order_mode', 'file'),
                   strata_norm=getattr(W, 'strata_norm', 'pool'), rule_start_resid_max=max(rule_start) if rule_start else None,
                   rotation_start=rot0,
                   clustered=getattr(W, 'cid', None) is not None)
        if self.rank == 0:
            json.dump(rec, open(os.path.join(self.out_dir, 'results', f'subgate_{self.tag}.json'), 'w'), indent=1)
        self.log('subset_gate', **rec)
        if not ok:
            raise SystemExit(f'subset gate FAILED: worst pair chi2 / nact = {worst:.2f} > {factor}')

    def chunk_inputs(self, s):
        """SC_GN_HOSTCACHE_GB > 0: inputs that do not fit the GPU cache are kept in pinned host memory (built once; one host ->
        device copy per pass, 0.005 s per 1,024 rows against 0.27 s to build them, profile of 22 Nov)."""
        hit = self._cache.get(s)
        if hit is not None:
            return hit
        hc = float(self.E93('SC_GN_HOSTCACHE_GB', '0'))
        if hc > 0:
            hh = getattr(self, '_hcache', {})
            self._hcache = hh
            if s in hh:
                mv = lambda x: (x.to(self.dev, non_blocking=True) if torch.is_tensor(x) else {k: mv(v) for k, v in x.items()}
                                if isinstance(x, dict) else type(x)(mv(v) for v in x) if isinstance(x, (list, tuple)) else x)
                idx, enc, geo, crow = hh[s]
                return idx, mv(enc), core._Geo(mv(dict(geo))) if isinstance(geo, core._Geo) else mv(geo), mv(crow)
        item = super().chunk_inputs(s)
        if hc > 0 and s not in self._cache:
            nb = core._nbytes(item[1:])
            used = getattr(self, '_hbytes', 0)
            if used + nb <= hc * 2 ** 30:
                mvh = lambda x: ((x.detach().to('cpu').pin_memory() if torch.cuda.is_available() else x.detach().to('cpu').clone()) if torch.is_tensor(x) else {k: mvh(v) for k, v in x.items()}
                                 if isinstance(x, dict) else type(x)(mvh(v) for v in x) if isinstance(x, (list, tuple)) else x)
                self._hcache[s] = (item[0], mvh(item[1]), mvh(dict(item[2])), mvh(item[3]))
                self._hbytes = used + nb
        return item

    def _nll3(self, enc, geo, crow):
        a = self.k_nll(enc, geo)
        cc, _ = self.W.tmdl.nll_rows(crow['src'])
        cc = torch.where(crow['ledger_ok'], cc, torch.full_like(cc, float('inf')))
        return a, cc, geo['row_ok'] & torch.isfinite(a) & torch.isfinite(cc)

    def _modes(self, tf32):
        K, C = self.W.mdl, self.W.tmdl
        prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
        K.eval(); C.eval()
        K.__dict__['_val59'] = True
        if hasattr(K, 'cmp_eps'):
            K.cmp_eps = 0.0

        def restore():
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        return restore

    @torch.no_grad()
    def logp(self):
        W = self.W
        sub_, pf = getattr(self, 'sub', None), getattr(self, '_pf', 1)
        blk = 2 * self.chunk
        restore = self._modes(False)
        out = torch.full((W.n_rows,), float('-inf'), dtype=torch.float64, device=self.dev)
        nsub_ = max(self.nsub, 1)
        bs_, bi_ = self.blockmap()
        try:
            for s0 in range(0, W.n_rows, blk):
                b = s0 // blk
                if sub_ is not None and nsub_ > 1 and (bs_[b] not in sub_ if isinstance(sub_, tuple) else bs_[b] != sub_):
                    continue
                if pf > 1 and bi_[b] % pf != 0:
                    continue
                for s in range(s0, min(s0 + blk, W.n_rows), self.chunk):
                    idx, enc, geo, crow = self.chunk_inputs(s)
                    a, c, ok = self._nll3(enc, geo, crow)
                    out[idx] = torch.where(ok, -(a.double() + c.double()), torch.full_like(a.double(), float('-inf')))
        finally:
            restore()
        return out

    @torch.no_grad()
    def nograd_mask(self):
        """SC_G93_NOGRAD=geo (22 Nov, stage 1a): rows whose geometry has non-finite entries (a masked composite of two exactly
        collinear massless particles: 0 / 0) get gradient weight 0, found once by a vectorised scan of every chunk. This is what
        the poison-row isolation does to every such row it meets (all 8,074 met in stage 1a were DROPPED, none fixed), without its
        bisection of 1,024-row chunks: rule rows reach the high-energy strata, which hold ~1 % such rows, and the isolation then
        took > 1 h for one gradient pass. The rows keep their densities (readouts unchanged); only their gradient is left out."""
        if getattr(self, '_nograd', None) is not None or self.E93('SC_G93_NOGRAD', 'off') != 'geo':
            return getattr(self, '_nograd', None)
        W = self.W
        m = torch.zeros(W.n_rows, dtype=torch.bool, device=self.dev)

        def bad_rows(x, n):
            if torch.is_tensor(x):
                if x.is_floating_point() and x.dim() >= 1 and x.shape[0] == n:
                    return (~torch.isfinite(x)).reshape(n, -1).any(1)
                return torch.zeros(n, dtype=torch.bool, device=self.dev)
            if isinstance(x, dict):
                x = list(x.values())
            if isinstance(x, (list, tuple)):
                out = torch.zeros(n, dtype=torch.bool, device=self.dev)
                for v in x:
                    out |= bad_rows(v, n).to(out.device)
                return out
            return torch.zeros(n, dtype=torch.bool, device=self.dev)
        t0 = time.time()
        for s in range(0, W.n_rows, self.chunk):
            idx, enc, geo, crow = self.chunk_inputs(s)
            g0 = getattr(geo, 'orig', None)
            b = bad_rows(g0 if g0 is not None else geo, len(idx))
            m[idx[b.to(idx.device)]] = True
        self._nograd = m
        n_ = torch.tensor([float(m.sum())], device=self.dev); self.W.red(n_)
        self.log('nograd_rows', rows=float(n_), seconds=time.time() - t0)
        return m

    def _backward(self, g, only=None):
        """Flat gradient of sum_i g_i log p_i over this rank's rows (not reduced), per chunk with poison-row isolation."""
        W = self.W
        ng = self.nograd_mask()
        if ng is not None:
            g = torch.where(ng, torch.zeros_like(g), g)
        if self.E93('SC_G93_GSTAT', '0') == '1':          # diagnostic (22 Nov): the per-row gradient weights of this pass
            fin = torch.isfinite(g)
            self.log('gstat', rows_nonzero=int((g != 0).sum()), nonfinite=int((~fin).sum()),
                     max_abs=float(g[fin].abs().max()) if bool(fin.any()) else None,
                     nonfinite_in_data_window=int((~fin & (self.W.h >= 0).any(1)).sum()),
                     q999_abs=float(torch.quantile(g[fin & (g != 0)].abs().double()[:2000000], 0.999)) if bool((fin & (g != 0)).any()) else None)
        restore = self._modes(bool(getattr(self, 'grad_tf32', False)))
        acc = [torch.zeros_like(p) for p in self.ps]
        try:
            lo, hi = only if only is not None else (0, W.n_rows)
            for s in range(lo, min(hi, W.n_rows), self.chunk):
                idx = W.order[s:s + self.chunk]
                gi = g[idx]
                if bool((gi != 0).any()):
                    self._iso_add(s, idx, gi, acc)
        finally:
            restore()
        return torch.cat([a_.reshape(-1).float() for a_ in acc])

    # ---- rule rows ----------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def state(self, lp=None):
        lp = self.logp() if lp is None else lp
        S = super().state(lp)
        w0l = getattr(self.W, 'w0log', None)
        if w0l is not None and hasattr(self, 'lp0'):
            S = self._weighted(S, lp, torch.exp(w0l).double())
        S['kap'] = 1.0 + S['rows'] / self.ntgt
        S['var_row'] = S['var'].clone()                    # per-row model variance (the subset gate's reference, set on it)
        if getattr(self.W, 'cid', None) is not None:      # cluster-robust model variance + the target's own multinomial variance
            FD = self.W.FD
            vcl = self.cluster_var(S)
            if self.W.cov is None:
                fm = (S['den'][self.W.meas[:FD]] / max(S['rsum'], 1e-300)).clamp_min(1e-300)
                T_ = self.W.T[:FD]
                vt = T_ * (1 - T_) / (self.ntgt * fm)
                vcl = vcl + vt
            S['var'] = torch.cat([vcl * (S['kap'] if self.W.cov is not None else 1.0) / S['kap'], S['var'][FD:]])
            S['var_cluster'] = True
        if self.W.cov is not None:                         # target noise is in the covariance: no (1 + N_rd / N_target) factor
            FD = self.W.FD
            S['var'] = torch.cat([S['var'][:FD] / S['kap'], S['var'][FD:]])
        R = self.W.rules
        if R is not None and hasattr(self, 'lp0'):
            valid = torch.isfinite(lp) & torch.isfinite(self.lp0)
            st = R.state(S['r'], valid, self.red, base=S.get('w0_rows'))   # (stratified pool: base moments under w0, 22 Nov)
            rm, NMD = R.rmask, self.W.NMD
            S['H'] = torch.where(rm, st['Hind'], S['H'])           # positive raw shares: the solver's active-bin mask
            den = S['den'].clone(); den[NMD:] = st['den'][NMD:]; S['den'] = den
            S['M'], S['M0'], S['subs'] = st['M'], st['M0'], st['subs']
            S['var'] = torch.where(rm, (st['var'] + (self.slack_factor() * R.slack).square()) / S['kap'], S['var'])
        self._last_S = S
        return S

    @torch.no_grad()
    def cluster_var(self, S):
        """Cluster-robust variance of the data shares H_f = A_f / D_m: Var = sum_c (sum_{i in c} r_i (1[h_im = f] - H_f))^2 / D_m^2,
        clusters = cohort rows (W.cid). Equals the per-row formula when every cluster holds one row (unit test, src/clu93.py)."""
        W = self.W
        FD, C = W.FD, W.ncl
        r = S['r']
        hm = W.h; ok = (hm >= 0) & (W.cid[:, None] >= 0) & torch.isfinite(r)[:, None]
        rr = r[:, None].expand_as(hm)[ok]
        ci = W.cid[:, None].expand_as(hm)[ok]
        f = hm[ok]
        A = torch.zeros(C * FD, dtype=torch.float64, device=self.dev).index_add_(0, ci * FD + f, rr)
        mj = W.meas[:FD][f]
        Wc = torch.zeros(C * W.NMD, dtype=torch.float64, device=self.dev).index_add_(0, ci * W.NMD + mj, rr)
        self.red(A); self.red(Wc)
        A = A.view(C, FD); Wc = Wc.view(C, W.NMD)
        S['clA'], S['clW'] = A, Wc                         # per-cluster sums: the rotation stop pools them over subsets
        H = S['H'][:FD]
        return self._cl_var(A, Wc, H, S['den'][W.meas[:FD]])

    def _cl_var(self, A, Wc, H, den_f):
        Sm = A - Wc[:, self.W.meas[:self.W.FD]] * H[None, :]
        return (Sm.square().sum(0) / den_f.clamp_min(1e-300).square()).clamp_min(0)

    @torch.no_grad()
    def pooled_chi2(self, mem):
        """chi2 and rank of the POOLED readout of one rotation (22 Nov, defect A of stage 1a): the weighted counts and the
        per-cluster sums of the last nsub subset readings are added, so the shares and their cluster-robust variance are the
        full pool's (cohort rows that span subsets included); target term or covariance as in state(). This is the statistic
        whose own-mock null reads 0.946 (results/clu93b.json); the sum of the subset chi2s measured each subset's 4x noise."""
        W = self.W
        FD = W.FD; T = W.T[:FD]
        num = sum(v['num'] for v in mem); D = sum(v['den'] for v in mem); rsum = sum(v['rsum'] for v in mem)
        A = sum(v['A'] for v in mem); Wc = sum(v['Wc'] for v in mem)
        den_f = D[W.meas[:FD]]
        H = num / den_f.clamp_min(1e-300)
        var = self._cl_var(A, Wc, H, den_f)
        act = W.tpos(T) & (H > 0)
        if W.cov is not None:
            Sp = dict(H=torch.cat([H, W.T[FD:]]), var=torch.cat([var, torch.zeros(W.T.numel() - FD, dtype=var.dtype, device=var.device)]), kap=1.0)
            L, a, rank = W.whitener(W.T, Sp)
            chi = float((L @ (T - H)[a]).square().sum())
        else:
            fm = (D[W.meas[:FD]] / max(rsum, 1e-300)).clamp_min(1e-300)
            vt = T * (1 - T) / (self.ntgt * fm)
            chi = float(((T - H).square() / (var + vt).clamp_min(1e-300))[act].sum())
            rank = int(act.sum()) - len(torch.unique(W.meas[:FD][act]))
        return chi, rank

    def _rot_entry(self, S, it):
        FD = self.W.FD
        return dict(num=S['H'][:FD] * S['den'][self.W.meas[:FD]], den=S['den'][:self.W.NMD].clone(), rsum=S['rsum'],
                    A=S['clA'], Wc=S['clW'], it=it)

    def discrepancy(self, T, S, it):
        """Discrepancy principle (Tests 80 / 82, now with the target covariance): stop when the DATA rows' chi2 <= tau^2 x their
        rank (rank = active bins minus one per measurement without covariance; the retained rank with it). SC_D93_TAU = 0: off."""
        W = self.W
        if W.tau_d <= 0:
            return False
        FD = W.FD
        y = W.resid(T, S)[:FD]
        sig, act = W._sig_act(T, S)
        a = act[:FD]
        chi = float(((y / sig[:FD].clamp_min(1e-300)) ** 2)[a].sum())
        if W.cov is not None:
            rank = W.whitener(T, S)[2]
        else:
            rank = int(a.sum()) - len(torch.unique(W.meas[:FD][a]))
        hit = chi <= W.tau_d ** 2 * max(rank, 1)
        rot = None
        if self.E93('SC_D93_ROT', '0') == '1' and self.nsub > 1:   # full rotation: the POOLED readout of the last nsub subsets
            assert 'clA' in S, 'SC_D93_ROT=1 needs SC_P93_CLUSTER=cohort (the pooled variance is built from the cluster sums)'
            mem = getattr(self, '_disc_rot', {})
            self._disc_rot = mem
            mem[it % self.nsub] = self._rot_entry(S, it)
            cur = [v for v in mem.values() if it - v['it'] < self.nsub]
            full = len(cur) == self.nsub
            hit, rot = False, dict(subsets=len(cur))
            if full:
                pc, pr = self.pooled_chi2(cur)
                hit = pc <= W.tau_d ** 2 * max(pr, 1)
                rot.update(chi2_pool=pc, rank_pool=pr, ratio=pc / max(pr, 1))
        self.log('discrepancy', step=it, chi2_data=chi, rank=rank, tau=W.tau_d, reached=bool(hit), rotation=rot)
        return hit

    def basis(self, yw):
        """SC_GN_BASIS=split (Test 93): one bin-space vector for the data measurements and one per rule family, so the step's small
        solve can push along the data and repair along the rules at once (a single combined direction mixes the two)."""
        R = self.W.rules
        if self.basis_mode != 'split' or R is None:
            return super().basis(yw)
        W = self.W
        blocks = [list(range(W.NMD))] + [list(range(fa.moff, fa.moff + fa.nmeas)) for fa in R.fams]
        V, used = [], []
        for b in blocks:
            sel = torch.zeros(W.NM, dtype=torch.bool, device=self.dev); sel[b] = True
            v = yw * sel[W.meas]
            if bool((v != 0).any()):
                V.append(v); used.append(b)
        self._blocks = used
        return torch.stack(V)

    def slack_factor(self):
        """Slack continuation (SC_R93_TAU0 > SC_R93_TAU): the rule slack starts at TAU0 and shrinks geometrically to TAU over
        SC_R93_TAUSTEPS accepted steps. With a loose start the solve can move along nearly allowed directions; the tightening then
        repairs what is left through the rule rows' own gradient (zero at the base, so a tight start gives it nothing to work with)."""
        t0, t1 = float(self.E93('SC_R93_TAU0', '0')), float(self.E93('SC_R93_TAU', '0.03'))
        if t0 <= t1:
            return 1.0
        n, N = getattr(self, '_nsteps', 0), max(int(self.E93('SC_R93_TAUSTEPS', '40')), 1)
        return (t0 / t1) ** max(0.0, 1.0 - n / N)

    @torch.no_grad()
    def _weighted(self, S, lp, w0):
        """Stratified pool: per-row ratio r = w0 x clip(exp(lp - lp0)) (w0 = 1 / pool density of the stratum relative to the base),
        and the data shares, their variances and the trust statistics recomputed with it. ESS and the mean log ratio are base-
        weighted, so they read 1 and 0 at the base weights as on an unstratified pool."""
        W = self.W
        valid = torch.isfinite(lp) & torch.isfinite(self.lp0)
        d = torch.where(valid, lp - self.lp0, torch.zeros_like(lp))
        if getattr(W, 'strata_norm', 'pool') == 'state':   # w0 from the stratum counts of THIS state's rows (see Pool93)
            cnt = torch.zeros(128, dtype=torch.float64, device=self.dev).index_add_(0, W.scode, valid.double())
            self.red(cnt)
            w0 = torch.where(cnt[W.scode] > 0, W.pbase[W.scode] * float(cnt.sum()) / cnt[W.scode].clamp_min(1), torch.zeros_like(w0))
            S['w0_state'] = {int(k): float(W.pbase[k] * cnt.sum() / cnt[k]) for k in torch.nonzero(cnt).squeeze(1).tolist()}
        r = S['r'] * w0
        S['w0_rows'] = w0                                  # the base row weights of this state (rule rows' M0 / P0 use them)
        hm = W.h; okh = hm >= 0
        F, NM = W.lam.numel(), W.NM
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=self.dev)
        rr = r[:, None].expand_as(hm)
        num, num2 = z(F).index_add_(0, hm[okh], rr[okh]), z(F).index_add_(0, hm[okh], rr[okh].square())
        wv = torch.where(valid, w0, torch.zeros_like(w0))
        st = torch.stack((r.sum(), wv.sum(), (wv * S['r']).sum(), (wv * S['r'].square()).sum(), (wv * d).sum(), (wv * d.square()).sum()))
        for x in (num, num2, st):
            self.red(x)
        den, den2 = z(NM).index_add_(0, W.meas, num), z(NM).index_add_(0, W.meas, num2)
        H = num / den[W.meas].clamp_min(1e-300)
        var = ((num2 * (1 - 2 * H) + H.square() * den2[W.meas]) / den[W.meas].clamp_min(1e-300).square()).clamp_min(0)
        sw = float(st[1]); m1 = float(st[4]) / max(sw, 1e-300)
        S.update(r=r, H=H, den=den, var=var, rsum=float(st[0]),
                 ess=float(st[2] ** 2 / (st[3] * st[1]).clamp_min(1e-300)), mlr=m1,
                 sdlr=max(float(st[5]) / max(sw, 1e-300) - m1 * m1, 0.0) ** 0.5)
        return S

    def jt(self, v, S, half=None):
        """Raw gradient of sum_f v_f H_f over data features plus sum_f v_f M_f over rule moments (ranks summed). With a target
        covariance the solver's v on data features is L (T - H) / sigma (from resid / sigma^2); the gradient of 1/2 |L (T - H)|^2
        needs L^T L (T - H), so v is mapped by L^T (v sigma) there."""
        W = self.W
        if W.cov is not None:
            L, act, _ = W.whitener(W.T, S)
            sig, _ = W._sig_act(W.T, S)
            vd = torch.zeros(W.FD, dtype=torch.float64, device=self.dev)
            vd[act] = L.T @ (v[act] * sig[act])
            v = torch.cat([vd, v[W.FD:]])
        NM, hm = W.NM, W.h
        okh = hm >= 0
        vbar = torch.zeros(NM, dtype=torch.float64, device=self.dev).index_add_(0, W.meas, v * S['H'])
        mid = W.meas[hm.clamp_min(0)]
        c = torch.where(okh, (v[hm.clamp_min(0)] - vbar[mid]) / S['den'][mid].clamp_min(1e-300), torch.zeros((), dtype=torch.float64, device=self.dev))
        cs = c.sum(1)
        R = W.rules
        if R is not None and 'M' in S:
            cs = cs + R.row_weight(v, S, W.n_rows)
        g = (S['r'] * cs * S['live']).float()
        if half is not None:
            pos = torch.empty(W.n_rows, dtype=torch.long, device=self.dev)
            pos[W.order] = torch.arange(W.n_rows, device=self.dev)
            g = g * (((pos // self.chunk) % 2) == half).float()
        flat = self._backward(g)
        self.red(flat)
        return flat

    @torch.no_grad()
    def response(self, D, theta, S, kinds=None):
        B, Fk, info = super().response(D, theta, S, kinds)
        if self.W.cov is not None:
            L, act, _ = self.W.whitener(self.W.T, S)
            sig, _ = self.W._sig_act(self.W.T, S)
            Bd = torch.zeros(self.W.FD, B.shape[1], dtype=torch.float64, device=self.dev)
            Bd[act] = sig[act][:, None] * (L @ B[act])
            B = torch.cat([Bd, B[self.W.FD:]])
        R = self.W.rules
        if R is not None and 'M' in S:
            rw = S['r'] * self._okall
            B = torch.where(R.rmask[:, None], R.response(self._dl, rw, self.red, S.get('subs')), B)
            sig, act = self.W._sig_act(self.W.T, S)
            if R.has_born():
                B = R._project(B, sig, act)
            if self.E93('SC_R93_DEBIAS', '0') == '1':     # (off by default: toy 22 Nov, the bias hypothesis was FALSIFIED) the same response on two halves of the rows (alternate chunks)
                W = self.W
                pos = torch.empty(W.n_rows, dtype=torch.long, device=self.dev)
                pos[W.order] = torch.arange(W.n_rows, device=self.dev)
                ha = ((pos // self.chunk) % 2 == 0).double()
                Bh = []
                for m_ in (ha, 1.0 - ha):
                    b_ = torch.zeros_like(B)
                    b_[R.rmask] = R.response(self._dl, rw * m_, self.red, S.get('subs'))[R.rmask]
                    Bh.append(R._project(b_, sig, act) if R.has_born() else b_)
                self._Bh = Bh
        return B, Fk, info

    def debias(self, A, Bw, sig, actf):
        """Small-solve matrix with the rule rows' part replaced by the symmetrised cross product of two half-sample responses.
        A measured response B = B_true + noise; sum over thousands of rule bins of (noise / sigma)^2 is a large positive bias in
        B^T B that makes every direction look as if it violated the rules (toy check: thin rule bins froze the solve). The cross
        product of independent halves has no such bias. Projected onto its positive part."""
        R = self.W.rules
        Bh = getattr(self, '_Bh', None)
        if R is None or Bh is None or Bh[0].shape[1] != A.shape[0]:
            return A
        rm = R.rmask
        w = (actf / sig)[rm][:, None]
        Br = Bw[rm]
        Ba, Bb = Bh[0][rm] * w, Bh[1][rm] * w
        Ac = 0.5 * (Ba.T @ Bb + Bb.T @ Ba)
        An = A - Br.T @ Br + Ac
        ev, U = torch.linalg.eigh(0.5 * (An + An.T))
        An = (U * ev.clamp_min(1e-12 * float(ev.abs().max()))) @ U.T
        self._debias_rec = dict(rule_biased=float(torch.trace(Br.T @ Br)), rule_cross=float(torch.trace(Ac)), neg_eig=int((ev < 0).sum()))
        return An

    def augment(self, MG, B, Fk, pinfo, theta, S, sig, act, kinds):
        """Rule-correction directions (SC_R93_KRYLOV = depth, default 3 when rule rows exist; 0 = the plain Test 90 step).
        The step's data direction D1 also changes the rule shares (response b1 = B[:, 0] on the rule rows). D2 = M^-1 J^T (b1 /
        sigma^2 on the rule rows) is the weight direction that moves the rule residual most along that pattern, i.e. the rule rows'
        Gauss-Newton matrix applied to D1. The step's small solve in span{D1, D2, ...} can then cancel the violation that D1
        alone would cause (toy check C5: with D1 alone the Born-lite solve stalls at steps of ~1e-7). Costs per depth: one
        gradient pass on the current subset and one probe set; the joint response is re-measured for all directions."""
        R = self.W.rules
        depth = int(self.E93('SC_R93_KRYLOV', '3'))
        if R is None or depth <= 0:
            return MG, B, Fk, pinfo, kinds
        rm = R.rmask & act
        dirs, kk = [MG], list(kinds)
        b = B[:, 0]
        for d_ in range(depth):
            v = torch.where(rm, b / sig.square().clamp_min(1e-300), torch.zeros_like(b))
            if self.E93('SC_G93_GSTAT', '0') == '1':
                self.log('kry', depth=d_, rule_bins=int(rm.sum()), sig_min=float(sig[rm].min()) if bool(rm.any()) else None,
                         b_max=float(b[rm].abs().max()) if bool(rm.any()) else None, v_max=float(v.abs().max()),
                         v_nonfinite=int((~torch.isfinite(v)).sum()), b_nonfinite=int((~torch.isfinite(b[rm])).sum()))
            if not bool((v != 0).any()):
                break
            # scale (22 Nov, stage 1a diagnostic t93k): v = b / sigma^2 reached 1.8e13 at depth 0 and 9.5e22 at depth 1 on G4
            # (sigma = the rule slack, down to 1.6e-5; b grows with each unnormalised direction), the per-row weights 1.8e21 and the
            # float32 gradient overflowed. Only the span matters to the step's small solve, so v is normalised to max |v| = 1 and
            # each Krylov direction is rescaled to the norm of the step's data direction (SC_R93_KRYLOV_RAW=1: the old scaling).
            raw = self.E93('SC_R93_KRYLOV_RAW', '0') == '1'
            if not raw:
                v = v / v.abs().max().clamp_min(1e-300)
            D2 = self.mi(self.jt(v, S)).double()
            if not bool(torch.isfinite(D2).all()) or float(D2.abs().max()) == 0.0:
                break
            n0 = float(D2.norm())
            for Dp in torch.cat(dirs).double():                   # Gram-Schmidt (Euclidean): the Krylov vectors are nearly
                D2 = D2 - (D2 @ Dp) / (Dp @ Dp).clamp_min(1e-300) * Dp   # collinear (toy: coefficients cancelling at 1e3)
            if float(D2.norm()) < 1e-6 * n0:
                break
            if not raw:
                D2 = D2 * (float(MG[0].double().norm()) / float(D2.norm()))
            dirs.append(D2[None].to(MG.dtype)); kk.append('r%d' % d_)
            if d_ + 1 < depth:
                b = self.response(D2[None], theta, S, ['r%d' % d_])[0][:, 0]
        if len(dirs) == 1:
            return MG, B, Fk, pinfo, kinds
        MGn = torch.cat(dirs)
        B, Fk, pinfo = self.response(MGn, theta, S, kk)
        return MGn, B, Fk, pinfo, kk

    def log(self, kind, **kw):
        if kind == 'step':
            self._nsteps = getattr(self, '_nsteps', 0) + 1
        R, S = getattr(self.W, 'rules', None), getattr(self, '_last_S', None)
        if R is not None and kind == 'step':
            kw['slack_factor'] = self.slack_factor()
        if R is not None and S is not None and 'M' in S and kind in ('start', 'step', 'try', 'monitor', 'monitor_avg', 'watch', 'resume'):
            if 'resid_rule' not in S:
                self.W.resid(self.W.T, S)
            sig, _ = self.W._sig_act(self.W.T, S)
            kw['rule'] = R.report(S, sig.clamp_min(1e-300))
        super().log(kind, **kw)


@torch.no_grad()
def _ratio_stats(g, lp1, lp0):
    ok = torch.isfinite(lp1) & torch.isfinite(lp0)
    d = torch.where(ok, lp1 - lp0, torch.zeros_like(lp0))
    w = torch.exp(g.W.w0log).double() if getattr(g.W, 'w0log', None) is not None else torch.ones_like(d)
    w = torch.where(ok, w, torch.zeros_like(w))
    r = torch.exp(d) * w
    st = torch.stack((r.sum(), r.square().sum(), w.sum(), (w * d.square()).sum(), w.square().sum())); g.red(st)
    sw = float(st[2]); m = float(st[0]) / sw
    n_eff = sw ** 2 / float(st[4])
    se = ((float(st[1]) / sw - m * m) / n_eff) ** 0.5
    return dict(mean_ratio=m, se=se, rows=float(ok.sum()), n_eff=n_eff, rms_log_ratio=(float(st[3]) / sw) ** 0.5)


def gate(g, say):
    """SC_GN_MODE=gate (Test 93 gates, superintendent's rule 22 Nov: a failed gate stops the chain).
    timing   wall time of one forward pass (log p of every pool row) and one gradient pass, per row and per GPU;
    density  on a pool drawn from the base, E_base[p_q / p_base] = 1 for ANY normalised q: q = the base moved along a gradient
             direction (random-sign score sum, the Fisher estimator's direction) by probes giving ~0.03 / 0.1 / 0.3 nats rms per row;
             the mean ratio must be 1 within 3 standard errors + 0.01 (sampler = density, and the pool's parse = generation parse).
    Also the pool rule's damage count. Writes records 'gate_timing', 'gate_density', 'gate_result'."""
    import time as _t
    W = g.W
    g.set_theta(g.theta0); g.sub = None
    t0 = _t.time(); lp0 = g.logp()
    if g.dev.type == 'cuda':
        torch.cuda.synchronize()
    tf = _t.time() - t0
    g.lp0 = lp0
    rej, rinfo = g.pool_rule()
    lp0 = g.lp0                                          # (stratified pools: lp0 - log w0, so the identity reads E[w0 q / p] = 1)
    if rej is not None:
        g.log('pool_rule', **rinfo)
    gen = torch.Generator(device='cpu').manual_seed(9301 + g.rank)
    sg = (torch.randint(0, 2, (W.n_rows,), generator=gen).double() * 2 - 1).to(g.dev)
    t0 = _t.time(); D = g._backward(sg); g.red(D)
    if g.dev.type == 'cuda':
        torch.cuda.synchronize()
    tb = _t.time() - t0
    rows = torch.tensor(float(W.n_rows), dtype=torch.float64, device=g.dev); g.red(rows)
    world = max(int(getattr(W, 'world', 1)), 1)
    g.log('gate_timing', rows_total=float(rows), forward_seconds=tf, backward_seconds=tb,
          forward_rows_per_s_per_gpu=float(rows) / world / max(tf, 1e-9), backward_rows_per_s_per_gpu=float(rows) / world / max(tb, 1e-9))
    D = D.double(); D = D / D.norm()
    out, ok = [], True
    for target in (0.03, 0.1, 0.3):
        e = 1e-3
        for _ in range(6):
            g.set_theta((g.theta0.double() + e * D).float())
            st = _ratio_stats(g, g.logp(), lp0)
            if 0.5 * target <= st['rms_log_ratio'] <= 2 * target:
                break
            e *= target / max(st['rms_log_ratio'], 1e-9)
        good = abs(st['mean_ratio'] - 1) <= 3 * st['se'] + 0.01
        ok &= good
        out.append(dict(target_rms=target, eps=e, **st, passed=bool(good)))
        g.log('gate_density', **out[-1])
    g.set_theta(g.theta0)
    g.log('gate_result', density_passed=bool(ok), damage_per_million=rinfo.get('per_million') if rinfo else None)
    say('GATE93', 'density', 'PASS' if ok else 'FAIL', json.dumps(out))
    return ok


def arm_object(ctx, info, step, extra):
    k = {n: v.detach().cpu().clone() for n, v in ctx.k.state_dict().items()}
    c = {n: v.detach().cpu().clone() for n, v in ctx.c.state_dict().items()}
    # the record goes to the TOP level: contract91.validate refuses unknown contract keys (smoke93 S5, 22 Nov)
    return dict(state=k, final_state=k, step=step, contract=dict(info['contract']), topo_model=c, topo_ema=c,
                t93=extra, g93_src=info.get('path'))


def save_arm(path, ctx, info, step, extra):
    torch.save(arm_object(ctx, info, step, extra), path + '.tmp')
    os.replace(path + '.tmp', path)


def run93(W, E, info, say, out_dir, tag, rank, validate=None):
    os.makedirs(os.path.join(out_dir, 'arms'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'results'), exist_ok=True)
    g = GN93(W, E, say, out_dir, tag)
    W._logp = g.logp
    ctx = W.ctx

    def save_part(hist_, suffix):
        if rank == 0:
            save_arm(os.path.join(out_dir, 'arms', f'{tag}{suffix}_ema.pt'), ctx, info, len(hist_), dict(cfg=g.cfg, hist=hist_))
    g.saver = save_part
    if g.mode == 'gate':
        return gate(g, say)
    t0 = time.time()
    hist = g.run(validate=validate)
    if g.mode == 'rd':
        return hist
    if rank == 0:
        save_arm(os.path.join(out_dir, 'arms', f'{tag}_ema.pt'), ctx, info, len(hist), dict(cfg=g.cfg, hist=hist))
        for kq, flat in getattr(g, 'avg_final', {}).items():
            g.set_theta(flat)
            save_arm(os.path.join(out_dir, 'arms', f'{tag}A{kq}_ema.pt'), ctx, info, len(hist), dict(cfg=g.cfg, hist=hist, avg=kq))
        if getattr(g, 'theta_final', None) is not None:
            g.set_theta(g.theta_final)
        say('DONE', len(hist), hist[-1]['l1'] if hist else float('nan'), round(time.time() - t0, 1))
    return hist
