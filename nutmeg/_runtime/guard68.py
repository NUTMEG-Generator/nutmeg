"""Test 68 training guard (DESIGN68): G1 module-wise clip with a slow reference, G2 detect-and-roll-back. Used by trainsc65.py
behind SC_MCLIP / SC_GUARD; nothing here runs when both are off. Device-agnostic (CPU unit tests: test68.py).

Groups: each top-level child module of the model ('gru', 'phi_flow', ...), parameters directly on the model form 'root'.
Rows of the gradient rings: the groups, then 'total' (the raw total norm of the model) and, with the T block, 'T'.
Per update (no host sync): g = pre-clip norm of each row; r = lower median of the long ring (last `win` stored values,
stored = min(g, k r)); with SC_MCLIP = k > 0 each group's gradient is scaled by min(1, k r / g) once the ring holds `warm`
entries. 'total' and 'T' are never scaled here (the trainer's global / T clips run after, unchanged).
Every `check` updates (one all-reduce of the pending batch NLL, one MAX all-reduce of the statistics, one host read):
(a) median of the last `short` raw g / r > ratio for any row; (b) median of the last `short` all-reduced batch NLL minus the
median of the last `win` > dnll. An alarm opens at the first bad check and closes at the first clean one; `persist`
consecutive bad checks trigger: restore the newest healthy copy (model, Adam, EMA, T, rings), or stop when `gmax`
rollbacks have been used (GuardExhausted). Healthy copies (CPU) every `every` updates while no alarm is open; two kept.
Test 70 additions (source70; both off by default, DESIGN70):
  escalation (SC_GUARD_ESC=1): after a rollback, no new copy is taken for SC_GUARD_ESC_WIN (2,000) updates; a trigger inside that
    window restores the OLDER copy and multiplies the alarmed groups' LR by SC_GUARD_ESC_DAMP (0.5), back to 1 over 1,000 updates
    (alarm on 'total' or (b) only: every group and T; 'role_off': role59).
  health signal (SC_GUARD_HEALTH=1): per update, the median over the batch's group splits of the RMS of the pre-tanh role offset
    (trainer: pret59._grole with M2); all-reduced (mean over ranks) at the checks and pushed into its own slow-reference ring;
    its ratio joins signal (a) as the row 'role_off'.
Test 75 addition (off by default, DESIGN75): SC_GUARD_NEEDB=1 (loss damage required): an alarm episode triggers only when at
  least one of its checks has signal (b). Signal (a) still opens / extends the episode and names the groups, but a gradient
  rise with a falling loss (a density sharpening onto a narrow line: Test 74G) never rolls back on its own."""
import copy as _copy
import json
import time

import torch
import torch.distributed as dist

WARM = 256


class GuardExhausted(RuntimeError):
    pass


def partition(names):
    """Group of each parameter name: its top-level module, or 'root'. Returns (group names in first-seen order, index list)."""
    groups, gid = [], []
    for n in names:
        g = n.split('.')[0] if '.' in n else 'root'
        if g not in groups:
            groups.append(g)
        gid.append(groups.index(g))
    return groups, gid


def lmed(x, dim=-1):
    """Lower median (torch's convention), NaN-free input."""
    return x.median(dim=dim).values


def to_cpu(obj):
    """Deep copy with every tensor cloned to the CPU."""
    if torch.is_tensor(obj):
        return obj.detach().to('cpu', copy=True)
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return _copy.deepcopy(obj)


class Ring:
    """Slow references for `rows` signals: long ring of stored (clipped) values, short ring of raw values."""

    def __init__(self, rows, win, short, k, dev, dtype=torch.float32, warm=WARM):
        self.rows, self.win, self.S, self.k, self.warm = rows, win, short, k, warm
        self.long = torch.zeros(rows, win, device=dev, dtype=dtype)
        self.short = torch.zeros(rows, short, device=dev, dtype=dtype)
        self.n = 0

    def ref(self):
        return lmed(self.long[:, :min(self.n, self.win)])

    def push(self, v):
        """Raw values v (rows,). Returns the threshold k r used for this update (None during the warm-up)."""
        v = v.to(self.long.dtype)
        if self.n >= self.warm:
            thr = self.k * self.ref()
            v = torch.where(torch.isfinite(v), v, thr)
            stored = torch.minimum(v, thr)
        else:
            thr = None
            v = torch.where(torch.isfinite(v), v, torch.zeros_like(v))
            stored = v
        self.long[:, self.n % self.win] = stored
        self.short[:, self.n % self.S] = v
        self.n += 1
        return thr

    def ratio(self):
        """Short median / reference per row (0 before the warm-up or where the reference is 0)."""
        if self.n < self.warm:
            return torch.zeros(self.rows, device=self.long.device, dtype=self.long.dtype)
        r = self.ref()
        s = lmed(self.short[:, :min(self.n, self.S)])
        return torch.where(r > 0, s / torch.where(r > 0, r, torch.ones_like(r)), torch.zeros_like(r))

    def state(self):
        return dict(long=self.long.detach().cpu().clone(), short=self.short.detach().cpu().clone(), n=self.n)

    def load(self, st):
        if tuple(st['long'].shape) != tuple(self.long.shape) or tuple(st['short'].shape) != tuple(self.short.shape):
            return False
        self.long.copy_(st['long'].to(self.long.device, self.long.dtype))
        self.short.copy_(st['short'].to(self.short.device, self.short.dtype))
        self.n = int(st['n'])
        return True


class LossRing:
    """All-reduced batch NLL per update: per-rank (num, den) pending until the next flush, then long / short rings."""

    def __init__(self, win, short, check, dev, warm=WARM):
        self.win, self.S, self.warm = win, short, warm
        self.pend = torch.zeros(check, 2, dtype=torch.float64, device=dev)
        self.p = 0
        self.long = torch.full((win,), float('nan'), dtype=torch.float64, device=dev)
        self.short = torch.full((short,), float('nan'), dtype=torch.float64, device=dev)
        self.n = 0

    def add(self, num, den):
        if self.p >= len(self.pend):                       # more updates than slots between flushes: grow (never in the trainer)
            self.pend = torch.cat((self.pend, torch.zeros_like(self.pend)))
        self.pend[self.p, 0] = num
        self.pend[self.p, 1] = den
        self.p += 1

    def flush(self, ddp):
        if self.p == 0:
            return
        buf = self.pend[:self.p].clone()
        if ddp:
            dist.all_reduce(buf)
        v = torch.where(buf[:, 1] > 0, buf[:, 0] / buf[:, 1].clamp_min(1e-30), torch.full_like(buf[:, 0], float('nan')))
        i = self.n + torch.arange(self.p, device=v.device)
        self.long[i % self.win] = v
        self.short[i % self.S] = v
        self.n += self.p
        self.p = 0

    def dnll(self):
        if self.n < self.warm:
            return torch.full((), float('-inf'), dtype=torch.float64, device=self.long.device)
        d = self.short.nanmedian() - self.long[:min(self.n, self.win)].nanmedian()
        return torch.where(torch.isfinite(d), d, torch.full_like(d, float('-inf')))

    def medians(self):
        return float(self.short.nanmedian()), float(self.long[:min(self.n, self.win)].nanmedian())

    def state(self):
        assert self.p == 0, 'flush before saving'
        return dict(long=self.long.detach().cpu().clone(), short=self.short.detach().cpu().clone(), n=self.n)

    def load(self, st):
        if tuple(st['long'].shape) != tuple(self.long.shape) or tuple(st['short'].shape) != tuple(self.short.shape):
            return False
        self.long.copy_(st['long'].to(self.long.device))
        self.short.copy_(st['short'].to(self.short.device))
        self.n, self.p = int(st['n']), 0
        return True


def env_settings(E):
    """The guard switches (trainer environment getter E) with DESIGN68's defaults."""
    fa = [int(x) for x in E('SC_GUARD_FORCE_AT', '').replace(':', ',').split(',') if x.strip()]
    return dict(mclip=float(E('SC_MCLIP', '0')), win=int(E('SC_MCLIP_WIN', '2048')), guard=E('SC_GUARD', '0') == '1',
                every=int(E('SC_GUARD_EVERY', '1000')), check=int(E('SC_GUARD_CHECK', '50')),
                ratio=float(E('SC_GUARD_RATIO', '5')), dnll=float(E('SC_GUARD_DNLL', '0.15')),
                persist=int(E('SC_GUARD_PERSIST', '4')), damp=float(E('SC_GUARD_DAMP', '1')),
                gmax=int(E('SC_GUARD_MAX', '6')), force_at=fa, seed=E('SC_GUARD_SEED', ''), start=int(E('SC_GUARD_START', '0')),
                esc=E('SC_GUARD_ESC', '0') == '1', esc_win=int(E('SC_GUARD_ESC_WIN', '2000')),
                esc_damp=float(E('SC_GUARD_ESC_DAMP', '0.5')), health=E('SC_GUARD_HEALTH', '0') == '1',
                needb=E('SC_GUARD_NEEDB', '0') == '1')


class Guard:
    """names: parameter names aligned with the trainer's `params` list. Settings as env_settings (dnll <= 0: signal (b) off,
    ratio <= 0: signal (a) off). with_t: rows for the T block's norm. log: rank-0 printer (or None)."""

    def __init__(self, names, *, dev, mclip=0.0, win=2048, guard=False, every=1000, check=50, ratio=5.0, dnll=0.15,
                 persist=4, damp=1.0, gmax=6, force_at=(), seed='', start=0, with_t=False, ddp=False, short=64, damp_len=1000,
                 dtype=torch.float32, log=None, rec=None, esc=False, esc_win=2000, esc_damp=0.5, health=False, needb=False):
        self.names = list(names)
        self.groups, gid = partition(self.names)
        self.gid = gid
        self.G = len(self.groups)
        self.dev, self.mclip, self.on = dev, float(mclip), bool(guard)
        self.k = self.mclip if self.mclip > 0 else 3.0          # reference clipping constant (G2 without G1: k = 3)
        self.every, self.C, self.R, self.D, self.P = int(every), int(check), float(ratio), float(dnll), int(persist)
        self.damp, self.damp_len, self.gmax = float(damp), int(damp_len), int(gmax)
        self.force_at, self.forced_done = sorted(int(x) for x in force_at), set()
        self.seed, self.with_t, self.ddp = seed, bool(with_t), bool(ddp)
        self.start = int(start)                                    # SC_GUARD_START: alarms only once the ring holds this many
        self.rows = self.groups + ['total']
        self.ring = Ring(self.G + 1, win, short, self.k, dev, dtype)
        self.tring = Ring(1, win, short, self.k, dev, dtype) if with_t else None
        self.loss = LossRing(win, short, self.C, dev) if self.on else None
        self.alarm, self.alarm_open, self.rollbacks, self.events = 0, None, 0, []
        self.needb, self.alarm_b = bool(needb), False             # Test 75: SC_GUARD_NEEDB; alarm_b = episode has had (b)
        self.copies = []                                           # [(step, state)] newest last, at most 2
        self.damp_state = None                                     # (start step, group indices, T damped)
        self.log, self.rec = log, rec                              # rec: rank-0 per-check file (or None)
        self.last = None
        self.checks = 0
        self._gidt = {}                                            # device index tensors per set of parameters with gradients
        self.esc, self.esc_win, self.esc_damp = bool(esc), int(esc_win), float(esc_damp)   # Test 70 escalation
        self.last_rb = None                                        # step of the last rollback
        self.hring = Ring(1, win, short, self.k, dev, dtype) if health else None             # Test 70 health signal
        self.hpend = torch.zeros(self.C, 2, dtype=torch.float64, device=dev) if health else None
        self.hp = 0

    # ------------------------------------------------------------------ per update (device only)
    def clip(self, params):
        """Group norms of the current gradients, ring push, G1 scaling (SC_MCLIP > 0). Returns the raw total norm."""
        idx = [i for i, p in enumerate(params) if p.grad is not None]
        grads = [params[i].grad for i in idx]
        pn = torch.stack(torch._foreach_norm(grads)).to(self.ring.long.dtype)
        key = tuple(idx)
        if key not in self._gidt:                              # built once (a host-to-device copy syncs)
            self._gidt[key] = torch.tensor([self.gid[i] for i in idx], device=pn.device)
        gsq = torch.zeros(self.G, device=pn.device, dtype=pn.dtype).index_add_(0, self._gidt[key], pn * pn)
        g = gsq.sqrt()
        tot = gsq.sum().sqrt()
        thr = self.ring.push(torch.cat((g, tot[None])))
        if self.mclip > 0 and thr is not None:
            sc = torch.where(thr[:self.G] > 0, torch.clamp(thr[:self.G] / (g + 1e-6), max=1.0), torch.ones_like(g))
            sc = sc.to(grads[0].dtype)
            by = {}
            for j, i in enumerate(idx):
                by.setdefault(self.gid[i], []).append(grads[j])
            for k_, gl in by.items():
                torch._foreach_mul_(gl, sc[k_])
        return tot

    def push_t(self, tgn):
        if self.tring is not None:
            self.tring.push(tgn.reshape(1))

    def add_nll(self, num, den):
        if self.loss is not None:
            self.loss.add(num, den)

    def add_health(self, v):
        """Test 70: this rank's per-update health value (device scalar; non-finite = no group split in the batch)."""
        if self.hring is None:
            return
        if self.hp >= len(self.hpend):
            self.hpend = torch.cat((self.hpend, torch.zeros_like(self.hpend)))
        fin = torch.isfinite(v)
        self.hpend[self.hp, 0] = torch.where(fin, v.double(), torch.zeros_like(v, dtype=torch.float64))
        self.hpend[self.hp, 1] = fin.double()
        self.hp += 1

    def flush(self):
        if self.loss is not None:
            self.loss.flush(self.ddp)
        if self.hring is not None and self.hp:
            buf = self.hpend[:self.hp].clone()
            if self.ddp:
                dist.all_reduce(buf)
            v = torch.where(buf[:, 1] > 0, buf[:, 0] / buf[:, 1].clamp_min(1), torch.full_like(buf[:, 0], float('nan')))
            for i in range(self.hp):
                self.hring.push(v[i:i + 1])
            self.hp = 0

    # ------------------------------------------------------------------ checks (one sync)
    def stats(self):
        """[ratios of the rows (+ T), dnll] identical on every rank (MAX all-reduce), as a host list."""
        self.flush()
        parts = [self.ring.ratio().double()]
        if self.tring is not None:
            parts.append(self.tring.ratio().double())
        if self.hring is not None:
            parts.append(self.hring.ratio().double())
        parts.append(self.loss.dnll().reshape(1) if self.loss is not None else torch.full((1,), float('-inf'), dtype=torch.float64,
                                                                                           device=self.ring.long.device))
        v = torch.cat(parts)
        if self.ddp:
            dist.all_reduce(v, op=dist.ReduceOp.MAX)
        return v.tolist()

    def check(self, step):
        """At step % C == 0. Returns 'trigger', 'exhausted' or None; the decision is identical on every rank."""
        if not self.on:
            return None
        v = self.stats()
        self.checks += 1
        rows = self.rows + (['T'] if self.tring is not None else []) + (['role_off'] if self.hring is not None else [])
        rat, dn = dict(zip(rows, v[:-1])), v[-1]
        active = self.ring.n >= self.start                        # before: statistics logged, no alarm (forced still acts)
        bad_a = [r for r, x in rat.items() if active and self.R > 0 and x > self.R]
        bad_b = active and self.D > 0 and dn > self.D
        forced = [f for f in self.force_at if f <= step and f not in self.forced_done]
        bad = bool(bad_a or bad_b)
        if bad:
            if self.alarm == 0:
                self.alarm_open, self.alarm_b = step, False
            self.alarm += 1
            self.alarm_b = self.alarm_b or bool(bad_b)
        else:
            self.alarm, self.alarm_open, self.alarm_b = 0, None, False
        trig = bool(forced) or (self.alarm >= self.P and (self.alarm_b or not self.needb))
        sig = ('forced' if forced else '') + ('a' if bad_a else '') + ('b' if bad_b else '')
        top = max(rat, key=rat.get)
        self.last = dict(step=step, alarm=self.alarm, bad=bad, sig=sig, dnll=dn, top=top, top_ratio=rat[top], groups=bad_a)
        if self.rec is not None:
            s_, l_ = self.loss.medians() if self.loss is not None else (None, None)
            self.rec.write(json.dumps(dict(step=step, alarm=self.alarm, sig=sig, dnll=dn, nll_short=s_, nll_long=l_,
                                           ratio={k: round(x, 4) for k, x in rat.items()},
                                           short={k: round(x, 4) for k, x in zip(rows, self.short_values())},
                                           ref={k: round(x, 4) for k, x in zip(rows, self.ref_values())})) + '\n')
            self.rec.flush()
        if not trig:
            return None
        self.forced_done.update(forced)
        if self.rollbacks >= self.gmax or not self.copies:
            return 'exhausted'
        return 'trigger'

    def short_values(self):
        s = lmed(self.ring.short[:, :min(self.ring.n, self.ring.S)]).tolist() if self.ring.n else [0.0] * (self.G + 1)
        if self.tring is not None:
            s += lmed(self.tring.short[:, :min(self.tring.n, self.tring.S)]).tolist() if self.tring.n else [0.0]
        if self.hring is not None:
            s += lmed(self.hring.short[:, :min(self.hring.n, self.hring.S)]).tolist() if self.hring.n else [0.0]
        return s

    def ref_values(self):
        r = self.ring.ref().tolist() if self.ring.n else [0.0] * (self.G + 1)
        if self.tring is not None:
            r += self.tring.ref().tolist() if self.tring.n else [0.0]
        if self.hring is not None:
            r += self.hring.ref().tolist() if self.hring.n else [0.0]
        return r

    # ------------------------------------------------------------------ healthy copies and rollback
    def copy_due(self, step):
        frozen = self.esc and self.last_rb is not None and step - self.last_rb < self.esc_win     # Test 70: keep the older copy
        return self.on and self.alarm == 0 and step % self.every == 0 and not (self.copies and self.copies[-1][0] == step) and not frozen

    def rings_state(self):
        st = dict(ring=self.ring.state(), tring=self.tring.state() if self.tring is not None else None,
                  loss=self.loss.state() if self.loss is not None else None)
        if self.hring is not None:
            st['hring'] = self.hring.state()
        return st

    def load_rings(self, st):
        ok = self.ring.load(st['ring'])
        if self.tring is not None and st.get('tring') is not None:
            ok = self.tring.load(st['tring']) and ok
        if self.loss is not None and st.get('loss') is not None:
            ok = self.loss.load(st['loss']) and ok
        if self.hring is not None and st.get('hring') is not None:
            ok = self.hring.load(st['hring']) and ok
        return ok

    def take_copy(self, step, parts):
        """parts: trainer state (capture_parts). The copy is a snapshot-format dict on the CPU plus the guard rings."""
        t0 = time.time()
        self.flush()
        st = capture(parts)
        st['guard_rings'] = self.rings_state()
        self.copies.append((step, st))
        self.copies = self.copies[-2:]
        self._say('GUARD_COPY', dict(step=step, copies=[s for s, _ in self.copies], secs=round(time.time() - t0, 3)))

    def seed_copy(self, path, parts):
        """SC_GUARD_SEED: the first healthy copy from a snapshot / resume file (model, opt, ema, T; rings if present)."""
        R = torch.load(path, map_location='cpu', weights_only=False)
        st = dict(model=R['model'], opt=R['opt'], ema=R.get('ema'), ema_n=R.get('ema_n', R['step']),
                  topo_model=R.get('topo_model'), topo_opt=R.get('topo_opt'), topo_ema_list=R.get('topo_ema_list'),
                  clip68=R.get('clip68'), guard_rings=(R.get('guard68') or {}).get('rings'))
        miss = [k for k in ('topo_model', 'topo_opt') if parts.get('tmdl') is not None and st[k] is None]
        assert not miss, f'SC_GUARD_SEED {path}: T block state missing ({miss})'
        self.copies = [(int(R['step']), st)]
        self._say('GUARD_SEED', dict(path=path, step=int(R['step']), rings=st['guard_rings'] is not None, clip68=st['clip68'] is not None))

    def trigger(self, step, parts):
        """Restore the newest healthy copy into the trainer's objects. Returns the scalars the trainer rebinds."""
        t0 = time.time()
        escalate = self.esc and self.last_rb is not None and step - self.last_rb <= self.esc_win and len(self.copies) > 1
        cstep, st = self.copies[0] if escalate else self.copies[-1]
        out = restore(st, parts)
        if st.get('guard_rings') is not None:
            self.load_rings(st['guard_rings'])
        else:                                               # a seed copy without guard rings: restart the rings (warm-up)
            self.ring.n = 0
            if self.tring is not None:
                self.tring.n = 0
            if self.loss is not None:
                self.loss.n, self.loss.p = 0, 0
                self.loss.long.fill_(float('nan')); self.loss.short.fill_(float('nan'))
            if self.hring is not None:
                self.hring.n, self.hp = 0, 0
        t1 = time.time()
        ver = verify(st, parts)
        self.rollbacks += 1
        L = self.last or {}
        damped = None
        fac = self.esc_damp if escalate else self.damp
        if fac < 1.0:
            al = [('role59' if g == 'role_off' else g) for g in L.get('groups', [])]
            gi = [self.groups.index(g) for g in al if g in self.groups]
            t_on = 'T' in al
            if not gi and not t_on:                         # signal b / total / forced: every group and T
                gi, t_on = list(range(self.G)), self.tring is not None
            self.damp_state = (step, gi, t_on, fac)
            damped = [self.groups[i] for i in gi] + (['T'] if t_on else [])
        self.last_rb = step
        ev = dict(step=step, restored=cstep, signal=L.get('sig'), groups=L.get('groups'), top=L.get('top'),
                  ratio=L.get('top_ratio'), dnll=L.get('dnll'), alarm_open=self.alarm_open, rollbacks=self.rollbacks,
                  damped=damped, damp=fac if damped else None, escalated=bool(escalate), verify=ver, restore_secs=round(t1 - t0, 3), verify_secs=round(time.time() - t1, 3))
        self.events.append(ev)
        self._say('GUARD', ev)
        self.alarm, self.alarm_open, self.alarm_b = 0, None, False
        return out

    def exhausted(self, step):
        L = self.last or {}
        ev = dict(step=step, reason='no healthy copy' if not self.copies else f'{self.gmax} rollbacks used', signal=L.get('sig'),
                  groups=L.get('groups'), top=L.get('top'), ratio=L.get('top_ratio'), dnll=L.get('dnll'), rollbacks=self.rollbacks)
        self.events.append(dict(ev, exhausted=True))
        self._say('GUARD_EXHAUSTED', ev)
        return ev

    # ------------------------------------------------------------------ SC_GUARD_DAMP (LR multiplier, linear back to 1)
    def mult(self, step):
        if self.damp_state is None:
            return 1.0
        s0 = self.damp_state[0]
        f0 = self.damp_state[3] if len(self.damp_state) > 3 else self.damp
        m = f0 + (1.0 - f0) * min(1.0, (step - s0) / max(self.damp_len, 1))
        if m >= 1.0:
            self.damp_state = None
            return 1.0
        return m

    def pre_step(self, step, params):
        """Before opt.step: copies of the damped groups' parameters (None when no damping is active)."""
        if self.damp_state is None or not self.damp_state[1]:
            return None
        m = self.mult(step)
        if m >= 1.0:
            return None
        sel = [p for p, g in zip(params, self.gid) if g in set(self.damp_state[1])]
        return (m, sel, [p.detach().clone() for p in sel])

    @staticmethod
    def post_step(ctx):
        """After opt.step: p = p_old + m (p_new - p_old), i.e. the step taken at LR x m."""
        if ctx is None:
            return
        m, sel, old = ctx
        with torch.no_grad():
            torch._foreach_lerp_([p.data for p in sel], old, 1.0 - m)

    def t_mult(self, step):
        return self.mult(step) if (self.damp_state is not None and self.damp_state[2]) else 1.0

    # ------------------------------------------------------------------ resume state and record
    def state(self, with_copies=False):
        """Rank 0 only: no collective here (call flush() on every rank first)."""
        st = dict(version=1, groups=self.groups, rows=self.rows, with_t=self.with_t, k=self.k, rings=self.rings_state(),
                  alarm=self.alarm, alarm_open=self.alarm_open, rollbacks=self.rollbacks, events=list(self.events),
                  damp_state=self.damp_state, forced_done=sorted(self.forced_done), checks=self.checks, last_rb=self.last_rb,
                  health=self.hring is not None, esc=self.esc, alarm_b=self.alarm_b)
        if with_copies:
            st['copies'] = self.copies
        return st

    def load_state(self, st):
        if st is None:
            return 'none'
        if st.get('groups') != self.groups or bool(st.get('with_t')) != self.with_t or bool(st.get('health')) != (self.hring is not None):
            self._say('GUARD_STATE_MISMATCH', dict(saved=st.get('groups'), now=self.groups, with_t=st.get('with_t')))
            return 'mismatch'
        ok = self.load_rings(st['rings'])
        self.alarm, self.alarm_open, self.rollbacks = st['alarm'], st['alarm_open'], st['rollbacks']
        self.events, self.damp_state = list(st['events']), st['damp_state']
        self.forced_done, self.checks = set(st.get('forced_done', [])), st.get('checks', 0)
        self.last_rb = st.get('last_rb')
        self.alarm_b = bool(st.get('alarm_b', False))
        if st.get('copies'):
            self.copies = list(st['copies'])
        return 'loaded' if ok else 'rings mismatch'

    def summary(self):
        return dict(settings=dict(mclip=self.mclip, k=self.k, win=self.ring.win, guard=self.on, every=self.every, check=self.C, start=self.start,
                                  ratio=self.R, dnll=self.D, persist=self.P, damp=self.damp, gmax=self.gmax,
                                  force_at=self.force_at, seed=self.seed, esc=self.esc, esc_win=self.esc_win, esc_damp=self.esc_damp,
                                  health=self.hring is not None, needb=self.needb),
                    groups=self.groups, checks=self.checks, rollbacks=self.rollbacks, events=self.events)

    def _say(self, key, d):
        if self.log is not None:
            self.log(key, json.dumps(d, default=str))


# ---------------------------------------------------------------------- trainer state: capture / restore / verify
def capture(parts):
    """parts: dict(mdl, opt, ema, ema_n, tmdl, topt, tema, clip_ring, clip_k, tring, tclip_k). Snapshot-format CPU dict."""
    st = dict(model=to_cpu(parts['mdl'].state_dict()), opt=to_cpu(parts['opt'].state_dict()),
              ema=[t.detach().cpu().clone() for t in parts['ema']] if parts.get('ema') is not None else None,
              ema_n=parts.get('ema_n'))
    if parts.get('tmdl') is not None:
        st.update(topo_model=to_cpu(parts['tmdl'].state_dict()), topo_opt=to_cpu(parts['topt'].state_dict()),
                  topo_ema_list=[t.detach().cpu().clone() for t in parts['tema']] if parts.get('tema') is not None else None)
    st['clip68'] = clip_state(parts)
    return st


def clip_state(parts):
    """G0: the trainer's adaptive-clip rings (global and T)."""
    cr, tr = parts.get('clip_ring'), parts.get('tring')
    return dict(clip_ring=cr.detach().cpu().clone() if cr is not None else None, clip_k=parts.get('clip_k', 0),
                tring=tr.detach().cpu().clone() if tr is not None else None, tclip_k=parts.get('tclip_k', 0))


def load_clip(c68, parts):
    """G0 load: copies the rings in place when the shapes agree. Returns (clip_k, tclip_k, what was loaded)."""
    ck, tk, got = parts.get('clip_k', 0), parts.get('tclip_k', 0), []
    if c68 is None:
        return ck, tk, got
    cr, tr = parts.get('clip_ring'), parts.get('tring')
    if cr is not None and c68.get('clip_ring') is not None and tuple(c68['clip_ring'].shape) == tuple(cr.shape):
        cr.copy_(c68['clip_ring'].to(cr.device)); ck = int(c68['clip_k']); got.append('clip_ring')
    if tr is not None and c68.get('tring') is not None and tuple(c68['tring'].shape) == tuple(tr.shape):
        tr.copy_(c68['tring'].to(tr.device)); tk = int(c68['tclip_k']); got.append('tring')
    return ck, tk, got


def restore(st, parts):
    """Copy st into the live objects (model / T in place; optimisers by load_state_dict; EMA lists in place)."""
    with torch.no_grad():
        parts['mdl'].load_state_dict(st['model'])
        parts['opt'].load_state_dict(st['opt'])
        if parts.get('ema') is not None and st.get('ema') is not None:
            for t, s in zip(parts['ema'], st['ema']):
                t.copy_(s.to(t.device))
        if parts.get('tmdl') is not None:
            parts['tmdl'].load_state_dict(st['topo_model'])
            parts['topt'].load_state_dict(st['topo_opt'])
            if parts.get('tema') is not None and st.get('topo_ema_list') is not None:
                for t, s in zip(parts['tema'], st['topo_ema_list']):
                    t.copy_(s.to(t.device))
    ck, tk, got = load_clip(st.get('clip68'), parts)
    return dict(ema_n=st.get('ema_n') if st.get('ema_n') is not None else parts.get('ema_n'), clip_k=ck, tclip_k=tk, clip68=got)


def _flat(obj, pre=''):
    """name -> tensor for every tensor in a nested dict / list."""
    out = {}
    if torch.is_tensor(obj):
        out[pre] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flat(v, f'{pre}/{k}'))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_flat(v, f'{pre}/{i}'))
    return out


def _teq(x, y):
    """Bitwise equality, NaN equal to NaN."""
    if x.is_floating_point() and y.is_floating_point() and x.shape == y.shape and x.dtype == y.dtype:
        return torch.equal(x.isnan(), y.isnan()) and torch.equal(x.nan_to_num(), y.nan_to_num())
    return torch.equal(x, y)


def _cmp(live, saved):
    a, b = _flat(live), _flat(saved)
    if set(a) != set(b):
        return dict(equal=False, keys_differ=sorted(set(a) ^ set(b))[:5], n=len(a))
    eq = all(_teq(a[k].detach().cpu(), b[k].detach().cpu()) for k in a)
    cs = sum(float(a[k].detach().double().sum()) for k in a if a[k].is_floating_point())
    cs0 = sum(float(b[k].double().sum()) for k in b if b[k].is_floating_point())
    return dict(equal=eq, n=len(a), checksum_live=cs, checksum_copy=cs0)


def verify(st, parts):
    """Bitwise comparison of the live state with the copy, per component (model, Adam, EMA, T, T Adam, T EMA, clip rings)."""
    r = dict(model=_cmp(parts['mdl'].state_dict(), st['model']), opt=_cmp(parts['opt'].state_dict()['state'], st['opt']['state']))
    if parts.get('ema') is not None and st.get('ema') is not None:
        r['ema'] = _cmp(list(parts['ema']), st['ema'])
    if parts.get('tmdl') is not None:
        r['topo_model'] = _cmp(parts['tmdl'].state_dict(), st['topo_model'])
        r['topo_opt'] = _cmp(parts['topt'].state_dict()['state'], st['topo_opt']['state'])
        if parts.get('tema') is not None and st.get('topo_ema_list') is not None:
            r['topo_ema'] = _cmp(list(parts['tema']), st['topo_ema_list'])
    c68 = st.get('clip68') or {}
    for k in ('clip_ring', 'tring'):
        if parts.get(k) is not None and c68.get(k) is not None:
            r[k] = dict(equal=bool(_teq(parts[k].detach().cpu(), c68[k])))
    r['all_equal'] = all(v['equal'] for v in r.values() if isinstance(v, dict))
    return r
