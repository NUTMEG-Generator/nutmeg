"""Test 90: anchor-strength knob and weight prior for the Test 77 closed histogram loop (trainer switches SC_W90_*).

Background. The Test 77 loop (w77.py, SC_W77_MODE=loop) trains on a bank with per-row weight exp(sum_m lam[h_m]) / norm. Written
as 1 + (exp(.) - 1), the "1" is ordinary likelihood on the bank (it pulls the model back to the bank's law for every event,
measured or not: the ANCHOR) and the rest is the pull of the data. Test 90 puts a factor on the anchor and lets the data pull
be proportional to the current residual instead of an accumulated multiplier.

Active only with SC_W90=1 (and SC_W77_MODE=loop: the readout machinery of w77 is reused unchanged). Without SC_W90 the
original w77 object is returned, so Test 77-80 arms run bitwise as before.

Per-row weight (float64), h = row field h77 [B, NM] (feature column per measurement, -1 = outside the measurement):

    w(x) = alpha + sum_m [ b[h_m(x)] - bbar[m] ]          over the measurements m that contain x
    b[f]    = expm1(clamp(lam_eff[f], +-clip))
    bbar[m] = sum_{f in m} H[f] b[f]                       (H = the model's current shares from the readout)
    lam_eff = KP * ctrl + lam_I,   ctrl = clamp(deadbanded (log T - log H), +-dmax),   lam_I += KI * gamma * ctrl

  * alpha (SC_W90_ALPHA): anchor strength. 1 = full likelihood on every bank row; 0 = no likelihood on rows the data say
    nothing about (rows outside every measurement get weight exactly 0).
  * The data pull is centred per measurement with the model's own shares, so a shape-only measurement puts no net pressure on
    the probability of its selection (the gauge that drifted in Test 81).
  * KP (SC_W90_KP): proportional part, recomputed at every readout; it vanishes when the residual is inside the deadband, so
    with alpha = 0 the fit is stationary once the rows are matched. KI (SC_W90_KI): integral part = the Test 77 controller
    (needed when alpha > 0, where a constant pull must hold the model against the anchor). If the readout's ESS gate fails, the
    proportional part is set to zero for that interval (no blind push).
  * SC_W90_LAM0=1 keeps lam from the SC_W77_LAMBDA file as the start of lam_I; default: lam_I starts at 0 (no pre-solved tilt;
    the file then only supplies the measurement map and the targets).

Weight prior (SC_W90_L2 = rho > 0): decoupled pull to the base weights before each optimiser step,
    p <- p + lr_group * rho * (p0 - p),
for K and C (p0 = the weights at the start of the fine-tune). It balances an Adam step of size ~lr when |p - p0| ~ 1 / rho,
so 1 / rho is the scale of the largest displacement a single weight can hold. Not folded into Adam's gradient on purpose
(Adam would rescale it). Displacements |theta - theta0| are logged at every readout whether or not rho > 0.

Stated approximations: (i) weights are evaluated on the bank's rows, which follow the BASE law; as the model moves away the
gradient is that of the base-law expectation, not the model's (bank refresh is a later step of Test 90); (ii) the readout is
the truncated density ratio of w77 and cannot see events outside the base's support; (iii) with alpha = 1, KP = 0, KI = 1 the
weight is NOT w77's: it agrees to first order in lam only after each measurement's mean tilt sum_f H[f] lam[f] is removed.
w77 lets that mean change the probability of the selection (through its global norm; the level of a shape-only row is a
gauge the data do not fix), w90 removes it. The alpha = 1 reference arm is therefore run with the unmodified w77 (SC_W90
unset)."""
# ---------------------------------------------------------------------------------------------------------------------------
# 18 Nov 2026, after the first scan (DF_HF_r20 diverged within 100 updates and was killed by the guard rule): the pull above is
# computed at a readout and then FROZEN for SC_W77_EVERY updates. A loss that sees the model only through bin shares has no
# stationary point for a frozen pull (Test 77's positive weights do: weighted maximum likelihood on the bank, optimum = bank x
# weights, which is the anchor). The frozen form is kept only for the record; do not use it with alpha < 1.
#
# SC_W90_TRACK=1: share-tracking pull, alpha = 0. At EVERY update, for the rows of the batch:
#   * log p0 of each row from the BASE weights (the live modules evaluated with the stored base tensors swapped in, same mode
#     and same compiled function as the training forward, no gradient), log p from the live weights (K's NLL of the training
#     forward, C's NLL without gradient); r = exp(clamp(log p - log p0, +-SC_W77_LRCLIP));
#   * A[f] <- beta A[f] + sum_i r_i [h_i = f]  (all ranks reduced; beta = 1 - 1 / SC_W90_WIN): the model's CURRENT shares
#     H = A[f] / sum_{f' in m(f)} A[f'] with the importance-sampling noise sigma_f from the matching sums of r^2;
#   * ctrl = clamp(deadbanded (log T - log H), +-dmax), zero while the windowed ESS fraction is below SC_W77_ESSMIN;
#   * row weight w_i = r_i * sum_m (b[h_im] - bbar[m]),  b = expm1(KP ctrl),  bbar[m] = sum_f H_f b_f.
# This is, up to the per-measurement factor 1 / P(m), the gradient of sum_m sum_f T_f log H_f(theta): bounded, stationary
# where the shares match, and blind to how much probability lies outside the measurements. The restoring force for directions
# the data do not constrain is the weight prior (SC_W90_L2): without it sampling noise makes them drift (toy check).
# The readout of w77 is kept as a monitor (it no longer sets the pull). Per-update records: results/track90_<TAG>.jsonl.
# ---------------------------------------------------------------------------------------------------------------------------
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist

import w77


def from_env(E, **kw):
    if E('SC_SF90', ''):                                     # Test 90 score-feature tilt: the Test 77 loop with a score part (sf90.py)
        assert E('SC_W77_MODE', '') == 'loop', 'SC_SF90 needs SC_W77_MODE=loop (readout rows, targets)'
        import sf90
        return sf90.WSF(E, **kw)
    if E('SC_W90', '0') != '1':
        return w77.from_env(E, **kw)
    assert E('SC_W77_MODE', '') == 'loop', 'SC_W90=1 needs SC_W77_MODE=loop (readout rows, targets)'
    return W90(E, **kw)


class W90(w77.W77):
    def __init__(self, E, **kw):
        super().__init__('loop', E, **kw)
        self._init90(E, mdl=kw.get('mdl'), tmdl=kw.get('tmdl'), out_dir=kw.get('out_dir'), tag=kw.get('tag'))

    def _init90(self, E, mdl=None, tmdl=None, out_dir=None, tag=None):
        self.alpha = float(E('SC_W90_ALPHA', '1'))
        self.kp = float(E('SC_W90_KP', '1'))
        self.ki = float(E('SC_W90_KI', '0'))
        self.l2 = float(E('SC_W90_L2', '0'))
        self.lam0_kept = E('SC_W90_LAM0', '0') == '1'
        if not self.lam0_kept:
            self.lam.zero_()
        F = self.lam.numel()
        self.b = torch.zeros(F, dtype=torch.float64, device=self.lam.device)
        self.bbar = torch.zeros(self.NM, dtype=torch.float64, device=self.lam.device)
        self.p0, self.groups90 = {}, {}
        for name, mod in (('k', mdl), ('c', tmdl)):
            if mod is not None:
                ps = [p for p in mod.parameters()]
                self.groups90[name] = ps
                for p in ps:
                    self.p0[id(p)] = p.detach().clone()
        self.track = E('SC_W90_TRACK', '0') == '1'
        self.win = float(E('SC_W90_WIN', '50'))
        self.A = torch.zeros(F, dtype=torch.float64, device=self.lam.device)
        self.A2 = torch.zeros(F, dtype=torch.float64, device=self.lam.device)
        self.S = torch.zeros(3, dtype=torch.float64, device=self.lam.device)        # windowed sum r, sum r^2, valid rows
        self._lp0, self._live, self.nupd, self.tf = None, {}, 0, None
        if self.track:
            assert self.alpha == 0 and self.ki == 0, 'SC_W90_TRACK=1 is the anchor-free form: SC_W90_ALPHA=0, SC_W90_KI=0'
            if out_dir is not None and getattr(self, 'rank', 1) == 0:
                self.tf = open(os.path.join(out_dir, 'results', f'track90_{tag}.jsonl'), 'a')
        self.rec.update(w90=dict(alpha=self.alpha, kp=self.kp, ki=self.ki, l2=self.l2, lam0_kept=self.lam0_kept, track=self.track,
                                 win=self.win))

    # ------------------------------------------------------------------------------------------------ weights
    # ------------------------------------------------------------------------------------------------ share-tracking pull
    def _swap(self):
        for ps in self.groups90.values():
            for p in ps:
                self._live[id(p)] = p.data
                p.data = self.p0[id(p)]

    def _unswap(self):
        for ps in self.groups90.values():
            for p in ps:
                p.data = self._live.pop(id(p))

    @torch.no_grad()
    def pre_batch(self, nll, enc, geo, bt, aux):
        """log p0 of the batch rows: the training forward's own function with the base weights swapped in (called before the
        training forward of the same rows, so no autograd graph exists yet)."""
        mdl, tmdl = self.mdl, self.tmdl
        h70 = mdl.__dict__.get('_h70', None)
        if h70 is not None:
            mdl.__dict__['_h70'] = []
        self._swap()
        try:
            _, out0 = nll(enc, geo, aux=aux)
            k0 = out0['nll59'] if 'nll59' in out0 else -out0['lp_split'].sum(1)
            c0, inf0 = tmdl.nll_rows(bt)
        finally:
            self._unswap()
            if h70 is not None:
                mdl.__dict__['_h70'] = h70
        ok0 = geo['row_ok'] & torch.isfinite(k0) & torch.isfinite(c0) & ~inf0['masked_truth']
        self._lp0 = torch.where(ok0, -(k0.double() + c0.double()), torch.full_like(k0.double(), float('-inf')))

    @torch.no_grad()
    def _track_weights(self, bt, knll, row_ok, c_cur=None, masked=None):
        if c_cur is None:
            c_cur, inf = self.tmdl.nll_rows(bt)
            masked = inf['masked_truth']
        lp = -(knll.double() + c_cur.double())
        ok = row_ok & torch.isfinite(lp) & torch.isfinite(self._lp0) & ~masked
        raw = torch.where(ok, lp - self._lp0, torch.zeros_like(lp))
        lr_ = torch.where(ok, raw.clamp(-self.lrclip, self.lrclip), torch.full_like(lp, float('-inf')))
        r = torch.exp(lr_)                                   # 0 where not evaluable
        h = bt['h77'].long()
        okh = h >= 0
        rr = r[:, None].expand_as(h)
        F = self.lam.numel()
        num = torch.zeros(F, dtype=torch.float64, device=h.device).index_add_(0, h[okh], rr[okh])
        num2 = torch.zeros(F, dtype=torch.float64, device=h.device).index_add_(0, h[okh], rr[okh].square())
        st = torch.stack((r.sum(), r.square().sum(), ok.double().sum(), raw.sum(), (ok & (raw.abs() >= self.lrclip)).double().sum(),
                          raw.square().sum()))
        mx = raw.abs().max() if raw.numel() else torch.zeros((), dtype=torch.float64, device=h.device)
        if self.ddp:
            dist.all_reduce(num); dist.all_reduce(num2); dist.all_reduce(st); dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        beta = 1.0 - 1.0 / self.win
        self.A = beta * self.A + num
        self.A2 = beta * self.A2 + num2
        self.S = beta * self.S + st[:3]
        den = torch.zeros(self.NM, dtype=torch.float64, device=h.device).index_add_(0, self.meas, self.A)
        den2 = torch.zeros(self.NM, dtype=torch.float64, device=h.device).index_add_(0, self.meas, self.A2)
        H = self.A / den[self.meas].clamp_min(1e-300)
        act = (self.T > 0) & (H > 0)
        var_h = ((self.A2 * (1 - 2 * H) + H.square() * den2[self.meas]) / den[self.meas].clamp_min(1e-300).square()).clamp_min(0)
        sig = torch.where(H > 0, var_h.sqrt() / H.clamp_min(1e-300), torch.full_like(H, float('inf')))
        res = self.T.clamp_min(1e-300).log() - H.clamp_min(1e-300).log()
        res_db = res.sign() * (res.abs() - self.dbk * sig).clamp_min(0) if self.dbk > 0 else res
        ctrl = torch.where(act, res_db.clamp(-self.dmax, self.dmax), torch.zeros_like(res))
        ess = self.S[0] ** 2 / self.S[1].clamp_min(1e-300) / self.S[2].clamp_min(1)
        gated = bool(ess < self.essmin)
        if gated:
            ctrl = torch.zeros_like(ctrl)
        self._set_pull(self.kp * ctrl, H)
        self.H = H
        mid = torch.arange(h.shape[1], device=h.device)[None].expand_as(h)
        c = torch.where(okh, self.b[h.clamp_min(0)] - self.bbar[mid], torch.zeros((), dtype=torch.float64, device=h.device))
        wgt = r * c.sum(1)
        self.nupd += 1
        if self.tf is not None and (self.nupd <= 5 or self.nupd % 25 == 0):
            nv = float(st[2])
            l1 = torch.zeros(self.NM, dtype=torch.float64, device=h.device).index_add_(0, self.meas, (H - self.T).abs())
            rec = dict(update=self.nupd, track_l1_mean=float(l1.mean()), ess_win=float(ess), gated=gated, batch_valid=nv,
                       batch_mean_log_ratio=float(st[3] / max(nv, 1)),
                       batch_sd_log_ratio=float((st[5] / max(nv, 1) - (st[3] / max(nv, 1)) ** 2).clamp_min(0) ** 0.5),
                       batch_frac_at_clip=float(st[4] / max(nv, 1)), batch_max_abs_log_ratio=float(mx),
                       ctrl_abs_mean=float(ctrl.abs().mean()), active_frac=float((ctrl != 0).double().mean()),
                       w_abs_mean=float(wgt.abs().mean()), w_mean=float(wgt.mean()))
            self.tf.write(json.dumps(rec) + '\n'); self.tf.flush()
        return wgt

    def weights(self, bt, knll=None, row_ok=None):
        assert 'h77' in bt, 'SC_W90 needs the row field h77 in the training tables'
        if self.track:
            assert knll is not None and row_ok is not None and self._lp0 is not None, 'SC_W90_TRACK: pre_batch / knll missing'
            return self._track_weights(bt, knll, row_ok)
        h = bt['h77'].long()
        ok = h >= 0
        mid = torch.arange(h.shape[1], device=h.device)[None].expand_as(h)
        c = torch.where(ok, self.b[h.clamp_min(0)] - self.bbar[mid], torch.zeros((), dtype=torch.float64, device=h.device))
        return self.alpha + c.sum(1)

    def _set_pull(self, lam_eff, H):
        self.b = torch.expm1(lam_eff.clamp(-self.clip, self.clip))
        self.bbar = torch.zeros(self.NM, dtype=torch.float64, device=self.b.device).index_add_(0, self.meas, H * self.b)

    # ------------------------------------------------------------------------------------------------ weight prior
    @torch.no_grad()
    def decay(self, opt):
        """Decoupled pull to the base weights, called right before opt.step() (same on every rank: no sync needed)."""
        if self.l2 <= 0:
            return
        for g in opt.param_groups:
            a = float(g['lr']) * self.l2
            if a <= 0:
                continue
            for p in g['params']:
                p0 = self.p0.get(id(p))
                if p0 is not None and p.requires_grad:
                    p.lerp_(p0, min(a, 1.0))

    @torch.no_grad()
    def displacement(self):
        out = {}
        for name, ps in self.groups90.items():
            d2 = sum(((p - self.p0[id(p)]).double().pow(2).sum() for p in ps), torch.zeros((), dtype=torch.float64, device=self.dev))
            n2 = sum((self.p0[id(p)].double().pow(2).sum() for p in ps), torch.zeros((), dtype=torch.float64, device=self.dev))
            mx = max((float((p - self.p0[id(p)]).abs().max()) for p in ps), default=0.0)
            out[name] = dict(l2=float(d2.sqrt()), rel=float((d2 / n2.clamp_min(1e-300)).sqrt()), max=mx)
        return out

    # ------------------------------------------------------------------------------------------------ readout + controller
    def update(self, step):
        """As w77.W77.update (same readout, same statistics), with the proportional + integral controller of Test 90."""
        t0 = time.time()
        lp = self._logp()
        if self.lp0 is None:
            self.lp0 = lp.clone()
        valid = torch.isfinite(lp) & torch.isfinite(self.lp0)
        lr_ = torch.where(valid, (lp - self.lp0).clamp(-self.lrclip, self.lrclip), torch.full_like(lp, float('-inf')))
        r = torch.exp(lr_)
        F = self.lam.numel()
        hm = self.h
        okh = hm >= 0
        rr = r[:, None].expand_as(hm)
        mid = torch.arange(self.NM, device=self.dev)[None].expand_as(hm)
        num = torch.zeros(F, dtype=torch.float64, device=self.dev).index_add_(0, hm[okh], rr[okh])
        den = torch.zeros(self.NM, dtype=torch.float64, device=self.dev).index_add_(0, mid[okh], rr[okh])
        num2 = torch.zeros(F, dtype=torch.float64, device=self.dev).index_add_(0, hm[okh], rr[okh].square())
        den2 = torch.zeros(self.NM, dtype=torch.float64, device=self.dev).index_add_(0, mid[okh], rr[okh].square())
        st = torch.stack((r.sum(), r.square().sum(), valid.double().sum(),
                          torch.tensor(float(self.n_rows), device=self.dev, dtype=torch.float64),
                          lr_[valid].sum(), lr_[valid].square().sum(), lp[valid].sum(),
                          (valid & ((lp - self.lp0).abs() >= self.lrclip)).double().sum()))
        for x in (num, den, st, num2, den2):
            self._reduce(x)
        H = num / den[self.meas].clamp_min(1e-300)
        act = (self.T > 0) & (H > 0)
        var_h = ((num2 * (1 - 2 * H) + H.square() * den2[self.meas]) / den[self.meas].clamp_min(1e-300).square()).clamp_min(0)
        sig = torch.where(H > 0, var_h.sqrt() / H.clamp_min(1e-300), torch.full_like(H, float('inf')))
        res = self.T.clamp_min(1e-300).log() - H.clamp_min(1e-300).log()
        res_db = res.sign() * (res.abs() - self.dbk * sig).clamp_min(0) if self.dbk > 0 else res
        dead = act & (res_db == 0) & (res != 0)
        l1 = torch.zeros(self.NM, dtype=torch.float64, device=self.dev).index_add_(0, self.meas, (H - self.T).abs())
        nv = float(st[2])
        ess = float(st[0] ** 2 / st[1].clamp_min(1e-300) / max(nv, 1))
        gated = ess < self.essmin
        ctrl = torch.where(act, res_db.clamp(-self.dmax, self.dmax), torch.zeros_like(self.lam))
        integ = self.ki > 0 and step >= self.start and not gated and (step > 0 or os.environ.get('SC_W77_UPDATE0', '0') == '1')
        if integ:
            self.lam += self.ki * self.gamma * ctrl
        prop = torch.zeros_like(ctrl) if gated else self.kp * ctrl
        if not self.track:                                   # tracking mode: the readout is a monitor, the pull is set per update
            self._set_pull(prop + self.lam, H)
            self.H = H
        disp = self.displacement()
        rec = dict(step=step, readout_l1_mean=float(l1.mean()), readout_l1=[round(float(x), 5) for x in l1.tolist()],
                   ess_frac=ess, valid_frac=nv / float(st[3]), mean_logp=float(st[6] / max(nv, 1)),
                   integral_updated=bool(integ), gated=bool(gated), frac_at_clip=float(st[7] / max(nv, 1)),
                   dead_frac=float(dead.double().sum() / act.double().sum().clamp_min(1)),
                   sig_logH_median=float(sig[act].median()) if bool(act.any()) else None,
                   z_abs_median=float((res.abs() / sig)[act].median()) if bool(act.any()) else None,
                   mean_log_ratio=float(st[4] / max(nv, 1)),
                   sd_log_ratio=float((st[5] / max(nv, 1) - (st[4] / max(nv, 1)) ** 2).clamp_min(0) ** 0.5),
                   ctrl_abs_max=float(ctrl.abs().max()), lam_abs_mean=float(self.lam.abs().mean()),
                   b_abs_max=float(self.b.abs().max()), bbar_abs_max=float(self.bbar.abs().max()),
                   alpha=self.alpha, displacement=disp, seconds=time.time() - t0)
        if self.f is not None:
            self.f.write(json.dumps(rec) + '\n'); self.f.flush()
            np.savez(os.path.join(os.path.dirname(self.f.name), f'loop77_lam_{step}.npz'), lam=self.lam.cpu().numpy(),
                     H=H.cpu().numpy(), T=self.T.cpu().numpy(), meas=self.meas.cpu().numpy(), b=self.b.cpu().numpy(),
                     bbar=self.bbar.cpu().numpy())
        self.say('LOOP90', json.dumps({k: v for k, v in rec.items() if k != 'readout_l1'}))
        return rec
