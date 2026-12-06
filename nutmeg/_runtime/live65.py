"""Test 65 live log (SC_LIVE65=1, rank 0): one JSON line every SC_LIVE_N (50) updates in results/live65_<TAG>.txt.

Everything is summed on the device per update (no host sync) and read once per flush (one .tolist()):
  nll split      per row, over the ok rows: kinematic (out['kin63']), chooser CE (out['ce63']), aux = total - nll59 (the aux
                 term as trained, lambda included)
  router shares  mean prior over the active splits on plain / partner / cluster / TR (out['Lg'] columns), and the tail mixture's
                 prior on swap + composite over the tail splits (out['tail_L']: the compiled T51 call runs with diag=True)
  groups         teacher-forced class rate per row: data (the batch parse: object targets >= ncat) and model (the chooser's
                 expected count: sum over object steps of p(class); O1-based arms; C / D through out['live65'])
  extra          every (num, den) pair the model puts in out['live65'] (F: STOP / mask hits ...), printed num / den
  grad norm      mean and max of the pre-clip norm."""
from __future__ import annotations

import json
import time

import torch

import chan65


class Live:
    def __init__(self, path, n, dev, ncls):
        self.f = open(path, 'a')
        self.n, self.dev, self.ncls = int(n), dev, int(ncls)
        self.k = 0
        self._zero()

    def _zero(self):
        z = lambda *s: torch.zeros(s if s else (), dtype=torch.float64, device=self.dev)  # noqa: E731
        self.a = dict(rows=z(), kin=z(), ce=z(), aux=z(), rnum=z(5), rden=z(2), cls_data=z(self.ncls), cls_model=z(self.ncls),
                      gsum=z(), gmax=z())
        self.x = {}
        self.t0 = time.time()

    @torch.no_grad()
    def chunk(self, mdl, out, geo, tot, ok):
        a = self.a
        okd = ok.double()
        a['rows'] += okd.sum()
        if 'kin63' in out:
            a['kin'] += torch.where(ok, out['kin63'].double(), torch.zeros_like(okd)).sum()
        if 'ce63' in out:
            a['ce'] += torch.where(ok, out['ce63'].double(), torch.zeros_like(okd)).sum()
        if 'nll59' in out:
            a['aux'] += torch.where(ok, (tot - out['nll59']).double(), torch.zeros_like(okd)).sum()
        if 'Lg' in out:
            num, den = chan65.router_shares(mdl, out, geo)
            a['rnum'] += num; a['rden'] += den
        o = geo.get('c63o')
        if o is not None and o['o_n'] > 0:
            nc = int(o['ncat'])
            tg = o['o_tgt']
            isg = tg >= nc                                   # index_add (no host sync, unlike bincount / mask indexing)
            a['cls_data'].index_add_(0, (tg - nc).clamp(0, self.ncls - 1), isg.double())
            if out.get('cls65_model') is not None and out['cls65_model'].shape[0] == self.ncls:   # C / D (F's chooser)
                a['cls_model'] += out['cls65_model'].detach().double()
            elif hasattr(mdl, '_class_adm') and 'c63' in out and getattr(mdl, 'ch63', None) is not None \
                    and getattr(mdl.ch63, 'n_extra', 0) == self.ncls:
                import chooser63 as CH
                logits, cnt = CH.tf_logits(mdl, out, geo, o['o_b'], o['o_j'])
                adm = torch.cat((cnt > 0, mdl._class_adm(o['o_cnt'])), 1)
                pr = torch.exp(CH.masked_log_softmax(logits, adm))[:, mdl.ch63.n_types:]
                a['cls_model'] += torch.nan_to_num(pr, nan=0.0).sum(0)
        for k, v in (out.get('live65') or {}).items():
            nu, de = v
            if k not in self.x:
                self.x[k] = [torch.zeros((), dtype=torch.float64, device=self.dev), torch.zeros((), dtype=torch.float64, device=self.dev)]
            self.x[k][0] += nu.detach().double(); self.x[k][1] += torch.as_tensor(de, device=self.dev).double()

    @torch.no_grad()
    def update(self, step, gn, lam, lr):
        self.a['gsum'] += gn.detach().double()
        self.a['gmax'] = torch.maximum(self.a['gmax'], gn.detach().double())
        self.k += 1
        if self.k % self.n == 0:
            self.flush(step, lam, lr)

    def flush(self, step, lam, lr):
        if self.k == 0:
            return
        a = self.a
        keys = sorted(self.x)
        vec = torch.cat([torch.stack((a['rows'], a['kin'], a['ce'], a['aux'], a['gsum'], a['gmax'])), a['rnum'], a['rden'],
                         a['cls_data'], a['cls_model']] + [torch.stack(self.x[k]) for k in keys]).tolist()
        rows, kin, ce, aux, gs, gm = vec[:6]
        rn, rd = vec[6:11], vec[11:13]
        o = 13
        cd, cm = vec[o:o + self.ncls], vec[o + self.ncls:o + 2 * self.ncls]
        o += 2 * self.ncls
        nup = self.k if self.k < self.n else self.n
        R = max(rows, 1.0)
        rec = dict(step=step, t=round(time.time(), 1), s_per_update=round((time.time() - self.t0) / max(nup, 1), 4), lam=lam, lr=lr,
                   rows=int(rows), nll=dict(kin=kin / R, ce=ce / R, aux=aux / R, total=(kin + ce + aux) / R),
                   router=dict(plain=rn[0] / max(rd[0], 1), partner=rn[1] / max(rd[0], 1), cluster=rn[2] / max(rd[0], 1),
                               tr=rn[3] / max(rd[0], 1), tail_swapcomp=rn[4] / max(rd[1], 1), splits=int(rd[0]), tail_splits=int(rd[1])),
                   grad=dict(mean=gs / max(nup, 1), max=gm),
                   cls_data={i: round(v / R, 6) for i, v in enumerate(cd) if v},
                   cls_model={i: round(v / R, 6) for i, v in enumerate(cm) if v > 1e-9 * R})
        if keys:
            rec['extra'] = {k: vec[o + 2 * i] / max(vec[o + 2 * i + 1], 1e-30) for i, k in enumerate(keys)}
            rec['extra_den'] = {k: vec[o + 2 * i + 1] for i, k in enumerate(keys)}
        self.f.write(json.dumps(rec) + '\n'); self.f.flush()
        self._zero()
