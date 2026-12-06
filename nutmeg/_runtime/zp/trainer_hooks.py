"""UQ front E: the hooks trainzp91.py (a patched copy of trainsc91.py) calls when SC_ZP=1. With SC_ZP unset, trainzp91 runs
the stock code path (no hook is called).

World registry: JSON at SC_ZP_WORLDS = {"zdim": 16, "ndial": 38, "val_world": "tuneA",
  "worlds": [{"tag", "name", "release", "tune", "selection", "s_mode", "weights", "e_range", "harmonise", "note"}, ...]}
written by zp/make_mixed.py next to the mixed shards. Rows of the shards carry zp_world (index into "worlds"), zp_dial
[N, 1, D], zp_free [N, 1, Z], zp_sel, zp_sfac, zp_w.

Loss (per row i of a chunk, admitted rows only):  w_i * nll_K,i  +  w_i * c_i * nll_C,i     summed / B  (stock: w = c = 1)
  w_i = zp_w (generator / dial weight / world mean, capped at 10; 1 for unit-weight worlds)
  c_i = 0 for rows of a world declared under a final-state selection (C masked: test d2), else 1
  the s term inside nll_C is multiplied by zp_sfac inside C (0 grids / flux banks, w_s for flat-E weighted banks).
"""
from __future__ import annotations

import json

import torch

from . import install as ZI
from .zmap import ZMap


class ZPContext:
    def __init__(self, path, dev, seed):
        cfg = json.load(open(path))
        self.cfg = cfg
        self.worlds = cfg['worlds']
        self.tags = [w['tag'] for w in self.worlds]
        self.ndial, self.zdim = int(cfg['ndial']), int(cfg['zdim'])
        names, releases, tunes, parts = [], [], [], []
        for w in self.worlds:
            for lst, v in ((names, w['name']), (releases, w['release']), (tunes, w['tune'])):
                if v not in lst:
                    lst.append(v)
            parts.append([names.index(w['name']), releases.index(w['release']), tunes.index(w['tune'])])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(70000 + int(seed))
            self.zmap = ZMap(names, releases, tunes, parts, self.ndial, zdim=self.zdim)
        self.val_world = self.tags.index(cfg.get('val_world', self.tags[0]))
        self.selected = torch.tensor([w.get('selection', 'incl') != 'incl' for w in self.worlds], dtype=torch.bool)
        self.dev = dev
        self.inj_k = self.inj_c = None
        self.open = None

    def record(self):
        return dict(version='zp-trainer-v1', zdim=self.zdim, ndial=self.ndial, worlds=self.worlds,
                    zmap_params=sum(p.numel() for p in self.zmap.parameters()))


def setup_k(mdl, path, dev, seed):
    """Install z' on K BEFORE its optimiser is built (K's parameters then include zp_map and zp_inj)."""
    zc = ZPContext(path, dev, seed)
    zc.inj_k = ZI.install_k(mdl, zc.zmap, seed=71000 + int(seed))
    ZI.patch_builders(zc.zmap)                      # main-process builders (validation chunks, thread producer, C init)
    return zc


def setup_c(tmdl, zc, seed):
    """Install z' on C after exact_topology / composition installed their instance methods, before tparams is taken."""
    zc.inj_c = ZI.install_c(tmdl, zc.zmap, seed=72000 + int(seed))
    return zc


def setup_open(zc, m, table, tmdl):
    """Open-catalog remnants in training (zp/open_rows.py): K gets the physical nucleus's V12 identity, C the physical class."""
    from open_remnant91.integration import resolve_catalog
    from .open_rows import OpenRows
    zc.open = OpenRows(m, table, resolve_catalog(tmdl))
    return zc


def c_rows(bt):
    from .open_rows import OpenRows
    return OpenRows.c_rows(bt)


def add_val_payload(val, zc):
    """Validation rows (tune A) carry the validation world's label (d = 0, inclusive, stock s term)."""
    n = len(val['W'])
    dev = val['W'].device
    val['zp_world'] = torch.full((n,), zc.val_world, dtype=torch.long, device=dev)
    val['zp_dial'] = torch.zeros(n, 1, zc.ndial, device=dev)
    val['zp_free'] = torch.zeros(n, 1, zc.zdim, device=dev)
    val['zp_sel'] = torch.zeros(n, dtype=torch.long, device=dev)
    val['zp_sfac'] = torch.ones(n, dtype=torch.float64, device=dev)
    val['zp_w'] = torch.ones(n, dtype=torch.float64, device=dev)
    return val


def enc_payload(enc, bt, mdl, zc):
    """Append the payload to enc[5] when the chunk came from the builder process (stock builders, no payload yet)."""
    n0 = mdl.encoder.scalar[0].in_features
    if 'zp_world' not in bt or enc[5].shape[1] != n0:
        return enc
    p = ZI.pack(bt, zc.zmap).to(enc[5])
    return enc[:5] + (torch.cat((enc[5], p), 1),)


def k_weight(bt):
    return bt['zp_w'] if 'zp_w' in bt else None


def c_weight(bt, zc):
    if 'zp_world' not in bt:
        return None
    w = bt['zp_w'].double() if 'zp_w' in bt else torch.ones(len(bt['zp_world']), dtype=torch.float64, device=bt['zp_world'].device)
    sel = zc.selected.to(bt['zp_world'].device)[bt['zp_world']]
    return torch.where(sel, torch.zeros_like(w), w)


def stop_rules(rec, zc, step, nonfinite, say):
    """Run card M1 stop rules, checked on the node at every per-world readout (rank 0; an exception ends the job):
    - non-finite gradient norm at any update so far (device-side tracker);
    - any C row of a world declared under a selection (selection mask broken);
    - first-line gate (update 1 and the first 50-update readout): every TRAINED world present in rank 0's rows at about its
      share: count >= 0.5 x expected and <= 1.5 x expected (expected = share x rows), held-out worlds absent."""
    if float(nonfinite) > 0:
        raise RuntimeError(f'ZP STOP at update {step}: non-finite gradient norm')
    for i, w in enumerate(zc.worlds):
        r = rec.get(w['tag'])
        if r is None:
            continue
        if w.get('selection', 'incl') != 'incl' and r.get('c_rows', 0) > 0:
            raise RuntimeError(f"ZP STOP at update {step}: {w['tag']} (selection {w['selection']}) reached C's loss")
        if w.get('held_out') and r.get('rows', 0) > 0:
            raise RuntimeError(f"ZP STOP at update {step}: held-out world {w['tag']} appears in training rows")
    if step == 1 or not getattr(zc, '_gate_done', False):
        n = sum(r['rows'] for r in rec.values())
        bad = []
        for w in zc.worlds:
            if w.get('held_out') or w.get('share', 0) <= 0:
                continue
            exp = w['share'] * n
            got = rec.get(w['tag'], {}).get('rows', 0)
            lo = 0.5 * exp if step > 1 else (1 if exp >= 5 else 0)       # one batch: only presence for small shares
            if got < lo or (step > 1 and got > 1.5 * exp):
                bad.append((w['tag'], got, round(exp, 1)))
        if bad:
            raise RuntimeError(f'ZP STOP at update {step}: world composition gate failed {bad}')
        say('ZPGATE', step, 'world composition gate passed', n, 'rows')
        if step > 1:
            zc._gate_done = True


class WorldLog:
    """Per-world loss sums on this rank (rank 0 logs them): K and C nats per admitted row, rows, weight sum."""

    def __init__(self, zc, dev):
        self.n = len(zc.tags)
        self.zc = zc
        z = lambda: torch.zeros(self.n, dtype=torch.float64, device=dev)  # noqa: E731
        self.k, self.c, self.rows, self.w = z(), z(), z(), z()
        self.open_rows, self.open_k, self.c_rows = z(), z(), z()

    @torch.no_grad()
    def add_k(self, bt, tot, ok):
        if 'zp_world' not in bt:
            return
        w = bt['zp_world']
        self.k.index_add_(0, w, torch.where(ok, tot.double(), torch.zeros_like(tot.double())))
        self.rows.index_add_(0, w, ok.double())
        self.w.index_add_(0, w, torch.where(ok, bt['zp_w'].double(), torch.zeros_like(tot.double())))
        if 'zp_rem_phys' in bt:
            op = ok & (bt['zp_rem_phys'] >= 0)
            self.open_rows.index_add_(0, w, op.double())
            self.open_k.index_add_(0, w, torch.where(op, tot.double(), torch.zeros_like(tot.double())))

    @torch.no_grad()
    def add_c(self, bt, tl, ok):
        if 'zp_world' not in bt:
            return
        self.c.index_add_(0, bt['zp_world'], torch.where(ok, tl.double(), torch.zeros_like(tl.double())))
        cw = c_weight(bt, self.zc)
        self.c_rows.index_add_(0, bt['zp_world'], (ok & (cw > 0)).double())

    def flush(self):
        r = self.rows.clamp_min(1)
        ro = self.open_rows.clamp_min(1)
        out = {t: dict(rows=int(self.rows[i]), k=round(float(self.k[i] / r[i]), 4), c=round(float(self.c[i] / r[i]), 4),
                       wmean=round(float(self.w[i] / r[i]), 4), c_rows=int(self.c_rows[i]), open_rows=int(self.open_rows[i]),
                       open_k=round(float(self.open_k[i] / ro[i]), 4) if self.open_rows[i] > 0 else None)
               for i, t in enumerate(self.zc.tags) if self.rows[i] > 0}
        for x in (self.k, self.c, self.rows, self.w, self.open_rows, self.open_k, self.c_rows):
            x.zero_()
        return out
