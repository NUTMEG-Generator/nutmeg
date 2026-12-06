"""UQ front E: world registry with coverage declarations, and a mixed-world batch loader (CPU-test version, in memory).

A world's COVERAGE declaration says which loss terms see it (user, 22 Nov: partial coverage is a feature):
  selection  'incl' | 'cc'   a selection ON THE FINAL STATE (context S, C only): 'cc' = the final state contains a mu- and no
                             nu_mu. C is trained on p(list | s, z', S); K needs no S (it conditions on the list). A 'cc' world
                             never teaches that the world has no neutral current. Inclusive worlds also present a share of
                             their CC events under S = cc (aug_cc), so S learns its meaning across worlds.
  s_mode     'on'            flux-sampled unit-weight bank: s term with the row weight;
             'weighted'      flat-E bank whose weight is a function of E only (sigma(E)): conditional terms unit weight, s term
                             weighted (factor w_s);
             'off'           fixed-energy grid or experiment-flux file: no s term (the energy is the experiment's choice).
  weights    'unit' | 'raw'  'raw' = per-event generator weights (GiBUU, dial universes): every term weighted, w / world mean,
                             capped at CAP.
  e_range    (lo, hi) GeV    energies are INPUTS, not selections: a world teaches the conditionals only where it has events;
                             nothing is masked by energy, rows outside [0.2, 9) never exist (builder cut).
Dial universes: a world with `dials` (D-vector per universe) and per-event weights [N, n_universes]; a drawn row picks a
universe uniformly and carries that universe's dial vector and weight.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .loss import CAP

SEL = {'incl': 0, 'cc': 1}
S_MODES = ('on', 'weighted', 'off')


@dataclass
class World:
    tag: str
    name: str
    release: str
    tune: str
    selection: str = 'incl'
    s_mode: str = 'on'
    weights: str = 'unit'
    e_range: tuple = (0.2, 9.0)
    aug_cc: float = 0.0                       # share of this world's CC rows also presented under S = cc
    dials: torch.Tensor | None = None         # [U, D] dial vectors of the universes (None: d = 0)
    note: str = ''

    def check(self):
        assert self.selection in SEL and self.s_mode in S_MODES and self.weights in ('unit', 'raw'), self
        if self.dials is not None:
            assert self.weights == 'raw', 'dial universes are weighted by their reweighting weights'


def vocab(worlds):
    names, releases, tunes = [], [], []
    for w in worlds:
        for lst, v in ((names, w.name), (releases, w.release), (tunes, w.tune)):
            if v not in lst:
                lst.append(v)
    parts = [[names.index(w.name), releases.index(w.release), tunes.index(w.tune)] for w in worlds]
    return names, releases, tunes, parts


def is_cc(pdg, mask):
    """[B] bool: the final state contains a mu- and no nu_mu (pdg [B, M], mask [B, M])."""
    m = mask.bool()
    return ((pdg == 13) & m).any(1) & ~((pdg == 14) & m).any(1)


def pad_cat(parts):
    """Concatenate row dicts whose slot capacity may differ (pad slot dims with zeros / False)."""
    keys = set(parts[0])
    for p in parts[1:]:
        keys &= set(p)
    out = {}
    for k in sorted(keys):
        vs = [p[k] for p in parts]
        if not all(torch.is_tensor(v) and v.ndim for v in vs):
            continue
        if all(v.shape[1:] == vs[0].shape[1:] for v in vs):
            out[k] = torch.cat(vs)
            continue
        M = max(v.shape[1] for v in vs)
        padded = []
        for v in vs:
            if v.shape[1] < M:
                pad = torch.zeros((v.shape[0], M - v.shape[1]) + tuple(v.shape[2:]), dtype=v.dtype, device=v.device)
                v = torch.cat((v, pad), 1)
            padded.append(v)
        out[k] = torch.cat(padded)
    return out


class MixedLoader:
    """Draws batches over registered worlds. tables[tag] = row dict (padded; scorer format); univ_w[tag] = [N, U] weights for
    dial worlds; raw_w[tag] = [N] generator weights for 'raw' worlds; shares[tag] = share of drawn rows."""

    def __init__(self, worlds, tables, shares, batch, ndial, zdim, pdg_fn, raw_w=None, univ_w=None, seed=0, cap=CAP):
        self.worlds = list(worlds)
        for w in self.worlds:
            w.check()
        self.idx = {w.tag: i for i, w in enumerate(self.worlds)}
        self.tables, self.batch, self.ndial, self.zdim, self.cap = tables, int(batch), int(ndial), int(zdim), float(cap)
        self.raw_w, self.univ_w = raw_w or {}, univ_w or {}
        tot = sum(shares[w.tag] for w in self.worlds)
        self.p = torch.tensor([shares[w.tag] / tot for w in self.worlds], dtype=torch.float64)
        self.gen = torch.Generator().manual_seed(int(seed))
        self.cc = {w.tag: is_cc(pdg_fn(tables[w.tag]), tables[w.tag]['slot_mask']) for w in self.worlds}
        self.mean_w = {}
        for w in self.worlds:
            if w.weights == 'raw':
                ww = self.univ_w[w.tag] if w.dials is not None else self.raw_w[w.tag]
                self.mean_w[w.tag] = ww.double().mean(0)                  # per universe for dial worlds
            if w.selection == 'cc':
                assert bool(self.cc[w.tag].all()), f'{w.tag}: declared CC-only, but non-CC rows are present'
        self.stats = {w.tag: dict(rows=0, ess_num=0.0, ess_den=0.0) for w in self.worlds}

    def draw(self):
        counts = torch.bincount(torch.multinomial(self.p, self.batch, replacement=True, generator=self.gen),
                                minlength=len(self.worlds))
        parts = []
        for wi, w in enumerate(self.worlds):
            c = int(counts[wi])
            if c == 0:
                continue
            tab = self.tables[w.tag]
            N = len(tab['W'])
            ids = torch.randint(0, N, (c,), generator=self.gen)
            rows = {k: v[ids] for k, v in tab.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == N}
            dial = torch.zeros(c, 1, self.ndial)
            wcond = torch.ones(c, dtype=torch.float64)
            if w.weights == 'raw':
                if w.dials is not None:
                    u = torch.randint(0, w.dials.shape[0], (c,), generator=self.gen)
                    dial = w.dials[u].reshape(c, 1, self.ndial).float()
                    raw = self.univ_w[w.tag][ids, u].double() / self.mean_w[w.tag][u]
                else:
                    raw = self.raw_w[w.tag][ids].double() / self.mean_w[w.tag]
                wcond = raw.clamp_max(self.cap)
            if w.s_mode == 'off':
                sfac = torch.zeros(c, dtype=torch.float64)
            elif w.s_mode == 'on':
                sfac = torch.ones(c, dtype=torch.float64)
            else:                                                         # 'weighted': w_s / w_cond with w_cond = 1
                raw = self.raw_w[w.tag][ids].double() / self.raw_w[w.tag].double().mean()
                sfac = raw.clamp_max(self.cap)
            sel = torch.full((c,), SEL[w.selection], dtype=torch.long)
            if w.aug_cc > 0:
                flip = self.cc[w.tag][ids] & (torch.rand(c, generator=self.gen) < w.aug_cc)
                sel = torch.where(flip, torch.full_like(sel, SEL['cc']), sel)
            rows.update(zp_world=torch.full((c,), wi, dtype=torch.long), zp_dial=dial, zp_free=torch.zeros(c, 1, self.zdim),
                        zp_sel=sel, zp_sfac=sfac, zp_w=wcond)
            st = self.stats[w.tag]
            st['rows'] += c; st['ess_num'] += float(wcond.sum()); st['ess_den'] += float((wcond * wcond).sum())
            parts.append(rows)
        return pad_cat(parts)

    def ess(self):
        return {t: (s['ess_num'] ** 2 / s['ess_den'] / max(s['rows'], 1) if s['ess_den'] else None) for t, s in self.stats.items()}
