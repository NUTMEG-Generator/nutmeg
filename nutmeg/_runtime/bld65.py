"""Test 65 Change 3 (B, D): the probabilistic parse in the batch builder (SC_PARSE65=<s0p dir>).

Sidecars (INTERFACE65_P.md): <s0p>/parse/<kind>__<source stem>.npz with the S0P candidates of every row in CSR form (c_ptr,
c_mask, c_pi, c_s, c_level, c_inner (row-local), ...) and row_H (exact parse entropy). Here:
  * every shard the stream loads (initial pool and swaps) gets its candidates as a device-resident CSR table (Cand); the
    ragged table's gather() adds, for the drawn rows, padded per-row candidate fields c65_* [B, K] (K = SC_C65_K, default 320,
    the same for every shard so the pool's parts concatenate; a row with more candidates raises: never truncated, which
    would change q) and a stable row id c65_rid; the draw trims the batch to its own widest row before leaving the device
    (crc32(source stem) << 32 | row);
  * fastsc.finish (outermost wrapper, installed after bld63) draws ONE parse per row before bld63 reorders the rows:
    seed = mix(mix(mix(SC_DATA_SEED) + rid) + code), code = the update step in training (STEP[0], set by the builder loop)
    and 2^62 + d for validation draw d; the parse = parse65.sample_groups(cand, seeds) (P: include each candidate with
    probability pi_line, resolve overlaps as S0C, nesting allowed) -> g61_top [B, 6] / g61_sub [B, 6, 3] member masks in the
    source slot order, exactly the fields bld61.side_groups gives A. The c65_* fields are then dropped.
The row stream (generator, shard order) is untouched, so B / D draw the same rows as A / C, and resume stays exact (the parse
of an update depends only on (data seed, row id, step)).
Until parse65.py exists (or with SC_PARSE65_STUB=1) a stub with the same signature is used (_stub_sample_groups)."""
from __future__ import annotations

import os
import zlib

import numpy as np
import torch

NT_ROW, NSUB = 6, 3
K = int(os.environ.get('SC_C65_K', '320'))   # production cand_max 309 (P, 7 Nov): fixed width for the stream's concatenation
STEP = [None]                       # the update being built (builder loop); None outside training
VAL_CODE = 1 << 62
_installed = {}
M64 = (1 << 64) - 1


# ------------------------------------------------------------------------------------------------ seeds (numpy uint64)
def _mix(x):
    """splitmix64 finaliser on uint64 arrays (wrap-around arithmetic)."""
    x = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
    return x ^ (x >> np.uint64(31))


def row_seeds(rid, code, data_seed=None):
    """uint64 seeds [B] for row ids rid (int64 array) and a draw code (training step, or VAL_CODE + d)."""
    ds = int(os.environ.get('SC_DATA_SEED', '1')) if data_seed is None else int(data_seed)
    with np.errstate(over='ignore'):
        a = _mix(np.full(len(rid), ds, dtype=np.uint64))
        a = _mix((a + np.asarray(rid).astype(np.int64).astype(np.uint64)).astype(np.uint64))
        return _mix((a + np.uint64(int(code) & M64)).astype(np.uint64))


def uniforms(seeds, k):
    """[B, k] float64 uniforms in [0, 1) from row seeds (candidate index c -> mix(seed + c + 1))."""
    with np.errstate(over='ignore'):
        x = _mix((seeds[:, None] + np.arange(1, k + 1, dtype=np.uint64)[None]).astype(np.uint64))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


# ------------------------------------------------------------------------------------------------ sidecars
def root():
    r = os.environ.get('SC_PARSE65')
    assert r, 'SC_PARSE65 (the s0p directory) is not set'
    return r


def side_path(src, kind):
    stem = os.path.splitext(os.path.basename(src))[0]
    return os.path.join(root(), 'parse', f'{kind}__{stem}.npz')


def rid_base(src):
    stem = os.path.splitext(os.path.basename(src))[0]
    return (zlib.crc32(stem.encode()) & 0xFFFFFF) << 32


class Cand:
    """One source's S0P candidates, CSR on a device; gather(idx) -> padded per-row fields for rows idx."""
    KEYS = ('mask', 'pi', 's', 'level', 'inner', 'vclass')

    def __init__(self, path, nrows, dev, base=0):
        z = np.load(path)
        ptr = z['c_ptr'].astype(np.int64)
        assert len(ptr) == nrows + 1, (path, len(ptr) - 1, nrows)
        ncand = np.diff(ptr)
        assert ncand.max(initial=0) <= K, f'{path}: a row has {int(ncand.max())} S0P candidates > SC_C65_K = {K}'
        C = int(ptr[-1])
        pad = lambda a: a if C else np.zeros((1,) + a.shape[1:], a.dtype)   # noqa: E731  (C = 0: one dummy entry)
        self.dev, self.nrows, self.base, self.path = dev, nrows, int(base), path
        self.ptr = torch.from_numpy(ptr).to(dev)
        self.t = dict(mask=torch.from_numpy(pad(z['c_mask'].astype(np.uint64).astype(np.int64))).to(dev),
                      pi=torch.from_numpy(pad((z['c_s0c'] if os.environ.get('SC_PARSE65_PI') == 's0c' else z['c_pi'])
                                              .astype(np.float32))).to(dev),     # checks only: pi := c_s0c (B == A)
                      s=torch.from_numpy(pad(z['c_s'].astype(np.float32))).to(dev),
                      level=torch.from_numpy(pad(z['c_level'].astype(np.int64))).to(dev),
                      inner=torch.from_numpy(pad(z['c_inner'].astype(np.int64).reshape(-1, 3))).to(dev),
                      vclass=torch.from_numpy(pad(z['c_vclass'].astype(np.int64) if 'c_vclass' in z else
                                                  np.full(C, -1, np.int64))).to(dev))
        self.H = torch.from_numpy(z['row_H'].astype(np.float32)).to(dev) if 'row_H' in z else torch.zeros(nrows, device=dev)

    def gather(self, idx, width=None):
        idx = idx.long()
        lo, hi = self.ptr[idx], self.ptr[idx + 1]
        n = hi - lo
        ar = torch.arange(K if width is None else int(width), device=self.dev)[None]
        valid = ar < n[:, None]
        pos = torch.where(valid, lo[:, None] + ar, torch.zeros_like(lo)[:, None])
        out = {'c65_n': n, 'c65_rid': idx + self.base, 'c65_H': self.H[idx]}
        for k in self.KEYS:
            v = self.t[k][pos]
            mk = valid.view(valid.shape + (1,) * (v.dim() - 2))
            fill = -1 if k in ('inner', 'vclass') else 0
            out['c65_' + k] = torch.where(mk, v, torch.full((), fill, dtype=v.dtype, device=self.dev))
        return out


def attach_stream(FS):
    """ShardStream._load / _swap give every loaded shard its Cand (train sidecars); RaggedTable.gather adds the c65_* fields."""
    if _installed.get(('stream', id(FS))):
        return
    base_gather = FS.RaggedTable.gather

    def gather(self, idx):
        out = base_gather(self, idx)
        c = getattr(self, 'c65', None)
        if c is not None:
            out.update(c.gather(idx))
        return out

    def _load(self, path):
        d = torch.load(path, map_location='cpu', weights_only=False)
        t = FS.RaggedTable(d, self.dev, props=self.props)
        t.path = path
        t.c65 = Cand(side_path(path, 'train'), len(t), self.dev, rid_base(path))
        return t

    def _swap(self):
        th, box = self.pending
        th.join()
        self.pool.pop(0)
        t = FS.RaggedTable(box['d'], self.dev, props=self.props)
        t.path = box['path']
        t.c65 = Cand(side_path(box['path'], 'train'), len(t), self.dev, rid_base(box['path']))
        self.pool.append(t)
        self._prefetch()
    FS.RaggedTable.gather = gather
    FS.ShardStream._load = _load
    FS.ShardStream._swap = _swap
    _installed[('stream', id(FS))] = True


def attach_table(d, src, kind, dev=None):
    """A padded source table d (val.pt, cohort, ext pieces): its rows get the c65_* fields (all rows)."""
    nrows = int(d['slot_mask'].shape[0])
    dev = dev or d['slot_mask'].device
    c = Cand(side_path(src, kind), nrows, dev, rid_base(src))
    w = max(int((c.ptr[1:] - c.ptr[:-1]).max()), 1)       # padded to this table's widest row (no concatenation here)
    d.update(c.gather(torch.arange(nrows, device=dev), width=w))
    return d


# ------------------------------------------------------------------------------------------------ the draw
def _sampler():
    if os.environ.get('SC_PARSE65_STUB', '0') != '1':
        try:
            import parse65
            return parse65.sample_groups
        except ImportError:
            pass
    return _stub_sample_groups


def _stub_sample_groups(cand, seeds):
    """STUB with P's signature (until parse65.py lands): include candidate c with probability pi (u_c < pi), then pack the
    included ones greedily by weight (level-2: s + sum of its inner candidates' s) into disjoint tops (at most 6); a level-2
    top's inner groups are its inner candidates' masks (at most 3). cand: dict of [B, K] numpy arrays (c65_*), seeds uint64
    [B] -> (tops [B, 6], subs [B, 6, 3]) int64."""
    n = cand['c65_n']
    B = len(n)
    tops = np.zeros((B, NT_ROW), np.int64)
    subs = np.zeros((B, NT_ROW, NSUB), np.int64)
    rows = np.nonzero(n > 0)[0]
    if not len(rows):
        return tops, subs
    u = uniforms(seeds[rows], cand['c65_mask'].shape[1])
    for i, b in enumerate(rows.tolist()):
        nb = int(n[b])
        msk, pi, s, lev, inn = (cand['c65_mask'][b, :nb], cand['c65_pi'][b, :nb], cand['c65_s'][b, :nb],
                                cand['c65_level'][b, :nb], cand['c65_inner'][b, :nb])
        inc = u[i, :nb] < pi
        w = s.astype(np.float64).copy()
        for c in range(nb):
            if lev[c] == 2:
                w[c] += sum(float(s[x]) for x in inn[c] if x >= 0)
        used, k = 0, 0
        for c in sorted(np.nonzero(inc)[0].tolist(), key=lambda c_: (-w[c_], c_)):
            if k >= NT_ROW or (int(msk[c]) & used):
                continue
            used |= int(msk[c])
            tops[b, k] = int(msk[c])
            if lev[c] == 2:
                for t_, x in enumerate([x for x in inn[c] if x >= 0][:NSUB]):
                    subs[b, k, t_] = int(msk[x])
            k += 1
    return tops, subs


C65_KEYS = ('c65_n', 'c65_rid', 'c65_H') + tuple('c65_' + k for k in Cand.KEYS)


def seeds_for(rid, code):
    """int64 seeds [B]: parse65.row_seed(SC_DATA_SEED, row id, code) when P's module is present (the shared rule), else the
    stub's own splitmix64 mixing."""
    ds = int(os.environ.get('SC_DATA_SEED', '1'))
    if _sampler() is not _stub_sample_groups:
        import parse65
        try:
            return np.asarray(parse65.row_seed(ds, np.asarray(rid, np.int64), int(code)), dtype=np.int64)
        except Exception:
            return np.asarray([parse65.row_seed(ds, int(r), int(code)) for r in np.asarray(rid)], dtype=np.int64)
    return row_seeds(rid, code, ds).astype(np.int64)


def with_parse(rows, code):
    """rows with g61_top / g61_sub from one parse draw (code: training step, or VAL_CODE + d for validation draw d); the
    c65_* fields are dropped. P's cand keys: c_n, c_mask, c_pi, c_s, c_level, c_inner."""
    dev = rows['c65_n'].device
    w = max(int(rows['c65_n'].max()), 1) if rows['c65_n'].numel() else 1     # this batch's widest row (one sync, builder side)
    cand = {k: (rows[k][:, :w] if rows[k].dim() >= 2 else rows[k]).cpu().numpy() for k in C65_KEYS if k in rows}
    fn = _sampler()
    if fn is _stub_sample_groups:
        tops, subs = fn(cand, row_seeds(cand['c65_rid'], code).astype(np.uint64))
    else:
        cp = dict(c_n=cand['c65_n'], c_mask=cand['c65_mask'], c_pi=cand['c65_pi'], c_s=cand['c65_s'],
                  c_level=cand['c65_level'].astype(np.int8), c_inner=cand['c65_inner'].astype(np.int16))
        tops, subs = fn(cp, seeds_for(cand['c65_rid'], code))
    out = {k: v for k, v in rows.items() if not k.startswith('c65_')}
    out['g61_top'] = torch.as_tensor(np.asarray(tops), dtype=torch.int64).to(dev)
    out['g61_sub'] = torch.as_tensor(np.asarray(subs), dtype=torch.int64).to(dev)
    return out


def install(FS):
    """fastsc.finish draws the parse first (outermost: install after bld63.install / acc64). Idempotent per module."""
    if _installed.get(('fs', id(FS))):
        return
    base_finish = FS.finish

    def finish(m, table, rows, Mb, rule, switch, trim_natural=False):
        if 'c65_n' in rows:
            assert STEP[0] is not None, 'bld65: the builder loop did not set bld65.STEP'
            rows = with_parse(rows, STEP[0])
        return base_finish(m, table, rows, Mb, rule, switch, trim_natural=trim_natural)
    FS.finish = finish
    _installed[('fs', id(FS))] = True
