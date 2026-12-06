"""SPEED52: geofast33.rule_nodes (nn2X / nn3X pair clusters for all splits) with the top-k by repeated first-occurrence argmin
instead of torch.topk, bitwise-equal nodes.

geofast33.rule_nodes materialises Dj [B, M, M, M] (float64, +inf outside each split's prefix) and calls topk(kv) on its last
dimension: ~16 ms of GPU time per call at 1 024 rows (two calls per batch for M0fRgEWT: nn2X clusters, nn3X TR). The output
bits depend only on the SET of selected neighbours with a finite excess per (row, split, item) (they are sorted and
deduplicated afterwards). That set is unique unless the kv-th and (kv+1)-th smallest finite values of a row are exactly
equal; then it is implementation-defined (torch.topk's tie order). Here: kv + 1 rounds of (min, first index of the min) on the
same Dj; if ANY row of the batch has such a boundary tie, or any excess is NaN, the whole batch falls back to
geofast33.rule_nodes itself, so the result is that function's in every case.
The min rounds of one batch are computed once and reused by the next call when its inputs are value-equal (the nn2X
cluster nodes and the TR nn3X nodes of the same batch: ~6 ms for both instead of ~32 ms on one A100-PCIe).
install() replaces geofast33.rule_nodes in this process (geofast33.geometry and tr51 / tr52 look it up at call time)."""
from __future__ import annotations

import math

import torch

if __name__ == '__main__':                                     # script mode: fastsc puts test33_speed on sys.path
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.environ['SC_T'])
    import fastsc  # noqa: F401
import geofast33 as GF  # noqa: E402
import geom31 as G31  # noqa: E402
from pdc29 import mass_of  # noqa: E402

_orig = GF.rule_nodes
STATS = dict(calls=0, fallbacks=0, reused=0)
ROUNDS = 4                       # min rounds kept: enough for nn3X (kv 3 + the tie check) and nn2X / nnX
_cache = {}


def _rounds(p, mslot, valid):
    """(vals, idxs, nan_any) of ROUNDS rounds of first-occurrence argmin over Dj; reused when the previous call of this
    batch had value-equal inputs (geometry: nn2X clusters, then the TR nn3X nodes on the same p / masses / mask)."""
    c = _cache.get('last')
    if c is not None and c['p'].shape == p.shape and torch.equal(c['p'], p) and torch.equal(c['m'], mslot) and torch.equal(c['v'], valid):
        STATS['reused'] += 1
        return c['vals'], c['idxs'], c['nan']
    B, M, _ = p.shape
    dev = p.device
    mp = mass_of(p)
    d = G31.merge_distance(p[:, :, None], mp[:, :, None], mslot[:, :, None], p[:, None, :], mp[:, None, :], mslot[:, None, :], 'excess')
    ok = valid[:, :, None] & valid[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=dev)[None]
    d = torch.where(ok, d, torch.full_like(d, math.inf))
    jj = torch.arange(M, device=dev)
    pre = jj[None, :] < jj[:, None]
    Dj = torch.where((pre[:, :, None] & pre[:, None, :])[None], d[:, None], torch.full((), math.inf, dtype=d.dtype, device=dev))
    nan = torch.isnan(d).any()
    vals, idxs = [], []
    for t in range(min(ROUNDS, M)):
        v, a = Dj.min(-1)                                    # first index of the minimum
        vals.append(v); idxs.append(a)
        if t + 1 < min(ROUNDS, M):
            Dj.scatter_(-1, a[..., None], math.inf)
    _cache['last'] = dict(p=p.clone(), m=mslot.clone(), v=valid.clone(), vals=vals, idxs=idxs, nan=nan)   # clones: in-place-safe
    return vals, idxs, nan


@torch.no_grad()
def rule_nodes(p, mslot, valid, rule):
    if rule not in GF.NN_K:
        return _orig(p, mslot, valid, rule)
    Kn = GF.NN_K[rule]
    B, M, _ = p.shape
    dev = p.device
    Ls = [j * min(Kn, max(j - 1, 1)) for j in range(2, M)]
    Kout = max(Ls + [1])
    if M < 3:
        return torch.zeros(B, M, Kout, dtype=torch.int64, device=dev)
    STATS['calls'] += 1
    kv = min(Kn, M)
    assert kv + 1 <= ROUNDS
    vals, idxs, bad = _rounds(p, mslot, valid)                # bad: NaN excess anywhere (topk's NaN order is not relied on)
    jj = torch.arange(M, device=dev)
    if len(vals) > kv:                                       # else no (kv + 1)-th element: no boundary tie possible
        bad = bad | (torch.isfinite(vals[kv - 1]) & (vals[kv - 1] == vals[kv])).any()
    if bool(bad):                                            # host sync (one per call)
        STATS['fallbacks'] += 1
        return _orig(p, mslot, valid, rule)
    dv = torch.stack(vals[:kv], -1)
    nn = torch.stack(idxs[:kv], -1)
    one = torch.ones_like(nn)
    bits = torch.where(torch.isfinite(dv), (one << jj[None, None, :, None]) | (one << nn), torch.zeros_like(one))
    s, _ = bits.reshape(B, M, M * kv).sort(-1)
    rep = torch.zeros_like(s, dtype=torch.bool)
    rep[..., 1:] = s[..., 1:] == s[..., :-1]
    s = torch.where(rep, torch.zeros_like(s), s)
    L = torch.tensor([0, 0] + Ls, device=dev)
    c = torch.arange(Kout, device=dev)
    src = (M * kv - L[:, None] + c[None]).clamp(0, M * kv - 1)
    keep = (c[None] < L[:, None]) & (jj[:, None] >= 2)
    out = s.gather(2, src[None].expand(B, -1, -1))
    return torch.where(keep[None], out, torch.zeros_like(out))


def install():
    GF.rule_nodes = rule_nodes


if __name__ == '__main__':                                   # quick equality + timing on streamed batches (GPU 0)
    import glob
    import json
    import os
    import sys
    import time
    sys.path.insert(0, os.environ['SC_T'])
    import fastsc as FS
    import t29
    dev = torch.device('cuda', 0)
    m, table = t29.build_m(dev)
    stream = FS.ShardStream(sorted(glob.glob(os.path.join(os.environ['SC_SHARDS'], 'ar_*.pt')))[:2], 0, 1, dev, 5, K=8)
    gen = torch.Generator(device=dev).manual_seed(52)
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    R = dict(t_orig=0.0, t_new=0.0, n=0, equal=0, fallbacks=0)
    for i in range(nb):
        rows = stream.draw(1024, gen)
        bt, enc, Mb = t29.enc_inputs(m, table, rows, torch.arange(1024, device=dev))
        geo = GF.geometry(bt, Mb, 'nn2X')
        pp, ms, mk = bt['p'][:, :Mb].double(), geo['cst']['m'].double(), bt['slot_mask'][:, :Mb].bool()
        for rule in ('nn2X', 'nn3X'):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            a = _orig(pp, ms, mk, rule)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            b = rule_nodes(pp, ms, mk, rule)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            if i:
                R['t_orig'] += t1 - t0; R['t_new'] += t2 - t1
            R['n'] += 1; R['equal'] += int(torch.equal(a, b))
    R['fallbacks'] = STATS['fallbacks']
    R['ms_orig_per_call'] = 1e3 * R['t_orig'] / (2 * (nb - 1)); R['ms_new_per_call'] = 1e3 * R['t_new'] / (2 * (nb - 1))
    print('NODES52', 'PASS' if R['equal'] == R['n'] else 'FAIL', json.dumps(R))
