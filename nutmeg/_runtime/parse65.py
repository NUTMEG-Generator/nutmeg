"""Test 65 (DESIGN65 Change 3): the probabilistic parse S0P -- draw a parse from the per-row candidate lists of the S0P
sidecars (s0p/PARSE65_FORMAT.md, INTERFACE65_P.md). Pure numpy (the NERSC pytorch module has no numba); CPU only.

    tops, subs = sample_groups(cand, seeds)                       # tops [B, 6], subs [B, 6, 3] int64 member masks

Per row b and candidate j < c_n[b]:
  * included iff u(seeds[b], j) < c_pi[b, j], u = splitmix64 counter hash in [0, 1) (deterministic: exact resume);
  * a level-2 candidate is effective only if it AND all its inner candidates (c_inner, row-local indices) are included;
  * overlaps are resolved exactly as the frozen S0C parser (t61parse._pack): max sum of weights over member-disjoint
    effective candidates, weight = c_s (+ c_s of the inner candidates for level 2), greedy by weight (stable: ties keep
    candidate order), then an exact depth-first branch and bound on rows whose effective candidates conflict (<= 48 items,
    200,000-node cap, as S0C);
  * the output is exactly bld61.side_groups' structure: per row the selected top-level groups ordered by their first
    member slot (at most NT_ROW = 6), and for each the inner groups of a selected level-2 candidate ordered by first slot
    (at most NSUB = 3); dropped overflow is counted in info.
With c_pi = c_s0c (1 on exactly the S0C chosen groups, 0 elsewhere) the output equals bld61.side_groups of the S0C sidecar
(check: s0p/scripts/eq65.py).
"""
from __future__ import annotations

import numpy as np

NT_ROW = 6
NSUB = 3
EXACT_MAX = 48
NODE_CAP = 200000
GOLD = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
KEYS = ('c_n', 'c_mask', 'c_pi', 'c_s', 'c_level', 'c_inner')


def _np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(x)


def _mix(z):
    with np.errstate(over='ignore'):
        z = (z ^ (z >> np.uint64(30))) * _C1
        z = (z ^ (z >> np.uint64(27))) * _C2
        return z ^ (z >> np.uint64(31))


def row_seed(base_seed, row_id, step):
    """Seed of one (row, draw): splitmix64 mixing of the base seed (e.g. SC_DATA_SEED), a stable row id and the update
    step (training) or the draw index (validation 0..3). Vectorised over arrays; returns int64."""
    with np.errstate(over='ignore'):
        b = np.asarray(base_seed).astype(np.uint64)
        r = np.asarray(row_id).astype(np.int64).astype(np.uint64)
        s = np.asarray(step).astype(np.int64).astype(np.uint64)
        z = _mix(b + GOLD)
        z = _mix(z ^ (r + GOLD * np.uint64(2)))
        z = _mix(z ^ (s + GOLD * np.uint64(3)))
    return z.astype(np.int64)


def uniforms(seeds, K):
    """u [B, K] in [0, 1): the same counter hash as the production enumerator (s0p/scripts/t65cand._u01)."""
    sd = _np(seeds).astype(np.int64).astype(np.uint64)[:, None]
    j = np.arange(K, dtype=np.uint64)[None, :]
    with np.errstate(over='ignore'):
        z = sd ^ (GOLD * (j + np.uint64(1)))
        z = z + GOLD
        z = _mix(z)
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def _pack_py(mask, w):
    """Exact port of t61parse._pack (greedy by weight, stable, then DFS branch and bound). mask: list of int, w: list of
    float (float64). Returns the selection list (0/1)."""
    n = len(w)
    order = list(range(n))
    for i in range(1, n):
        j = i
        while j > 0 and w[order[j - 1]] < w[order[j]]:
            order[j - 1], order[j] = order[j], order[j - 1]
            j -= 1
    used = 0
    gw = 0.0
    sel = [0] * n
    for i in order:
        if mask[i] & used == 0:
            sel[i] = 1
            used |= mask[i]
            gw += w[i]
    if n <= 1 or n > EXACT_MAX:
        return sel
    if not any(mask[i] & mask[j] for i in range(n) for j in range(i + 1, n)):
        return sel
    suf = [0.0] * (n + 1)
    for ii in range(n - 1, -1, -1):
        suf[ii] = suf[ii + 1] + w[order[ii]]
    best = gw
    best_sel = list(sel)
    cur = [0] * (n + 1)
    st_choice = [0] * (n + 1)
    st_used = [0] * (n + 1)
    st_w = [0.0] * (n + 1)
    depth = 0
    nodes = 0
    while depth >= 0:
        nodes += 1
        if nodes > NODE_CAP:
            break
        if depth == n:
            if st_w[depth] > best + 1e-12:
                best = st_w[depth]
                for ii in range(n):
                    best_sel[order[ii]] = cur[ii]
            depth -= 1
            continue
        if st_w[depth] + suf[depth] <= best + 1e-12:
            depth -= 1
            continue
        ch = st_choice[depth]
        i = order[depth]
        if ch == 0:
            st_choice[depth] = 1
            if mask[i] & st_used[depth] == 0:
                cur[depth] = 1
                st_used[depth + 1] = st_used[depth] | mask[i]
                st_w[depth + 1] = st_w[depth] + w[i]
                st_choice[depth + 1] = 0
                depth += 1
            continue
        if ch == 1:
            st_choice[depth] = 2
            cur[depth] = 0
            st_used[depth + 1] = st_used[depth]
            st_w[depth + 1] = st_w[depth]
            st_choice[depth + 1] = 0
            depth += 1
            continue
        depth -= 1
    if best > gw + 1e-9:
        return best_sel
    return sel


def _popcount(x):
    x = x.astype(np.uint64)
    with np.errstate(over='ignore'):
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)


def _first_slot(m):
    m = m.astype(np.uint64)
    with np.errstate(over='ignore'):
        low = m & (~m + np.uint64(1))
    out = np.full(m.shape, 64, np.int64)
    nz = m != 0
    out[nz] = np.round(np.log2(low[nz].astype(np.float64))).astype(np.int64)
    return out


def resolve(mask, eff, w, level, inner):
    """Selection sel [B, K] bool of the S0C resolution of the effective candidates (row-wise). Returns (sel, n_conflict)."""
    B, K = mask.shape
    sel = np.zeros((B, K), bool)
    if K == 0 or B == 0:
        return sel, 0
    neg = np.where(eff, -w, np.inf)
    order = np.argsort(neg, axis=1, kind='stable')
    used = np.zeros(B, np.uint64)
    rows = np.arange(B)
    for t in range(K):
        i = order[:, t]
        m = mask[rows, i]
        e = eff[rows, i]
        take = e & ((m & used) == 0)
        sel[rows[take], i[take]] = True
        used = np.where(take, used | m, used)
    # rows whose effective candidates conflict: exact search (S0C _pack) on those rows only
    pc = np.where(eff, _popcount(mask), 0).sum(1)
    orm = np.bitwise_or.reduce(np.where(eff, mask, np.uint64(0)), axis=1)
    conf = np.nonzero((pc > _popcount(orm)) & (eff.sum(1) <= EXACT_MAX))[0]
    for b in conf.tolist():
        idx = np.nonzero(eff[b])[0]
        s = _pack_py([int(x) for x in mask[b, idx]], [float(x) for x in w[b, idx]])
        sel[b, :] = False
        sel[b, idx[np.asarray(s, bool)]] = True
    return sel, len(conf)


def sample_groups(cand, seeds, return_info=False, want_logq=False, pi_override=None):
    """cand: dict of padded arrays (numpy or torch CPU) c_n [B], c_mask [B, K] int64 (uint64 bits), c_pi [B, K], c_s [B, K]
    (float64 recommended: the sidecar dtype; S0C's packing weights are float64), c_level [B, K], c_inner [B, K, 3] (-1 none).
    seeds: int64 [B] (row_seed). pi_override: optional [B, K] array used instead of c_pi (e.g. c_s0c for the B == A check).
    Returns (tops [B, 6] int64, subs [B, 6, 3] int64) [, info]."""
    n = _np(cand['c_n']).astype(np.int64)
    mask = _np(cand['c_mask']).astype(np.int64).view(np.uint64) if _np(cand['c_mask']).dtype != np.uint64 else _np(cand['c_mask'])
    B, K = mask.shape
    pi = _np(cand['c_pi'] if pi_override is None else pi_override).astype(np.float64)
    s = _np(cand['c_s']).astype(np.float64)
    level = _np(cand['c_level']).astype(np.int64)
    inner = _np(cand['c_inner']).astype(np.int64)
    valid = np.arange(K)[None, :] < n[:, None]
    u = uniforms(seeds, K)
    inc = valid & (u < pi)
    rows = np.arange(B)[:, None]
    eff = inc.copy()
    w = s.copy()
    for q in range(3):
        jj = inner[:, :, q]
        has = (level == 2) & (jj >= 0)
        jc = np.clip(jj, 0, max(K - 1, 0))
        eff &= ~has | inc[rows, jc]
        w = np.where(has, w + s[rows, jc], w)
    sel, nconf = resolve(mask, eff, w, level, inner)
    tops = np.zeros((B, NT_ROW), np.int64)
    subs = np.zeros((B, NT_ROW, NSUB), np.int64)
    bb, jj = np.nonzero(sel)
    ov_t = ov_s = 0
    if len(bb):
        fst = _first_slot(mask[bb, jj])
        o = np.lexsort((fst, bb))
        bb, jj, fst = bb[o], jj[o], fst[o]
        start = np.r_[0, np.nonzero(np.diff(bb))[0] + 1]
        rank = np.arange(len(bb)) - np.repeat(start, np.diff(np.r_[start, len(bb)]))
        keep = rank < NT_ROW
        ov_t = int((~keep).sum())
        tops[bb[keep], rank[keep]] = mask[bb[keep], jj[keep]].view(np.int64)
        l2 = keep & (level[bb, jj] == 2)
        if l2.any():
            b2, j2, r2 = bb[l2], jj[l2], rank[l2]
            im = np.zeros((len(b2), 3), np.uint64)
            ifs = np.full((len(b2), 3), 99, np.int64)
            for q in range(3):
                iq = inner[b2, j2, q]
                okq = iq >= 0
                im[okq, q] = mask[b2[okq], iq[okq]]
                ifs[okq, q] = _first_slot(im[okq, q])
            oq = np.argsort(ifs, axis=1, kind='stable')
            im = np.take_along_axis(im, oq, 1)
            nin = (np.take_along_axis(ifs, oq, 1) < 99).sum(1)
            for q in range(min(3, NSUB)):
                okq = nin > q
                subs[b2[okq], r2[okq], q] = im[okq, q].view(np.int64)
            ov_s = int(np.maximum(nin - NSUB, 0).sum())
    if not return_info:
        return tops, subs
    info = dict(n_sel=int(sel.sum()), n_conflict_rows=int(nconf), overflow=dict(tops=ov_t, subs=ov_s), sel=sel, inc=inc, eff=eff)
    if want_logq:
        info['logq'] = logq_rows(mask, pi, s, level, inner, n, sel)
    return tops, subs, info


# ------------------------------------------------------------------------------------------------ q(z|x) (diagnostics)
def _row_dist(mask, pi, s, level, inner, nexact=14):
    """Exact distribution of the resolved parse of one row (row-local lists): dict {selected index tuple: prob}."""
    n = len(mask)
    rnd = [i for i in range(n) if 0.0 < pi[i] < 1.0]
    if len(rnd) > nexact:
        return None
    dist = {}
    for t in range(1 << len(rnd)):
        inc = [pi[i] >= 1.0 for i in range(n)]
        pr = 1.0
        for b, i in enumerate(rnd):
            on = (t >> b) & 1 == 1
            inc[i] = on
            pr *= pi[i] if on else 1.0 - pi[i]
        idx, mm, ww = [], [], []
        for i in range(n):
            if not inc[i]:
                continue
            w = s[i]
            ok = True
            if level[i] == 2:
                for q in range(3):
                    j = inner[i][q]
                    if j >= 0:
                        if not inc[j]:
                            ok = False
                        else:
                            w += s[j]
            if ok:
                idx.append(i); mm.append(int(mask[i])); ww.append(float(w))
        sel = _pack_py(mm, ww) if idx else []
        key = tuple(i for i, x in zip(idx, sel) if x)
        dist[key] = dist.get(key, 0.0) + pr
    return dist


def logq_rows(mask, pi, s, level, inner, n, sel):
    """Exact log q(z|x) of the drawn selections (whole-row enumeration, <= 14 random candidates; NaN otherwise)."""
    B = len(n)
    out = np.zeros(B)
    for b in range(B):
        k = int(n[b])
        if k == 0:
            continue
        d = _row_dist(mask[b, :k].tolist(), pi[b, :k].tolist(), s[b, :k].tolist(), level[b, :k].tolist(),
                      inner[b, :k].tolist())
        if d is None:
            out[b] = np.nan
            continue
        key = tuple(int(i) for i in np.nonzero(sel[b, :k])[0])
        out[b] = np.log(d.get(key, 0.0)) if d.get(key, 0.0) > 0 else -np.inf
    return out


def entropy_rows(cand, rows=None):
    """Exact H[q(z|x)] per row by whole-row enumeration (diagnostics; the sidecar's row_H is the production value)."""
    n = _np(cand['c_n']).astype(np.int64)
    mask = _np(cand['c_mask']).astype(np.int64).view(np.uint64)
    pi = _np(cand['c_pi']).astype(np.float64); s = _np(cand['c_s']).astype(np.float64)
    level = _np(cand['c_level']).astype(np.int64); inner = _np(cand['c_inner']).astype(np.int64)
    out = np.zeros(len(n))
    for b in (range(len(n)) if rows is None else rows):
        k = int(n[b])
        if k == 0:
            continue
        d = _row_dist(mask[b, :k].tolist(), pi[b, :k].tolist(), s[b, :k].tolist(), level[b, :k].tolist(), inner[b, :k].tolist())
        out[b] = np.nan if d is None else -sum(p * np.log(p) for p in d.values() if p > 0)
    return out


# ------------------------------------------------------------------------------------------------ sidecar helpers
def load_sidecar(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def pad_rows(side, rows=None, K=None):
    """CSR sidecar -> padded cand dict for source rows `rows` (default all), plus row_H. K: pad width (default: max)."""
    ptr = side['c_ptr']
    R = len(ptr) - 1
    rows = np.arange(R) if rows is None else np.asarray(rows, np.int64)
    a = ptr[rows]; nn = ptr[rows + 1] - a
    K = int(nn.max()) if K is None and len(rows) else (K or 0)
    j = np.arange(K)[None, :]
    ok = j < nn[:, None]
    gi = np.where(ok, a[:, None] + j, 0)
    out = dict(c_n=nn.astype(np.int64))
    out['c_mask'] = np.where(ok, side['c_mask'][gi], np.uint64(0)).astype(np.uint64).view(np.int64)
    out['c_pi'] = np.where(ok, side['c_pi'][gi], 0).astype(np.float32)
    out['c_s'] = np.where(ok, side['c_s'][gi], 0).astype(np.float64)
    out['c_level'] = np.where(ok, side['c_level'][gi], 0).astype(np.int8)
    out['c_inner'] = np.where(ok[..., None], side['c_inner'][gi], -1).astype(np.int16)
    for k in ('c_s0c', 'c_qtop', 'c_qin', 'c_bump', 'c_vclass'):
        if k in side:
            out[k] = np.where(ok, side[k][gi], 0 if k != 'c_vclass' else -1)
    if 'row_H' in side:
        out['row_H'] = side['row_H'][rows]
    return out
