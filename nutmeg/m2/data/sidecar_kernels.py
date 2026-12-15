"""Numba/NumPy two-word 128-bit S0P candidate enumeration & signature kernels for ``parse_sidecars``."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

try:
    from numba import njit as _numba_njit

    _HAS_NUMBA = True
except ImportError:
    _numba_njit = None
    _HAS_NUMBA = False


def _njit(*args: Any, **kwargs: Any) -> Callable:
    if _HAS_NUMBA and _numba_njit is not None:
        return _numba_njit(*args, **kwargs)
    if args and callable(args[0]) and len(args) == 1 and not kwargs:
        return args[0]

    def _wrap(fn: Callable) -> Callable:
        return fn

    return _wrap


T = 128
H0 = 2.5e-6
RREL = 2.5e-5
Q1 = 0.1
K1 = 40000
LOGR = math.log1p(RREL)
QMAX = 1.5
KF = K1 + int(math.log(QMAX / Q1) / LOGR) + 1

MAXOBJ = 320
MAXITEM = 512
MAXP = 1400
NEXACT = 14
NMC = 4096
NCC = 12
EXACT_MAX = 48
NODE_CAP = 200000
M64 = np.uint64(0xFFFFFFFFFFFFFFFF)


@_njit(cache=True)
def _fbin(Q: float) -> int:
    if Q < 0.0:
        Q = 0.0
    if Q < Q1:
        return int(Q / H0)
    k = K1 + int(math.log(Q / Q1) / LOGR)
    return -1 if k >= KF else k


@_njit(cache=True)
def _sort3(t1: int, t2: int, t3: int) -> tuple[int, int, int]:
    if t1 > t2:
        t1, t2 = t2, t1
    if t2 > t3:
        t2, t3 = t3, t2
    if t1 > t2:
        t1, t2 = t2, t1
    return t1, t2, t3


@_njit(cache=True, inline="always")
def _mass(e: float, x: float, y: float, z: float) -> float:
    m2 = e * e - x * x - y * y - z * z
    return math.sqrt(m2) if m2 > 0.0 else 0.0


@_njit(cache=True)
def _accept(row: int, k: int, bid: int, b_on, ptab, pline, use_pi: bool, pmin: float):
    if bid < 0 or not b_on[bid]:
        return False, 0.0, 0.0
    P = float(ptab[row, k])
    if use_pi:
        pi = float(pline[row, k])
        return pi > 0.0, P, pi
    return P >= pmin, P, 1.0


@_njit(cache=True)
def _find(par, i: int) -> int:
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


if _HAS_NUMBA:

    @_njit(cache=True, inline="always")
    def _u01(seed: int, j: int) -> float:
        z = np.uint64(seed) ^ (np.uint64(0x9E3779B97F4A7C15) * np.uint64(j + 1))
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)

    @_njit(cache=True, inline="always")
    def _hash_item_u64(a: int) -> np.uint64:
        z = np.uint64(a + 1) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

else:

    def _u01(seed: int, j: int) -> float:
        mask = 0xFFFFFFFFFFFFFFFF
        z = (int(seed) & mask) ^ ((0x9E3779B97F4A7C15 * (int(j) + 1)) & mask)
        z = (z + 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = z ^ (z >> 31)
        return float(z >> 11) * (1.0 / 9007199254740992.0)

    def _hash_item_u64(a: int) -> np.uint64:
        mask = 0xFFFFFFFFFFFFFFFF
        z = ((int(a) + 1) * 0x9E3779B97F4A7C15) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return np.uint64(z ^ (z >> 31))


@_njit(cache=True)
def _pack128(n, mask, maskH, w, sel, order, best_sel, cur, cnt_row):
    for i in range(n):
        order[i] = i
    for i in range(1, n):
        j = i
        while j > 0 and w[order[j - 1]] < w[order[j]]:
            t = order[j - 1]
            order[j - 1] = order[j]
            order[j] = t
            j -= 1
    used = np.uint64(0)
    usedH = np.uint64(0)
    gw = 0.0
    for ii in range(n):
        i = order[ii]
        sel[i] = 0
        if ((mask[i] & used) | (maskH[i] & usedH)) == 0:
            sel[i] = 1
            used |= mask[i]
            usedH |= maskH[i]
            gw += w[i]
    if n <= 1 or n > EXACT_MAX:
        return gw
    anyc = False
    for i in range(n):
        for j in range(i + 1, n):
            if ((mask[i] & mask[j]) | (maskH[i] & maskH[j])) != 0:
                anyc = True
                break
        if anyc:
            break
    if not anyc:
        return gw
    suf = np.zeros(n + 1)
    for ii in range(n - 1, -1, -1):
        suf[ii] = suf[ii + 1] + w[order[ii]]
    best = gw
    for i in range(n):
        best_sel[i] = sel[i]
    depth = 0
    stack_choice = np.zeros(n + 1, np.int64)
    stack_used = np.zeros(n + 1, np.uint64)
    stack_usedH = np.zeros(n + 1, np.uint64)
    stack_w = np.zeros(n + 1)
    nodes = 0
    capped = False
    while depth >= 0:
        nodes += 1
        if nodes > NODE_CAP:
            capped = True
            break
        if depth == n:
            if stack_w[depth] > best + 1e-12:
                best = stack_w[depth]
                for ii in range(n):
                    best_sel[order[ii]] = cur[ii]
            depth -= 1
            continue
        if stack_w[depth] + suf[depth] <= best + 1e-12:
            depth -= 1
            continue
        ch = stack_choice[depth]
        i = order[depth]
        if ch == 0:
            stack_choice[depth] = 1
            if ((mask[i] & stack_used[depth]) | (maskH[i] & stack_usedH[depth])) == 0:
                cur[depth] = 1
                stack_used[depth + 1] = stack_used[depth] | mask[i]
                stack_usedH[depth + 1] = stack_usedH[depth] | maskH[i]
                stack_w[depth + 1] = stack_w[depth] + w[i]
                stack_choice[depth + 1] = 0
                depth += 1
            continue
        if ch == 1:
            stack_choice[depth] = 2
            cur[depth] = 0
            stack_used[depth + 1] = stack_used[depth]
            stack_usedH[depth + 1] = stack_usedH[depth]
            stack_w[depth + 1] = stack_w[depth]
            stack_choice[depth + 1] = 0
            depth += 1
            continue
        depth -= 1
    cnt_row[13] += nodes
    if capped:
        cnt_row[14] += 1
    if best > gw + 1e-9:
        cnt_row[12] += 1
        for i in range(n):
            sel[i] = best_sel[i]
        return best
    return gw


@_njit(cache=True)
def cand_range128(
    r0, r1, p, code, msl, off, elig, row2, row3, bump_of, ptab, pline, b_on, b_tok,
    row_qhi, seedmax, pmin, pobj, use_pi, CC, C_int, C_mask, C_maskH, C_f, C_inn,
):
    O4 = np.zeros((MAXOBJ, 4))
    Om = np.zeros(MAXOBJ)
    Omask = np.zeros(MAXOBJ, np.uint64)
    OmaskH = np.zeros(MAXOBJ, np.uint64)
    Otok = np.zeros(MAXOBJ, np.int64)
    Oit = np.zeros(MAXOBJ, np.int64)
    Pa = np.zeros(MAXP, np.int64)
    Pb = np.zeros(MAXP, np.int64)
    Prow = np.zeros(MAXP, np.int64)
    PQ = np.zeros(MAXP)
    P4 = np.zeros((MAXP, 4))
    Pmm = np.zeros(MAXP)
    Pseed = np.zeros(MAXP, np.bool_)
    nc = 0
    cap = C_int.shape[0]
    for r in range(r0, r1):
        cr = CC[r - r0]
        a0, b0 = off[r], off[r + 1]
        no = 0
        for s in range(a0, b0):
            if elig[s] and no < MAXOBJ:
                O4[no, 0], O4[no, 1], O4[no, 2], O4[no, 3] = p[s, 0], p[s, 1], p[s, 2], p[s, 3]
                Om[no] = msl[s]
                Otok[no] = code[s]
                Oit[no] = -1
                k_ = s - a0
                if k_ < 64:
                    Omask[no] = np.uint64(1) << np.uint64(k_)
                    OmaskH[no] = np.uint64(0)
                else:
                    Omask[no] = np.uint64(0)
                    OmaskH[no] = np.uint64(1) << np.uint64(k_ - 64)
                no += 1
        npart = no
        cr[0] = npart
        if nc + MAXITEM > cap:
            return -1
        npr = 0
        for a in range(npart):
            ta = Otok[a]
            for b in range(a + 1, npart):
                tb = Otok[b]
                key = ta * T + tb if ta <= tb else tb * T + ta
                row = row2[key]
                smax = seedmax[key]
                if row < 0 and smax < 0.0:
                    continue
                cr[1] += 1
                e, x, y, z = O4[a, 0] + O4[b, 0], O4[a, 1] + O4[b, 1], O4[a, 2] + O4[b, 2], O4[a, 3] + O4[b, 3]
                m = _mass(e, x, y, z)
                Q = m - Om[a] - Om[b]
                isseed = Q <= smax
                ispref = row >= 0 and Q <= row_qhi[row]
                if not (isseed or ispref) or npr >= MAXP:
                    continue
                Pa[npr], Pb[npr], Prow[npr] = a, b, (row if ispref else -1)
                PQ[npr], Pmm[npr], Pseed[npr] = Q, m, isseed
                P4[npr, 0], P4[npr, 1], P4[npr, 2], P4[npr, 3] = e, x, y, z
                npr += 1
        ni = 0
        for i in range(npr):
            row = Prow[i]
            if row < 0:
                continue
            k = _fbin(PQ[i])
            if k < 0:
                continue
            bid = bump_of[row, k]
            ok, P, pi = _accept(row, k, bid, b_on, ptab, pline, use_pi, pmin)
            if not ok:
                continue
            if ni >= MAXITEM:
                cr[7] += 1
                continue
            c = nc + ni
            sN = -math.log(max(1.0 - P, 1e-6))
            C_int[c, 0], C_int[c, 1], C_int[c, 2] = r, 1, bid
            C_mask[c] = Omask[Pa[i]] | Omask[Pb[i]]
            C_maskH[c] = OmaskH[Pa[i]] | OmaskH[Pb[i]]
            C_f[c, 0], C_f[c, 1], C_f[c, 2], C_f[c, 3], C_f[c, 4] = PQ[i], P, sN, pi, Pmm[i]
            C_inn[c, 0], C_inn[c, 1], C_inn[c, 2] = -1, -1, -1
            cr[2] += 1
            if b_tok[bid] >= 0 and P >= pobj and no < MAXOBJ:
                O4[no, 0], O4[no, 1], O4[no, 2], O4[no, 3] = P4[i, 0], P4[i, 1], P4[i, 2], P4[i, 3]
                Om[no], Omask[no], OmaskH[no], Otok[no], Oit[no] = Pmm[i], C_mask[c], C_maskH[c], b_tok[bid], ni
                no += 1
            ni += 1
        for i in range(npr):
            if not Pseed[i]:
                continue
            a, b = Pa[i], Pb[i]
            ta, tb = Otok[a], Otok[b]
            for cc in range(b + 1, npart):
                t1, t2, t3 = _sort3(ta, tb, Otok[cc])
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(P4[i, 0] + O4[cc, 0], P4[i, 1] + O4[cc, 1], P4[i, 2] + O4[cc, 2], P4[i, 3] + O4[cc, 3])
                Q = m - Om[a] - Om[b] - Om[cc]
                if Q > row_qhi[row]:
                    continue
                k = _fbin(Q)
                if k < 0:
                    continue
                bid = bump_of[row, k]
                ok, P, pi = _accept(row, k, bid, b_on, ptab, pline, use_pi, pmin)
                if not ok:
                    continue
                if ni >= MAXITEM:
                    cr[7] += 1
                    continue
                c = nc + ni
                sN = -math.log(max(1.0 - P, 1e-6))
                C_int[c, 0], C_int[c, 1], C_int[c, 2] = r, 1, bid
                C_mask[c] = Omask[a] | Omask[b] | Omask[cc]
                C_maskH[c] = OmaskH[a] | OmaskH[b] | OmaskH[cc]
                C_f[c, 0], C_f[c, 1], C_f[c, 2], C_f[c, 3], C_f[c, 4] = Q, P, sN, pi, m
                C_inn[c, 0], C_inn[c, 1], C_inn[c, 2] = -1, -1, -1
                cr[3] += 1
                if b_tok[bid] >= 0 and P >= pobj and no < MAXOBJ:
                    O4[no, 0], O4[no, 1], O4[no, 2], O4[no, 3] = P4[i, 0] + O4[cc, 0], P4[i, 1] + O4[cc, 1], P4[i, 2] + O4[cc, 2], P4[i, 3] + O4[cc, 3]
                    Om[no], Omask[no], OmaskH[no], Otok[no], Oit[no] = m, C_mask[c], C_maskH[c], b_tok[bid], ni
                    no += 1
                ni += 1
        ncomp0, nobj = npart, no
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            for x in range(0, y):
                tx = Otok[x]
                if ((Omask[x] & Omask[y]) | (OmaskH[x] & OmaskH[y])) != 0:
                    continue
                row = row2[tx * T + ty if tx <= ty else ty * T + tx]
                if row < 0:
                    continue
                m = _mass(O4[x, 0] + O4[y, 0], O4[x, 1] + O4[y, 1], O4[x, 2] + O4[y, 2], O4[x, 3] + O4[y, 3])
                Q = m - Om[x] - Om[y]
                if Q > row_qhi[row]:
                    continue
                k = _fbin(Q)
                if k < 0:
                    continue
                bid = bump_of[row, k]
                ok, P, pi = _accept(row, k, bid, b_on, ptab, pline, use_pi, pmin)
                if not ok:
                    continue
                if ni >= MAXITEM:
                    cr[7] += 1
                    continue
                c = nc + ni
                C_int[c, 0], C_int[c, 1], C_int[c, 2] = r, 2, bid
                C_mask[c], C_maskH[c] = Omask[x] | Omask[y], OmaskH[x] | OmaskH[y]
                C_f[c, 0], C_f[c, 1], C_f[c, 2], C_f[c, 3], C_f[c, 4] = Q, P, -math.log(max(1.0 - P, 1e-6)), pi, m
                C_inn[c, 0] = Oit[x] if x >= ncomp0 else Oit[y]
                C_inn[c, 1] = Oit[y] if x >= ncomp0 else -1
                C_inn[c, 2] = -1
                cr[4] += 1
                ni += 1
        for i in range(npr):
            if not Pseed[i]:
                continue
            a, b = Pa[i], Pb[i]
            ta, tb = Otok[a], Otok[b]
            for cc in range(ncomp0, nobj):
                if ((Omask[cc] & (Omask[a] | Omask[b])) | (OmaskH[cc] & (OmaskH[a] | OmaskH[b]))) != 0:
                    continue
                t1, t2, t3 = _sort3(ta, tb, Otok[cc])
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(P4[i, 0] + O4[cc, 0], P4[i, 1] + O4[cc, 1], P4[i, 2] + O4[cc, 2], P4[i, 3] + O4[cc, 3])
                Q = m - Om[a] - Om[b] - Om[cc]
                if Q > row_qhi[row]:
                    continue
                k = _fbin(Q)
                if k < 0:
                    continue
                bid = bump_of[row, k]
                ok, P, pi = _accept(row, k, bid, b_on, ptab, pline, use_pi, pmin)
                if not ok:
                    continue
                if ni >= MAXITEM:
                    cr[7] += 1
                    continue
                c = nc + ni
                C_int[c, 0], C_int[c, 1], C_int[c, 2] = r, 2, bid
                C_mask[c], C_maskH[c] = Omask[a] | Omask[b] | Omask[cc], OmaskH[a] | OmaskH[b] | OmaskH[cc]
                C_f[c, 0], C_f[c, 1], C_f[c, 2], C_f[c, 3], C_f[c, 4] = Q, P, -math.log(max(1.0 - P, 1e-6)), pi, m
                C_inn[c, 0], C_inn[c, 1], C_inn[c, 2] = Oit[cc], -1, -1
                cr[4] += 1
                ni += 1
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            for x in range(0, y):
                tx = Otok[x]
                if ((Omask[x] & Omask[y]) | (OmaskH[x] & OmaskH[y])) != 0:
                    continue
                smax = seedmax[tx * T + ty if tx <= ty else ty * T + tx]
                if smax < 0.0:
                    continue
                e, xx, yy, zz = O4[x, 0] + O4[y, 0], O4[x, 1] + O4[y, 1], O4[x, 2] + O4[y, 2], O4[x, 3] + O4[y, 3]
                if _mass(e, xx, yy, zz) - Om[x] - Om[y] > smax:
                    continue
                mxy, mxyH = Omask[x] | Omask[y], OmaskH[x] | OmaskH[y]
                for z in range(y + 1, nobj):
                    if ((Omask[z] & mxy) | (OmaskH[z] & mxyH)) != 0:
                        continue
                    t1, t2, t3 = _sort3(tx, ty, Otok[z])
                    row = row3[(t1 * T + t2) * T + t3]
                    if row < 0:
                        continue
                    m = _mass(e + O4[z, 0], xx + O4[z, 1], yy + O4[z, 2], zz + O4[z, 3])
                    Q = m - Om[x] - Om[y] - Om[z]
                    if Q > row_qhi[row]:
                        continue
                    k = _fbin(Q)
                    if k < 0:
                        continue
                    bid = bump_of[row, k]
                    ok, P, pi = _accept(row, k, bid, b_on, ptab, pline, use_pi, pmin)
                    if not ok:
                        continue
                    if ni >= MAXITEM:
                        cr[7] += 1
                        continue
                    c = nc + ni
                    C_int[c, 0], C_int[c, 1], C_int[c, 2] = r, 2, bid
                    C_mask[c], C_maskH[c] = mxy | Omask[z], mxyH | OmaskH[z]
                    C_f[c, 0], C_f[c, 1], C_f[c, 2], C_f[c, 3], C_f[c, 4] = Q, P, -math.log(max(1.0 - P, 1e-6)), pi, m
                    q = 0
                    C_inn[c, 0], C_inn[c, 1], C_inn[c, 2] = -1, -1, -1
                    if x >= ncomp0:
                        C_inn[c, q] = Oit[x]
                        q += 1
                    C_inn[c, q] = Oit[y]
                    q += 1
                    C_inn[c, q] = Oit[z]
                    cr[4] += 1
                    ni += 1
        cr[5] = ni
        cr[6] = nobj - npart
        nc += ni
    return nc


@_njit(cache=True)
def row_enum128(n, mask, maskH, level, inn, s, pi, qtop, qin, wsp, cnt):
    par = np.arange(n)
    for i in range(n):
        for j in range(i + 1, n):
            if ((mask[i] & mask[j]) | (maskH[i] & maskH[j])) != 0:
                ri, rj = _find(par, i), _find(par, j)
                if ri != rj:
                    par[ri] = rj
    comp = np.empty(n, np.int64)
    for i in range(n):
        comp[i] = _find(par, i)
        qtop[i], qin[i] = 0.0, 0.0
    H, exact = 0.0, True
    done = np.zeros(n, np.bool_)
    idx = np.empty(n, np.int64)
    loc = np.full(n, -1, np.int64)
    pm, pmH = np.zeros(MAXITEM, np.uint64), np.zeros(MAXITEM, np.uint64)
    pw = np.zeros(MAXITEM)
    sel, order, bsel = np.zeros(MAXITEM, np.int64), np.zeros(MAXITEM, np.int64), np.zeros(MAXITEM, np.int64)
    cur = np.zeros(MAXITEM + 1, np.int64)
    eff_id = np.zeros(MAXITEM, np.int64)
    inc = np.zeros(MAXITEM, np.bool_)
    cntrow = np.zeros(16, np.int64)
    for i0 in range(n):
        if done[i0]:
            continue
        cid = comp[i0]
        m = 0
        for i in range(n):
            if comp[i] == cid:
                done[i] = True
                loc[i] = m
                idx[m] = i
                m += 1
        if m > cnt[8]:
            cnt[8] = m
        rnd = np.empty(m, np.int64)
        nr = 0
        for a in range(m):
            p_ = pi[idx[a]]
            if 0.0 < p_ < 1.0:
                rnd[nr] = a
                nr += 1
        if nr > cnt[9]:
            cnt[9] = nr
        use_mc = nr > NEXACT or m > 64
        nconf = NMC if use_mc else (1 << nr)
        if use_mc:
            exact = False
            cnt[10] += 1
        keys = np.zeros(nconf, np.uint64)
        probs = np.zeros(nconf)
        for t in range(nconf):
            pr = 1.0
            for a in range(m):
                inc[a] = pi[idx[a]] >= 1.0
            for b in range(nr):
                a = rnd[b]
                if use_mc:
                    on = _u01(0x5E65A1 + cid * 1000003 + t, a) < pi[idx[a]]
                else:
                    on = ((t >> b) & 1) == 1
                    pr *= pi[idx[a]] if on else (1.0 - pi[idx[a]])
                inc[a] = on
            if use_mc:
                pr = 1.0 / NMC
            ne = 0
            for a in range(m):
                if not inc[a]:
                    continue
                i = idx[a]
                ok = True
                w = s[i]
                if level[i] == 2:
                    for q in range(3):
                        jj = inn[i, q]
                        if jj >= 0:
                            if loc[jj] < 0 or not inc[loc[jj]]:
                                ok = False
                            else:
                                w += s[jj]
                if not ok:
                    continue
                pm[ne], pmH[ne], pw[ne], eff_id[ne] = mask[i], maskH[i], w, a
                ne += 1
            key = np.uint64(0)
            if ne > 0:
                _pack128(ne, pm, pmH, pw, sel, order, bsel, cur, cntrow)
                cnt[11] += 1
                for e in range(ne):
                    if sel[e] == 1:
                        a = eff_id[e]
                        key = (key | (np.uint64(1) << np.uint64(a))) if a < 64 else (key ^ _hash_item_u64(a))
                        i = idx[a]
                        qtop[i] += pr
                        if level[i] == 2:
                            for q in range(3):
                                jj = inn[i, q]
                                if jj >= 0:
                                    qin[jj] += pr
            keys[t], probs[t] = key, pr
        o = np.argsort(keys)
        acc, last = 0.0, keys[o[0]]
        for t in range(nconf):
            k = keys[o[t]]
            if k != last:
                if acc > 0.0:
                    H -= acc * math.log(acc)
                acc, last = 0.0, k
            acc += probs[o[t]]
        if acc > 0.0:
            H -= acc * math.log(acc)
        for a in range(m):
            loc[idx[a]] = -1
    return H, exact


@_njit(cache=True)
def enum_rows128(R, c_ptr, mask, maskH, level, inn, s, pi, qtop, qin, H, Hex, cnt):
    wsp = np.zeros(1)
    for r in range(R):
        a, b = c_ptr[r], c_ptr[r + 1]
        if b == a:
            H[r], Hex[r] = 0.0, 1
            continue
        h, ex = row_enum128(b - a, mask[a:b], maskH[a:b], level[a:b], inn[a:b], s[a:b], pi[a:b], qtop[a:b], qin[a:b], wsp, cnt)
        H[r], Hex[r] = h, (1 if ex else 0)
    return 0


def _mix_u64(x):
    arr = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        z = arr + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def signatures128(c_row, c_mask, c_inner, c_ptr, code, off, c_mask_hi=None):
    C = len(c_row)
    cnt = np.zeros((C, 25), np.int64)
    if C == 0:
        return np.zeros(0, np.uint64), {}
    bits = ((c_mask[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
    if c_mask_hi is not None:
        bits_hi = ((c_mask_hi[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
        bits = np.concatenate((bits, bits_hi), axis=1)
    ci, si = np.nonzero(bits)
    np.add.at(cnt, (ci, code[off[c_row[ci]] + si].astype(np.int64)), 1)
    c_u = cnt.astype(np.uint64)
    lo, hi = np.zeros(len(c_u), np.uint64), np.zeros(len(c_u), np.uint64)
    for s in range(16):
        lo |= c_u[:, s] << np.uint64(4 * s)
    for s in range(16, 25):
        hi |= c_u[:, s] << np.uint64(4 * (s - 16))
    gidx = np.where(c_inner >= 0, c_ptr[c_row][:, None] + c_inner, -1)
    ilo = np.where(gidx >= 0, lo[np.clip(gidx, 0, None)], M64)
    ihi = np.where(gidx >= 0, hi[np.clip(gidx, 0, None)], M64)
    H_, L_ = ihi.copy(), ilo.copy()
    for a, b in ((0, 1), (1, 2), (0, 1)):
        sw = (H_[:, a] > H_[:, b]) | ((H_[:, a] == H_[:, b]) & (L_[:, a] > L_[:, b]))
        ha, la = H_[sw, a].copy(), L_[sw, a].copy()
        H_[sw, a], L_[sw, a] = H_[sw, b], L_[sw, b]
        H_[sw, b], L_[sw, b] = ha, la
    with np.errstate(over="ignore"):
        sig = _mix_u64(lo) ^ (_mix_u64(hi + np.uint64(1)) * np.uint64(3))
        for j in range(3):
            sig = _mix_u64(sig ^ _mix_u64(L_[:, j] + np.uint64(7 + j)) ^ (_mix_u64(H_[:, j] + np.uint64(11 + j)) * np.uint64(5)))
    table = {}
    us, ui = np.unique(sig, return_index=True)
    for h, i in zip(us.tolist(), ui.tolist()):
        top = [s for s in range(25) for _ in range(int(cnt[i, s]))]
        inn = []
        for j in range(3):
            if L_[i, j] == M64:
                continue
            l_, h_ = int(L_[i, j]), int(H_[i, j])
            ms = [s for s in range(16) for _ in range((l_ >> (4 * s)) & 15)] + [
                s for s in range(16, 25) for _ in range((h_ >> (4 * (s - 16))) & 15)
            ]
            inn.append(ms)
        table[int(h)] = (top, inn)
    return sig, table


def warmup_cap120_kernels() -> None:
    p = np.zeros((2, 4), dtype=np.float64)
    p[:, 0] = 1.0
    cap_buf = MAXITEM + 4
    cand_range128(
        0, 1, p, np.zeros(2, dtype=np.int8), np.zeros(2, dtype=np.float64),
        np.array([0, 2], dtype=np.int64), np.array([False, False], dtype=np.bool_),
        np.full(T * T, -1, dtype=np.int64), np.full(T * T * T, -1, dtype=np.int64),
        np.full((1, 2), -1, dtype=np.int64), np.zeros((1, 2), dtype=np.float32),
        np.zeros((1, 2), dtype=np.float32), np.zeros(1, dtype=np.bool_),
        np.full(1, -1, dtype=np.int64), np.full(1, -1.0, dtype=np.float64),
        np.full(T * T, -1.0, dtype=np.float64), 0.0, 0.5, True,
        np.zeros((1, NCC), dtype=np.int64), np.zeros((cap_buf, 3), dtype=np.int64),
        np.zeros(cap_buf, dtype=np.uint64), np.zeros(cap_buf, dtype=np.uint64),
        np.zeros((cap_buf, 5), dtype=np.float64), np.zeros((cap_buf, 3), dtype=np.int64),
    )
    enum_rows128(
        1, np.array([0, 0], dtype=np.int64), np.zeros(1, dtype=np.uint64), np.zeros(1, dtype=np.uint64),
        np.zeros(1, dtype=np.int64), np.zeros((1, 3), dtype=np.int64), np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.int8), np.zeros(NCC, dtype=np.int64),
    )
