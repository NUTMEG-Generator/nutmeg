"""Test 65 S0P: candidate generation (numba, CPU) and exact parse marginals / entropy. Blind: reads only the S0P tables.

cand_range(...) is t61parse.parse_range stages 1-3 with two changes (and the SAME candidate order):
  * a candidate is any group on an active bump with pi_line > 0 (use_pi=True; S0P), or with purity P >= pmin (use_pi=False:
    the S0C rule, pi := 1, used for the S0C equivalence check);
  * a level-1 candidate is a composite OBJECT (a possible member of level-2 candidates) iff its bump has a token and
    P >= pobj (S0P: pobj = P_OBJ = 0.5, the discovery object rule; S0C mode: pobj = pmin).
Packing is NOT done here: the candidates are written out and the random parse is drawn later (source65/parse65.py).

row_enum(...) gives, per row, the exact distribution of the resolved random parse: every candidate is included
independently with probability pi (pi >= 1: always), a level-2 candidate is effective only if all its inner candidates are
included, and the effective set is resolved by t61parse._pack (max sum of weights, member-disjoint; weight = s_N, plus the
inner candidates' s_N for level 2). The resolution factorises over conflict components (candidates sharing a member), so
q(z|x) is enumerated per component over its random candidates (2^n, n <= NEXACT); larger components use NMC deterministic
Monte Carlo draws (flagged). Outputs: marginal P(top-level group) and P(inner group) per candidate and H[q] per row.
Stated approximation: packing a component alone equals packing the whole row except for exact weight ties broken across
components (measure zero up to the clip of P at 0.999999; the sampler itself always packs the whole row as S0C does).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

import t61core as K
import t61parse as PA

MAXOBJ = 320
MAXITEM = 512
MAXP = 1400
NEXACT = 14
NMC = 4096
NCC = 12
CC_NAMES = ('n_part', 'pairs_keyed', 'pair_items', 'trip_items', 'l2_items', 'items', 'objects', 'item_overflow',
            'comp_max', 'rand_max', 'mc_rows', 'enum_packs')
T = K.T


@njit(cache=True, inline='always')
def _mass(e, x, y, z):
    m2 = e * e - x * x - y * y - z * z
    return math.sqrt(m2) if m2 > 0.0 else 0.0


@njit(cache=True)
def _accept(row, k, bid, b_on, ptab, pline, use_pi, pmin):
    if bid < 0 or not b_on[bid]:
        return False, 0.0, 0.0
    P = ptab[row, k]
    if use_pi:
        pi = pline[row, k]
        return pi > 0.0, P, pi
    return P >= pmin, P, 1.0


@njit(cache=True)
def cand_range(r0, r1, p, code, msl, off, elig, row2, row3, bump_of, ptab, pline, b_on, b_tok, row_qhi, seedmax,
               pmin, pobj, use_pi, CC, C_int, C_mask, C_f, C_inn):
    """C_int [c, 3]: row, level, bump; C_mask [c]; C_f [c, 5]: Q, P, s_N, pi, mass; C_inn [c, 3]: row-local inner
    candidate indices (-1). Returns (number of candidates, -1 on capacity overflow)."""
    O4 = np.zeros((MAXOBJ, 4)); Om = np.zeros(MAXOBJ); Omask = np.zeros(MAXOBJ, np.uint64); Otok = np.zeros(MAXOBJ, np.int64)
    Oit = np.zeros(MAXOBJ, np.int64)
    Pa = np.zeros(MAXP, np.int64); Pb = np.zeros(MAXP, np.int64); Prow = np.zeros(MAXP, np.int64); PQ = np.zeros(MAXP)
    P4 = np.zeros((MAXP, 4)); Pmm = np.zeros(MAXP); Pseed = np.zeros(MAXP, np.bool_)
    nc = 0
    cap = C_int.shape[0]
    for r in range(r0, r1):
        cr = CC[r - r0]
        a0 = off[r]; b0 = off[r + 1]
        no = 0
        for s in range(a0, b0):
            if elig[s] and no < MAXOBJ:
                O4[no, 0] = p[s, 0]; O4[no, 1] = p[s, 1]; O4[no, 2] = p[s, 2]; O4[no, 3] = p[s, 3]
                Om[no] = msl[s]; Omask[no] = np.uint64(1) << np.uint64(s - a0); Otok[no] = code[s]; Oit[no] = -1
                no += 1
        npart = no
        cr[0] = npart
        c0 = nc
        if nc + MAXITEM > cap:
            return -1
        # ---------------- stage 1: pairs (as parse_range)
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
                e = O4[a, 0] + O4[b, 0]; x = O4[a, 1] + O4[b, 1]; y = O4[a, 2] + O4[b, 2]; z = O4[a, 3] + O4[b, 3]
                m = _mass(e, x, y, z)
                Q = m - Om[a] - Om[b]
                isseed = Q <= smax
                ispref = row >= 0 and Q <= row_qhi[row]
                if not (isseed or ispref) or npr >= MAXP:
                    continue
                Pa[npr] = a; Pb[npr] = b; Prow[npr] = row if ispref else -1; PQ[npr] = Q
                P4[npr, 0] = e; P4[npr, 1] = x; P4[npr, 2] = y; P4[npr, 3] = z; Pmm[npr] = m; Pseed[npr] = isseed
                npr += 1
        ni = 0
        # ---------------- stage 2: pair items
        for i in range(npr):
            row = Prow[i]
            if row < 0:
                continue
            k = K.fbin(PQ[i])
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
            C_int[c, 0] = r; C_int[c, 1] = 1; C_int[c, 2] = bid; C_mask[c] = Omask[Pa[i]] | Omask[Pb[i]]
            C_f[c, 0] = PQ[i]; C_f[c, 1] = P; C_f[c, 2] = sN; C_f[c, 3] = pi; C_f[c, 4] = Pmm[i]
            C_inn[c, 0] = -1; C_inn[c, 1] = -1; C_inn[c, 2] = -1
            cr[2] += 1
            if b_tok[bid] >= 0 and P >= pobj and no < MAXOBJ:
                O4[no, 0] = P4[i, 0]; O4[no, 1] = P4[i, 1]; O4[no, 2] = P4[i, 2]; O4[no, 3] = P4[i, 3]
                Om[no] = Pmm[i]; Omask[no] = C_mask[c]; Otok[no] = b_tok[bid]; Oit[no] = ni
                no += 1
            ni += 1
        # ---------------- stage 3a: flat triples (seed pair + particle c > b)
        for i in range(npr):
            if not Pseed[i]:
                continue
            a = Pa[i]; b = Pb[i]
            ta = Otok[a]; tb = Otok[b]
            for cc in range(b + 1, npart):
                tc = Otok[cc]
                t1, t2, t3 = K._sort3(ta, tb, tc)
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(P4[i, 0] + O4[cc, 0], P4[i, 1] + O4[cc, 1], P4[i, 2] + O4[cc, 2], P4[i, 3] + O4[cc, 3])
                Q = m - Om[a] - Om[b] - Om[cc]
                if Q > row_qhi[row]:
                    continue
                k = K.fbin(Q)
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
                C_int[c, 0] = r; C_int[c, 1] = 1; C_int[c, 2] = bid; C_mask[c] = Omask[a] | Omask[b] | Omask[cc]
                C_f[c, 0] = Q; C_f[c, 1] = P; C_f[c, 2] = sN; C_f[c, 3] = pi; C_f[c, 4] = m
                C_inn[c, 0] = -1; C_inn[c, 1] = -1; C_inn[c, 2] = -1
                cr[3] += 1
                if b_tok[bid] >= 0 and P >= pobj and no < MAXOBJ:
                    O4[no, 0] = P4[i, 0] + O4[cc, 0]; O4[no, 1] = P4[i, 1] + O4[cc, 1]
                    O4[no, 2] = P4[i, 2] + O4[cc, 2]; O4[no, 3] = P4[i, 3] + O4[cc, 3]
                    Om[no] = m; Omask[no] = C_mask[c]; Otok[no] = b_tok[bid]; Oit[no] = ni
                    no += 1
                ni += 1
        ncomp0 = npart
        nobj = no
        # ---------------- stage 3b: level-2 pairs (x, y), y composite, x < y
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            for x in range(0, y):
                tx = Otok[x]
                if (Omask[x] & Omask[y]) != 0:
                    continue
                key = tx * T + ty if tx <= ty else ty * T + tx
                row = row2[key]
                if row < 0:
                    continue
                m = _mass(O4[x, 0] + O4[y, 0], O4[x, 1] + O4[y, 1], O4[x, 2] + O4[y, 2], O4[x, 3] + O4[y, 3])
                Q = m - Om[x] - Om[y]
                if Q > row_qhi[row]:
                    continue
                k = K.fbin(Q)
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
                C_int[c, 0] = r; C_int[c, 1] = 2; C_int[c, 2] = bid; C_mask[c] = Omask[x] | Omask[y]
                C_f[c, 0] = Q; C_f[c, 1] = P; C_f[c, 2] = -math.log(max(1.0 - P, 1e-6)); C_f[c, 3] = pi; C_f[c, 4] = m
                C_inn[c, 0] = Oit[x] if x >= ncomp0 else Oit[y]
                C_inn[c, 1] = Oit[y] if x >= ncomp0 else -1
                C_inn[c, 2] = -1
                cr[4] += 1
                ni += 1
        # ---------------- stage 3c: level-2 triples, case 1: particle seed pair + composite c
        for i in range(npr):
            if not Pseed[i]:
                continue
            a = Pa[i]; b = Pb[i]
            ta = Otok[a]; tb = Otok[b]
            for cc in range(ncomp0, nobj):
                tc = Otok[cc]
                if (Omask[cc] & (Omask[a] | Omask[b])) != 0:
                    continue
                t1, t2, t3 = K._sort3(ta, tb, tc)
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(P4[i, 0] + O4[cc, 0], P4[i, 1] + O4[cc, 1], P4[i, 2] + O4[cc, 2], P4[i, 3] + O4[cc, 3])
                Q = m - Om[a] - Om[b] - Om[cc]
                if Q > row_qhi[row]:
                    continue
                k = K.fbin(Q)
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
                C_int[c, 0] = r; C_int[c, 1] = 2; C_int[c, 2] = bid; C_mask[c] = Omask[a] | Omask[b] | Omask[cc]
                C_f[c, 0] = Q; C_f[c, 1] = P; C_f[c, 2] = -math.log(max(1.0 - P, 1e-6)); C_f[c, 3] = pi; C_f[c, 4] = m
                C_inn[c, 0] = Oit[cc]; C_inn[c, 1] = -1; C_inn[c, 2] = -1
                cr[4] += 1
                ni += 1
        # ---------------- stage 3d: level-2 triples, case 2: seed (x, y), y composite, x < y; z > y composite
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            for x in range(0, y):
                tx = Otok[x]
                if (Omask[x] & Omask[y]) != 0:
                    continue
                key = tx * T + ty if tx <= ty else ty * T + tx
                smax = seedmax[key]
                if smax < 0.0:
                    continue
                e = O4[x, 0] + O4[y, 0]; xx = O4[x, 1] + O4[y, 1]; yy = O4[x, 2] + O4[y, 2]; zz = O4[x, 3] + O4[y, 3]
                if _mass(e, xx, yy, zz) - Om[x] - Om[y] > smax:
                    continue
                mxy = Omask[x] | Omask[y]
                for z in range(y + 1, nobj):
                    tz = Otok[z]
                    if (Omask[z] & mxy) != 0:
                        continue
                    t1, t2, t3 = K._sort3(tx, ty, tz)
                    row = row3[(t1 * T + t2) * T + t3]
                    if row < 0:
                        continue
                    m = _mass(e + O4[z, 0], xx + O4[z, 1], yy + O4[z, 2], zz + O4[z, 3])
                    Q = m - Om[x] - Om[y] - Om[z]
                    if Q > row_qhi[row]:
                        continue
                    k = K.fbin(Q)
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
                    C_int[c, 0] = r; C_int[c, 1] = 2; C_int[c, 2] = bid; C_mask[c] = mxy | Omask[z]
                    C_f[c, 0] = Q; C_f[c, 1] = P; C_f[c, 2] = -math.log(max(1.0 - P, 1e-6)); C_f[c, 3] = pi; C_f[c, 4] = m
                    q = 0
                    C_inn[c, 0] = -1; C_inn[c, 1] = -1; C_inn[c, 2] = -1
                    if x >= ncomp0:
                        C_inn[c, q] = Oit[x]; q += 1
                    C_inn[c, q] = Oit[y]; q += 1
                    C_inn[c, q] = Oit[z]
                    cr[4] += 1
                    ni += 1
        cr[5] = ni
        cr[6] = nobj - npart
        nc += ni
    return nc


# ------------------------------------------------------------------------------------------------ exact parse distribution
@njit(cache=True)
def _find(par, i):
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i


@njit(cache=True, inline='always')
def _u01(seed, j):
    z = (np.uint64(seed) ^ (np.uint64(0x9E3779B97F4A7C15) * np.uint64(j + 1)))
    z = z + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def row_enum(n, mask, level, inn, s, pi, qtop, qin, wsp, cnt):
    """Exact (or MC) marginals for one row's n candidates (row-local arrays). Returns (H, exact flag)."""
    par = np.arange(n)
    for i in range(n):
        for j in range(i + 1, n):
            if (mask[i] & mask[j]) != 0:
                ri = _find(par, i); rj = _find(par, j)
                if ri != rj:
                    par[ri] = rj
    comp = np.empty(n, np.int64)
    for i in range(n):
        comp[i] = _find(par, i)
        qtop[i] = 0.0; qin[i] = 0.0
    H = 0.0
    exact = True
    done = np.zeros(n, np.bool_)
    idx = np.empty(n, np.int64)
    loc = np.full(n, -1, np.int64)
    pm = np.zeros(MAXITEM, np.uint64); pw = np.zeros(MAXITEM); sel = np.zeros(MAXITEM, np.int64)
    order = np.zeros(MAXITEM, np.int64); bsel = np.zeros(MAXITEM, np.int64); cur = np.zeros(MAXITEM + 1, np.int64)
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
            if p_ > 0.0 and p_ < 1.0:
                rnd[nr] = a; nr += 1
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
            # inclusion pattern
            pr = 1.0
            for a in range(m):
                inc[a] = pi[idx[a]] >= 1.0
            for b in range(nr):
                a = rnd[b]
                if use_mc:
                    on = _u01(0x5E65A1 + cid * 1000003 + t, a) < pi[idx[a]]
                else:
                    on = ((t >> b) & 1) == 1
                inc[a] = on
                if not use_mc:
                    pr *= pi[idx[a]] if on else (1.0 - pi[idx[a]])
            if use_mc:
                pr = 1.0 / NMC
            # effective items (level 2 needs its inner candidates), in row order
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
                pm[ne] = mask[i]; pw[ne] = w; eff_id[ne] = a
                ne += 1
            key = np.uint64(0)
            if ne > 0:
                PA._pack(ne, pm, pw, sel, order, bsel, cur, cntrow)
                cnt[11] += 1
                for e in range(ne):
                    if sel[e] == 1:
                        a = eff_id[e]
                        key |= np.uint64(1) << np.uint64(a)
                        i = idx[a]
                        qtop[i] += pr
                        if level[i] == 2:
                            for q in range(3):
                                jj = inn[i, q]
                                if jj >= 0:
                                    qin[jj] += pr
            keys[t] = key
            probs[t] = pr
        o = np.argsort(keys)
        acc = 0.0
        last = keys[o[0]]
        for t in range(nconf):
            k = keys[o[t]]
            if k != last:
                if acc > 0.0:
                    H -= acc * math.log(acc)
                acc = 0.0
                last = k
            acc += probs[o[t]]
        if acc > 0.0:
            H -= acc * math.log(acc)
        for a in range(m):
            loc[idx[a]] = -1
    return H, exact


@njit(cache=True)
def enum_rows(R, c_ptr, mask, level, inn, s, pi, qtop, qin, H, Hex, cnt):
    wsp = np.zeros(1)
    for r in range(R):
        a = c_ptr[r]; b = c_ptr[r + 1]
        if b == a:
            H[r] = 0.0; Hex[r] = 1
            continue
        h, ex = row_enum(b - a, mask[a:b], level[a:b], inn[a:b], s[a:b], pi[a:b], qtop[a:b], qin[a:b], wsp, cnt)
        H[r] = h; Hex[r] = 1 if ex else 0
    return 0
