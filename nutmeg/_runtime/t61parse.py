"""Test 61 Stage 0: the parse (numba, CPU). Blind: reads only the scorer tables (tables.npz). No PDG masses, no windows.

parse_range(...) parses events r0..r1-1 into a flat group list:
  G_int [g, 6]: event, group id within event, parent group id (-1 top level), table row, bump id, level (1/2)
  G_mask [g]  : member slots (bit s = slot s of the event), G_f [g, 3]: Q (GeV), purity P, narrow log-ratio s_N
and per-event counters CNT [R, NCNT] (candidates after each prune; packing bookkeeping).

Stages (stop = 1..4 gives cumulative work for the per-stage throughput):
 1 pairs      all eligible particle pairs: species key -> class row; kinematics for pairs whose class has an active narrow
              bump or that can seed an active triple class; pre-filter Q <= row_qhi (largest active bump edge of the class)
 2 scoring    O(1) table lookups for the pre-filtered pairs; purity pruning P >= P_min on an active (sigma <= w_max) bump;
              surviving pairs are level-1 candidates and, if their bump has a token, composite objects
 3 extension  flat triples: compact seed pair (Q <= seedmax) + particle c > b, pre-filter, lookup, prune -> level-1
              candidates/objects; level-2 groups: object pairs and triples with >= 1 composite member (disjoint members,
              depth <= 2), same pre-filter / lookup / prune
 4 packing    items = level-1 candidates (weight s_N) and level-2 candidates (weight s_N + sum of their composite members'
              s_N); max-weight set of member-disjoint items: greedy by weight, then exact branch and bound when the item
              count is <= EXACT_MAX (flag when greedy was not optimal or the search was capped)
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

import t61core as K

MAXOBJ = K.MAXOBJ
MAXITEM = 256
MAXP = 700
EXACT_MAX = 48
NODE_CAP = 200000
NCNT = 16
CNT_NAMES = ('n_part', 'pairs_all', 'pairs_keyed', 'pairs_pref', 'seeds', 'pair_cand', 'trip_pref', 'trip_cand',
             'l2_pref', 'l2_cand', 'items', 'selected', 'greedy_suboptimal', 'bb_nodes', 'bb_capped', 'objects')
T = K.T


@njit(cache=True, inline='always')
def _mass(e, x, y, z):
    m2 = e * e - x * x - y * y - z * z
    return math.sqrt(m2) if m2 > 0.0 else 0.0


@njit(cache=True)
def _pack(n, mask, w, sel, order, best_sel, cur, cnt_row):
    """Max-weight member-disjoint subset of n items. Greedy by weight, then exact DFS branch and bound."""
    # order by weight (desc)
    for i in range(n):
        order[i] = i
    for i in range(1, n):                     # insertion sort (n small)
        j = i
        while j > 0 and w[order[j - 1]] < w[order[j]]:
            t = order[j - 1]; order[j - 1] = order[j]; order[j] = t
            j -= 1
    used = np.uint64(0)
    gw = 0.0
    for ii in range(n):
        i = order[ii]
        sel[i] = 0
        if (mask[i] & used) == 0:
            sel[i] = 1
            used |= mask[i]
            gw += w[i]
    if n <= 1 or n > EXACT_MAX:
        return gw
    # conflicts at all?
    anyc = False
    for i in range(n):
        for j in range(i + 1, n):
            if (mask[i] & mask[j]) != 0:
                anyc = True
                break
        if anyc:
            break
    if not anyc:
        return gw
    # exact DFS over items in weight order; suffix sums as bound
    suf = np.zeros(n + 1)
    for ii in range(n - 1, -1, -1):
        suf[ii] = suf[ii + 1] + w[order[ii]]
    best = gw
    for i in range(n):
        best_sel[i] = sel[i]
    # explicit stack: decision index, include flag
    depth = 0
    stack_choice = np.zeros(n + 1, np.int64)      # 0 = try include next, 1 = try exclude next, 2 = done
    stack_used = np.zeros(n + 1, np.uint64)
    stack_w = np.zeros(n + 1)
    stack_used[0] = 0
    stack_w[0] = 0.0
    stack_choice[0] = 0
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
            if (mask[i] & stack_used[depth]) == 0:
                cur[depth] = 1
                stack_used[depth + 1] = stack_used[depth] | mask[i]
                stack_w[depth + 1] = stack_w[depth] + w[i]
                stack_choice[depth + 1] = 0
                depth += 1
            continue
        if ch == 1:
            stack_choice[depth] = 2
            cur[depth] = 0
            stack_used[depth + 1] = stack_used[depth]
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


@njit(cache=True)
def parse_range(r0, r1, p, code, msl, off, elig, row2, row3, bump_of, ptab, b_on, b_tok, b_row, row_qhi, seedmax, tok_kind,
                pmin, stop, CNT, G_int, G_mask, G_f):
    O4 = np.zeros((MAXOBJ, 4)); Om = np.zeros(MAXOBJ); Omask = np.zeros(MAXOBJ, np.uint64); Otok = np.zeros(MAXOBJ, np.int64)
    Os = np.zeros(MAXOBJ); Ob = np.zeros(MAXOBJ, np.int64); Oq = np.zeros(MAXOBJ); Op = np.zeros(MAXOBJ)
    Pa = np.zeros(MAXP, np.int64); Pb = np.zeros(MAXP, np.int64); Prow = np.zeros(MAXP, np.int64); PQ = np.zeros(MAXP)
    P4 = np.zeros((MAXP, 4)); Pmm = np.zeros(MAXP); Pseed = np.zeros(MAXP, np.bool_)
    It_mask = np.zeros(MAXITEM, np.uint64); It_w = np.zeros(MAXITEM); It_kind = np.zeros(MAXITEM, np.int64)
    It_obj = np.zeros(MAXITEM, np.int64); It_m = np.zeros((MAXITEM, 3), np.int64); It_bump = np.zeros(MAXITEM, np.int64)
    It_Q = np.zeros(MAXITEM); It_P = np.zeros(MAXITEM); It_s = np.zeros(MAXITEM)
    sel = np.zeros(MAXITEM, np.int64); order = np.zeros(MAXITEM, np.int64); bsel = np.zeros(MAXITEM, np.int64)
    cur = np.zeros(MAXITEM + 1, np.int64)
    ng = 0
    chk = 0.0
    gcap = G_int.shape[0]
    for r in range(r0, r1):
        cr = CNT[r - r0]
        a0 = off[r]; b0 = off[r + 1]
        no = 0
        for s in range(a0, b0):
            if elig[s] and no < MAXOBJ:
                O4[no, 0] = p[s, 0]; O4[no, 1] = p[s, 1]; O4[no, 2] = p[s, 2]; O4[no, 3] = p[s, 3]
                Om[no] = msl[s]; Omask[no] = np.uint64(1) << np.uint64(s - a0); Otok[no] = code[s]
                Os[no] = 0.0; Ob[no] = -1; Oq[no] = 0.0; Op[no] = 0.0
                no += 1
        npart = no
        cr[0] = npart
        cr[1] = npart * (npart - 1) // 2
        # ---------------- stage 1: pairs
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
                cr[2] += 1
                e = O4[a, 0] + O4[b, 0]; x = O4[a, 1] + O4[b, 1]; y = O4[a, 2] + O4[b, 2]; z = O4[a, 3] + O4[b, 3]
                m = _mass(e, x, y, z)
                Q = m - Om[a] - Om[b]
                isseed = Q <= smax
                ispref = row >= 0 and Q <= row_qhi[row]
                if not (isseed or ispref) or npr >= MAXP:
                    continue
                Pa[npr] = a; Pb[npr] = b; Prow[npr] = row if ispref else -1; PQ[npr] = Q
                P4[npr, 0] = e; P4[npr, 1] = x; P4[npr, 2] = y; P4[npr, 3] = z; Pmm[npr] = m; Pseed[npr] = isseed
                if ispref:
                    cr[3] += 1
                if isseed:
                    cr[4] += 1
                npr += 1
                chk += Q
        if stop <= 1:
            continue
        # ---------------- stage 2: score pairs
        ni = 0
        for i in range(npr):
            row = Prow[i]
            if row < 0:
                continue
            k = K.fbin(PQ[i])
            if k < 0:
                continue
            bid = bump_of[row, k]
            if bid < 0 or not b_on[bid]:
                continue
            P = ptab[row, k]
            if P < pmin:
                continue
            cr[5] += 1
            if no < MAXOBJ and ni < MAXITEM:
                O4[no, 0] = P4[i, 0]; O4[no, 1] = P4[i, 1]; O4[no, 2] = P4[i, 2]; O4[no, 3] = P4[i, 3]
                Om[no] = Pmm[i]; Omask[no] = Omask[Pa[i]] | Omask[Pb[i]]; Otok[no] = b_tok[bid]
                Os[no] = -math.log(max(1.0 - P, 1e-6)); Ob[no] = bid; Oq[no] = PQ[i]; Op[no] = P
                It_mask[ni] = Omask[no]; It_w[ni] = Os[no]; It_kind[ni] = 1; It_obj[ni] = no
                ni += 1
                no += 1
        if stop <= 2:
            chk += ni
            continue
        # ---------------- stage 3: extension
        # flat triples: particle seed + particle c > b
        for i in range(npr):
            if not Pseed[i]:
                continue
            a = Pa[i]; b = Pb[i]
            ta = Otok[a]; tb = Otok[b]
            for c in range(b + 1, npart):
                tc = Otok[c]
                t1, t2, t3 = K._sort3(ta, tb, tc)
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(P4[i, 0] + O4[c, 0], P4[i, 1] + O4[c, 1], P4[i, 2] + O4[c, 2], P4[i, 3] + O4[c, 3])
                Q = m - Om[a] - Om[b] - Om[c]
                if Q > row_qhi[row]:
                    continue
                cr[6] += 1
                k = K.fbin(Q)
                if k < 0:
                    continue
                bid = bump_of[row, k]
                if bid < 0 or not b_on[bid]:
                    continue
                P = ptab[row, k]
                if P < pmin:
                    continue
                cr[7] += 1
                if no < MAXOBJ and ni < MAXITEM:
                    O4[no, 0] = P4[i, 0] + O4[c, 0]; O4[no, 1] = P4[i, 1] + O4[c, 1]
                    O4[no, 2] = P4[i, 2] + O4[c, 2]; O4[no, 3] = P4[i, 3] + O4[c, 3]
                    Om[no] = m; Omask[no] = Omask[a] | Omask[b] | Omask[c]; Otok[no] = b_tok[bid]
                    Os[no] = -math.log(max(1.0 - P, 1e-6)); Ob[no] = bid; Oq[no] = Q; Op[no] = P
                    It_mask[ni] = Omask[no]; It_w[ni] = Os[no]; It_kind[ni] = 1; It_obj[ni] = no
                    ni += 1
                    no += 1
        ncomp0 = npart
        nobj = no
        # level-2 pairs: (x, y) with y a composite with token, x < y any object with token, disjoint
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            if ty < 0:
                continue
            for x in range(0, y):
                tx = Otok[x]
                if tx < 0 or (Omask[x] & Omask[y]) != 0:
                    continue
                key = tx * T + ty if tx <= ty else ty * T + tx
                row = row2[key]
                if row < 0:
                    continue
                m = _mass(O4[x, 0] + O4[y, 0], O4[x, 1] + O4[y, 1], O4[x, 2] + O4[y, 2], O4[x, 3] + O4[y, 3])
                Q = m - Om[x] - Om[y]
                if Q > row_qhi[row]:
                    continue
                cr[8] += 1
                k = K.fbin(Q)
                if k < 0:
                    continue
                bid = bump_of[row, k]
                if bid < 0 or not b_on[bid]:
                    continue
                P = ptab[row, k]
                if P < pmin:
                    continue
                cr[9] += 1
                if ni < MAXITEM:
                    sN = -math.log(max(1.0 - P, 1e-6))
                    It_mask[ni] = Omask[x] | Omask[y]; It_w[ni] = sN + Os[x] + Os[y]; It_kind[ni] = 2
                    It_m[ni, 0] = x; It_m[ni, 1] = y; It_m[ni, 2] = -1; It_bump[ni] = bid; It_Q[ni] = Q; It_P[ni] = P
                    It_s[ni] = sN
                    ni += 1
        # level-2 triples, case 1: particle seed pair (from stage 1) + composite c
        for i in range(npr):
            if not Pseed[i]:
                continue
            a = Pa[i]; b = Pb[i]
            ta = Otok[a]; tb = Otok[b]
            for c in range(ncomp0, nobj):
                tc = Otok[c]
                if tc < 0 or (Omask[c] & (Omask[a] | Omask[b])) != 0:
                    continue
                t1, t2, t3 = K._sort3(ta, tb, tc)
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(P4[i, 0] + O4[c, 0], P4[i, 1] + O4[c, 1], P4[i, 2] + O4[c, 2], P4[i, 3] + O4[c, 3])
                Q = m - Om[a] - Om[b] - Om[c]
                if Q > row_qhi[row]:
                    continue
                cr[8] += 1
                k = K.fbin(Q)
                if k < 0:
                    continue
                bid = bump_of[row, k]
                if bid < 0 or not b_on[bid]:
                    continue
                P = ptab[row, k]
                if P < pmin:
                    continue
                cr[9] += 1
                if ni < MAXITEM:
                    sN = -math.log(max(1.0 - P, 1e-6))
                    It_mask[ni] = Omask[a] | Omask[b] | Omask[c]; It_w[ni] = sN + Os[c]; It_kind[ni] = 2
                    It_m[ni, 0] = a; It_m[ni, 1] = b; It_m[ni, 2] = c; It_bump[ni] = bid; It_Q[ni] = Q; It_P[ni] = P
                    It_s[ni] = sN
                    ni += 1
        # level-2 triples, case 2: seed (x, y) with y composite, x < y; z > y composite
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            if ty < 0:
                continue
            for x in range(0, y):
                tx = Otok[x]
                if tx < 0 or (Omask[x] & Omask[y]) != 0:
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
                    if tz < 0 or (Omask[z] & mxy) != 0:
                        continue
                    t1, t2, t3 = K._sort3(tx, ty, tz)
                    row = row3[(t1 * T + t2) * T + t3]
                    if row < 0:
                        continue
                    m = _mass(e + O4[z, 0], xx + O4[z, 1], yy + O4[z, 2], zz + O4[z, 3])
                    Q = m - Om[x] - Om[y] - Om[z]
                    if Q > row_qhi[row]:
                        continue
                    cr[8] += 1
                    k = K.fbin(Q)
                    if k < 0:
                        continue
                    bid = bump_of[row, k]
                    if bid < 0 or not b_on[bid]:
                        continue
                    P = ptab[row, k]
                    if P < pmin:
                        continue
                    cr[9] += 1
                    if ni < MAXITEM:
                        sN = -math.log(max(1.0 - P, 1e-6))
                        It_mask[ni] = mxy | Omask[z]; It_w[ni] = sN + Os[x] + Os[y] + Os[z]; It_kind[ni] = 2
                        It_m[ni, 0] = x; It_m[ni, 1] = y; It_m[ni, 2] = z; It_bump[ni] = bid; It_Q[ni] = Q
                        It_P[ni] = P; It_s[ni] = sN
                        ni += 1
        cr[10] = ni
        cr[15] = nobj
        if stop <= 3:
            chk += ni
            continue
        # ---------------- stage 4: packing
        _pack(ni, It_mask, It_w, sel, order, bsel, cur, cr)
        gid = 0
        for i in range(ni):
            if sel[i] == 0:
                continue
            cr[11] += 1
            if ng + 4 > gcap:
                CNT[r - r0, 15] = -1          # overflow marker (caller enlarges and reruns)
                return -1, chk
            if It_kind[i] == 1:
                o = It_obj[i]
                G_int[ng, 0] = r; G_int[ng, 1] = gid; G_int[ng, 2] = -1; G_int[ng, 3] = b_row[Ob[o]]; G_int[ng, 4] = Ob[o]
                G_int[ng, 5] = 1; G_mask[ng] = Omask[o]; G_f[ng, 0] = Oq[o]; G_f[ng, 1] = Op[o]; G_f[ng, 2] = Os[o]
                ng += 1
                gid += 1
            else:
                top = gid
                G_int[ng, 0] = r; G_int[ng, 1] = gid; G_int[ng, 2] = -1; G_int[ng, 3] = b_row[It_bump[i]]
                G_int[ng, 4] = It_bump[i]; G_int[ng, 5] = 2; G_mask[ng] = It_mask[i]; G_f[ng, 0] = It_Q[i]
                G_f[ng, 1] = It_P[i]; G_f[ng, 2] = It_s[i]
                ng += 1
                gid += 1
                for jj in range(3):
                    o = It_m[i, jj]
                    if o < 0 or o < npart:
                        continue
                    G_int[ng, 0] = r; G_int[ng, 1] = gid; G_int[ng, 2] = top; G_int[ng, 3] = b_row[Ob[o]]; G_int[ng, 4] = Ob[o]
                    G_int[ng, 5] = 1; G_mask[ng] = Omask[o]; G_f[ng, 0] = Oq[o]; G_f[ng, 1] = Op[o]; G_f[ng, 2] = Os[o]
                    ng += 1
                    gid += 1
    return ng, chk


def load_tables(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def run(E, tab, pmin, wmax, r0, r1, stop=4, gcap=None):
    """Parse rows r0..r1 of prepared events E with cell (pmin, wmax). Returns (G_int, G_mask, G_f, CNT)."""
    import t61tab as TB
    b_on, row_qhi, seedmax = TB.activate(dict(b_sig=tab['b_sig'], b_tok=tab['b_tok'], b_row=tab['b_row'],
                                              b_qhi=tab['b_qhi'], row3=tab['row3'], nrow=int(tab['nrow'])), wmax)
    n = r1 - r0
    gcap = gcap or max(4 * n, 1024)
    while True:
        CNT = np.zeros((n, NCNT), np.int64)
        G_int = np.zeros((gcap, 6), np.int64); G_mask = np.zeros(gcap, np.uint64); G_f = np.zeros((gcap, 3))
        ng, _ = parse_range(r0, r1, E['p'], E['code'], E['msl'], E['off'], E['elig'], tab['row2'], tab['row3'],
                            tab['bump_of'], tab['ptab'], b_on, tab['b_tok'], tab['b_row'], row_qhi, seedmax, tab['tok_kind'],
                            pmin, stop, CNT, G_int, G_mask, G_f)
        if ng >= 0:
            return G_int[:ng], G_mask[:ng], G_f[:ng], CNT
        gcap *= 2
