"""Slot-cap-aware S0C (parse61) & S0P (s0p) sidecar parser wrapper for ``m2_multichan``.

CLI (matching ``zp.prod65_mixed`` plus ``--slot-cap``):
    python -m m2_multichan.parse_sidecars --slot-cap {33,64,120} <parser_inputs_dir> <parse_out_dir> <workers>
    python -m m2_multichan.parse_sidecars --proxy <out_dir>

Behavior by ``slot_cap``:
  - ``slot_cap == 33``: delegates directly to ``zp.prod65_mixed.main()`` (100% bit-identical to stock Stream A).
  - ``slot_cap == 64``: installs ``install_k_data_slot_cap(64)`` in the main process and every worker, enforces
    ``max_slots <= 64`` (eligible slots ``0..62``, dependent remnant at slot ``<= 63`` -> zero uint64 shift
    overflow), and runs ``prod61`` + ``prod65`` with exact native 64-bit masks.
  - ``slot_cap == 120``: installs ``install_k_data_slot_cap(120)`` in the main process and every worker,
    guards ``prod61`` against ``local >= 64`` uint64 shift aliasing, and patches ``prod65`` with the exact
    Test-85 two-word 128-bit candidate/enumeration/signature engine (``cand_range128``, ``enum_rows128``,
    ``signatures128``, emitting both ``c_mask`` [slots 0..63] and ``c_mask_hi`` [slots 64..127] as ``uint64``).
    On every row with ``<= 64`` slots, ``c_mask_hi == 0`` and every candidate/mask/marginal/signature is
    bitwise identical to the 64-bit writer.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .slot_cap import (
    DEFAULT_SLOT_CAP,
    SUPPORTED_SLOT_CAPS,
    install_k_data_slot_cap,
    uses_mask128,
    validate_slot_cap,
)

# --------------------------------------------------------------------------- Optional Numba JIT (fast on NERSC/2xA100 GPU)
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


# --------------------------------------------------------------------------- Exact Test-61/65/85 constants & 128-bit core
# Copied verbatim from t61core.py / t61parse.py / t65cand.py / source85/s0p128/t65cand128.py.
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
    if k >= KF:
        return -1
    return k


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
    """Max-weight member-disjoint subset of n items using two-word 128-bit masks."""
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
    stack_used[0] = 0
    stack_usedH[0] = 0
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
    r0,
    r1,
    p,
    code,
    msl,
    off,
    elig,
    row2,
    row3,
    bump_of,
    ptab,
    pline,
    b_on,
    b_tok,
    row_qhi,
    seedmax,
    pmin,
    pobj,
    use_pi,
    CC,
    C_int,
    C_mask,
    C_maskH,
    C_f,
    C_inn,
):
    """Exact Test-85 128-bit candidate generator (slots 0..63 in ``C_mask``, 64..127 in ``C_maskH``)."""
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
        a0 = off[r]
        b0 = off[r + 1]
        no = 0
        for s in range(a0, b0):
            if elig[s] and no < MAXOBJ:
                O4[no, 0] = p[s, 0]
                O4[no, 1] = p[s, 1]
                O4[no, 2] = p[s, 2]
                O4[no, 3] = p[s, 3]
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
        # stage 1: pairs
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
                e = O4[a, 0] + O4[b, 0]
                x = O4[a, 1] + O4[b, 1]
                y = O4[a, 2] + O4[b, 2]
                z = O4[a, 3] + O4[b, 3]
                m = _mass(e, x, y, z)
                Q = m - Om[a] - Om[b]
                isseed = Q <= smax
                ispref = row >= 0 and Q <= row_qhi[row]
                if not (isseed or ispref) or npr >= MAXP:
                    continue
                Pa[npr] = a
                Pb[npr] = b
                Prow[npr] = row if ispref else -1
                PQ[npr] = Q
                P4[npr, 0] = e
                P4[npr, 1] = x
                P4[npr, 2] = y
                P4[npr, 3] = z
                Pmm[npr] = m
                Pseed[npr] = isseed
                npr += 1
        ni = 0
        # stage 2: pair items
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
            C_int[c, 0] = r
            C_int[c, 1] = 1
            C_int[c, 2] = bid
            C_mask[c] = Omask[Pa[i]] | Omask[Pb[i]]
            C_maskH[c] = OmaskH[Pa[i]] | OmaskH[Pb[i]]
            C_f[c, 0] = PQ[i]
            C_f[c, 1] = P
            C_f[c, 2] = sN
            C_f[c, 3] = pi
            C_f[c, 4] = Pmm[i]
            C_inn[c, 0] = -1
            C_inn[c, 1] = -1
            C_inn[c, 2] = -1
            cr[2] += 1
            if b_tok[bid] >= 0 and P >= pobj and no < MAXOBJ:
                O4[no, 0] = P4[i, 0]
                O4[no, 1] = P4[i, 1]
                O4[no, 2] = P4[i, 2]
                O4[no, 3] = P4[i, 3]
                Om[no] = Pmm[i]
                Omask[no] = C_mask[c]
                OmaskH[no] = C_maskH[c]
                Otok[no] = b_tok[bid]
                Oit[no] = ni
                no += 1
            ni += 1
        # stage 3a: flat triples
        for i in range(npr):
            if not Pseed[i]:
                continue
            a = Pa[i]
            b = Pb[i]
            ta = Otok[a]
            tb = Otok[b]
            for cc in range(b + 1, npart):
                tc = Otok[cc]
                t1, t2, t3 = _sort3(ta, tb, tc)
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(
                    P4[i, 0] + O4[cc, 0],
                    P4[i, 1] + O4[cc, 1],
                    P4[i, 2] + O4[cc, 2],
                    P4[i, 3] + O4[cc, 3],
                )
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
                C_int[c, 0] = r
                C_int[c, 1] = 1
                C_int[c, 2] = bid
                C_mask[c] = Omask[a] | Omask[b] | Omask[cc]
                C_maskH[c] = OmaskH[a] | OmaskH[b] | OmaskH[cc]
                C_f[c, 0] = Q
                C_f[c, 1] = P
                C_f[c, 2] = sN
                C_f[c, 3] = pi
                C_f[c, 4] = m
                C_inn[c, 0] = -1
                C_inn[c, 1] = -1
                C_inn[c, 2] = -1
                cr[3] += 1
                if b_tok[bid] >= 0 and P >= pobj and no < MAXOBJ:
                    O4[no, 0] = P4[i, 0] + O4[cc, 0]
                    O4[no, 1] = P4[i, 1] + O4[cc, 1]
                    O4[no, 2] = P4[i, 2] + O4[cc, 2]
                    O4[no, 3] = P4[i, 3] + O4[cc, 3]
                    Om[no] = m
                    Omask[no] = C_mask[c]
                    OmaskH[no] = C_maskH[c]
                    Otok[no] = b_tok[bid]
                    Oit[no] = ni
                    no += 1
                ni += 1
        ncomp0 = npart
        nobj = no
        # stage 3b: level-2 pairs
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            for x in range(0, y):
                tx = Otok[x]
                if ((Omask[x] & Omask[y]) | (OmaskH[x] & OmaskH[y])) != 0:
                    continue
                key = tx * T + ty if tx <= ty else ty * T + tx
                row = row2[key]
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
                C_int[c, 0] = r
                C_int[c, 1] = 2
                C_int[c, 2] = bid
                C_mask[c] = Omask[x] | Omask[y]
                C_maskH[c] = OmaskH[x] | OmaskH[y]
                C_f[c, 0] = Q
                C_f[c, 1] = P
                C_f[c, 2] = -math.log(max(1.0 - P, 1e-6))
                C_f[c, 3] = pi
                C_f[c, 4] = m
                C_inn[c, 0] = Oit[x] if x >= ncomp0 else Oit[y]
                C_inn[c, 1] = Oit[y] if x >= ncomp0 else -1
                C_inn[c, 2] = -1
                cr[4] += 1
                ni += 1
        # stage 3c: level-2 triples (seed pair + composite)
        for i in range(npr):
            if not Pseed[i]:
                continue
            a = Pa[i]
            b = Pb[i]
            ta = Otok[a]
            tb = Otok[b]
            for cc in range(ncomp0, nobj):
                tc = Otok[cc]
                if ((Omask[cc] & (Omask[a] | Omask[b])) | (OmaskH[cc] & (OmaskH[a] | OmaskH[b]))) != 0:
                    continue
                t1, t2, t3 = _sort3(ta, tb, tc)
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                m = _mass(
                    P4[i, 0] + O4[cc, 0],
                    P4[i, 1] + O4[cc, 1],
                    P4[i, 2] + O4[cc, 2],
                    P4[i, 3] + O4[cc, 3],
                )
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
                C_int[c, 0] = r
                C_int[c, 1] = 2
                C_int[c, 2] = bid
                C_mask[c] = Omask[a] | Omask[b] | Omask[cc]
                C_maskH[c] = OmaskH[a] | OmaskH[b] | OmaskH[cc]
                C_f[c, 0] = Q
                C_f[c, 1] = P
                C_f[c, 2] = -math.log(max(1.0 - P, 1e-6))
                C_f[c, 3] = pi
                C_f[c, 4] = m
                C_inn[c, 0] = Oit[cc]
                C_inn[c, 1] = -1
                C_inn[c, 2] = -1
                cr[4] += 1
                ni += 1
        # stage 3d: level-2 triples (composite seed + composite z)
        for y in range(ncomp0, nobj):
            ty = Otok[y]
            for x in range(0, y):
                tx = Otok[x]
                if ((Omask[x] & Omask[y]) | (OmaskH[x] & OmaskH[y])) != 0:
                    continue
                key = tx * T + ty if tx <= ty else ty * T + tx
                smax = seedmax[key]
                if smax < 0.0:
                    continue
                e = O4[x, 0] + O4[y, 0]
                xx = O4[x, 1] + O4[y, 1]
                yy = O4[x, 2] + O4[y, 2]
                zz = O4[x, 3] + O4[y, 3]
                if _mass(e, xx, yy, zz) - Om[x] - Om[y] > smax:
                    continue
                mxy = Omask[x] | Omask[y]
                mxyH = OmaskH[x] | OmaskH[y]
                for z in range(y + 1, nobj):
                    tz = Otok[z]
                    if ((Omask[z] & mxy) | (OmaskH[z] & mxyH)) != 0:
                        continue
                    t1, t2, t3 = _sort3(tx, ty, tz)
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
                    C_int[c, 0] = r
                    C_int[c, 1] = 2
                    C_int[c, 2] = bid
                    C_mask[c] = mxy | Omask[z]
                    C_maskH[c] = mxyH | OmaskH[z]
                    C_f[c, 0] = Q
                    C_f[c, 1] = P
                    C_f[c, 2] = -math.log(max(1.0 - P, 1e-6))
                    C_f[c, 3] = pi
                    C_f[c, 4] = m
                    q = 0
                    C_inn[c, 0] = -1
                    C_inn[c, 1] = -1
                    C_inn[c, 2] = -1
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
    """Exact (or MC) parse marginals & entropy for one row's n candidates using 128-bit masks."""
    par = np.arange(n)
    for i in range(n):
        for j in range(i + 1, n):
            if ((mask[i] & mask[j]) | (maskH[i] & maskH[j])) != 0:
                ri = _find(par, i)
                rj = _find(par, j)
                if ri != rj:
                    par[ri] = rj
    comp = np.empty(n, np.int64)
    for i in range(n):
        comp[i] = _find(par, i)
        qtop[i] = 0.0
        qin[i] = 0.0
    H = 0.0
    exact = True
    done = np.zeros(n, np.bool_)
    idx = np.empty(n, np.int64)
    loc = np.full(n, -1, np.int64)
    pm = np.zeros(MAXITEM, np.uint64)
    pmH = np.zeros(MAXITEM, np.uint64)
    pw = np.zeros(MAXITEM)
    sel = np.zeros(MAXITEM, np.int64)
    order = np.zeros(MAXITEM, np.int64)
    bsel = np.zeros(MAXITEM, np.int64)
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
            if p_ > 0.0 and p_ < 1.0:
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
                inc[a] = on
                if not use_mc:
                    pr *= pi[idx[a]] if on else (1.0 - pi[idx[a]])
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
                pm[ne] = mask[i]
                pmH[ne] = maskH[i]
                pw[ne] = w
                eff_id[ne] = a
                ne += 1
            key = np.uint64(0)
            if ne > 0:
                _pack128(ne, pm, pmH, pw, sel, order, bsel, cur, cntrow)
                cnt[11] += 1
                for e in range(ne):
                    if sel[e] == 1:
                        a = eff_id[e]
                        if a < 64:
                            key |= np.uint64(1) << np.uint64(a)
                        else:
                            key ^= _hash_item_u64(a)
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


@_njit(cache=True)
def enum_rows128(R, c_ptr, mask, maskH, level, inn, s, pi, qtop, qin, H, Hex, cnt):
    wsp = np.zeros(1)
    for r in range(R):
        a = c_ptr[r]
        b = c_ptr[r + 1]
        if b == a:
            H[r] = 0.0
            Hex[r] = 1
            continue
        h, ex = row_enum128(
            b - a,
            mask[a:b],
            maskH[a:b],
            level[a:b],
            inn[a:b],
            s[a:b],
            pi[a:b],
            qtop[a:b],
            qin[a:b],
            wsp,
            cnt,
        )
        H[r] = h
        Hex[r] = 1 if ex else 0
    return 0


def _mix(x):
    x = np.asarray(x, np.uint64)
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _ms_code(cnt):
    c = cnt.astype(np.uint64)
    lo = np.zeros(len(c), np.uint64)
    hi = np.zeros(len(c), np.uint64)
    for s in range(16):
        lo |= c[:, s] << np.uint64(4 * s)
    for s in range(16, 25):
        hi |= c[:, s] << np.uint64(4 * (s - 16))
    return lo, hi


def signatures128(c_row, c_mask, c_inner, c_ptr, code, off, c_mask_hi=None):
    """Exact 128-bit nested-class signature hash matching ``s0p86.signatures``."""
    C = len(c_row)
    cnt = np.zeros((C, 25), np.int64)
    if C == 0:
        return np.zeros(0, np.uint64), {}
    bits = ((c_mask[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
    if c_mask_hi is not None:
        bits_hi = ((c_mask_hi[:, None] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)).astype(bool)
        bits = np.concatenate((bits, bits_hi), axis=1)
    ci, si = np.nonzero(bits)
    sp = code[off[c_row[ci]] + si].astype(np.int64)
    np.add.at(cnt, (ci, sp), 1)
    lo, hi = _ms_code(cnt)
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
        sig = _mix(lo) ^ (_mix(hi + np.uint64(1)) * np.uint64(3))
        for j in range(3):
            sig = _mix(sig ^ _mix(L_[:, j] + np.uint64(7 + j)) ^ (_mix(H_[:, j] + np.uint64(11 + j)) * np.uint64(5)))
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
    """Trigger one-time Numba JIT compilation in the parent process before forking workers."""
    p = np.zeros((2, 4), dtype=np.float64)
    p[:, 0] = 1.0
    code = np.zeros(2, dtype=np.int8)
    msl = np.zeros(2, dtype=np.float64)
    off = np.array([0, 2], dtype=np.int64)
    elig = np.array([False, False], dtype=np.bool_)
    row2 = np.full(T * T, -1, dtype=np.int64)
    row3 = np.full(T * T * T, -1, dtype=np.int64)
    bump_of = np.full((1, 2), -1, dtype=np.int64)
    ptab = np.zeros((1, 2), dtype=np.float32)
    pline = np.zeros((1, 2), dtype=np.float32)
    b_on = np.zeros(1, dtype=np.bool_)
    b_tok = np.full(1, -1, dtype=np.int64)
    row_qhi = np.full(1, -1.0, dtype=np.float64)
    seedmax = np.full(T * T, -1.0, dtype=np.float64)
    CC = np.zeros((1, NCC), dtype=np.int64)
    cap_buf = MAXITEM + 4
    cand_range128(
        0,
        1,
        p,
        code,
        msl,
        off,
        elig,
        row2,
        row3,
        bump_of,
        ptab,
        pline,
        b_on,
        b_tok,
        row_qhi,
        seedmax,
        0.0,
        0.5,
        True,
        CC,
        np.zeros((cap_buf, 3), dtype=np.int64),
        np.zeros(cap_buf, dtype=np.uint64),
        np.zeros(cap_buf, dtype=np.uint64),
        np.zeros((cap_buf, 5), dtype=np.float64),
        np.zeros((cap_buf, 3), dtype=np.int64),
    )
    enum_rows128(
        1,
        np.array([0, 0], dtype=np.int64),
        np.zeros(1, dtype=np.uint64),
        np.zeros(1, dtype=np.uint64),
        np.zeros(1, dtype=np.int64),
        np.zeros((1, 3), dtype=np.int64),
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.float64),
        np.zeros(1, dtype=np.int8),
        np.zeros(NCC, dtype=np.int64),
    )


# --------------------------------------------------------------------------- Worker initializer & in-process patchers
def _init_parse_worker(slot_cap: int) -> None:
    """Install ``slot_cap`` data/parser patches inside every worker process (fork or spawn)."""
    cap = validate_slot_cap(slot_cap)
    install_k_data_slot_cap(cap)


def _wrap_pool_context(mp_mod: Any, slot_cap: int):
    """Wrap ``mp.get_context`` so every ``Pool`` runs ``_init_parse_worker(slot_cap)`` in workers."""
    orig_get_context = mp_mod.get_context

    def _patched_get_context(method: str | None = None):
        ctx = orig_get_context(method)

        class _CtxProxy:
            def __getattr__(self, name: str):
                return getattr(ctx, name)

            def Pool(self, processes=None, initializer=None, initargs=(), **kwargs):
                if initializer is None:
                    return ctx.Pool(
                        processes=processes,
                        initializer=_init_parse_worker,
                        initargs=(int(slot_cap),),
                        **kwargs,
                    )
                return ctx.Pool(
                    processes=processes,
                    initializer=_chained_worker_init,
                    initargs=(int(slot_cap), initializer, tuple(initargs)),
                    **kwargs,
                )

        return _CtxProxy()

    return orig_get_context, _patched_get_context


def _chained_worker_init(slot_cap: int, orig_init: Callable, orig_args: tuple) -> None:
    _init_parse_worker(slot_cap)
    orig_init(*orig_args)


def _wrap_k_prep_slot_guard(orig_prep: Callable, max_slots: int, *, mask_hi64: bool) -> Callable:
    """Guard ``t61core.prep`` against exceeding ``max_slots`` and optionally mask ``local >= 64`` ineligible."""

    def _guarded_prep(d: dict[str, Any], *args: Any, **kwargs: Any):
        E = orig_prep(d, *args, **kwargs)
        off = np.asarray(d["off"], dtype=np.int64)
        nrow = np.diff(off)
        if nrow.size > 0 and int(nrow.max()) > max_slots:
            raise ValueError(
                f"Parser input row has {int(nrow.max())} slots, exceeding slot_cap guard max_slots={max_slots}"
            )
        if mask_hi64 and len(d["p"]) > 0:
            local = np.arange(len(d["p"]), dtype=np.int64) - np.repeat(off[:-1], nrow)
            hi64 = local >= 64
            if bool(hi64.any()):
                E = dict(E)
                E["elig"] = np.asarray(E["elig"], dtype=np.bool_) & ~hi64
        return E

    return _guarded_prep


def patch_prod61_for_slot_cap(prod61_mod: Any, slot_cap: int) -> None:
    """Install ``slot_cap`` guards on an imported ``prod61`` module before ``prod61.main()``."""
    cap = validate_slot_cap(slot_cap)
    install_k_data_slot_cap(cap)
    if cap == DEFAULT_SLOT_CAP:
        return
    if uses_mask128(cap):
        # prod61 uses 64-bit masks (1 << (s - a0)); mask local >= 64 ineligible so slots >= 64 never alias 0..63.
        prod61_mod.K.prep = _wrap_k_prep_slot_guard(prod61_mod.K.prep, max_slots=128, mask_hi64=True)
    else:
        # slot_cap == 64: max 64 slots -> slots 0..62 eligible, slot 63 dependent/remnant -> zero 64-bit overflow!
        prod61_mod.K.prep = _wrap_k_prep_slot_guard(prod61_mod.K.prep, max_slots=64, mask_hi64=False)


def _sum_by(k: np.ndarray, w: np.ndarray):
    if len(k) == 0:
        return [], []
    u, inv = np.unique(k, return_inverse=True)
    return u.tolist(), np.bincount(inv, weights=w).tolist()


def _prod65_job_cap120(args: tuple[str, str, str]) -> dict[str, Any]:
    """Top-level picklable 128-bit ``prod65._job`` replacement emitting ``c_mask`` + ``c_mask_hi``."""
    import prod65

    kind, path, outdir = args
    t0 = time.time()
    d, padded = prod65.load_source(kind, path)
    tl = time.time() - t0
    R = len(d["off"]) - 1
    E0 = d["E0"]
    rec: dict[str, Any] = dict(
        kind=kind,
        source=path,
        rows=int(R),
        slots=int(len(d["p"])),
        E0_max=float(E0.max()) if len(E0) else 0.0,
        rows_9_10=int(((E0 >= 9) & (E0 < 10)).sum()),
        s0p128=True,
        slot_cap=120,
    )
    E = prod65.K.prep(d, seed=0)
    off = np.asarray(d["off"], dtype=np.int64)
    nrow = np.diff(off)
    if nrow.size > 0 and int(nrow.max()) > 128:
        raise ValueError(f"S0P128: row has {int(nrow.max())} > 128 slots in {path}")
    rec["rows_gt64"] = int((nrow > 64).sum())

    G = prod65.G
    tab = G["tab"]
    t1 = time.time()
    cap_buf = max(2 * R, 4096) + MAXITEM
    while True:
        CC = np.zeros((R, NCC), np.int64)
        C_int = np.zeros((cap_buf, 3), np.int64)
        C_mask = np.zeros(cap_buf, np.uint64)
        C_maskH = np.zeros(cap_buf, np.uint64)
        C_f = np.zeros((cap_buf, 5), np.float64)
        C_inn = np.zeros((cap_buf, 3), np.int64)
        nc = cand_range128(
            0,
            R,
            E["p"],
            E["code"],
            E["msl"],
            E["off"],
            E["elig"],
            tab["row2"],
            tab["row3"],
            tab["bump_of"],
            tab["ptab"],
            G["pline"],
            G["on"],
            tab["b_tok"],
            G["row_qhi"],
            G["seedmax"],
            G["pmin"],
            G["pobj"],
            G["use_pi"],
            CC,
            C_int,
            C_mask,
            C_maskH,
            C_f,
            C_inn,
        )
        if nc >= 0:
            break
        cap_buf *= 2
    tc = time.time() - t1
    C_int, C_mask, C_maskH, C_f, C_inn = C_int[:nc], C_mask[:nc], C_maskH[:nc], C_f[:nc], C_inn[:nc]
    c_row = C_int[:, 0]
    c_ptr = np.searchsorted(c_row, np.arange(R + 1)).astype(np.int64)
    t2 = time.time()
    qtop = np.zeros(nc, np.float64)
    qin = np.zeros(nc, np.float64)
    H = np.zeros(R, np.float64)
    Hex = np.zeros(R, np.int8)
    cnt = np.zeros(NCC, np.int64)
    enum_rows128(
        R,
        c_ptr,
        C_mask,
        C_maskH,
        C_int[:, 1].copy(),
        C_inn,
        C_f[:, 2].copy(),
        C_f[:, 3].copy(),
        qtop,
        qin,
        H,
        Hex,
        cnt,
    )
    te = time.time() - t2
    t3 = time.time()
    sig, sigtab = signatures128(c_row, C_mask, C_inn, c_ptr, E["code"], off, c_mask_hi=C_maskH)
    # S0C flags are 64-bit only (s0p86.py:340) and unused by O65B training (which reads c_pi).
    c_s0c = np.zeros(nc, np.int8)
    c_s0conly = np.zeros(nc, np.int8)
    vclass = np.full(nc, -1, np.int16)
    if G.get("voc") is not None and nc:
        u, inv = np.unique(sig, return_inverse=True)
        lut = np.array(
            [
                G["voc"].get(
                    (
                        tuple(sorted(sigtab[int(h)][0])),
                        tuple(sorted(tuple(sorted(x)) for x in sigtab[int(h)][1])),
                    ),
                    -1,
                )
                for h in u.tolist()
            ],
            np.int16,
        )
        vclass = lut[inv]
    ts = time.time() - t3
    ncand = np.diff(c_ptr)
    side = dict(
        rows=np.int64(R),
        layout=np.array("padded" if padded is not None else "ragged"),
        c_ptr=c_ptr,
        c_row=c_row.astype(np.int32),
        c_mask=C_mask,
        c_mask_hi=C_maskH,
        c_level=C_int[:, 1].astype(np.int8),
        c_inner=C_inn.astype(np.int16),
        c_bump=C_int[:, 2].astype(np.int16),
        c_sig=sig,
        c_pi=C_f[:, 3].astype(np.float32),
        c_s=C_f[:, 2].astype(np.float64),
        c_P=C_f[:, 1].astype(np.float32),
        c_Q=C_f[:, 0].astype(np.float32),
        c_mass=C_f[:, 4].astype(np.float32),
        c_qtop=qtop.astype(np.float32),
        c_qin=qin.astype(np.float32),
        c_s0c=c_s0c,
        c_s0conly=c_s0conly,
        c_vclass=vclass,
        row_H=H.astype(np.float32),
        row_Hexact=Hex,
        row_ncand=ncand.astype(np.int16),
    )
    name = f"{kind}__{os.path.basename(path)[:-3]}.npz"
    tmp_path = os.path.join(outdir, name + ".tmp.npz")
    np.savez_compressed(tmp_path, **side)
    os.replace(tmp_path, os.path.join(outdir, name))
    rec.update(
        sidecar=name,
        cand=int(nc),
        cand_max=int(ncand.max()) if R else 0,
        rows_with_cand=int((ncand > 0).sum()),
        cand_hi_nonzero=int((C_maskH != 0).sum()),
        ncand_hist=np.bincount(np.minimum(ncand, 63), minlength=64).tolist(),
        cand_by_bump=np.bincount(C_int[:, 2][C_int[:, 2] >= 0], minlength=len(tab["b_sig"])).tolist(),
        qtop_by_bump=np.bincount(C_int[:, 2][C_int[:, 2] >= 0], weights=qtop[C_int[:, 2] >= 0], minlength=len(tab["b_sig"])).tolist(),
        pi_by_bump=np.bincount(C_int[:, 2][C_int[:, 2] >= 0], weights=C_f[C_int[:, 2] >= 0, 3], minlength=len(tab["b_sig"])).tolist(),
        qtop_by_sig={str(k): float(v) for k, v in zip(*_sum_by(sig, qtop))},
        pi_by_sig={str(k): float(v) for k, v in zip(*_sum_by(sig, C_f[:, 3]))},
        n_by_sig={str(k): int(v) for k, v in zip(*_sum_by(sig, np.ones(nc)))},
        H_sum=float(H.sum()),
        H_max=float(H.max()) if R else 0.0,
        rows_H_approx=int((Hex == 0).sum()),
        item_overflow=int(CC[:, 7].sum()),
        comp_max=int(cnt[8]),
        rand_max=int(cnt[9]),
        mc_comps=int(cnt[10]),
        enum_packs=int(cnt[11]),
        s0c_only_appended=0,
        t_load=tl,
        t_cand=tc,
        t_enum=te,
        t_sig=ts,
        t_total=time.time() - t0,
    )
    rec["sigtab"] = {str(k): v for k, v in sigtab.items()}
    return rec


def _noop_warmup(*_args: Any, **_kwargs: Any) -> int:
    """No-op stub replacing 64-bit ``TC.cand_range`` / ``TC.enum_rows`` during ``prod65.main()`` pre-fork warmup at cap=120."""
    return 0


def patch_prod65_for_slot_cap(prod65_mod: Any, slot_cap: int) -> None:
    """Install ``slot_cap`` patchers on an imported ``prod65`` module before ``prod65.main()``."""
    cap = validate_slot_cap(slot_cap)
    install_k_data_slot_cap(cap)
    if cap == DEFAULT_SLOT_CAP:
        return
    if uses_mask128(cap):
        warmup_cap120_kernels()
        prod65_mod.K.prep = _wrap_k_prep_slot_guard(prod65_mod.K.prep, max_slots=128, mask_hi64=False)
        prod65_mod.signatures = signatures128
        prod65_mod._job = _prod65_job_cap120
        if hasattr(prod65_mod, "TC"):
            prod65_mod.TC.cand_range = _noop_warmup
            prod65_mod.TC.enum_rows = _noop_warmup
    else:
        # slot_cap == 64: native 64-bit masks are exact (slots 0..62 eligible, dependent slot <= 63).
        prod65_mod.K.prep = _wrap_k_prep_slot_guard(prod65_mod.K.prep, max_slots=64, mask_hi64=False)


# --------------------------------------------------------------------------- Main orchestrator (mirrors zp.prod65_mixed)
def run_parse_sidecars(
    parser_inputs_dir: str | Path,
    parse_out_dir: str | Path,
    workers: int,
    *,
    slot_cap: int = DEFAULT_SLOT_CAP,
) -> dict[str, Any]:
    """Run ``prod61`` + ``prod65`` sidecar parsing with ``slot_cap in {33, 64, 120}`` support."""
    import multiprocessing as mp

    cap = validate_slot_cap(slot_cap)
    mixed = str(parser_inputs_dir)
    out = str(parse_out_dir)
    nproc = str(int(workers))

    if cap == DEFAULT_SLOT_CAP:
        from zp import prod65_mixed

        saved_argv = list(sys.argv)
        try:
            sys.argv = ["prod65_mixed", mixed, out, nproc]
            prod65_mixed.main()
        finally:
            sys.argv = saved_argv
        return dict(slot_cap=cap, out=out, mode="stock_prod65_mixed")

    from zp import prod65_mixed

    install_k_data_slot_cap(cap)
    os.makedirs(out, exist_ok=True)
    mixed_eff, nproxy = prod65_mixed.proxy_tables(mixed, out)
    print(
        f"parse_sidecars(slot_cap={cap}): input={mixed_eff} "
        f"({nproxy} shards with open-catalog remnants given as proxies)",
        flush=True,
    )
    p61 = os.path.join(out, "parse61")
    s0p = os.path.join(out, "s0p")
    T61 = prod65_mixed.T61
    S0P = prod65_mixed.S0P

    orig_get_context, patched_get_context = _wrap_pool_context(mp, cap)
    saved_argv = list(sys.argv)
    mp.get_context = patched_get_context
    try:
        # ---- S0C (Test 61)
        if os.path.isdir(os.path.join(T61, "parse")):
            prod65_mixed.link_all(os.path.join(T61, "parse"), p61)
        else:
            os.makedirs(p61, exist_ok=True)

        if not glob.glob(os.path.join(p61, "train__ar_*.npz")):
            s61_dir = os.path.join(T61, "scripts_s0c")
            added_s61 = False
            if os.path.isdir(s61_dir) and s61_dir not in sys.path:
                sys.path.insert(0, s61_dir)
                added_s61 = True
            try:
                import prod61

                patch_prod61_for_slot_cap(prod61, cap)
                prod61.TABLE = mixed_eff
                srcs0 = prod61.sources
                prod61.sources = lambda: [s for s in srcs0() if s[0] == "train"]
                tmp61 = os.path.join(out, "parse61_new")
                sys.argv = [
                    "prod61.py",
                    os.path.join(T61, "results_s0c", "FREEZE61_S0C.json"),
                    os.path.join(T61, "tables_s0c"),
                    tmp61,
                    "0.8",
                    "0.0005",
                    nproc,
                ]
                prod61.main()
                for e in os.listdir(tmp61):
                    if e.startswith("train__"):
                        os.replace(os.path.join(tmp61, e), os.path.join(p61, e))
            finally:
                if added_s61 and s61_dir in sys.path:
                    sys.path.remove(s61_dir)
                for m in ("t61core", "t61parse", "prod61"):
                    sys.modules.pop(m, None)

        # ---- S0P (Test 65)
        os.makedirs(os.path.join(s0p, "parse"), exist_ok=True)
        if os.path.isdir(S0P):
            for e in os.listdir(S0P):
                if e != "parse" and not os.path.exists(os.path.join(s0p, e)):
                    os.symlink(os.path.join(S0P, e), os.path.join(s0p, e))
        if os.path.isdir(os.path.join(S0P, "parse")):
            prod65_mixed.link_all(os.path.join(S0P, "parse"), os.path.join(s0p, "parse"))

        s65_dir = os.path.join(S0P, "scripts")
        added_s65 = False
        if os.path.isdir(s65_dir) and s65_dir not in sys.path:
            sys.path.insert(0, s65_dir)
            added_s65 = True
        try:
            import prod65

            patch_prod65_for_slot_cap(prod65, cap)
            prod65.TABLE = mixed_eff
            prod65.S0C_PARSE = p61
            tdir = os.path.join(S0P, "tables", "p015_q10")
            tmp65 = os.path.join(out, "s0p_new")
            sys.argv = [
                "prod65.py",
                tdir,
                tmp65,
                nproc,
                "--only",
                "train",
                "--off-json",
                os.path.join(tdir, "peakshape_v2a.json"),
                "--voc",
                os.path.join(S0P, "VOC65.json"),
                "--version",
                "v2a",
            ]
            prod65.main()
            for e in os.listdir(tmp65):
                if e.startswith("train__"):
                    os.replace(os.path.join(tmp65, e), os.path.join(s0p, "parse", e))
        finally:
            if added_s65 and s65_dir in sys.path:
                sys.path.remove(s65_dir)
            for m in ("t61core", "t61parse", "t65cand", "prod65"):
                sys.modules.pop(m, None)
    finally:
        mp.get_context = orig_get_context
        sys.argv = saved_argv

    if nproxy and os.path.isdir(os.path.join(out, "_proxy_tables")):
        shutil.rmtree(os.path.join(out, "_proxy_tables"))

    return dict(
        slot_cap=cap,
        out=out,
        parse61=p61,
        s0p_parse=os.path.join(s0p, "parse"),
        mode="s0p128" if uses_mask128(cap) else "native64",
    )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--proxy":
        from zp import prod65_mixed

        saved_argv = list(sys.argv)
        try:
            sys.argv = ["prod65_mixed", *raw_argv]
            prod65_mixed.main()
        finally:
            sys.argv = saved_argv
        return 0

    p = argparse.ArgumentParser(
        description="Slot-cap-aware S0C (parse61) & S0P (s0p) sidecar parser wrapper for m2_multichan"
    )
    p.add_argument(
        "--slot-cap",
        type=int,
        choices=SUPPORTED_SLOT_CAPS,
        default=DEFAULT_SLOT_CAP,
        help="Particle slot capacity (33=stock prod65_mixed, 64=native 64-bit, 120=two-word 128-bit S0P128)",
    )
    p.add_argument("parser_inputs_dir", type=str, help="Directory containing parser_inputs/ar_mix_*.pt")
    p.add_argument("parse_out_dir", type=str, help="Output directory for parse61/ and s0p/")
    p.add_argument("workers", type=int, help="Number of CPU worker processes")
    args = p.parse_args(raw_argv)

    run_parse_sidecars(args.parser_inputs_dir, args.parse_out_dir, args.workers, slot_cap=args.slot_cap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
