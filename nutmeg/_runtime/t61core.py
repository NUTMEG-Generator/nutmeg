"""Test 61 Stage 0: blind grouping algorithm (parser) core -- numba, CPU. No PDG masses, no line windows anywhere here.

Objects of an event: eligible particles (independent slots except the lead lepton; the remnant, slot n-1, never) and
level-1 composites (narrow pair or flat-triple groups found by the scorer tables). Object tokens: particle species codes
0..NSP-1 (species only, no masses), composite tokens NSP..T-1 (one per discovered level-1 bump, blind id).

Group variable: excess Q = m(group) - sum of member object masses (member mass = invariant mass of the member; a
particle's rest mass is read off its own 4-momentum). Fine grid in Q (GeV): 10 keV bins below 0.1 GeV, then relative
1e-4 bins up to 1.5 GeV (37,082 bins); coarse grid = 50 fine bins (0.5 MeV, then 0.5 %).

Candidate generation (DESIGN61 'Speed'): all particle pairs by a dense double loop (n <= 35); triples only by extending a
compact seed pair (a<b) with an object c>b, where 'compact' = Q_ab <= seedmax[key(a,b)], the largest excess at which any
active triple class containing that pair has a narrow bump (an analytic pre-filter: Q_abc >= Q_ab for every pair, so the
rule loses nothing and generates every triple once); groups with composites are built from objects the same way.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

# ------------------------------------------------------------------------------------------------ species codes
SP = {22: 1, 111: 2, 211: 3, -211: 4, 321: 5, -321: 6, 311: 7, -311: 7, 130: 7, 310: 7, 2212: 8, -2212: 9, 2112: 10,
      -2112: 11, 3122: 12, -3122: 13, 3222: 14, 3112: 15, 3212: 16, 11: 19, -11: 20, 13: 21, -13: 22, 12: 23, -12: 23,
      14: 23, -14: 23, 16: 23, -16: 23, 15: 24, -15: 24}
SP_NAME = ['?', 'g', 'pi0', 'pi+', 'pi-', 'K+', 'K-', 'K0', 'p', 'pbar', 'n', 'nbar', 'Lam', 'Lambar', 'Sig+', 'Sig-',
           'Sig0', 'Bx', 'Mx', 'e-', 'e+', 'mu-', 'mu+', 'nu', 'other']
NSP = 25
T = 128                      # tokens: 0..24 particle species, 25..127 composite (blind bump ids)
OTHER_BARYON, OTHER_MESON, OTHER = 17, 18, 24


def species_code(pdg):
    pdg = np.asarray(pdg, np.int64)
    out = np.full(pdg.shape, OTHER, np.int8)
    a = np.abs(pdg)
    out[(a >= 1000) & (a < 10000)] = OTHER_BARYON
    out[(a >= 100) & (a < 1000)] = OTHER_MESON
    for c, v in SP.items():
        out[pdg == c] = v
    return out


# ------------------------------------------------------------------------------------------------ grids
# R1 (post-hoc information variant): 4x finer fine grid (2.5 keV below 0.1 GeV, then 2.5e-5 relative); coarse grid unchanged
H0 = 2.5e-6
RREL = 2.5e-5
Q1 = 0.1
K1 = 40000
LOGR = math.log1p(RREL)
QMAX = 1.5
KF = K1 + int(math.log(QMAX / Q1) / LOGR) + 1
CW = 200
KC = (KF + CW - 1) // CW


@njit(cache=True)
def fbin(Q):
    if Q < 0.0:
        Q = 0.0
    if Q < Q1:
        return int(Q / H0)
    k = K1 + int(math.log(Q / Q1) / LOGR)
    if k >= KF:
        return -1
    return k


def fbin_np(Q):
    Q = max(float(Q), 0.0)
    if Q < Q1:
        return int(Q / H0)
    return min(K1 + int(math.log(Q / Q1) / LOGR), KF)


def fedge(k):
    """Lower edge (GeV) of fine bin k (vectorised)."""
    k = np.asarray(k, np.float64)
    return np.where(k < K1, k * H0, Q1 * np.exp((k - K1) * LOGR))


def fcenter(k):
    return 0.5 * (fedge(k) + fedge(np.asarray(k) + 1))


def fwidth(k):
    return fedge(np.asarray(k) + 1) - fedge(k)


# ------------------------------------------------------------------------------------------------ event preparation
M_N = 0.9389


def lepton_wq2(p, off, lep, W, kmag):
    """Lepton W and Q^2 (bags58 / inv33 convention: beam (k,0,0,k) in the CM chart, free nucleon at rest)."""
    q = p[off[:-1] + lep.astype(np.int64)]
    km = kmag
    k = np.stack((km, 0 * km, 0 * km, km), -1)
    MA = np.sqrt(np.clip(W * W - 2 * W * km, 1e-300, None))
    pN = (M_N / MA)[:, None] * np.stack((W - km, 0 * km, 0 * km, -km), -1)
    d = k - q
    mdot = lambda a, b: a[:, 0] * b[:, 0] - (a[:, 1:] * b[:, 1:]).sum(-1)  # noqa: E731
    Q2 = -mdot(d, d)
    w = mdot(d + pN, d + pN)
    return np.sign(w) * np.sqrt(np.abs(w)), Q2


def prep(d, seed=0):
    """Event arrays for the numba kernels from an S_<k>.npz dict. Returns dict with p, code, msl (slot rest masses),
    off, lep, elig (bool per slot), ctx (context bin), partner (context-matched mixing partner, never itself)."""
    p = np.ascontiguousarray(d['p'], np.float64)
    off = np.ascontiguousarray(d['off'], np.int64)
    lep = np.ascontiguousarray(d['lep'], np.int64)
    R = len(off) - 1
    code = species_code(d['pdg'])
    m2 = p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)
    msl = np.sqrt(np.clip(m2, 0, None))
    n = np.diff(off)
    elig = np.ones(len(p), bool)
    elig[off[1:] - 1] = False                                   # remnant
    elig[off[:-1] + lep] = False                                # lead lepton
    nel = n - 2
    Wl, Q2 = lepton_wq2(p, off, lep, d['W'], d['kmag'])
    E0 = d['E0']
    cb = (np.digitize(E0, [1.0, 2.0, 4.0]) * 4 + np.digitize(Wl, [1.1, 1.4, 2.0])) * 3 + np.digitize(Q2, [0.2, 0.6])
    ctx = cb * 4 + np.digitize(nel, [5, 8, 13])
    rng = np.random.default_rng(seed)
    partner = np.empty(R, np.int64)
    order = np.argsort(ctx, kind='stable')
    cs = ctx[order]
    starts = np.r_[0, np.nonzero(np.diff(cs))[0] + 1, R]
    for a, b in zip(starts[:-1], starts[1:]):
        idx = order[a:b].copy()
        rng.shuffle(idx)
        if len(idx) == 1:
            partner[idx[0]] = order[(a + 1) % R] if R > 1 else idx[0]
        else:
            partner[idx] = np.roll(idx, 1)
    return dict(p=p, code=code, msl=msl, off=off, lep=lep, elig=elig, ctx=ctx.astype(np.int32), partner=partner, R=R,
                Wl=Wl, Q2=Q2, E0=E0)


# ------------------------------------------------------------------------------------------------ objects
MAXOBJ = 160
MAXITEM = 256


@njit(cache=True, inline='always')
def _mass(e, x, y, z):
    m2 = e * e - x * x - y * y - z * z
    return math.sqrt(m2) if m2 > 0.0 else 0.0


@njit(cache=True)
def lookup(row, Q, bump_of, ptab, b_on):
    """Narrow-structure lookup: returns (bump id or -1, purity P). O(1)."""
    k = fbin(Q)
    if k < 0:
        return -1, 0.0
    b = bump_of[row, k]
    if b < 0 or not b_on[b]:
        return -1, 0.0
    return b, ptab[row, k]


@njit(cache=True)
def build_objects(r, p, code, msl, off, elig, mode, pmin, row2, row3, bump_of, ptab, b_on, b_tok, row_qhi, seedmax,
                  tok_kind, O4, Om, Omask, Otok, Olev, Os, Oc, Ob, Oq, Op, items, nitem_in, count_only):
    """Objects of event r into O* (4-momentum, mass, member mask, token, level, score s_N, children (3 object ids, -1),
    bump id, Q, P). mode 0: particles only; 1: + pair composites; 2: + flat-triple composites.
    If items is not None-like (items.shape[0] > 0), every narrow level-1 candidate (P >= pmin, active bump) is also
    appended as an item row [object id]. Returns (n_objects, n_particles, n_items, counters...).
    Composite objects are created only for bumps with a token (b_tok >= 0)."""
    a0 = off[r]
    b0 = off[r + 1]
    no = 0
    for s in range(a0, b0):
        if elig[s] and no < MAXOBJ:
            O4[no, 0] = p[s, 0]; O4[no, 1] = p[s, 1]; O4[no, 2] = p[s, 2]; O4[no, 3] = p[s, 3]
            Om[no] = msl[s]; Omask[no] = np.uint64(1) << np.uint64(s - a0); Otok[no] = code[s]; Olev[no] = 0
            Os[no] = 0.0; Oc[no, 0] = -1; Oc[no, 1] = -1; Oc[no, 2] = -1; Ob[no] = -1; Oq[no] = 0.0; Op[no] = 0.0
            no += 1
    npart = no
    ni = nitem_in
    npair_seen = 0
    npair_cand = 0
    nseed = 0
    ntrip_seen = 0
    ntrip_cand = 0
    if mode == 0:
        return no, npart, ni, npair_seen, npair_cand, nseed, ntrip_seen, ntrip_cand
    # level-1 pairs of particles
    for a in range(npart):
        ta = Otok[a]
        for b in range(a + 1, npart):
            tb = Otok[b]
            key = ta * T + tb if ta <= tb else tb * T + ta
            row = row2[key]
            if row < 0:
                continue
            e = O4[a, 0] + O4[b, 0]; x = O4[a, 1] + O4[b, 1]; y = O4[a, 2] + O4[b, 2]; z = O4[a, 3] + O4[b, 3]
            m = _mass(e, x, y, z)
            Q = m - Om[a] - Om[b]
            npair_seen += 1
            if Q > row_qhi[row]:
                continue
            bid, P = lookup(row, Q, bump_of, ptab, b_on)
            if bid < 0 or P < pmin:
                continue
            npair_cand += 1
            if count_only:
                continue
            if no < MAXOBJ:
                O4[no, 0] = e; O4[no, 1] = x; O4[no, 2] = y; O4[no, 3] = z
                Om[no] = m; Omask[no] = Omask[a] | Omask[b]; Otok[no] = b_tok[bid] if b_tok[bid] >= 0 else -1
                Olev[no] = 1; Os[no] = -math.log(max(1.0 - P, 1e-6)); Oc[no, 0] = a; Oc[no, 1] = b; Oc[no, 2] = -1
                Ob[no] = bid; Oq[no] = Q; Op[no] = P
                if items.shape[0] > 0 and ni < items.shape[0]:
                    items[ni] = no; ni += 1
                no += 1
    if mode == 1:
        return no, npart, ni, npair_seen, npair_cand, nseed, ntrip_seen, ntrip_cand
    # level-1 flat triples of particles: compact seed (a<b) + particle c>b
    for a in range(npart):
        ta = Otok[a]
        for b in range(a + 1, npart):
            tb = Otok[b]
            key = ta * T + tb if ta <= tb else tb * T + ta
            smax = seedmax[key]
            if smax < 0.0:
                continue
            e = O4[a, 0] + O4[b, 0]; x = O4[a, 1] + O4[b, 1]; y = O4[a, 2] + O4[b, 2]; z = O4[a, 3] + O4[b, 3]
            mab = _mass(e, x, y, z)
            if mab - Om[a] - Om[b] > smax:
                continue
            nseed += 1
            for c in range(b + 1, npart):
                tc = Otok[c]
                t1, t2, t3 = ta, tb, tc
                if t1 > t2:
                    t1, t2 = t2, t1
                if t2 > t3:
                    t2, t3 = t3, t2
                if t1 > t2:
                    t1, t2 = t2, t1
                row = row3[(t1 * T + t2) * T + t3]
                if row < 0:
                    continue
                e3 = e + O4[c, 0]; x3 = x + O4[c, 1]; y3 = y + O4[c, 2]; z3 = z + O4[c, 3]
                m = _mass(e3, x3, y3, z3)
                Q = m - Om[a] - Om[b] - Om[c]
                ntrip_seen += 1
                if Q > row_qhi[row]:
                    continue
                bid, P = lookup(row, Q, bump_of, ptab, b_on)
                if bid < 0 or P < pmin:
                    continue
                ntrip_cand += 1
                if count_only:
                    continue
                if no < MAXOBJ:
                    O4[no, 0] = e3; O4[no, 1] = x3; O4[no, 2] = y3; O4[no, 3] = z3
                    Om[no] = m; Omask[no] = Omask[a] | Omask[b] | Omask[c]
                    Otok[no] = b_tok[bid] if b_tok[bid] >= 0 else -1
                    Olev[no] = 1; Os[no] = -math.log(max(1.0 - P, 1e-6)); Oc[no, 0] = a; Oc[no, 1] = b; Oc[no, 2] = c
                    Ob[no] = bid; Oq[no] = Q; Op[no] = P
                    if items.shape[0] > 0 and ni < items.shape[0]:
                        items[ni] = no; ni += 1
                    no += 1
    return no, npart, ni, npair_seen, npair_cand, nseed, ntrip_seen, ntrip_cand


# ------------------------------------------------------------------------------------------------ discovery histograms
@njit(cache=True)
def _sort3(t1, t2, t3):
    if t1 > t2:
        t1, t2 = t2, t1
    if t2 > t3:
        t2, t3 = t3, t2
    if t1 > t2:
        t1, t2 = t2, t1
    return t1, t2, t3


@njit(cache=True)
def _want(kinds_present, need):
    """need: 0 = any; 1 = all particles; 2 = >= 1 composite; 3 = >= 1 triple composite."""
    if need == 0:
        return True
    if need == 1:
        return kinds_present == 0
    if need == 2:
        return kinds_present >= 1
    return (kinds_present & 2) != 0


@njit(cache=True)
def hist_pass(r0, r1, p, code, msl, off, elig, partner, mode, pobj, need2, need3, q2max, q3max,
              row2, row3, bump_of, ptab, b_on, b_tok, row_qhi, seedmax, tok_kind,
              cls2, cls3, tf, mc, cnt2, cnt3, count_keys):
    """Accumulate true (fine grid tf[class, KF], uint32) and mixed (coarse grid mc[class, KC], float64) histograms of
    groups over events r0..r1-1. Objects built with build_objects(mode, pobj). need2/need3: group filters for pairs /
    triples (_want codes; -1 = family off). count_keys: only count keys (cnt2 [T*T], cnt3 [T^3]) for class selection."""
    O4 = np.zeros((MAXOBJ, 4)); Om = np.zeros(MAXOBJ); Omask = np.zeros(MAXOBJ, np.uint64); Otok = np.zeros(MAXOBJ, np.int64)
    Olev = np.zeros(MAXOBJ, np.int64); Os = np.zeros(MAXOBJ); Oc = np.zeros((MAXOBJ, 3), np.int64); Ob = np.zeros(MAXOBJ, np.int64)
    Oq = np.zeros(MAXOBJ); Op = np.zeros(MAXOBJ)
    P4 = np.zeros((MAXOBJ, 4)); Pm = np.zeros(MAXOBJ); Pmask = np.zeros(MAXOBJ, np.uint64); Ptok = np.zeros(MAXOBJ, np.int64)
    Plev = np.zeros(MAXOBJ, np.int64); Ps = np.zeros(MAXOBJ); Pc = np.zeros((MAXOBJ, 3), np.int64); Pb = np.zeros(MAXOBJ, np.int64)
    Pq = np.zeros(MAXOBJ); Pp = np.zeros(MAXOBJ)
    dummy = np.zeros(0, np.int64)
    ci = np.zeros(T); cj = np.zeros(T)
    for r in range(r0, r1):
        no = build_objects(r, p, code, msl, off, elig, mode, pobj, row2, row3, bump_of, ptab, b_on, b_tok, row_qhi,
                           seedmax, tok_kind, O4, Om, Omask, Otok, Olev, Os, Oc, Ob, Oq, Op, dummy, 0, False)[0]
        # true pairs
        if need2 >= 0:
            for a in range(no):
                ta = Otok[a]
                if ta < 0:
                    continue
                for b in range(a + 1, no):
                    tb = Otok[b]
                    if tb < 0 or (Omask[a] & Omask[b]) != 0:
                        continue
                    kp = tok_kind[ta] | tok_kind[tb]
                    if not _want(kp, need2):
                        continue
                    m = _mass(O4[a, 0] + O4[b, 0], O4[a, 1] + O4[b, 1], O4[a, 2] + O4[b, 2], O4[a, 3] + O4[b, 3])
                    Q = m - Om[a] - Om[b]
                    if Q > q2max:
                        continue
                    key = ta * T + tb if ta <= tb else tb * T + ta
                    if count_keys:
                        cnt2[key] += 1
                        continue
                    c = cls2[key]
                    if c >= 0:
                        k = fbin(Q)
                        if k >= 0:
                            tf[c, k] += 1
        # true triples (seed a<b compact, c>b)
        if need3 >= 0:
            for a in range(no):
                ta = Otok[a]
                if ta < 0:
                    continue
                for b in range(a + 1, no):
                    tb = Otok[b]
                    if tb < 0 or (Omask[a] & Omask[b]) != 0:
                        continue
                    e = O4[a, 0] + O4[b, 0]; x = O4[a, 1] + O4[b, 1]; y = O4[a, 2] + O4[b, 2]; z = O4[a, 3] + O4[b, 3]
                    if _mass(e, x, y, z) - Om[a] - Om[b] > q3max:
                        continue
                    mab = Omask[a] | Omask[b]
                    for c in range(b + 1, no):
                        tc = Otok[c]
                        if tc < 0 or (Omask[c] & mab) != 0:
                            continue
                        kp = tok_kind[ta] | tok_kind[tb] | tok_kind[tc]
                        if not _want(kp, need3):
                            continue
                        m = _mass(e + O4[c, 0], x + O4[c, 1], y + O4[c, 2], z + O4[c, 3])
                        Q = m - Om[a] - Om[b] - Om[c]
                        if Q > q3max:
                            continue
                        t1, t2, t3 = _sort3(ta, tb, tc)
                        key = (t1 * T + t2) * T + t3
                        if count_keys:
                            cnt3[key] += 1
                            continue
                        cc = cls3[key]
                        if cc >= 0:
                            k = fbin(Q)
                            if k >= 0:
                                tf[cc, k] += 1
        if count_keys:
            continue
        # mixed: partner event objects
        j = partner[r]
        npo = build_objects(j, p, code, msl, off, elig, mode, pobj, row2, row3, bump_of, ptab, b_on, b_tok, row_qhi,
                            seedmax, tok_kind, P4, Pm, Pmask, Ptok, Plev, Ps, Pc, Pb, Pq, Pp, dummy, 0, False)[0]
        ci[:] = 0.0
        cj[:] = 0.0
        for a in range(no):
            if Otok[a] >= 0:
                ci[Otok[a]] += 1.0
        for a in range(npo):
            if Ptok[a] >= 0:
                cj[Ptok[a]] += 1.0
        if need2 >= 0:
            for a in range(no):
                ta = Otok[a]
                if ta < 0:
                    continue
                for b in range(npo):
                    tb = Ptok[b]
                    if tb < 0:
                        continue
                    kp = tok_kind[ta] | tok_kind[tb]
                    if not _want(kp, need2):
                        continue
                    if ta == tb:
                        w = (ci[ta] - 1.0) / (2.0 * cj[ta])
                    else:
                        w = 0.5 * ci[tb] / cj[tb]
                    if w <= 0.0:
                        continue
                    m = _mass(O4[a, 0] + P4[b, 0], O4[a, 1] + P4[b, 1], O4[a, 2] + P4[b, 2], O4[a, 3] + P4[b, 3])
                    Q = m - Om[a] - Pm[b]
                    if Q > q2max:
                        continue
                    key = ta * T + tb if ta <= tb else tb * T + ta
                    c = cls2[key]
                    if c >= 0:
                        k = fbin(Q)
                        if k >= 0:
                            mc[c, k // CW] += w
        if need3 >= 0:
            for a in range(no):
                ta = Otok[a]
                if ta < 0:
                    continue
                for b in range(a + 1, no):
                    tb = Otok[b]
                    if tb < 0 or (Omask[a] & Omask[b]) != 0:
                        continue
                    e = O4[a, 0] + O4[b, 0]; x = O4[a, 1] + O4[b, 1]; y = O4[a, 2] + O4[b, 2]; z = O4[a, 3] + O4[b, 3]
                    qab = _mass(e, x, y, z) - Om[a] - Om[b]
                    if qab > q3max:
                        continue
                    for c in range(npo):
                        tc = Ptok[c]
                        if tc < 0:
                            continue
                        kp = tok_kind[ta] | tok_kind[tb] | tok_kind[tc]
                        if not _want(kp, need3):
                            continue
                        w = (ci[tc] - (1.0 if ta == tc else 0.0) - (1.0 if tb == tc else 0.0)) / cj[tc]
                        if w <= 0.0:
                            continue
                        m = _mass(e + P4[c, 0], x + P4[c, 1], y + P4[c, 2], z + P4[c, 3])
                        Q = m - Om[a] - Om[b] - Pm[c]
                        if Q > q3max:
                            continue
                        t1, t2, t3 = _sort3(ta, tb, tc)
                        cc = cls3[(t1 * T + t2) * T + t3]
                        if cc >= 0:
                            k = fbin(Q)
                            if k >= 0:
                                mc[cc, k // CW] += w
    return 0
