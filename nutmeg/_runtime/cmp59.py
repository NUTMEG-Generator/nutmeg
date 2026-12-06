"""Test 59 (5 Nov 2026): recursive committed subsystems -- the structure side (CPU, numpy / Python, no model).

Rules (V1, accepted by the user; Stage 0 PREREG59_S0 / RESULTS59_S0), with the per-composite open cap (NOTES59.md 1.1):
  * members: independent slots other than the lead lepton (en50.lepton_slot: first lepton-species slot); never the remnant;
  * top-level composite C: 3..6 slots, span <= LWIN (gaps included), realised excess m(C) - sum m_i <= DELTA and m(C) <= MCAP;
  * sub-composite D (depth 2, particles only): >= 2 slots inside one top, same excess / mass rules, chosen lazily at its first
    slot by the parent's gate, from the parent's UNCLAIMED remaining set R (D == R allowed when R != C: a 'remainder sub');
  * a system is open from its first slot until it has no member left that is neither emitted nor claimed by one of its own
    open subs (DESIGN59 closure: the last child is the remainder);
  * open cap, per top-level composite: the top (while open) + its open subs <= OCAP = 3.  Different top-level composites are
    not counted against each other (NOTES59.md 1.1: the only reading of V1's cap under which the factorised DP is exact).
Sampler-side choice sets (prefix + species only; the gates' normalisers run over exactly these):
  main context (j, K):   C = {j} u X, X a subset of the eligible unclaimed slots in (j, j+LWIN-1], 2 <= |X| <= 5,
                         sum_C m < MCAP  (the excess window [0, min(DELTA, MCAP - sum m, kappa)] is then non-empty);
  inner context (C, R, n_open_subs, c):  D = {c} u Y, Y a non-empty subset of R - {c}, sum_D m < MCAP, D != C, cap kept;
                         D == R additionally needs the (already committed) m(R) <= MCAP and m(R) - sum_R m <= DELTA.
Exact likelihood: p(x) = sum_z p(x, z) by a forward DP (DAG log-sum-exp).  Outer states = claimed sets K (slots of open
top-level composites not yet emitted); every top-level composite's internal structure is summed separately (inner DAG per
candidate C, value Z_C), which is exact because nothing inside C depends on K or on other composites (per-composite cap).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

DELTA, MCAP, LWIN, KMAX, OCAP = 0.8, 1.0, 10, 6, 3
TOP_MIN = 3

# term kinds (geometry / density terms evaluated by the model)
K_MT, K_OT, K_MEM, K_SOT = 0, 1, 2, 3          # main particle at K != 0 | main opens top C | member emission | sub opening


def mask_of(slots):
    b = 0
    for s in slots:
        b |= 1 << int(s)
    return b


def bits(mask):
    out, i = [], 0
    while mask:
        if mask & 1:
            out.append(i)
        mask >>= 1
        i += 1
    return out


def popc(mask):
    return bin(mask).count('1')


def first(mask):
    return (mask & -mask).bit_length() - 1


def minv(q):
    m2 = q[..., 0] ** 2 - (q[..., 1:] ** 2).sum(-1)
    return np.sign(m2) * np.sqrt(np.abs(m2))


# ------------------------------------------------------------------------------------------------ realised candidates
def candidates(p, m, elig, kmax=KMAX, lmax=LWIN, dmax=DELTA, mmax=MCAP):
    """Every slot set S of eligible slots with 2 <= |S| <= kmax, span <= lmax, realised excess m(S) - sum m <= dmax and
    m(S) <= mmax (DFS; excess and mass are monotone under adding a particle up to float rounding, census59_lib).
    p [n, 4] float64 (chart frame), m [n] chart rest masses. Returns dict mask -> (size, excess, mass)."""
    out = {}
    el = list(elig)
    for ia, a in enumerate(el):
        win = [b for b in el[ia + 1:] if b - a + 1 <= lmax]
        stack = [(0, p[a].copy(), m[a], (a,))]
        while stack:
            start, q, ms, mem = stack.pop()
            for ib in range(start, len(win)):
                b = win[ib]
                q2 = q + p[b]
                ms2 = ms + m[b]
                mq = float(minv(q2))
                exc = mq - ms2
                if exc > dmax or mq > mmax:
                    continue
                mem2 = mem + (b,)
                out[mask_of(mem2)] = (len(mem2), exc, mq)
                if len(mem2) < kmax:
                    stack.append((ib + 1, q2, ms2, mem2))
    return out


# ------------------------------------------------------------------------------------------------ sampler-side choice sets
def allowed_tops(j, K, elig_mask, m, n_ind):
    """Masks of every top-level pattern C allowed at main context (j, K) (sorted by mask). m: chart masses (indexable)."""
    if not (elig_mask >> j) & 1:
        return []
    win = [k for k in range(j + 1, min(j + LWIN, n_ind)) if (elig_mask >> k) & 1 and not (K >> k) & 1]
    if len(win) < 2:
        return []
    mj = m[j]
    out = []
    # depth-first over the window in slot order with mass pruning (masses >= 0, so sum m only grows)
    stack = [(0, mj, 1 << j, 0)]
    while stack:
        start, ms, msk, nx = stack.pop()
        for i in range(start, len(win)):
            k = win[i]
            ms2 = ms + m[k]
            if not ms2 < MCAP:
                continue
            msk2 = msk | (1 << k)
            if nx + 1 >= 2:
                out.append(msk2)
            if nx + 1 < KMAX - 1:
                stack.append((i + 1, ms2, msk2, nx + 1))
    out.sort()
    return out


def allowed_subs(c, R, C, n_sub_open, m, rem_ok):
    """Masks of every sub pattern D allowed at inner context (C, R, n_open_subs, c): D = {c} u Y, Y non-empty in R - {c},
    sum_D m < MCAP, D != C, and the per-top cap: (C still open after: R - D non-empty) + open subs + 1 <= OCAP.
    rem_ok: whether D == R passes its committed-mass rule (m(R) <= MCAP, m(R) - sum_R m <= DELTA). Sorted by mask."""
    others = [k for k in bits(R) if k != c]
    out = []
    mc = m[c]
    for r in range(1, len(others) + 1):
        for Y in itertools.combinations(others, r):
            D = (1 << c) | mask_of(Y)
            if D == C:
                continue
            if not (mc + sum(m[k] for k in Y)) < MCAP:
                continue
            open_after = (1 if (R & ~D) else 0) + n_sub_open + 1
            if open_after > OCAP:
                continue
            if D == R and not rem_ok:
                continue
            out.append(D)
    out.sort()
    return out


# ------------------------------------------------------------------------------------------------ one event's DP program
class Program:
    """Per-event factorised DP program (pure structure; every density / gate value is evaluated by the model).
    terms:   list of (kind, j_g, sys_bits, sys_dep, obj_bits, rest_bits, rest_dep, depth, S_bits)   (kind K_*; j_g = slot of
             the GRU state; sys = system emitting; obj = emitted particle (1 bit) or composite; rest = system - obj)
    gates:   list of (ctx_kind, j, K_or_C, R, n_sub, allowed list or None) -- ctx_kind 0 main, 1 inner
    decs:    list of (gate index, choice): choice -1 = particle, else index into the gate's allowed list
    inner:   dict C -> (nodes [(level, key)], edges [(src, dst, [refs])], end node)
    outer:   nodes [(boundary, key)], edges [(src, dst, [refs])], end node
    refs:    ('lp', j) | ('lpt', j) | ('t', term idx) | ('d', dec idx) | ('z', C)"""

    __slots__ = ('n_ind', 'terms', 'term_ix', 'gates', 'gate_ix', 'decs', 'dec_ix', 'inner', 'outer_nodes', 'outer_edges',
                 'outer_end', 'n_tops')

    def __init__(self):
        self.terms, self.term_ix, self.gates, self.gate_ix, self.decs, self.dec_ix = [], {}, [], {}, [], {}
        self.inner = {}
        self.outer_nodes, self.outer_edges, self.outer_end = [], [], None
        self.n_tops = 0

    def term(self, spec):
        k = self.term_ix.get(spec)
        if k is None:
            k = len(self.terms)
            self.terms.append(spec)
            self.term_ix[spec] = k
        return ('t', k)

    def gate(self, key, allowed):
        g = self.gate_ix.get(key)
        if g is None:
            g = len(self.gates)
            self.gates.append(key + (allowed,))
            self.gate_ix[key] = g
        return g

    def dec(self, g, choice):
        k = self.dec_ix.get((g, choice))
        if k is None:
            k = len(self.decs)
            self.decs.append((g, choice))
            self.dec_ix[(g, choice)] = k
        return ('d', k)


def event_program(p, m, n, elig_mask, tail_row, cand=None, use_gates=True):
    """Factorised DP program of one event. p [n, 4] float64 (slots 0..n-2 independent, n-1 the remnant), m [n] chart masses
    (remnant: its lower mass), elig_mask: eligible member slots (bits), tail_row: T51's fixed-dependent tail (n >= 3, the
    remnant mass fixed) -- its split a = n-3 carries the joint (a, b) term. cand: realised candidates (computed if None)."""
    n_ind = n - 1
    pr = Program()
    pr.n_ind = n_ind
    if cand is None:
        cand = candidates(p, m, [k for k in range(n_ind) if (elig_mask >> k) & 1])
    tops_by_first = {}
    for C, (sz, exc, mC) in cand.items():
        if sz >= TOP_MIN:
            tops_by_first.setdefault(first(C), []).append(C)
    for v in tops_by_first.values():
        v.sort()
    msum = {}

    def summ(X):
        v = msum.get(X)
        if v is None:
            v = float(sum(m[k] for k in bits(X)))
            msum[X] = v
        return v

    # ---------------------------------------------------------------------------------------------- inner DAG of a top
    def inner_dag(C):
        """Internal structure sum of top C: nodes (level, (R, subs)), subs = tuple of (D, R_D) sorted."""
        mem = bits(C)
        subs_c = sorted(D for D in cand if (D & ~C) == 0 and D != C)
        nodes = [(0, (C, ()))]
        nix = {nodes[0][1]: 0}
        edges = []
        frontier = [0]
        for lvl, c in enumerate(mem):
            nxt = {}
            cb = 1 << c
            for src in frontier:
                R, subs = nodes[src][1]

                def add(state, refs):
                    key = (lvl + 1, state)
                    d = nxt.get(key)
                    if d is None:
                        d = len(nodes)
                        nodes.append(key)
                        nxt[key] = d
                    edges.append((src, d, refs))
                if R & cb:
                    if R == cb:                                  # closure: the remainder, no density, no gate
                        add((0, subs), [])
                        continue
                    ns = len(subs)
                    mR = None
                    rem_ok = False
                    if R != C:
                        sR = cand.get(R)
                        rem_ok = sR is not None                 # m(R) <= MCAP and excess <= DELTA (realised = committed)
                    allowed = allowed_subs(c, R, C, ns, m, rem_ok) if use_gates else []
                    # the gate is consulted only if a sub could be opened here
                    real = [D for D in allowed if D in cand and (D & cb)]
                    if allowed:
                        g = pr.gate((1, c, C, R, ns), allowed if real else None)
                        dp = [pr.dec(g, -1)]
                    else:
                        g, dp = None, []
                    add((R & ~cb, subs), dp + [pr.term((K_MEM, c, R, False, cb, R & ~cb, False, 1, C))])
                    for D in real:
                        ai = allowed.index(D)
                        refs = [pr.dec(g, ai)]
                        if D != R:
                            refs.append(pr.term((K_SOT, c, R, False, D, R & ~D, False, 1, C)))
                        refs.append(pr.term((K_MEM, c, D, False, cb, D & ~cb, False, 2, D)))
                        subs2 = tuple(sorted(subs + ((D, D & ~cb),)))
                        add((R & ~D, subs2), refs)
                else:
                    own = [i for i, (D, RD) in enumerate(subs) if RD & cb]
                    assert len(own) == 1, (C, R, subs, c)
                    D, RD = subs[own[0]]
                    rest = subs[:own[0]] + subs[own[0] + 1:]
                    if RD == cb:
                        add((R, rest), [])
                    else:
                        subs2 = tuple(sorted(rest + ((D, RD & ~cb),)))
                        add((R, subs2), [pr.term((K_MEM, c, RD, False, cb, RD & ~cb, False, 2, D))])
            frontier = sorted(nxt.values())
        end = [i for i in frontier if nodes[i][1] == (0, ())]
        assert len(end) == 1 and len(frontier) == 1, (C, [nodes[i] for i in frontier])
        pr.inner[C] = (nodes, edges, end[0])

    # ---------------------------------------------------------------------------------------------- outer DAG
    onodes = [(0, 0)]
    oix = {(0, 0): 0}
    oedges = []
    frontier = {0: [0]}                                      # boundary -> node ids

    def onode(bnd, key):
        k = (bnd, key)
        d = oix.get(k)
        if d is None:
            d = len(onodes)
            onodes.append(k)
            oix[k] = d
            frontier.setdefault(bnd, []).append(d)
        return d

    a_tail = n_ind - 2 if tail_row else -1                    # T51 tail split a = n-3 (joint with b = n-2)
    for j in range(n_ind):
        jb = 1 << j
        for src in sorted(frontier.get(j, [])):
            K = onodes[src][1]
            if isinstance(K, tuple):                          # ('J', 0): T51 joint tail already covered slot b
                oedges.append((src, onode(j + 1, 0), []))
                continue
            if K & jb:
                oedges.append((src, onode(j + 1, K & ~jb), []))
                continue
            allowed = allowed_tops(j, K, elig_mask, m, n_ind) if use_gates else []
            real = [C for C in tops_by_first.get(j, []) if not (C & K)] if allowed else []
            if allowed:
                g = pr.gate((0, j, K, 0, 0), allowed if real else None)
                dp = [pr.dec(g, -1)]
            else:
                g, dp = None, []
            if K == 0:
                if j == a_tail:
                    oedges.append((src, onode(j + 1, ('J', 0)), dp + [('lp', j)]))
                elif tail_row and j == n_ind - 1:
                    oedges.append((src, onode(j + 1, 0), dp + [('lpt', j)]))
                else:
                    oedges.append((src, onode(j + 1, 0), dp + [('lp', j)]))
            else:
                oedges.append((src, onode(j + 1, K), dp + [pr.term((K_MT, j, ~K & _suffix(j, n_ind), True, jb,
                                                                     ~K & _suffix(j + 1, n_ind), True, 0, 0))]))
            for C in real:
                if C not in pr.inner:
                    inner_dag(C)
                    pr.n_tops += 1
                ai = allowed.index(C)
                sysb = ~K & _suffix(j, n_ind)
                refs = [pr.dec(g, ai), pr.term((K_OT, j, sysb, True, C, sysb & ~C, True, 0, C)), ('z', C)]
                oedges.append((src, onode(j + 1, K | (C & ~jb)), refs))
    end = [i for i in frontier.get(n_ind, []) if onodes[i][1] == 0]
    assert len(end) == 1 and len(frontier.get(n_ind, [])) == 1, [onodes[i] for i in frontier.get(n_ind, [])]
    pr.outer_nodes, pr.outer_edges, pr.outer_end = onodes, oedges, end[0]
    return pr


def _suffix(j, n_ind):
    """Bits of the independent slots j..n_ind-1."""
    return ((1 << n_ind) - 1) & ~((1 << j) - 1) if j < n_ind else 0


# ------------------------------------------------------------------------------------------------ brute force (checks)
def enumerate_z(p, m, n, elig_mask, cand=None):
    """Every allowed structure z (list of (C, (D_1, ...)) top-level composites with their subs) by exhaustive enumeration,
    independent of event_program: disjoint realised tops, subs = disjoint realised subsets inside each top, then the
    per-top open cap and the remainder-sub / lazy-choice semantics checked by simulating the slot sequence."""
    n_ind = n - 1
    if cand is None:
        cand = candidates(p, m, [k for k in range(n_ind) if (elig_mask >> k) & 1])
    tops = sorted(C for C, v in cand.items() if v[0] >= TOP_MIN)
    out = []

    def sub_sets(C):
        inside = sorted(D for D in cand if (D & ~C) == 0 and D != C)
        res = [()]

        def rec(i, chosen, used):
            for k in range(i, len(inside)):
                D = inside[k]
                if D & used:
                    continue
                ch = chosen + (D,)
                res.append(ch)
                rec(k + 1, ch, used | D)
        rec(0, (), 0)
        return res

    subs_of = {C: [ss for ss in sub_sets(C) if top_valid(C, ss, cand)] for C in tops}

    def rec(i, chosen, used):
        out.append(tuple(chosen))
        for k in range(i, len(tops)):
            C = tops[k]
            if C & used:
                continue
            for ss in subs_of[C]:
                rec(k + 1, chosen + [(C, ss)], used | C)
    rec(0, [], 0)
    return out


def top_valid(C, ss, cand):
    """Lazy-sub semantics inside one top: at every slot of C, simulate R / open subs; each sub must be opened at its first
    slot from C's unclaimed remaining set R (D != C; D == R only if R != C and its realised rules hold), and the per-top
    open count must stay <= OCAP."""
    R, open_subs = C, {}
    for c in bits(C):
        cb = 1 << c
        own = [D for D, RD in open_subs.items() if RD & cb]
        if own:
            D = own[0]
            open_subs[D] &= ~cb
            if open_subs[D] == 0:
                del open_subs[D]
            continue
        if not (R & cb):
            return False
        new = [D for D in ss if first(D) == c]
        if new:
            D = new[0]
            if (D & ~R) or D == C:
                return False
            if D == R and cand.get(R) is None:
                return False
            if (1 if (R & ~D) else 0) + len(open_subs) + 1 > OCAP:
                return False
            R &= ~D
            if D & ~cb:
                open_subs[D] = D & ~cb
        else:
            R &= ~cb
    return R == 0 and not open_subs


def z_path_refs(pr, z, n, tail_row, elig_mask, m):
    """The reference list (as in Program) of one structure z, built directly from z (brute force: no DAG). Uses the
    program's term / gate / decision indices (they must exist: the DP enumerates every allowed z)."""
    n_ind = n - 1
    refs = []
    owner_top = {}
    for C, ss in z:
        for k in bits(C):
            owner_top[k] = (C, ss)
    K = 0
    state = {}                                    # C -> [R, open subs dict]
    joint = False
    a_tail = n_ind - 2 if tail_row else -1
    for j in range(n_ind):
        jb = 1 << j
        if joint:
            joint = False
            continue
        if K & jb:
            C, ss = owner_top[j]
            R, subs = state[C]
            refs += _inner_refs(pr, C, ss, j, state, m)
            K &= ~jb
            continue
        allowed = allowed_tops(j, K, elig_mask, m, n_ind)
        gkey = (0, j, K, 0, 0)
        top = owner_top.get(j)
        if top is not None and first(top[0]) == j:
            C, ss = top
            g = pr.gate_ix[gkey]
            refs.append(('d', pr.dec_ix[(g, allowed.index(C))]))
            sysb = ~K & _suffix(j, n_ind)
            refs.append(('t', pr.term_ix[(K_OT, j, sysb, True, C, sysb & ~C, True, 0, C)]))
            state[C] = [C, {}]
            refs += _inner_refs(pr, C, ss, j, state, m)
            K |= C & ~jb
            continue
        if allowed:
            refs.append(('d', pr.dec_ix[(pr.gate_ix[gkey], -1)]))
        if K == 0:
            if j == a_tail:
                refs.append(('lp', j))
                joint = True
            elif tail_row and j == n_ind - 1:
                refs.append(('lpt', j))
            else:
                refs.append(('lp', j))
        else:
            refs.append(('t', pr.term_ix[(K_MT, j, ~K & _suffix(j, n_ind), True, jb, ~K & _suffix(j + 1, n_ind), True, 0, 0)]))
    return refs


def _inner_refs(pr, C, ss, c, state, m):
    R, subs = state[C]
    cb = 1 << c
    out = []
    own = [D for D, RD in subs.items() if RD & cb]
    if own:
        D = own[0]
        RD = subs[D]
        if RD != cb:
            out.append(('t', pr.term_ix[(K_MEM, c, RD, False, cb, RD & ~cb, False, 2, D)]))
            subs[D] = RD & ~cb
        else:
            del subs[D]
        return out
    if R == cb:
        state[C][0] = 0
        return out
    ns = len(subs)
    new = [D for D in ss if first(D) == c]
    gk = (1, c, C, R, ns)
    g = pr.gate_ix.get(gk)
    if new:
        D = new[0]
        allowed = pr.gates[g][5] if pr.gates[g][5] is not None else None
        assert allowed is not None
        out.append(('d', pr.dec_ix[(g, allowed.index(D))]))
        if D != R:
            out.append(('t', pr.term_ix[(K_SOT, c, R, False, D, R & ~D, False, 1, C)]))
        out.append(('t', pr.term_ix[(K_MEM, c, D, False, cb, D & ~cb, False, 2, D)]))
        state[C][0] = R & ~D
        subs[D] = D & ~cb
    else:
        if g is not None:
            out.append(('d', pr.dec_ix[(g, -1)]))
        out.append(('t', pr.term_ix[(K_MEM, c, R, False, cb, R & ~cb, False, 1, C)]))
        state[C][0] = R & ~cb
    return out


# ------------------------------------------------------------------------------------------------ compact encoding (builder)
_RCODE = {'lp': 1, 'lpt': 2, 't': 3, 'd': 4, 'z': 5}


def _enc_edges(edges, nodes, zi, base=0):
    E = len(edges)
    src = np.empty(E, np.int64); dst = np.empty(E, np.int64); lvl = np.empty(E, np.int64)
    rt = np.zeros((E, 3), np.int64); rv = np.zeros((E, 3), np.int64)
    for e, (s, d, rr) in enumerate(edges):
        src[e] = s + base; dst[e] = d + base; lvl[e] = nodes[d][0]
        for k, (t, v) in enumerate(rr):
            rt[e, k] = _RCODE[t]
            rv[e, k] = zi[v] if t == 'z' else v
    return src, dst, lvl, rt, rv


def encode_program(pr):
    """Program -> dict of numpy arrays with row-local indices (assembled by bld59.assemble_enc)."""
    terms = np.array(pr.terms, dtype=np.int64).reshape(-1, 9)
    gates = np.array([g[:5] for g in pr.gates], dtype=np.int64).reshape(-1, 5)
    pat_g, pat_bits, pat_base = [], [], []
    for gi, g in enumerate(pr.gates):
        pat_base.append(len(pat_bits))
        if g[5] is not None:
            pat_g += [gi] * len(g[5]); pat_bits += list(g[5])
    decs = np.array([(gi, -1 if ch < 0 else pat_base[gi] + ch) for gi, ch in pr.decs], dtype=np.int64).reshape(-1, 2)
    tops = list(pr.inner.keys())
    zi = {C: k for k, C in enumerate(tops)}
    parts, nb, ends = [], 0, []
    for C in tops:
        nodes, edges, end = pr.inner[C]
        parts.append(_enc_edges(edges, nodes, zi, nb))
        ends.append(nb + end)
        nb += len(nodes)
    cat = lambda i, w=None: (np.concatenate([q[i] for q in parts]) if parts else (np.zeros((0, 3) if w else 0, np.int64)))
    inner = dict(src=cat(0), dst=cat(1), lvl=cat(2), rt=cat(3, 3), rv=cat(4, 3), n=nb, ends=np.array(ends, np.int64),
                 starts=np.array([0] + [0] * 0, np.int64))
    # inner start node of each top = the node base of that top (level 0 node)
    starts, nb2 = [], 0
    for C in tops:
        starts.append(nb2); nb2 += len(pr.inner[C][0])
    inner['starts'] = np.array(starts, np.int64)
    o = _enc_edges(pr.outer_edges, pr.outer_nodes, zi)
    outer = dict(src=o[0], dst=o[1], lvl=o[2], rt=o[3], rv=o[4], n=len(pr.outer_nodes), end=pr.outer_end)
    return dict(terms=terms, gates=gates, pat_g=np.array(pat_g, np.int64), pat_bits=np.array(pat_bits, np.int64), decs=decs,
                tops=np.array(tops, np.int64), inner=inner, outer=outer)


def encode_chunk(args):
    """Worker: (p [N, M, 4], m [N, M], n [N], eb [N] (Python ints), tail [N]) -> list of encoded programs."""
    p, m, n, eb, tail = args
    out = []
    for i in range(len(n)):
        nb = int(n[i])
        if nb < 4:
            pr = event_program(p[i, :nb], m[i, :nb], nb, 0, bool(tail[i]), cand={})
        else:
            pr = event_program(p[i, :nb], m[i, :nb], nb, int(eb[i]), bool(tail[i]))
        out.append(encode_program(pr))
    return out
