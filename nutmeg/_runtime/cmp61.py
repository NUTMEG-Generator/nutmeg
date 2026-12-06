"""Test 61 Stage 1 (6 Nov 2026), with amendment 61' (03:00 CET: a remainder inner group is decided at the split that creates
it and its mass is drawn by the excess head; no lazy remainder option): parsed composites -- the structure side (CPU, numpy / Python, no model).

The structure z is OBSERVED: z = g(x), the frozen S0C parser's grouping (top-level groups, each with at most 3 inner
level-1 groups), read from the production sidecars. The model generates z with supervised heads; nothing is summed.

Structure family (the Test 59 mechanics, adjusted to the parser; stated in NOTES61_S1.md):
  * members: independent slots other than the lead lepton (the model's own lepton slot, en50.lepton_slot); never the
    remnant;
  * top-level group C: 2..KMAX member slots, span <= LWIN (first .. last slot, gaps included), species multiset in SIGS
    (the multisets the parser produced on the training data); excess m(C) - sum m <= DELTA (no mass cap);
  * inner group D (depth 2, particles only): >= 2 slots inside one top, species multiset in SUBSIGS, opened lazily at its
    first slot from the parent's unclaimed remaining set R (D == R allowed when R != C and its committed excess <= DELTA);
  * per-top open cap OCAP = 3 (the top while open + its open inner groups), as in Test 59;
  * groups the family cannot represent are left ungrouped (validate_groups; the fraction is reported).
Choice sets (prefix + species only). The open / close gate is a Bernoulli; the members of an opened group are chosen
ONE AT A TIME (coordinator, 6 Nov 01:30): a pointer over the admissible later slots plus STOP, conditioned on the members
chosen so far (product of supervised conditionals: exact, linear cost). Admissible = the set stays completable:
  main context (j, K):  members from the eligible unclaimed slots in (j, j+LWIN-1], in increasing slot order; slot k is
                        admissible iff some top signature s in SIGS contains multiset(P u {k}) and the slots after k in
                        the window can supply the rest (count test, exact); STOP iff multiset(P) in SIGS;
  inner context (C, R, n_open, c): the full list L of valid D (D = {c} u Y, Y a non-empty subset of R - {c}, multiset in
                        SUBSIGS, D != C, cap kept, D == R needs rem_ok: R != C and its committed excess <= DELTA); slot k
                        admissible iff some D in L extends P with k as its next member; STOP iff P in L.
Likelihood: log p(x, z) = the sum of the terms on z's single path (path_program): T51 terms where no group is open, the
Test 59 split terms for openings / members / ungrouped particles inside open spans, and the log-probabilities of every
gate decision on the path (close at every gate with a non-empty choice set where z opens nothing).
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np

import cmp59 as C59
from cmp59 import Program, bits, mask_of, popc, first, _suffix, K_MT, K_OT, K_MEM, K_SOT  # noqa: F401

DELTA, MCAP, LWIN, KMAX, OCAP = 1.0, 1.0e9, 32, 9, 3
TOP_MIN = 2
NSP = 25
SIGS, SUBSIGS = set(), set()
_SUBMS = set()                         # every sub-multiset (sorted tuple) of a top signature: DFS feasibility
_SIGV = np.zeros((0, NSP), np.int64)   # top signatures as species count vectors (vectorised existence check)


def configure(path=None, **kw):
    """Load the structure family (SIG61.json: lwin, kmax, delta, sigs, subsigs) and override constants."""
    global DELTA, LWIN, KMAX, SIGS, SUBSIGS, _SUBMS, _SIGV
    path = path or os.environ.get('SC_SIG61')
    if path:
        d = json.load(open(path))
        kw = dict(d, **kw)
    DELTA = float(kw.get('delta', DELTA)); LWIN = int(kw.get('lwin', LWIN)); KMAX = int(kw.get('kmax', KMAX))
    SIGS = {tuple(sorted(s)) for s in kw.get('sigs', [])}
    SUBSIGS = {tuple(sorted(s)) for s in kw.get('subsigs', [])}
    sub = set()
    for s in SIGS:
        for r in range(1, len(s) + 1):
            for c in itertools.combinations(s, r):
                sub.add(c)
    _SUBMS = sub
    V = np.zeros((len(SIGS), NSP), np.int64)
    for i, s in enumerate(sorted(SIGS)):
        for c in s:
            V[i, c] += 1
    _SIGV = V
    C59.LWIN, C59.DELTA, C59.MCAP, C59.KMAX, C59.OCAP = LWIN, DELTA, MCAP, KMAX, OCAP   # geo / bld helpers read cmp59


def sig_of(slots, sp):
    return tuple(sorted(int(sp[k]) for k in slots))


# ------------------------------------------------------------------------------------------------ choice sets
def _window(j, K, elig_mask, n_ind):
    return [k for k in range(j + 1, min(j + LWIN, n_ind)) if (elig_mask >> k) & 1 and not (K >> k) & 1]


def allowed_tops(j, K, elig_mask, sp, n_ind, stop_first=False):
    """Masks of every top pattern allowed at main context (j, K), sorted (sp: species codes per slot)."""
    if not (elig_mask >> j) & 1:
        return []
    win = _window(j, K, elig_mask, n_ind)
    if not win:
        return []
    out = []
    s0 = (int(sp[j]),)
    if s0 not in _SUBMS:
        return []
    stack = [(0, s0, 1 << j)]
    while stack:
        start, ms, msk = stack.pop()
        for i in range(start, len(win)):
            k = win[i]
            ms2 = tuple(sorted(ms + (int(sp[k]),)))
            if ms2 not in _SUBMS:
                continue
            msk2 = msk | (1 << k)
            if ms2 in SIGS:
                out.append(msk2)
                if stop_first:
                    return out
            if len(ms2) < KMAX:
                stack.append((i + 1, ms2, msk2))
    out.sort()
    return out


def exists_top(j, K, elig_mask, sp, n_ind):
    """allowed_tops non-empty (count test: exact, since any slots of the window can be chosen)."""
    if not (elig_mask >> j) & 1 or not len(_SIGV):
        return False
    win = _window(j, K, elig_mask, n_ind)
    if not win:
        return False
    cnt = np.zeros(NSP, np.int64)
    for k in win:
        cnt[int(sp[k])] += 1
    cnt[int(sp[j])] += 1
    has_j = _SIGV[:, int(sp[j])] >= 1
    return bool((has_j & (cnt[None] >= _SIGV).all(1)).any())


def allowed_subs(c, R, C, n_sub_open, sp, rem_ok):
    """Masks of every inner pattern D allowed at inner context (C, R, n_open, c), sorted."""
    others = [k for k in bits(R) if k != c]
    out = []
    for r in range(1, len(others) + 1):
        for Y in itertools.combinations(others, r):
            D = (1 << c) | mask_of(Y)
            if D == C:
                continue
            if sig_of((c,) + Y, sp) not in SUBSIGS:
                continue
            if (1 if (R & ~D) else 0) + n_sub_open + 1 > OCAP:
                continue
            if D == R and not rem_ok:
                continue
            out.append(D)
    out.sort()
    return out


def _cnt(slots, sp):
    c = np.zeros(NSP, np.int64)
    for k in slots:
        c[int(sp[k])] += 1
    return c


def top_options(P, last, j, K, elig_mask, sp, n_ind):
    """Pointer options of a top opening at main context (j, K) with chosen members P (bits, includes j), last chosen slot
    `last`: (admissible next slots [sorted], stop_ok)."""
    win = [k for k in _window(j, K, elig_mask, n_ind) if k > last]
    cP = _cnt(bits(P), sp)
    stop_ok = sig_of(bits(P), sp) in SIGS
    if not win or not len(_SIGV):
        return [], stop_ok
    okV = (_SIGV >= cP[None]).all(1)                       # signatures containing multiset(P)
    if not okV.any():
        return [], stop_ok
    V = _SIGV[okV]
    size = V.sum(1)
    opts = []
    # suffix counts of the window after each candidate
    suf = np.zeros((len(win) + 1, NSP), np.int64)
    for i in range(len(win) - 1, -1, -1):
        suf[i] = suf[i + 1]
        suf[i, int(sp[win[i]])] += 1
    nP = int(cP.sum())
    for i, k in enumerate(win):
        c2 = cP.copy(); c2[int(sp[k])] += 1
        need = V - c2[None]
        good = (need >= 0).all(1) & (size <= KMAX) & (size >= nP + 1) & (suf[i + 1][None] >= need).all(1)
        if good.any():
            opts.append(k)
    return opts, stop_ok


def inner_options(P, last, L):
    """Pointer options inside a top: L = the full valid list (allowed_subs). (admissible next slots, stop_ok)."""
    opts = set()
    for D in L:
        if (D & P) == P and D != P:
            rest = D & ~P
            k = first(rest)
            if k > last:
                opts.add(k)
    return sorted(opts), (P in L)


def pointer_steps(chosen, kind, j, K, elig_mask, sp, n_ind, L=None):
    """Supervised pointer steps of the chosen group (bits): list of (P, last, options, stop_ok, choice) with choice = an
    index into options or -1 = STOP. Raises _NotInChoiceSet if a step's choice is not admissible."""
    mem = bits(chosen)
    P, last = 1 << mem[0], mem[0]
    out = []
    for nxt in mem[1:] + [None]:
        if kind == 0:
            opts, stop_ok = top_options(P, last, j, K, elig_mask, sp, n_ind)
        else:
            opts, stop_ok = inner_options(P, last, L)
        if nxt is None:
            if not stop_ok:
                raise _NotInChoiceSet(f'stop at {P}')
            out.append((P, last, opts, stop_ok, -1))
        else:
            if nxt not in opts:
                raise _NotInChoiceSet(f'member {nxt} after {P}')
            out.append((P, last, opts, stop_ok, opts.index(nxt)))
            P |= 1 << nxt
            last = nxt
    return out


def minv(q):
    m2 = q[..., 0] ** 2 - (q[..., 1:] ** 2).sum(-1)
    return np.sign(m2) * np.sqrt(np.abs(m2))


def excess(p, m, X):
    b = bits(X)
    return float(minv(p[b].sum(0))) - float(sum(m[k] for k in b))


# ------------------------------------------------------------------------------------------------ validity of a parse
def validate_groups(groups, p, m, sp, n, elig_mask):
    """groups: list of (C, (D, ...)) from the parse. Returns (kept list, {reason: count}) -- a group the family cannot
    represent is dropped whole (stated approximation). Checks are in the order listed; one reason per dropped group."""
    n_ind = n - 1
    kept, why = [], {}

    def drop(r):
        why[r] = why.get(r, 0) + 1
    cand = []
    for C, ss in groups:
        mem = bits(C)
        if not (2 <= len(mem) <= KMAX):
            drop('size'); continue
        if any(not (elig_mask >> k) & 1 for k in mem) or mem[-1] >= n_ind:
            drop('member_not_eligible'); continue
        if mem[-1] - mem[0] + 1 > LWIN:
            drop('span'); continue
        if sig_of(mem, sp) not in SIGS:
            drop('signature'); continue
        if excess(p, m, C) > DELTA:
            drop('excess'); continue
        bad = None
        for D in ss:
            if (D & ~C) or popc(D) < 2 or D == C:
                bad = 'inner_shape'; break
            if sig_of(bits(D), sp) not in SUBSIGS:
                bad = 'inner_signature'; break
            if excess(p, m, D) > DELTA:
                bad = 'inner_excess'; break
        if bad is None and len({x for D in ss for x in bits(D)}) != sum(popc(D) for D in ss):
            bad = 'inner_overlap'
        if bad:
            drop(bad); continue
        cand.append((C, tuple(sorted(ss, key=lambda D: first(D)))))
    # sequential representability: every opening in its choice set at its context (claims of earlier groups)
    cand.sort(key=lambda t: first(t[0]))
    ok = []
    for z1 in cand:
        trial = ok + [z1]
        if path_refs_check(trial, p, m, sp, n, elig_mask) is None:
            ok.append(z1)
        else:
            drop('choice_set')
    return ok, why


def path_refs_check(z, p, m, sp, n, elig_mask):
    try:
        path_program(p, m, sp, n, elig_mask, False, z)
        return None
    except _NotInChoiceSet as e:
        return str(e)


class _NotInChoiceSet(Exception):
    pass


# ------------------------------------------------------------------------------------------------ the single path
class Program61(Program):
    """cmp59.Program + pointer steps: steps = list of (gate index, kind, P bits, last slot, options [slots], stop_ok,
    choice: index into options or -1 = STOP). Decisions: choice 0 = open, -1 = close (no pattern lists)."""

    def __init__(self):
        super().__init__()
        self.steps = []
        self.remc = {}                     # 61': gate index -> (candidate rest bits, flag 0 = member split / 1 = inner opening)

    def add_steps(self, g, kind, steps):
        out = []
        for P, last, opts, stop_ok, ch in steps:
            self.steps.append((g, kind, P, last, tuple(opts), bool(stop_ok), ch))
            out.append(('s', len(self.steps) - 1))
        return out


def path_program(p, m, sp, n, elig_mask, tail_row, z):
    """Program (terms, gates, decisions) of z's path and the reference list summing to log p(x, z). z: list of
    (C, (D, ...)) top-level groups with their inner groups. Raises _NotInChoiceSet if an opening is not in its choice set."""
    n_ind = n - 1
    pr = Program61()
    pr.n_ind = n_ind
    refs = []
    owner_top = {}
    for C, ss in z:
        for k in bits(C):
            owner_top[k] = (C, ss)
    K = 0
    state = {}
    joint = False
    a_tail = n_ind - 2 if tail_row else -1
    for j in range(n_ind):
        jb = 1 << j
        if joint:
            joint = False
            continue
        if K & jb:
            C, ss = owner_top[j]
            refs += _inner_step(pr, C, ss, j, state, p, m, sp)
            K &= ~jb
            continue
        top = owner_top.get(j)
        if top is not None and first(top[0]) == j:
            C, ss = top
            steps = pointer_steps(C, 0, j, K, elig_mask, sp, n_ind)
            g = pr.gate((0, j, K, 0, 0), None)
            refs.append(pr.dec(g, 0))
            refs += pr.add_steps(g, 0, steps)
            sysb = ~K & _suffix(j, n_ind)
            refs.append(pr.term((K_OT, j, sysb, True, C, sysb & ~C, True, 0, C, 0)))
            state[C] = [C, {}]
            refs += _inner_step(pr, C, ss, j, state, p, m, sp)
            K |= C & ~jb
            continue
        if exists_top(j, K, elig_mask, sp, n_ind):
            g = pr.gate((0, j, K, 0, 0), None)
            refs.append(pr.dec(g, -1))
        if K == 0:
            if j == a_tail:
                refs.append(('lp', j))
                joint = True
            elif tail_row and j == n_ind - 1:
                refs.append(('lpt', j))
            else:
                refs.append(('lp', j))
        else:
            refs.append(pr.term((K_MT, j, ~K & _suffix(j, n_ind), True, jb, ~K & _suffix(j + 1, n_ind), True, 0, 0, 0)))
    assert K == 0 and not any(v[0] for v in state.values()), (K, state)
    return pr, refs


def rem_candidate(Rr, C, ns_after, sp):
    """Amendment 61': the rest Rr left by a split inside top C may become an inner group (decided at that split, its mass then
    drawn by the excess head): >= 2 members, Rr != C, species multiset an inner signature, open cap (the top's own remaining
    set becomes empty) ns_after + 1 <= OCAP."""
    return popc(Rr) >= 2 and Rr != C and sig_of(bits(Rr), sp) in SUBSIGS and ns_after + 1 <= OCAP


def _inner_step(pr, C, ss, c, state, p, m, sp):
    R, subs = state[C]
    cb = 1 << c
    out = []
    own = [D for D, RD in subs.items() if RD & cb]
    if own:
        D = own[0]
        RD = subs[D]
        if RD != cb:
            out.append(pr.term((K_MEM, c, RD, False, cb, RD & ~cb, False, 2, D, 0)))
            subs[D] = RD & ~cb
        else:
            del subs[D]
        return out
    if R == cb:                                              # closure: the remainder, no density, no gate
        state[C][0] = 0
        return out
    ns = len(subs)
    allowed = allowed_subs(c, R, C, ns, sp, False)           # 61': no lazy remainder option
    if any(first(D) == c and D == R for D in ss):
        raise _NotInChoiceSet(f'remainder {R} at {c} in {C} not created at its split')
    new = [D for D in ss if first(D) == c]
    g = pr.gate((1, c, C, R, ns), None) if allowed else None

    def rem_gate(Rr, ns_after, flag):
        rem = Rr in ss
        cand = rem_candidate(Rr, C, ns_after, sp)
        if rem and not cand:
            raise _NotInChoiceSet(f'remainder {Rr} after {c} in {C} not a candidate')
        if cand:
            g2 = pr.gate((2, c, C, R, ns_after), None)
            pr.remc[g2] = (Rr, flag)
            out.append(pr.dec(g2, 0 if rem else -1))
        return rem
    if new:
        D = new[0]
        if D not in allowed:
            raise _NotInChoiceSet(f'inner {D} at {c} in {C}')
        out.append(pr.dec(g, 0))
        out += pr.add_steps(g, 1, pointer_steps(D, 1, c, 0, 0, sp, 0, L=allowed))
        Rr = R & ~D
        rem = rem_gate(Rr, ns + 1, 1)
        out.append(pr.term((K_SOT, c, R, False, D, Rr, False, 1, C, int(rem))))
        out.append(pr.term((K_MEM, c, D, False, cb, D & ~cb, False, 2, D, 0)))
        subs[D] = D & ~cb
        if rem:
            subs[Rr] = Rr
            state[C][0] = 0
        else:
            state[C][0] = Rr
    else:
        if g is not None:
            out.append(pr.dec(g, -1))
        Rr = R & ~cb
        rem = rem_gate(Rr, ns, 0)
        out.append(pr.term((K_MEM, c, R, False, cb, Rr, False, 1, C, int(rem))))
        if rem:
            subs[Rr] = Rr
            state[C][0] = 0
        else:
            state[C][0] = Rr
    return out


def empty_gates(n, elig_mask, sp):
    """Main-context gates of the empty structure (K = 0 throughout): slots with a non-empty choice set."""
    return [j for j in range(n - 1) if exists_top(j, 0, elig_mask, sp, n - 1)]
