"""Test 62 Stage 1a (6 Nov 2026): class-first composites -- the structure side (CPU, numpy / Python, no model).

Change 1 of DESIGN62 / PREREG62 on top of Test 61' (cmp61.py, unchanged and imported for the structure family limits, the
window and the Test 59 program machinery):
  * vocabulary (results/VOC62.json, built by scripts/voc62.py from TSIG62.json, rule count >= 30): NCLS nested classes,
    class = (top species multiset, sorted species multisets of its inner groups); direct members = top minus the inner
    multisets; NIN inner multisets;
  * class gate: at every main context (j, K) with a non-empty choice set, ONE categorical over {none} + the NCLS classes.
    Class c is admissible at (j, K) iff c's top multiset contains species(j) and the eligible unclaimed slots of the
    window (j, j + LWIN - 1] can supply the rest (exact count test, as cmp61.exists_top). Inadmissible mass goes to none
    (the model side: p(none) = softmax(none) + sum over inadmissible c of softmax(c));
  * member pointer: members one at a time in increasing slot order among the window slots whose species the class still
    needs, with the count test (the window slots after the pick can supply the rest); no STOP; a single option is forced
    and records no step;
  * inner groups: at a top member slot c not inside an open inner group (the lazy points of 61'), an inner decision over
    {direct member} + {pending inner multisets that contain species(c)} (options always completable: the top's remaining
    set R carries exactly the pending direct members plus the pending inner multisets); a single option is forced (no
    term). An inner group's other members: the inner pointer over the slots of R whose species the multiset still needs
    (count test). A rest that must be the class's last inner group (no pending direct member, one pending inner multiset)
    is FORCED to be that inner group at the split that creates it (61' rule: its mass from the excess head); grem61 is
    removed;
  * parsed groups whose nested class is not in the vocabulary are left ungrouped (counted, reason 'class_not_in_vocab').
Everything kinematic (terms K_MT / K_OT / K_MEM / K_SOT with the 61' remainder flag) is cmp61's, unchanged.
"""
from __future__ import annotations

import json
import os

import numpy as np

import cmp61 as C61
from cmp59 import Program, bits, mask_of, popc, first, _suffix, K_MT, K_OT, K_MEM, K_SOT  # noqa: F401

NSP = C61.NSP
HERE = os.path.dirname(os.path.abspath(__file__))
VOC_DEFAULT = os.path.join(os.path.dirname(HERE), 'results', 'VOC62.json')
NCLS, NIN = 0, 0
CLASSES = []                                  # dicts from VOC62.json
INNERS = []                                   # inner multisets (sorted tuples)
_TOPV = np.zeros((0, NSP), np.int64)          # class top multisets as species count vectors
_DIRV = np.zeros((0, NSP), np.int64)          # class direct members
_INV = np.zeros((0, NSP), np.int64)           # inner multisets
_CINN = np.zeros((0, 0), np.int64)            # class -> count of each inner multiset
_KEY = {}                                     # (top tuple, sorted inner tuples) -> class index
_INNER_IDX = {}
_CONF = False


def configure(path=None):
    """Load the structure family (cmp61.configure: SC_SIG61) and the class vocabulary (SC_VOC62 or results/VOC62.json)."""
    global NCLS, NIN, CLASSES, INNERS, _TOPV, _DIRV, _INV, _CINN, _KEY, _INNER_IDX, _CONF
    C61.configure()
    path = path or os.environ.get('SC_VOC62') or VOC_DEFAULT
    d = json.load(open(path))
    CLASSES = d['classes']
    INNERS = [tuple(s) for s in d['inners']]
    NCLS, NIN = len(CLASSES), len(INNERS)
    _TOPV = np.zeros((NCLS, NSP), np.int64)
    _DIRV = np.zeros((NCLS, NSP), np.int64)
    _INV = np.zeros((NIN, NSP), np.int64)
    _CINN = np.zeros((NCLS, NIN), np.int64)
    _INNER_IDX = {s: i for i, s in enumerate(INNERS)}
    _KEY = {}
    for i, s in enumerate(INNERS):
        for c in s:
            _INV[i, c] += 1
    for k, c in enumerate(CLASSES):
        for x in c['top']:
            _TOPV[k, x] += 1
        for x in c['direct']:
            _DIRV[k, x] += 1
        for i in c['inner_idx']:
            _CINN[k, i] += 1
        key = (tuple(c['top']), tuple(sorted(tuple(s) for s in c['inner'])))
        assert key not in _KEY, key
        _KEY[key] = k
        assert (_DIRV[k] + _CINN[k] @ _INV == _TOPV[k]).all(), c
        assert 2 <= len(c['top']) <= C61.KMAX, c
        # open cap (per top: the top while open + its open inner groups) can never bind for a vocabulary class: with d
        # direct members and k inner groups at most k + (d > 0) systems are open at once (the last inner group of a class
        # without direct members is the forced remainder, created when the top closes)
        kin = len(c['inner']); dn = len(c['direct'])
        assert kin + (1 if dn else 0) <= C61.OCAP, c
    tops = {tuple(c['top']) for c in CLASSES}
    assert tops == C61.SIGS, ('vocabulary tops differ from the structure family signatures', tops ^ C61.SIGS)
    assert set(INNERS) <= C61.SUBSIGS
    _CONF = True


def ensure():
    if not _CONF:
        configure()


def sig_of(slots, sp):
    return tuple(sorted(int(sp[k]) for k in slots))


def class_of(C, ss, sp):
    """Nested class index of a parsed group (C, inner masks) or -1 if not in the vocabulary."""
    key = (sig_of(bits(C), sp), tuple(sorted(sig_of(bits(D), sp) for D in ss)))
    return _KEY.get(key, -1)


def _cnt(slots, sp):
    c = np.zeros(NSP, np.int64)
    for k in slots:
        c[int(sp[k])] += 1
    return c


# ------------------------------------------------------------------------------------------------ choice sets
def class_admissible(j, K, elig_mask, sp, n_ind):
    """Bool [NCLS]: class c admissible at main context (j, K) (count test over the eligible unclaimed window slots)."""
    if not (elig_mask >> j) & 1 or not NCLS:
        return np.zeros(NCLS, bool)
    win = C61._window(j, K, elig_mask, n_ind)
    if not win:
        return np.zeros(NCLS, bool)
    cnt = _cnt(win, sp)
    cnt[int(sp[j])] += 1
    has_j = _TOPV[:, int(sp[j])] >= 1
    return has_j & (cnt[None] >= _TOPV).all(1)


def need_options(slots, need, sp):
    """Pointer options: slots (sorted candidate list), need (species counts still needed). Slot k is an option iff its
    species is needed and the candidates after k can supply the rest (exact count test)."""
    suf = np.zeros((len(slots) + 1, NSP), np.int64)
    for i in range(len(slots) - 1, -1, -1):
        suf[i] = suf[i + 1]
        suf[i, int(sp[slots[i]])] += 1
    out = []
    for i, k in enumerate(slots):
        s = int(sp[k])
        if need[s] <= 0:
            continue
        n2 = need.copy()
        n2[s] -= 1
        if (suf[i + 1] >= n2).all():
            out.append(k)
    return out


def top_member_options(cls, P, last, j, K, elig_mask, sp, n_ind):
    win = [k for k in C61._window(j, K, elig_mask, n_ind) if k > last]
    need = _TOPV[cls] - _cnt(bits(P), sp)
    assert (need >= 0).all()
    return need_options(win, need, sp)


def inner_member_options(s, P, last, R, sp):
    cand = [k for k in bits(R) if k > last and not (P >> k) & 1]
    need = _INV[s] - _cnt(bits(P), sp)
    assert (need >= 0).all()
    return need_options(cand, need, sp)


def inner_options(c, pdir, pinn, sp):
    """Inner-decision option codes at member slot c: 0 = direct member, 1 + s = start inner multiset s (sorted)."""
    x = int(sp[c])
    out = [0] if pdir[x] > 0 else []
    out += [1 + s for s in range(NIN) if pinn[s] > 0 and _INV[s, x] > 0]
    return out


def member_steps(mem, opts_fn):
    """Supervised pointer steps of a member list (sorted; mem[0] given): (P, last, options, choice index, n_need) for every
    step with >= 2 options; single options are forced. Raises _NotInChoiceSet if a member is not an option."""
    P, last = 1 << mem[0], mem[0]
    out = []
    left = len(mem) - 1
    for nxt in mem[1:]:
        opts = opts_fn(P, last)
        if nxt not in opts:
            raise _NotInChoiceSet(f'member {nxt} after {P}')
        if len(opts) >= 2:
            out.append((P, last, tuple(opts), opts.index(nxt), left))
        P |= 1 << nxt
        last = nxt
        left -= 1
    if opts_fn(P, last):
        raise _NotInChoiceSet(f'group {P} incomplete')
    return out


def top_member_steps(C, cls, j, K, elig_mask, sp, n_ind):
    mem = bits(C)
    assert mem[0] == j
    need = _TOPV[cls] - _cnt(mem, sp)
    if need.any():
        raise _NotInChoiceSet(f'class {cls} != members of {C}')
    return member_steps(mem, lambda P, last: top_member_options(cls, P, last, j, K, elig_mask, sp, n_ind))


def inner_member_steps(D, s, c, R, sp):
    mem = bits(D)
    assert mem[0] == c
    return member_steps(mem, lambda P, last: inner_member_options(s, P, last, R, sp))


# ------------------------------------------------------------------------------------------------ validity of a parse
class _NotInChoiceSet(Exception):
    pass


def validate_groups(groups, p, m, sp, n, elig_mask):
    """groups: list of (C, (D, ...)) from the parse. Returns (kept list of (C, ss, cls), {reason: count}); cmp61's checks in
    the same order, then the vocabulary, then sequential representability on the class-first path."""
    n_ind = n - 1
    why = {}

    def drop(r):
        why[r] = why.get(r, 0) + 1
    cand = []
    for C, ss in groups:
        mem = bits(C)
        if not (2 <= len(mem) <= C61.KMAX):
            drop('size'); continue
        if any(not (elig_mask >> k) & 1 for k in mem) or mem[-1] >= n_ind:
            drop('member_not_eligible'); continue
        if mem[-1] - mem[0] + 1 > C61.LWIN:
            drop('span'); continue
        if sig_of(mem, sp) not in C61.SIGS:
            drop('signature'); continue
        if C61.excess(p, m, C) > C61.DELTA:
            drop('excess'); continue
        bad = None
        for D in ss:
            if (D & ~C) or popc(D) < 2 or D == C:
                bad = 'inner_shape'; break
            if sig_of(bits(D), sp) not in C61.SUBSIGS:
                bad = 'inner_signature'; break
            if C61.excess(p, m, D) > C61.DELTA:
                bad = 'inner_excess'; break
        if bad is None and len({x for D in ss for x in bits(D)}) != sum(popc(D) for D in ss):
            bad = 'inner_overlap'
        if bad:
            drop(bad); continue
        cls = class_of(C, ss, sp)
        if cls < 0:
            drop('class_not_in_vocab'); continue
        cand.append((C, tuple(sorted(ss, key=lambda D: first(D))), cls))
    cand.sort(key=lambda t: first(t[0]))
    ok = []
    for z1 in cand:
        try:
            path_program(p, m, sp, n, elig_mask, False, ok + [z1])
            ok.append(z1)
        except _NotInChoiceSet:
            drop('choice_set')
    return ok, why


# ------------------------------------------------------------------------------------------------ the single path
class Program62(Program):
    """cmp59.Program + class-first structure records:
      decs   (gate, choice): main-gate class decisions, choice -1 = none, else the class index;
      idecs  (gate, options (codes), choice index, class): inner decisions with >= 2 options;
      steps  (gate, kind 0 top / 1 inner, class, inner multiset or -1, P bits, last slot, options (slots), choice index,
              members still to choose): pointer steps with >= 2 options."""

    def __init__(self):
        super().__init__()
        self.idecs = []
        self.steps = []
        self.gcls = {}

    def idec(self, g, opts, ch, cls):
        self.idecs.append((g, tuple(opts), int(ch), int(cls)))
        return ('i', len(self.idecs) - 1)

    def add_steps(self, g, kind, cls, tgt, steps):
        out = []
        for P, last, opts, ch, left in steps:
            self.steps.append((g, kind, int(cls), int(tgt), P, last, tuple(opts), int(ch), int(left)))
            out.append(('s', len(self.steps) - 1))
        return out


def path_program(p, m, sp, n, elig_mask, tail_row, z):
    """Program of z's path and the reference list summing to log p(x, z). z: list of (C, (D, ...), cls). Raises
    _NotInChoiceSet if a decision of z is not on its choice set."""
    n_ind = n - 1
    pr = Program62()
    pr.n_ind = n_ind
    refs = []
    owner_top = {}
    for C, ss, cls in z:
        for k in bits(C):
            owner_top[k] = (C, ss, cls)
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
            C, ss, cls = owner_top[j]
            refs += _inner_step(pr, C, ss, j, state, sp)
            K &= ~jb
            continue
        top = owner_top.get(j)
        if top is not None and first(top[0]) == j:
            C, ss, cls = top
            adm = class_admissible(j, K, elig_mask, sp, n_ind)
            if not adm[cls]:
                raise _NotInChoiceSet(f'class {cls} at {j}')
            steps = top_member_steps(C, cls, j, K, elig_mask, sp, n_ind)
            g = pr.gate((0, j, K, 0, 0), None)
            refs.append(pr.dec(g, cls))
            refs += pr.add_steps(g, 0, cls, -1, steps)
            sysb = ~K & _suffix(j, n_ind)
            refs.append(pr.term((K_OT, j, sysb, True, C, sysb & ~C, True, 0, C, 0)))
            state[C] = dict(R=C, subs={}, pdir=_DIRV[cls].copy(), pinn=_CINN[cls].copy(), cls=cls, ss=ss)
            refs += _inner_step(pr, C, ss, j, state, sp)
            K |= C & ~jb
            continue
        if class_admissible(j, K, elig_mask, sp, n_ind).any():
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
    assert K == 0 and not any(v['R'] for v in state.values()), (K, state)
    assert all(not v['pdir'].any() and not v['pinn'].any() for v in state.values())
    return pr, refs


def forced_rem(st):
    """The rest is the class's last inner group: no pending direct member and exactly one pending inner multiset."""
    return (not st['pdir'].any()) and int(st['pinn'].sum()) == 1


def _inner_step(pr, C, ss, c, state, sp):
    st = state[C]
    R, subs, cls = st['R'], st['subs'], st['cls']
    cb = 1 << c
    out = []
    own = [D for D, RD in subs.items() if RD & cb]
    if own:                                                  # member of an open inner group (unchanged from 61')
        D = own[0]
        RD = subs[D]
        if RD != cb:
            out.append(pr.term((K_MEM, c, RD, False, cb, RD & ~cb, False, 2, D, 0)))
            subs[D] = RD & ~cb
        else:
            del subs[D]
        return out
    if R == cb:                                              # closure: the last direct member (no density, no decision)
        x = int(sp[c])
        if st['pdir'][x] != 1 or st['pdir'].sum() != 1 or st['pinn'].any():
            raise _NotInChoiceSet(f'closure {c} in {C}')
        st['pdir'][x] = 0
        st['R'] = 0
        return out
    ns = len(subs)
    opts = inner_options(c, st['pdir'], st['pinn'], sp)
    assert opts, ('no inner option', c, C, st)
    new = [D for D in ss if first(D) == c]
    if new:
        D = new[0]
        s = _INNER_IDX.get(sig_of(bits(D), sp), -1)
        code = 1 + s if s >= 0 else -1
    else:
        code = 0
    if code not in opts:
        raise _NotInChoiceSet(f'inner decision {code} at {c} in {C}')
    if code > 0:
        if D == R:
            raise _NotInChoiceSet(f'remainder {R} at {c} in {C} not created at its split')
        steps = inner_member_steps(D, s, c, R, sp)
    else:
        steps = []
    g = None
    if len(opts) >= 2 or steps:
        g = pr.gate((1, c, C, R, ns), None)
        pr.gcls[g] = cls
    if len(opts) >= 2:
        out.append(pr.idec(g, opts, opts.index(code), cls))
    if code > 0:
        out += pr.add_steps(g, 1, cls, s, steps)
        st['pinn'][s] -= 1
        Rr = R & ~D
        rem = forced_rem(st)
        if rem != (Rr in ss) and Rr:
            raise _NotInChoiceSet(f'remainder rule at {c} in {C}')
        assert len(subs) + 1 + (1 if rem else (1 if Rr else 0)) <= C61.OCAP
        out.append(pr.term((K_SOT, c, R, False, D, Rr, False, 1, C, int(rem))))
        out.append(pr.term((K_MEM, c, D, False, cb, D & ~cb, False, 2, D, 0)))
        subs[D] = D & ~cb
    else:
        st['pdir'][int(sp[c])] -= 1
        Rr = R & ~cb
        rem = forced_rem(st)
        if rem != (Rr in ss):
            raise _NotInChoiceSet(f'remainder rule at {c} in {C}')
        out.append(pr.term((K_MEM, c, R, False, cb, Rr, False, 1, C, int(rem))))
    if rem:
        subs[Rr] = Rr
        st['pinn'][:] = 0
        st['R'] = 0
    else:
        st['R'] = Rr
    return out


def empty_gates(n, elig_mask, sp):
    """Main-context gates of the empty structure (K = 0 throughout): slots with a non-empty class set."""
    return [j for j in range(n - 1) if class_admissible(j, 0, elig_mask, sp, n - 1).any()]
