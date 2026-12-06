"""Test 63 (object order, DESIGN63): truth OBJECT SEQUENCES from the frozen S0C parse (numpy / Python, no model).

Objects of a row (independent slots 0 .. n-2; the dependent remnant n-1 is never an object and stays last):
  * group objects: parsed top-level groups whose nested class is in VOC62 (cmp62.class_of on the top species multiset and its
    inner multisets) and that pass the order-free parse checks of cmp61 / cmp62 (2 .. KMAX members, every member eligible,
    i.e. not the lepton and not the remnant, top signature in the family, committed excess <= DELTA, inner groups well
    formed: shape, signature, excess, no overlap). The order-dependent Test 61/62 checks (slot span <= LWIN, choice-set
    representability on the ranked path) are NOT applied: they belong to the ranked order this test removes.
  * free objects: every other independent slot, including the members of groups that fail a check or whose class is not in
    the vocabulary (whole group left free; its inner groups are not promoted).
Object order: descending CM |p| of the object's total 3-momentum (a free particle: its own |p|; a group: |sum of member
momenta|); ties broken by the object's first (lowest original) slot, i.e. stable in the ranked order.
Inside a group (canonical, no decision): its sub-objects are the class's inner groups first, in the class's inner order
(cmp62: inner multisets sorted), then its direct members by species code; sub-objects with the same key (identical inner
multisets / identical direct species) are ordered by descending CM |p| (inner group: its total momentum). Members of an
inner group: by species code, identical species by descending CM |p|. So the species sequence of a group's slots is a
function of its class alone (the sampler knows every member's species when it emits it; no ordering decision exists). The flattened slot order is: for each object in object order, its slots (a group's slots
contiguous, inner groups contiguous inside it); then the remnant.
Returns per row a permutation perm (new slot -> original slot) and the kept groups in NEW slot bits (C, (D, ...), cls), so the
Test 62 term machinery (cmp62.path_program on the reordered row) gives every group's opening / inner / member terms with
K = 0 outside groups."""
from __future__ import annotations

import numpy as np

import cmp61 as C61
import cmp62 as CM
from cmp59 import bits, popc


def minv(q):
    m2 = q[..., 0] ** 2 - (q[..., 1:] ** 2).sum(-1)
    return np.sign(m2) * np.sqrt(np.abs(m2))


def check_group(C, ss, p, m, sp, n, elig_mask):
    """Order-free checks (cmp62.validate_groups minus span / choice set). Returns (class index or -1, reason or None)."""
    mem = bits(C)
    n_ind = n - 1
    if not (2 <= len(mem) <= C61.KMAX):
        return -1, 'size'
    if any(not (elig_mask >> k) & 1 for k in mem) or mem[-1] >= n_ind:
        return -1, 'member_not_eligible'
    if CM.sig_of(mem, sp) not in C61.SIGS:
        return -1, 'signature'
    if C61.excess(p, m, C) > C61.DELTA:
        return -1, 'excess'
    for D in ss:
        if (D & ~C) or popc(D) < 2 or D == C:
            return -1, 'inner_shape'
        if CM.sig_of(bits(D), sp) not in C61.SUBSIGS:
            return -1, 'inner_signature'
        if C61.excess(p, m, D) > C61.DELTA:
            return -1, 'inner_excess'
    if len({x for D in ss for x in bits(D)}) != sum(popc(D) for D in ss):
        return -1, 'inner_overlap'
    cls = CM.class_of(C, ss, sp)
    if cls < 0:
        return -1, 'class_not_in_vocab'
    return cls, None


def _pabs(p, slots):
    return float(np.linalg.norm(p[list(slots), 1:].sum(0)))


def group_slot_order(C, ss, cls, p, sp):
    """Canonical internal slot order of a kept group (original slots): inner groups first (class inner order, identical
    multisets by descending |p|; members by species code, then descending |p|), then direct members (species code,
    identical species by descending |p|)."""
    inner = []
    for D in ss:
        key = CM._INNER_IDX[CM.sig_of(bits(D), sp)]
        mem = sorted(bits(D), key=lambda k: (int(sp[k]), -float(np.linalg.norm(p[k, 1:])), k))
        inner.append((key, -_pabs(p, bits(D)), min(bits(D)), mem))
    inner.sort(key=lambda t: (t[0], t[1], t[2]))
    used = {k for D in ss for k in bits(D)}
    direct = [k for k in bits(C) if k not in used]
    direct.sort(key=lambda k: (int(sp[k]), -float(np.linalg.norm(p[k, 1:])), k))
    order = [k for t in inner for k in t[3]] + direct
    return order, [t[3] for t in inner]


def row_objects(p, m, sp, n, elig_mask, groups):
    """groups: list of (C, (D, ...)) in ORIGINAL slot bits (the sidecar). Returns dict(perm, objects, kept, why, ...)."""
    n_ind = n - 1
    why = {}
    kept = []
    taken = 0
    for C, ss in groups:
        cls, r = check_group(C, ss, p, m, sp, n, elig_mask)
        if r is None and (C & taken):
            r = 'overlap'
        if r is not None:
            why[r] = why.get(r, 0) + 1
            continue
        taken |= C
        kept.append((C, tuple(ss), cls))
    objs = []
    for C, ss, cls in kept:
        order, inner = group_slot_order(C, ss, cls, p, sp)
        objs.append(dict(kind='group', cls=cls, slots=order, inner=inner, pabs=_pabs(p, bits(C)), first=min(bits(C)),
                         lead=float(np.linalg.norm(p[min(bits(C)), 1:]))))
    for k in range(n_ind):
        if not (taken >> k) & 1:
            objs.append(dict(kind='free', sp=int(sp[k]), slots=[k], pabs=float(np.linalg.norm(p[k, 1:])), first=k, lead=None))
    objs.sort(key=lambda o: (-o['pabs'], o['first']))
    perm = [k for o in objs for k in o['slots']] + [n_ind]
    inv = {k: i for i, k in enumerate(perm)}
    kept_new = []
    for o in objs:
        if o['kind'] != 'group':
            continue
        Cn = sum(1 << inv[k] for k in o['slots'])
        ssn = tuple(sorted((sum(1 << inv[k] for k in D) for D in o['inner']), key=lambda D: min(bits(D))))
        kept_new.append((Cn, ssn, o['cls']))
        o['new_first'] = inv[o['slots'][0]]
    return dict(perm=perm, objects=objs, kept=kept_new, why=why, n_groups=len(groups))


def rank_change(objs):
    """Group objects whose rank among objects differs between total-momentum keying (used) and keying by their leading
    (highest-|p|) member, i.e. the rank the group's first member gives it. Returns (n_groups, n_changed)."""
    alt = sorted(objs, key=lambda o: (-(o['lead'] if o['kind'] == 'group' else o['pabs']), o['first']))
    r_used = {id(o): i for i, o in enumerate(objs)}
    r_alt = {id(o): i for i, o in enumerate(alt)}
    g = [o for o in objs if o['kind'] == 'group']
    return len(g), sum(int(r_used[id(o)] != r_alt[id(o)]) for o in g)
