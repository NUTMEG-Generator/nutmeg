"""Composite-object vocabulary (SIG65 + VOC65), object-order plans, and K91 composite split geometry.

Loads ``SIG65.json``, ``VOC65.json``, and ``stock_open_catalog_v1.json`` via ``importlib.resources``
with zero process-global ``QMAX`` or ``MASK128`` mutations.
"""
from __future__ import annotations

import json
import math  # noqa: F401
from importlib import resources
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..brc import (
    boost_matrix,  # noqa: F401
    direction_from_mercator,  # noqa: F401
    frame,  # noqa: F401
    inverse_boost_matrix,  # noqa: F401
    mercator_from_direction,  # noqa: F401
    two_body,  # noqa: F401
    u_from_tlin,  # noqa: F401
)
from ..brc_peel import mass_of, rest_view  # noqa: F401
from ..charts import chart91 as H  # noqa: F401
from ..charts.geom91 import (
    above_fiber,  # noqa: F401
    group_xs_distances,  # noqa: F401
    kdot91,  # noqa: F401
    pair_kmm_matrix,  # noqa: F401
    rest_fiber,  # noqa: F401
    split_coordinates,  # noqa: F401
    sum_internal_kmm,  # noqa: F401
)
from ..charts.geom_base import LAM, S_GRID, TINY, emit, pair_excess, ref_dir, u_q_of  # noqa: F401
from ..nuclear.catalog import load_stock_open_catalog_mapping
from .composite_constants import (
    DELTA,
    K_MEM,
    K_MT,
    K_OT,
    K_SOT,
    MCAP,  # noqa: F401
    N_GF,  # noqa: F401
    N_PF,  # noqa: F401
    N_ROLE,  # noqa: F401
    N_X,  # noqa: F401
    NSP,
    NSUB,  # noqa: F401
    NT_ROW,  # noqa: F401
    OCAP,
    REST_FIXED,  # noqa: F401
    REST_FREE,  # noqa: F401
    REST_VARDEP,  # noqa: F401
)
from .masks import (  # noqa: F401
    poly_bits_to_mask,
    poly_popcount,
    poly_span_gaps,
    poly_sum_m,
    poly_sum_p,
)

SP_MAP: dict[int, int] = {
    22: 1, 111: 2, 211: 3, -211: 4, 321: 5, -321: 6,
    311: 7, -311: 7, 130: 7, 310: 7,
    2212: 8, -2212: 9, 2112: 10, -2112: 11,
    3122: 12, -3122: 13, 3222: 14, 3112: 15, 3212: 16,
    11: 19, -11: 20, 13: 21, -13: 22,
    12: 23, -12: 23, 14: 23, -14: 23, 16: 23, -16: 23,
    15: 24, -15: 24,
}
OTHER_BARYON, OTHER_MESON, OTHER_SPECIES = 17, 18, 24


def _load_vocab_bundle() -> dict[str, Any]:
    ref_pkg = resources.files("nutmeg.m2.reference")
    sig_raw = json.loads(ref_pkg.joinpath("SIG65.json").read_text(encoding="utf-8"))
    voc_raw = json.loads(ref_pkg.joinpath("VOC65.json").read_text(encoding="utf-8"))
    delta = float(sig_raw["delta"])
    lwin = int(sig_raw["lwin"])
    kmax = int(sig_raw["kmax"])
    sigs = {tuple(sorted(int(x) for x in s)) for s in sig_raw["sigs"]}
    subsigs = {tuple(sorted(int(x) for x in s)) for s in sig_raw["subsigs"]}
    classes = list(voc_raw["classes"])
    inners = [tuple(int(x) for x in s) for s in voc_raw["inners"]]
    ncls, nin = len(classes), len(inners)

    top_v = np.zeros((ncls, NSP), np.int64)
    dir_v = np.zeros((ncls, NSP), np.int64)
    inv_v = np.zeros((nin, NSP), np.int64)
    cinn_v = np.zeros((ncls, nin), np.int64)
    inner_idx = {s: i for i, s in enumerate(inners)}
    key_map: dict[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]], int] = {}

    for i, s in enumerate(inners):
        for c in s:
            inv_v[i, c] += 1
    for k, c in enumerate(classes):
        for x in c["top"]:
            top_v[k, int(x)] += 1
        for x in c["direct"]:
            dir_v[k, int(x)] += 1
        for i in c["inner_idx"]:
            cinn_v[k, int(i)] += 1
        key = (tuple(int(x) for x in c["top"]), tuple(sorted(tuple(int(y) for y in s) for s in c["inner"])))
        key_map[key] = k

    sig_v = np.zeros((len(sigs), NSP), np.int64)
    for i, s in enumerate(sorted(sigs)):
        for c in s:
            sig_v[i, c] += 1

    return dict(
        DELTA=delta, LWIN=lwin, KMAX=kmax, SIGS=sigs, SUBSIGS=subsigs,
        CLASSES=classes, INNERS=inners, NCLS=ncls, NIN=nin,
        TOPV=top_v, DIRV=dir_v, INV=inv_v, CINN=cinn_v, SIGV=sig_v,
        INNER_IDX=inner_idx, KEY_MAP=key_map,
    )


_VOCAB = _load_vocab_bundle()
if _VOCAB["DELTA"] != DELTA:
    raise ValueError(f"SIG65.json delta mismatch: {_VOCAB['DELTA']!r} != {DELTA!r}")
LWIN: int = _VOCAB["LWIN"]
KMAX: int = _VOCAB["KMAX"]
SIGS: set[tuple[int, ...]] = _VOCAB["SIGS"]
SUBSIGS: set[tuple[int, ...]] = _VOCAB["SUBSIGS"]
CLASSES: list[dict[str, Any]] = _VOCAB["CLASSES"]
INNERS: list[tuple[int, ...]] = _VOCAB["INNERS"]
NCLS: int = _VOCAB["NCLS"]
NIN: int = _VOCAB["NIN"]

_SPC_CACHE: dict[str, Tensor] = {}
_VOCAB_TENSOR_CACHE: dict[tuple[str, str], Tensor] = {}
_PLAN_CACHE: dict[int, tuple[list[int], list[int]]] = {}


def species_code(pdg) -> np.ndarray:
    pdg_arr = np.asarray(pdg, np.int64)
    out = np.full(pdg_arr.shape, OTHER_SPECIES, np.int64)
    a = np.abs(pdg_arr)
    out[(a >= 1000) & (a < 10000)] = OTHER_BARYON
    out[(a >= 100) & (a < 1000)] = OTHER_MESON
    for c, v in SP_MAP.items():
        out[pdg_arr == c] = v
    return out


def spc_table(device: torch.device | str = "cpu") -> Tensor:
    """Stock 277-entry catalog class index -> species code tensor on ``device``."""
    dev = torch.device(device)
    k = str(dev)
    t = _SPC_CACHE.get(k)
    if t is None:
        if "cpu" not in _SPC_CACHE:
            pdg = load_stock_open_catalog_mapping()["pdg"].long().numpy()
            _SPC_CACHE["cpu"] = torch.tensor(species_code(pdg), dtype=torch.int64)
        t = _SPC_CACHE["cpu"].to(dev)
        _SPC_CACHE[k] = t
    return t


def vocab_tensor(name: str, device: torch.device | str = "cpu") -> Tensor:
    """Return cached vocabulary count matrix ``name in {'top', 'dir', 'inv', 'cinn', 'sig'}`` on ``device``."""
    dev = torch.device(device)
    k = (name, str(dev))
    t = _VOCAB_TENSOR_CACHE.get(k)
    if t is None:
        arr = {
            "top": _VOCAB["TOPV"],
            "dir": _VOCAB["DIRV"],
            "inv": _VOCAB["INV"],
            "cinn": _VOCAB["CINN"],
            "sig": _VOCAB["SIGV"],
        }[name]
        t = torch.tensor(arr, dtype=torch.int64, device=dev)
        _VOCAB_TENSOR_CACHE[k] = t
    return t


# ---------------------------------------------------------------------------
# Arbitrary-width Python int bitmask helpers & class-first program builder
# ---------------------------------------------------------------------------
def bits_of(mask: int) -> list[int]:
    out, i = [], 0
    m = int(mask)
    while m:
        if m & 1:
            out.append(i)
        m >>= 1
        i += 1
    return out


def popc_int(mask: int) -> int:
    return int(mask).bit_count()


def first_bit(mask: int) -> int:
    m = int(mask)
    return (m & -m).bit_length() - 1


def suffix_bits(j: int, n_ind: int) -> int:
    return ((1 << n_ind) - 1) & ~((1 << j) - 1) if j < n_ind else 0


def elig_bits(n: np.ndarray, ls: np.ndarray, lok: np.ndarray) -> np.ndarray:
    out = np.zeros(len(n), dtype=object)
    for b in range(len(n)):
        nb = max(int(n[b]) - 1, 0)
        e = (1 << nb) - 1
        if lok[b] and int(ls[b]) < nb:
            e &= ~(1 << int(ls[b]))
        out[b] = e
    return out


def minv_np(q: np.ndarray) -> np.ndarray:
    m2 = q[..., 0] ** 2 - (q[..., 1:] ** 2).sum(-1)
    return np.sign(m2) * np.sqrt(np.abs(m2))


def sig_of(slots, sp) -> tuple[int, ...]:
    return tuple(sorted(int(sp[k]) for k in slots))


def excess_np(p: np.ndarray, m: np.ndarray, X: int) -> float:
    b = bits_of(X)
    return float(minv_np(p[b].sum(0))) - float(sum(m[k] for k in b))


def class_of(C: int, ss: tuple[int, ...], sp) -> int:
    key = (sig_of(bits_of(C), sp), tuple(sorted(sig_of(bits_of(D), sp) for D in ss)))
    return _VOCAB["KEY_MAP"].get(key, -1)


def inner_index_of(X: int, sp) -> int:
    return int(_VOCAB["INNER_IDX"][sig_of(bits_of(X), sp)])


def _cnt_sp(slots, sp) -> np.ndarray:
    c = np.zeros(NSP, np.int64)
    for k in slots:
        c[int(sp[k])] += 1
    return c


def _window_slots(j: int, K: int, elig_mask: int, n_ind: int) -> list[int]:
    return [k for k in range(j + 1, min(j + LWIN, n_ind)) if ((elig_mask >> k) & 1) and not ((K >> k) & 1)]


def class_admissible(j: int, K: int, elig_mask: int, sp, n_ind: int) -> np.ndarray:
    if not ((elig_mask >> j) & 1) or not NCLS:
        return np.zeros(NCLS, bool)
    win = _window_slots(j, K, elig_mask, n_ind)
    if not win:
        return np.zeros(NCLS, bool)
    cnt = _cnt_sp(win, sp)
    cnt[int(sp[j])] += 1
    top_v = _VOCAB["TOPV"]
    return (top_v[:, int(sp[j])] >= 1) & (cnt[None] >= top_v).all(1)


def _need_options(slots: list[int], need: np.ndarray, sp) -> list[int]:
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


class _NotInChoiceSet(Exception):
    pass


def _member_steps(mem: list[int], opts_fn):
    P, last = 1 << mem[0], mem[0]
    out = []
    left = len(mem) - 1
    for nxt in mem[1:]:
        opts = opts_fn(P, last)
        if nxt not in opts:
            raise _NotInChoiceSet(f"member {nxt} after {P}")
        if len(opts) >= 2:
            out.append((P, last, tuple(opts), opts.index(nxt), left))
        P |= 1 << nxt
        last = nxt
        left -= 1
    if opts_fn(P, last):
        raise _NotInChoiceSet(f"group {P} incomplete")
    return out


class Program62:
    """Per-event class-first composite path program."""

    __slots__ = ("n_ind", "terms", "term_ix", "gates", "gate_ix", "decs", "dec_ix", "idecs", "steps", "gcls", "z62")

    def __init__(self):
        self.n_ind = 0
        self.terms, self.term_ix = [], {}
        self.gates, self.gate_ix = [], {}
        self.decs, self.dec_ix = [], {}
        self.idecs, self.steps = [], []
        self.gcls, self.z62 = {}, {}

    def term(self, spec):
        k = self.term_ix.get(spec)
        if k is None:
            k = len(self.terms)
            self.terms.append(spec)
            self.term_ix[spec] = k
        return ("t", k)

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
        return ("d", k)

    def idec(self, g, opts, ch, cls):
        self.idecs.append((g, tuple(opts), int(ch), int(cls)))
        return ("i", len(self.idecs) - 1)

    def add_steps(self, g, kind, cls, tgt, steps):
        out = []
        for P, last, opts, ch, left in steps:
            self.steps.append((g, kind, int(cls), int(tgt), P, last, tuple(opts), int(ch), int(left)))
            out.append(("s", len(self.steps) - 1))
        return out


def _inner_step(pr: Program62, C: int, ss: tuple[int, ...], c: int, state: dict, sp) -> list:
    st = state[C]
    R, subs, cls = st["R"], st["subs"], st["cls"]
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
    if R == cb:
        x = int(sp[c])
        if st["pdir"][x] != 1 or st["pdir"].sum() != 1 or st["pinn"].any():
            raise _NotInChoiceSet(f"closure {c} in {C}")
        st["pdir"][x] = 0
        st["R"] = 0
        return out
    ns = len(subs)
    x_sp = int(sp[c])
    inv_v = _VOCAB["INV"]
    opts = ([0] if st["pdir"][x_sp] > 0 else []) + [
        1 + s for s in range(NIN) if st["pinn"][s] > 0 and inv_v[s, x_sp] > 0
    ]
    assert opts, ("no inner option", c, C, st)
    new = [D for D in ss if first_bit(D) == c]
    if new:
        D = new[0]
        s = _VOCAB["INNER_IDX"].get(sig_of(bits_of(D), sp), -1)
        code = 1 + s if s >= 0 else -1
    else:
        D = 0
        s = -1
        code = 0
    if code not in opts:
        raise _NotInChoiceSet(f"inner decision {code} at {c} in {C}")
    if code > 0:
        if D == R:
            raise _NotInChoiceSet(f"remainder {R} at {c} in {C} not created at its split")
        mem = bits_of(D)
        assert mem[0] == c
        steps = _member_steps(
            mem,
            lambda P, last: _need_options(
                [k for k in bits_of(R) if k > last and not ((P >> k) & 1)],
                inv_v[s] - _cnt_sp(bits_of(P), sp),
                sp,
            ),
        )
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
        st["pinn"][s] -= 1
        Rr = R & ~D
        rem = (not st["pdir"].any()) and int(st["pinn"].sum()) == 1
        if rem != (Rr in ss) and Rr:
            raise _NotInChoiceSet(f"remainder rule at {c} in {C}")
        assert len(subs) + 1 + (1 if rem else (1 if Rr else 0)) <= OCAP
        out.append(pr.term((K_SOT, c, R, False, D, Rr, False, 1, C, int(rem))))
        out.append(pr.term((K_MEM, c, D, False, cb, D & ~cb, False, 2, D, 0)))
        subs[D] = D & ~cb
    else:
        st["pdir"][int(sp[c])] -= 1
        Rr = R & ~cb
        rem = (not st["pdir"].any()) and int(st["pinn"].sum()) == 1
        if rem != (Rr in ss):
            raise _NotInChoiceSet(f"remainder rule at {c} in {C}")
        out.append(pr.term((K_MEM, c, R, False, cb, Rr, False, 1, C, int(rem))))
    if rem:
        subs[Rr] = Rr
        st["pinn"][:] = 0
        st["R"] = 0
    else:
        st["R"] = Rr
    return out


def path_program(p: np.ndarray, m: np.ndarray, sp, n: int, elig_mask: int, tail_row: bool, z: list) -> tuple[Program62, list]:
    n_ind = n - 1
    pr = Program62()
    pr.n_ind = n_ind
    refs = []
    owner_top = {}
    for C, ss, cls in z:
        for k in bits_of(C):
            owner_top[k] = (C, ss, cls)
    K = 0
    state: dict[int, dict] = {}
    joint = False
    a_tail = n_ind - 2 if tail_row else -1
    top_v, dir_v, cinn_v = _VOCAB["TOPV"], _VOCAB["DIRV"], _VOCAB["CINN"]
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
        if top is not None and first_bit(top[0]) == j:
            C, ss, cls = top
            adm = class_admissible(j, K, elig_mask, sp, n_ind)
            if not adm[cls]:
                raise _NotInChoiceSet(f"class {cls} at {j}")
            mem = bits_of(C)
            assert mem[0] == j
            if (top_v[cls] - _cnt_sp(mem, sp)).any():
                raise _NotInChoiceSet(f"class {cls} != members of {C}")
            steps = _member_steps(
                mem,
                lambda P, last, _c=cls, _j=j, _K=K: _need_options(
                    [k for k in _window_slots(_j, _K, elig_mask, n_ind) if k > last],
                    top_v[_c] - _cnt_sp(bits_of(P), sp),
                    sp,
                ),
            )
            g = pr.gate((0, j, K, 0, 0), None)
            refs.append(pr.dec(g, cls))
            refs += pr.add_steps(g, 0, cls, -1, steps)
            sysb = ~K & suffix_bits(j, n_ind)
            refs.append(pr.term((K_OT, j, sysb, True, C, sysb & ~C, True, 0, C, 0)))
            state[C] = dict(R=C, subs={}, pdir=dir_v[cls].copy(), pinn=cinn_v[cls].copy(), cls=cls, ss=ss)
            refs += _inner_step(pr, C, ss, j, state, sp)
            K |= C & ~jb
            continue
        if class_admissible(j, K, elig_mask, sp, n_ind).any():
            g = pr.gate((0, j, K, 0, 0), None)
            refs.append(pr.dec(g, -1))
        if K == 0:
            if j == a_tail:
                refs.append(("lp", j))
                joint = True
            elif tail_row and j == n_ind - 1:
                refs.append(("lpt", j))
            else:
                refs.append(("lp", j))
        else:
            refs.append(pr.term((K_MT, j, ~K & suffix_bits(j, n_ind), True, jb, ~K & suffix_bits(j + 1, n_ind), True, 0, 0, 0)))
    assert K == 0 and not any(v["R"] for v in state.values())
    assert all(not v["pdir"].any() and not v["pinn"].any() for v in state.values())
    return pr, refs


def validate_groups(groups: list, p: np.ndarray, m: np.ndarray, sp, n: int, elig_mask: int) -> tuple[list, dict[str, int]]:
    n_ind = n - 1
    why: dict[str, int] = {}

    def drop(r: str) -> None:
        why[r] = why.get(r, 0) + 1

    cand = []
    for C, ss in groups:
        mem = bits_of(C)
        if not (2 <= len(mem) <= KMAX):
            drop("size")
            continue
        if any(not ((elig_mask >> k) & 1) for k in mem) or mem[-1] >= n_ind:
            drop("member_not_eligible")
            continue
        if mem[-1] - mem[0] + 1 > LWIN:
            drop("span")
            continue
        if sig_of(mem, sp) not in SIGS:
            drop("signature")
            continue
        if excess_np(p, m, C) > DELTA:
            drop("excess")
            continue
        bad = None
        for D in ss:
            if (D & ~C) or popc_int(D) < 2 or D == C:
                bad = "inner_shape"
                break
            if sig_of(bits_of(D), sp) not in SUBSIGS:
                bad = "inner_signature"
                break
            if excess_np(p, m, D) > DELTA:
                bad = "inner_excess"
                break
        if bad is None and len({x for D in ss for x in bits_of(D)}) != sum(popc_int(D) for D in ss):
            bad = "inner_overlap"
        if bad:
            drop(bad)
            continue
        cls = class_of(C, ss, sp)
        if cls < 0:
            drop("class_not_in_vocab")
            continue
        cand.append((C, tuple(sorted(ss, key=first_bit)), cls))
    cand.sort(key=lambda t: first_bit(t[0]))
    ok = []
    for z1 in cand:
        try:
            path_program(p, m, sp, n, elig_mask, False, ok + [z1])
            ok.append(z1)
        except _NotInChoiceSet:
            drop("choice_set")
    return ok, why


def class_plan(cls: int) -> tuple[list[int], list[int]]:
    """Canonical slot layout of VOC65 class ``cls``: ``(species_seq, inner_start_idx)``."""
    hit = _PLAN_CACHE.get(cls)
    if hit is not None:
        return hit
    c = CLASSES[cls]
    inn = sorted(int(i) for i in c["inner_idx"])
    seq: list[int] = []
    start: list[int] = []
    for i in inn:
        ms = sorted(int(x) for x in INNERS[i])
        start += [i] + [-1] * (len(ms) - 1)
        seq += ms
    d = sorted(int(x) for x in c["direct"])
    seq += d
    start += [-1] * len(d)
    _PLAN_CACHE[cls] = (seq, start)
    return seq, start


def check_group(C: int, ss: tuple[int, ...], p: np.ndarray, m: np.ndarray, sp, n: int, elig_mask: int) -> tuple[int, str | None]:
    mem = bits_of(C)
    n_ind = n - 1
    if not (2 <= len(mem) <= KMAX):
        return -1, "size"
    if any(not ((elig_mask >> k) & 1) for k in mem) or mem[-1] >= n_ind:
        return -1, "member_not_eligible"
    if sig_of(mem, sp) not in SIGS:
        return -1, "signature"
    if excess_np(p, m, C) > DELTA:
        return -1, "excess"
    for D in ss:
        if (D & ~C) or popc_int(D) < 2 or D == C:
            return -1, "inner_shape"
        if sig_of(bits_of(D), sp) not in SUBSIGS:
            return -1, "inner_signature"
        if excess_np(p, m, D) > DELTA:
            return -1, "inner_excess"
    if len({x for D in ss for x in bits_of(D)}) != sum(popc_int(D) for D in ss):
        return -1, "inner_overlap"
    cls = class_of(C, ss, sp)
    if cls < 0:
        return -1, "class_not_in_vocab"
    return cls, None


def _pabs(p: np.ndarray, slots) -> float:
    return float(np.linalg.norm(p[list(slots), 1:].sum(0)))


def group_slot_order(C: int, ss: tuple[int, ...], cls: int, p: np.ndarray, sp) -> tuple[list[int], list[list[int]]]:
    inner = []
    for D in ss:
        key = _VOCAB["INNER_IDX"][sig_of(bits_of(D), sp)]
        mem = sorted(bits_of(D), key=lambda k: (int(sp[k]), -float(np.linalg.norm(p[k, 1:])), k))
        inner.append((key, -_pabs(p, bits_of(D)), min(bits_of(D)), mem))
    inner.sort(key=lambda t: (t[0], t[1], t[2]))
    used = {k for D in ss for k in bits_of(D)}
    direct = sorted(
        (k for k in bits_of(C) if k not in used),
        key=lambda k: (int(sp[k]), -float(np.linalg.norm(p[k, 1:])), k),
    )
    order = [k for t in inner for k in t[3]] + direct
    return order, [t[3] for t in inner]


def row_objects(p: np.ndarray, m: np.ndarray, sp, n: int, elig_mask: int, groups: list) -> dict[str, Any]:
    n_ind = n - 1
    why: dict[str, int] = {}
    kept = []
    taken = 0
    for C, ss in groups:
        cls, r = check_group(C, ss, p, m, sp, n, elig_mask)
        if r is None and (C & taken):
            r = "overlap"
        if r is not None:
            why[r] = why.get(r, 0) + 1
            continue
        taken |= C
        kept.append((C, tuple(ss), cls))
    objs = []
    for C, ss, cls in kept:
        order, inner = group_slot_order(C, ss, cls, p, sp)
        objs.append(
            dict(
                kind="group",
                cls=cls,
                slots=order,
                inner=inner,
                pabs=_pabs(p, bits_of(C)),
                first=min(bits_of(C)),
                lead=float(np.linalg.norm(p[min(bits_of(C)), 1:])),
            )
        )
    for k in range(n_ind):
        if not ((taken >> k) & 1):
            objs.append(
                dict(kind="free", sp=int(sp[k]), slots=[k], pabs=float(np.linalg.norm(p[k, 1:])), first=k, lead=None)
            )
    objs.sort(key=lambda o: (-o["pabs"], o["first"]))
    perm = [k for o in objs for k in o["slots"]] + [n_ind]
    inv = {k: i for i, k in enumerate(perm)}
    kept_new = []
    for o in objs:
        if o["kind"] != "group":
            continue
        Cn = sum(1 << inv[k] for k in o["slots"])
        ssn = tuple(sorted((sum(1 << inv[k] for k in D) for D in o["inner"]), key=first_bit))
        kept_new.append((Cn, ssn, o["cls"]))
        o["new_first"] = inv[o["slots"][0]]
    return dict(perm=perm, objects=objs, kept=kept_new, why=why, n_groups=len(groups))

from .composite_geom import (  # noqa: E402
    bit_counts,  # noqa: F401
    emit_object,  # noqa: F401
    group_mass,  # noqa: F401
    remx_fields,  # noqa: F401
    role_feats,  # noqa: F401
    split_geometry91,  # noqa: F401
    term_fields91,  # noqa: F401
    window,  # noqa: F401
    xfeats,  # noqa: F401
)
