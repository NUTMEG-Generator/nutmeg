"""Probabilistic S0P parse sampler and CSR sidecar table (width-polymorphic 64-bit / 128-bit).

Automatically handles 64-bit single-word ``int64 [B, K]`` masks (``slot_cap`` 33 and 64) and
two-word 128-bit ``int64 [B, K, 2]`` masks (``slot_cap == 120``) based on tensor/sidecar shape,
with zero process-global ``MASK128`` state.
"""
from __future__ import annotations

import os
import zlib
from typing import Any

import numpy as np
import torch

from .composite_vocab import NSUB, NT_ROW
from .masks import (
    _C128_NONE_FS,
    _np_first_slot64,
    _np_popcount64,
    mask128_first_slot_np,
    mask128_sidecar_words_np,
    mask128_to_int_np,
    mask128_words_np,
)

EXACT_MAX: int = 48
NODE_CAP: int = 200000
VAL_CODE: int = 1 << 62
CAND_MAX_K: int = int(os.environ.get("SC_C65_K", "320"))

_GOLD = np.uint64(0x9E3779B97F4A7C15)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_M64 = (1 << 64) - 1


def _to_np(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _mix_p65(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * _C1
        z = (z ^ (z >> np.uint64(27))) * _C2
        return z ^ (z >> np.uint64(31))


def row_seed(base_seed, row_id, step) -> np.ndarray:
    """Splitmix64 deterministic per-row parse seed (matches ``parse65.row_seed`` bit-for-bit)."""
    with np.errstate(over="ignore"):
        b = np.asarray(base_seed).astype(np.uint64)
        r = np.asarray(row_id).astype(np.int64).astype(np.uint64)
        s = np.asarray(step).astype(np.int64).astype(np.uint64)
        z = _mix_p65(b + _GOLD)
        z = _mix_p65(z ^ (r + _GOLD * np.uint64(2)))
        z = _mix_p65(z ^ (s + _GOLD * np.uint64(3)))
    return z.astype(np.int64)


def uniforms(seeds, K: int) -> np.ndarray:
    """Counter-hash ``[B, K]`` float64 uniforms in ``[0, 1)`` from ``row_seed`` outputs."""
    sd = _to_np(seeds).astype(np.int64).astype(np.uint64)[:, None]
    j = np.arange(K, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        z = sd ^ (_GOLD * (j + np.uint64(1)))
        z = _mix_p65(z + _GOLD)
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def rid_base(src: str | os.PathLike[str]) -> int:
    stem = os.path.splitext(os.path.basename(os.fspath(src)))[0]
    return (zlib.crc32(stem.encode("utf-8")) & 0xFFFFFF) << 32


def _pack_py(mask: list[int], w: list[float]) -> list[int]:
    """Exact greedy + DFS branch-and-bound overlap resolution (works on arbitrary-width Python ints)."""
    n = len(w)
    order = list(range(n))
    for i in range(1, n):
        j = i
        while j > 0 and w[order[j - 1]] < w[order[j]]:
            order[j - 1], order[j] = order[j], order[j - 1]
            j -= 1
    used = 0
    gw = 0.0
    sel = [0] * n
    for i in order:
        if (mask[i] & used) == 0:
            sel[i] = 1
            used |= mask[i]
            gw += w[i]
    if n <= 1 or n > EXACT_MAX:
        return sel
    if not any(mask[i] & mask[j] for i in range(n) for j in range(i + 1, n)):
        return sel
    suf = [0.0] * (n + 1)
    for ii in range(n - 1, -1, -1):
        suf[ii] = suf[ii + 1] + w[order[ii]]
    best = gw
    best_sel = list(sel)
    cur = [0] * (n + 1)
    st_choice = [0] * (n + 1)
    st_used = [0] * (n + 1)
    st_w = [0.0] * (n + 1)
    depth = 0
    nodes = 0
    while depth >= 0:
        nodes += 1
        if nodes > NODE_CAP:
            break
        if depth == n:
            if st_w[depth] > best + 1e-12:
                best = st_w[depth]
                for ii in range(n):
                    best_sel[order[ii]] = cur[ii]
            depth -= 1
            continue
        if st_w[depth] + suf[depth] <= best + 1e-12:
            depth -= 1
            continue
        ch = st_choice[depth]
        i = order[depth]
        if ch == 0:
            st_choice[depth] = 1
            if (mask[i] & st_used[depth]) == 0:
                cur[depth] = 1
                st_used[depth + 1] = st_used[depth] | mask[i]
                st_w[depth + 1] = st_w[depth] + w[i]
                st_choice[depth + 1] = 0
                depth += 1
            continue
        if ch == 1:
            st_choice[depth] = 2
            cur[depth] = 0
            st_used[depth + 1] = st_used[depth]
            st_w[depth + 1] = st_w[depth]
            st_choice[depth + 1] = 0
            depth += 1
            continue
        depth -= 1
    return best_sel if best > gw + 1e-9 else sel


def _resolve_64(mask: np.ndarray, eff: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, int]:
    B, K = mask.shape
    sel = np.zeros((B, K), bool)
    if K == 0 or B == 0:
        return sel, 0
    neg = np.where(eff, -w, np.inf)
    order = np.argsort(neg, axis=1, kind="stable")
    used = np.zeros(B, np.uint64)
    rows = np.arange(B)
    for t in range(K):
        i = order[:, t]
        m = mask[rows, i]
        e = eff[rows, i]
        take = e & ((m & used) == 0)
        sel[rows[take], i[take]] = True
        used = np.where(take, used | m, used)
    pc = np.where(eff, _np_popcount64(mask), 0).sum(1)
    orm = np.bitwise_or.reduce(np.where(eff, mask, np.uint64(0)), axis=1)
    conf = np.nonzero((pc > _np_popcount64(orm)) & (eff.sum(1) <= EXACT_MAX))[0]
    for b in conf.tolist():
        idx = np.nonzero(eff[b])[0]
        s = _pack_py([int(x) for x in mask[b, idx]], [float(x) for x in w[b, idx]])
        sel[b, :] = False
        sel[b, idx[np.asarray(s, bool)]] = True
    return sel, len(conf)


def _resolve_128(mask2: np.ndarray, eff: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, int]:
    B, K = mask2.shape[:2]
    sel = np.zeros((B, K), bool)
    if K == 0 or B == 0:
        return sel, 0
    lo, hi = mask2[..., 0], mask2[..., 1]
    neg = np.where(eff, -w, np.inf)
    order = np.argsort(neg, axis=1, kind="stable")
    used_lo = np.zeros(B, np.uint64)
    used_hi = np.zeros(B, np.uint64)
    rows = np.arange(B)
    for t in range(K):
        i = order[:, t]
        ml, mh = lo[rows, i], hi[rows, i]
        e = eff[rows, i]
        take = e & ((ml & used_lo) == 0) & ((mh & used_hi) == 0)
        sel[rows[take], i[take]] = True
        used_lo = np.where(take, used_lo | ml, used_lo)
        used_hi = np.where(take, used_hi | mh, used_hi)
    pc = np.where(eff, _np_popcount64(lo) + _np_popcount64(hi), 0).sum(1)
    orl = np.bitwise_or.reduce(np.where(eff, lo, np.uint64(0)), axis=1)
    orh = np.bitwise_or.reduce(np.where(eff, hi, np.uint64(0)), axis=1)
    conf = np.nonzero((pc > _np_popcount64(orl) + _np_popcount64(orh)) & (eff.sum(1) <= EXACT_MAX))[0]
    for b in conf.tolist():
        idx = np.nonzero(eff[b])[0]
        s_sel = _pack_py([mask128_to_int_np(mask2[b, x]) for x in idx], [float(x) for x in w[b, idx]])
        sel[b, :] = False
        sel[b, idx[np.asarray(s_sel, bool)]] = True
    return sel, len(conf)


def _row_dist(mask_ints: list[int], pi: list[float], s: list[float], level: list[int], inner: list[list[int]], nexact: int = 14):
    n = len(mask_ints)
    rnd = [i for i in range(n) if 0.0 < pi[i] < 1.0]
    if len(rnd) > nexact:
        return None
    dist: dict[tuple[int, ...], float] = {}
    for t in range(1 << len(rnd)):
        inc = [pi[i] >= 1.0 for i in range(n)]
        pr = 1.0
        for b, i in enumerate(rnd):
            on = ((t >> b) & 1) == 1
            inc[i] = on
            pr *= pi[i] if on else 1.0 - pi[i]
        idx, mm, ww = [], [], []
        for i in range(n):
            if not inc[i]:
                continue
            wi = s[i]
            ok = True
            if level[i] == 2:
                for q in range(3):
                    j = inner[i][q]
                    if j >= 0:
                        if not inc[j]:
                            ok = False
                        else:
                            wi += s[j]
            if ok:
                idx.append(i)
                mm.append(int(mask_ints[i]))
                ww.append(float(wi))
        sel = _pack_py(mm, ww) if idx else []
        key = tuple(i for i, x in zip(idx, sel) if x)
        dist[key] = dist.get(key, 0.0) + pr
    return dist


def sample_groups(cand: dict[str, Any], seeds, return_info: bool = False, want_logq: bool = False, pi_override=None):
    """Draw S0P composite groups ``(tops, subs)``; automatically returns 1-word or 2-word masks matching ``cand['c_mask']``."""
    n = _to_np(cand["c_n"]).astype(np.int64)
    raw_m = _to_np(cand["c_mask"])
    use128 = raw_m.ndim == 3 and raw_m.shape[-1] == 2
    pi = _to_np(cand["c_pi"] if pi_override is None else pi_override).astype(np.float64)
    s = _to_np(cand["c_s"]).astype(np.float64)
    level = _to_np(cand["c_level"]).astype(np.int64)
    inner = _to_np(cand["c_inner"]).astype(np.int64)

    if use128:
        mask2 = mask128_words_np(raw_m)
        B, K = mask2.shape[:2]
    else:
        mask = raw_m.astype(np.int64).view(np.uint64) if raw_m.dtype != np.uint64 else raw_m
        B, K = mask.shape

    valid = np.arange(K)[None, :] < n[:, None]
    u = uniforms(seeds, K)
    inc = valid & (u < pi)
    rows = np.arange(B)[:, None]
    eff = inc.copy()
    w = s.copy()
    for q in range(3):
        jj = inner[:, :, q]
        has = (level == 2) & (jj >= 0) & valid
        jc = np.clip(jj, 0, max(K - 1, 0))
        eff &= ~has | inc[rows, jc]
        w = np.where(has, w + s[rows, jc], w)

    ov_t = ov_s = 0
    if use128:
        sel, nconf = _resolve_128(mask2, eff, w)
        tops = np.zeros((B, NT_ROW, 2), np.int64)
        subs = np.zeros((B, NT_ROW, NSUB, 2), np.int64)
        bb, jj = np.nonzero(sel)
        if len(bb):
            fs = mask128_first_slot_np(mask2[bb, jj])
            ord_ = np.lexsort((jj, fs, bb))
            bb, jj = bb[ord_], jj[ord_]
            first = np.ones(len(bb), bool)
            first[1:] = bb[1:] != bb[:-1]
            start = np.maximum.accumulate(np.where(first, np.arange(len(bb)), 0))
            rank = np.arange(len(bb)) - start
            keep = rank < NT_ROW
            ov_t = int((~keep).sum())
            bk, jk, rk = bb[keep], jj[keep], rank[keep]
            tops[bk, rk] = mask2[bk, jk].view(np.int64)
            l2 = keep & (level[bb, jj] == 2)
            if l2.any():
                b2, j2, r2 = bb[l2], jj[l2], rank[l2]
                im = np.zeros((len(b2), 3, 2), np.uint64)
                ifs = np.full((len(b2), 3), _C128_NONE_FS, np.int64)
                for q in range(3):
                    iq = inner[b2, j2, q]
                    okq = iq >= 0
                    im[okq, q] = mask2[b2[okq], iq[okq]]
                    ifs[okq, q] = mask128_first_slot_np(im[okq, q])
                oq = np.argsort(ifs, axis=1, kind="stable")
                im = np.take_along_axis(im, oq[..., None], 1)
                nin = (np.take_along_axis(ifs, oq, 1) < _C128_NONE_FS).sum(1)
                for q in range(min(3, NSUB)):
                    okq = nin > q
                    subs[b2[okq], r2[okq], q] = im[okq, q].view(np.int64)
                ov_s = int(np.maximum(nin - NSUB, 0).sum())
    else:
        sel, nconf = _resolve_64(mask, eff, w)
        tops = np.zeros((B, NT_ROW), np.int64)
        subs = np.zeros((B, NT_ROW, NSUB), np.int64)
        bb, jj = np.nonzero(sel)
        if len(bb):
            fst = _np_first_slot64(mask[bb, jj])
            o = np.lexsort((fst, bb))
            bb, jj, fst = bb[o], jj[o], fst[o]
            start = np.r_[0, np.nonzero(np.diff(bb))[0] + 1]
            rank = np.arange(len(bb)) - np.repeat(start, np.diff(np.r_[start, len(bb)]))
            keep = rank < NT_ROW
            ov_t = int((~keep).sum())
            tops[bb[keep], rank[keep]] = mask[bb[keep], jj[keep]].view(np.int64)
            l2 = keep & (level[bb, jj] == 2)
            if l2.any():
                b2, j2, r2 = bb[l2], jj[l2], rank[l2]
                im = np.zeros((len(b2), 3), np.uint64)
                ifs = np.full((len(b2), 3), 99, np.int64)
                for q in range(3):
                    iq = inner[b2, j2, q]
                    okq = iq >= 0
                    im[okq, q] = mask[b2[okq], iq[okq]]
                    ifs[okq, q] = _np_first_slot64(im[okq, q])
                oq = np.argsort(ifs, axis=1, kind="stable")
                im = np.take_along_axis(im, oq, 1)
                nin = (np.take_along_axis(ifs, oq, 1) < 99).sum(1)
                for q in range(min(3, NSUB)):
                    okq = nin > q
                    subs[b2[okq], r2[okq], q] = im[okq, q].view(np.int64)
                ov_s = int(np.maximum(nin - NSUB, 0).sum())

    if not return_info:
        return tops, subs
    info: dict[str, Any] = dict(
        n_sel=int(sel.sum()),
        n_conf=int(nconf),
        n_conflict_rows=int(nconf),
        overflow_top=ov_t,
        overflow_sub=ov_s,
        overflow=dict(tops=ov_t, subs=ov_s),
        sel=sel,
        inc=inc,
        eff=eff,
    )
    if want_logq:
        lq = np.zeros(B)
        for b in range(B):
            k = int(n[b])
            if k == 0:
                continue
            m_list = [mask128_to_int_np(mask2[b, i]) for i in range(k)] if use128 else [int(mask[b, i]) for i in range(k)]
            d = _row_dist(m_list, pi[b, :k].tolist(), s[b, :k].tolist(), level[b, :k].tolist(), inner[b, :k].tolist())
            if d is None:
                lq[b] = np.nan
            else:
                key = tuple(np.nonzero(sel[b, :k])[0].tolist())
                p = d.get(key, 0.0)
                lq[b] = np.log(p) if p > 0 else -np.inf
        info["logq"] = lq
    return tops, subs, info


class Cand:
    """Device-resident CSR S0P candidate sidecar table (supports 64-bit and 128-bit ``c_mask_hi``)."""

    KEYS = ("mask", "pi", "s", "level", "inner", "vclass")

    def __init__(self, path: str | os.PathLike[str], nrows: int, dev: torch.device | str, base: int = 0, *, use128: bool | None = None):
        z = np.load(os.fspath(path), allow_pickle=False)
        ptr = z["c_ptr"].astype(np.int64)
        assert len(ptr) == nrows + 1, (path, len(ptr) - 1, nrows)
        ncand = np.diff(ptr)
        assert ncand.max(initial=0) <= CAND_MAX_K, f"{path}: row has {int(ncand.max())} candidates > {CAND_MAX_K}"
        C = int(ptr[-1])
        pad = lambda a: a if C else np.zeros((1,) + a.shape[1:], a.dtype)  # noqa: E731
        self.dev = torch.device(dev)
        self.nrows = int(nrows)
        self.base = int(base)
        self.path = os.fspath(path)
        self.ptr = torch.from_numpy(ptr).to(self.dev)
        self.hi = "c_mask_hi" in z.files
        eff128 = self.hi if use128 is None else bool(use128 or self.hi)
        raw_mask = mask128_sidecar_words_np(z) if eff128 else z["c_mask"].astype(np.uint64).astype(np.int64)
        pi_arr = (z["c_s0c"] if os.environ.get("SC_PARSE65_PI") == "s0c" else z["c_pi"]).astype(np.float32)
        self.t = dict(
            mask=torch.from_numpy(pad(raw_mask)).to(self.dev),
            pi=torch.from_numpy(pad(pi_arr)).to(self.dev),
            s=torch.from_numpy(pad(z["c_s"].astype(np.float32))).to(self.dev),
            level=torch.from_numpy(pad(z["c_level"].astype(np.int64))).to(self.dev),
            inner=torch.from_numpy(pad(z["c_inner"].astype(np.int64).reshape(-1, 3))).to(self.dev),
            vclass=torch.from_numpy(
                pad(z["c_vclass"].astype(np.int64) if "c_vclass" in z else np.full(C, -1, np.int64))
            ).to(self.dev),
        )
        self.H = (
            torch.from_numpy(z["row_H"].astype(np.float32)).to(self.dev)
            if "row_H" in z
            else torch.zeros(nrows, device=self.dev)
        )

    def gather(self, idx: torch.Tensor, width: int | None = None) -> dict[str, torch.Tensor]:
        idx = idx.long()
        lo, hi = self.ptr[idx], self.ptr[idx + 1]
        n = hi - lo
        ar = torch.arange(CAND_MAX_K if width is None else int(width), device=self.dev)[None]
        valid = ar < n[:, None]
        pos = torch.where(valid, lo[:, None] + ar, torch.zeros_like(lo)[:, None])
        out: dict[str, torch.Tensor] = {"c65_n": n, "c65_rid": idx + self.base, "c65_H": self.H[idx]}
        for k in self.KEYS:
            v = self.t[k][pos]
            mk = valid.view(valid.shape + (1,) * (v.dim() - 2))
            fill = -1 if k in ("inner", "vclass") else 0
            out["c65_" + k] = torch.where(mk, v, torch.full((), fill, dtype=v.dtype, device=self.dev))
        return out


C65_KEYS = ("c65_n", "c65_rid", "c65_H") + tuple("c65_" + k for k in Cand.KEYS)


def with_parse(rows: dict[str, Any], code: int, *, data_seed: int | None = None) -> dict[str, Any]:
    """Draw ``g61_top`` / ``g61_sub`` for ``rows`` with ``c65_*`` fields and drop ``c65_*``."""
    if "c65_n" not in rows:
        return dict(rows)
    dev = rows["c65_n"].device
    w = max(int(rows["c65_n"].max()), 1) if rows["c65_n"].numel() else 1
    cand = {k: (rows[k][:, :w] if rows[k].dim() >= 2 else rows[k]).detach().cpu().numpy() for k in C65_KEYS if k in rows}
    ds = int(os.environ.get("SC_DATA_SEED", "1")) if data_seed is None else int(data_seed)
    seeds = row_seed(ds, np.asarray(cand["c65_rid"], np.int64), int(code))
    cp = dict(
        c_n=cand["c65_n"],
        c_mask=cand["c65_mask"],
        c_pi=cand["c65_pi"],
        c_s=cand["c65_s"],
        c_level=cand["c65_level"].astype(np.int8),
        c_inner=cand["c65_inner"].astype(np.int16),
    )
    tops, subs = sample_groups(cp, seeds)
    out = {k: v for k, v in rows.items() if not k.startswith("c65_")}
    out["g61_top"] = torch.as_tensor(np.asarray(tops), dtype=torch.int64, device=dev)
    out["g61_sub"] = torch.as_tensor(np.asarray(subs), dtype=torch.int64, device=dev)
    return out
