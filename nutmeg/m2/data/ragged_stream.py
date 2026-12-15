"""Ragged shard tables, background-prefetch shard streams, DDP flat-grad sync, and slot-cap padding.

De-vendored from ``fastsc.py`` and ``slot_cap.py`` with explicit per-instance ``slot_cap`` (33, 64, 120)
and zero global ``EDGES`` or ``RaggedTable.__init__`` monkey-patching.
"""
from __future__ import annotations

import queue
import random
import threading
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from ..geometry.masks import (
    DEFAULT_SLOT_CAP,
    length_edges_for_slot_cap,
    validate_slot_cap,
)
from ..geometry.parse_candidates import Cand, rid_base

SLOT_KEYS: tuple[str, ...] = (
    "classes",
    "modes",
    "fixed_mass",
    "fixed_mass64",
    "mass_lower",
    "reference",
    "variable",
    "p",
)

_H5_SLOT_KEYS: frozenset[str] = frozenset(
    {
        "final_p4",
        "final_pdg",
        "final_mask",
        "final_property_signature_id",
        "final_species_id",
        "final_mass",
        "final_masses",
        "final_charge",
        "final_status",
    }
)
_AR_SLOT_KEYS: frozenset[str] = frozenset(
    {
        "classes",
        "modes",
        "variable",
        "slot_mask",
        "fixed_mass",
        "fixed_mass64",
        "mass_lower",
        "reference",
        "p",
        "p_true",
        "p4",
    }
)


def _pad_or_trim_dim1(val: Any, target: int) -> Any:
    if torch.is_tensor(val):
        cur = int(val.shape[1])
        if cur == target:
            return val
        if cur > target:
            return val[:, :target].contiguous()
        pad_shape = (val.shape[0], target - cur) + tuple(val.shape[2:])
        return torch.cat((val, torch.zeros(pad_shape, dtype=val.dtype, device=val.device)), dim=1)
    if isinstance(val, np.ndarray):
        cur = int(val.shape[1])
        if cur == target:
            return val
        if cur > target:
            return np.ascontiguousarray(val[:, :target])
        pad_shape = (val.shape[0], target - cur) + tuple(val.shape[2:])
        return np.concatenate((val, np.zeros(pad_shape, dtype=val.dtype)), axis=1)
    return val


def count_cap_out_of_scope(rows: Mapping[str, Any], slot_cap: int) -> tuple[np.ndarray, int]:
    """Identify rows exceeding ``slot_cap`` (or ``s_max`` ordinary final slots)."""
    cap = validate_slot_cap(slot_cap)
    s_max = cap - 1
    if "final_mask" in rows:
        fm = rows["final_mask"]
        fm_np = fm.detach().cpu().numpy().astype(bool) if torch.is_tensor(fm) else np.asarray(fm, dtype=bool)
        n_ord = fm_np.sum(axis=1)
        if "remnant_present" in rows and rows["remnant_present"] is not None:
            rp = rows["remnant_present"]
            rp_np = rp.detach().cpu().numpy().astype(bool) if torch.is_tensor(rp) else np.asarray(rp, dtype=bool)
            total_slots = n_ord + rp_np.astype(np.int64)
            over = (n_ord > s_max) | (total_slots > cap)
        else:
            over = n_ord > s_max
        return over.astype(bool), int(over.sum())
    if "slot_mask" in rows:
        sm = rows["slot_mask"]
        sm_np = sm.detach().cpu().numpy().astype(bool) if torch.is_tensor(sm) else np.asarray(sm, dtype=bool)
        over = sm_np.sum(axis=1) > cap
        return over.astype(bool), int(over.sum())
    raise KeyError("Expected 'final_mask' (H5 dict) or 'slot_mask' (encoded table dict) in rows")


def pad_event_slots_to_cap(
    rows: Mapping[str, Any],
    target_slots: int,
    *,
    drop_out_of_scope: bool = False,
    return_stats: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, int]]:
    """Zero-pad legacy 32-slot shards to ``target_slots`` (63/64/119/120) or trim wider shards."""
    tgt = int(target_slots)
    if tgt < 1:
        raise ValueError(f"target_slots must be >= 1, got {target_slots!r}")
    is_h5 = "final_mask" in rows
    is_ar = "slot_mask" in rows
    if not is_h5 and not is_ar:
        raise KeyError("rows must contain 'final_mask' (H5) or 'slot_mask' (AR/M2)")

    mask_key = "final_mask" if is_h5 else "slot_mask"
    m_raw = rows[mask_key]
    m_np = m_raw.detach().cpu().numpy().astype(bool) if torch.is_tensor(m_raw) else np.asarray(m_raw, dtype=bool)
    N, cur_w = int(m_np.shape[0]), int(m_np.shape[1])

    active_cnt = m_np.sum(axis=1)
    over = ((active_cnt > tgt) | m_np[:, tgt:].any(axis=1)) if cur_w > tgt else (active_cnt > tgt)
    n_out = int(over.sum())
    if n_out > 0 and not drop_out_of_scope and not return_stats:
        raise ValueError(
            f"Found {n_out}/{N} event(s) exceeding target_slots={tgt} (source width={cur_w}); "
            "pass drop_out_of_scope=True to filter and count them explicitly."
        )

    keep_np = ~over if (drop_out_of_scope and n_out > 0) else None
    keep_t = torch.from_numpy(keep_np) if keep_np is not None else None
    slot_keys = _H5_SLOT_KEYS if is_h5 else _AR_SLOT_KEYS
    out: dict[str, Any] = {}
    for k, v in rows.items():
        v_cur = v
        if keep_np is not None:
            if torch.is_tensor(v_cur) and v_cur.ndim >= 1 and int(v_cur.shape[0]) == N:
                assert keep_t is not None
                v_cur = v_cur[keep_t.to(v_cur.device)]
            elif isinstance(v_cur, np.ndarray) and v_cur.ndim >= 1 and int(v_cur.shape[0]) == N:
                v_cur = v_cur[keep_np]
        is_slot_field = k in slot_keys and (
            (torch.is_tensor(v_cur) and v_cur.ndim >= 2 and int(v_cur.shape[1]) == cur_w)
            or (isinstance(v_cur, np.ndarray) and v_cur.ndim >= 2 and int(v_cur.shape[1]) == cur_w)
        )
        if is_slot_field:
            v_cur = _pad_or_trim_dim1(v_cur, tgt)
        out[k] = v_cur

    stats = dict(
        rows_in=N,
        rows_out=int(N - n_out) if drop_out_of_scope else N,
        src_slots=cur_w,
        target_slots=tgt,
        cap_out_of_scope=n_out,
    )
    return (out, stats) if return_stats else out


def to_ragged(tab: Mapping[str, Any]) -> dict[str, Any]:
    """Convert padded AR table dict -> compact ragged shard dict."""
    m = tab["slot_mask"].bool()
    n = m.sum(1)
    off = torch.zeros(len(n) + 1, dtype=torch.int64)
    off[1:] = n.cumsum(0)
    out: dict[str, Any] = {
        k: v for k, v in tab.items() if k not in SLOT_KEYS and k not in ("slot_mask", "initial_properties")
    }
    for k in SLOT_KEYS:
        out[k] = tab[k][m]
    if "initial_properties" in tab and "initial_species_id" in tab:
        ids = tab["initial_species_id"].long().reshape(-1)
        pr = tab["initial_properties"].reshape(-1, tab["initial_properties"].shape[-1])
        u, inv = torch.unique(ids, return_inverse=True)
        first = torch.zeros(len(u), dtype=torch.long).scatter_(0, inv, torch.arange(len(ids)))
        table = pr[first]
        out["props_ids"], out["props"] = u.to(torch.int32), table
    out["n"] = n.to(torch.int8) if int(n.max().item() if len(n) else 0) <= 127 else n.to(torch.int16)
    out["off"] = off
    return out


class RaggedTable:
    """Device-resident compact ragged event shard supporting explicit ``M = slot_cap`` and optional ``Cand``."""

    def __init__(
        self,
        d: Mapping[str, Any],
        dev: torch.device | str,
        M: int = DEFAULT_SLOT_CAP,
        props: torch.Tensor | None = None,
        c65: Cand | None = None,
        *,
        slot_cap: int | None = None,
    ):
        self.M = int(slot_cap) if slot_cap is not None else int(M)
        self.dev = torch.device(dev)
        self.n = d["n"].to(self.dev).long()
        if len(self.n) > 0:
            max_n = int(self.n.max().item())
            if max_n > self.M:
                raise ValueError(f"RaggedTable shard contains event with {max_n} slots > slot_cap={self.M}")
        self.off = d["off"].to(self.dev)
        self.slot = {k: d[k].to(self.dev) for k in SLOT_KEYS}
        skip = ("n", "off", "meta", "props_ids", "props")
        self.row = {k: v.to(self.dev) for k, v in d.items() if k not in SLOT_KEYS and k not in skip and torch.is_tensor(v)}
        if props is None and "props_ids" in d:
            ids = d["props_ids"].long()
            props_t = torch.zeros(int(ids.max()) + 1, d["props"].shape[-1], dtype=d["props"].dtype)
            props_t[ids] = d["props"]
            props = props_t.to(self.dev)
        self.props = props
        self.c65 = c65
        self.path: str | None = None

    def __len__(self) -> int:
        return len(self.n)

    def gather(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        n = self.n[idx]
        ar = torch.arange(self.M, device=self.dev)
        valid = ar[None] < n[:, None]
        pos = torch.where(valid, self.off[idx][:, None] + ar[None], torch.zeros_like(valid, dtype=torch.long))
        out = {k: v[idx] for k, v in self.row.items()}
        for k, v in self.slot.items():
            g = v[pos]
            mask = valid.view(valid.shape + (1,) * (g.dim() - 2))
            out[k] = torch.where(mask, g, torch.zeros((), dtype=g.dtype, device=self.dev))
        out["slot_mask"] = valid
        if "initial_properties" not in out and self.props is not None and "initial_species_id" in out:
            out["initial_properties"] = self.props[out["initial_species_id"].long()]
        if self.c65 is not None:
            out.update(self.c65.gather(idx))
        return out


class ShardStream:
    """Rotating device-resident pool of ``K`` ragged shards with background disk prefetch."""

    def __init__(
        self,
        paths: list[str],
        rank: int,
        world: int,
        dev: torch.device | str,
        seed: int,
        K: int = 8,
        swap_rows: int | None = None,
        props: torch.Tensor | None = None,
        restore: Mapping[str, Any] | None = None,
        *,
        slot_cap: int = DEFAULT_SLOT_CAP,
        s0p_parse_dir: str | None = None,
        on_load=None,
    ):
        paths_s = sorted(paths)
        mine = [p for i, p in enumerate(paths_s) if i % world == rank] if len(paths_s) >= world else paths_s[:]
        K_eff = max(1, min(int(K), len(mine)))
        rng = random.Random(int(seed) * 1000 + int(rank))
        self.order = mine[:]
        rng.shuffle(self.order)
        self.dev = torch.device(dev)
        self.K = K_eff
        self.props = props
        self.slot_cap = validate_slot_cap(slot_cap)
        self.s0p_parse_dir = s0p_parse_dir
        self.on_load = on_load
        self.pos = 0
        if restore is not None:
            self.pos = int(restore["pos"])
            self.pool = [self._load(p_) for p_ in restore["pool"]]
        else:
            self.pool = [self._load(self._next()) for _ in range(K_eff)]
        self.swap_rows: float = float(swap_rows or len(self.pool[0]))
        self.drawn = int(restore["drawn"]) if restore is not None else 0
        self.pending: tuple[threading.Thread, dict[str, Any]] | None = None
        if len(self.order) <= K_eff:
            self.swap_rows = float("inf")
        else:
            self._prefetch()

    def _next(self) -> str:
        p = self.order[self.pos % len(self.order)]
        self.pos += 1
        return p

    def _build_table(self, d: dict[str, Any], path: str) -> RaggedTable:
        if self.on_load is not None:
            self.on_load(d)
        c65 = None
        if self.s0p_parse_dir is not None:
            import os

            stem = os.path.splitext(os.path.basename(path))[0]
            side_p = os.path.join(self.s0p_parse_dir, f"train__{stem}.npz")
            if os.path.isfile(side_p):
                c65 = Cand(side_p, len(d["n"]), self.dev, rid_base(path), use128=self.slot_cap > 64)
        t = RaggedTable(d, self.dev, M=self.slot_cap, props=self.props, c65=c65)
        t.path = path
        return t

    def _load(self, path: str) -> RaggedTable:
        d = torch.load(path, map_location="cpu", weights_only=False)
        return self._build_table(d, path)

    def _prefetch(self) -> None:
        path = self._next()
        box: dict[str, Any] = {"path": path}

        def run() -> None:
            box["d"] = torch.load(path, map_location="cpu", weights_only=False)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        self.pending = (th, box)

    def _swap(self) -> None:
        assert self.pending is not None
        th, box = self.pending
        th.join()
        self.pool.pop(0)
        self.pool.append(self._build_table(box["d"], box["path"]))
        self._prefetch()

    def __len__(self) -> int:
        return sum(len(t) for t in self.pool)

    def state(self) -> dict[str, Any]:
        return dict(
            pool=[t.path for t in self.pool],
            pos=self.pos - (1 if self.pending is not None else 0),
            drawn=self.drawn,
        )

    def draw(self, h: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
        if self.drawn >= self.swap_rows:
            self._swap()
            self.drawn = 0
        sizes = torch.tensor([len(t) for t in self.pool], device=self.dev, dtype=torch.float64)
        u = torch.rand(h, generator=gen, device=self.dev, dtype=torch.float64) * sizes.sum()
        cs = sizes.cumsum(0)
        which = torch.searchsorted(cs, u, right=True).clamp_max(len(self.pool) - 1)
        local = (u - torch.cat((torch.zeros(1, device=self.dev, dtype=torch.float64), cs[:-1]))[which]).long()
        counts = torch.bincount(which, minlength=len(self.pool)).tolist()
        order = torch.argsort(which, stable=True)
        parts, s = [], 0
        for k, c in enumerate(counts):
            if c:
                ii = order[s : s + c]
                s += c
                parts.append(self.pool[k].gather(local[ii].clamp_max(len(self.pool[k]) - 1)))
        self.drawn += h
        return {k: torch.cat([p_[k] for p_ in parts]) for k in parts[0]}


def _collect_tensors(x: Any, out: list[torch.Tensor]) -> list[torch.Tensor]:
    if torch.is_tensor(x):
        out.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            _collect_tensors(v, out)
    elif isinstance(x, (tuple, list)):
        for v in x:
            _collect_tensors(v, out)
    return out


class Prefetch:
    """CUDA side-stream batch prefetch thread recording exact RNG states per step."""

    def __init__(self, producer: Any, step0: int, U: int, depth: int = 2):
        self.p = producer
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.U = int(U)
        self.stop_ev = threading.Event()
        self.err: BaseException | None = None
        self.states: dict[int, torch.Tensor] = {}
        self.stream = torch.cuda.Stream(device=producer.dev) if torch.device(producer.dev).type == "cuda" else None
        self.th = threading.Thread(target=self._run, args=(int(step0),), daemon=True)
        self.th.start()

    def _run(self, step0: int) -> None:
        try:
            ctx = torch.cuda.stream(self.stream) if self.stream is not None else torch.no_grad()
            with torch.no_grad(), ctx:
                for s in range(step0 + 1, self.U + 1):
                    st = self.p.gen.get_state()
                    self.states[s] = st
                    self.states.pop(s - 4, None)
                    ch = self.p.produce()
                    ev = None
                    if self.stream is not None:
                        ev = torch.cuda.Event()
                        ev.record(self.stream)
                    while not self.stop_ev.is_set():
                        try:
                            self.q.put((s, st, ch, ev), timeout=0.1)
                            break
                        except queue.Full:
                            pass
                    if self.stop_ev.is_set():
                        return
        except BaseException as e:
            self.err = e
            self.q.put(None)

    def get(self):
        it = self.q.get()
        if it is None:
            raise RuntimeError("prefetch thread failed") from self.err
        s, st, ch, ev = it
        if ev is not None:
            cur = torch.cuda.current_stream(self.p.dev)
            cur.wait_event(ev)
            for t in _collect_tensors(ch, []):
                if t.is_cuda:
                    t.record_stream(cur)
        return s, st, ch

    def close(self) -> None:
        self.stop_ev.set()
        while self.th.is_alive():
            try:
                while True:
                    self.q.get_nowait()
            except queue.Empty:
                pass
            self.th.join(timeout=0.05)


class GradSync:
    """Flat SUM all-reduce across DDP ranks preserving ``grad=None`` on untouched parameters."""

    def __init__(self, params, world: int):
        self.params = list(params)
        self.world = int(world)
        self.sizes = [p.numel() for p in self.params]
        dev = self.params[0].device
        self.flat = torch.zeros(sum(self.sizes), device=dev, dtype=torch.float32)
        self.has = torch.zeros(len(self.params), device=dev, dtype=torch.int32)
        self.noise: torch.Tensor | None = None

    def __call__(self) -> None:
        if self.world == 1:
            return
        import torch.distributed as dist

        o = 0
        hs = []
        for p, n in zip(self.params, self.sizes):
            g = p.grad
            if g is None:
                self.flat[o : o + n].zero_()
                hs.append(0)
            else:
                self.flat[o : o + n].copy_(g.reshape(-1))
                hs.append(1)
            o += n
        self.has.copy_(torch.tensor(hs, dtype=torch.int32), non_blocking=False)
        sl = self.flat.double().pow(2).sum()
        dist.all_reduce(self.flat)
        sB = self.flat.double().pow(2).sum()
        self.noise = torch.stack((sl, sB))
        dist.all_reduce(self.has)
        has = self.has.tolist()
        o = 0
        for p, n, h in zip(self.params, self.sizes, has):
            if h:
                v = self.flat[o : o + n].view_as(p)
                if p.grad is None:
                    p.grad = v.clone()
                else:
                    p.grad.copy_(v)
            else:
                p.grad = None
            o += n


def noise_scale(sum_l: float, sum_B: float, n: int, B: int, world: int) -> dict[str, float] | None:
    if n == 0 or world < 2:
        return None
    b = B / world
    gl2 = (world**2) * sum_l / n
    gB2 = sum_B / n
    G2 = (B * gB2 - b * gl2) / (B - b)
    trS = (gl2 - gB2) / (1.0 / b - 1.0 / B)
    return dict(G2=G2, trSigma=trS, B_simple=(trS / G2) if G2 > 0 else float("inf"))


def aux_arg(lam: float, dev: torch.device | str) -> float | torch.Tensor:
    return 0.0 if lam == 0 else torch.full((), float(lam), dtype=torch.float64, device=dev)


__all__ = [
    "SLOT_KEYS",
    "RaggedTable",
    "ShardStream",
    "Prefetch",
    "GradSync",
    "noise_scale",
    "aux_arg",
    "to_ragged",
    "count_cap_out_of_scope",
    "pad_event_slots_to_cap",
    "length_edges_for_slot_cap",
]
