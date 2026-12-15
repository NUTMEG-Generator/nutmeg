"""Stratified shard writer, cell-weight finalizer, and Hold-Out-GiBUU dataset stripper."""
from __future__ import annotations

import glob
import json
import math
import os
import random
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from . import sterm as ST
from .builder_discovery import _resolve_plan_energy_bounds
from .builder_encode import encode_h5_window_multichan
from .builder_flux_rates import stamp_world_abs_rate_metadata
from .builder_plan import make_registry_from_plan
from .channels import (
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    build_unified_open_catalog,
    resolve_energy_support,
    resolve_world_energy_support,
)
from .data import world_registry as ZW
from .data.ragged_stream import to_ragged
from .data.world_registry import splitmix64_np
from .slot_cap import resolve_slot_cap


def _hash_u64(*vals):
    h = np.uint64(0)
    for v in vals:
        h = splitmix64_np(np.asarray(v, dtype=np.int64).astype(np.uint64) ^ h)
    return h


class MultiChanWorldSource:
    """Streaming source for one (channel, world) with stratified mono round-robin & dial draws."""

    def __init__(
        self,
        wi: int,
        w: dict,
        plan: dict,
        unified_catalog: dict,
        *,
        split: str = "train",
        shard_offset: int = 0,
        num_shards: int = 1,
    ):
        self.wi = int(wi)
        self.w = w
        self.plan = plan
        self.ucat = unified_catalog
        self.split = split
        s = w["source"]
        self.kind = s["kind"]
        self.h5_split = "train" if self.kind == "h5_dial" else split
        src_glob = s["glob"]
        if split != "train":
            if self.kind == "h5_dial":
                # Held-out train_0009 (jobs 900-999) lives under /train/ with HDF5 group 'train'
                src_glob = src_glob.replace("_train_000[0-8].h5", "_train_0009.h5").replace("shard_000[0-8].h5", "shard_0009.h5")
            else:
                src_glob = src_glob.replace("/train/", f"/{split}/")
        self.files = sorted(glob.glob(src_glob))
        if not self.files:
            raise FileNotFoundError(f"No {split} files for {w['tag']}: {src_glob}")
        self.proj = int(w["projectile"])
        self.tgt = int(w["target"])
        self.slot_cap = resolve_slot_cap(plan)
        legacy_cap = plan.get("legacy_e_hi_cap")
        self.allow_high_e = (legacy_cap is not None) and (float(plan.get("e_hi", DEFAULT_E_HI)) > MAX_ALLOWED_E_HI + 1e-12)
        if self.allow_high_e:
            self.e_lo_g, self.e_hi_g = _resolve_plan_energy_bounds(
                float(plan.get("e_lo", DEFAULT_E_LO)),
                float(plan.get("e_hi", DEFAULT_E_HI)),
                legacy_e_hi_cap=float(legacy_cap),
                allow_high_e_beyond_9_gev=True,
            )
            self.e_lo = max(self.e_lo_g, float(w.get("e_lo_w", self.e_lo_g)))
            self.e_hi = min(self.e_hi_g, float(w.get("e_hi_w", self.e_hi_g)))
        else:
            self.e_lo_g, self.e_hi_g = resolve_energy_support(plan)
            self.e_lo, self.e_hi = resolve_world_energy_support(
                w, default_e_lo=self.e_lo_g, default_e_hi=self.e_hi_g
            )
        # On compound targets (H2O, C8H8, CH), skip shards that contain zero rows for (proj, tgt) (e.g. GiBUU H2O splits O16 and p)
        if self.tgt == 2212 and ("H2O" in src_glob or "C8H8" in src_glob or "_CH/" in src_glob):
            kept_files = []
            for fp in self.files:
                with h5py.File(fp, "r") as f:
                    ip = f[self.h5_split]["initial_pdg"][:]
                    if ((ip[:, 0] == self.proj) & (ip[:, 1] == self.tgt)).any():
                        kept_files.append(fp)
            if not kept_files:
                raise RuntimeError(f"World {w['tag']} ({split}) has zero ({self.proj}, {self.tgt}) rows in {len(self.files)} files")
            self.files = kept_files
        default_win = (
            250
            if s.get("mono_stratified")
            else (100000 if (self.tgt == 2212 and ("H2O" in src_glob or "C8H8" in src_glob or "_CH/" in src_glob)) else 20000)
        )
        self.win = int(s.get("window", default_win))
        if s.get("mono_stratified") and split != "train":
            # Keep val/test windows <= 128 so 32k/131k validations (and val shards) round-robin
            # evenly across all monoenergetic grid cells instead of sampling a few 2000-row blocks.
            self.win = min(self.win, 128)
        self.rng = random.Random(int(plan.get("seed", 1)) * 1009 + wi * 37 + (0 if split == "train" else 7))

        # Build (file_idx, start) window list.
        # For mono_stratified worlds: inspect TRUE per-window projectile energy (each H5 shard packs
        # multiple monoenergetic blocks!) and round-robin interleave across ALL grid cells inside support
        # on EVERY split (train, val, test) so every shard and validation sample covers 100% of grid cells!
        if s.get("mono_stratified"):
            grid_cfg = (w.get("s_term") or {}).get("grid") or {}
            grid_e = np.asarray(grid_cfg.get("E", []), dtype=np.float64)
            sup = grid_cfg.get("support")
            e_lo = float(sup[0]) if (isinstance(sup, (list, tuple)) and len(sup) == 2) else self.e_lo
            e_hi = float(sup[1]) if (isinstance(sup, (list, tuple)) and len(sup) == 2) else self.e_hi
            cell_windows: dict[int, list[tuple[int, int]]] = {}
            for fi, fpath in enumerate(self.files):
                with h5py.File(fpath, "r") as f:
                    e_col = np.asarray(f[self.h5_split]["initial_p4"][:, 0, 0], dtype=np.float64)
                n = len(e_col)
                starts = np.arange(0, max(1, n - self.win + 1), self.win, dtype=np.int64)
                e_win = e_col[starts]
                valid = np.isfinite(e_win) & (e_win >= e_lo) & (e_win < e_hi)
                if not valid.any():
                    continue
                starts_v = starts[valid]
                e_v = e_win[valid]
                if len(grid_e):
                    # Snap each window to nearest grid cell index (identical to ST.row_columns cell assignment)
                    c_idx = np.abs(e_v[:, None] - grid_e[None, :]).argmin(axis=1)
                else:
                    c_idx = np.round(e_v * 1000.0).astype(np.int64)
                for a_val, ci in zip(starts_v.tolist(), c_idx.tolist()):
                    cell_windows.setdefault(int(ci), []).append((fi, int(a_val)))
            for ci, ws in cell_windows.items():
                self.rng.shuffle(ws)
            keys = sorted(cell_windows.keys())
            pairs: list[tuple[int, int]] = []
            max_len = max(len(v) for v in cell_windows.values())
            for r in range(max_len):
                round_keys = list(keys)
                self.rng.shuffle(round_keys)
                for k in round_keys:
                    if r < len(cell_windows[k]):
                        pairs.append(cell_windows[k][r])
            self.pairs = pairs
            # Disjoint starting offset across shards of the same channel (aligned to full cell rounds!)
            n_cells = max(len(keys), 1)
            n_rounds = max(len(self.pairs) // n_cells, 1)
            start_round = (int(shard_offset) * max(1, n_rounds // max(int(num_shards), 1))) % n_rounds
            self.pos = (start_round * n_cells) % len(self.pairs)
        else:
            pairs = []
            for fi, fpath in enumerate(self.files):
                with h5py.File(fpath, "r") as f:
                    n = len(f[self.h5_split]["initial_p4"])
                pairs.extend([(fi, a) for a in range(0, max(1, n - self.win + 1), self.win)])
            self.rng.shuffle(pairs)
            self.pairs = pairs
            # Disjoint starting offset across shards of the same channel!
            self.pos = (int(shard_offset) * max(1, len(self.pairs) // max(int(num_shards), 1))) % len(self.pairs)

        assert self.pairs, f"No valid windows for {w['tag']} ({split})"
        self.pass_ = 0
        self._chunks: list[dict[str, torch.Tensor]] = []
        self._buf_len = 0
        self.forbidden_cut = 0
        self.cap_out_of_scope = 0

        # Estimate world raw weight mean (over up to 24 files, matching proj & tgt & E in [e_lo_w, e_hi_w)).
        self.mean_w: float | None = None
        if w.get("weights") == "raw" or w.get("s_mode") == "weighted":
            col = s.get("weight_col", "metadata/wght")
            ws_vals = []
            sample_files = self.files[:: max(1, len(self.files) // 24)][:24]
            for fpath in sample_files:
                with h5py.File(fpath, "r") as f:
                    g = f[self.h5_split]
                    ipdg = g["initial_pdg"][:]
                    e = g["initial_p4"][:, 0, 0]
                    m = (ipdg[:, 0] == self.proj) & (ipdg[:, 1] == self.tgt) & (e >= self.e_lo) & (e < self.e_hi)
                    if m.any():
                        ws_vals.append(g[col][:][m].astype(np.float64))
            self.mean_w = float(np.concatenate(ws_vals).mean()) if ws_vals else 1.0

        self.dial = None
        if self.kind == "h5_dial":
            z = np.load(s["dial_table"])
            self.dial = {k: z[k] for k in ("dial", "mean_w", "valid", "held_job", "row_start", "job_of_row", "coh", "files")}
            flist = list(self.dial["files"])
            self.dial_file_idx = [flist.index(os.path.basename(f)) for f in self.files]

    def _dial_columns(self, tab: dict, fi: int) -> dict:
        dt = self.dial
        r = tab["source_row_id"].long().numpy()
        g = dt["row_start"][self.dial_file_idx[fi]] + r
        job = dt["job_of_row"][g]
        if self.split == "train" and dt["held_job"][job].any():
            raise RuntimeError(f"{self.w['tag']}: held-out job reached train dial world")
        val = dt["valid"][job]
        nval = val.sum(1)
        assert (nval > 0).all()
        h = _hash_u64(int(self.plan.get("seed", 1)), self.pass_, self.wi, fi, r)
        k = (h % nval.astype(np.uint64)).astype(np.int64)
        draw = np.argmax(np.cumsum(val, 1) > k[:, None], 1)
        with h5py.File(self.w["source"]["sidecar"], "r") as f:
            lo, hi = int(g.min()), int(g.max()) + 1
            wblk = f["events/w"][lo:hi].astype(np.float64)
        wv = wblk[g - lo, draw]
        coh = dt["coh"][g]
        wv = np.where(coh, 1.0, wv) / dt["mean_w"][job, draw]
        cap = float(self.plan.get("cap", 10.0))
        tab = dict(tab)
        tab["zp_dial_row"] = torch.as_tensor(dt["dial"][job, draw], dtype=torch.float32).reshape(len(r), 1, -1)
        tab["zp_w_row"] = torch.as_tensor(np.minimum(wv, cap), dtype=torch.float64)
        return tab

    def _fill(self):
        if self.pos >= len(self.pairs):
            self.pass_ += 1
            self.rng.shuffle(self.pairs)
            self.pos = 0
        fi, a = self.pairs[self.pos]
        self.pos += 1
        s = self.w["source"]
        tab, detail = encode_h5_window_multichan(
            self.files[fi],
            self.w["tag"],
            projectile=self.proj,
            target=self.tgt,
            unified_catalog=self.ucat,
            weight_col=s.get("weight_col", "metadata/wght"),
            start=a,
            stop=a + self.win,
            harmonise=tuple(s.get("harmonise", ())),
            split=self.h5_split,
            e_lo=self.e_lo,
            e_hi=self.e_hi,
            slot_cap=self.slot_cap,
            allow_high_e_beyond_9_gev=self.allow_high_e,
        )
        self.forbidden_cut += int(detail.get("forbidden_cut", 0))
        self.cap_out_of_scope += int(detail.get("cap_out_of_scope", 0))
        if tab is None:
            return 0
        if self.kind == "h5_dial":
            tab = self._dial_columns(tab, fi)
        tab["zp_src_row"] = tab["source_row_id"].clone()
        tab["source_row_id"] = (
            (torch.tensor(self.wi, dtype=torch.int64) << 48)
            | (torch.tensor(self.pass_ & 15, dtype=torch.int64) << 44)
            | (torch.tensor(fi & 65535, dtype=torch.int64) << 28)
            | tab["source_row_id"].to(torch.int64)
        )
        self._chunks.append(tab)
        n_new = int(len(tab["W"]))
        self._buf_len += n_new
        return n_new

    def take(self, k: int) -> dict:

        empty_streak = 0
        max_empty = max(len(self.pairs), 1)
        while self._buf_len < k:
            got = self._fill()
            if got == 0:
                empty_streak += 1
                if empty_streak >= max_empty:
                    raise RuntimeError(
                        f"World {self.w['tag']} ({self.split}) produced 0 valid rows across all {len(self.pairs)} windows"
                    )
            else:
                empty_streak = 0
        buf = self._chunks[0] if len(self._chunks) == 1 else ZW.pad_cat(self._chunks)
        out = {kk: v[:k] for kk, v in buf.items()}
        rem_len = int(len(buf["W"])) - k
        if rem_len > 0:
            self._chunks = [{kk: v[k:] for kk, v in buf.items()}]
            self._buf_len = rem_len
        else:
            self._chunks = []
            self._buf_len = 0
        return out


def _attach_zp_columns(tab: dict, wi: int, w: dict, mean_w: float | None, plan: dict, rng: np.random.Generator) -> dict:
    """Attach zp_world, zp_dial, zp_sel, zp_w, zp_smode, zp_sfac, zp_scell + GiBUU weight replication."""

    n = len(tab["W"])
    nd = int(plan["ndial"])
    cap = float(plan.get("cap", 10.0))
    sel_val = 1 if w.get("selection", "incl") == "cc" else 0
    tab = dict(tab)
    tab["zp_world"] = torch.full((n,), wi, dtype=torch.int64)
    tab["zp_sel"] = torch.full((n,), sel_val, dtype=torch.int64)
    if w["source"]["kind"] == "h5_dial":
        tab["zp_dial"] = tab.pop("zp_dial_row")
        tab["zp_w"] = tab.pop("zp_w_row")
        raw = None
    else:
        tab["zp_dial"] = torch.zeros(n, 1, nd, dtype=torch.float32)
        raw = tab.get("zp_raw_weight", tab["weight"]).double()
        if w.get("weights") == "raw" and mean_w:
            r = (raw / mean_w).numpy()
            # Stochastic replication for rows exceeding weight cap (preserves total weight mass in expectation!).
            q = r / cap
            ncp = np.where(r > cap, np.floor(q) + (rng.random(len(q)) < (q - np.floor(q))), 1).astype(np.int64)
            if bool((ncp > 1).any()):
                rep_idx = torch.as_tensor(np.repeat(np.arange(n), ncp), dtype=torch.long)
                tab = {kk: (v[rep_idx] if torch.is_tensor(v) and v.ndim and v.shape[0] == n else v) for kk, v in tab.items()}
                w_rep = np.repeat(np.where(r > cap, cap, r), ncp)
                tab["zp_w"] = torch.as_tensor(w_rep, dtype=torch.float64)
                n = len(rep_idx)
                raw = tab.get("zp_raw_weight", tab["weight"]).double()
            else:
                tab["zp_w"] = torch.as_tensor(np.minimum(r, cap), dtype=torch.float64)
        else:
            tab["zp_w"] = torch.ones(n, dtype=torch.float64)

    st = w["s_term"]
    sm, sf, sc = ST.row_columns(st, tab["initial_p4"][:, 0, 0].double().numpy(), tab["zp_E0"].numpy())
    if sf is None:
        if st["mode"] == "stock":
            sf = torch.ones(n, dtype=torch.float64)
        elif st["mode"] == "off":
            sf = torch.zeros(n, dtype=torch.float64)
        elif st["mode"] == "weighted":
            if w.get("weights") == "raw":
                sf = torch.ones(n, dtype=torch.float64)
            else:
                assert raw is not None and mean_w
                sf = (raw / mean_w).clamp_max(cap)
        else:
            raise ValueError(st["mode"])
    tab["zp_smode"] = sm
    tab["zp_sfac"] = sf
    tab["zp_scell"] = sc
    tab.pop("zp_raw_weight", None)
    return tab


def _save_ragged_and_parser_input(tab: dict, out_pt: Path, parser_pt: Path, ucat: dict, meta: dict):
    """Save ragged training shard + parser_inputs copy (with format_marker for null/light residuals)."""
    rag = to_ragged(tab)
    # Preserve physical classes directly in shard (no proxy loss!) + keep proxy copy for parser_inputs.
    rag["meta"] = meta
    tmp = out_pt.with_suffix(".pt.partial")
    torch.save(rag, tmp)
    tmp.replace(out_pt)

    # Parser input copy: map open classes to proxy_class and stamp format marker on null/light residuals.
    p_rag = {k: (v.clone() if k == "classes" else v) for k, v in rag.items() if k != "meta"}
    c_long = p_rag["classes"].long()
    p_cls = ucat["proxy_class"][c_long].to(p_rag["classes"].dtype)
    ends = p_rag["off"][1:] - 1
    needs_marker = ucat["pdg"][p_cls[ends].long()].abs() < 1_000_000_000
    p_cls[ends[needs_marker]] = int(ucat["azcls"][40, 18].item())
    p_rag["classes"] = p_cls
    ptmp = parser_pt.with_suffix(".pt.partial")
    torch.save(p_rag, ptmp)
    ptmp.replace(parser_pt)


def build_channel_shards(
    plan: dict,
    outdir: str | Path,
    channel: str,
    *,
    split: str = "train",
    shard_range: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build all mixed-generator shards for one physical channel.

    Uses globally unique shard filenames `ar_mix_{channel}_{split}_{k:04d}.pt` in flat
    `shards/` and `parser_inputs/` directories so `zp.prod65_mixed` parses all channels
    and splits in one pass into `parse/parse61/` and `parse/s0p/`.
    """

    outdir = Path(outdir)
    ch_dir = outdir / "shards"
    p_dir = outdir / "parser_inputs"
    parse_dir = outdir / "parse"
    ch_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)
    parse_dir.mkdir(parents=True, exist_ok=True)

    ucat = build_unified_open_catalog()
    proxy_path = parse_dir / "proxy_class.pt"
    if not proxy_path.exists():
        ptmp = parse_dir / f"proxy_class.{os.getpid()}.partial"
        torch.save(ucat["proxy_class"].long(), ptmp)
        ptmp.replace(proxy_path)

    ch_info = plan["channels"][channel]
    ch_worlds = [(wi, w) for wi, w in enumerate(plan["worlds"]) if w["channel"] == channel]

    # For validation split, include held-out worlds too (at equal share) so we track zero-shot held-out NLL!
    if split == "val":
        active = ch_worlds
        n_shards = 1
        rps = int(ch_info["val_rows"])
        shares = np.ones(len(active), dtype=np.float64) / max(len(active), 1)
    else:
        active = [(wi, w) for wi, w in ch_worlds if not w.get("held_out") and float(w["share"]) > 0.0]
        n_shards = int(ch_info["shards"])
        rps = int(ch_info["rows_per_shard"])
        shares = np.array([w["share"] for _, w in active], dtype=np.float64)
        shares = shares / shares.sum()

    first, last = shard_range if shard_range is not None else (0, n_shards - 1)
    sources = [
        (wi, w, MultiChanWorldSource(wi, w, plan, ucat, split=split, shard_offset=first, num_shards=n_shards))
        for wi, w in active
    ]
    counts = np.floor(rps * shares).astype(int)
    counts[0] += rps - int(counts.sum())

    built = []
    for k in range(first, last + 1):
        stem = f"ar_mix_{channel}_{split}_{k:04d}"
        out_pt = ch_dir / f"{stem}.pt"
        parser_pt = p_dir / f"{stem}.pt"
        if out_pt.exists() and parser_pt.exists():
            continue
        t0 = time.time()
        rng = np.random.default_rng(int(plan["seed"]) + 1009 * k + ((zlib.crc32(str(channel).encode("utf-8")) & 0xFFFFFFFF) % 9973))
        parts, w_rows = [], {}
        for (wi, w, src), cnt in zip(sources, counts):
            if int(cnt) <= 0:
                continue
            tab = src.take(int(cnt))
            tab = _attach_zp_columns(tab, wi, w, src.mean_w, plan, rng)
            parts.append(tab)
            w_rows[w["tag"]] = int(len(tab["W"]))
        full = ZW.pad_cat(parts)
        # Shuffle rows inside the shard so every contiguous 1024-row microbatch is generator-mixed!
        n_tot = len(full["W"])
        perm = torch.from_numpy(rng.permutation(n_tot))
        full = {kk: (v[perm] if torch.is_tensor(v) and v.ndim and v.shape[0] == n_tot else v) for kk, v in full.items()}
        meta = dict(
            contract=plan["contract"],
            channel=channel,
            split=split,
            shard=k,
            rows=int(n_tot),
            world_rows=w_rows,
            forbidden_cut=sum(src.forbidden_cut for _, _, src in sources),
            cap_out_of_scope=sum(src.cap_out_of_scope for _, _, src in sources),
            slot_cap=resolve_slot_cap(plan),
            plan_sha256=plan["plan_sha256"],
            seconds=round(time.time() - t0, 2),
        )
        _save_ragged_and_parser_input(full, out_pt, parser_pt, ucat, meta)
        built.append(meta)
    return dict(channel=channel, split=split, built=built)


def finalize_cell_weights_and_receipt(outdir: str | Path, plan: dict) -> dict[str, Any]:
    """Post-pass over all train shards: compact any sparse mono grids to exact populated Voronoi cells,
    recompute exact cell_w on every grid/grid_cc world, audit energy support, and verify m2_receipt.json."""

    outdir = Path(outdir)
    legacy_cap = plan.get("legacy_e_hi_cap")
    allow_hi = bool(plan.get("allow_high_e_beyond_9_gev", False)) or (
        (legacy_cap is not None) and (float(plan.get("e_hi", DEFAULT_E_HI)) > MAX_ALLOWED_E_HI + 1e-12)
    )
    e_lo_g, e_hi_g = _resolve_plan_energy_bounds(
        float(plan.get("e_lo", DEFAULT_E_LO)),
        float(plan.get("e_hi", DEFAULT_E_HI)),
        legacy_e_hi_cap=float(legacy_cap) if legacy_cap is not None else None,
        allow_high_e_beyond_9_gev=allow_hi,
    )
    reg = make_registry_from_plan(plan)
    worlds = reg["worlds"]
    n_worlds = len(worlds)
    world_e_hi = np.array(
        [float(w.get("e_hi_w", DEFAULT_E_HI)) if w.get("e_hi_w") is not None else float(e_hi_g) for w in worlds],
        dtype=np.float64,
    )
    is_legacy_world = world_e_hi <= (MAX_ALLOWED_E_HI + 1e-12)
    is_capped_legacy_world = world_e_hi < (MAX_ALLOWED_E_HI - 1e-6)
    grid_worlds = {
        wi: w for wi, w in enumerate(worlds) if not w.get("held_out") and (w.get("s_term") or {}).get("mode") in ("grid", "grid_cc")
    }
    cell_sums = {wi: np.zeros(len(w["s_term"]["grid"]["E"]), dtype=np.float64) for wi, w in grid_worlds.items()}
    cell_cnts = {wi: np.zeros(len(w["s_term"]["grid"]["E"]), dtype=np.int64) for wi, w in grid_worlds.items()}
    world_totals = Counter()
    total_rows = 0
    forbidden_total = 0
    cap_oos_total = 0
    min_e_obs = float("inf")
    max_e_obs = float("-inf")
    rows_below_0p20 = 0
    rows_below_e_lo = 0
    rows_above_e_hi = 0
    rows_9_10_gev = 0
    legacy_rows_9_10_gev = 0
    legacy_rows_above_world_cap = 0

    for ch in plan["channels"]:
        for pt in sorted((outdir / "shards").glob(f"ar_mix_{ch}_train_*.pt")):
            d = torch.load(pt, map_location="cpu", weights_only=False)
            zw = d["zp_world"].numpy()
            zwt = d["zp_w"].double().numpy()
            sc = d["zp_scell"].numpy()
            if "initial_p4" in d:
                e_col = d["initial_p4"][:, 0, 0].double().numpy()
                if e_col.size > 0:
                    min_e_obs = min(min_e_obs, float(np.min(e_col)))
                    max_e_obs = max(max_e_obs, float(np.max(e_col)))
                    rows_below_0p20 += int(np.sum(e_col < 0.20))
                    rows_below_e_lo += int(np.sum(e_col < e_lo_g - 1e-6))
                    rows_above_e_hi += int(np.sum(e_col >= e_hi_g + 1e-6))
                    rows_9_10_gev += int(np.sum(e_col >= 9.0))
                    if n_worlds > 0:
                        valid_wi = (zw >= 0) & (zw < n_worlds)
                        zw_safe = np.clip(zw, 0, n_worlds - 1)
                        leg_m = valid_wi & is_legacy_world[zw_safe]
                        legacy_rows_9_10_gev += int(np.sum(leg_m & (e_col >= 9.0)))
                        cap_m = valid_wi & is_capped_legacy_world[zw_safe]
                        if bool(cap_m.any()):
                            legacy_rows_above_world_cap += int(
                                np.sum(cap_m & (e_col >= world_e_hi[zw_safe] + 1e-6))
                            )
            total_rows += len(zw)
            forbidden_total += int(d.get("meta", {}).get("forbidden_cut", 0))
            cap_oos_total += int(d.get("meta", {}).get("cap_out_of_scope", 0))
            u, c = np.unique(zw, return_counts=True)
            for wi, cnt in zip(u.tolist(), c.tolist()):
                world_totals[wi] += cnt
            for wi in grid_worlds:
                m = zw == wi
                if not m.any():
                    continue
                np.add.at(cell_sums[wi], sc[m], zwt[m])
                np.add.at(cell_cnts[wi], sc[m], 1)

    empty_cells = {}
    compacted_grids: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for wi, w in grid_worlds.items():
        g = w["s_term"]["grid"]
        e_arr = np.asarray(g["E"], np.float64)
        sig = np.asarray(g["sigma"], np.float64)
        sw = cell_sums[wi]
        cnt = cell_cnts[wi]
        pop = np.flatnonzero(cnt > 0)
        n_empty = int(len(cnt) - len(pop))
        w_hi_grid = min(e_hi_g, float(world_e_hi[wi])) if wi < n_worlds else e_hi_g
        if n_empty > 0 and len(pop) >= 20:
            # Compact to populated monoenergetic points with exact Voronoi midpoint edges & sigma*Delta weights!
            new_blk = ST.grid_block(
                e_arr[pop],
                sig[pop],
                g.get("sigma_source", "compacted_populated_mono_grid"),
                lo=e_lo_g,
                hi=w_hi_grid,
                n_rows=sw[pop],
            )
            new_blk["cell_w_source"] = "exact_table_counts_compacted_postpass"
            new_blk["n_cells_original"] = int(len(e_arr))
            w["s_term"]["grid"] = new_blk
            stamp_world_abs_rate_metadata(w, inspect_h5=False, default_e_lo=e_lo_g, default_e_hi=e_hi_g)
            if wi < len(plan["worlds"]):
                plan["worlds"][wi]["s_term"]["grid"] = json.loads(json.dumps(w["s_term"]["grid"]))
                stamp_world_abs_rate_metadata(
                    plan["worlds"][wi], inspect_h5=False, default_e_lo=e_lo_g, default_e_hi=e_hi_g
                )
            old_to_new = np.full(len(e_arr), -1, dtype=np.int64)
            old_to_new[pop] = np.arange(len(pop), dtype=np.int64)
            compacted_grids[wi] = (old_to_new, np.asarray(new_blk["edges"], np.float64))
        else:
            if n_empty > 0:
                empty_cells[w["tag"]] = n_empty
            ed = np.asarray(g["edges"], np.float64)
            delta = ed[1:] - ed[:-1]
            raw_cw = np.where(sw > 0, sig * delta / np.maximum(sw, 1e-300), 0.0)
            denom = float((sw * raw_cw).sum())
            n_rows_w = float(cnt.sum())
            cw = raw_cw * (n_rows_w / max(denom, 1e-300))
            g["cell_w"] = cw.tolist()
            g["cell_w_source"] = "exact_table_counts_postpass"
            if w.get("has_abs_rate"):
                stamp_world_abs_rate_metadata(w, inspect_h5=False, default_e_lo=e_lo_g, default_e_hi=e_hi_g)

    # Remap zp_scell in place on train & val shards for any compacted mono grid (atomic save, preserves parse alignment!)
    if compacted_grids:
        for pt in sorted((outdir / "shards").glob("ar_mix_*.pt")):
            d = torch.load(pt, map_location="cpu", weights_only=False)
            zw = d["zp_world"].numpy()
            sc = d["zp_scell"].numpy().copy()
            changed = False
            is_val = "_val_" in pt.name
            e_col = d["initial_p4"][:, 0, 0].double().numpy() if is_val else None
            for wi, (old_to_new, new_edges) in compacted_grids.items():
                m = zw == wi
                if not m.any():
                    continue
                if is_val:
                    sc[m] = ST.cell_of(e_col[m], new_edges)
                else:
                    remapped = old_to_new[sc[m]]
                    assert (remapped >= 0).all(), f"Unmapped cell in {pt.name} for world {wi}"
                    sc[m] = remapped
                changed = True
            if changed:
                d["zp_scell"] = torch.from_numpy(sc).to(d["zp_scell"].dtype)
                tmp = pt.with_suffix(".pt.partial")
                torch.save(d, tmp)
                tmp.replace(pt)
        plan_path = outdir / "plan.json"
        if plan_path.exists():
            plan_path.write_text(json.dumps(plan, indent=1) + "\n")

    (outdir / "worlds.json").write_text(json.dumps(reg, indent=1) + "\n")
    if allow_hi:
        energy_ok = (
            (legacy_rows_9_10_gev == 0)
            and (legacy_rows_above_world_cap == 0)
            and (rows_below_e_lo == 0)
            and (rows_above_e_hi == 0)
        )
    else:
        energy_ok = (
            (rows_9_10_gev == 0)
            and (legacy_rows_9_10_gev == 0)
            and (legacy_rows_above_world_cap == 0)
            and (rows_below_e_lo == 0)
            and (rows_above_e_hi == 0)
        )
    status = "PASS" if (len(empty_cells) == 0 and energy_ok) else ("FAIL_EMPTY_CELLS" if empty_cells else "FAIL_ENERGY_SUPPORT")
    receipt = dict(
        status=status,
        campaign_profile=plan.get("campaign_profile", "v1"),
        e_lo=e_lo_g,
        e_hi=e_hi_g,
        energy_support=dict(e_lo=e_lo_g, e_hi=e_hi_g),
        allow_high_e_beyond_9_gev=bool(allow_hi),
        legacy_e_hi_cap=float(legacy_cap) if legacy_cap is not None else None,
        total_rows=int(total_rows),
        min_e_gev=round(min_e_obs, 6) if math.isfinite(min_e_obs) else None,
        max_e_gev=round(max_e_obs, 6) if math.isfinite(max_e_obs) else None,
        rows_below_0p20=int(rows_below_0p20),
        rows_below_e_lo=int(rows_below_e_lo),
        rows_above_e_hi=int(rows_above_e_hi),
        rows_9_10_gev=int(rows_9_10_gev),
        legacy_rows_9_10_gev=int(legacy_rows_9_10_gev),
        legacy_rows_above_world_cap=int(legacy_rows_above_world_cap),
        forbidden_cut=int(forbidden_total),
        cap_out_of_scope=int(cap_oos_total),
        slot_cap=resolve_slot_cap(plan),
        compacted_grid_worlds=int(len(compacted_grids)),
        empty_cells=empty_cells,
        world_rows={worlds[wi]["tag"]: int(cnt) for wi, cnt in sorted(world_totals.items())},
    )
    (outdir / "m2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


