#!/usr/bin/env python3
"""131k-per-(channel, generator) full-matrix physics validation for multi-channel M2.

Split GPU-generation / CPU-report architecture (following run-physics-validation):
  Stage 1 (`--stage generate`):
    Runs in parallel across N GPUs (e.g. 4xA100 via 4 worker processes sharing a
    dynamic lock-free directory claim queue across all 133 active (channel, generator)
    pairs, prioritizing the 6 headline validation channels first).
    For each pair:
      - Streams up to `--n-events` (default 131,072) unique held-out rows from the
        exact source H5v2 `val` split (overflowing into strictly held-out `test` only
        for sparse free-proton compound-target pairs; zero duplicate rows, zero train
        leakage), weighted/harmonised identically to `m2_multichan.builder`.
      - Samples exact fresh events using native `C.sample + MultiKinematicsContext +
        K91.sample` (EMA weights, T=1.0, TF32 off, FP64 kinematics).
      - For CC-only generators (`selection == "cc"`, i.e. GiBUU/default): records
        the first-attempt inclusive `P(CC)` gauge-anchor check AND applies exact
        context-preserving CC rejection resampling on `C.sample` (resampling NC
        compositions at the identical incoming `E_nu` before running `K.sample` once)
        so truth and generated are exact 1:1 conditional `p(x | CC, E_nu)` draws.
      - Audits all 11 physical invariants (`valid_frac`, 4-momentum lab/CM closure,
        on-shell residual, charge/baryon/lepton ledger conservation).
      - Converts both truth and generated lab-frame events through the standard
        `nutmeg.evaluation.physics_validation.observables_from_arrays()`
        contract (peeling off nuclear remnant slots into `remnant_*` kwargs) and
        atomically writes `truth_observables.npz`, `generated_observables.npz`, and
        `invariants.json` under `<out-dir>/pairs/<channel>/<gen_slug>/`.

  Stage 2 (`--stage report`):
    Runs on a multi-core CPU node (no GPU needed) across all generated pairs in
    parallel, invoking the standard `nutmeg.evaluation.physics_validation`
    suite (`compute_metrics`, `write_plots(plot_detail="full")`,
    `write_master_plot_pdf`, `write_summary`) for EVERY `(channel, generator)` pair,
    producing `metrics.json`, `summary.md`, `plot_data/manifest.csv`, `plots/**/*.png`,
    and `master_plots.pdf` per pair.

  Stage 3 (`--stage summarize`, also runs automatically at the end of `--stage report`):
    Aggregates all pairs into `<out-dir>/summary/`:
      - `summary_matrix.json` & `summary_matrix.csv`
      - `plots/00_executive_scorecard.png` .. `plots/06_invariants_audit.png`
      - `summary_plots.pdf`
      - `plot_data/manifest.csv` + per-heatmap CSV sidecars
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _import_repo_physics_validation():
    """Import the active repo's `nutmeg.evaluation.physics_validation`.

    Legacy `test21c_brc_stage_a_gpu/common.py` asserts that `nutmeg.__file__`
    points at its own frozen checkout when loading the M2 model stack. Prepending
    `_REPO_ROOT / "nutmeg"` to `nutmeg.__path__` after model load lets
    `nutmeg.evaluation.*` and `nutmeg.plotting.*` resolve from the
    active repo without disturbing `test21c`'s `__file__` assertion or model imports.
    """
    repo_pkg_dir = str(_REPO_ROOT / "nutmeg")
    repo_root_str = str(_REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    import nutmeg as _gsv

    if hasattr(_gsv, "__path__") and repo_pkg_dir not in _gsv.__path__:
        _gsv.__path__.insert(0, repo_pkg_dir)
    # Clear stale subpackage entries if anything previously imported them from test21c
    for mod_name in list(sys.modules):
        if mod_name.startswith(("nutmeg.evaluation", "nutmeg.plotting")):
            mod = sys.modules.get(mod_name)
            mod_file = getattr(mod, "__file__", "") or ""
            if mod_file and not mod_file.startswith(repo_pkg_dir):
                del sys.modules[mod_name]

    import nutmeg.evaluation.physics_validation as pv

    return pv


HEADLINE_CHANNELS = [
    "nu14_Ar40",
    "nu-14_Ar40",
    "nu12_Ar40",
    "nu14_C12",
    "nu-12_O16",
    "nu14_p",
]


def _slug(gen_label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", gen_label).strip("_")


def _discover_pairs(plan: dict, channels_filter: set[str] | None = None, gens_filter: set[str] | None = None) -> list[dict[str, Any]]:
    """Build ordered list of active non-dial (channel, generator) pairs from plan.json."""
    by_cg: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    for wi, w in enumerate(plan["worlds"]):
        if w.get("held_out", False) or w.get("dial_world", False):
            continue
        ch = str(w["channel"])
        gen = f"{w['name']}/{w['tune']}"
        if channels_filter and ch not in channels_filter:
            continue
        if gens_filter and gen not in gens_filter:
            continue
        by_cg[(ch, gen)].append((wi, w))

    all_channels = sorted({c for (c, _) in by_cg})
    ordered_channels = [c for c in HEADLINE_CHANNELS if c in all_channels] + [c for c in all_channels if c not in HEADLINE_CHANNELS]

    pairs: list[dict[str, Any]] = []
    for ch in ordered_channels:
        gens = sorted(g for (c, g) in by_cg if c == ch)
        for gen in gens:
            ws = by_cg[(ch, gen)]
            sel = "cc" if all(w.get("selection", "incl") == "cc" for _, w in ws) else "incl"
            pairs.append(
                dict(
                    channel=ch,
                    generator=gen,
                    gen_slug=_slug(gen),
                    selection=sel,
                    worlds=ws,
                )
            )
    return pairs


def _take_unique_rows_from_source(src, target_k: int) -> tuple[dict | None, int]:
    """Take up to target_k unique rows from one MultiChanWorldSource without wrapping (pass_ == 0)."""
    from zp import worlds as ZW

    if target_k <= 0:
        return None, 0

    # Pull windows until buffer >= target_k OR we exhaust all windows once (pos == len(pairs))
    while src._buf_len < target_k and src.pos < len(src.pairs):
        # Directly call _fill() only while pass_ == 0 and pos < len(pairs)
        src._fill()

    n_avail = min(int(src._buf_len), int(target_k))
    if n_avail <= 0:
        return None, 0
    buf = src._chunks[0] if len(src._chunks) == 1 else ZW.pad_cat(src._chunks)
    out = {kk: v[:n_avail] for kk, v in buf.items()}
    rem = int(len(buf["W"])) - n_avail
    if rem > 0:
        src._chunks = [{kk: v[n_avail:] for kk, v in buf.items()}]
        src._buf_len = rem
    else:
        src._chunks = []
        src._buf_len = 0
    return out, n_avail


def _attach_zp_columns_val(tab: dict, wi: int, w: dict, mean_w: float | None, plan: dict, rng: np.random.Generator) -> dict:
    """Validation-safe zp column attachment (matches builder._attach_zp_columns without training-only ST.row_columns)."""
    import torch

    n = len(tab["W"])
    nd = int(plan["ndial"])
    cap = float(plan.get("cap", 10.0))
    sel_val = 1 if w.get("selection", "incl") == "cc" else 0
    tab = dict(tab)
    tab["zp_world"] = torch.full((n,), wi, dtype=torch.int64)
    tab["zp_sel"] = torch.full((n,), sel_val, dtype=torch.int64)
    tab["zp_dial"] = torch.zeros(n, 1, nd, dtype=torch.float32)
    raw = tab.get("zp_raw_weight", tab["weight"]).double()
    if w.get("weights") == "raw" and mean_w:
        r = (raw / mean_w).numpy()
        q = r / cap
        ncp = np.where(r > cap, np.floor(q) + (rng.random(len(q)) < (q - np.floor(q))), 1).astype(np.int64)
        if bool((ncp > 1).any()):
            rep_idx = torch.as_tensor(np.repeat(np.arange(n), ncp), dtype=torch.long)
            tab = {kk: (v[rep_idx] if torch.is_tensor(v) and v.ndim and v.shape[0] == n else v) for kk, v in tab.items()}
            w_rep = np.repeat(np.where(r > cap, cap, r), ncp)
            tab["zp_w"] = torch.as_tensor(w_rep, dtype=torch.float64)
        else:
            tab["zp_w"] = torch.as_tensor(np.minimum(r, cap), dtype=torch.float64)
    else:
        tab["zp_w"] = torch.ones(n, dtype=torch.float64)
    tab.pop("zp_raw_weight", None)
    return tab


def _load_heldout_rows_for_pair(
    pair: dict[str, Any],
    plan: dict,
    ucat: dict,
    n_target: int,
    seed: int,
) -> tuple[dict, dict[str, Any]]:
    """Stream up to n_target unique held-out rows for one (channel, generator) pair."""
    import torch
    from zp import worlds as ZW

    from nutmeg.m2.builder import MultiChanWorldSource

    ws = pair["worlds"]
    shares = np.array([max(float(w.get("share", 1.0)), 1e-12) for _, w in ws], dtype=np.float64)
    shares = shares / shares.sum()
    quotas = np.floor(shares * n_target).astype(np.int64)
    rem = int(n_target - int(quotas.sum()))
    if rem > 0:
        order = np.argsort(-(shares * n_target - quotas))
        for idx in order[:rem]:
            quotas[int(idx)] += 1

    rng = np.random.default_rng(int(seed))
    parts: list[dict] = []
    provenance: list[dict[str, Any]] = []

    for (wi, w), q_n in zip(ws, quotas.tolist()):
        if q_n <= 0:
            continue
        is_weighted = w.get("weights") == "raw"
        # For weighted worlds (GiBUU), raw replication with mean ~1.0 preserves expected count;
        # request 1.08x raw rows and trim to exact q_n after replication so final count == q_n.
        raw_need = int(math.ceil(q_n * 1.12)) if is_weighted else q_n

        w_parts = []
        got_val = 0
        got_test = 0

        try:
            src_val = MultiChanWorldSource(wi, w, plan, ucat, split="val", shard_offset=0, num_shards=1)
            # Reset pos to 0 so we traverse all val windows exactly once (shuffled deterministically)
            src_val.pos = 0
            tab_v, got_val = _take_unique_rows_from_source(src_val, raw_need)
            mean_w = src_val.mean_w
            if tab_v is not None and got_val > 0:
                w_parts.append(tab_v)
        except FileNotFoundError:
            mean_w = None

        shortfall = raw_need - got_val
        if shortfall > 0:
            try:
                src_test = MultiChanWorldSource(wi, w, plan, ucat, split="test", shard_offset=0, num_shards=1)
                src_test.pos = 0
                if mean_w is None:
                    mean_w = src_test.mean_w
                tab_t, got_test = _take_unique_rows_from_source(src_test, shortfall)
                if tab_t is not None and got_test > 0:
                    w_parts.append(tab_t)
            except FileNotFoundError:
                pass

        if not w_parts:
            continue
        tab = w_parts[0] if len(w_parts) == 1 else ZW.pad_cat(w_parts)
        # Filter mono-grid worlds strictly to their trained grid support [lo, hi) before validation
        st_cfg = w.get("s_term") or {}
        if st_cfg.get("mode") in ("grid", "grid_cc") and isinstance(st_cfg.get("grid"), dict):
            sup = st_cfg["grid"].get("support")
            if sup and len(sup) == 2:
                e_col = tab["zp_E0"].double() if "zp_E0" in tab else tab["initial_p4"][:, 0, 0].double()
                in_sup = (e_col >= float(sup[0])) & (e_col < float(sup[1]))
                if not bool(in_sup.all()):
                    keep_idx = in_sup.nonzero().flatten()
                    if len(keep_idx) == 0:
                        continue
                    n_pre = int(len(tab["W"]))
                    tab = {kk: vv[keep_idx] for kk, vv in tab.items() if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == n_pre}
        tab = _attach_zp_columns_val(tab, wi, w, mean_w, plan, rng)
        n_after = int(len(tab["W"]))
        if n_after > q_n:
            perm = torch.from_numpy(rng.permutation(n_after)[:q_n].astype(np.int64))
            tab = {kk: vv[perm] for kk, vv in tab.items() if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == n_after}
        parts.append(tab)
        provenance.append(
            dict(
                world_tag=w["tag"],
                wi=wi,
                quota=q_n,
                raw_val=got_val,
                raw_test=got_test,
                final_rows=int(len(tab["W"])),
            )
        )

    if not parts:
        raise RuntimeError(f"Zero held-out rows loaded for {pair['channel']} / {pair['generator']}")

    merged = parts[0] if len(parts) == 1 else ZW.pad_cat(parts)
    # Shuffle merged rows so mono/exp worlds are evenly interleaved across sampling chunks
    n_tot = int(len(merged["W"]))
    perm = torch.from_numpy(rng.permutation(n_tot).astype(np.int64))
    merged = {kk: vv[perm] for kk, vv in merged.items() if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == n_tot}
    meta = dict(
        n_loaded=n_tot,
        n_target=n_target,
        worlds=provenance,
        used_test_overflow=any(p["raw_test"] > 0 for p in provenance),
    )
    return merged, meta


def _m2_events_to_pv_observables(
    p4_lab: np.ndarray,
    pdg: np.ndarray,
    slot_mask: np.ndarray,
    initial_p4: np.ndarray,
    *,
    proj_pdg: int,
    tgt_pdg: int,
    is_free_target: bool,
    nuc_ref_map: dict[int, float],
    valid_closure: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Convert lab-frame M2 events into the standard physics_validation.observables_from_arrays() table."""
    pv = _import_repo_physics_validation()
    _fine_structure_enabled = pv._fine_structure_enabled
    observables_from_arrays = pv.observables_from_arrays

    N, M, _ = p4_lab.shape
    initial_pdg = np.empty((N, 2), dtype=np.int64)
    initial_pdg[:, 0] = int(proj_pdg)
    initial_pdg[:, 1] = int(tgt_pdg)
    initial_mask = np.ones((N, 2), dtype=bool)

    final_pdg = np.asarray(pdg, dtype=np.int64).copy()
    final_p4 = np.asarray(p4_lab, dtype=np.float64).copy()
    final_mask = np.asarray(slot_mask, dtype=bool).copy()

    remnant_present = np.zeros(N, dtype=bool)
    remnant_A = np.zeros(N, dtype=np.float64)
    remnant_Z = np.zeros(N, dtype=np.float64)
    remnant_N = np.zeros(N, dtype=np.float64)
    remnant_ground_mass = np.zeros(N, dtype=np.float64)
    remnant_p4 = np.zeros((N, 4), dtype=np.float64)
    remnant_excitation = np.zeros(N, dtype=np.float64)
    remnant_valid_AZ = np.zeros(N, dtype=bool)
    remnant_valid_closure = np.ones(N, dtype=bool) if valid_closure is None else np.asarray(valid_closure, dtype=bool)

    if not is_free_target and N > 0:
        n_active = final_mask.sum(axis=1)
        last_idx = np.clip(n_active - 1, 0, max(M - 1, 0))
        ar = np.arange(N)
        last_pdg = np.where(n_active > 0, final_pdg[ar, last_idx], 0)
        is_rem = (n_active > 0) & (last_pdg >= 1000000000)
        if np.any(is_rem):
            ri = np.nonzero(is_rem)[0]
            li = last_idx[ri]
            rpdg = last_pdg[ri]
            rp4 = final_p4[ri, li]
            rz = ((rpdg // 10000) % 1000).astype(np.float64)
            ra = ((rpdg // 10) % 1000).astype(np.float64)
            rn = ra - rz
            rm_g = np.array([nuc_ref_map.get(int(code), 0.0) for code in rpdg], dtype=np.float64)
            rm2 = rp4[:, 0] ** 2 - (rp4[:, 1] ** 2 + rp4[:, 2] ** 2 + rp4[:, 3] ** 2)
            rm_inv = np.sqrt(np.maximum(rm2, 0.0))

            remnant_present[ri] = True
            remnant_Z[ri] = rz
            remnant_A[ri] = ra
            remnant_N[ri] = rn
            remnant_ground_mass[ri] = rm_g
            remnant_p4[ri] = rp4
            remnant_excitation[ri] = rm_inv - rm_g
            remnant_valid_AZ[ri] = True

            # Remove remnant from visible final_pdg/final_p4/final_mask
            final_mask[ri, li] = False
            final_pdg[ri, li] = 0
            final_p4[ri, li] = 0.0

    obs = observables_from_arrays(
        initial_pdg=initial_pdg,
        initial_p4=np.asarray(initial_p4, dtype=np.float64),
        initial_mask=initial_mask,
        final_pdg=final_pdg,
        final_p4=final_p4,
        final_mask=final_mask,
        remnant_present=remnant_present,
        remnant_A=remnant_A,
        remnant_Z=remnant_Z,
        remnant_N=remnant_N,
        remnant_ground_mass=remnant_ground_mass,
        remnant_p4=remnant_p4,
        remnant_excitation=remnant_excitation,
        remnant_valid_AZ=remnant_valid_AZ,
        remnant_valid_closure=remnant_valid_closure,
        fine_structure=_fine_structure_enabled(),
    )
    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float32).reshape(-1)
        if sw.size != N:
            raise ValueError(f"sample_weights length mismatch: got {sw.size}, expected {N}")
        obs["sample_weight"] = sw
    else:
        obs["sample_weight"] = np.ones(N, dtype=np.float32)
    return obs


def _concat_obs_tables(tables: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if len(tables) == 1:
        return tables[0]
    keys = list(tables[0].keys())
    return {k: np.concatenate([t[k] for t in tables], axis=0) for k in keys if all(k in t for t in tables)}


def _save_obs_npz_atomic(path: Path, table: dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(".tmp.npz")
    compact = {}
    for k, v in table.items():
        arr = np.asarray(v)
        # Preserve float64 for residual/closure fields; float32 elsewhere keeps disk compact & fast
        if arr.dtype == np.float64 and "residual" not in k and "closure" not in k:
            arr = arr.astype(np.float32)
        compact[k] = arr
    np.savez(tmp, **compact)
    os.replace(tmp, path)


def _sample_chunk_with_optional_cc_rejection(
    c,
    k,
    context,
    zmap,
    k_trainer,
    ucat: dict,
    channel: str,
    rows_cpu: dict,
    device,
    seed: int,
    *,
    cc_only_reject: bool = False,
    max_cc_tries: int = 20,
) -> dict[str, Any]:
    """Sample one chunk; if cc_only_reject=True, apply exact context-preserving CC rejection in C.sample."""
    import topo76
    import torch
    from eval24 import to_lab
    from night_draws.support import signed_mass_margin

    from nutmeg.m2.channels import CHANNELS, cc_lepton_pdg
    from nutmeg.m2.kinematics import (
        build_sampled_rows_multichan as _build_sampled_rows_multichan,
    )
    from nutmeg.m2.kinematics import pack_k_encoded, set_lepton_chart
    from nutmeg.m2.trainer import _to_device

    proj, _ = CHANNELS[channel]
    cc_lep = int(cc_lepton_pdg(proj))
    pdg_tbl = ucat["pdg"].to(device).long()

    rows_d = _to_device(rows_cpu, device)
    B = int(len(rows_d["W"]))
    tbl = c.reactions[channel]
    init_d = topo76.init_features(rows_d)
    for kk in ("zp_world", "zp_dial", "zp_free"):
        if kk in rows_d:
            init_d[kk] = rows_d[kk]

    gen = torch.Generator(device=device).manual_seed(int(seed))
    with c.reaction(channel):
        top = c.sample(init_d, gen, free_s=False)

    # Measure first-attempt inclusive CC fraction (before any CC rejection!)
    c_dead_first = top["dead"].bool()
    cls_first = top["classes"].to(device).long().clamp_min(0)
    n_first = top["n"].to(device).long()
    ar_c = torch.arange(cls_first.shape[1], device=device)[None]
    sm_first = ar_c < n_first[:, None]
    is_cc_first = (~c_dead_first) & ((pdg_tbl[cls_first] == cc_lep) & sm_first).any(dim=1)
    n_first_live = int((~c_dead_first).sum().item())
    n_first_cc = int(is_cc_first.sum().item())

    cc_attempts_total = B
    cc_unresolved = 0
    if cc_only_reject:
        accepted = is_cc_first.clone()
        for attempt in range(1, int(max_cc_tries)):
            need = (~accepted).nonzero().flatten()
            if len(need) == 0:
                break
            cc_attempts_total += int(len(need))
            sub_init = {kk: vv[need] for kk, vv in init_d.items() if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == B}
            sub_gen = torch.Generator(device=device).manual_seed(int(seed) + 100003 * attempt)
            with c.reaction(channel):
                sub_top = c.sample(sub_init, sub_gen, free_s=False)
            sub_dead = sub_top["dead"].bool()
            sub_cls = sub_top["classes"].to(device).long().clamp_min(0)
            sub_n = sub_top["n"].to(device).long()
            sub_sm = torch.arange(sub_cls.shape[1], device=device)[None] < sub_n[:, None]
            sub_is_cc = (~sub_dead) & ((pdg_tbl[sub_cls] == cc_lep) & sub_sm).any(dim=1)
            hit_local = sub_is_cc.nonzero().flatten()
            if len(hit_local) > 0:
                hit_global = need[hit_local]
                for tk in top:
                    if torch.is_tensor(top[tk]) and top[tk].ndim >= 1 and len(top[tk]) == B:
                        v_src = sub_top[tk][hit_local].to(top[tk].device)
                        if top[tk].ndim == 2 and v_src.shape[1] != top[tk].shape[1]:
                            # Align width if different
                            w_max = max(top[tk].shape[1], v_src.shape[1])
                            if top[tk].shape[1] < w_max:
                                pad = torch.zeros(B, w_max - top[tk].shape[1], dtype=top[tk].dtype, device=top[tk].device)
                                top[tk] = torch.cat([top[tk], pad], dim=1)
                            if v_src.shape[1] < w_max:
                                pad = torch.zeros(len(hit_local), w_max - v_src.shape[1], dtype=v_src.dtype, device=v_src.device)
                                v_src = torch.cat([v_src, pad], dim=1)
                        top[tk][hit_global] = v_src
                accepted[hit_global] = True
        cc_unresolved = int((~accepted).sum().item())
        live = accepted.nonzero().flatten()
        c_dead_count = int(c_dead_first.sum().item())
    else:
        c_dead_count = int(c_dead_first.sum().item())
        live = (~c_dead_first).nonzero().flatten()

    if len(live) == 0:
        return dict(
            n_total=B,
            n_c_dead=c_dead_count,
            n_k_fail=0,
            n_valid=0,
            n_first_live=n_first_live,
            n_first_cc=n_first_cc,
            cc_attempts_total=cc_attempts_total,
            cc_unresolved=cc_unresolved,
            flags={},
            valid_src=torch.empty(0, dtype=torch.long),
            p4_lab=torch.empty(0, 1, 4, dtype=torch.float64),
            pdg=torch.empty(0, 1, dtype=torch.int64),
            slot_mask=torch.empty(0, 1, dtype=torch.bool),
            initial_p4=torch.empty(0, 2, 4, dtype=torch.float64),
            lab_closure=torch.empty(0, dtype=torch.float64),
            cm_closure=torch.empty(0, dtype=torch.float64),
            on_shell_max=torch.empty(0, dtype=torch.float64),
            ledger_ok=torch.empty(0, dtype=torch.bool),
        )

    before = {kk: vv[live] for kk, vv in rows_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == B}
    created = {kk: vv[live] for kk, vv in top.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == B}
    phys_d = _build_sampled_rows_multichan(tbl, ucat, channel, before, created)

    n_slots = phys_d["slot_mask"].sum(1)
    good_n = n_slots >= 2
    if not bool(good_n.all()):
        keep_g = good_n.nonzero().flatten()
        live = live[keep_g]
        phys_d = {kk: vv[keep_g] for kk, vv in phys_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == len(n_slots)}
        n_slots = n_slots[keep_g]

    M = int(n_slots.max().item())
    slot_keys = ("classes", "slot_mask", "modes", "variable", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "p", "p_true")
    phys_m = dict(phys_d)
    for sk in slot_keys:
        if sk in phys_m and phys_m[sk].ndim >= 2 and phys_m[sk].shape[1] >= M:
            phys_m[sk] = phys_m[sk][:, :M].contiguous()

    set_lepton_chart(ucat, channel, device)
    proxy_tbl = ucat["proxy_class"].to(device).long()
    q_tbl = ucat["q"].to(device).long()

    physical_cls = phys_m["classes"].long()
    mask = phys_m["slot_mask"].bool()
    bt_proxy = dict(phys_m, classes=proxy_tbl[physical_cls].to(phys_m["classes"].dtype))
    enc = pack_k_encoded(context(channel, tbl, phys_m), phys_m, zmap)

    g = [torch.Generator(device=device).manual_seed(int(seed) + 100 + i) for i in range(3)]
    chart = k_trainer.C.chart(bt_proxy, M)
    p_cm, st = k.sample(enc, chart, g[0], g[1], gen_c63=g[2])

    b = int(len(p_cm))
    n = mask.sum(1)
    a = torch.arange(b, device=device)
    perm = st["c63_perm"].long()
    safe = perm.clamp(0, M - 1)
    placed = torch.arange(M, device=device)[None].expand(b, M)
    roster = (perm.sort(1).values == placed).all(1) & (perm[a, n - 1] == n - 1)
    roster &= ((proxy_tbl[physical_cls.gather(1, safe)] == st["c63_cls"].long()) | ~mask).all(1)

    cls = physical_cls.gather(1, safe)
    pdg = pdg_tbl[cls].masked_fill(~mask, 0)
    fixed = phys_m["fixed_mass64"].gather(1, safe).double()
    var_all = phys_m["variable"].gather(1, safe).bool()
    floor_all = phys_m["mass_lower"].gather(1, safe).double()

    remm = p_cm[a, n - 1].double()
    var_last = var_all[a, n - 1]
    floor_last = floor_all[a, n - 1]
    support = (~var_last | (signed_mass_margin(remm, floor_last) > 0)) & (remm[:, 0] > 0)

    finite = (torch.isfinite(p_cm).all(2) | ~mask).all(1)
    positive = ((p_cm[..., 0] > 0) | ~mask).all(1)
    shell_err = (p_cm[..., 0].double().square() - p_cm[..., 1:].double().square().sum(2) - fixed.square()).abs()
    shell_err = shell_err.masked_fill(~mask | var_all, 0.0)
    shell_max = shell_err.amax(1)
    on_shell = shell_max <= 2e-6

    ledger = (q_tbl[cls] * mask[..., None]).sum(1)
    expected_ledger = tbl.init_tensor.to(device)[None]
    ledger_ok = (ledger == expected_ledger).all(1)

    cm_total = p_cm.double().masked_fill(~mask[..., None], 0.0).sum(1)
    cm_res = cm_total.clone()
    cm_res[:, 0] -= phys_m["W"].double()
    cm_close = cm_res.abs().amax(1)

    p_lab = to_lab(p_cm.double(), phys_m["P"].double(), phys_m["basis"].double()).masked_fill(~mask[..., None], 0.0)
    incoming = phys_m["initial_p4"].double().sum(1)
    lab_close = (p_lab.sum(1) - incoming).abs().amax(1)
    lab_pos = ((p_lab[..., 0] > 0) | ~mask).all(1)

    flags = dict(
        native=st["fail"].bool(),
        nonfinite=~finite,
        roster=~roster,
        remnant_support=~support,
        positive_energy=~positive,
        on_shell=~on_shell,
        ledger=~ledger_ok,
        cm_closure=~(cm_close <= 1e-6),
        lab_closure=~(lab_close <= 1e-6),
        lab_positive_energy=~lab_pos,
        vm_exhausted=st["vm_exhausted"] > 0,
    )
    fail = torch.stack(tuple(flags.values())).any(0)
    valid = (~fail).nonzero().flatten()

    return dict(
        n_total=B,
        n_c_dead=c_dead_count,
        n_k_fail=int(fail.sum().item()),
        n_valid=int(len(valid)),
        n_first_live=n_first_live,
        n_first_cc=n_first_cc,
        cc_attempts_total=cc_attempts_total,
        cc_unresolved=cc_unresolved,
        flags={fk: int(fv.sum().item()) for fk, fv in flags.items()},
        valid_src=live[valid].cpu(),
        p4_lab=p_lab[valid].cpu(),
        pdg=pdg[valid].cpu(),
        slot_mask=mask[valid].cpu(),
        initial_p4=phys_m["initial_p4"][valid].double().cpu(),
        lab_closure=lab_close[valid].cpu(),
        cm_closure=cm_close[valid].cpu(),
        on_shell_max=shell_max[valid].cpu(),
        ledger_ok=ledger_ok[valid].cpu(),
    )


def resolve_validation_contract(saved_ckpt: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    """Resolve energy support, k_backbone, slot_cap, and rate_head from checkpoint contract & registry."""
    try:
        from nutmeg.m2.channels import MAX_ALLOWED_E_HI, resolve_energy_support
        from nutmeg.m2.slot_cap import resolve_slot_cap
    except ImportError:
        from nutmeg.m2.channels import MAX_ALLOWED_E_HI, resolve_energy_support
        from nutmeg.m2.slot_cap import resolve_slot_cap

    ckpt_contract = saved_ckpt.get("contract") or {}
    reg_lo, reg_hi = resolve_energy_support(registry)
    allow_hi_hint = (
        bool(ckpt_contract.get("allow_high_e_beyond_9_gev", False))
        or bool(registry.get("allow_high_e_beyond_9_gev", False))
        or (reg_hi > MAX_ALLOWED_E_HI + 1e-12)
    )
    e_lo_eff, e_hi_eff = resolve_energy_support(
        ckpt_contract,
        default_e_lo=reg_lo,
        default_e_hi=reg_hi,
        allow_high_e_beyond_9_gev=True if allow_hi_hint else None,
    )
    allow_high_e_beyond_9_gev = bool(ckpt_contract.get("allow_high_e_beyond_9_gev", False)) or (
        e_hi_eff > MAX_ALLOWED_E_HI + 1e-12
    )
    k_backbone = str(ckpt_contract.get("k_backbone", "base"))
    slot_cap = resolve_slot_cap(ckpt_contract, default=resolve_slot_cap(registry))
    model_sd = saved_ckpt.get("model") or {}
    has_rate_head = bool(ckpt_contract.get("rate_head", False)) or any(
        str(k_).startswith("composition.rate_head.") for k_ in model_sd
    )
    rate_knots = int(ckpt_contract.get("rate_knots", 5)) if has_rate_head else 5
    return dict(
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
        k_backbone=k_backbone,
        slot_cap=slot_cap,
        rate_head=has_rate_head,
        rate_knots=rate_knots,
        campaign_profile=str(ckpt_contract.get("campaign_profile", registry.get("campaign_profile", "v1"))),
    )


# --------------------------------------------------------------------------- Stage 1: GPU Generate
def run_generate(args: argparse.Namespace) -> None:
    import torch

    os.environ["SC_PARSE61"] = str(args.data_dir / "parse" / "parse61")
    os.environ["SC_PARSE65"] = str(args.data_dir / "parse" / "s0p")

    device = torch.device(f"cuda:{args.gpu_index}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from eval24 import to_lab

    from nutmeg.m2.channels import CHANNELS, build_unified_open_catalog
    from nutmeg.m2.composition import (
        load_multichan_network_state_dict,
        make_multichan_composition,
    )
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    plan = json.loads((args.data_dir / "plan.json").read_text())
    registry = json.loads((args.data_dir / "worlds.json").read_text())
    active_channels = sorted(registry["channels"].keys())

    channels_filter = {c.strip() for c in args.channels.split(",") if c.strip()} if args.channels else None
    gens_filter = {g.strip() for g in args.generators.split(",") if g.strip()} if args.generators else None
    pairs = _discover_pairs(plan, channels_filter=channels_filter, gens_filter=gens_filter)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    claims_dir = args.out_dir / "_claims"
    claims_dir.mkdir(parents=True, exist_ok=True)

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    val_contract = resolve_validation_contract(saved, registry)
    k_backbone = val_contract["k_backbone"]
    print(
        f"[rank={args.worker_id} dev={device}] Loading checkpoint {args.checkpoint} "
        f"(k_backbone={k_backbone}, slot_cap={val_contract['slot_cap']}, "
        f"E_nu=[{val_contract['e_lo']:g}, {val_contract['e_hi']:g}) GeV, "
        f"rate_head={val_contract['rate_head']}, rate_knots={val_contract['rate_knots']}) "
        f"for {len(pairs)} (channel, generator) pairs (target N={args.n_events:,d})...",
        flush=True,
    )
    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, args.seed, device)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=active_channels,
        device=device,
        seed=args.seed,
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=val_contract["rate_head"],
        rate_knots=val_contract["rate_knots"],
        e_lo=val_contract["e_lo"],
        e_hi=val_contract["e_hi"],
        slot_cap=val_contract["slot_cap"],
        allow_high_e_beyond_9_gev=val_contract["allow_high_e_beyond_9_gev"],
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=args.seed,
        device=device,
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone=k_backbone,
        slot_cap=val_contract["slot_cap"],
    )
    context = build_multichan_context(ucat, k_backbone=k_backbone).to(device)
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})

    step = int(saved["step"])
    load_multichan_network_state_dict(network, saved["model"])
    if not args.use_raw and "ema" in saved:
        ema = ParameterEMA(network, decay=float(saved["ema"].get("decay", 0.999)))
        ema.load_state_dict(saved["ema"], device)
        ema.swap_into(network)
        weight_tag = "EMA"
    else:
        weight_tag = "RAW"
    network.eval()
    k._val59 = True
    k.cmp_eps = 0.0

    pdg_tbl_np = ucat["pdg"].cpu().numpy()
    ref_tbl_np = ucat["ref"].cpu().numpy()
    nuc_ref_map = {int(pdg_tbl_np[i]): float(ref_tbl_np[i]) for i in range(len(pdg_tbl_np)) if pdg_tbl_np[i] >= 1000000000}

    done_count = 0
    for idx, pair in enumerate(pairs):
        ch = pair["channel"]
        gen = pair["generator"]
        slug = pair["gen_slug"]
        pair_dir = args.out_dir / "pairs" / ch / slug
        inv_path = pair_dir / "invariants.json"
        tr_npz = pair_dir / "truth_observables.npz"
        gn_npz = pair_dir / "generated_observables.npz"

        if inv_path.exists() and tr_npz.exists() and gn_npz.exists() and not args.overwrite:
            continue

        # Atomic lock-free claim across parallel GPU workers
        claim_path = claims_dir / f"{ch}__{slug}.claim"
        try:
            fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"worker={args.worker_id} pid={os.getpid()} dev={device}\n".encode())
            os.close(fd)
        except FileExistsError:
            continue

        t_pair = time.monotonic()
        try:
            pair_dir.mkdir(parents=True, exist_ok=True)
            pair_seed = int(args.seed) + idx * 7919
            t_load0 = time.monotonic()
            rows, load_meta = _load_heldout_rows_for_pair(pair, plan, ucat, args.n_events, pair_seed)
            t_load = time.monotonic() - t_load0
            n_rows = int(len(rows["W"]))
            proj, tgt = CHANNELS[ch]
            is_free = bool(c.reactions[ch].free)
            cc_only = pair["selection"] == "cc"

            truth_tables: list[dict[str, np.ndarray]] = []
            gen_tables: list[dict[str, np.ndarray]] = []
            tot_n = 0
            tot_c_dead = 0
            tot_k_fail = 0
            tot_valid = 0
            tot_first_live = 0
            tot_first_cc = 0
            tot_cc_attempts = 0
            tot_cc_unresolved = 0
            flag_totals: dict[str, int] = defaultdict(int)
            max_lab = 0.0
            max_cm = 0.0
            max_os = 0.0
            ledger_ok_sum = 0
            lab_closures_all: list[np.ndarray] = []
            t_sample_acc = 0.0
            t_obs_acc = 0.0

            with torch.no_grad():
                for start in range(0, n_rows, args.chunk):
                    stop = min(start + args.chunk, n_rows)
                    sub = {
                        kk: vv[start:stop]
                        for kk, vv in rows.items()
                        if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == n_rows
                    }
                    # Truth lab-frame observables for this chunk
                    t_o0 = time.monotonic()
                    p_cm_t = sub["p"].double()
                    sm_t = sub["slot_mask"].bool()
                    cls_t = sub["classes"].long().clamp(0, len(pdg_tbl_np) - 1)
                    pdg_t = torch.from_numpy(pdg_tbl_np)[cls_t].masked_fill(~sm_t, 0)
                    p_lab_t = to_lab(p_cm_t, sub["P"].double(), sub["basis"].double()).masked_fill(~sm_t[..., None], 0.0)
                    sw_t = sub["zp_w"].double().numpy() if "zp_w" in sub else None
                    truth_tables.append(
                        _m2_events_to_pv_observables(
                            p_lab_t.numpy(),
                            pdg_t.numpy(),
                            sm_t.numpy(),
                            sub["initial_p4"].double().numpy(),
                            proj_pdg=proj,
                            tgt_pdg=tgt,
                            is_free_target=is_free,
                            nuc_ref_map=nuc_ref_map,
                            sample_weights=sw_t,
                        )
                    )
                    t_obs_acc += time.monotonic() - t_o0

                    # Sample generated chunk on GPU
                    t_s0 = time.monotonic()
                    res = _sample_chunk_with_optional_cc_rejection(
                        c,
                        k,
                        context,
                        zmap,
                        k_trainer,
                        ucat,
                        ch,
                        sub,
                        device,
                        seed=pair_seed + start,
                        cc_only_reject=cc_only,
                        max_cc_tries=args.max_cc_tries,
                    )
                    t_sample_acc += time.monotonic() - t_s0
                    tot_n += res["n_total"]
                    tot_c_dead += res["n_c_dead"]
                    tot_k_fail += res["n_k_fail"]
                    tot_valid += res["n_valid"]
                    tot_first_live += res["n_first_live"]
                    tot_first_cc += res["n_first_cc"]
                    tot_cc_attempts += res["cc_attempts_total"]
                    tot_cc_unresolved += res["cc_unresolved"]
                    for fk, fv in res["flags"].items():
                        flag_totals[fk] += int(fv)
                    if res["n_valid"] > 0:
                        t_o1 = time.monotonic()
                        lc = res["lab_closure"].numpy()
                        cc_ = res["cm_closure"].numpy()
                        os_ = res["on_shell_max"].numpy()
                        max_lab = max(max_lab, float(lc.max()))
                        max_cm = max(max_cm, float(cc_.max()))
                        max_os = max(max_os, float(os_.max()))
                        ledger_ok_sum += int(res["ledger_ok"].sum().item())
                        lab_closures_all.append(lc)
                        sw_g = (
                            sub["zp_w"][res["valid_src"]].double().numpy()
                            if "zp_w" in sub
                            else None
                        )
                        gen_tables.append(
                            _m2_events_to_pv_observables(
                                res["p4_lab"].numpy(),
                                res["pdg"].numpy(),
                                res["slot_mask"].numpy(),
                                res["initial_p4"].numpy(),
                                proj_pdg=proj,
                                tgt_pdg=tgt,
                                is_free_target=is_free,
                                nuc_ref_map=nuc_ref_map,
                                valid_closure=(lc <= 1e-6),
                                sample_weights=sw_g,
                            )
                        )
                        t_obs_acc += time.monotonic() - t_o1

            truth_obs = _concat_obs_tables(truth_tables)
            gen_obs = _concat_obs_tables(gen_tables)
            _save_obs_npz_atomic(tr_npz, truth_obs)
            _save_obs_npz_atomic(gn_npz, gen_obs)

            lc_cat = np.concatenate(lab_closures_all) if lab_closures_all else np.zeros(1)
            elapsed = time.monotonic() - t_pair
            inv = dict(
                channel=ch,
                generator=gen,
                gen_slug=slug,
                selection=pair["selection"],
                cc_only_rejection=cc_only,
                checkpoint=str(args.checkpoint),
                step=step,
                weights=weight_tag,
                temperature=1.0,
                e_lo_gev=val_contract["e_lo"],
                e_hi_gev=val_contract["e_hi"],
                allow_high_e_beyond_9_gev=val_contract["allow_high_e_beyond_9_gev"],
                slot_cap=val_contract["slot_cap"],
                rate_head=val_contract["rate_head"],
                rate_knots=val_contract["rate_knots"],
                n_truth=int(n_rows),
                n_gen_total=int(tot_n),
                n_valid=int(tot_valid),
                valid_frac=float(tot_valid / max(tot_n, 1)),
                n_c_dead=int(tot_c_dead),
                n_k_fail=int(tot_k_fail),
                flags=dict(flag_totals),
                max_lab_closure_GeV=float(max_lab),
                p99_lab_closure_GeV=float(np.quantile(lc_cat, 0.99)),
                max_cm_closure_GeV=float(max_cm),
                max_on_shell_GeV2=float(max_os),
                ledger_exact_frac=float(ledger_ok_sum / max(tot_valid, 1)),
                inclusive_cc_frac_first_attempt=float(tot_first_cc / max(tot_first_live, 1)),
                cc_rejection_attempts_total=int(tot_cc_attempts),
                cc_rejection_acceptance_rate=float(tot_valid / max(tot_cc_attempts, 1)),
                cc_rejection_unresolved=int(tot_cc_unresolved),
                load_meta=load_meta,
                elapsed_s=round(elapsed, 2),
                t_load_s=round(t_load, 2),
                t_sample_s=round(t_sample_acc, 2),
                t_obs_s=round(t_obs_acc, 2),
                events_per_s=round(n_rows / max(elapsed, 1e-6), 1),
                worker_id=int(args.worker_id),
            )
            tmp_inv = inv_path.with_suffix(".tmp.json")
            tmp_inv.write_text(json.dumps(inv, indent=2))
            os.replace(tmp_inv, inv_path)
            done_count += 1
            print(
                f"[rank={args.worker_id} {idx+1:3d}/{len(pairs)}] {ch:<11s} {gen:<24s} "
                f"N={tot_valid:,d}/{tot_n:,d} ({100*inv['valid_frac']:.2f}%) "
                f"max|dP|={max_lab:.2e} P_cc_1st={inv['inclusive_cc_frac_first_attempt']:.3f} "
                f"{elapsed:.1f}s (load={t_load:.1f}s gpu={t_sample_acc:.1f}s obs={t_obs_acc:.1f}s, {inv['events_per_s']:.0f} ev/s)",
                flush=True,
            )
        except Exception:
            # Release claim on failure so another attempt can retry cleanly
            try:
                claim_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    print(f"[rank={args.worker_id}] Generation complete ({done_count} pairs written by this worker).", flush=True)


# --------------------------------------------------------------------------- Stage 2: CPU Report
def _render_one_pair_suite(task: dict[str, Any]) -> dict[str, Any]:
    """Run the standard nutmeg.evaluation.physics_validation full suite for one pair."""
    import matplotlib

    matplotlib.use("Agg")
    from nutmeg.evaluation.physics_validation import (
        ValidationRun,
        _json_clean,
        compute_metrics,
        write_master_plot_pdf,
        write_plots,
        write_summary,
    )

    pair_dir = Path(task["pair_dir"])
    inv_path = pair_dir / "invariants.json"
    tr_npz = pair_dir / "truth_observables.npz"
    gn_npz = pair_dir / "generated_observables.npz"
    pdf_path = pair_dir / "master_plots.pdf"
    metrics_path = pair_dir / "metrics.json"
    summary_md = pair_dir / "summary.md"
    manifest_csv = pair_dir / "plot_data" / "manifest.csv"

    inv = json.loads(inv_path.read_text())
    ch = inv["channel"]
    gen = inv["generator"]
    step = inv["step"]

    if (
        not task.get("overwrite", False)
        and pdf_path.exists()
        and metrics_path.exists()
        and summary_md.exists()
        and manifest_csv.exists()
    ):
        return dict(channel=ch, generator=gen, status="skipped", elapsed_s=0.0)

    t0 = time.monotonic()
    if task.get("overwrite", False):
        for stale_dir in (pair_dir / "plots", pair_dir / "plot_data"):
            if stale_dir.exists():
                shutil.rmtree(stale_dir)
        for stale_file in (pdf_path, pair_dir / "selection_counts.json"):
            if stale_file.exists():
                stale_file.unlink()
    with np.load(tr_npz) as f:
        truth = {k: np.asarray(f[k]) for k in f.files}
    with np.load(gn_npz) as f:
        generated = {k: np.asarray(f[k]) for k in f.files}

    bins = int(task.get("bins", 50))
    plot_detail = str(task.get("plot_detail", "full"))
    keep_pngs = bool(task.get("keep_pngs", False))

    metrics = compute_metrics(truth, generated, bins=bins)
    metrics["m2_invariants"] = inv
    metrics_path.write_text(json.dumps(_json_clean(metrics), indent=2))

    mode_tag = "CC-cond" if inv.get("cc_only_rejection") else "Incl"
    labels = (f"Truth ({gen}, {mode_tag})", f"M2 step-{step:,d} ({gen})")
    write_plots(
        truth,
        generated,
        metrics,
        pair_dir,
        bins=bins,
        training_log=None,
        plot_workers=1,
        sample_labels=labels,
        target_panels=None,
        enable_target_plots=False,
        plot_detail=plot_detail,
        keep_pngs=keep_pngs,
    )
    sample_counts = {
        labels[0]: int(len(truth["projectile_energy_GeV"])),
        labels[1]: int(len(generated["projectile_energy_GeV"])),
    }
    counts_payload = {lbl: {"total": int(n), "selected": int(n)} for lbl, n in sample_counts.items()}
    (pair_dir / "selection_counts.json").write_text(json.dumps(counts_payload, indent=2) + "\n", encoding="utf-8")
    from nutmeg.evaluation.validation_layout import write_key_metrics_page

    write_key_metrics_page(pair_dir, list(labels), {labels[1]: metrics}, keep_pngs=keep_pngs)
    write_master_plot_pdf(pair_dir, sample_counts=sample_counts, keep_pngs=keep_pngs)

    run_meta = ValidationRun(
        checkpoint=Path(inv["checkpoint"]),
        data=Path(task["data_dir"]) / "plan.json",
        split="val+test_overflow" if inv.get("load_meta", {}).get("used_test_overflow") else "val",
        output_dir=pair_dir,
        n_events=int(inv["n_truth"]),
        samples_per_initial=1,
        batch_size=1024,
        device="cuda",
        temperature=1.0,
        seed=int(task.get("seed", 20261130)),
        plot_workers=1,
        force_projectile_energy_from_initial=True,
        energy_mode="energy-flat",
        lepton_conditioning="sampled",
        topology_conditioning="sampled",
        recoil_conditioning="sampled",
        target_plots=False,
        plot_detail=plot_detail,
    )
    write_summary(summary_md, run_meta, metrics, truth, generated)

    elapsed = time.monotonic() - t0
    return dict(channel=ch, generator=gen, status="rendered", elapsed_s=round(elapsed, 2))


def run_report(args: argparse.Namespace) -> None:
    pair_dirs = sorted((args.out_dir / "pairs").glob("*/*"))
    tasks = []
    channels_filter = {c.strip() for c in args.channels.split(",") if c.strip()} if args.channels else None
    gens_filter = {g.strip() for g in args.generators.split(",") if g.strip()} if args.generators else None

    for pdir in pair_dirs:
        inv_path = pdir / "invariants.json"
        if not inv_path.exists():
            continue
        inv = json.loads(inv_path.read_text())
        if channels_filter and inv["channel"] not in channels_filter:
            continue
        if gens_filter and inv["generator"] not in gens_filter:
            continue
        tasks.append(
            dict(
                pair_dir=str(pdir),
                data_dir=str(args.data_dir),
                bins=args.bins,
                plot_detail=args.plot_detail,
                seed=args.seed,
                overwrite=args.overwrite,
                keep_pngs=bool(args.keep_pngs),
            )
        )

    print(f"[report] Rendering full physics validation suite for {len(tasks)} pairs with {args.workers} CPU workers...", flush=True)
    t0 = time.monotonic()
    done = 0
    if args.workers <= 1:
        for t in tasks:
            r = _render_one_pair_suite(t)
            done += 1
            print(f"  [{done:3d}/{len(tasks)}] {r['channel']:<11s} {r['generator']:<24s} {r['status']} ({r['elapsed_s']:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_render_one_pair_suite, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                if r["status"] == "rendered" or done % 10 == 0 or done == len(tasks):
                    print(
                        f"  [{done:3d}/{len(tasks)}] {r['channel']:<11s} {r['generator']:<24s} "
                        f"{r['status']} ({r['elapsed_s']:.1f}s)",
                        flush=True,
                    )
    print(f"[report] Finished {len(tasks)} pair suites in {time.monotonic() - t0:.1f}s.", flush=True)
    run_summarize(args)


# --------------------------------------------------------------------------- Stage 3: Cross-Matrix Summary
def _metric_get(metrics: dict, obs: str, stat: str) -> float:
    for section in ("continuous", "observables", "1d", "metrics"):
        sec = metrics.get(section)
        if isinstance(sec, dict) and obs in sec and isinstance(sec[obs], dict):
            v = sec[obs].get(stat)
            if v is not None:
                try:
                    fv = float(v)
                    return fv if math.isfinite(fv) else float("nan")
                except Exception:
                    pass
    if obs in metrics and isinstance(metrics[obs], dict):
        v = metrics[obs].get(stat)
        if v is not None:
            try:
                fv = float(v)
                return fv if math.isfinite(fv) else float("nan")
            except Exception:
                pass
    return float("nan")


def _rate_diff(metrics: dict, rate_key: str) -> tuple[float, float, float]:
    rates = metrics.get("rates") or metrics.get("topology_rates") or {}
    entry = rates.get(rate_key)
    if not isinstance(entry, dict):
        obs = (metrics.get("continuous") or metrics.get("observables") or {}).get(rate_key)
        entry = obs if isinstance(obs, dict) else {}
    t_val = entry.get("truth_rate", entry.get("truth_mean", entry.get("truth")))
    g_val = entry.get("generated_rate", entry.get("generated_mean", entry.get("generated")))
    if t_val is None or g_val is None:
        return float("nan"), float("nan"), float("nan")
    t_f, g_f = float(t_val), float(g_val)
    return t_f, g_f, abs(g_f - t_f)


def run_summarize(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    keep_pngs = bool(getattr(args, "keep_pngs", False))
    summary_dir = args.out_dir / "summary"
    plots_dir = summary_dir / "plots"
    pdata_dir = summary_dir / "plot_data"
    if keep_pngs:
        plots_dir.mkdir(parents=True, exist_ok=True)
    pdata_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for inv_path in sorted((args.out_dir / "pairs").glob("*/*/invariants.json")):
        pdir = inv_path.parent
        mpath = pdir / "metrics.json"
        inv = json.loads(inv_path.read_text())
        metrics = json.loads(mpath.read_text()) if mpath.exists() else {}

        cc_t, cc_g, cc_diff = _rate_diff(metrics, "continuation_cc_like")
        r1p_t, r1p_g, r1p_diff = _rate_diff(metrics, "topology_1p0pi")
        r0pi_t, r0pi_g, r0pi_diff = _rate_diff(metrics, "topology_0pi")
        neg_om_t, neg_om_g, _ = _rate_diff(metrics, "negative_omega")
        miss_lep_t, miss_lep_g, _ = _rate_diff(metrics, "missing_continuation")
        inv_rem_t, inv_rem_g, _ = _rate_diff(metrics, "invalid_remnant_closure")

        row = dict(
            channel=inv["channel"],
            generator=inv["generator"],
            gen_slug=inv["gen_slug"],
            selection=inv["selection"],
            step=inv["step"],
            n_truth=inv["n_truth"],
            n_valid=inv["n_valid"],
            valid_frac=inv["valid_frac"],
            max_lab_closure_GeV=inv["max_lab_closure_GeV"],
            max_on_shell_GeV2=inv["max_on_shell_GeV2"],
            ledger_exact_frac=inv["ledger_exact_frac"],
            inclusive_cc_frac_first_attempt=inv["inclusive_cc_frac_first_attempt"],
            cc_truth=cc_t,
            cc_gen=cc_g,
            cc_abs_diff=cc_diff,
            topo_1p0pi_truth=r1p_t,
            topo_1p0pi_gen=r1p_g,
            topo_1p0pi_abs_diff=r1p_diff,
            topo_0pi_abs_diff=r0pi_diff,
            neg_omega_gen=neg_om_g,
            missing_lep_gen=miss_lep_g,
            invalid_rem_gen=inv_rem_g,
            lepton_p_ks=_metric_get(metrics, "lepton_p", "ks"),
            lepton_p_w1=_metric_get(metrics, "lepton_p", "wasserstein1"),
            lepton_costheta_ks=_metric_get(metrics, "lepton_costheta", "ks"),
            lepton_costheta_w1=_metric_get(metrics, "lepton_costheta", "wasserstein1"),
            Q2_ks=_metric_get(metrics, "Q2", "ks"),
            Q2_w1=_metric_get(metrics, "Q2", "wasserstein1"),
            W_leptonic_ks=_metric_get(metrics, "W_leptonic", "ks"),
            W_leptonic_w1=_metric_get(metrics, "W_leptonic", "wasserstein1"),
            omega_ks=_metric_get(metrics, "omega", "ks"),
            h_visible_E_ks=_metric_get(metrics, "h_visible_E", "ks"),
            h_visible_E_w1=_metric_get(metrics, "h_visible_E", "wasserstein1"),
            delta_pT_ks=_metric_get(metrics, "delta_pT", "ks"),
            delta_pT_w1=_metric_get(metrics, "delta_pT", "wasserstein1"),
            delta_alpha_T_ks=_metric_get(metrics, "delta_alpha_T_deg", "ks"),
            delta_phi_T_ks=_metric_get(metrics, "delta_phi_T_deg", "ks"),
            cc0pi1p_delta_pT_ks=_metric_get(metrics, "cc0pi1p_delta_pT", "ks"),
            cc0pi1p_delta_pT_w1=_metric_get(metrics, "cc0pi1p_delta_pT", "wasserstein1"),
            cc0pi1p_delta_alpha_T_ks=_metric_get(metrics, "cc0pi1p_delta_alpha_T_deg", "ks"),
            cc0pi1p_delta_phi_T_ks=_metric_get(metrics, "cc0pi1p_delta_phi_T_deg", "ks"),
            multiplicity_w1=_metric_get(metrics, "multiplicity", "wasserstein1"),
            multiplicity_ks=_metric_get(metrics, "multiplicity", "ks"),
            n_p_w1=_metric_get(metrics, "n_p", "wasserstein1"),
            n_n_w1=_metric_get(metrics, "n_n", "wasserstein1"),
            n_pi_w1=_metric_get(metrics, "n_pi", "wasserstein1"),
            remnant_excess_ks=_metric_get(metrics, "remnant_missing_mass_minus_ground", "ks"),
            remnant_excess_w1=_metric_get(metrics, "remnant_missing_mass_minus_ground", "wasserstein1"),
            pair_pdf=str(pdir / "master_plots.pdf"),
            pair_summary_md=str(pdir / "summary.md"),
        )
        rows.append(row)

    if not rows:
        print("[summarize] No completed pairs found; skipping summary.", flush=True)
        return

    # Order channels (headline first) and generators consistently
    all_chs = sorted({r["channel"] for r in rows})
    channels = [c for c in HEADLINE_CHANNELS if c in all_chs] + [c for c in all_chs if c not in HEADLINE_CHANNELS]
    generators = sorted({r["generator"] for r in rows})
    by_cg = {(r["channel"], r["generator"]): r for r in rows}

    # Write summary_matrix.json & summary_matrix.csv
    (summary_dir / "summary_matrix.json").write_text(json.dumps(rows, indent=2))
    csv_cols = [k for k in rows[0].keys() if k not in ("pair_pdf", "pair_summary_md")]
    with (summary_dir / "summary_matrix.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_cols})

    manifest_rows: list[dict[str, str]] = []

    def _matrix_for(key: str) -> np.ndarray:
        mat = np.full((len(channels), len(generators)), np.nan, dtype=np.float64)
        for i, ch in enumerate(channels):
            for j, g in enumerate(generators):
                if (ch, g) in by_cg:
                    v = by_cg[(ch, g)].get(key, np.nan)
                    mat[i, j] = float(v) if v is not None else np.nan
        return mat

    def _write_matrix_csv(name: str, key: str, mat: np.ndarray) -> Path:
        p = pdata_dir / f"{name}.csv"
        with p.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["channel", *generators])
            for i, ch in enumerate(channels):
                w.writerow([ch] + ["" if not math.isfinite(v) else f"{v:.6f}" for v in mat[i]])
        return p

    def _plot_heatmap_grid(filename: str, suptitle: str, specs: list[tuple[str, str, float]], pdf: PdfPages) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(18, 13), constrained_layout=True)
        fig.suptitle(suptitle, fontsize=15, fontweight="bold")
        for ax, (key, title, vmax) in zip(axes.flat, specs):
            mat = _matrix_for(key)
            csv_p = _write_matrix_csv(f"{Path(filename).stem}__{key}", key, mat)
            manifest_rows.append(dict(plot_png=f"plots/{filename}", csv_file=f"plot_data/{csv_p.name}", metric=key, title=title))
            cmap = plt.cm.YlOrRd.copy()
            cmap.set_bad(color="#ececec")
            im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=vmax, cmap=cmap, rasterized=True)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xticks(np.arange(len(generators)))
            ax.set_xticklabels([g.replace("GENIE/", "G/").replace("_NUISANCE", "") for g in generators], rotation=35, ha="right", fontsize=8.5)
            ax.set_yticks(np.arange(len(channels)))
            ax.set_yticklabels(channels, fontsize=8.5)
            for i in range(len(channels)):
                for j in range(len(generators)):
                    v = mat[i, j]
                    if math.isfinite(v):
                        txt_col = "white" if v > 0.65 * vmax else "black"
                        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.5, color=txt_col)
            fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        if keep_pngs:
            fig.savefig(plots_dir / filename, dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

    step = rows[0]["step"]
    tot_events = sum(int(r["n_valid"]) for r in rows)
    tot_req = sum(int(r["n_truth"]) for r in rows)
    max_lab_all = max(float(r["max_lab_closure_GeV"]) for r in rows)
    min_valid_all = min(float(r["valid_frac"]) for r in rows)
    min_ledger_all = min(float(r["ledger_exact_frac"]) for r in rows)

    pdf_out = summary_dir / "summary_plots.pdf"
    try:
        from nutmeg.plotting.validation import validation_style

        style_ctx = validation_style()
    except Exception:
        style_ctx = nullcontext()

    with style_ctx, PdfPages(pdf_out) as pdf:
        # Page 0: Executive Scorecard
        fig = plt.figure(figsize=(15, 10))
        fig.suptitle(
            f"M2 Multi-Channel Step-{step:,d} Full-Matrix Validation Summary "
            f"({len(rows)} pairs, {len(channels)} channels × {len(generators)} generators, {tot_events:,d} events)",
            fontsize=14,
            fontweight="bold",
            y=0.96,
        )
        ax = fig.add_subplot(111)
        ax.axis("off")

        def _q(key: str):
            vals = np.array([r[key] for r in rows if r[key] is not None and math.isfinite(r[key])], dtype=np.float64)
            if len(vals) == 0:
                return "n/a", "n/a", "n/a"
            return f"{np.median(vals):.4f}", f"{np.quantile(vals, 0.90):.4f}", f"{np.max(vals):.4f}"

        summary_metrics = [
            ("lepton_p_ks", "Lepton |p| KS"),
            ("lepton_costheta_ks", "Lepton cos(theta) KS"),
            ("Q2_ks", "Q^2 KS"),
            ("W_leptonic_ks", "W_leptonic KS"),
            ("omega_ks", "Energy Transfer omega KS"),
            ("h_visible_E_ks", "Hadronic Visible Energy KS"),
            ("delta_pT_ks", "TKI delta_pT KS"),
            ("delta_alpha_T_ks", "TKI delta_alpha_T KS"),
            ("delta_phi_T_ks", "TKI delta_phi_T KS"),
            ("remnant_excess_ks", "Remnant Mass Excess KS"),
            ("cc_abs_diff", "CC Fraction |Delta|"),
            ("topo_1p0pi_abs_diff", "1p0pi Rate |Delta|"),
            ("multiplicity_w1", "Visible Multiplicity W1"),
        ]
        table_data = []
        for k, label in summary_metrics:
            med, p90, mx = _q(k)
            table_data.append([label, med, p90, mx])

        header_text = (
            f"Valid Generated Events: {tot_events:,d} / {tot_req:,d} ({100.0 * tot_events / max(tot_req, 1):.4f}%)   |   "
            f"Min Pair Valid%: {100.0 * min_valid_all:.4f}%\n"
            f"Min Ledger Exact%: {100.0 * min_ledger_all:.4f}%   |   "
            f"Max |dP_lab| across ALL {tot_events:,d} events: {max_lab_all:.2e} GeV"
        )
        ax.text(0.5, 0.90, header_text, ha="center", va="center", fontsize=10.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#eef5ff", edgecolor="#4a7bb7"))
        tbl = ax.table(
            cellText=table_data,
            colLabels=["Observable / Metric", "Median (across pairs)", "90th Percentile", "Worst Pair Max"],
            loc="center",
            cellLoc="center",
            bbox=[0.12, 0.08, 0.76, 0.74],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(10)
        for (ri, ci), cell in tbl.get_celld().items():
            if ri == 0:
                cell.set_facecolor("#2b4c7e")
                cell.set_text_props(color="white", fontweight="bold")
            elif ri % 2 == 0:
                cell.set_facecolor("#f7f9fc")
        if keep_pngs:
            fig.savefig(plots_dir / "00_executive_scorecard.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 1: Lepton & Inclusive Kinematics KS Heatmaps
        med_n = int(round(float(np.median([r.get("n_valid", 0) for r in rows])))) if rows else 0
        n_tag = f"N={med_n // 1000}k/pair" if med_n >= 1000 else f"N={med_n}/pair"
        _plot_heatmap_grid(
            "01_heatmap_kinematics_ks.png",
            f"Lepton & Inclusive Kinematics KS across All {len(channels)} Channels × {len(generators)} Generators (Step {step:,d}, {n_tag})",
            [
                ("lepton_p_ks", "Lepton Momentum |p_lep| KS", 0.08),
                ("lepton_costheta_ks", "Lepton cos(theta_lep) KS", 0.08),
                ("Q2_ks", "Four-Momentum Transfer Q^2 KS", 0.08),
                ("W_leptonic_ks", "Leptonic Invariant Mass W KS", 0.08),
            ],
            pdf,
        )

        # Page 2: Hadron, TKI & Remnant KS Heatmaps
        _plot_heatmap_grid(
            "02_heatmap_hadron_tki_ks.png",
            f"Hadronic, TKI & Remnant KS across All {len(channels)} Channels × {len(generators)} Generators (Step {step:,d})",
            [
                ("h_visible_E_ks", "Visible Hadronic Energy KS", 0.08),
                ("delta_pT_ks", "TKI delta_pT KS", 0.10),
                ("delta_alpha_T_ks", "TKI delta_alpha_T KS", 0.10),
                ("remnant_excess_ks", "Remnant Mass Excess KS", 0.10),
            ],
            pdf,
        )

        # Page 3: Topology & Multiplicity Heatmaps
        _plot_heatmap_grid(
            "03_heatmap_topology_rates.png",
            f"Topology Rate Residuals & Multiplicity W1 across All {len(channels)} Channels × {len(generators)} Generators (Step {step:,d})",
            [
                ("cc_abs_diff", "CC Fraction |Gen - Truth|", 0.05),
                ("topo_1p0pi_abs_diff", "1p0pi Rate |Gen - Truth|", 0.05),
                ("topo_0pi_abs_diff", "0pi Rate |Gen - Truth|", 0.05),
                ("multiplicity_w1", "Visible Multiplicity W1", 0.15),
            ],
            pdf,
        )

        # Page 4: Per-Channel Aggregated Bars
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)
        fig.suptitle(f"Per-Channel Aggregated Physics Agreement (Mean & Max across Active Generators, Step {step:,d})", fontsize=13, fontweight="bold")
        for ax, (keys, labels_k, title) in zip(
            axes,
            [
                (["lepton_p_ks", "Q2_ks", "W_leptonic_ks", "h_visible_E_ks"], ["|p_lep|", "Q^2", "W", "E_had"], "Kinematics KS (Mean across Generators)"),
                (["delta_pT_ks", "remnant_excess_ks", "topo_1p0pi_abs_diff", "cc_abs_diff"], ["TKI dpT", "Rem Excess", "|Δ 1p0pi|", "|Δ CC|"], "TKI, Remnant & Topology (Mean across Generators)"),
            ],
        ):
            y = np.arange(len(channels))
            w_bar = 0.19
            for ki, (k, lk) in enumerate(zip(keys, labels_k)):
                vals = []
                for ch in channels:
                    vs = [r[k] for r in rows if r["channel"] == ch and r[k] is not None and math.isfinite(r[k])]
                    vals.append(float(np.mean(vs)) if vs else 0.0)
                ax.barh(y + (ki - 1.5) * w_bar, vals, height=w_bar, label=lk)
            ax.set_yticks(y)
            ax.set_yticklabels(channels, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel("KS / |Δ Rate| (lower is better)")
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="x", alpha=0.3)
            ax.legend(fontsize=8.5)
        if keep_pngs:
            fig.savefig(plots_dir / "04_channel_aggregated_bars.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 5: Per-Generator Aggregated Bars
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
        fig.suptitle(f"Per-Generator Aggregated Physics Agreement (Mean across Active Channels, Step {step:,d})", fontsize=13, fontweight="bold")
        for ax, (keys, labels_k, title) in zip(
            axes,
            [
                (["lepton_p_ks", "Q2_ks", "W_leptonic_ks", "h_visible_E_ks"], ["|p_lep|", "Q^2", "W", "E_had"], "Kinematics KS (Mean across Channels)"),
                (["delta_pT_ks", "remnant_excess_ks", "topo_1p0pi_abs_diff", "cc_abs_diff"], ["TKI dpT", "Rem Excess", "|Δ 1p0pi|", "|Δ CC|"], "TKI, Remnant & Topology (Mean across Channels)"),
            ],
        ):
            y = np.arange(len(generators))
            w_bar = 0.19
            for ki, (k, lk) in enumerate(zip(keys, labels_k)):
                vals = []
                for g in generators:
                    vs = [r[k] for r in rows if r["generator"] == g and r[k] is not None and math.isfinite(r[k])]
                    vals.append(float(np.mean(vs)) if vs else 0.0)
                ax.barh(y + (ki - 1.5) * w_bar, vals, height=w_bar, label=lk)
            ax.set_yticks(y)
            ax.set_yticklabels(generators, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel("KS / |Δ Rate| (lower is better)")
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="x", alpha=0.3)
            ax.legend(fontsize=8.5)
        if keep_pngs:
            fig.savefig(plots_dir / "05_generator_aggregated_bars.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 6: GiBUU Inclusive P(CC) Gauge Anchor + Max Closure Audit
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
        fig.suptitle(f"Exact Closure Audit & GiBUU Gauge-Anchored Inclusive P(CC) (Step {step:,d})", fontsize=13, fontweight="bold")
        ax = axes[0]
        closures = [max(float(r["max_lab_closure_GeV"]), 1e-16) for r in rows]
        ax.hist(np.log10(closures), bins=25, color="#2b6cb0", edgecolor="black", alpha=0.85)
        ax.set_xlabel("log10(Max |ΔP_lab| [GeV]) per (channel, generator) pair")
        ax.set_ylabel("Number of pairs")
        ax.set_title(f"4-Momentum Lab Closure across All {len(rows)} Pairs\n(Worst = {max_lab_all:.2e} GeV)", fontweight="bold")
        ax.grid(alpha=0.3)

        ax2 = axes[1]
        gibuu_rows = [r for r in rows if r["generator"] == "GiBUU/default"]
        if gibuu_rows:
            g_chs = [r["channel"] for r in gibuu_rows]
            g_pcc = [r["inclusive_cc_frac_first_attempt"] for r in gibuu_rows]
            ref_pcc = []
            for ch in g_chs:
                others = [r["cc_truth"] for r in rows if r["channel"] == ch and r["generator"] != "GiBUU/default" and math.isfinite(r["cc_truth"])]
                ref_pcc.append(float(np.mean(others)) if others else float("nan"))
            yy = np.arange(len(g_chs))
            ax2.barh(yy - 0.18, g_pcc, height=0.35, label="GiBUU M2 inclusive P(CC)", color="#d9534f")
            ax2.barh(yy + 0.18, ref_pcc, height=0.35, label="Other generators mean truth P(CC)", color="#5bc0de")
            ax2.set_yticks(yy)
            ax2.set_yticklabels(g_chs, fontsize=9)
            ax2.invert_yaxis()
            ax2.set_xlim(0.0, 1.0)
            ax2.set_xlabel("Inclusive CC Fraction")
            ax2.set_title("GiBUU/default Zero-Bias P(CC) Gauge Anchor Across Channels", fontweight="bold")
            ax2.grid(axis="x", alpha=0.3)
            ax2.legend(fontsize=8.5)
        else:
            ax2.axis("off")
        if keep_pngs:
            fig.savefig(plots_dir / "06_invariants_audit.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

    with (pdata_dir / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["plot_png", "csv_file", "metric", "title"])
        w.writeheader()
        w.writerows(manifest_rows)

    print(
        f"[summarize] Wrote {pdf_out} + {len(manifest_rows)} heatmap sidecars + summary_matrix.csv for {len(rows)} pairs.",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="131k-per-(channel, generator) full-matrix physics validation for M2")
    ap.add_argument("--stage", choices=["generate", "report", "summarize"], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-events", type=int, default=131072, help="Target events per (channel, generator) pair")
    ap.add_argument("--chunk", type=int, default=1024, help="GPU sampling chunk size")
    ap.add_argument("--channels", type=str, default="", help="Optional comma-separated channel filter")
    ap.add_argument("--generators", type=str, default="", help="Optional comma-separated generator filter")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32, help="Parallel CPU workers for --stage report")
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--plot-detail", type=str, default="full", choices=["full", "summary", "auto"])
    ap.add_argument("--max-cc-tries", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--use-raw", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--keep-pngs",
        action="store_true",
        help="Retain standalone per-page plots/**/*.png files in addition to vector master_plots.pdf.",
    )
    args = ap.parse_args(argv)

    if args.stage == "generate":
        run_generate(args)
    elif args.stage == "report":
        run_report(args)
    elif args.stage == "summarize":
        run_summarize(args)


if __name__ == "__main__":
    main()
