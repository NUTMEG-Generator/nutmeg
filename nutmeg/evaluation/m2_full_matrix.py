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
        K91.sample` (EMA weights, T=1.0, TF32 on, FP64 kinematics, m2-multichan-inference-v1 fast path).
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
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _pad_cat(parts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate row dicts whose slot capacity may differ (padding slot dims with zeros / False)."""
    import torch

    keys = set(parts[0])
    for p in parts[1:]:
        keys &= set(p)
    out: dict[str, Any] = {}
    for k in sorted(keys):
        vs = [p[k] for p in parts]
        if not all(torch.is_tensor(v) and v.ndim for v in vs):
            continue
        if all(v.shape[1:] == vs[0].shape[1:] for v in vs):
            out[k] = torch.cat(vs, dim=0)
            continue
        M = max(v.shape[1] for v in vs)
        padded = []
        for v in vs:
            if v.shape[1] < M:
                pad = torch.zeros((v.shape[0], M - v.shape[1]) + tuple(v.shape[2:]), dtype=v.dtype, device=v.device)
                v = torch.cat((v, pad), dim=1)
            padded.append(v)
        out[k] = torch.cat(padded, dim=0)
    return out


def _init_features(rows: dict[str, Any]) -> dict[str, Any]:
    """Build C input feature dict from table rows without legacy _runtime imports."""
    import torch

    p = rows["initial_p4"].double()
    m = rows["initial_mask"].bool() if "initial_mask" in rows else torch.ones(p.shape[:2], dtype=torch.bool, device=p.device)
    P = (p * m[..., None]).sum(1)
    s = P[:, 0].square() - P[:, 1:].square().sum(-1)
    m2 = (p[..., 0].square() - p[..., 1:].square().sum(-1)).clamp_min(0.0)
    return dict(
        sid=rows["initial_species_id"].long(),
        mass=m2.sqrt(),
        s=s,
        W=rows["W"].double(),
    )


def _rows_with_s(rows: dict[str, Any], s: Any, kmag_fn: Any, scalar_fn: Any) -> dict[str, Any]:
    """Rebuild initial-state fields for a new CM invariant s^2 (target at rest, projectile along its beam axis)."""
    import torch

    r = dict(rows)
    p = rows["initial_p4"].double().clone()
    pi = rows["projectile_index"].long()
    ar = torch.arange(len(p), device=p.device)
    tgt = 1 - pi
    m2 = (p[ar, tgt, 0].square() - p[ar, tgt, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    if float(p[ar, tgt, 1:].abs().max()) != 0.0:
        raise ValueError("free s requires the second initial particle at rest")
    m1 = (p[ar, pi, 0].square() - p[ar, pi, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    s_d = s.double().to(p.device)
    E = (s_d - m1.square() - m2.square()) / (2.0 * m2)
    k = (E.square() - m1.square()).clamp_min(0.0).sqrt()
    d = p[ar, pi, 1:] / p[ar, pi, 1:].norm(dim=-1, keepdim=True).clamp_min(1e-300)
    p[ar, pi, 0] = E
    p[ar, pi, 1:] = k[:, None] * d
    r["initial_p4"] = p.to(rows["initial_p4"].dtype)
    pf = r["initial_p4"].double()
    beam = pf[ar, pi]
    P = pf.sum(1)
    W = (P[:, 0].square() - P[:, 1:].square().sum(-1)).clamp_min(0.0).sqrt()
    r["beam"] = beam.to(rows["beam"].dtype)
    r["P"] = P.to(rows["P"].dtype)
    r["W"] = W.to(rows["W"].dtype)
    r["kmag"] = kmag_fn(beam, P, W).to(rows["kmag"].dtype)
    r["scalars"] = scalar_fn(pf[ar, pi, 0], W).to(rows["scalars"].dtype)
    return r


def _to_lab(p_cm: Any, P: Any, basis: Any) -> Any:
    """Rotate CM 4-vectors from the beam-aligned basis and boost to the lab frame."""
    import torch

    from nutmeg.physics.lorentz import boost_from_rest_frame

    rot = torch.cat((p_cm[..., :1], torch.einsum("bij,bkj->bki", basis, p_cm[..., 1:])), dim=-1)
    return boost_from_rest_frame(rot, P).p4


def _signed_mass_margin(p: Any, floor: Any) -> Any:
    """Error-compensated E^2 - |p|^2 - floor^2 using Dekker two-product and two-sum."""
    import torch

    values = torch.cat((p, floor[:, None]), dim=1)
    squares = values.square()
    split = (2**27 + 1.0) * values
    high = split - (split - values)
    low = values - high
    residuals = ((high.square() - squares) + 2.0 * high * low) + low.square()
    total = squares[:, 0].clone()
    error = residuals[:, 0].clone()
    for j in range(1, values.shape[1]):
        item = -squares[:, j]
        rounded = total + item
        other = rounded - total
        lost = (total - (rounded - other)) + (item - other)
        error = error + (lost - residuals[:, j])
        total = rounded
    return total + error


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


def _world_energy_bounds(w: dict) -> tuple[float, float]:
    """Return effective [e_lo, e_hi) bounds for a world entry."""
    st = w.get("s_term") or {}
    fl = st.get("flux") if isinstance(st.get("flux"), dict) else None
    gr = st.get("grid") if isinstance(st.get("grid"), dict) else None
    lo = w.get("e_lo_w")
    hi = w.get("e_hi_w")
    if lo is None or hi is None:
        sup = (fl.get("support") if fl else None) or (gr.get("support") if gr else None)
        if sup and len(sup) == 2:
            lo = sup[0] if lo is None else lo
            hi = sup[1] if hi is None else hi
    lo_f = float(w.get("e_lo", 0.11) if lo is None else lo)
    hi_f = float(w.get("e_hi", 9.0) if hi is None else hi)
    return lo_f, hi_f


def _world_source_flux_kind(w: dict) -> str:
    """Classify a world's native projectile energy spectrum."""
    st = w.get("s_term") or {}
    mode = str(st.get("mode", "")).lower()
    if mode in ("stock", "weighted"):
        return "flat"
    if mode == "flux_tilt":
        fl = st.get("flux") if isinstance(st.get("flux"), dict) else {}
        src = str(fl.get("source", "")).lower()
        tag = str(w.get("tag", "")).lower()
        if "inve" in tag or ":1/e" in src or "1/e" in src:
            return "inv_e"
        return "flux_tilt"
    if mode in ("grid", "grid_cc"):
        return "grid"
    return "other"


def _resolve_pair_flux_plan(
    pair: dict[str, Any],
    *,
    e_min: float | None = None,
    e_max: float | None = None,
    flux_mode: str = "auto",
    energy_sampling: str = "rate_head",
    allow_flux_mismatch: bool = False,
) -> dict[str, Any]:
    """Resolve effective energy interval, physical flux shape, and human label for a validation pair."""
    ws = pair["worlds"]
    if not ws:
        raise RuntimeError(f"Pair {pair['channel']}/{pair['generator']} has no worlds.")
    bounds = [_world_energy_bounds(w) for _, w in ws]
    w_lo_min = min(lo for lo, _ in bounds)
    w_hi_max = max(hi for _, hi in bounds)
    e_lo_eff = max(w_lo_min, float(e_min)) if e_min is not None else w_lo_min
    e_hi_eff = min(w_hi_max, float(e_max)) if e_max is not None else w_hi_max
    if e_hi_eff <= e_lo_eff:
        raise RuntimeError(
            f"Empty energy window [{e_lo_eff:g}, {e_hi_eff:g}) for {pair['channel']}/{pair['generator']}"
        )

    kinds = {_world_source_flux_kind(w) for _, w in ws}
    if flux_mode in ("flat", "inv_e") and not (kinds <= {"flat", "inv_e"}) and not allow_flux_mismatch:
        raise ValueError(
            f"Refusing --flux-mode {flux_mode} for {pair['channel']}/{pair['generator']}: "
            f"non-reweightable source flux kinds {sorted(kinds)} cannot be importance-reweighted to {flux_mode}, "
            "which would create an apples-to-oranges E_beam mismatch between model samples and truth. "
            "Use --flux-mode auto (selects inv_e/flat on reweightable worlds and world_native on flux_tilt worlds) "
            "or --flux-mode world_native."
        )
    if flux_mode != "auto":
        resolved_flux = str(flux_mode)
    elif kinds == {"flat"}:
        resolved_flux = "flat"
    elif kinds == {"inv_e"}:
        resolved_flux = "inv_e"
    elif kinds <= {"flat", "inv_e"}:
        resolved_flux = "inv_e"
    else:
        resolved_flux = "world_native"

    flux_name = {
        "flat": "flat",
        "inv_e": "1/E",
        "world_native": "world-native",
    }.get(resolved_flux, resolved_flux)
    es_tag = (
        "sampled E_beam"
        if (energy_sampling == "rate_head" and resolved_flux in ("flat", "inv_e"))
        else "forced truth E_beam"
    )
    flux_label = f"{flux_name} [{e_lo_eff:g}, {e_hi_eff:g}) GeV, {es_tag}"
    return dict(
        e_lo_eff=float(e_lo_eff),
        e_hi_eff=float(e_hi_eff),
        resolved_flux=resolved_flux,
        flux_label=flux_label,
        source_kinds=sorted(kinds),
    )


def _discover_pairs(
    plan: dict,
    channels_filter: set[str] | None = None,
    gens_filter: set[str] | None = None,
    world_tags_filter: set[str] | None = None,
    *,
    e_min: float | None = None,
    e_max: float | None = None,
) -> list[dict[str, Any]]:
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
        if world_tags_filter and str(w.get("tag", "")) not in world_tags_filter:
            continue
        if e_min is not None or e_max is not None:
            w_lo, w_hi = _world_energy_bounds(w)
            lo_clip = max(w_lo, float(e_min)) if e_min is not None else w_lo
            hi_clip = min(w_hi, float(e_max)) if e_max is not None else w_hi
            if hi_clip <= lo_clip + 1e-6:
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
    if target_k <= 0:
        return None, 0

    # Pull windows until buffer >= target_k OR we exhaust all windows once (pos == len(pairs))
    while src._buf_len < target_k and src.pos < len(src.pairs):
        # Directly call _fill() only while pass_ == 0 and pos < len(pairs)
        src._fill()

    n_avail = min(int(src._buf_len), int(target_k))
    if n_avail <= 0:
        return None, 0
    buf = src._chunks[0] if len(src._chunks) == 1 else _pad_cat(src._chunks)
    out = {kk: v[:n_avail] for kk, v in buf.items()}
    rem = int(len(buf["W"])) - n_avail
    if rem > 0:
        src._chunks = [{kk: v[n_avail:] for kk, v in buf.items()}]
        src._buf_len = rem
    else:
        src._chunks = []
        src._buf_len = 0
    return out, n_avail


def _attach_zp_columns_val(
    tab: dict,
    wi: int,
    w: dict,
    mean_w: float | None,
    plan: dict,
    rng: np.random.Generator,
    *,
    apply_s_weighted: bool = False,
) -> dict:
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
    st_mode = str((w.get("s_term") or {}).get("mode", w.get("s_mode", ""))).lower()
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
    elif apply_s_weighted and st_mode == "weighted":
        denom = float(mean_w) if (mean_w is not None and math.isfinite(float(mean_w)) and float(mean_w) > 0.0) else max(float(raw.mean().item()), 1e-30)
        tab["zp_w"] = (raw / denom).clamp_min(0.0)
    else:
        tab["zp_w"] = torch.ones(n, dtype=torch.float64)
    tab.pop("zp_raw_weight", None)
    return tab


def _disjointify_flux_windows(w_clips: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Trim overlapping continuous energy windows so stitched multi-world intervals are pairwise disjoint.

    Preserves exact union coverage while avoiding double-counting overlap bands (e.g. ``[0.11, 9.0]``
    plus ``[8.0, 10.0]`` plus ``[10.0, 50.0]`` becomes ``[0.11, 8.0), [8.0, 10.0), [10.0, 50.0)``).
    """
    n = len(w_clips)
    if n <= 1:
        return [(float(lo), float(hi)) for lo, hi in w_clips]
    order = sorted(range(n), key=lambda i: (float(w_clips[i][0]), float(w_clips[i][1]), i))
    trimmed: list[tuple[float, float]] = [(0.0, 0.0)] * n
    for pos, idx in enumerate(order):
        lo_i, hi_i = float(w_clips[idx][0]), float(w_clips[idx][1])
        for nxt in order[pos + 1 :]:
            lo_j, hi_j = float(w_clips[nxt][0]), float(w_clips[nxt][1])
            if lo_j > lo_i + 1e-12 and lo_j < hi_i - 1e-12 and hi_j >= hi_i - 1e-12:
                hi_i = min(hi_i, lo_j)
                break
        trimmed[idx] = (lo_i, max(lo_i, hi_i))

    out: list[tuple[float, float]] = [(0.0, 0.0)] * n
    covered_hi = -math.inf
    for idx in order:
        lo_t, hi_t = trimmed[idx]
        lo_c = max(lo_t, covered_hi)
        hi_c = max(lo_c, hi_t)
        out[idx] = (lo_c, hi_c)
        covered_hi = max(covered_hi, hi_c)
    return out


def _world_target_integral(w: dict, lo_clip: float, hi_clip: float, resolved_flux: str) -> float:
    """Estimate integral_{lo}^{hi} phi_target(E) * sigma_w(E) dE for heterogeneous world merging."""
    st = w.get("s_term") or {}
    frb = st.get("flux_rate_bins") or w.get("flux_rate_bins")
    if isinstance(frb, dict) and frb.get("edges") and frb.get("log_int_target_1e38"):
        eds = np.asarray(frb["edges"], dtype=np.float64)
        l_int = np.asarray(frb["log_int_target_1e38"], dtype=np.float64)
        fk = str(frb.get("flux_kind", "")).lower()
        tot = 0.0
        for bi in range(len(l_int)):
            b0, b1 = float(eds[bi]), float(eds[bi + 1])
            ov0, ov1 = max(b0, lo_clip), min(b1, hi_clip)
            if ov1 <= ov0 + 1e-12:
                continue
            b_int = math.exp(float(l_int[bi]))
            if fk == "power_law":
                pw = float(frb.get("flux_power", -1.0))
                eref = float(frb.get("flux_reference_gev", 10.0))
                p_eff = pw + 2.0
                denom = (
                    math.pow(eref, -pw) * math.log(b1 / b0)
                    if abs(p_eff) < 1e-9
                    else (math.pow(b1, p_eff) - math.pow(b0, p_eff)) / (p_eff * math.pow(eref, pw))
                )
            else:
                val_f = float(frb.get("flux_value", 1.0))
                denom = 0.5 * val_f * (b1 * b1 - b0 * b0)
            sig_over_e = b_int / max(denom, 1e-300)
            if resolved_flux == "inv_e":
                tot += sig_over_e * (ov1 - ov0)
            else:
                tot += sig_over_e * 0.5 * (ov1 * ov1 - ov0 * ov0)
        if tot > 0.0 and math.isfinite(tot):
            return tot
    if resolved_flux == "inv_e":
        return math.log(max(hi_clip, 1e-6) / max(lo_clip, 1e-6))
    return max(hi_clip - lo_clip, 1e-6)


def _load_heldout_rows_for_pair(
    pair: dict[str, Any],
    plan: dict,
    ucat: dict,
    n_target: int,
    seed: int,
    *,
    e_min: float | None = None,
    e_max: float | None = None,
    resolved_flux: str = "world_native",
) -> tuple[dict, dict[str, Any]]:
    """Stream up to n_target unique held-out rows for one (channel, generator) pair."""
    import torch

    from nutmeg.m2.builder import MultiChanWorldSource

    ws = pair["worlds"]
    w_bounds = [_world_energy_bounds(w) for _, w in ws]
    w_clips = [
        (
            max(lo, float(e_min)) if e_min is not None else lo,
            min(hi, float(e_max)) if e_max is not None else hi,
        )
        for lo, hi in w_bounds
    ]
    if resolved_flux in ("flat", "inv_e") and len(ws) > 1:
        w_clips = _disjointify_flux_windows(w_clips)
        shares = np.array(
            [
                (_world_target_integral(w, lc, hc, resolved_flux) if hc > lc + 1e-9 else 0.0)
                for (_, w), (lc, hc) in zip(ws, w_clips)
            ],
            dtype=np.float64,
        )
    else:
        shares = np.array([max(float(w.get("share", 1.0)), 1e-12) for _, w in ws], dtype=np.float64)
    shares = shares / max(float(shares.sum()), 1e-30)
    quotas = np.floor(shares * n_target).astype(np.int64)
    rem = int(n_target - int(quotas.sum()))
    if rem > 0:
        order = np.argsort(-(shares * n_target - quotas))
        for idx in order[:rem]:
            quotas[int(idx)] += 1

    rng = np.random.default_rng(int(seed))
    parts: list[dict] = []
    provenance: list[dict[str, Any]] = []

    for ((wi, w), (w_lo, w_hi), (lo_clip, hi_clip), q_n) in zip(ws, w_bounds, w_clips, quotas.tolist()):
        if q_n <= 0:
            continue
        is_weighted = w.get("weights") == "raw"
        slice_scale = min(10.0, max(w_hi - w_lo, 1e-3) / max(hi_clip - lo_clip, 1e-3))
        # Over-request when slicing a narrow window or replicating weighted GiBUU rows
        raw_need = int(math.ceil(q_n * (1.12 if is_weighted else 1.0) * slice_scale))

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
        tab = w_parts[0] if len(w_parts) == 1 else _pad_cat(w_parts)
        e_col = tab["zp_E0"].double() if "zp_E0" in tab else tab["initial_p4"][:, 0, 0].double()
        # Filter to requested validation window [lo_clip, hi_clip)
        in_win = (e_col >= float(lo_clip) - 1e-9) & (e_col < float(hi_clip))
        st_cfg = w.get("s_term") or {}
        if st_cfg.get("mode") in ("grid", "grid_cc") and isinstance(st_cfg.get("grid"), dict):
            sup = st_cfg["grid"].get("support")
            if sup and len(sup) == 2:
                in_win = in_win & (e_col >= float(sup[0])) & (e_col < float(sup[1]))
        if not bool(in_win.all()):
            keep_idx = in_win.nonzero().flatten()
            if len(keep_idx) == 0:
                continue
            n_pre = int(len(tab["W"]))
            tab = {kk: vv[keep_idx] for kk, vv in tab.items() if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == n_pre}

        tab = _attach_zp_columns_val(
            tab, wi, w, mean_w, plan, rng, apply_s_weighted=(resolved_flux in ("flat", "inv_e"))
        )
        grid_reweighted = False
        if st_cfg.get("mode") in ("grid", "grid_cc") and isinstance(st_cfg.get("grid"), dict):
            g_blk = st_cfg["grid"]
            g_e = np.asarray(g_blk.get("E", []), dtype=np.float64)
            g_del = np.asarray(g_blk.get("Delta", []), dtype=np.float64)
            if g_e.size >= 2 and g_del.shape == g_e.shape and np.all(np.isfinite(g_e)) and np.all(g_del > 0.0):
                if g_blk.get("log_sigma_grid_1e38") is not None:
                    g_sig = np.exp(np.asarray(g_blk["log_sigma_grid_1e38"], dtype=np.float64))
                elif g_blk.get("sigma") is not None:
                    g_sig = np.asarray(g_blk["sigma"], dtype=np.float64)
                else:
                    g_sig = np.ones_like(g_e)
                if g_sig.shape == g_e.shape and np.all(np.isfinite(g_sig)) and np.all(g_sig > 0.0):
                    target_w = g_del * g_sig
                else:
                    target_w = g_del
                e_rows = (
                    tab["zp_E0"].double().numpy()
                    if "zp_E0" in tab
                    else tab["initial_p4"][:, 0, 0].double().numpy()
                )
                g_idx = np.argmin(np.abs(e_rows[:, None] - g_e[None, :]), axis=1)
                zp_w_cur = tab["zp_w"].double().numpy()
                wsum_by_cell = np.bincount(g_idx, weights=zp_w_cur, minlength=g_e.size).astype(np.float64)
                cell_scale = np.where(wsum_by_cell > 0.0, target_w / np.maximum(wsum_by_cell, 1e-300), 0.0)
                w_new = zp_w_cur * cell_scale[g_idx]
                w_mean = float(np.mean(w_new))
                if math.isfinite(w_mean) and w_mean > 0.0:
                    tab["zp_w"] = torch.as_tensor(w_new / w_mean, dtype=torch.float64)
                    grid_reweighted = True

        n_after = int(len(tab["W"]))
        if n_after > q_n:
            perm = torch.from_numpy(rng.permutation(n_after)[:q_n].astype(np.int64))
            tab = {kk: vv[perm] for kk, vv in tab.items() if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == n_after}

        # Importance-reweight truth only when world's source spectrum differs from resolved target flux
        src_kind = _world_source_flux_kind(w)
        if resolved_flux in ("flat", "inv_e") and src_kind in ("flat", "inv_e") and src_kind != resolved_flux:
            e_r = tab["zp_E0"].double().numpy() if "zp_E0" in tab else tab["initial_p4"][:, 0, 0].double().numpy()
            mult = (1.0 / np.clip(e_r, 0.05, None)) if resolved_flux == "inv_e" else np.clip(e_r, 0.05, None)
            w_cur = tab["zp_w"].double().numpy() * mult
            w_mean = float(np.mean(w_cur))
            if math.isfinite(w_mean) and w_mean > 0.0:
                tab["zp_w"] = torch.as_tensor(w_cur / w_mean, dtype=torch.float64)

        if resolved_flux in ("flat", "inv_e") and len(ws) > 1:
            w_cur = tab["zp_w"].double().numpy()
            w_sum = float(np.sum(w_cur))
            if math.isfinite(w_sum) and w_sum > 0.0:
                tab["zp_w"] = torch.as_tensor(w_cur * (float(q_n) / w_sum), dtype=torch.float64)

        parts.append(tab)
        provenance.append(
            dict(
                world_tag=w["tag"],
                wi=wi,
                quota=q_n,
                window_gev=[float(lo_clip), float(hi_clip)],
                source_flux_kind=src_kind,
                raw_val=got_val,
                raw_test=got_test,
                final_rows=int(len(tab["W"])),
                grid_cell_reweighted=grid_reweighted,
            )
        )

    if not parts:
        raise RuntimeError(f"Zero held-out rows loaded for {pair['channel']} / {pair['generator']}")

    merged = parts[0] if len(parts) == 1 else _pad_cat(parts)
    if resolved_flux in ("flat", "inv_e") and len(parts) > 1:
        w_m = merged["zp_w"].double().numpy()
        wm_mean = float(np.mean(w_m))
        if math.isfinite(wm_mean) and wm_mean > 0.0:
            merged["zp_w"] = torch.as_tensor(w_m / wm_mean, dtype=torch.float64)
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
    """Convert lab-frame M2 events into the standard observables_from_arrays() table."""
    from nutmeg.observables.extract import observables_from_arrays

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
        fine_structure=True,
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
    k_max_slots: int = 450_000,
) -> dict[str, Any]:
    """Sample one chunk; if cc_only_reject=True, apply exact context-preserving CC rejection in C.sample."""
    import torch

    from nutmeg.m2.channels import CHANNELS, cc_lepton_pdg
    from nutmeg.m2.fast_inference import pad_slot_dim, partition_sorted_k_buckets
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
    init_d = _init_features(rows_d)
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

    B_live = int(len(n_slots))
    M_global = int(n_slots.max().item())
    slot_keys = ("classes", "slot_mask", "modes", "variable", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "p", "p_true")
    set_lepton_chart(ucat, channel, device)
    proxy_tbl = ucat["proxy_class"].to(device).long()
    q_tbl = ucat["q"].to(device).long()
    expected_ledger = tbl.init_tensor.to(device)[None]

    buckets = partition_sorted_k_buckets(n_slots, int(k_max_slots))
    flag_names = (
        "native", "nonfinite", "roster", "remnant_support", "positive_energy",
        "on_shell", "ledger", "cm_closure", "lab_closure", "lab_positive_energy", "vm_exhausted",
    )
    flag_counts: dict[str, int] = {fn: 0 for fn in flag_names}
    n_k_fail_tot = 0
    n_valid_tot = 0
    valid_src_parts: list[torch.Tensor] = []
    p4_lab_parts: list[torch.Tensor] = []
    pdg_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    init_p4_parts: list[torch.Tensor] = []
    lc_parts: list[torch.Tensor] = []
    cc_parts: list[torch.Tensor] = []
    os_parts: list[torch.Tensor] = []
    ledger_ok_parts: list[torch.Tensor] = []

    for bi, b_idx in enumerate(buckets):
        if len(buckets) == 1:
            phys_b = phys_d
            M = M_global
        else:
            phys_b = {
                kk: (vv[b_idx] if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == B_live else vv)
                for kk, vv in phys_d.items()
            }
            M = int(n_slots[b_idx].max().item())

        phys_m = dict(phys_b)
        for sk in slot_keys:
            if sk in phys_m and phys_m[sk].ndim >= 2 and phys_m[sk].shape[1] >= M:
                phys_m[sk] = phys_m[sk][:, :M].contiguous()

        physical_cls = phys_m["classes"].long()
        mask = phys_m["slot_mask"].bool()
        bt_proxy = dict(phys_m, classes=proxy_tbl[physical_cls].to(phys_m["classes"].dtype))
        enc = pack_k_encoded(context(channel, tbl, phys_m), phys_m, zmap)

        g = [torch.Generator(device=device).manual_seed(int(seed) + 100 + bi * 17 + i) for i in range(3)]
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
        support = (~var_last | (_signed_mass_margin(remm, floor_last) > 0)) & (remm[:, 0] > 0)

        finite = (torch.isfinite(p_cm).all(2) | ~mask).all(1)
        positive = ((p_cm[..., 0] > 0) | ~mask).all(1)
        shell_err = (p_cm[..., 0].double().square() - p_cm[..., 1:].double().square().sum(2) - fixed.square()).abs()
        shell_err = shell_err.masked_fill(~mask | var_all, 0.0)
        shell_max = shell_err.amax(1)
        on_shell = shell_max <= 2e-6

        ledger = (q_tbl[cls] * mask[..., None]).sum(1)
        ledger_ok = (ledger == expected_ledger).all(1)

        cm_total = p_cm.double().masked_fill(~mask[..., None], 0.0).sum(1)
        cm_res = cm_total.clone()
        cm_res[:, 0] -= phys_m["W"].double()
        cm_close = cm_res.abs().amax(1)

        p_lab = _to_lab(p_cm.double(), phys_m["P"].double(), phys_m["basis"].double()).masked_fill(~mask[..., None], 0.0)
        incoming = phys_m["initial_p4"].double().sum(1)
        lab_close = (p_lab.sum(1) - incoming).abs().amax(1)
        lab_pos = ((p_lab[..., 0] > 0) | ~mask).all(1)

        flags_b = dict(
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
        fail_b = torch.stack(tuple(flags_b.values())).any(0)
        valid_b = (~fail_b).nonzero().flatten()

        for fk, fv in flags_b.items():
            flag_counts[fk] += int(fv.sum().item())
        n_k_fail_tot += int(fail_b.sum().item())
        nv_b = int(len(valid_b))
        n_valid_tot += nv_b
        if nv_b > 0:
            valid_src_parts.append(live[b_idx[valid_b]].cpu())
            p4_lab_parts.append(pad_slot_dim(p_lab[valid_b], M_global).cpu())
            pdg_parts.append(pad_slot_dim(pdg[valid_b], M_global).cpu())
            mask_parts.append(pad_slot_dim(mask[valid_b], M_global).cpu())
            init_p4_parts.append(phys_m["initial_p4"][valid_b].double().cpu())
            lc_parts.append(lab_close[valid_b].cpu())
            cc_parts.append(cm_close[valid_b].cpu())
            os_parts.append(shell_max[valid_b].cpu())
            ledger_ok_parts.append(ledger_ok[valid_b].cpu())

    if n_valid_tot == 0:
        return dict(
            n_total=B,
            n_c_dead=c_dead_count,
            n_k_fail=n_k_fail_tot,
            n_valid=0,
            n_first_live=n_first_live,
            n_first_cc=n_first_cc,
            cc_attempts_total=cc_attempts_total,
            cc_unresolved=cc_unresolved,
            flags=flag_counts,
            valid_src=torch.empty(0, dtype=torch.long),
            p4_lab=torch.empty(0, M_global, 4, dtype=torch.float64),
            pdg=torch.empty(0, M_global, dtype=torch.int64),
            slot_mask=torch.empty(0, M_global, dtype=torch.bool),
            initial_p4=torch.empty(0, 2, 4, dtype=torch.float64),
            lab_closure=torch.empty(0, dtype=torch.float64),
            cm_closure=torch.empty(0, dtype=torch.float64),
            on_shell_max=torch.empty(0, dtype=torch.float64),
            ledger_ok=torch.empty(0, dtype=torch.bool),
        )

    return dict(
        n_total=B,
        n_c_dead=c_dead_count,
        n_k_fail=n_k_fail_tot,
        n_valid=n_valid_tot,
        n_first_live=n_first_live,
        n_first_cc=n_first_cc,
        cc_attempts_total=cc_attempts_total,
        cc_unresolved=cc_unresolved,
        flags=flag_counts,
        valid_src=torch.cat(valid_src_parts, dim=0),
        p4_lab=torch.cat(p4_lab_parts, dim=0),
        pdg=torch.cat(pdg_parts, dim=0),
        slot_mask=torch.cat(mask_parts, dim=0),
        initial_p4=torch.cat(init_p4_parts, dim=0),
        lab_closure=torch.cat(lc_parts, dim=0),
        cm_closure=torch.cat(cc_parts, dim=0),
        on_shell_max=torch.cat(os_parts, dim=0),
        ledger_ok=torch.cat(ledger_ok_parts, dim=0),
    )


def resolve_validation_contract(saved_ckpt: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    """Resolve energy support, k_backbone, slot_cap, and rate_head from checkpoint contract & registry."""
    try:
        from nutmeg.m2.channels import MAX_ALLOWED_E_HI, resolve_energy_support
        from nutmeg.m2.qmax import resolve_qmax
        from nutmeg.m2.slot_cap import resolve_slot_cap
    except ImportError:
        from nutmeg.m2.channels import MAX_ALLOWED_E_HI, resolve_energy_support
        from nutmeg.m2.qmax import resolve_qmax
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
    qmax = resolve_qmax(ckpt_contract, default=resolve_qmax(registry))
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
        qmax=qmax,
        rate_head=has_rate_head,
        rate_knots=rate_knots,
        campaign_profile=str(ckpt_contract.get("campaign_profile", registry.get("campaign_profile", "v1"))),
    )


def _pick_world_idx_for_energy(e_val: float, pair_worlds: list[tuple[int, dict]]) -> int:
    for wi, w in pair_worlds:
        lo, hi = _world_energy_bounds(w)
        if lo - 1e-9 <= e_val < hi + 1e-9:
            return int(wi)
    return int(pair_worlds[0][0])


def _sample_model_energies_for_flux(
    c,
    channel: str,
    pair_worlds: list[tuple[int, dict]],
    e_lo: float,
    e_hi: float,
    flux_kind: str,
    n_events: int,
    device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample incoming E_beam from flux(E) * RateHeadM2(E) with matching world indices."""
    import torch

    edges = np.geomspace(float(e_lo), float(e_hi), 1025, dtype=np.float64)
    e_mid = np.sqrt(edges[:-1] * edges[1:])
    de = edges[1:] - edges[:-1]
    sig_np = np.empty_like(e_mid)
    wi_mid = np.array([_pick_world_idx_for_energy(float(ev), pair_worlds) for ev in e_mid], dtype=np.int64)
    with torch.no_grad():
        for wi_u in np.unique(wi_mid).tolist():
            mask_u = wi_mid == int(wi_u)
            e_t = torch.as_tensor(e_mid[mask_u], dtype=torch.float64, device=device)
            _, sig_u = c.predict_log_sigma_tot(channel, e_t, int(wi_u))
            sig_np[mask_u] = sig_u.detach().cpu().numpy()

    phi = np.ones_like(e_mid) if flux_kind == "flat" else (1.0 / np.clip(e_mid, 1e-6, None))
    p_bin = np.maximum(de * phi * sig_np, 0.0)
    p_sum = float(np.sum(p_bin))
    if not (math.isfinite(p_sum) and p_sum > 0.0):
        raise RuntimeError(f"Non-positive flux*sigma integral for {channel} on [{e_lo}, {e_hi})")
    p_bin /= p_sum

    rng = np.random.default_rng(int(seed))
    b_idx = rng.choice(len(p_bin), size=int(n_events), p=p_bin)
    e_draws = edges[b_idx] + rng.uniform(0.0, 1.0, size=int(n_events)) * de[b_idx]
    e_draws = np.clip(e_draws, float(e_lo) + 1e-6, float(e_hi) - 1e-6)
    wi_draws = np.array([_pick_world_idx_for_energy(float(ev), pair_worlds) for ev in e_draws], dtype=np.int64)
    return e_draws, wi_draws


def _build_initial_rows_for_energies(
    tpl_row: dict[str, Any],
    tbl,
    e_draws: np.ndarray,
    wi_draws: np.ndarray,
    ndial: int,
    kmag_fn,
    scalar_fn,
) -> dict[str, Any]:
    """Construct CPU initial rows with sampled incoming energies for C.sample(free_s=False)."""
    import torch

    b = int(e_draws.size)
    mt = float(tbl.target_mass)
    base: dict[str, Any] = {}
    for kk, vv in tpl_row.items():
        if torch.is_tensor(vv) and vv.ndim >= 1 and vv.shape[0] == 1:
            reps = [b] + [1] * (vv.ndim - 1)
            base[kk] = vv.repeat(*reps).clone()
        else:
            base[kk] = vv
    s_t = torch.tensor(mt * mt + 2.0 * mt * np.asarray(e_draws, dtype=np.float64), dtype=torch.float64)
    rows_out = _rows_with_s(base, s_t, kmag_fn, scalar_fn)
    rows_out["zp_world"] = torch.as_tensor(wi_draws, dtype=torch.long)
    rows_out["zp_dial"] = torch.zeros((b, 1, int(ndial)), dtype=torch.float32)
    rows_out["zp_sfac"] = torch.ones((b,), dtype=torch.float64)
    return rows_out


# --------------------------------------------------------------------------- Stage 1: GPU Generate
def run_generate(args: argparse.Namespace) -> None:
    import torch

    os.environ["SC_PARSE61"] = str(args.data_dir / "parse" / "parse61")
    os.environ["SC_PARSE65"] = str(args.data_dir / "parse" / "s0p")

    device = torch.device(f"cuda:{args.gpu_index}" if torch.cuda.is_available() else "cpu")

    from nutmeg.m2.channels import CHANNELS, TARGET_INFO, build_unified_open_catalog
    from nutmeg.m2.composition import (
        load_multichan_network_state_dict,
        make_multichan_composition,
    )
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.fast_inference import enable_m2_multichan_fast_inference
    from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    plan = json.loads((args.data_dir / "plan.json").read_text())
    registry = json.loads((args.data_dir / "worlds.json").read_text())
    active_channels = sorted(registry["channels"].keys())

    channels_filter = {c.strip() for c in args.channels.split(",") if c.strip()} if args.channels else None
    gens_filter = {g.strip() for g in args.generators.split(",") if g.strip()} if args.generators else None
    world_tags_filter = {t.strip() for t in args.world_tags.split(",") if t.strip()} if args.world_tags else None
    pairs = _discover_pairs(
        plan,
        channels_filter=channels_filter,
        gens_filter=gens_filter,
        world_tags_filter=world_tags_filter,
        e_min=args.e_min,
        e_max=args.e_max,
    )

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
        rate_mode=str(
            saved.get("contract", {}).get(
                "rate_mode",
                "direct_log_sigma_over_e" if "composition.rate_head.out_proj.weight" in saved["model"] else "s_head_residual",
            )
        ),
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
        qmax=val_contract["qmax"],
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
    fast_meta = enable_m2_multichan_fast_inference(c, ucat, device=device, k_model=k)
    from nutmeg.m2.brc import brc_kmag as _brc_kmag
    from nutmeg.m2.brc import scalar_context as _scalar_context

    print(
        f"[rank={args.worker_id} dev={device}] fast_sample={fast_meta} chunk={args.chunk:,d} k_max_slots={args.k_max_slots:,d}",
        flush=True,
    )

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
            flux_plan = _resolve_pair_flux_plan(
                pair,
                e_min=args.e_min,
                e_max=args.e_max,
                flux_mode=args.flux_mode,
                energy_sampling=args.energy_sampling,
            )
            t_load0 = time.monotonic()
            rows, load_meta = _load_heldout_rows_for_pair(
                pair,
                plan,
                ucat,
                args.n_events,
                pair_seed,
                e_min=flux_plan["e_lo_eff"],
                e_max=flux_plan["e_hi_eff"],
                resolved_flux=flux_plan["resolved_flux"],
            )
            t_load = time.monotonic() - t_load0
            n_rows = int(len(rows["W"]))
            proj, tgt = CHANNELS[ch]
            is_free = bool(c.reactions[ch].free)
            cc_only = pair["selection"] == "cc"

            use_rate_head_energy = (
                args.energy_sampling == "rate_head"
                and getattr(c, "rate_head", None) is not None
                and flux_plan["resolved_flux"] in ("flat", "inv_e")
            )
            if use_rate_head_energy:
                e_draws_all, wi_draws_all = _sample_model_energies_for_flux(
                    c,
                    ch,
                    pair["worlds"],
                    flux_plan["e_lo_eff"],
                    flux_plan["e_hi_eff"],
                    flux_plan["resolved_flux"],
                    n_rows,
                    device,
                    seed=pair_seed + 424242,
                )
                tpl_row = {
                    kk: (vv[:1].clone() if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == n_rows else vv)
                    for kk, vv in rows.items()
                }
            else:
                e_draws_all, wi_draws_all, tpl_row = None, None, None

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
                    p_lab_t = _to_lab(p_cm_t, sub["P"].double(), sub["basis"].double()).masked_fill(~sm_t[..., None], 0.0)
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

                    # Sample generated chunk on GPU (natural RateHeadM2*flux E_beam or forced truth E_beam)
                    t_s0 = time.monotonic()
                    sub_gen = (
                        _build_initial_rows_for_energies(
                            tpl_row,
                            c.reactions[ch],
                            e_draws_all[start:stop],
                            wi_draws_all[start:stop],
                            int(plan["ndial"]),
                            _brc_kmag,
                            _scalar_context,
                        )
                        if use_rate_head_energy
                        else sub
                    )
                    res = _sample_chunk_with_optional_cc_rejection(
                        c,
                        k,
                        context,
                        zmap,
                        k_trainer,
                        ucat,
                        ch,
                        sub_gen,
                        device,
                        seed=pair_seed + start,
                        cc_only_reject=cc_only,
                        max_cc_tries=args.max_cc_tries,
                        k_max_slots=int(args.k_max_slots),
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
                            None
                            if use_rate_head_energy
                            else (sub["zp_w"][res["valid_src"]].double().numpy() if "zp_w" in sub else None)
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
            # Evaluate explicit RateHeadM2 total cross-section sigma(E)/E curve + collect exact truth references
            cs_path = pair_dir / "cross_section.json"
            if getattr(c, "rate_head", None) is not None and pair["worlds"]:
                try:
                    import torch

                    e_lo_c = max(float(flux_plan["e_lo_eff"]), 0.12)
                    e_hi_c = float(flux_plan["e_hi_eff"])
                    e_grid_np = np.geomspace(e_lo_c, min(e_hi_c * 0.995, e_hi_c - 0.02), 200, dtype=np.float64)
                    # Evaluate at matching world index for each E_beam across pair_worlds
                    wi_ref = int(pair["worlds"][0][0])
                    wi_grid = np.array([_pick_world_idx_for_energy(float(ev), pair["worlds"]) for ev in e_grid_np], dtype=np.int64)
                    sig_np = np.empty_like(e_grid_np)
                    with torch.no_grad():
                        for wi_u in np.unique(wi_grid).tolist():
                            mu = wi_grid == int(wi_u)
                            e_t = torch.as_tensor(e_grid_np[mu], dtype=torch.float64, device=device)
                            _, sig_u = c.predict_log_sigma_tot(ch, e_t, int(wi_u))
                            sig_np[mu] = sig_u.detach().cpu().numpy()
                    sig_over_e = (sig_np / e_grid_np).astype(np.float64)
                    # Collect all calibrated truth references for this (channel, generator) across all energy slices
                    t_e_list: list[float] = []
                    t_y_list: list[float] = []
                    t_hw_list: list[float] = []
                    for _wi_all, w_all in enumerate(registry.get("worlds", [])):
                        if w_all.get("channel") != ch:
                            continue
                        if f"{w_all['name']}/{w_all['tune']}" != gen:
                            continue
                        if bool(w_all.get("held_out", False)) or bool(w_all.get("dial_world", False)):
                            continue
                        st_all = w_all.get("s_term") or {}
                        frb = st_all.get("flux_rate_bins") or w_all.get("flux_rate_bins")
                        if isinstance(frb, dict) and frb.get("edges") and frb.get("log_int_target_1e38"):
                            eds = np.asarray(frb["edges"], dtype=np.float64)
                            l_int = np.asarray(frb["log_int_target_1e38"], dtype=np.float64)
                            fk = str(frb.get("flux_kind", "")).lower()
                            for bi in range(len(l_int)):
                                e0, e1 = float(eds[bi]), float(eds[bi + 1])
                                b_int = math.exp(float(l_int[bi]))
                                if fk == "power_law":
                                    pw = float(frb.get("flux_power", -1.0))
                                    eref = float(frb.get("flux_reference_gev", 10.0))
                                    p_eff = pw + 2.0
                                    denom = (
                                        math.pow(eref, -pw) * math.log(e1 / e0)
                                        if abs(p_eff) < 1e-9
                                        else (math.pow(e1, p_eff) - math.pow(e0, p_eff)) / (p_eff * math.pow(eref, pw))
                                    )
                                else:
                                    val_f = float(frb.get("flux_value", 1.0))
                                    denom = 0.5 * val_f * (e1 * e1 - e0 * e0)
                                t_e_list.append(0.5 * (e0 + e1))
                                t_y_list.append(b_int / max(denom, 1e-300))
                                t_hw_list.append(0.5 * (e1 - e0))
                        elif st_all.get("mode") in ("grid", "grid_cc") and isinstance(st_all.get("grid"), dict):
                            g_blk = st_all["grid"]
                            ge = np.asarray(g_blk.get("E", []), dtype=np.float64)
                            if g_blk.get("log_sigma_grid_1e38") is not None:
                                gsig = np.exp(np.asarray(g_blk["log_sigma_grid_1e38"], dtype=np.float64))
                            elif g_blk.get("sigma") is not None:
                                gsig = np.asarray(g_blk["sigma"], dtype=np.float64) * (
                                    float(TARGET_INFO[int(tgt)].A) / 1.0e-38
                                )
                            else:
                                gsig = np.asarray([], dtype=np.float64)
                            if ge.size > 0 and gsig.shape == ge.shape:
                                for ei, si in zip(ge.tolist(), gsig.tolist()):
                                    if ei > 0.0 and si > 0.0:
                                        t_e_list.append(float(ei))
                                        t_y_list.append(float(si / ei))
                                        t_hw_list.append(0.0)
                    if args.e_min is not None or args.e_max is not None:
                        kept_triples = [
                            (ee, yy, hh)
                            for ee, yy, hh in zip(t_e_list, t_y_list, t_hw_list)
                            if (float(e_lo_c) * 0.95 <= ee <= float(e_hi_c) * 1.05)
                        ]
                        t_e_list = [x[0] for x in kept_triples]
                        t_y_list = [x[1] for x in kept_triples]
                        t_hw_list = [x[2] for x in kept_triples]
                    vlines = [[10.0, "10 GeV"]] if e_hi_c > 12.0 else []
                    cs_payload = dict(
                        channel=ch,
                        generator=gen,
                        world_idx=wi_ref,
                        title=rf"Total cross section $\sigma_{{\mathrm{{tot}}}}(E)/E$ — {ch} ({gen})",
                        truth_label=f"Truth H5 / spline ({gen})",
                        model_label=f"M2 step-{step:,d} RateHeadM2 ({gen})",
                        curve_e_gev=e_grid_np.tolist(),
                        curve_sigma_over_e=sig_over_e.tolist(),
                        truth_e_gev=t_e_list,
                        truth_sigma_over_e=t_y_list,
                        truth_x_halfwidth=t_hw_list if any(h > 0.0 for h in t_hw_list) else None,
                        vlines_gev=vlines,
                        log_x=True,
                    )
                    tmp_cs = cs_path.with_suffix(".tmp.json")
                    tmp_cs.write_text(json.dumps(cs_payload, indent=2))
                    os.replace(tmp_cs, cs_path)
                except Exception as exc_cs:
                    print(f"[warn] cross_section.json evaluation failed for {ch}/{gen}: {exc_cs}", flush=True)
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
                e_lo_gev=flux_plan["e_lo_eff"],
                e_hi_gev=flux_plan["e_hi_eff"],
                flux_mode=flux_plan["resolved_flux"],
                flux_label=flux_plan["flux_label"],
                energy_sampling=("rate_head" if use_rate_head_energy else "forced_truth"),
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
                chunk=int(args.chunk),
                k_max_slots=int(args.k_max_slots),
                fast_sample=fast_meta,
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
    """Run the standard nutmeg.evaluation._pair_report full suite for one pair."""
    import matplotlib

    matplotlib.use("Agg")
    from nutmeg.evaluation._pair_report import (
        ValidationRun,
        _json_clean,
        compute_metrics,
        write_key_metrics_page,
        write_master_plot_pdf,
        write_plots,
        write_summary,
    )
    from nutmeg.plotting.validation import collect_saved_figures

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
    cs_path = pair_dir / "cross_section.json"
    cs_curve = json.loads(cs_path.read_text()) if cs_path.exists() else None
    with collect_saved_figures() as collected:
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
            cross_section_curve=cs_curve,
        )
        sample_counts = {
            labels[0]: int(len(truth["projectile_energy_GeV"])),
            labels[1]: int(len(generated["projectile_energy_GeV"])),
        }
        counts_payload = {lbl: {"total": int(n), "selected": int(n)} for lbl, n in sample_counts.items()}
        (pair_dir / "selection_counts.json").write_text(json.dumps(counts_payload, indent=2) + "\n", encoding="utf-8")
        write_key_metrics_page(pair_dir, list(labels), {labels[1]: metrics}, keep_pngs=keep_pngs)
    write_master_plot_pdf(
        pair_dir,
        sample_counts=sample_counts,
        keep_pngs=keep_pngs,
        collected_figures=collected,
    )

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

        scores_blk = metrics.get("scores") if isinstance(metrics.get("scores"), dict) else {}
        cats_blk = scores_blk.get("categories") if isinstance(scores_blk.get("categories"), dict) else {}

        def _sev(val: Any) -> float:
            try:
                fv = float(val)
                return fv if math.isfinite(fv) else float("nan")
            except Exception:
                return float("nan")

        row = dict(
            channel=inv["channel"],
            generator=inv["generator"],
            gen_slug=inv["gen_slug"],
            selection=inv["selection"],
            flux_mode=inv.get("flux_mode", "world_native"),
            flux_label=inv.get("flux_label", ""),
            energy_sampling=inv.get("energy_sampling", "forced_truth"),
            step=inv["step"],
            n_truth=inv["n_truth"],
            n_valid=inv["n_valid"],
            valid_frac=inv["valid_frac"],
            max_lab_closure_GeV=inv["max_lab_closure_GeV"],
            max_on_shell_GeV2=inv["max_on_shell_GeV2"],
            ledger_exact_frac=inv["ledger_exact_frac"],
            inclusive_cc_frac_first_attempt=inv["inclusive_cc_frac_first_attempt"],
            severity_overall=_sev(scores_blk.get("overall")),
            severity_leptonic_inclusive=_sev(cats_blk.get("leptonic_inclusive_kinematics")),
            severity_hadronic_kinematics=_sev(cats_blk.get("hadronic_kinematics")),
            severity_remnant_closure=_sev(cats_blk.get("remnant_closure")),
            projectile_energy_ks=_metric_get(metrics, "projectile_energy_GeV", "ks"),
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

    from nutmeg.plotting import PALETTE, sequential_cmap, theme_colors
    from nutmeg.plotting.validation import validation_style

    theme = theme_colors()

    def _plot_heatmap_grid(filename: str, suptitle: str, specs: list[tuple[str, str, float]], pdf: PdfPages) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(18, 13), constrained_layout=True)
        fig.suptitle(suptitle, fontsize=15, fontweight="bold", color=theme["ink"])
        for ax, (key, title, vmax) in zip(axes.flat, specs):
            mat = _matrix_for(key)
            csv_p = _write_matrix_csv(f"{Path(filename).stem}__{key}", key, mat)
            manifest_rows.append(dict(plot_png=f"plots/{filename}", csv_file=f"plot_data/{csv_p.name}", metric=key, title=title))
            cmap = sequential_cmap(paper=True).copy()
            cmap.set_bad(color=theme["faint"])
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
                        txt_col = "white" if v > 0.65 * vmax else theme["ink"]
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
    counts_tag = f"Truth N={tot_req:,d} | Generated N={tot_events:,d}"

    pdf_out = summary_dir / "summary_plots.pdf"
    style_ctx = validation_style()

    with style_ctx, PdfPages(pdf_out) as pdf:
        # Page 0: Executive Scorecard
        fig = plt.figure(figsize=(15, 10))
        fig.suptitle(
            f"M2 Multi-Channel Step-{step:,d} Full-Matrix Validation Summary "
            f"({len(rows)} pairs, {len(channels)} channels × {len(generators)} generators; {counts_tag})",
            fontsize=13.5,
            fontweight="bold",
            color=theme["ink"],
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
                color=theme["ink"],
                bbox=dict(boxstyle="round,pad=0.5", facecolor=theme["faint"], edgecolor=PALETTE[0]))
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
            cell.set_edgecolor(theme["grid"])
            if ri == 0:
                cell.set_facecolor(PALETTE[0])
                cell.set_text_props(color="white", fontweight="bold")
            elif ri % 2 == 0:
                cell.set_facecolor(theme["faint"])
        if keep_pngs:
            fig.savefig(plots_dir / "00_executive_scorecard.png", dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 1: Lepton & Inclusive Kinematics KS Heatmaps
        med_n = int(round(float(np.median([r.get("n_valid", 0) for r in rows])))) if rows else 0
        n_tag = f"N={med_n // 1000}k/pair" if med_n >= 1000 else f"N={med_n}/pair"
        _plot_heatmap_grid(
            "01_heatmap_kinematics_ks.png",
            f"Lepton & Inclusive Kinematics KS across All {len(channels)} Channels × {len(generators)} Generators (Step {step:,d}, {n_tag}; {counts_tag})",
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
            f"Hadronic, TKI & Remnant KS across All {len(channels)} Channels × {len(generators)} Generators (Step {step:,d}; {counts_tag})",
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
            f"Topology Rate Residuals & Multiplicity W1 across All {len(channels)} Channels × {len(generators)} Generators (Step {step:,d}; {counts_tag})",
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
        fig.suptitle(
            f"Per-Channel Aggregated Physics Agreement (Mean across Active Generators, Step {step:,d}; {counts_tag})",
            fontsize=13,
            fontweight="bold",
            color=theme["ink"],
        )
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
                    vs_vals = [r[k] for r in rows if r["channel"] == ch and r[k] is not None and math.isfinite(r[k])]
                    vals.append(float(np.mean(vs_vals)) if vs_vals else 0.0)
                ax.barh(y + (ki - 1.5) * w_bar, vals, height=w_bar, color=PALETTE[ki % len(PALETTE)], label=lk)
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
        fig.suptitle(
            f"Per-Generator Aggregated Physics Agreement (Mean across Active Channels, Step {step:,d}; {counts_tag})",
            fontsize=13,
            fontweight="bold",
            color=theme["ink"],
        )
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
                    vs_vals = [r[k] for r in rows if r["generator"] == g and r[k] is not None and math.isfinite(r[k])]
                    vals.append(float(np.mean(vs_vals)) if vs_vals else 0.0)
                ax.barh(y + (ki - 1.5) * w_bar, vals, height=w_bar, color=PALETTE[ki % len(PALETTE)], label=lk)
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
        fig.suptitle(
            f"Exact Closure Audit & GiBUU Gauge-Anchored Inclusive P(CC) (Step {step:,d}; {counts_tag})",
            fontsize=13,
            fontweight="bold",
            color=theme["ink"],
        )
        ax = axes[0]
        closures = [max(float(r["max_lab_closure_GeV"]), 1e-16) for r in rows]
        ax.hist(np.log10(closures), bins=25, color=PALETTE[0], edgecolor=theme["ink"], alpha=0.85)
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
            ax2.barh(yy - 0.18, g_pcc, height=0.35, label="GiBUU M2 inclusive P(CC)", color=PALETTE[1])
            ax2.barh(yy + 0.18, ref_pcc, height=0.35, label="Other generators mean truth P(CC)", color=PALETTE[0])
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
    for r in rows:
        print(
            f"  {r['channel']:<10s} {r['generator']:<22s} "
            f"sev(all={r['severity_overall']:.2f} lep={r['severity_leptonic_inclusive']:.2f} "
            f"had={r['severity_hadronic_kinematics']:.2f} rem={r['severity_remnant_closure']:.1f}) "
            f"KS(E={r['projectile_energy_ks']:.4f} pl={r['lepton_p_ks']:.4f} W={r['W_leptonic_ks']:.4f} "
            f"Q2={r['Q2_ks']:.4f} dpT={r['delta_pT_ks']:.4f})",
            flush=True,
        )


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    resolved_prog = prog or (Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "nutmeg validate-matrix")
    ap = argparse.ArgumentParser(
        prog=resolved_prog,
        description=(
            "131k-per-(channel, generator) full-matrix physics validation for NUTMEG M2.\n"
            "Runs split GPU event generation (--stage generate), parallel CPU reporting (--stage report),\n"
            "and cross-matrix aggregation (--stage summarize)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Workflow example:\n"
            f"  {resolved_prog} --stage generate --checkpoint runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/matrix\n"
            f"  {resolved_prog} --stage report --checkpoint runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/matrix --workers 32\n"
            f"  {resolved_prog} --stage summarize --checkpoint runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/matrix"
        ),
    )
    ap.add_argument(
        "--stage",
        choices=["generate", "report", "summarize"],
        required=True,
        help="Pipeline stage to execute (generate, report, or summarize).",
    )
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to M2 checkpoint (.pt).")
    ap.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing worlds.json and parse/.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for pair artifacts and summary matrix.")
    ap.add_argument("--n-events", type=int, default=131072, help="Target events per (channel, generator) pair (default: %(default)s).")
    ap.add_argument("--chunk", type=int, default=16384, help="GPU sampling chunk size (default: %(default)s).")
    ap.add_argument("--k-max-slots", type=int, default=450000, help="Adaptive multiplicity bucket ceiling B*M; 0 disables (default: %(default)s).")
    ap.add_argument("--channels", type=str, default="", help="Optional comma-separated channel filter (default: all active).")
    ap.add_argument("--generators", type=str, default="", help="Optional comma-separated generator filter (default: all active).")
    ap.add_argument("--world-tags", type=str, default="", help="Optional comma-separated world tag filter (e.g. energy-slice isolation).")
    ap.add_argument("--e-min", type=float, default=None, help="Optional lower neutrino energy window in GeV (default: None).")
    ap.add_argument("--e-max", type=float, default=None, help="Optional upper neutrino energy window in GeV (default: None).")
    ap.add_argument(
        "--flux-mode",
        type=str,
        default="auto",
        choices=["auto", "flat", "inv_e", "world_native"],
        help=(
            "Target physical flux shape reflected consistently in both truth and model samples (default: %(default)s). "
            "'auto' is required for mixed/energy-sliced sweeps (uses inv_e/flat on reweightable worlds and "
            "world_native on flux_tilt worlds); 'flat'/'inv_e' fail fast on flux_tilt worlds."
        ),
    )
    ap.add_argument(
        "--energy-sampling",
        type=str,
        default="rate_head",
        choices=["rate_head", "forced_truth"],
        help="Sample incoming E_beam from flux*RateHeadM2 ('rate_head') or copy truth E_beam 1:1 ('forced_truth') (default: %(default)s).",
    )
    ap.add_argument("--gpu-index", type=int, default=0, help="CUDA device index for --stage generate (default: %(default)s).")
    ap.add_argument("--worker-id", type=int, default=0, help="Worker ID for multi-GPU claim queues (default: %(default)s).")
    ap.add_argument("--workers", type=int, default=32, help="Parallel CPU workers for --stage report (default: %(default)s).")
    ap.add_argument("--bins", type=int, default=50, help="Histogram bin count for report metrics and plots (default: %(default)s).")
    ap.add_argument(
        "--plot-detail",
        type=str,
        default="full",
        choices=["full", "summary", "auto"],
        help="Plot detail level per pair in --stage report (default: %(default)s).",
    )
    ap.add_argument("--max-cc-tries", type=int, default=20, help="Max CC rejection-resampling attempts for CC-only worlds (default: %(default)s).")
    ap.add_argument("--seed", type=int, default=20261130, help="PRNG seed for generation and reporting (default: %(default)s).")
    ap.add_argument("--use-raw", action="store_true", help="Use raw weights instead of promoted EMA weights (default: False).")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing pair outputs instead of resuming (default: False).")
    ap.add_argument(
        "--keep-pngs",
        action="store_true",
        help="Retain standalone per-page plots/**/*.png files in addition to vector master_plots.pdf (default: False).",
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
