#!/usr/bin/env python3
"""Extract per-channel ZMap Fisher matrices F_c, world embeddings Z, and dial Jacobian
from a trained multi-channel m2_multichan checkpoint (run_allgen or run_nogibuu).

Computes the exact per-event observable score vectors:
    s_K(x_i) = -grad_{z'} NLL_{K,obs}(x_i | z')   (optional remnant-mass lxi_rem stripped)
    s_C(x_i) = -grad_{z'} NLL_{C,list}(x_i | z')
    s_tot(x_i) = s_K(x_i) + s_C(x_i)
in a single vectorized autograd pass per chunk via m2_multichan's free-z' path
(zp_world = -1, zp_free = z_eval [B, 1, zdim]), then accumulates the exact within-world
centered Fisher covariance:
    F_c = E_w [ Cov_{x ~ p_w}( grad_{z'} log p_c(x | z'_w) ) ]   in R^{zdim x zdim}
for every active (projectile, target) channel.

The output .npz bundle plugs directly into:
    python3 scripts/eval_fisher_geometry_prior.py --fisher-npz OUT.npz --holdout-pattern GiBUU --leave-one-out-all --stress-audit

Example (Perlmutter, using the m2_multichan PYTHONPATH from run_nersc_allgen_phaseB.sh):
    PYTHONPATH=... python3 scripts/extract_m2_multichan_zmap_fisher.py \
        --data-dir ${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/data_allgen \
        --ckpt     ${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/run_allgen/checkpoint.pt \
        --out      ${NUTMEG_WORK_DIR:-.}/runs/m2_multichan_20261130/run_allgen/zmap_fisher_ema.npz \
        --rows-per-channel 2048 --chunk 256
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def accumulate_within_world_fisher(
    scores: np.ndarray,
    world_ids: np.ndarray,
    *,
    min_rows_per_world: int = 8,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute exact within-world centered Fisher covariance and raw 2nd moment.

    Because E_{x ~ p_w}[grad_z log p(x | z_w)] = 0 at each world's own z_w,
    subtracting each world's empirical mean score before pooling eliminates
    inter-world mean-bias drift and yields an unbiased Fisher estimator
    F_within = E_w[Cov_{x ~ p_w}(s(x))] alongside F_second = E[s s^T].
    """
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(world_ids, dtype=np.int64).ravel()
    if s.ndim != 2 or s.shape[0] != w.size:
        raise ValueError(f"Expected scores [N, D] and world_ids [N], got {s.shape} and {w.shape}")
    d = s.shape[1]
    finite = np.all(np.isfinite(s), axis=1)
    s = s[finite]
    w = w[finite]
    n_tot = int(s.shape[0])
    if n_tot < 2:
        return np.zeros((d, d), dtype=np.float64), np.zeros((d, d), dtype=np.float64), n_tot

    f_second = (s.T @ s) / float(n_tot)
    f_second = 0.5 * (f_second + f_second.T)

    s_cent_list: List[np.ndarray] = []
    dof_total = 0
    for wi in np.unique(w):
        m = w == wi
        cnt = int(np.sum(m))
        if cnt < int(min_rows_per_world):
            continue
        sw = s[m]
        s_cent_list.append(sw - np.mean(sw, axis=0, keepdims=True))
        dof_total += max(cnt - 1, 1)

    if not s_cent_list or dof_total <= 0:
        sc = s - np.mean(s, axis=0, keepdims=True)
        f_within = (sc.T @ sc) / float(max(n_tot - 1, 1))
    else:
        sc = np.vstack(s_cent_list)
        f_within = (sc.T @ sc) / float(dof_total)
    f_within = 0.5 * (f_within + f_within.T)
    return f_within, f_second, n_tot


def deduplicate_base_worlds(registry: Dict[str, Any]) -> Tuple[List[str], List[str], List[int], List[bool]]:
    """Return unique non-dial (name / release / tune) base worlds with representative indices."""
    worlds = registry["worlds"]
    seen: Dict[str, int] = {}
    labels: List[str] = []
    families: List[str] = []
    rep_world_ids: List[int] = []
    held_out_flags: List[bool] = []
    for wi, w in enumerate(worlds):
        if w.get("dial_world"):
            continue
        lbl = f"{w['name']} / {w['release']} / {w['tune']}"
        if lbl in seen:
            idx = seen[lbl]
            held_out_flags[idx] = held_out_flags[idx] and bool(w.get("held_out", False))
            continue
        seen[lbl] = len(labels)
        labels.append(lbl)
        families.append(str(w["name"]))
        rep_world_ids.append(int(wi))
        held_out_flags.append(bool(w.get("held_out", False)))
    return labels, families, rep_world_ids, held_out_flags


def _decode_attr(val: Any) -> str:
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.bytes_):
        return val.decode("utf-8", errors="replace")
    return str(val)


def inspect_h5_process_coverage(
    src_glob: str,
    *,
    max_rows_fallback: int = 20000,
) -> Dict[str, Any]:
    """Inspect an H5v2 bank's ``/rate`` ``spec_json`` (and empirical ``cc``/``nc`` fallback) for ``CC_only`` coverage."""
    files = sorted(glob.glob(str(src_glob)))
    out: Dict[str, Any] = {
        "file": files[0] if files else None,
        "process_coverage": None,
        "cc_frac": None,
        "nc_frac": None,
        "is_cc_only": False,
    }
    if not files:
        return out
    import h5py

    with h5py.File(files[0], "r") as h:
        coverages: List[str] = []
        if "rate" in h:
            raw_spec = h["rate"].attrs.get("spec_json")
            if raw_spec is not None:
                try:
                    spec = json.loads(_decode_attr(raw_spec))
                    for grp in spec.get("groups", []) or []:
                        cov = (grp.get("nuisance") or {}).get("process_coverage") or (
                            grp.get("exposure_domain") or {}
                        ).get("process_coverage")
                        if cov:
                            coverages.append(str(cov))
                except Exception:
                    pass
            direct_cov = h["rate"].attrs.get("process_coverage")
            if direct_cov is not None and not coverages:
                coverages.append(_decode_attr(direct_cov))
        if not coverages and "process_coverage" in h.attrs:
            coverages.append(_decode_attr(h.attrs["process_coverage"]))

        if coverages:
            uniq_cov = sorted(set(coverages))
            out["process_coverage"] = uniq_cov[0] if len(uniq_cov) == 1 else ",".join(uniq_cov)
            if all(c.strip().lower() == "cc_only" for c in uniq_cov):
                out["is_cc_only"] = True

        # Empirical fallback / confirmation from train/metadata/{cc,nc}
        if "train" in h and "metadata" in h["train"]:
            md = h["train"]["metadata"]
            if "cc" in md:
                n_chk = min(int(md["cc"].shape[0]), int(max_rows_fallback))
                if n_chk > 0:
                    cc_arr = np.asarray(md["cc"][:n_chk], dtype=np.bool_)
                    out["cc_frac"] = float(np.mean(cc_arr))
                    if "nc" in md:
                        nc_arr = np.asarray(md["nc"][:n_chk], dtype=np.bool_)
                        out["nc_frac"] = float(np.mean(nc_arr))
                    else:
                        out["nc_frac"] = 1.0 - out["cc_frac"]
                    if out["process_coverage"] is None and out["cc_frac"] >= 0.999 and (out["nc_frac"] or 0.0) <= 0.001:
                        out["is_cc_only"] = True
    return out


def filter_base_worlds_by_contract(
    labels: Sequence[str],
    families: Sequence[str],
    rep_world_ids: Sequence[int],
    held_out_flags: Sequence[bool],
    *,
    plan: Optional[Dict[str, Any]] = None,
    registry: Optional[Dict[str, Any]] = None,
    exclude_world_patterns: Sequence[str] = (),
    auto_exclude_cc_only_incl: bool = True,
    primary_channel: str = "nu14_Ar40",
) -> Tuple[List[str], List[str], List[int], List[bool], List[Dict[str, Any]]]:
    """Filter base worlds consistently for both Fisher and world-rates extraction.

    Excludes:
      1. Any label matching an explicit regex in ``exclude_world_patterns``.
      2. When ``auto_exclude_cc_only_incl=True`` and ``plan`` is supplied, any world whose
         training selection is inclusive (``selection != 'cc'``) yet whose underlying H5v2 bank
         has ``process_coverage == 'CC_only'`` (such as upstream Pittsburgh 2019 ``G18_02a`` and
         ``NuWro``), which otherwise learn ``P_gen(CC) == 1.0`` without ``option3`` conditioning
         and would poison both ``BLogSplineRateModel`` and ``T1``/Stage-1 inclusive contracts.
         Genuine ``option3``-conditioned ``selection == 'cc'`` worlds (e.g. GiBUU) are kept!
    """
    compiled_rx = [re.compile(str(pat)) for pat in exclude_world_patterns if str(pat).strip()]

    # Index plan entries by base world label, prioritizing primary_channel (nu14_Ar40) then others.
    plan_entries_by_lbl: Dict[str, List[Dict[str, Any]]] = {}
    if plan is not None:
        for entry in plan.get("worlds", []) or []:
            if entry.get("dial_world"):
                continue
            lbl = f"{entry['name']} / {entry['release']} / {entry['tune']}"
            plan_entries_by_lbl.setdefault(lbl, []).append(entry)

    reg_worlds = (registry or {}).get("worlds", []) or []

    kept_labels: List[str] = []
    kept_families: List[str] = []
    kept_rep_ids: List[int] = []
    kept_held_out: List[bool] = []
    excluded_details: List[Dict[str, Any]] = []

    for lbl, fam, rwid, ho in zip(labels, families, rep_world_ids, held_out_flags):
        matched_pat = next((rx.pattern for rx in compiled_rx if rx.search(lbl)), None)
        if matched_pat is not None:
            excluded_details.append(
                {
                    "label": lbl,
                    "rep_world_id": int(rwid),
                    "reason": "explicit_exclude_pattern",
                    "pattern": matched_pat,
                }
            )
            continue

        if auto_exclude_cc_only_incl and plan is not None:
            entries = plan_entries_by_lbl.get(lbl, [])
            # Check primary_channel entries first, then remaining channels (e.g. CH-only worlds like NUWRO_SF)
            ordered = sorted(entries, key=lambda e: (0 if str(e.get("channel")) == primary_channel else 1, str(e.get("channel", ""))))
            sel = str(reg_worlds[int(rwid)].get("selection", "incl")) if int(rwid) < len(reg_worlds) else "incl"
            if ordered:
                sel = str(ordered[0].get("selection", sel))
            if sel != "cc":
                cc_only_hit: Optional[Dict[str, Any]] = None
                checked_globs: set[str] = set()
                for e in ordered:
                    if str(e.get("selection", "incl")) == "cc":
                        continue
                    src_glob = str((e.get("source") or {}).get("glob", ""))
                    if not src_glob or src_glob in checked_globs:
                        continue
                    checked_globs.add(src_glob)
                    cov = inspect_h5_process_coverage(src_glob)
                    if cov["is_cc_only"]:
                        cc_only_hit = {
                            "channel": str(e.get("channel", "")),
                            "selection": str(e.get("selection", "incl")),
                            "process_coverage": cov["process_coverage"],
                            "cc_frac": cov["cc_frac"],
                            "file": cov["file"],
                        }
                        break
                    # Once primary_channel has an explicit non-CC_only H5 check, no need to scan all other channels
                    if str(e.get("channel")) == primary_channel and cov["file"] is not None:
                        break
                if cc_only_hit is not None:
                    excluded_details.append(
                        {
                            "label": lbl,
                            "rep_world_id": int(rwid),
                            "reason": "cc_only_trained_as_inclusive",
                            **cc_only_hit,
                        }
                    )
                    continue

        kept_labels.append(str(lbl))
        kept_families.append(str(fam))
        kept_rep_ids.append(int(rwid))
        kept_held_out.append(bool(ho))

    return kept_labels, kept_families, kept_rep_ids, kept_held_out, excluded_details


def save_fisher_bundle(
    out_path: Path,
    *,
    labels: Sequence[str],
    families: Sequence[str],
    held_out: Sequence[bool],
    z_worlds: np.ndarray,
    j_dial: Optional[np.ndarray],
    channels: Sequence[str],
    channel_weights: Sequence[float],
    f_total: np.ndarray,
    f_k: np.ndarray,
    f_c: np.ndarray,
    f_total_second: np.ndarray,
    n_valid_total: np.ndarray,
    n_valid_k: np.ndarray,
    n_valid_c: np.ndarray,
    metadata: Dict[str, Any],
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "labels": np.asarray(list(labels), dtype=object),
        "families": np.asarray(list(families), dtype=object),
        "held_out": np.asarray(list(held_out), dtype=np.bool_),
        "Z_worlds": np.asarray(z_worlds, dtype=np.float64),
        "channels": np.asarray(list(channels), dtype=object),
        "channel_weights": np.asarray(list(channel_weights), dtype=np.float64),
        "F_total": np.asarray(f_total, dtype=np.float64),
        "F_k": np.asarray(f_k, dtype=np.float64),
        "F_c": np.asarray(f_c, dtype=np.float64),
        "F_total_second": np.asarray(f_total_second, dtype=np.float64),
        "n_valid_total": np.asarray(n_valid_total, dtype=np.int64),
        "n_valid_k": np.asarray(n_valid_k, dtype=np.int64),
        "n_valid_c": np.asarray(n_valid_c, dtype=np.int64),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    if j_dial is not None:
        payload["J_dial"] = np.asarray(j_dial, dtype=np.float64)
    np.savez(out_path, **payload)
    return out_path


def load_fisher_bundle(npz_path: Path | str) -> Dict[str, Any]:
    """Load an extracted m2_multichan ZMap + per-channel Fisher bundle."""
    d = np.load(npz_path, allow_pickle=True)
    ch_names = [str(x) for x in d["channels"]]
    return {
        "labels": [str(x) for x in d["labels"]],
        "families": [str(x) for x in d["families"]],
        "held_out": np.asarray(d["held_out"], dtype=bool),
        "Z_worlds": np.asarray(d["Z_worlds"], dtype=np.float64),
        "J_dial": np.asarray(d["J_dial"], dtype=np.float64) if "J_dial" in d else None,
        "channels": ch_names,
        "channel_weights": np.asarray(d["channel_weights"], dtype=np.float64),
        "F_total": {ch: np.asarray(d["F_total"][i], dtype=np.float64) for i, ch in enumerate(ch_names)},
        "F_k": {ch: np.asarray(d["F_k"][i], dtype=np.float64) for i, ch in enumerate(ch_names)},
        "F_c": {ch: np.asarray(d["F_c"][i], dtype=np.float64) for i, ch in enumerate(ch_names)},
        "F_total_second": {ch: np.asarray(d["F_total_second"][i], dtype=np.float64) for i, ch in enumerate(ch_names)},
        "n_valid_total": {ch: int(d["n_valid_total"][i]) for i, ch in enumerate(ch_names)},
        "n_valid_k": {ch: int(d["n_valid_k"][i]) for i, ch in enumerate(ch_names)},
        "n_valid_c": {ch: int(d["n_valid_c"][i]) for i, ch in enumerate(ch_names)},
        "metadata": json.loads(str(d["metadata_json"])) if "metadata_json" in d else {},
    }


def resolve_ckpt_model_spec(ckpt: Dict[str, Any], registry: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve energy support, k_backbone, slot_cap, qmax, and RateHeadM2 contract from checkpoint + registry."""
    from nutmeg.m2.channels import resolve_energy_support
    from nutmeg.m2.qmax import resolve_qmax
    from nutmeg.m2.slot_cap import resolve_slot_cap

    ckpt_contract = ckpt.get("contract") or {}
    allow_high_e = bool(
        ckpt_contract.get(
            "allow_high_e_beyond_9_gev",
            registry.get("allow_high_e_beyond_9_gev", False),
        )
    )
    reg_lo, reg_hi = resolve_energy_support(registry, allow_high_e_beyond_9_gev=allow_high_e)
    e_lo_eff, e_hi_eff = resolve_energy_support(
        ckpt_contract,
        default_e_lo=reg_lo,
        default_e_hi=reg_hi,
        allow_high_e_beyond_9_gev=allow_high_e,
    )
    k_backbone = str(ckpt_contract.get("k_backbone", "base"))
    slot_cap = resolve_slot_cap(ckpt_contract, default=resolve_slot_cap(registry))
    qmax = resolve_qmax(ckpt_contract, default=resolve_qmax(registry))
    model_sd = ckpt.get("model") or {}
    has_rate_head = bool(ckpt_contract.get("rate_head", False)) or any(
        str(k_).startswith("composition.rate_head.") for k_ in model_sd
    )
    rate_knots = int(ckpt_contract.get("rate_knots", 5)) if has_rate_head else 5
    rate_mode = str(
        ckpt_contract.get(
            "rate_mode",
            "direct_log_sigma_over_e"
            if any(str(k_).startswith("composition.rate_head.out_proj.") for k_ in model_sd)
            else "s_head_residual",
        )
    )
    return {
        "e_lo": e_lo_eff,
        "e_hi": e_hi_eff,
        "allow_high_e_beyond_9_gev": allow_high_e,
        "k_backbone": k_backbone,
        "slot_cap": int(slot_cap),
        "qmax": float(qmax),
        "rate_head": has_rate_head,
        "rate_knots": rate_knots,
        "rate_mode": rate_mode,
        "campaign_profile": str(ckpt_contract.get("campaign_profile", registry.get("campaign_profile", "v1"))),
    }


def _extract_on_m2_multichan(args: argparse.Namespace) -> None:
    import bld65
    import fastsc as FS
    import torch

    from nutmeg.m2.channels import build_unified_open_catalog
    from nutmeg.m2.composition import (
        load_multichan_network_state_dict,
        make_multichan_composition,
    )
    from nutmeg.m2.kinematics import (
        build_multichan_context,
        build_multichan_k,
        k_compile_policy,
        k_geometry_multichan,
        pack_k_encoded,
    )
    from nutmeg.m2.trainer import ParameterEMA, _to_device, build_zmap_from_registry

    t0 = time.monotonic()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    registry = json.loads((args.data_dir / "worlds.json").read_text())
    all_channels = sorted(registry["channels"].keys())
    if args.channels:
        sel = [x.strip() for x in args.channels.split(",") if x.strip()]
        active_channels = [ch for ch in all_channels if ch in sel]
        if not active_channels:
            raise ValueError(f"None of --channels={sel} found in {all_channels}")
    else:
        active_channels = all_channels

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    step = int(ckpt.get("step", -1))
    spec = resolve_ckpt_model_spec(ckpt, registry)

    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, args.seed, device)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=all_channels,
        device=device,
        seed=args.seed,
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=spec["rate_head"],
        rate_knots=spec["rate_knots"],
        rate_mode=spec["rate_mode"],
        e_lo=spec["e_lo"],
        e_hi=spec["e_hi"],
        slot_cap=spec["slot_cap"],
        allow_high_e_beyond_9_gev=spec["allow_high_e_beyond_9_gev"],
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=args.seed,
        device=device,
        fast_cfg=None,
        compile_k=False,
        k_backbone=spec["k_backbone"],
        slot_cap=spec["slot_cap"],
        qmax=spec["qmax"],
    )
    context = build_multichan_context(ucat, k_backbone=spec["k_backbone"]).to(device)
    context.device_checks = device.type == "cuda"
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})

    load_multichan_network_state_dict(network, ckpt["model"])
    if args.use_ema and "ema" in ckpt:
        ema = ParameterEMA(network, decay=float(ckpt["ema"].get("decay", 0.999)))
        ema.load_state_dict(ckpt["ema"], device=device)
        ema.swap_into(network)
        weight_kind = "ema"
    else:
        weight_kind = "raw"

    network.eval()
    for p_ in network.parameters():
        p_.requires_grad_(False)

    # 1. Exact base-world ZMap embeddings & dial Jacobian at d=0 (preserves CH-only worlds like NUWRO_SF,
    #    while cleanly excluding CC_only-trained-as-inclusive or explicitly excluded worlds!)
    labels_all, families_all, rep_ids_all, held_out_all = deduplicate_base_worlds(registry)
    plan_path = args.data_dir / "plan.json"
    plan_obj = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.exists() else None
    excl_pats = [x.strip() for x in str(getattr(args, "exclude_world_patterns", "")).split(",") if x.strip()]
    labels, families, rep_world_ids, held_out_flags, excluded_details = filter_base_worlds_by_contract(
        labels_all,
        families_all,
        rep_ids_all,
        held_out_all,
        plan=plan_obj,
        registry=registry,
        exclude_world_patterns=excl_pats,
        auto_exclude_cc_only_incl=bool(getattr(args, "auto_exclude_cc_only_incl", True)),
    )
    if excluded_details:
        print(f"Excluding {len(excluded_details)} non-inclusive/filtered base world(s) from Fisher bundle:", flush=True)
        for ex in excluded_details:
            print(f"  - {ex['label']} (reason={ex['reason']}, cov={ex.get('process_coverage')}, cc_frac={ex.get('cc_frac')})", flush=True)
    excluded_label_set = {str(ex["label"]) for ex in excluded_details}
    excluded_reg_ids = np.array(
        sorted(
            wi
            for wi, w in enumerate(registry["worlds"])
            if f"{w['name']} / {w['release']} / {w['tune']}" in excluded_label_set
        ),
        dtype=np.int64,
    )
    with torch.no_grad():
        rep_t = torch.tensor(rep_world_ids, dtype=torch.long, device=device)
        z_worlds = zmap.label_z(rep_t).detach().cpu().double().numpy()  # [N_base, zdim]
    if not np.all(np.isfinite(z_worlds)):
        raise RuntimeError("Non-finite Z_worlds detected in ZMap embeddings!")

    ndial = int(zmap.ndial)
    zdim = int(zmap.zdim)
    j_dial: Optional[np.ndarray] = None
    if ndial > 0:
        d0 = torch.zeros((1, ndial), dtype=torch.float32, device=device, requires_grad=True)
        zd = zmap.dial(d0)[0]  # [zdim]
        j_rows = []
        for zi in range(zdim):
            g_d = torch.autograd.grad(zd[zi], d0, retain_graph=(zi + 1 < zdim))[0][0]
            j_rows.append(g_d.detach().cpu().double().numpy())
        j_dial = np.stack(j_rows, axis=0)  # [zdim, ndial]

    z_mean_base = torch.tensor(np.mean(z_worlds, axis=0), dtype=torch.float32, device=device)
    nuc_table_dev = ucat["nuc"].to(device)

    # 2. Per-channel exact Fisher extraction
    f_tot_list, f_k_list, f_c_list, f_sec_list = [], [], [], []
    n_tot_list, n_k_list, n_c_list, ch_w_list = [], [], [], []
    kept_channels: List[str] = []

    bld65.attach_stream(FS)
    split_tag = args.split

    with k_compile_policy(k, eager=True):
        for ch in active_channels:
            pts = sorted((args.data_dir / "shards").glob(f"ar_mix_{ch}_{split_tag}_*.pt"))
            if not pts:
                print(f"[warn] No {split_tag} shards for {ch}; skipping", flush=True)
                continue
            raw = torch.load(pts[0], map_location="cpu", weights_only=False)
            tab = FS.RaggedTable(raw, "cpu")
            tab.path = str(pts[0])
            tab.c65 = bld65.Cand(bld65.side_path(str(pts[0]), "train"), len(tab), "cpu", bld65.rid_base(str(pts[0])))
            n_take = min(len(tab), int(args.rows_per_channel))

            sk_chunks, sc_chunks, st_chunks = [], [], []
            wk_chunks, wc_chunks, wt_chunks = [], [], []

            for off in range(0, n_take, int(args.chunk)):
                end = min(off + int(args.chunk), n_take)
                rows = tab.gather(torch.arange(off, end, dtype=torch.long))
                phys, geo = k_geometry_multichan(k_trainer, ucat, ch, rows, 55021)
                phys_d = _to_device(phys, device)
                geo_d = _to_device(geo, device)
                rows_d = _to_device(rows, device)

                orig_w = rows_d["zp_world"].long()
                orig_d = rows_d["zp_dial"]
                bsz = int(orig_w.shape[0])

                with torch.no_grad():
                    if args.eval_point == "mean_z":
                        z_eval0 = z_mean_base[None, :].expand(bsz, zdim).clone()
                    else:
                        z_eval0 = zmap(orig_w, orig_d).detach()

                z_free = z_eval0.unsqueeze(1).detach().clone().requires_grad_(True)  # [B, 1, zdim]
                rows_free = dict(rows_d)
                rows_free["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=device)
                rows_free["zp_free"] = z_free

                # K observable score: -grad_{z'} (nll59 + lxi_rem)
                enc = pack_k_encoded(context(ch, c.reactions[ch], phys_d), rows_free, zmap)
                _, k_out = k.nll(enc, geo_d, aux=0.0)
                knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
                if args.strip_remnant_mass and "lxi" in k_out:
                    slot_mask = phys_d["slot_mask"].bool()
                    n_slots = slot_mask.sum(1)
                    dep = (n_slots - 1).clamp_min(0)
                    j_last = (n_slots - 2).clamp_min(0)
                    ar = torch.arange(bsz, device=device)
                    cls_dep = phys_d["classes"].long()[ar, dep]
                    var_dep = phys_d["variable"].bool()[ar, dep]
                    is_var_rem = (n_slots >= 2) & var_dep & nuc_table_dev[cls_dep]
                    zpres_last = geo_d["zpres"][ar, j_last].bool() if "zpres" in geo_d else torch.ones(bsz, dtype=torch.bool, device=device)
                    ok_last = geo_d["split_ok"][ar, j_last].bool() if "split_ok" in geo_d else torch.ones(bsz, dtype=torch.bool, device=device)
                    lxi_last = k_out["lxi"][ar, j_last].to(knll.dtype)
                    act_rem = is_var_rem & zpres_last & ok_last & torch.isfinite(lxi_last)
                    knll_obs = knll + torch.where(act_rem, lxi_last, torch.zeros_like(knll))
                else:
                    knll_obs = knll
                ok_k = geo_d["row_ok"].bool() & torch.isfinite(knll_obs)
                k_loss_sum = torch.where(ok_k, knll_obs, torch.zeros_like(knll_obs)).sum()
                g_k = -torch.autograd.grad(k_loss_sum, z_free, retain_graph=False)[0].squeeze(1)

                # C observable score: -grad_{z'} nll_list (set zp_sfac=0 so returned nll == nll_list with live grad_fn)
                z_free_c = z_eval0.unsqueeze(1).detach().clone().requires_grad_(True)
                rows_free_c = dict(rows_d)
                rows_free_c["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=device)
                rows_free_c["zp_free"] = z_free_c
                rows_free_c["zp_sfac"] = torch.zeros(bsz, dtype=torch.float64, device=device)
                cnll, c_info = c.fast_score_channel(ch, rows_free_c, node_worlds=None, want_mds_cache=False)
                ok_c = torch.isfinite(cnll) & (~c_info["masked_truth"].bool())
                c_loss_sum = torch.where(ok_c, cnll, torch.zeros_like(cnll)).sum()
                g_c = -torch.autograd.grad(c_loss_sum, z_free_c, retain_graph=False)[0].squeeze(1)

                w_np = orig_w.detach().cpu().numpy()
                gk_np = g_k.detach().cpu().double().numpy()
                gc_np = g_c.detach().cpu().double().numpy()
                okk_np = ok_k.detach().cpu().numpy()
                okc_np = ok_c.detach().cpu().numpy()
                if excluded_reg_ids.size > 0:
                    keep_row_np = ~np.isin(w_np, excluded_reg_ids)
                    okk_np = okk_np & keep_row_np
                    okc_np = okc_np & keep_row_np
                okt_np = okk_np & okc_np

                if np.any(okk_np):
                    sk_chunks.append(gk_np[okk_np])
                    wk_chunks.append(w_np[okk_np])
                if np.any(okc_np):
                    sc_chunks.append(gc_np[okc_np])
                    wc_chunks.append(w_np[okc_np])
                if np.any(okt_np):
                    st_chunks.append((gk_np + gc_np)[okt_np])
                    wt_chunks.append(w_np[okt_np])

            if not st_chunks:
                print(f"[warn] Channel {ch} had 0 jointly valid K+C rows; skipping", flush=True)
                continue

            fk_w, _, nk = accumulate_within_world_fisher(np.vstack(sk_chunks), np.concatenate(wk_chunks))
            fc_w, _, nc = accumulate_within_world_fisher(np.vstack(sc_chunks), np.concatenate(wc_chunks))
            ft_w, ft_sec, nt = accumulate_within_world_fisher(np.vstack(st_chunks), np.concatenate(wt_chunks))
            if not (np.all(np.isfinite(ft_w)) and np.all(np.isfinite(fk_w)) and np.all(np.isfinite(fc_w))):
                raise RuntimeError(f"Non-finite Fisher matrix extracted for channel {ch}!")

            kept_channels.append(ch)
            ch_w_list.append(float(registry["channels"][ch].get("channel_weight", 1.0)))
            f_tot_list.append(ft_w)
            f_k_list.append(fk_w)
            f_c_list.append(fc_w)
            f_sec_list.append(ft_sec)
            n_tot_list.append(nt)
            n_k_list.append(nk)
            n_c_list.append(nc)
            print(
                f"  [{ch:14s}] n_tot={nt:4d} tr(F_tot)={np.trace(ft_w):8.3f} "
                f"tr(F_K)={np.trace(fk_w):8.3f} tr(F_C)={np.trace(fc_w):8.3f}",
                flush=True,
            )

    if not kept_channels:
        raise RuntimeError("No valid channels were extracted!")

    meta = {
        "ckpt": str(args.ckpt),
        "data_dir": str(args.data_dir),
        "step": step,
        "e_lo_gev": spec["e_lo"],
        "e_hi_gev": spec["e_hi"],
        "k_backbone": spec["k_backbone"],
        "rate_head": spec["rate_head"],
        "campaign_profile": spec["campaign_profile"],
        "weight_kind": weight_kind,
        "split": split_tag,
        "rows_per_channel": int(args.rows_per_channel),
        "eval_point": str(args.eval_point),
        "strip_remnant_mass": bool(args.strip_remnant_mass),
        "holdout_gibuu": bool(registry.get("holdout_gibuu", False)),
        "excluded_world_labels": [str(ex["label"]) for ex in excluded_details],
        "exclusion_details": excluded_details,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_p = save_fisher_bundle(
        args.out,
        labels=labels,
        families=families,
        held_out=held_out_flags,
        z_worlds=z_worlds,
        j_dial=j_dial,
        channels=kept_channels,
        channel_weights=ch_w_list,
        f_total=np.stack(f_tot_list, axis=0),
        f_k=np.stack(f_k_list, axis=0),
        f_c=np.stack(f_c_list, axis=0),
        f_total_second=np.stack(f_sec_list, axis=0),
        n_valid_total=np.asarray(n_tot_list, dtype=np.int64),
        n_valid_k=np.asarray(n_k_list, dtype=np.int64),
        n_valid_c=np.asarray(n_c_list, dtype=np.int64),
        metadata=meta,
    )
    print(f"Saved multi-channel ZMap Fisher bundle ({len(kept_channels)} channels, {len(labels)} base worlds, {meta['elapsed_s']:.1f}s) -> {out_p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract per-channel ZMap Fisher matrices from an m2_multichan checkpoint.")
    ap.add_argument("--data-dir", type=Path, required=True, help="m2_multichan data dir containing worlds.json and shards/")
    ap.add_argument("--ckpt", type=Path, required=True, help="m2_multichan checkpoint.pt path")
    ap.add_argument("--out", type=Path, required=True, help="Output .npz bundle path")
    ap.add_argument("--split", default="val", choices=("val", "train"), help="Shard split for Fisher evaluation (default: val)")
    ap.add_argument("--channels", default="", help="Optional comma-separated subset of channels (default: all)")
    ap.add_argument("--rows-per-channel", type=int, default=2048, help="Max events per channel (default: 2048)")
    ap.add_argument("--chunk", type=int, default=256, help="Microbatch size for score autograd (default: 256)")
    ap.add_argument("--eval-point", default="row_world", choices=("row_world", "mean_z"), help="z' evaluation point per row")
    ap.add_argument("--no-ema", dest="use_ema", action="store_false", help="Use raw weights instead of EMA shadow weights")
    ap.set_defaults(use_ema=True)
    ap.add_argument("--keep-remnant-mass", dest="strip_remnant_mass", action="store_false", help="Keep unobservable lxi_rem in K NLL")
    ap.set_defaults(strip_remnant_mass=True)
    ap.add_argument(
        "--exclude-world-patterns",
        default="",
        help="Optional comma-separated regexes matching base world labels to exclude from Z_worlds and Fisher",
    )
    ap.add_argument(
        "--no-auto-exclude-cc-only-incl",
        dest="auto_exclude_cc_only_incl",
        action="store_false",
        help="Disable automatic exclusion of CC_only H5 banks trained with selection!='cc'",
    )
    ap.set_defaults(auto_exclude_cc_only_incl=True)
    ap.add_argument("--device", default="cuda", help="cuda or cpu (default: cuda)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    _extract_on_m2_multichan(args)


if __name__ == "__main__":
    main()
