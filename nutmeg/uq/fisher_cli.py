"""Multi-channel ``ZMap`` Fisher metric extractor CLI and library helpers (``nutmeg.uq.fisher_cli``).

Wheel-safe, self-contained v0.1 replacement for ``scripts/extract_m2_multichan_zmap_fisher.py``:
  * Builds ``argparse`` before importing ``numpy``/``torch``/``h5py`` (sub-50 ms ``--help``).
  * Zero ``sys.path`` mutations, zero unexpanded shell-default strings, zero bare ``_runtime`` imports.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np

_SLOT_KEYS = ("classes", "modes", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "variable", "p")


def accumulate_within_world_fisher(
    scores: "np.ndarray",
    world_ids: "np.ndarray",
    *,
    min_rows_per_world: int = 8,
) -> Tuple["np.ndarray", "np.ndarray", int]:
    """Compute exact within-world centered Fisher covariance and raw 2nd moment."""
    import numpy as np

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
    """Return unique non-dial ``(name / release / tune)`` base worlds with representative indices."""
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
    import numpy as np

    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.bytes_):
        return bytes(val).decode("utf-8", errors="replace")
    return str(val)


def inspect_h5_process_coverage(
    h5_paths: Sequence[str | Path],
    *,
    sample_rows: int = 8192,
) -> Dict[str, Any]:
    """Inspect process coverage (``inclusive_cc_nc`` vs ``cc_only``) of v2 H5 shard(s)."""
    import h5py
    import numpy as np

    for p_raw in h5_paths:
        p = Path(p_raw)
        if not p.is_file():
            continue
        with h5py.File(p, "r") as f:
            cov_attr = ""
            if "generator_provenance" in f and "process_coverage" in f["generator_provenance"].attrs:
                cov_attr = _decode_attr(f["generator_provenance"].attrs["process_coverage"]).strip()
            cc_frac: Optional[float] = None
            for split_k in ("train", "val", "test"):
                meta_grp = f.get(f"{split_k}/metadata")
                if meta_grp is not None and "cc" in meta_grp:
                    ds = meta_grp["cc"]
                    n_take = min(int(ds.shape[0]), int(sample_rows))
                    if n_take > 0:
                        cc_arr = np.asarray(ds[:n_take], dtype=bool)
                        cc_frac = float(np.mean(cc_arr))
                        break
            is_cc_only = cov_attr.lower() == "cc_only" or (
                not cov_attr and cc_frac is not None and cc_frac >= 0.999999
            )
            return {
                "inspected_file": str(p),
                "process_coverage": cov_attr or ("cc_only" if is_cc_only else "inclusive_cc_nc"),
                "cc_frac": cc_frac,
                "is_cc_only": bool(is_cc_only),
            }
    return {"inspected_file": None, "process_coverage": "unknown", "cc_frac": None, "is_cc_only": False}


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
) -> Tuple[List[str], List[str], List[int], List[bool], List[Dict[str, Any]]]:
    """Filter base worlds against regex exclusions and CC-only-in-inclusive training mismatches."""
    compiled = [re.compile(pat) for pat in exclude_world_patterns if pat]
    cc_only_bad_labels: Dict[str, Dict[str, Any]] = {}
    if auto_exclude_cc_only_incl and isinstance(plan, dict):
        sel_mode = str(plan.get("selection", "all")).strip().lower()
        if sel_mode != "cc":
            for entry in plan.get("entries", ()):
                if not isinstance(entry, dict) or entry.get("dial_world"):
                    continue
                lbl = f"{entry.get('name')} / {entry.get('release')} / {entry.get('tune')}"
                if lbl in cc_only_bad_labels:
                    continue
                files = entry.get("files") or entry.get("h5_files") or ()
                cov = inspect_h5_process_coverage(files)
                if cov["is_cc_only"]:
                    cc_only_bad_labels[lbl] = cov

    kept_l: List[str] = []
    kept_f: List[str] = []
    kept_r: List[int] = []
    kept_h: List[bool] = []
    excluded: List[Dict[str, Any]] = []
    for lbl, fam, rid, ho in zip(labels, families, rep_world_ids, held_out_flags):
        matched_pat = next((rx.pattern for rx in compiled if rx.search(lbl)), None)
        if matched_pat is not None:
            excluded.append({"label": lbl, "reason": f"pattern:{matched_pat}"})
            continue
        if lbl in cc_only_bad_labels:
            info = cc_only_bad_labels[lbl]
            excluded.append(
                {
                    "label": lbl,
                    "reason": "cc_only_in_inclusive_run",
                    "process_coverage": info.get("process_coverage"),
                    "cc_frac": info.get("cc_frac"),
                }
            )
            continue
        kept_l.append(str(lbl))
        kept_f.append(str(fam))
        kept_r.append(int(rid))
        kept_h.append(bool(ho))
    return kept_l, kept_f, kept_r, kept_h, excluded


def save_fisher_bundle(
    out_path: str | Path,
    *,
    labels: Sequence[str],
    families: Sequence[str],
    held_out: Sequence[bool],
    z_worlds: "np.ndarray",
    j_dial: Optional["np.ndarray"],
    channels: Sequence[str],
    channel_weights: Sequence[float],
    f_total: "np.ndarray",
    f_k: "np.ndarray",
    f_c: "np.ndarray",
    f_total_second: "np.ndarray",
    n_valid_total: "np.ndarray",
    n_valid_k: "np.ndarray",
    n_valid_c: "np.ndarray",
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write standardized multi-channel ``ZMap`` Fisher ``.npz`` bundle."""
    import numpy as np

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "labels": np.asarray(list(labels), dtype=object),
        "families": np.asarray(list(families), dtype=object),
        "held_out": np.asarray(list(held_out), dtype=bool),
        "z_worlds": np.asarray(z_worlds, dtype=np.float64),
        "channels": np.asarray(list(channels), dtype=object),
        "channel_weights": np.asarray(list(channel_weights), dtype=np.float64),
        "f_total": np.asarray(f_total, dtype=np.float64),
        "f_k": np.asarray(f_k, dtype=np.float64),
        "f_c": np.asarray(f_c, dtype=np.float64),
        "f_total_second": np.asarray(f_total_second, dtype=np.float64),
        "n_valid_total": np.asarray(n_valid_total, dtype=np.int64),
        "n_valid_k": np.asarray(n_valid_k, dtype=np.int64),
        "n_valid_c": np.asarray(n_valid_c, dtype=np.int64),
        "metadata_json": np.asarray(json.dumps(metadata or {}, sort_keys=True)),
    }
    if j_dial is not None:
        payload["j_dial"] = np.asarray(j_dial, dtype=np.float64)
    np.savez_compressed(out, **payload)
    return out


def load_fisher_bundle(path: str | Path) -> Dict[str, Any]:
    """Load a saved multi-channel ``ZMap`` Fisher ``.npz`` bundle into a dictionary."""
    import numpy as np

    with np.load(Path(path), allow_pickle=True) as zf:
        out: Dict[str, Any] = {k: zf[k] for k in zf.files}
    if "metadata_json" in out:
        out["metadata"] = json.loads(str(out["metadata_json"]))
    else:
        out["metadata"] = {}
    return out


def resolve_ckpt_model_spec(ckpt: Dict[str, Any], registry: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve energy support, ``k_backbone``, ``slot_cap``, ``qmax``, and ``RateHeadM2`` contract."""
    from nutmeg.m2.channels import resolve_energy_support
    from nutmeg.m2.qmax import resolve_qmax
    from nutmeg.m2.slot_cap import resolve_slot_cap

    ck_args = ckpt.get("args") if isinstance(ckpt.get("args"), dict) else {}
    allow_hi = bool(ck_args.get("allow_high_e_beyond_9_gev", registry.get("allow_high_e_beyond_9_gev", False)))
    e_lo, e_hi = resolve_energy_support(
        ck_args.get("e_lo", registry.get("e_lo")),
        ck_args.get("e_hi", registry.get("e_hi")),
        allow_high_e_beyond_9_gev=allow_hi,
    )
    slot_cap = resolve_slot_cap(ck_args.get("slot_cap", registry.get("slot_cap", 33)))
    qmax = resolve_qmax(ck_args.get("qmax", registry.get("qmax", 10.0)))
    k_backbone = str(ck_args.get("k_backbone", registry.get("k_backbone", "base")))
    model_sd = ckpt.get("model", {})
    has_rh = any(str(k).startswith("composition.rate_head.") for k in model_sd.keys()) or bool(
        ck_args.get("rate_head", False)
    )
    return {
        "e_lo": float(e_lo),
        "e_hi": float(e_hi),
        "allow_high_e_beyond_9_gev": allow_hi,
        "slot_cap": int(slot_cap),
        "qmax": float(qmax),
        "k_backbone": k_backbone,
        "rate_head": has_rh,
        "rate_knots": int(ck_args.get("rate_knots", registry.get("rate_knots", 5))),
        "rate_mode": str(ck_args.get("rate_mode", registry.get("rate_mode", "s_head_residual"))),
        "campaign_profile": str(ck_args.get("campaign_profile", registry.get("campaign_profile", "multichan"))),
    }


class _RaggedShardReader:
    """Self-contained ragged AR shard + optional S0P parse-sidecar reader (zero ``_runtime`` imports)."""

    def __init__(self, shard_path: Path, slot_cap: int = 33) -> None:
        import numpy as np
        import torch

        d = torch.load(shard_path, map_location="cpu", weights_only=False)
        self.M = int(slot_cap)
        self.n = d["n"].cpu().long()
        self.off = d["off"].cpu().long()
        self.slot = {k: d[k].cpu() for k in _SLOT_KEYS if k in d}
        skip = set(_SLOT_KEYS) | {"n", "off", "meta", "props_ids", "props"}
        self.row = {k: v.cpu() for k, v in d.items() if k not in skip and torch.is_tensor(v)}
        self.props = None
        if "props_ids" in d and "props" in d:
            ids = d["props_ids"].long().cpu()
            props = torch.zeros(int(ids.max()) + 1, d["props"].shape[-1], dtype=d["props"].dtype)
            props[ids] = d["props"].cpu()
            self.props = props

        # Optional S0P parse sidecar
        self._cand: Optional[Dict[str, Any]] = None
        s0p_root = os.environ.get("SC_PARSE65")
        cand_paths = []
        if s0p_root:
            cand_paths.append(Path(s0p_root) / "parse" / f"train__{shard_path.stem}.npz")
        cand_paths.append(shard_path.parent.parent / "parse" / f"train__{shard_path.stem}.npz")
        for cp in cand_paths:
            if cp.is_file():
                z = np.load(cp)
                ptr = z["c_ptr"].astype(np.int64)
                c_tot = int(ptr[-1])
                pad = lambda a: a if c_tot else np.zeros((1,) + a.shape[1:], a.dtype)  # noqa: E731
                self._cand = {
                    "base": (zlib.crc32(shard_path.stem.encode()) & 0xFFFFFF) << 32,
                    "width": int(os.environ.get("SC_C65_K", "320")),
                    "ptr": torch.from_numpy(ptr),
                    "H": torch.from_numpy(z["row_H"].astype(np.float32))
                    if "row_H" in z
                    else torch.zeros(len(self.n)),
                    "mask": torch.from_numpy(pad(z["c_mask"].astype(np.uint64).astype(np.int64))),
                    "pi": torch.from_numpy(pad(z["c_pi"].astype(np.float32))),
                    "s": torch.from_numpy(pad(z["c_s"].astype(np.float32))),
                    "level": torch.from_numpy(pad(z["c_level"].astype(np.int64))),
                    "inner": torch.from_numpy(pad(z["c_inner"].astype(np.int64).reshape(-1, 3))),
                    "vclass": torch.from_numpy(
                        pad(z["c_vclass"].astype(np.int64) if "c_vclass" in z else np.full(c_tot, -1, np.int64))
                    ),
                }
                break

    def __len__(self) -> int:
        return int(len(self.n))

    def gather(self, idx: Any) -> Dict[str, Any]:
        import torch

        idx = idx.long()
        n = self.n[idx]
        ar = torch.arange(self.M)
        valid = ar[None] < n[:, None]
        pos = torch.where(valid, self.off[idx][:, None] + ar[None], torch.zeros_like(valid, dtype=torch.long))
        out = {k: v[idx] for k, v in self.row.items()}
        for k, v in self.slot.items():
            g = v[pos]
            mask = valid.view(valid.shape + (1,) * (g.dim() - 2))
            out[k] = torch.where(mask, g, torch.zeros((), dtype=g.dtype))
        out["slot_mask"] = valid
        if "initial_properties" not in out and self.props is not None and "initial_species_id" in out:
            out["initial_properties"] = self.props[out["initial_species_id"].long()]
        if self._cand is not None:
            c = self._cand
            lo, hi = c["ptr"][idx], c["ptr"][idx + 1]
            nc = hi - lo
            arc = torch.arange(c["width"])[None]
            vc = arc < nc[:, None]
            pc = torch.where(vc, lo[:, None] + arc, torch.zeros_like(lo)[:, None])
            out["c65_n"] = nc
            out["c65_rid"] = idx + int(c["base"])
            out["c65_H"] = c["H"][idx]
            for k in ("mask", "pi", "s", "level", "inner", "vclass"):
                vt = c[k][pc]
                mk = vc.view(vc.shape + (1,) * (vt.dim() - 2))
                fill = -1 if k in ("inner", "vclass") else 0
                out["c65_" + k] = torch.where(mk, vt, torch.full((), fill, dtype=vt.dtype))
        return out


def _to_dev(obj: Any, device: Any) -> Any:
    import torch

    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_dev(v, device) for k, v in obj.items()}
    return obj


def _extract_on_m2_multichan(args: argparse.Namespace) -> Path:
    import numpy as np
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
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    t0 = time.monotonic()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    registry = json.loads((args.data_dir / "worlds.json").read_text(encoding="utf-8"))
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
        z_worlds = zmap.label_z(rep_t).detach().cpu().double().numpy()
    if not np.all(np.isfinite(z_worlds)):
        raise RuntimeError("Non-finite Z_worlds detected in ZMap embeddings!")

    ndial = int(zmap.ndial)
    zdim = int(zmap.zdim)
    j_dial: Optional[np.ndarray] = None
    if ndial > 0:
        d0 = torch.zeros((1, ndial), dtype=torch.float32, device=device, requires_grad=True)
        zd = zmap.dial(d0)[0]
        j_rows = []
        for zi in range(zdim):
            g_d = torch.autograd.grad(zd[zi], d0, retain_graph=(zi + 1 < zdim))[0][0]
            j_rows.append(g_d.detach().cpu().double().numpy())
        j_dial = np.stack(j_rows, axis=0)

    z_mean_base = torch.tensor(np.mean(z_worlds, axis=0), dtype=torch.float32, device=device)
    nuc_table_dev = ucat["nuc"].to(device)

    f_tot_list, f_k_list, f_c_list, f_sec_list = [], [], [], []
    n_tot_list, n_k_list, n_c_list, ch_w_list = [], [], [], []
    kept_channels: List[str] = []

    with k_compile_policy(k, eager=True):
        for ch in active_channels:
            pts = sorted((args.data_dir / "shards").glob(f"ar_mix_{ch}_{args.split}_*.pt"))
            if not pts:
                continue
            tab = _RaggedShardReader(pts[0], slot_cap=spec["slot_cap"])
            n_take = min(len(tab), int(args.rows_per_channel))
            sk_chunks, sc_chunks, st_chunks = [], [], []
            wk_chunks, wc_chunks, wt_chunks = [], [], []

            for off in range(0, n_take, int(args.chunk)):
                end = min(off + int(args.chunk), n_take)
                rows = tab.gather(torch.arange(off, end, dtype=torch.long))
                phys, geo = k_geometry_multichan(k_trainer, ucat, ch, rows, 55021)
                phys_d = _to_dev(phys, device)
                geo_d = _to_dev(geo, device)
                rows_d = _to_dev(rows, device)
                orig_w = rows_d["zp_world"].long()
                orig_d = rows_d["zp_dial"]
                bsz = int(orig_w.shape[0])

                with torch.no_grad():
                    if args.eval_point == "mean_z":
                        z_eval0 = z_mean_base[None, :].expand(bsz, zdim).clone()
                    else:
                        z_eval0 = zmap(orig_w, orig_d).detach()

                z_free = z_eval0.unsqueeze(1).detach().clone().requires_grad_(True)
                rows_free = dict(rows_d)
                rows_free["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=device)
                rows_free["zp_free"] = z_free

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
                    zpres_last = (
                        geo_d["zpres"][ar, j_last].bool()
                        if "zpres" in geo_d
                        else torch.ones(bsz, dtype=torch.bool, device=device)
                    )
                    ok_last = (
                        geo_d["split_ok"][ar, j_last].bool()
                        if "split_ok" in geo_d
                        else torch.ones(bsz, dtype=torch.bool, device=device)
                    )
                    lxi_last = k_out["lxi"][ar, j_last].to(knll.dtype)
                    act_rem = is_var_rem & zpres_last & ok_last & torch.isfinite(lxi_last)
                    knll_obs = knll + torch.where(act_rem, lxi_last, torch.zeros_like(knll))
                else:
                    knll_obs = knll
                ok_k = geo_d["row_ok"].bool() & torch.isfinite(knll_obs)
                k_loss_sum = torch.where(ok_k, knll_obs, torch.zeros_like(knll_obs)).sum()
                g_k = -torch.autograd.grad(k_loss_sum, z_free, retain_graph=False)[0].squeeze(1)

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
                continue
            fk_w, _, nk = accumulate_within_world_fisher(np.vstack(sk_chunks), np.concatenate(wk_chunks))
            fc_w, _, nc = accumulate_within_world_fisher(np.vstack(sc_chunks), np.concatenate(wc_chunks))
            ft_w, ft_sec, nt = accumulate_within_world_fisher(np.vstack(st_chunks), np.concatenate(wt_chunks))
            kept_channels.append(ch)
            ch_w_list.append(float(registry["channels"][ch].get("channel_weight", 1.0)))
            f_tot_list.append(ft_w)
            f_k_list.append(fk_w)
            f_c_list.append(fc_w)
            f_sec_list.append(ft_sec)
            n_tot_list.append(nt)
            n_k_list.append(nk)
            n_c_list.append(nc)

    if not kept_channels:
        raise RuntimeError("No valid channels were extracted from --data-dir shards.")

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
        "split": str(args.split),
        "rows_per_channel": int(args.rows_per_channel),
        "eval_point": str(args.eval_point),
        "strip_remnant_mass": bool(args.strip_remnant_mass),
        "holdout_gibuu": bool(registry.get("holdout_gibuu", False)),
        "excluded_world_labels": [str(ex["label"]) for ex in excluded_details],
        "exclusion_details": excluded_details,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    return save_fisher_bundle(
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


def build_parser(prog: Optional[str] = None) -> argparse.ArgumentParser:
    """Construct CLI argument parser using stdlib only (sub-50 ms ``--help``)."""
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Extract per-channel ZMap Fisher metric bundles from a multi-channel NUTMEG checkpoint.",
    )
    ap.add_argument("--data-dir", type=Path, required=True, help="Multi-channel data directory containing worlds.json and shards/.")
    ap.add_argument("--ckpt", "--model", dest="ckpt", type=Path, required=True, help="Multi-channel checkpoint (.pt) path.")
    ap.add_argument("--out", type=Path, required=True, help="Output Fisher .npz bundle path.")
    ap.add_argument("--split", default="val", choices=("val", "train"), help="Shard split for Fisher evaluation (default: val).")
    ap.add_argument("--channels", default="", help="Optional comma-separated subset of channels (default: all).")
    ap.add_argument("--rows-per-channel", type=int, default=2048, help="Maximum events per channel (default: 2048).")
    ap.add_argument("--chunk", "--batch-size", dest="chunk", type=int, default=256, help="Microbatch size for score autograd (default: 256).")
    ap.add_argument("--eval-point", default="row_world", choices=("row_world", "mean_z"), help="z' evaluation point per row.")
    ap.add_argument("--no-ema", dest="use_ema", action="store_false", help="Use raw weights instead of EMA shadow weights.")
    ap.set_defaults(use_ema=True)
    ap.add_argument("--keep-remnant-mass", dest="strip_remnant_mass", action="store_false", help="Keep unobservable lxi_rem in K NLL.")
    ap.set_defaults(strip_remnant_mass=True)
    ap.add_argument("--exclude-world-patterns", default="", help="Comma-separated regexes matching base world labels to exclude.")
    ap.add_argument(
        "--no-auto-exclude-cc-only-incl",
        dest="auto_exclude_cc_only_incl",
        action="store_false",
        help="Disable automatic exclusion of CC_only H5 banks trained with selection!='cc'.",
    )
    ap.set_defaults(auto_exclude_cc_only_incl=True)
    ap.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, or cuda:<idx> (default: auto).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.device == "auto":
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    out_p = _extract_on_m2_multichan(args)
    print(f"Saved multi-channel ZMap Fisher bundle -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
