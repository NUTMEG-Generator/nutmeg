"""Validation likelihood and cross-section rate evaluation loop (zero ``_runtime``)."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from ..composition import ChannelRateManager
from ..data.ragged_stream import RaggedTable
from ..geometry.parse_candidates import Cand, rid_base
from ..kinematics import k_compile_policy, k_geometry_multichan, pack_k_encoded
from ..option3_fast import GaugeAnchorCache
from ..slot_cap import DEFAULT_SLOT_CAP, validate_slot_cap
from ..zprime_upgrades import ChannelSTermsManager
from .checkpointing import _clone_tree, _to_device
from .prefetch import side_path_65


@torch.no_grad()
def evaluate_validation(
    data_dir: Path,
    registry: dict,
    c,
    k,
    context,
    zmap,
    k_trainer,
    ucat: dict,
    device: torch.device,
    *,
    val_channels: list[str],
    val_rows: int = 1024,
    rate_mgr: ChannelRateManager | None = None,
    sterms: ChannelSTermsManager | None = None,
    gauge_cache: GaugeAnchorCache | None = None,
    step: int = 1,
    pcc_warmup: int = 0,
    ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
    slot_cap: int | None = None,
    val_cache: dict[tuple, tuple[dict, dict, dict]] | None = None,
) -> dict[str, Any]:
    """Evaluate raw or EMA C + K likelihood on validation shards (sharded across DDP ranks when ddp=True)."""
    cap_eff = (
        int(getattr(k, "slot_cap", getattr(c, "slot_cap", DEFAULT_SLOT_CAP)))
        if slot_cap is None
        else validate_slot_cap(slot_cap)
    )
    results: dict[str, Any] = {}
    worlds = registry["worlds"]
    trained_world_tbl = torch.tensor(
        [
            (not bool(w.get("held_out"))) and (float(w.get("share", 0.0) or 0.0) > 0.0)
            for w in worlds
        ],
        dtype=torch.bool,
        device=device,
    )
    by_gen_k: dict[str, list[float]] = {}
    by_gen_c: dict[str, list[float]] = {}
    local_channels = (
        [ch for i, ch in enumerate(val_channels) if i % int(world_size) == int(rank)]
        if (ddp and int(world_size) > 1)
        else list(val_channels)
    )

    with k_compile_policy(k, eager=True):
        for ch in local_channels:
            pts = sorted((data_dir / "shards").glob(f"ar_mix_{ch}_val_*.pt"))
            if not pts:
                continue
            cache_key = (str(pts[0]), ch, int(cap_eff), int(val_rows))
            cached = val_cache.get(cache_key) if val_cache is not None else None
            if cached is not None:
                rows, phys, geo = cached
                n_take = (
                    int(rows["zp_world"].shape[0])
                    if "zp_world" in rows
                    else next((int(v.shape[0]) for v in rows.values() if torch.is_tensor(v) and v.ndim >= 1), int(val_rows))
                )
            else:
                raw = torch.load(pts[0], map_location="cpu", weights_only=False)
                tab = RaggedTable(raw, "cpu", slot_cap=cap_eff)
                tab.path = str(pts[0])
                sp = side_path_65(pts[0], "train", data_dir / "parse" / "s0p")
                if os.path.isfile(sp):
                    tab.c65 = Cand(sp, len(tab), "cpu", rid_base(str(pts[0])))
                n_take = min(len(tab), int(val_rows))
                rows = tab.gather(torch.arange(n_take, dtype=torch.long))
                phys, geo = k_geometry_multichan(k_trainer, ucat, ch, rows, 55021)
                if val_cache is not None:
                    val_cache[cache_key] = (rows, phys, geo)
            phys_d = _to_device(phys, device)
            geo_d = _to_device(geo, device)
            rows_d = _to_device(rows, device)
            if val_cache is not None and device.type == "cpu":
                phys_d = _clone_tree(phys_d)
                geo_d = _clone_tree(geo_d)
                rows_d = _clone_tree(rows_d)

            enc = pack_k_encoded(context(ch, c.reactions[ch], phys_d), rows_d, zmap)
            kloss, k_out = k.nll(enc, geo_d, aux=0.0)
            knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
            ok_k = geo_d["row_ok"] & torch.isfinite(knll)

            cnll, c_info = c.fast_score_channel(ch, rows_d, node_worlds=None, want_mds_cache=False)
            ok_c = torch.isfinite(cnll) & ~c_info["masked_truth"]

            # Exclude held-out / zero-share worlds (untrained random embeddings!) from primary
            # summary & channel averages so train/* and val_*/* stay 1:1 apples-to-apples.
            zw = rows_d["zp_world"]
            is_trained = torch.where(
                zw >= 0,
                trained_world_tbl[zw.clamp(0, len(worlds) - 1)],
                torch.ones_like(zw, dtype=torch.bool),
            )
            ok_k_tr = ok_k & is_trained
            ok_c_tr = ok_c & is_trained

            ch_rate = float("nan")
            if rate_mgr is not None and getattr(c, "rate_head", None) is not None:
                lpc_val: dict[int, torch.Tensor | None] = {}
                if gauge_cache is not None:
                    if sterms is not None and ch in sterms.by_channel:
                        t_ch = sterms.by_channel[ch]
                        for wi_cc in t_ch.cc_worlds:
                            if step > pcc_warmup:
                                lpc_val[wi_cc] = gauge_cache.get_grid_cc_log_pcc(c, ch, wi_cc, t_ch.pcc_E, step)
                    for wi_cc in rate_mgr.cc_worlds_by_channel.get(ch, []):
                        if wi_cc not in lpc_val and step > pcc_warmup:
                            lpc_val[wi_cc] = gauge_cache.get_grid_cc_log_pcc(
                                c, ch, wi_cc, rate_mgr.specs[wi_cc]["e_grid"], step
                            )
                _, r_st = rate_mgr.loss_and_stats(
                    c,
                    ch,
                    rows_d,
                    mix_mask=None,
                    ok_c=ok_c_tr,
                    lpc_map=lpc_val,
                    step=step,
                    pcc_warmup=pcc_warmup,
                    global_batch=n_take,
                    want_stats=True,
                )
                if r_st["n_rows"] > 0:
                    ch_rate = float(r_st["mean_loss"])

            ch_k = float(knll[ok_k_tr].mean().item()) if bool(ok_k_tr.any()) else float("nan")
            ch_c = float(c_info["nll_list"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_tok = float(c_info["nll_tok"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_mode = float(c_info["nll_mode"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_s = float(c_info["nll_s"][ok_c_tr].mean().item()) if bool(ok_c_tr.any()) else float("nan")
            ch_k_all = float(knll[ok_k].mean().item()) if bool(ok_k.any()) else float("nan")
            ch_c_all = float(c_info["nll_list"][ok_c].mean().item()) if bool(ok_c.any()) else float("nan")
            ch_rec = dict(
                K=round(ch_k, 4),
                C_list=round(ch_c, 4),
                C_tok=round(ch_tok, 4),
                C_mode=round(ch_mode, 4),
                C_s=round(ch_s, 4),
                C_rate=round(ch_rate, 5) if math.isfinite(ch_rate) else float("nan"),
                total_nll=round(ch_k + ch_c, 4),
                total_nll_with_s=round(ch_k + ch_c + ch_s, 4),
                all_rows_total_nll=round(ch_k_all + ch_c_all, 4),
                n=n_take,
                n_trained=int(is_trained.sum().item()),
            )
            if "beam" in rows_d:
                e_beam = rows_d["beam"][:, 0].float()
                for sname, smask in (
                    ("lt8", e_beam < 8.0),
                    ("8_10", (e_beam >= 8.0) & (e_beam < 10.0)),
                    ("ge10", e_beam >= 10.0),
                ):
                    m_tr = is_trained & smask
                    n_tr_s = int(m_tr.sum().item())
                    if n_tr_s > 0:
                        mk_s = ok_k_tr & smask
                        mc_s = ok_c_tr & smask
                        ch_rec[f"n_{sname}"] = n_tr_s
                        ch_rec[f"ok_k_frac_{sname}"] = round(float(mk_s.sum().item()) / float(n_tr_s), 5)
                        if bool(mk_s.any()):
                            ch_rec[f"K_{sname}"] = round(float(knll[mk_s].mean().item()), 4)
                        if bool(mc_s.any()):
                            ch_rec[f"C_list_{sname}"] = round(float(c_info["nll_list"][mc_s].mean().item()), 4)
            results[ch] = ch_rec

            # Per-generator summary (explicitly tracks held-out worlds like GiBUU / hf_qel separately!)
            for wi in torch.unique(zw).tolist():
                gname = f"{worlds[wi]['name']}/{worlds[wi]['tune']}"
                mk = (zw == wi) & ok_k
                mc = (zw == wi) & ok_c
                if bool(mk.any()):
                    by_gen_k.setdefault(gname, []).append(float(knll[mk].mean().item()))
                if bool(mc.any()):
                    by_gen_c.setdefault(gname, []).append(float(c_info["nll_list"][mc].mean().item()))

    if ddp and int(world_size) > 1:
        gathered: list[Any] = [None] * int(world_size)
        dist.all_gather_object(gathered, (results, by_gen_k, by_gen_c))
        merged_results: dict[str, Any] = {}
        merged_gk: dict[str, list[float]] = {}
        merged_gc: dict[str, list[float]] = {}
        for r_part, gk_part, gc_part in gathered:
            merged_results.update(r_part)
            for g, vals in gk_part.items():
                merged_gk.setdefault(g, []).extend(vals)
            for g, vals in gc_part.items():
                merged_gc.setdefault(g, []).extend(vals)
        results = {ch: merged_results[ch] for ch in val_channels if ch in merged_results}
        by_gen_k = merged_gk
        by_gen_c = merged_gc

    gen_summary = {
        g: dict(
            K=round(float(np.mean(by_gen_k[g])), 4) if g in by_gen_k else None,
            C_list=round(float(np.mean(by_gen_c[g])), 4) if g in by_gen_c else None,
        )
        for g in sorted(set(by_gen_k) | set(by_gen_c))
    }
    ch_vals = list(results.values())
    mean_k = float(np.nanmean([v["K"] for v in ch_vals])) if ch_vals else float("nan")
    mean_c = float(np.nanmean([v["C_list"] for v in ch_vals])) if ch_vals else float("nan")
    mean_tok = float(np.nanmean([v["C_tok"] for v in ch_vals])) if ch_vals else float("nan")
    mean_mode = float(np.nanmean([v["C_mode"] for v in ch_vals])) if ch_vals else float("nan")
    mean_s = float(np.nanmean([v["C_s"] for v in ch_vals])) if ch_vals else float("nan")
    finite_rates = [v["C_rate"] for v in ch_vals if math.isfinite(v.get("C_rate", float("nan")))]
    mean_rate = float(np.mean(finite_rates)) if finite_rates else float("nan")
    mean_all = float(np.nanmean([v["all_rows_total_nll"] for v in ch_vals])) if ch_vals else float("nan")
    summary = dict(
        K=round(mean_k, 4),
        C_list=round(mean_c, 4),
        C_tok=round(mean_tok, 4),
        C_mode=round(mean_mode, 4),
        C_s=round(mean_s, 4),
        C_rate=round(mean_rate, 5) if math.isfinite(mean_rate) else float("nan"),
        total_nll=round(mean_k + mean_c, 4),
        total_nll_with_s=round(mean_k + mean_c + mean_s, 4),
        all_rows_total_nll=round(mean_all, 4),
    )
    for sname in ("lt8", "8_10", "ge10"):
        for mkey in ("K", "C_list", "ok_k_frac"):
            key = f"{mkey}_{sname}"
            vals = [float(v[key]) for v in ch_vals if key in v and math.isfinite(float(v[key]))]
            if vals:
                summary[key] = round(float(np.mean(vals)), 5 if mkey == "ok_k_frac" else 4)
    return dict(summary=summary, by_channel=results, by_generator=gen_summary)


# --------------------------------------------------------------------------- Main DDP trainer
