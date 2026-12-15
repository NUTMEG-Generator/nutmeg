"""Checkpoint EMA s_head/P(CC) evaluation and world contract filtering for M2 world rates."""
from __future__ import annotations

import glob
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

from .world_rates_io import (
    CHANNEL,
    integrate_curve_over_bins,
    pchip_eval,
    read_mono_xsec_curve_1e38,
    read_nuisance_exp_binned_xsec_1e38,
)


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



def evaluate_ckpt_ema_shead_and_pcc(
    *,
    worlds_json: Path,
    ckpt_path: Path,
    rep_world_ids: Sequence[int],
    gibuu_base_idx: int,
    e_bnb_mid_gev: np.ndarray,
    de_bnb_gev: Optional[np.ndarray] = None,
    e_lo: Optional[float] = None,
    e_hi: Optional[float] = None,
    device_str: str = "auto",
    seed: int = 42,
    pcc_beam: int = 128,
    pcc_prune: float = 1.0e-8,
) -> Dict[str, Any]:
    """Load EMA checkpoint and compute Z_worlds, log(2 M_T p_C(s(E_b) | z_w)), and exact GiBUU P_C(CC | E_b)."""
    import torch.nn.functional as F

    from nutmeg.m2.channels import build_unified_open_catalog, resolve_energy_support
    from nutmeg.m2.composition import (
        load_multichan_network_state_dict,
        make_multichan_composition,
    )
    from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
    from nutmeg.m2.models.composition_c76 import LOGS_MAX as _LOGS_MAX
    from nutmeg.m2.models.composition_c76 import LOGS_MIN as _LOGS_MIN
    from nutmeg.m2.models.composition_c76 import NMIX as _NMIX
    from nutmeg.m2.models.composition_c76 import U_EPS as _U_EPS
    from nutmeg.m2.option3_fast import _make_energy_grid_init, fast_p_cc_nograd
    from nutmeg.m2.qmax import resolve_qmax
    from nutmeg.m2.slot_cap import resolve_slot_cap
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    if device_str == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    registry = json.loads(worlds_json.read_text(encoding="utf-8"))
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ckpt_contract = ckpt.get("contract") or {}
    allow_high_e = bool(
        ckpt_contract.get(
            "allow_high_e_beyond_9_gev",
            registry.get("allow_high_e_beyond_9_gev", False),
        )
    )
    reg_lo, reg_hi = resolve_energy_support(registry, allow_high_e_beyond_9_gev=allow_high_e)
    ck_lo, ck_hi = resolve_energy_support(
        ckpt_contract,
        default_e_lo=reg_lo,
        default_e_hi=reg_hi,
        allow_high_e_beyond_9_gev=allow_high_e,
    )
    e_lo_eff = ck_lo if e_lo is None else float(e_lo)
    e_hi_eff = ck_hi if e_hi is None else float(e_hi)
    k_backbone = str(ckpt_contract.get("k_backbone", "base"))
    slot_cap = resolve_slot_cap(ckpt_contract, default=resolve_slot_cap(registry))
    qmax = resolve_qmax(ckpt_contract, default=resolve_qmax(registry))
    has_rate_head = bool(ckpt_contract.get("rate_head", False)) or any(
        str(k_).startswith("composition.rate_head.") for k_ in ckpt["model"]
    )
    rate_knots = int(ckpt_contract.get("rate_knots", 5)) if has_rate_head else 5
    rate_mode = str(
        ckpt_contract.get(
            "rate_mode",
            "direct_log_sigma_over_e"
            if any(str(k_).startswith("composition.rate_head.out_proj.") for k_ in ckpt["model"])
            else "s_head_residual",
        )
    )

    all_channels = sorted(registry["channels"].keys())
    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, seed, dev)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=all_channels,
        device=dev,
        seed=seed,
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=has_rate_head,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        slot_cap=slot_cap,
        allow_high_e_beyond_9_gev=allow_high_e,
    )
    k, _ = build_multichan_k(
        zmap,
        seed=seed,
        device=dev,
        fast_cfg=None,
        compile_k=False,
        k_backbone=k_backbone,
        slot_cap=slot_cap,
        qmax=qmax,
    )
    context = build_multichan_context(ucat, k_backbone=k_backbone).to(dev)
    context.device_checks = False
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})

    ckpt_step = int(ckpt.get("step", -1))
    load_multichan_network_state_dict(network, ckpt["model"])
    if "ema" not in ckpt:
        raise RuntimeError(f"Checkpoint {ckpt_path} does not contain EMA shadow weights!")
    ema = ParameterEMA(network, decay=float(ckpt["ema"].get("decay", 0.999)))
    ema.load_state_dict(ckpt["ema"], device=dev)
    ema.swap_into(network)
    network.eval()
    for p_ in network.parameters():
        p_.requires_grad_(False)

    w_count = len(rep_world_ids)
    with torch.no_grad():
        rep_t = torch.tensor(list(rep_world_ids), dtype=torch.long, device=dev)
        z_worlds_t = zmap.label_z(rep_t)  # [W, zdim]
        z_worlds = z_worlds_t.detach().cpu().double().numpy()

        # Exact 2-token initial-state prefix forward for nu14_Ar40 (matches M2MultichanRuntime._s_hidden_state)
        with c.reaction(CHANNEL) as tbl:
            mt = float(tbl.target_mass)
            cls_i = tbl.initial_classes[None].expand(w_count, 2).contiguous()
            e_tok = c.cls(cls_i) + c.role.weight[0]                 # [W, 2, D]
            zc = c.zp_inj(z_worlds_t.to(e_tok.dtype))               # [W, D]
            x = e_tok + zc[:, None] + c.pos.weight[None, :2]        # [W, 2, D]
            for layer in c.tr.layers:
                nx = layer.norm1(x)
                mha = layer.self_attn
                b_, l_, d_ = nx.shape
                h_heads = mha.num_heads
                dh = d_ // h_heads
                qkv = F.linear(nx, mha.in_proj_weight, mha.in_proj_bias)
                q, kk, vv = qkv.view(b_, l_, 3, h_heads, dh).unbind(dim=2)
                a = F.scaled_dot_product_attention(
                    q.transpose(1, 2), kk.transpose(1, 2), vv.transpose(1, 2), is_causal=True
                )
                x = x + mha.out_proj(a.transpose(1, 2).reshape(b_, l_, d_))
                x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
            hs = c.norm(x)[:, 1, :]  # [W, D]

            a_s, mu_s, ls_s = c.s_head(hs).double().split(_NMIX, -1)
            ls_s = ls_s.clamp(_LOGS_MIN, _LOGS_MAX)

            s_mid = torch.tensor(
                mt * mt + 2.0 * mt * np.asarray(e_bnb_mid_gev, dtype=np.float64),
                dtype=torch.float64,
                device=dev,
            )
            u = ((s_mid - float(tbl.s_lo)) / float(tbl.s_hi - tbl.s_lo)).clamp(_U_EPS, 1.0 - _U_EPS)
            y_s = torch.log(u) - torch.log1p(-u)  # [B]
            z_s = (y_s[None, :, None] - mu_s[:, None, :]) * torch.exp(-ls_s[:, None, :])  # [W, B, NMIX]
            lpk_s = -z_s - ls_s[:, None, :] - 2.0 * F.softplus(-z_s)
            lp_y = torch.logsumexp(torch.log_softmax(a_s, -1)[:, None, :] + lpk_s, dim=-1)  # [W, B]
            lp_s = lp_y - torch.log(u)[None, :] - torch.log1p(-u)[None, :] - float(tbl.log_s_span)
            log_2mt_ps = (lp_s + math.log(2.0 * mt)).detach().cpu().numpy()

            # Verify normalization int_{e_lo}^{e_hi} 2 M_T p_C(s(E) | z_w) dE == 1.0
            de_arr = (
                np.asarray(de_bnb_gev, dtype=np.float64)
                if de_bnb_gev is not None
                else np.full(log_2mt_ps.shape[1], 0.05, dtype=np.float64)
            )
            norm_check = np.sum(np.exp(log_2mt_ps) * de_arr[None, :], axis=1)

            # Native C.rate_head cross-section prediction on nu14_Ar40 across all W base worlds
            e_grid_t = torch.tensor(e_bnb_mid_gev, dtype=torch.float64, device=dev)
            if getattr(c, "rate_head", None) is not None:
                log_sig_rh_t, sig_rh_t = c.predict_log_sigma_tot(
                    CHANNEL,
                    e_grid_t[None, :].expand(w_count, -1),
                    rep_t,
                )
                log_sig_native_rh = log_sig_rh_t.detach().cpu().double().numpy()
                sig_native_rh = sig_rh_t.detach().cpu().double().numpy()
            else:
                log_sig_native_rh = None
                sig_native_rh = None

            # Exact KV-cached prefix enumeration for P_C(CC | E_b, z_GiBUU) across all in-support BNB bins
            gibuu_rep_id = int(rep_world_ids[gibuu_base_idx])
            init_gb = _make_energy_grid_init(c, CHANNEL, gibuu_rep_id, e_grid_t, dev)
            res_gb = fast_p_cc_nograd(c, init_gb, prune=pcc_prune, beam=pcc_beam)
            p_cc_gb = res_gb["logP"].exp().detach().cpu().numpy()
            bnd_gb = res_gb["bound"].detach().cpu().numpy()
            rel_bnd_gb = bnd_gb / np.maximum(p_cc_gb, 1e-300)
            if not (np.all(np.isfinite(p_cc_gb)) and np.max(rel_bnd_gb) < 1.0e-3):
                raise RuntimeError(
                    f"GiBUU P_CC enumeration failed certification: max_rel_bound={np.max(rel_bnd_gb):.3e}"
                )

    return {
        "ckpt_step": ckpt_step,
        "e_lo_gev": e_lo_eff,
        "e_hi_gev": e_hi_eff,
        "allow_high_e_beyond_9_gev": bool(allow_high_e),
        "rate_mode": rate_mode,
        "has_rate_head": bool(has_rate_head),
        "device_used": str(dev),
        "z_worlds": z_worlds,
        "log_2mt_ps_ema_bnb_grid": log_2mt_ps,
        "log_sigma_native_rate_head_bnb_grid": log_sig_native_rh,
        "sigma_native_rate_head_bnb_grid": sig_native_rh,
        "s_head_integral_02_90": norm_check,
        "p_cc_gibuu_bnb_02_90": p_cc_gb,
        "p_cc_gibuu_rel_bound_02_90": rel_bnd_gb,
    }


def map_ar40_plan_entries(
    plan: Dict[str, Any],
    registry: Dict[str, Any],
    labels: Sequence[str],
    rep_world_ids: Sequence[int],
    *,
    channel: str = CHANNEL,
) -> Tuple[Dict[str, Dict[str, str]], List[str], List[bool], Dict[str, List[str]]]:
    """Map ``channel`` (``nu14_Ar40``) plan entries by base world label without crashing on CH-only worlds.

    Preserves exact ``W``-world alignment with ``deduplicate_base_worlds(registry)`` / ``zmap_fisher_ema.npz``.
    Base worlds absent from ``channel`` (e.g. CH-only ``NUWRO_SF``) are marked ``has_ar40_h5=False`` so
    the extractor can fall back cleanly to the checkpoint's native ``C.rate_head`` on ``nu14_Ar40``.
    """
    ar_by_label: Dict[str, Dict[str, str]] = {}
    for x in plan.get("worlds", []):
        if x.get("channel") != channel or x.get("dial_world"):
            continue
        lbl = f"{x['name']} / {x['release']} / {x['tune']}"
        tag = str(x["tag"])
        entry = ar_by_label.setdefault(lbl, {"selection": str(x.get("selection", "incl"))})
        if "_highe_" in tag:
            # High-E 8-10 / 10-50 GeV extension banks supplement the primary low-E bank
            # and do not carry NUISANCE experiment source_files/flux_hist_edges.
            continue
        if tag.endswith("_mono"):
            entry["mono"] = str(x["source"]["glob"])
        elif re.search(r"_exp(_\d+)?$", tag) or str(x.get("s_mode", "")) == "flux_tilt":
            entry.setdefault("exp", str(x["source"]["glob"]))
        else:
            entry.setdefault("single", str(x["source"]["glob"]))

    channels_by_label: Dict[str, set[str]] = {}
    for w in registry.get("worlds", []):
        if w.get("dial_world"):
            continue
        lbl = f"{w['name']} / {w['release']} / {w['tune']}"
        channels_by_label.setdefault(lbl, set()).add(str(w.get("channel", "")))

    reg_worlds = registry.get("worlds", [])
    selections: List[str] = []
    has_ar40_h5: List[bool] = []
    for lbl, rwid in zip(labels, rep_world_ids):
        if lbl in ar_by_label:
            selections.append(ar_by_label[lbl]["selection"])
            has_ar40_h5.append(True)
        else:
            sel = str(reg_worlds[int(rwid)].get("selection", "incl")) if int(rwid) < len(reg_worlds) else "incl"
            selections.append(sel)
            has_ar40_h5.append(False)
    src_channels = {lbl: sorted(channels_by_label.get(lbl, set())) for lbl in labels}
    return ar_by_label, selections, has_ar40_h5, src_channels


def build_cross_channel_rate_head_fallback(
    *,
    label: str,
    e_bnb_mid: np.ndarray,
    sigma_native_rate_head_row: Optional[np.ndarray],
    e_ref_10a: Optional[np.ndarray] = None,
    sig_ref_10a: Optional[np.ndarray] = None,
    e_sub_lo: Optional[np.ndarray] = None,
    e_sub_hi: Optional[np.ndarray] = None,
    source_channels: Sequence[str] = (),
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Evaluate native ``C.rate_head`` cross-channel fallback on ``nu14_Ar40`` for CH-only worlds (e.g. ``NUWRO_SF``)."""
    if sigma_native_rate_head_row is None:
        raise RuntimeError(
            f"Base world '{label}' has no {CHANNEL} H5 bank in plan.json and checkpoint lacks native C.rate_head "
            f"required for cross-channel fallback (source_channels={list(source_channels)})."
        )
    sig_row = np.asarray(sigma_native_rate_head_row, dtype=np.float64)
    if sig_row.shape != e_bnb_mid.shape or not np.all(np.isfinite(sig_row)) or np.any(sig_row <= 0.0):
        raise RuntimeError(
            f"Non-finite or non-positive native C.rate_head fallback for '{label}': "
            f"shape={sig_row.shape}, min={float(np.nanmin(sig_row)):.3e}"
        )
    sig_in = np.maximum(sig_row, 1.0e-12)
    sig_sub: Optional[np.ndarray] = None
    sub_scale: Optional[float] = None
    if e_sub_lo is not None and e_sub_hi is not None and len(e_sub_lo) > 0:
        if e_ref_10a is not None and sig_ref_10a is not None:
            ref_anch = float(max(pchip_eval(e_ref_10a, sig_ref_10a, np.array([float(e_bnb_mid[0])]))[0], 1.0e-12))
            sub_scale = float(sig_in[0] / ref_anch)
            sig_sub = integrate_curve_over_bins(e_ref_10a, sig_ref_10a * sub_scale, e_sub_lo, e_sub_hi)
        else:
            sig_sub = np.full(len(e_sub_lo), float(sig_in[0]), dtype=np.float64)
    meta = {
        "has_ar40_h5": False,
        "source_channels": list(source_channels),
        "fallback_source": "ema_c_predict_log_sigma_tot_nu14_Ar40",
        "sub02_anchor_scale_vs_10a": sub_scale,
    }
    return sig_in, sig_sub, meta


def sanity_check_mono_vs_exp_10a(mono_glob: str, exp_glob: str, *, max_workers: int = 16) -> Dict[str, float]:
    """Verify nuis_g18_10a_exp /rate-derived sigma(E) matches nuis_g18_10a_mono sigma_kept * 40 to < 1%."""
    e_mono, sig_mono = read_mono_xsec_curve_1e38(mono_glob, max_workers=max_workers)
    with h5py.File(sorted(glob.glob(exp_glob))[0], "r") as h:
        sf = h["source_files"]
        ne = int(sf["flux_hist_edges_len"][0])
        f_edges = np.asarray(sf["flux_hist_edges"][0][:ne], dtype=np.float64)
    keep_edges = f_edges[(f_edges >= 0.249) & (f_edges <= 4.876)]
    sig_exp, _, _ = read_nuisance_exp_binned_xsec_1e38(exp_glob, keep_edges, max_workers=max_workers)
    mono_avg = integrate_curve_over_bins(e_mono, sig_mono, keep_edges[:-1], keep_edges[1:])
    rel = (sig_exp - mono_avg) / mono_avg
    mean_rel = float(np.mean(rel))
    rms_rel = float(np.sqrt(np.mean(np.square(rel))))
    if rms_rel >= 0.01:
        raise RuntimeError(f"nuis_g18_10a_exp vs mono sanity check exceeded 1% RMS: rms={rms_rel:.4%}")
    return {
        "n_bins_0p25_to_4p875": int(rel.size),
        "mean_rel_diff": mean_rel,
        "rms_rel_diff": rms_rel,
        "max_abs_rel_diff": float(np.max(np.abs(rel))),
    }


