"""Fit native C.rate_head (RateHeadM2) onto a frozen multi-channel M2 checkpoint."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .channels import (  # noqa: F401
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    TARGET_INFO,
    build_unified_open_catalog,
)
from .composition import (
    load_multichan_network_state_dict,
    make_multichan_composition,
)
from .config import resolve_work_dir
from .fit_rate_head_cache import (  # noqa: F401
    _read_h5_weight_sums_and_hist,
    collect_18ch_rate_targets,
    extract_stock_world_rate_from_h5,
    precompute_frozen_cache,
)
from .fit_rate_head_optim import (  # noqa: F401
    evaluate_ar40_world_rates_diagnostic,
    fit_rate_head_on_cache,
    verify_bitwise_preservation,
)
from .kinematics import build_multichan_context, build_multichan_k
from .qmax import resolve_qmax
from .trainer import (  # noqa: F401
    ParameterEMA,
    _atomic_save,
    _upgrade_optimizer_state_for_rate_head,
    build_zmap_from_registry,
)

REPO_ROOT = resolve_work_dir()

def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    work_dir = resolve_work_dir()
    ap = argparse.ArgumentParser(prog=prog, description="Fit native RateHeadM2 onto frozen m2_multichan checkpoint across 18 channels.")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=work_dir / "runs/m2_multichan_20261130/data_allgen_159M",
    )
    ap.add_argument(
        "--ckpt-in",
        type=Path,
        default=work_dir / "runs/m2_multichan_20261130/run_max159M_kbase/checkpoints/step_0100000.pt",
    )
    ap.add_argument(
        "--ckpt-out",
        type=Path,
        default=work_dir / "runs/m2_multichan_20261130/run_max159M_kbase/checkpoints/step_0100000_rate.pt",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "data/experimental/microboone_2609_40237/m2_159M_step100k_rate_head_fit.json",
    )
    ap.add_argument(
        "--world-rates-npz",
        type=Path,
        default=REPO_ROOT / "data/experimental/microboone_2609_40237/m2_159M_step100k_world_rates.npz",
    )
    ap.add_argument("--rate-knots", type=int, default=5)
    ap.add_argument("--contract-rate-loss-weight", type=float, default=0.10)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--smooth-weight", type=float, default=1e-3)
    ap.add_argument("--shape-l2-grid", type=float, default=1e-4)
    ap.add_argument("--integral-shape-l2", type=float, default=0.25)
    ap.add_argument("--interp-weight", type=float, default=5e-3)
    ap.add_argument("--unlab-prior-weight", type=float, default=0.20)
    ap.add_argument("--z-lip-weight", type=float, default=0.20)
    ap.add_argument("--weight-decay", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lbfgs-steps", type=int, default=200)
    ap.add_argument("--stock-max-shards", type=int, default=45)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--pcc-beam", type=int, default=128)
    ap.add_argument("--pcc-prune", type=float, default=1e-8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if args.ckpt_in.resolve() == args.ckpt_out.resolve():
        raise ValueError("--ckpt-out must be a new path distinct from --ckpt-in (non-destructive save required)")

    t0 = time.monotonic()
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    worlds_json = args.data_dir / "worlds.json"
    plan_json = args.data_dir / "plan.json"
    registry = json.loads(worlds_json.read_text(encoding="utf-8"))
    plan = json.loads(plan_json.read_text(encoding="utf-8")) if plan_json.is_file() else None

    print(f"[1/6] Resolving 18-channel has_abs_rate contract from {worlds_json}...", flush=True)
    supervised, masked = collect_18ch_rate_targets(
        registry,
        plan,
        max_shards=args.stock_max_shards,
        max_workers=args.workers,
    )
    sup_channels = sorted({s["channel"] for s in supervised})
    all_channels = sorted(registry["channels"].keys())
    masked_by_reason: dict[str, int] = {}
    for m in masked:
        masked_by_reason[m["reason"]] = masked_by_reason.get(m["reason"], 0) + 1
    print(
        f"      total_worlds={len(registry['worlds'])} | supervised={len(supervised)} across {len(sup_channels)}/{len(all_channels)} channels "
        f"| strictly_masked={len(masked)} ({masked_by_reason})",
        flush=True,
    )

    print(f"[2/6] Loading frozen base checkpoint {args.ckpt_in} on {dev}...", flush=True)
    orig_ckpt = torch.load(str(args.ckpt_in), map_location="cpu", weights_only=False)
    if "model" not in orig_ckpt or "ema" not in orig_ckpt:
        raise RuntimeError(f"Checkpoint {args.ckpt_in} missing required 'model' or 'ema' keys")
    ckpt_contract = orig_ckpt.get("contract") or {}
    slot_cap = int(ckpt_contract.get("slot_cap", 33))
    k_backbone = str(ckpt_contract.get("k_backbone", "base"))
    qmax = resolve_qmax(ckpt_contract)

    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, int(args.seed), dev)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=all_channels,
        device=dev,
        seed=int(args.seed),
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=True,
        rate_knots=int(args.rate_knots),
        slot_cap=slot_cap,
    )
    k, _ = build_multichan_k(
        zmap,
        seed=int(args.seed),
        device=dev,
        fast_cfg=None,
        compile_k=False,
        k_backbone=k_backbone,
        slot_cap=slot_cap,
        qmax=qmax,
    )
    context = build_multichan_context(ucat, k_backbone=k_backbone).to(dev)
    context.device_checks = False
    network = nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})
    load_multichan_network_state_dict(network, orig_ckpt["model"], ckpt_contract=ckpt_contract)
    network.eval()
    for p in network.parameters():
        p.requires_grad_(False)

    n_rate_params = sum(int(p.numel()) for p in c.rate_head.parameters())
    print(f"      RateHeadM2 params={n_rate_params} (K={args.rate_knots}), base step={orig_ckpt.get('step')}", flush=True)

    # --- 3. Fit EMA RateHeadM2 ---
    print("[3/6] Precomputing EMA prefix states & certified GiBUU P_CC across 18 channels and fitting EMA RateHeadM2...", flush=True)
    ema = ParameterEMA(network, decay=float(orig_ckpt["ema"].get("decay", 0.999)))
    ema.load_state_dict(orig_ckpt["ema"], device=dev)
    raw_backup = ema.swap_into(network)

    t_ema = time.monotonic()
    ema_cache, ema_interp, ema_z_smooth, ema_pcc_stats = precompute_frozen_cache(
        c,
        zmap,
        supervised,
        registry,
        dev,
        pcc_beam=args.pcc_beam,
        pcc_prune=args.pcc_prune,
        tag_name="ema",
    )
    ema_fit_summary = fit_rate_head_on_cache(
        c.rate_head,
        ema_cache,
        ema_interp,
        ema_z_smooth,
        huber_delta=args.huber_delta,
        smooth_weight=args.smooth_weight,
        shape_l2_grid=args.shape_l2_grid,
        integral_shape_l2=args.integral_shape_l2,
        interp_weight=args.interp_weight,
        unlab_prior_weight=args.unlab_prior_weight,
        z_lip_weight=args.z_lip_weight,
        weight_decay=args.weight_decay,
        steps=args.steps,
        lbfgs_steps=args.lbfgs_steps,
        tag_name="ema",
    )
    ema_rate_params_cpu = {
        f"composition.rate_head.{k_p}": p.detach().float().cpu().clone()
        for k_p, p in c.rate_head.named_parameters()
    }
    ar40_diag = evaluate_ar40_world_rates_diagnostic(
        c,
        args.world_rates_npz,
        {s["tag"] for s in supervised},
        registry,
        dev,
    )
    print(
        f"      EMA fit done in {time.monotonic() - t_ema:.1f}s | loss {ema_fit_summary['loss_init']['data']:.4f} -> "
        f"{ema_fit_summary['loss_final']['data']:.6f} | grid_rms_mean={ema_fit_summary['grid_rms_rel_err']['mean']:.4%} "
        f"(max={ema_fit_summary['grid_rms_rel_err']['max']:.4%}) | grid_cc_rms_mean={ema_fit_summary['grid_cc_rms_rel_err']['mean']:.4%} "
        f"| stock_int_max={ema_fit_summary['stock_integral_abs_rel_err']['max']:.4%}",
        flush=True,
    )

    # Restore exact raw weights before fitting Raw RateHeadM2
    ema.restore_from(network, raw_backup)

    # --- 4. Fit Raw RateHeadM2 ---
    print("[4/6] Precomputing Raw prefix states & certified GiBUU P_CC and fitting Raw RateHeadM2...", flush=True)
    t_raw = time.monotonic()
    raw_cache, raw_interp, raw_z_smooth, raw_pcc_stats = precompute_frozen_cache(
        c,
        zmap,
        supervised,
        registry,
        dev,
        pcc_beam=args.pcc_beam,
        pcc_prune=args.pcc_prune,
        tag_name="raw",
    )
    raw_fit_summary = fit_rate_head_on_cache(
        c.rate_head,
        raw_cache,
        raw_interp,
        raw_z_smooth,
        huber_delta=args.huber_delta,
        smooth_weight=args.smooth_weight,
        shape_l2_grid=args.shape_l2_grid,
        integral_shape_l2=args.integral_shape_l2,
        interp_weight=args.interp_weight,
        unlab_prior_weight=args.unlab_prior_weight,
        z_lip_weight=args.z_lip_weight,
        weight_decay=args.weight_decay,
        steps=args.steps,
        lbfgs_steps=args.lbfgs_steps,
        tag_name="raw",
    )
    raw_rate_sd_cpu = {
        f"composition.rate_head.{k_s}": v.detach().cpu().clone()
        for k_s, v in c.rate_head.state_dict().items()
    }
    print(
        f"      Raw fit done in {time.monotonic() - t_raw:.1f}s | loss {raw_fit_summary['loss_init']['data']:.4f} -> "
        f"{raw_fit_summary['loss_final']['data']:.6f} | grid_rms_mean={raw_fit_summary['grid_rms_rel_err']['mean']:.4%} "
        f"(max={raw_fit_summary['grid_rms_rel_err']['max']:.4%}) | grid_cc_rms_mean={raw_fit_summary['grid_cc_rms_rel_err']['mean']:.4%}",
        flush=True,
    )

    # --- 5. Assemble New Checkpoint with Exact Bitwise Preservation ---
    print(f"[5/6] Assembling non-destructive checkpoint {args.ckpt_out} and asserting bitwise equality...", flush=True)
    new_ckpt: dict[str, Any] = {}
    for k_top, v_top in orig_ckpt.items():
        if k_top in ("model", "ema", "optimizer", "contract"):
            continue
        new_ckpt[k_top] = v_top

    new_model_sd = {k_m: v_m.clone() for k_m, v_m in orig_ckpt["model"].items()}
    new_model_sd.update(raw_rate_sd_cpu)
    new_ckpt["model"] = new_model_sd

    new_ema_shadow = {k_e: v_e.clone() for k_e, v_e in orig_ckpt["ema"]["shadow"].items()}
    new_ema_shadow.update(ema_rate_params_cpu)
    new_ckpt["ema"] = dict(
        decay=orig_ckpt["ema"]["decay"],
        updates=orig_ckpt["ema"]["updates"],
        shadow=new_ema_shadow,
    )

    if "optimizer" in orig_ckpt:
        zmap_ids = {id(p) for p in zmap.parameters()}
        n_c_params = sum(1 for p in c.parameters() if id(p) not in zmap_ids)
        new_ckpt["optimizer"] = _upgrade_optimizer_state_for_rate_head(orig_ckpt["optimizer"], c, n_c_params)

    # Flat contract keys matching nutmeg/m2_multichan/trainer.py:664-691 for seamless resume!
    new_contract = dict(orig_ckpt.get("contract") or {})
    new_contract["rate_head"] = True
    new_contract["rate_knots"] = int(args.rate_knots)
    new_contract["rate_loss_weight"] = float(args.contract_rate_loss_weight)
    new_ckpt["contract"] = new_contract
    new_ckpt["rate_head_fit_meta"] = dict(
        enabled=True,
        module="RateHeadM2",
        rate_knots=int(args.rate_knots),
        n_params=int(n_rate_params),
        support_gev=[DEFAULT_E_LO, DEFAULT_E_HI],
        units="1e-38_cm2_per_target",
        frozen_base_fit=True,
        source_ckpt=str(args.ckpt_in),
        n_supervised_worlds=len(supervised),
        n_strictly_masked_worlds=len(masked),
    )

    pre_save_ver = verify_bitwise_preservation(orig_ckpt, new_ckpt, stage_label="pre_save")
    _atomic_save(args.ckpt_out, new_ckpt)

    # --- 6. Post-Save Reload Verification & JSON Receipt ---
    print("[6/6] Reloading saved checkpoint from disk and verifying strict load + contract + bitwise invariants...", flush=True)
    reloaded = torch.load(str(args.ckpt_out), map_location="cpu", weights_only=False)
    post_save_ver = verify_bitwise_preservation(orig_ckpt, reloaded, stage_label="post_save_reload")

    # Verify trainer.py flat contract keys
    assert reloaded["contract"]["rate_head"] is True, f"Bad contract.rate_head: {reloaded['contract'].get('rate_head')!r}"
    assert reloaded["contract"]["rate_knots"] == int(args.rate_knots)
    assert math.isclose(float(reloaded["contract"]["rate_loss_weight"]), float(args.contract_rate_loss_weight))

    # Verify strict reload into network & EMA
    network.load_state_dict(reloaded["model"], strict=True)
    ema_check = ParameterEMA(network, decay=float(reloaded["ema"]["decay"]))
    ema_check.load_state_dict(reloaded["ema"], device=dev)
    ema_check.swap_into(network)
    # Spot check finite positive prediction on every single one of the 18 channels
    channel_smoke = {}
    e_probe = torch.tensor([0.5, 1.0, 3.0, 7.0], dtype=torch.float64, device=dev)
    with torch.no_grad():
        for ch in all_channels:
            ch_w = next(wi for wi, w in enumerate(registry["worlds"]) if w["channel"] == ch)
            lsig_p, sig_p = c.predict_log_sigma_tot(ch, e_probe, ch_w)
            assert bool(torch.isfinite(lsig_p).all()) and bool((sig_p > 0.0).all()), f"Non-finite rate on {ch}"
            channel_smoke[ch] = dict(
                sample_world_idx=int(ch_w),
                sample_tag=registry["worlds"][ch_w]["tag"],
                sigma_1e38_at_0p5_1_3_7_gev=[round(float(x), 4) for x in sig_p.cpu().tolist()],
            )

    # Evaluate zero-shot & extrapolation diagnostic gates
    sig_ar_1gev = float(channel_smoke["nu14_Ar40"]["sigma_1e38_at_0p5_1_3_7_gev"][1])
    sig_n_1gev = float(channel_smoke["nu14_n"]["sigma_1e38_at_0p5_1_3_7_gev"][1])
    w10b_rel = (
        next((float(r["bnb_rate_rel_err"]) for r in ar40_diag["worlds"] if "G18_10b" in r["label"]), None)
        if ar40_diag
        else None
    )
    w10c_rel = (
        next((float(r["bnb_rate_rel_err"]) for r in ar40_diag["worlds"] if "G18_10c" in r["label"]), None)
        if ar40_diag
        else None
    )
    gates = dict(
        trainer_resume_flat_contract_ok=True,
        ema_grid_rms_mean_lt_2pct=bool(ema_fit_summary["grid_rms_rel_err"]["mean"] < 0.02),
        ema_grid_cc_rms_mean_lt_2pct=bool(ema_fit_summary["grid_cc_rms_rel_err"]["mean"] < 0.02),
        unsupervised_nu14_n_lt_ar40_at_1gev=bool(sig_n_1gev < sig_ar_1gev),
        nu14_n_at_1gev_1e38=sig_n_1gev,
        nu14_ar40_at_1gev_1e38=sig_ar_1gev,
        zeroshot_g18_10b_bnb_rel_err=w10b_rel,
        zeroshot_g18_10b_abs_lt_10pct=(abs(w10b_rel) < 0.10) if w10b_rel is not None else None,
        zeroshot_g18_10c_bnb_rel_err=w10c_rel,
        zeroshot_g18_10c_abs_lt_10pct=(abs(w10c_rel) < 0.10) if w10c_rel is not None else None,
    )
    print(f"      Verification gates: {json.dumps(gates)}", flush=True)

    receipt = dict(
        schema_version=2,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_seconds=round(time.monotonic() - t0, 2),
        device=str(dev),
        source_ckpt=str(args.ckpt_in),
        output_ckpt=str(args.ckpt_out),
        data_dir=str(args.data_dir),
        base_step=int(orig_ckpt.get("step", -1)),
        rate_head_config=dict(
            module="RateHeadM2",
            rate_knots=int(args.rate_knots),
            contract_rate_loss_weight=float(args.contract_rate_loss_weight),
            n_params=int(n_rate_params),
            huber_delta=float(args.huber_delta),
            smooth_weight=float(args.smooth_weight),
            shape_l2_grid=float(args.shape_l2_grid),
            integral_shape_l2=float(args.integral_shape_l2),
            interp_weight=float(args.interp_weight),
            unlab_prior_weight=float(args.unlab_prior_weight),
            z_lip_weight=float(args.z_lip_weight),
            weight_decay=float(args.weight_decay),
            steps=int(args.steps),
            lbfgs_steps=int(args.lbfgs_steps),
            n_unlab_eb_points=int(ema_z_smooth["n_unlab_eb_points"]),
            n_iso_z_pairs=int(ema_z_smooth["n_iso_z_pairs"]),
        ),
        verification_gates=gates,
        channel_coverage=dict(
            n_channels_total=len(all_channels),
            all_channels=all_channels,
            n_channels_with_abs_rate=len(sup_channels),
            channels_with_abs_rate=sup_channels,
            channels_normalized_only=[ch for ch in all_channels if ch not in sup_channels],
            n_worlds_total=len(registry["worlds"]),
            n_worlds_supervised=len(supervised),
            n_worlds_strictly_masked=len(masked),
            masked_by_reason=masked_by_reason,
        ),
        bitwise_preservation=dict(
            pre_save=pre_save_ver,
            post_save_reload=post_save_ver,
            all_non_rate_head_tensors_bitwise_equal=True,
        ),
        gibuu_pcc_certification=dict(ema=ema_pcc_stats, raw=raw_pcc_stats),
        ema_fit=ema_fit_summary,
        raw_fit=raw_fit_summary,
        ar40_world_rates_cross_check=ar40_diag,
        all_18_channels_smoke_ema=channel_smoke,
        strictly_masked_worlds=masked,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {args.ckpt_out} and {args.out_json} in {receipt['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
