"""Training run initialization: DDP setup, model construction, theory/rate managers, and resume/init-from."""
from __future__ import annotations

import json
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from .. import stab70
from ..channels import (
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    build_unified_open_catalog,
    resolve_energy_support,
)
from ..composition import (
    ChannelRateManager,
    load_multichan_network_state_dict,
    make_multichan_composition,
)
from ..fast.config import M2FastConfig
from ..fast.trainer_fast import FastFlatGrad, configure_inductor
from ..kinematics import build_multichan_context, build_multichan_k
from ..option3_fast import GaugeAnchorCache
from ..qmax import DEFAULT_QMAX, assert_qmax_checkpoint_compatible, parse_qmax_arg
from ..slot_cap import DEFAULT_SLOT_CAP
from ..theory_regularizers import M2TheoryRegularizerManager
from ..zprime_upgrades import ChannelSTermsManager, ObservableMDS
from .args import build_arg_parser, resolve_theory_regularizer_config
from .checkpointing import (
    ParameterEMA,
    _upgrade_optimizer_state_for_rate_head,
    collect_wd_k_other_params,
    warm_start_multichan_network,
)
from .schedule import (
    DeterministicSchedule,
    _resolve_ddp_env,
    build_zmap_from_registry,
    resolve_max_resident,
    select_diverse_ref_worlds,
    validate_trainer_slot_cap_against_registry,
)

RESUME_VOLATILE_KEYS = frozenset({"microbatch", "fast_tier"})


def setup_training_run(argv: list[str] | None = None, *, prog: str | None = None) -> SimpleNamespace:
    """Parse CLI args, initialize DDP/models/optimizer/managers, and load resume or warm-start weights."""
    begin = time.monotonic()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser(prog=prog).parse_args(raw_argv)
    if args.wd_k_other < 0.0:
        raise ValueError(f"--wd-k-other must be >= 0.0, got {args.wd_k_other}")
    if args.aux_lambda < 0.0:
        raise ValueError(f"--aux-lambda must be >= 0.0, got {args.aux_lambda}")
    if not (0.0 < args.recover_lr_damp <= 1.0):
        raise ValueError(f"--recover-lr-damp must be in (0.0, 1.0], got {args.recover_lr_damp}")

    os.environ["SC_PARSE61"] = str(args.data_dir / "parse" / "parse61")
    os.environ["SC_PARSE65"] = str(args.data_dir / "parse" / "s0p")
    os.environ.setdefault("SC_CHART91", "1")
    os.environ.setdefault("SC_AZ91", "vm")
    os.environ.setdefault("SC_PRECISION91", "9")
    os.environ.setdefault("SC_TRAIN_PARTNER_WIDTH91", "broad_clip_v1")
    os.environ.setdefault("SC_EXACT_TOPOLOGY91", "1")
    os.environ.setdefault("SC_OPEN_REMNANT91", "1")
    os.environ.setdefault("SC_CHOOSER91", "0")

    # Keep Inductor compilation caches on node-local /tmp so multi-node jobs never contend on $PSCRATCH!
    if "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        job_id = os.environ.get("SLURM_JOB_ID", "local")
        node_id = os.environ.get("SLURM_NODEID", "0")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_m2_{job_id}_n{node_id}"

    fast_cfg = M2FastConfig.from_env(default_tier="exact")
    configure_inductor(fast_cfg)

    ddp, rank_env, world_size_env, local_rank = _resolve_ddp_env()
    if ddp:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        try:
            dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
        except TypeError:
            dist.init_process_group("nccl", timeout=timedelta(minutes=30))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        local_rank = 0
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        rank = 0
        world_size = 1

    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)

    assert args.global_batch % (world_size * args.microbatch) == 0, (
        f"global_batch={args.global_batch} must be divisible by world_size*microbatch={world_size * args.microbatch}"
    )
    n_micro = args.global_batch // (world_size * args.microbatch)

    registry = json.loads((args.data_dir / "worlds.json").read_text())
    validate_trainer_slot_cap_against_registry(args.slot_cap, registry)
    e_lo_eff, e_hi_eff = resolve_energy_support(registry)
    allow_high_e_eff = e_hi_eff > MAX_ALLOWED_E_HI + 1e-12
    has_warm_or_resume = bool((args.run_dir / "checkpoint.pt").exists() or args.init_from is not None or args.init_from_ckpt)
    qmax_eff = parse_qmax_arg(args.qmax, e_hi=e_hi_eff, has_warm_or_resume=has_warm_or_resume)
    campaign_profile = str(registry.get("campaign_profile", "v1"))
    active_channels = sorted(registry["channels"].keys())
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
        compile_fast=not args.no_compile,
        rate_head=not args.disable_rate_head,
        rate_knots=args.rate_knots,
        rate_mode=str(args.rate_mode),
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        slot_cap=args.slot_cap,
        allow_high_e_beyond_9_gev=allow_high_e_eff,
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=args.seed,
        device=device,
        fast_cfg=fast_cfg,
        compile_k=not args.no_compile,
        k_backbone=args.k_backbone,
        slot_cap=args.slot_cap,
        qmax=qmax_eff,
    )
    context = build_multichan_context(ucat, k_backbone=args.k_backbone).to(device)
    context.device_checks = device.type == "cuda"

    # Keep all parameters inside one top-level ModuleDict for clean state_dict & EMA.
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})
    ema = ParameterEMA(network, decay=float(args.ema_decay))

    decay_params = stab70.wd_params(k, ("role59", "xin59", "xs_head"))
    zmap_params = list(zmap.parameters())
    wd_k_zero_params, wd_k_norm_one_params = collect_wd_k_other_params(
        k,
        context,
        exclude_params=decay_params,
        zmap_params=zmap_params,
    )
    zmap_ids = {id(x) for x in zmap_params}
    k_ctx_params = [p_ for p_ in list(k.parameters()) + list(context.parameters()) if id(p_) not in zmap_ids]
    c_params = [p_ for p_ in c.parameters() if id(p_) not in zmap_ids]
    k_group_params = k_ctx_params + zmap_params

    k_flat = FastFlatGrad(k_group_params, world_size, zmap_params=zmap_params, compute_noise=False)
    c_flat = FastFlatGrad(c_params, world_size, compute_noise=False)
    rate_head_lr_mult = float(args.rate_head_lr_mult)
    if rate_head_lr_mult <= 0.0:
        raise ValueError(f"--rate-head-lr-mult must be > 0, got {rate_head_lr_mult}")
    if (abs(rate_head_lr_mult - 1.0) > 1e-12) and (getattr(c, "rate_head", None) is not None):
        rh_ids = {id(x) for x in c.rate_head.parameters()}
        c_non_rh_params = [p_ for p_ in c_params if id(p_) not in rh_ids]
        c_rh_params = [p_ for p_ in c_params if id(p_) in rh_ids]
        opt_groups = [
            {"params": k_group_params, "lr": args.lr_k, "base_lr": args.lr_k},
            {"params": c_non_rh_params, "lr": args.lr_c, "base_lr": args.lr_c},
            {"params": c_rh_params, "lr": args.lr_c * rate_head_lr_mult, "base_lr": args.lr_c * rate_head_lr_mult},
        ]
    else:
        opt_groups = [
            {"params": k_group_params, "lr": args.lr_k, "base_lr": args.lr_k},
            {"params": c_params, "lr": args.lr_c, "base_lr": args.lr_c},
        ]
    optimizer = torch.optim.Adam(
        opt_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    sterms = ChannelSTermsManager(registry, device=device)
    rate_mgr = (
        ChannelRateManager(
            registry,
            device=device,
            huber_delta=args.rate_huber_delta,
            smooth_weight=args.rate_smooth_weight,
            world_balance=str(args.rate_world_balance),
            e_lo=e_lo_eff,
            e_hi=e_hi_eff,
        )
        if not args.disable_rate_head
        else None
    )
    if (rate_mgr is not None) and allow_high_e_eff and e_hi_eff > 10.0 + 1e-6:
        from ..builder import audit_high_e_rate_coverage

        hi_cov = audit_high_e_rate_coverage(registry, fail_if_missing=not bool(args.allow_unsupervised_high_e_rate))
        if rank == 0:
            print(json.dumps(dict(stage="HIGH_E_RATE_COVERAGE", **hi_cov)), flush=True)
    mds = ObservableMDS(
        registry["worlds"],
        lam=args.mds_lambda,
        s0=1.0,
        ema=0.99,
        rows=args.mds_rows,
        every=args.mds_every,
        seed=args.seed,
        rank=rank,
        device=device,
        estimate=True,
        cc_rows=args.mds_cc_rows,
        huber_delta=args.mds_huber_delta,
        tether_lambda=args.mds_tether_lambda,
    )
    gauge_cache = GaugeAnchorCache(
        refresh_every=max(1, int(args.pcc_refresh_every)),
        prune=1e-7,
        beam=64,
        tol=1e-3,
        n_anchor_grid=16,
        stagger_channels=True,
    )

    # Precompute per-channel inclusive reference worlds (family-diverse cap=3, for zero-bias GiBUU P(CC) gauge anchor).
    ref_worlds_by_ch = select_diverse_ref_worlds(registry, active_channels, max_refs=3)

    # Soft theory penalty manager (default T1 rate_head_theory; None when --theory-penalty-mode none -> exact no-op!).
    theory_cfg = resolve_theory_regularizer_config(args, e_lo=e_lo_eff, e_hi=e_hi_eff, allow_high_e=allow_high_e_eff, argv=raw_argv)
    theory_mgr = (
        M2TheoryRegularizerManager(theory_cfg, registry, active_channels, c_model=c, device=device)
        if theory_cfg.enabled
        else None
    )
    theory_diag_mgr = (
        theory_mgr
        if theory_mgr is not None
        else (
            M2TheoryRegularizerManager(theory_cfg, registry, active_channels, c_model=c, device=device)
            if bool(args.eval_theory_diagnostics)
            else None
        )
    )

    nuc_table_dev = ucat["nuc"].to(device)
    pdg_table_dev = ucat["pdg"].to(device)
    schedule = DeterministicSchedule(args.data_dir, registry, args.seed)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.run_dir / "checkpoint.pt"
    contract = dict(
        version="m2_multichan_trainer_v1",
        plan_sha256=registry["plan_sha256"],
        campaign_profile=campaign_profile,
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        holdout_gibuu=bool(registry.get("holdout_gibuu", False)),
        zdim=int(registry["zdim"]),
        ndial=int(registry["ndial"]),
        channels=active_channels,
        updates=args.updates,
        global_batch=args.global_batch,
        microbatch=args.microbatch,
        lr_k=args.lr_k,
        lr_c=args.lr_c,
        pcc_warmup=args.pcc_warmup,
        pcc_lambda=args.pcc_lambda,
        mds_lambda=args.mds_lambda,
        mix_frac=args.mix_frac,
        rate_head=not args.disable_rate_head,
        rate_knots=int(args.rate_knots) if not args.disable_rate_head else 0,
        rate_loss_weight=float(args.rate_loss_weight) if not args.disable_rate_head else 0.0,
        fast_tier=fast_cfg.tier,
        k_backbone=args.k_backbone,
        slot_cap=int(args.slot_cap),
        qmax=float(qmax_eff),
        seed=args.seed,
    )
    if (not args.disable_rate_head) and str(args.rate_mode) != "s_head_residual":
        contract["rate_mode"] = str(args.rate_mode)
    if (not args.disable_rate_head) and bool(args.rate_eval_all_worlds):
        contract["rate_eval_all_worlds"] = True
    if (not args.disable_rate_head) and str(args.rate_world_balance) != "row":
        contract["rate_world_balance"] = str(args.rate_world_balance)
    if (not args.disable_rate_head) and abs(float(args.rate_smooth_weight) - 1e-3) > 1e-12:
        contract["rate_smooth_weight"] = float(args.rate_smooth_weight)
    if (not args.disable_rate_head) and abs(float(args.rate_head_lr_mult) - 1.0) > 1e-12:
        contract["rate_head_lr_mult"] = float(args.rate_head_lr_mult)
    if allow_high_e_eff:
        contract["allow_high_e_beyond_9_gev"] = True
        if registry.get("legacy_e_hi_cap") is not None:
            contract["legacy_e_hi_cap"] = float(registry["legacy_e_hi_cap"])
    if theory_mgr is not None:
        contract["theory_penalty"] = theory_cfg.to_contract_dict()
    if args.init_from is not None:
        contract["init_from"] = str(args.init_from)
        contract["init_from_ema"] = not bool(args.init_from_raw)
    if float(args.wd_k_other) > 0.0:
        contract["wd_k_other"] = float(args.wd_k_other)
    if abs(float(args.aux_lambda) - 0.3) > 1e-12:
        contract["aux_lambda"] = float(args.aux_lambda)

    # Adaptive gradient clipping ring buffers (matching stock M2).
    clip_k_ring = torch.zeros(256, dtype=torch.float32, device=device)
    clip_c_ring = torch.zeros(256, dtype=torch.float32, device=device)
    clip_k_n = 0
    clip_c_n = 0
    consec_skips = 0
    recover_count = 0
    k_lr_damp = 1.0
    start_step = 0

    if ckpt_path.exists():
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        _resume_volatile_keys = RESUME_VOLATILE_KEYS
        saved_cmp = {kk: vv for kk, vv in saved["contract"].items() if kk not in _resume_volatile_keys}
        saved_cmp.setdefault("k_backbone", "base")
        saved_cmp.setdefault("slot_cap", DEFAULT_SLOT_CAP)
        saved_cmp.setdefault("qmax", DEFAULT_QMAX)
        saved_cmp.setdefault("campaign_profile", "v1")
        saved_cmp.setdefault("e_lo", DEFAULT_E_LO)
        saved_cmp.setdefault("e_hi", DEFAULT_E_HI)
        has_saved_rate_head = any(kk.startswith("composition.rate_head.") for kk in saved["model"])
        if not has_saved_rate_head and "rate_head" not in saved_cmp:
            # Seamless resume from pre-rate-head checkpoints (e.g. step_0100000.pt)
            saved_cmp["rate_head"] = contract["rate_head"]
            saved_cmp["rate_knots"] = contract["rate_knots"]
            saved_cmp["rate_loss_weight"] = contract["rate_loss_weight"]
        now_cmp = {kk: vv for kk, vv in contract.items() if kk not in _resume_volatile_keys}
        if saved_cmp != now_cmp:
            raise ValueError(f"Checkpoint contract mismatch:\n  saved={saved['contract']}\n  now={contract}")
        load_multichan_network_state_dict(network, saved["model"])
        opt_sd = (
            _upgrade_optimizer_state_for_rate_head(saved["optimizer"], c, len(c_params))
            if not has_saved_rate_head
            else saved["optimizer"]
        )
        optimizer.load_state_dict(opt_sd)
        ema.load_state_dict(saved["ema"], device)
        mds.load_state_dict(saved["mds"])
        start_step = int(saved["step"])
        clip_k_ring.copy_(saved["clip_k_ring"].to(device))
        clip_c_ring.copy_(saved["clip_c_ring"].to(device))
        clip_k_n = int(saved["clip_k_n"])
        clip_c_n = int(saved["clip_c_n"])
        recover_count = int(saved.get("recover_count", 0))
        k_lr_damp = float(saved.get("k_lr_damp", 1.0))
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        stage="RESUMED",
                        step=start_step,
                        ckpt=str(ckpt_path),
                        recover_count=recover_count,
                        k_lr_damp=round(k_lr_damp, 6),
                        fast_tier=fast_cfg.tier,
                        prev_fast_tier=saved["contract"].get("fast_tier"),
                    )
                ),
                flush=True,
            )
        del saved
    elif args.init_from is not None:
        init_saved = torch.load(args.init_from, map_location=device, weights_only=False)
        assert_qmax_checkpoint_compatible(qmax_eff, init_saved.get("contract"), context=f"--init-from ({args.init_from})")
        load_multichan_network_state_dict(
            network,
            init_saved["model"],
            allow_rate_head_upgrade=bool(args.allow_rate_head_upgrade),
        )
        used_ema = False
        if (not bool(args.init_from_raw)) and ("ema" in init_saved):
            tmp_ema = ParameterEMA(network, decay=float(args.ema_decay))
            tmp_ema.load_state_dict(init_saved["ema"], device)
            tmp_ema.swap_into(network)
            used_ema = True
        ema = ParameterEMA(network, decay=float(args.ema_decay))
        if "mds" in init_saved:
            try:
                saved_labels = init_saved["mds"].get("record", {}).get("labels", init_saved["mds"].get("labels", []))
                if len(saved_labels) == mds.L:
                    mds.load_state_dict(init_saved["mds"])
            except Exception:
                pass
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        stage="INIT_FROM",
                        ckpt=str(args.init_from),
                        source_step=int(init_saved.get("step", -1)),
                        from_ema=used_ema,
                        theory_modes=list(theory_cfg.modes),
                    )
                ),
                flush=True,
            )
        del init_saved
    elif args.init_from_ckpt:
        ws_receipt = warm_start_multichan_network(
            network,
            ema,
            Path(args.init_from_ckpt),
            target_slot_cap=int(args.slot_cap),
            target_e_lo=e_lo_eff,
            target_e_hi=e_hi_eff,
            target_qmax=qmax_eff,
            weights_mode=args.init_from_weights,
            init_from_worlds=args.init_from_worlds or None,
        )
        if rank == 0:
            print(json.dumps(ws_receipt), flush=True)

    goal_step = args.stop_after if args.stop_after > 0 else args.updates
    writer = None
    if rank == 0:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(args.run_dir / "tensorboard"), purge_step=start_step + 1 if start_step else None)
        print(json.dumps(dict(stage="START", start_step=start_step, goal_step=goal_step, world_size=world_size, n_micro=n_micro, contract=contract)), flush=True)

    # Ensure spawned prefetch workers inherit single-threaded BLAS/OpenMP before importing NumPy/PyTorch.
    for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_env_k] = "1"

    max_resident_eff = resolve_max_resident(args.max_resident, slot_cap=int(args.slot_cap))

    return SimpleNamespace(
        args=args, begin=begin, ddp=ddp, rank=rank, world_size=world_size, device=device,
        fast_cfg=fast_cfg, n_micro=n_micro, registry=registry, e_lo_eff=e_lo_eff, e_hi_eff=e_hi_eff,
        allow_high_e_eff=allow_high_e_eff, qmax_eff=qmax_eff, active_channels=active_channels,
        ucat=ucat, zmap=zmap, c=c, k=k, k_trainer=k_trainer, context=context, network=network,
        ema=ema, decay_params=decay_params, wd_k_zero_params=wd_k_zero_params,
        wd_k_norm_one_params=wd_k_norm_one_params, k_flat=k_flat, c_flat=c_flat,
        optimizer=optimizer, sterms=sterms, rate_mgr=rate_mgr, mds=mds, gauge_cache=gauge_cache,
        ref_worlds_by_ch=ref_worlds_by_ch, theory_cfg=theory_cfg, theory_mgr=theory_mgr,
        theory_diag_mgr=theory_diag_mgr, nuc_table_dev=nuc_table_dev, pdg_table_dev=pdg_table_dev,
        schedule=schedule, ckpt_path=ckpt_path, contract=contract, clip_k_ring=clip_k_ring,
        clip_c_ring=clip_c_ring, clip_k_n=clip_k_n, clip_c_n=clip_c_n, consec_skips=consec_skips,
        recover_count=recover_count, k_lr_damp=k_lr_damp, start_step=start_step,
        goal_step=goal_step, writer=writer, max_resident_eff=max_resident_eff,
    )
