"""CLI argument parser and theory-preset resolution for M2 multi-channel training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from ..kinematics import K_BACKBONE_SPECS
from ..slot_cap import DEFAULT_SLOT_CAP, SUPPORTED_SLOT_CAPS
from ..theory_regularizers import (
    DEFAULT_THEORY_PENALTY_MODE,
    POSTTRAIN_T1_T3_EXTRAP_PRESET,
    TheoryRegularizerConfig,
)


def build_arg_parser(prog: str | None = None) -> argparse.ArgumentParser:
    resolved_prog = prog or (Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "nutmeg train")
    p = argparse.ArgumentParser(
        prog=resolved_prog,
        description="Multi-target, multi-projectile NUTMEG M2 DDP trainer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {resolved_prog} --data-dir data/m2 --run-dir runs/m2_smoke --stop-after 200\n"
            "  torchrun --nproc_per_node=4 -m nutmeg.m2.trainer --data-dir data/m2 --run-dir runs/m2_ddp"
        ),
    )

    g_core = p.add_argument_group("Core Paths & Schedule")
    g_core.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing worlds.json, shards/, parse/")
    g_core.add_argument("--run-dir", type=Path, required=True, help="Output directory for checkpoints, logs, and TensorBoard")
    g_core.add_argument("--updates", type=int, default=62400, help="Total optimizer update steps (default: %(default)s)")
    g_core.add_argument("--global-batch", type=int, default=4096, help="Global batch size across all DDP ranks (default: %(default)s)")
    g_core.add_argument("--microbatch", type=int, default=1024, help="Per-GPU microbatch size (default: %(default)s)")
    g_core.add_argument("--warmup-steps", type=int, default=300, help="Linear LR warmup steps (default: %(default)s)")
    g_core.add_argument("--seed", type=int, default=20261130, help="Global PRNG seed (default: %(default)s)")
    g_core.add_argument("--k-backbone", choices=sorted(K_BACKBONE_SPECS), default="base", help="K backbone size ('base' or targeted 'large')")
    g_core.add_argument(
        "--slot-cap",
        type=int,
        choices=SUPPORTED_SLOT_CAPS,
        default=DEFAULT_SLOT_CAP,
        help="Particle slot capacity (33=stock S_MAX=32, 64=native 64-bit S_MAX=63, 120=two-word 128-bit S_MAX=119)",
    )
    g_core.add_argument(
        "--qmax",
        type=str,
        default="default",
        help="K91 subsystem/pair excess C2F ceiling QMAX in GeV ('default'=10.0 backward-compatible, 'auto'=ceil(e_hi) for scratch high-E runs, or float in [10, 200])",
    )

    g_opt = p.add_argument_group("Optimization & Stability")
    g_opt.add_argument("--lr-k", type=float, default=2e-3, help="Peak learning rate for K + context (default: %(default)s)")
    g_opt.add_argument("--lr-c", type=float, default=1e-3, help="Peak learning rate for composition C + ZMap (default: %(default)s)")
    g_opt.add_argument(
        "--wd-k-other",
        type=float,
        default=0.0,
        help="Decoupled weight decay on non-embedding K+context params outside role59/xin59/xs_head (0.0=off; norm .weight decays toward 1.0)",
    )
    g_opt.add_argument(
        "--aux-lambda",
        type=float,
        default=0.3,
        help="Initial weight on K auxiliary cosine loss (decayed to 0 over first 30%% of updates; default 0.3)",
    )
    g_opt.add_argument(
        "--skip-grad-norm-k",
        type=float,
        default=500.0,
        help="Skip optimizer step if finite K grad norm exceeds this threshold (<=0 disables; excluded from contract)",
    )
    g_opt.add_argument(
        "--skip-grad-norm-c",
        type=float,
        default=100.0,
        help="Skip optimizer step if finite C grad norm exceeds this threshold (<=0 disables; excluded from contract)",
    )
    g_opt.add_argument(
        "--recover-after-skips",
        type=int,
        default=12,
        help="Auto-recover EMA->RAW and reset K Adam after this many consecutive skipped steps (<=0 disables; excluded from contract)",
    )
    g_opt.add_argument(
        "--max-recovers",
        type=int,
        default=4,
        help="Abort cleanly with diagnostic checkpoint if auto-recoveries exceed this limit (<=0 unlimited; excluded from contract)",
    )
    g_opt.add_argument(
        "--recover-lr-damp",
        type=float,
        default=0.75,
        help="Multiplicative damping applied to K LR on each EMA auto-recovery, in (0, 1] (excluded from contract)",
    )
    g_opt.add_argument("--ema-decay", type=float, default=0.999, help="EMA decay for ParameterEMA (default 0.999)")

    g_latent = p.add_argument_group("Latent & ObservableMDS")
    g_latent.add_argument("--pcc-warmup", type=int, default=300, help="Warmup steps for GiBUU CC-only option3 P(CC) masking (default: %(default)s)")
    g_latent.add_argument("--pcc-lambda", type=float, default=0.10, help="Zero-bias P(CC) gauge anchor weight")
    g_latent.add_argument("--pcc-sub", type=float, default=1.0, help="Fraction of GiBUU rows in P(CC) enumeration (1.0=exact)")
    g_latent.add_argument("--pcc-every", type=int, default=1, help="Run GiBUU option3 every K steps with unbiased Kx Horvitz-Thompson weight")
    g_latent.add_argument("--pcc-refresh-every", type=int, default=400, help="Refresh GaugeAnchorCache grid_cc/ref log P(CC) every N steps (channel-staggered)")
    g_latent.add_argument("--mds-lambda", type=float, default=0.03, help="Weight on ObservableMDS structural z' distance loss (default: %(default)s)")
    g_latent.add_argument("--mds-rows", type=int, default=256, help="Rows sampled per ObservableMDS step (default: %(default)s)")
    g_latent.add_argument("--mds-cc-rows", type=int, default=64, help="Per-MDS-step CC-conditioned rows for selection-subset worlds (0=off)")
    g_latent.add_argument("--mds-every", type=int, default=8, help="Run ObservableMDS every K steps (default: %(default)s)")
    g_latent.add_argument("--mds-huber-delta", type=float, default=6.0, help="Huber transition for MDS residuals (exact MSE below delta)")
    g_latent.add_argument("--mds-tether-lambda", type=float, default=0.01, help="One-sided radius tether for degree-0 disconnected labels")
    g_latent.add_argument("--mix-frac", type=float, default=0.10, help="Fraction of batch for exact z' convex-mixture supervision")

    g_rate_theory = p.add_argument_group("Rate Head & Soft-Theory Penalties")
    g_rate_theory.add_argument("--rate-loss-weight", type=float, default=0.10, help="Weight on absolute cross-section log-rate loss C_rate")
    g_rate_theory.add_argument("--rate-every", type=int, default=1, help="Run C_rate supervision every R steps with exact Rx Horvitz-Thompson weight")
    g_rate_theory.add_argument("--disable-rate-head", action="store_true", help="Disable native C.rate_head attachment and supervision")
    g_rate_theory.add_argument("--rate-knots", type=int, default=5, help="Number of B-spline basis parameters in C.rate_head")
    g_rate_theory.add_argument(
        "--rate-mode",
        choices=("s_head_residual", "direct_log_sigma_over_e"),
        default="s_head_residual",
        help="RateHeadM2 parameterization ('s_head_residual' legacy, or 'direct_log_sigma_over_e' decoupled from s_head)",
    )
    g_rate_theory.add_argument("--rate-huber-delta", type=float, default=1.0, help="Huber transition (nats) for C_rate log-sigma residual")
    g_rate_theory.add_argument("--rate-smooth-weight", type=float, default=1e-3, help="Second-difference smoothness weight on C.rate_head shape")
    g_rate_theory.add_argument(
        "--rate-world-balance",
        choices=("row", "equal"),
        default="row",
        help="Per-world weighting inside C_rate ('row'=legacy batch-fraction weighting, 'equal'=undiluted equal weight per calibrated world)",
    )
    g_rate_theory.add_argument(
        "--rate-eval-all-worlds",
        action="store_true",
        help="Evaluate equal-weight C_rate across ALL calibrated worlds on ALL channels every rate step (~2-3 ms, eliminates channel-weight starvation)",
    )
    g_rate_theory.add_argument(
        "--rate-head-lr-mult",
        type=float,
        default=1.0,
        help="Dedicated LR multiplier for C.rate_head parameters relative to --lr-c (e.g. 5.0 for rapid rate-head convergence)",
    )
    g_rate_theory.add_argument(
        "--allow-rate-head-upgrade",
        action="store_true",
        help="With --init-from, cleanly replace incompatible legacy rate_head weights when upgrading rate_mode/rate_knots",
    )
    g_rate_theory.add_argument(
        "--allow-unsupervised-high-e-rate",
        action="store_true",
        help="Explicit opt-out allowing >10 GeV training even when high-E worlds lack calibrated has_abs_rate=True supervision",
    )
    # Fine-tuning initialization & soft theory penalty hooks (T1 promoted default; pass --theory-penalty-mode none to disable!)
    g_rate_theory.add_argument(
        "--theory-penalty-mode",
        type=str,
        default=DEFAULT_THEORY_PENALTY_MODE,
        help="Soft theory penalty mode: t1 (promoted default, rate_head_theory), none/off (opt-out), t1_t3/t1_t3_extrap, t2/interior_born_cone, t1_t2, t3/twin_stencil, t4/az_n3, or comma-separated",
    )
    g_rate_theory.add_argument("--theory-every", type=int, default=8, help="Run periodic T2/T3/T4 soft theory penalties every K steps")
    g_rate_theory.add_argument("--theory-warmup", type=int, default=0, help="Linear warmup steps for soft theory penalties")
    g_rate_theory.add_argument("--theory-t1-every", type=int, default=1, help="Run T1 zero-sampling rate-head theory penalty every K steps")
    g_rate_theory.add_argument("--theory-t1-weight", type=float, default=0.05, help="Weight on T1 rate-head structural prior")
    g_rate_theory.add_argument("--theory-t1-extrap-scale", type=float, default=1.55, help="Out-of-hull z' extrapolation chord scale for T1")
    g_rate_theory.add_argument("--theory-t1-grad-zmap", action="store_true", help="Allow T1 gradients into ZMap vertex embeddings (default detached)")
    g_rate_theory.add_argument(
        "--theory-t1-vertex-mode",
        choices=("all", "unsupervised_only"),
        default="all",
        help="T1 probe masking on generator vertices ('all'=legacy, 'unsupervised_only'=apply T1 on vertices strictly above E_cal_max while keeping full T1 on interior/extrap)",
    )
    g_rate_theory.add_argument("--theory-t2-weight", type=float, default=0.02, help="Weight on T2 interior/extrapolated Full-Born + Positivity Cone + LFU/CSym penalty")
    g_rate_theory.add_argument(
        "--theory-t2-grad-scope",
        choices=("c_rate_only", "c_z_rate", "joint_zck"),
        default="c_z_rate",
        help="Parameter gradient scope for T2 penalty (default: %(default)s)",
    )
    g_rate_theory.add_argument(
        "--theory-t2-grad-routing",
        choices=("within_cell_centered", "naive", "decoupled_rate_lepton"),
        default="within_cell_centered",
        help="Score-function gradient routing mode for T2 penalty (default: %(default)s)",
    )
    g_rate_theory.add_argument("--theory-t2-pool-refresh", type=int, default=200, help="Refresh EMA-drawn auxiliary continuous-z' pool every N steps")
    g_rate_theory.add_argument("--theory-t2-pool-size", type=int, default=8192, help="Unweighted EMA pool size per (channel, probe) for T2/T4")
    g_rate_theory.add_argument("--theory-t2-sample-chunk", type=int, default=16384, help="no_grad sampling batch size for T2 pool refresh (decoupled from backward score_chunk=512)")
    g_rate_theory.add_argument("--theory-t2-n-probes", type=int, default=2, help="Number of interior/extrapolated z' probes per pool refresh")
    g_rate_theory.add_argument("--theory-t2-extrap-frac", type=float, default=0.50, help="Fraction of T2 probes sampled out-of-hull (default 0.50 -> >=50%% extrap!)")
    g_rate_theory.add_argument("--theory-t2-extrap-lo", type=float, default=1.25, help="Lower bound of T2 out-of-hull z' extrapolation scale")
    g_rate_theory.add_argument("--theory-t2-extrap-hi", type=float, default=1.55, help="Upper bound of T2 out-of-hull z' extrapolation scale")
    g_rate_theory.add_argument("--theory-t2-born-n-min", type=float, default=50.0, help="Min Kish N_eff per cell for T2 BornFreeMultiChannel")
    g_rate_theory.add_argument("--theory-t2-dq-fine", type=float, default=0.20, help="Fine |q| cell width (GeV) for T2 BornFreeMultiChannel")
    g_rate_theory.add_argument("--theory-t2-dw-fine", type=float, default=0.10, help="Fine omega cell width (GeV) for T2 BornFreeMultiChannel")
    g_rate_theory.add_argument("--theory-t2-parent-factor", type=int, default=2, help="Coarse parent cell factor for T2 BornFreeMultiChannel")
    g_rate_theory.add_argument("--theory-t2-k-max", type=int, default=6, help="Max Legendre order K_max <= 8 for T2 Full-Born moments")
    g_rate_theory.add_argument(
        "--theory-t2-channels",
        type=str,
        default="nu14_Ar40,nu12_Ar40,nu14_C12,nu-14_C12",
        help="Comma-separated channels evaluated by T2 Born/cone hooks (default: %(default)s)",
    )
    g_rate_theory.add_argument("--theory-t2-max-grad-ratio", type=float, default=0.20, help="Cap ||grad_theory|| / ||grad_nll|| (0 disables cap)")
    g_rate_theory.add_argument("--theory-t3-every", type=int, default=None, help="Run T3 twin stencil every N steps (default: --theory-every)")
    g_rate_theory.add_argument("--theory-t3-extrap-scale", type=float, default=None, help="Override T3 extrapolation upper radius (alias for --theory-t3-extrap-hi)")
    g_rate_theory.add_argument("--theory-t3-weight", type=float, default=0.01, help="Weight on T3 4-point Full-Born Twin Stencil penalty")
    g_rate_theory.add_argument("--theory-t3-n-rows", type=int, default=64, help="Max CC rows per periodic T3 twin stencil step")
    g_rate_theory.add_argument("--theory-t3-tail-quantile", type=float, default=0.85, help="Tail-gating quantile for T3 twin stencil")
    g_rate_theory.add_argument(
        "--theory-t3-grad-scope",
        choices=("joint_zck", "c_z_rate", "k_only"),
        default="joint_zck",
        help="Parameter gradient scope for T3 penalty (default: %(default)s)",
    )
    g_rate_theory.add_argument("--theory-t3-extrap-frac", type=float, default=0.0, help="Fraction of T3 rows evaluated at detached out-of-hull z_extrap (default 0.0 -> vertex-only)")
    g_rate_theory.add_argument("--theory-t3-extrap-lo", type=float, default=1.25, help="Lower bound of T3 out-of-hull z' extrapolation scale")
    g_rate_theory.add_argument("--theory-t3-extrap-hi", type=float, default=1.55, help="Upper bound of T3 out-of-hull z' extrapolation scale")
    g_rate_theory.add_argument("--theory-t4-weight", type=float, default=0.01, help="Weight on T4 q-frame azimuthal n>=3 suppression")
    g_rate_theory.add_argument("--eval-theory-diagnostics", action="store_true", help="Log val_ema/theory_* diagnostics during validation even when --theory-penalty-mode none")

    g_runtime = p.add_argument_group("Runtime & Fast Tier")
    g_runtime.add_argument("--prefetch-workers", type=int, default=2, help="CPU prefetch worker processes per rank (default: %(default)s)")
    g_runtime.add_argument("--prefetch-depth", type=int, default=4, help="In-flight prefetched microbatches per rank (default: %(default)s)")
    g_runtime.add_argument("--prefetch-timeout", type=float, default=900.0, help="Per-microbatch prefetch future timeout in seconds (< 1800s NCCL timeout)")
    g_runtime.add_argument(
        "--max-resident",
        type=str,
        default="24",
        help="Max resident shards kept open in each prefetch worker's LRU cache (positive int or 'auto')",
    )
    g_runtime.add_argument("--lowprio-workers", action="store_true", help="Run prefetch workers at nice(+10) (recommended on shared 2xA100 GPU)")
    g_runtime.add_argument("--no-compile", action="store_true", help="Disable torch.compile fast kernels (default: False)")

    g_ckpt = p.add_argument_group("Checkpointing & Resume")
    g_ckpt.add_argument("--log-every", type=int, default=50, help="Step interval for train metrics & TensorBoard logging (default: %(default)s)")
    g_ckpt.add_argument("--validate-every", type=int, default=2000, help="Step interval for held-out validation (default: %(default)s)")
    g_ckpt.add_argument("--checkpoint-every", type=int, default=2000, help="Step interval for checkpoint writes (default: %(default)s)")
    g_ckpt.add_argument("--stop-after", type=int, default=0, help="If >0, stop cleanly after this update step (smoke gate)")
    g_ckpt.add_argument("--budget-seconds", type=float, default=0.0, help="If >0, save and exit cleanly before wall-clock limit")
    g_ckpt.add_argument(
        "--init-from-ckpt",
        type=str,
        default="",
        help="Optional source checkpoint to warm-start C/K/context/zmap ONLY when $RUN/checkpoint.pt does not exist",
    )
    g_ckpt.add_argument(
        "--init-from-worlds",
        type=str,
        default="",
        help="Optional source worlds.json path for remapping ZMap vocab embeddings from pre-zmap_vocab checkpoints",
    )
    g_ckpt.add_argument(
        "--init-from-weights",
        choices=("ema", "raw"),
        default="ema",
        help="Which weights to load from --init-from-ckpt (default: ema)",
    )
    g_ckpt.add_argument("--init-from", type=Path, default=None, help="Initialize fresh run_dir from an existing checkpoint for fine-tuning")
    g_ckpt.add_argument("--init-from-raw", action="store_true", help="With --init-from, load raw weights instead of promoted EMA weights")
    return p




def resolve_theory_regularizer_config(
    args: argparse.Namespace,
    *,
    e_lo: float,
    e_hi: float,
    allow_high_e: bool,
    argv: list[str] | None = None,
) -> TheoryRegularizerConfig:
    """Build ``TheoryRegularizerConfig``, applying ``POSTTRAIN_T1_T3_EXTRAP_PRESET`` for ``t1_t3_extrap``."""
    raw_mode = str(args.theory_penalty_mode).strip()
    is_preset = raw_mode.lower() == "t1_t3_extrap"
    provided = set(argv or ())

    def _flag_given(flag: str) -> bool:
        return any(tok == flag or tok.startswith(flag + "=") for tok in provided)

    def _pick(flag: str, attr: str, preset_key: str, cast: Any) -> Any:
        val = getattr(args, attr)
        if is_preset and preset_key in POSTTRAIN_T1_T3_EXTRAP_PRESET and not _flag_given(flag):
            return cast(POSTTRAIN_T1_T3_EXTRAP_PRESET[preset_key])
        return cast(val)

    t3_extrap_hi = _pick("--theory-t3-extrap-hi", "theory_t3_extrap_hi", "t3_extrap_hi", float)
    if getattr(args, "theory_t3_extrap_scale", None) is not None:
        t3_extrap_hi = float(args.theory_t3_extrap_scale)

    t3_every = getattr(args, "theory_t3_every", None)
    return TheoryRegularizerConfig(
        mode=raw_mode,
        every=_pick("--theory-every", "theory_every", "every", int),
        warmup_steps=int(args.theory_warmup),
        e_lo=float(e_lo),
        e_hi=float(e_hi),
        allow_high_e_beyond_9_gev=bool(allow_high_e),
        seed=int(args.seed),
        t1_every=_pick("--theory-t1-every", "theory_t1_every", "t1_every", int),
        t1_weight=_pick("--theory-t1-weight", "theory_t1_weight", "t1_weight", float),
        t1_extrap_scale=_pick("--theory-t1-extrap-scale", "theory_t1_extrap_scale", "t1_extrap_scale", float),
        t1_detach_z=(
            bool(POSTTRAIN_T1_T3_EXTRAP_PRESET["t1_detach_z"])
            if (is_preset and not _flag_given("--theory-t1-grad-zmap"))
            else (not bool(args.theory_t1_grad_zmap))
        ),
        t1_vertex_mode=str(args.theory_t1_vertex_mode),
        t2_weight=float(args.theory_t2_weight),
        t2_grad_scope=str(args.theory_t2_grad_scope),
        t2_grad_routing=str(args.theory_t2_grad_routing),
        t2_pool_refresh_every=int(args.theory_t2_pool_refresh),
        t2_pool_size=int(args.theory_t2_pool_size),
        t2_sample_chunk=int(args.theory_t2_sample_chunk),
        t2_n_probes=int(args.theory_t2_n_probes),
        t2_extrap_frac=float(args.theory_t2_extrap_frac),
        t2_extrap_lo=float(args.theory_t2_extrap_lo),
        t2_extrap_hi=float(args.theory_t2_extrap_hi),
        t2_born_n_min=float(args.theory_t2_born_n_min),
        t2_dq_fine=float(args.theory_t2_dq_fine),
        t2_dw_fine=float(args.theory_t2_dw_fine),
        t2_parent_factor=int(args.theory_t2_parent_factor),
        t2_k_max=int(args.theory_t2_k_max),
        t2_channels=tuple(s.strip() for s in str(args.theory_t2_channels).split(",") if s.strip()),
        t2_max_grad_ratio=float(args.theory_t2_max_grad_ratio),
        t3_every=int(t3_every) if t3_every is not None else None,
        t3_weight=_pick("--theory-t3-weight", "theory_t3_weight", "t3_weight", float),
        t3_n_rows=_pick("--theory-t3-n-rows", "theory_t3_n_rows", "t3_n_rows", int),
        t3_tail_quantile=_pick("--theory-t3-tail-quantile", "theory_t3_tail_quantile", "t3_tail_quantile", float),
        t3_grad_scope=_pick("--theory-t3-grad-scope", "theory_t3_grad_scope", "t3_grad_scope", str),
        t3_extrap_frac=_pick("--theory-t3-extrap-frac", "theory_t3_extrap_frac", "t3_extrap_frac", float),
        t3_extrap_lo=_pick("--theory-t3-extrap-lo", "theory_t3_extrap_lo", "t3_extrap_lo", float),
        t3_extrap_hi=t3_extrap_hi,
        t4_weight=float(args.theory_t4_weight),
    )
